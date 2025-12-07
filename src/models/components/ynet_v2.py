import torch
from torch import nn
from torch.nn import functional as F

from .blocks import RRDB, AttentionGate


class ConvBlock2d(nn.Module):
    """2D Convolutional block with normalization and residual connection."""

    def __init__(self, in_chans: int, out_chans: int, drop_prob: float):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.drop_prob = drop_prob
        self.layers = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.ReLU(),
            nn.Dropout2d(drop_prob),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=1, bias=False),
            nn.InstanceNorm2d(out_chans),
        )
        self.res = nn.Sequential(nn.ReLU(), nn.Dropout2d(drop_prob))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.res(self.layers(image) + self.conv(image))


class TransposeConvBlock2d(nn.Module):
    """2D Transpose convolutional block for upsampling."""

    def __init__(self, in_chans: int, out_chans: int):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(
                in_chans, out_chans, kernel_size=2, stride=2, bias=False
            ),
            nn.InstanceNorm2d(out_chans),
            nn.ReLU(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


class YNetAblation(nn.Module):
    """
    Y-Net architecture for dual-path image processing with optional enhancements
    for ablation studies.

    This network processes low-resolution (1 channel) and high-resolution (3 channels)
    inputs separately through parallel encoder paths, then combines them in the decoder.
    It can optionally use Attention Gates on skip connections and an RRDB bottleneck.
    
    Args:
        chans: Base channel count
        num_pool_layers: Number of pooling layers
        drop_prob: Dropout probability
        use_attention_gates: Whether to use attention gates on skip connections
        use_rrdb_bottleneck: Whether to use RRDB in bottleneck
        share_y_and_ygt: Whether Y and Y_GT encoders share weights (for PLS loss)
    """

    def __init__(
        self,
        chans: int = 32,
        num_pool_layers: int = 2,
        drop_prob: float = 0.0,
        use_attention_gates: bool = False,
        use_rrdb_bottleneck: bool = False,
        share_y_and_ygt: bool = True,
    ):
        super().__init__()
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob
        self.use_attention_gates = use_attention_gates
        self.use_rrdb_bottleneck = use_rrdb_bottleneck
        self.share_y_and_ygt = share_y_and_ygt

        # Encoder (Down-sampling path)
        self.down_sample_layers_LR = nn.ModuleList()
        self.down_sample_layers_HR = nn.ModuleList()
        
        # Initial convolution
        self.down_sample_layers_LR.append(ConvBlock2d(1, chans, drop_prob))
        self.down_sample_layers_HR.append(ConvBlock2d(3, chans, drop_prob))

        ch = chans
        for _ in range(num_pool_layers):
            self.down_sample_layers_LR.append(ConvBlock2d(ch, ch * 2, drop_prob))
            self.down_sample_layers_HR.append(ConvBlock2d(ch, ch * 2, drop_prob))
            ch *= 2

        # Y_GT encoder: shares weights with LR encoder if share_y_and_ygt is True
        if self.share_y_and_ygt:
            self.down_sample_layers_YGT = self.down_sample_layers_LR
        else:
            self.down_sample_layers_YGT = nn.ModuleList()
            self.down_sample_layers_YGT.append(ConvBlock2d(1, chans, drop_prob))
            ch_ygt = chans
            for _ in range(num_pool_layers):
                self.down_sample_layers_YGT.append(ConvBlock2d(ch_ygt, ch_ygt * 2, drop_prob))
                ch_ygt *= 2

        # Bottleneck
        # After concatenating LR and HR paths, we have ch * 2 channels total
        bottleneck_in_channels = ch * 2  # ch from LR path + ch from HR path
        if use_rrdb_bottleneck:
            # RRDB preserves input channels, so we need to add a conv layer to reduce channels
            self.conv = nn.Sequential(
                RRDB(nf=bottleneck_in_channels),
                ConvBlock2d(in_chans=bottleneck_in_channels, out_chans=ch, drop_prob=drop_prob)
            )
        else:
            self.conv = ConvBlock2d(in_chans=bottleneck_in_channels, out_chans=ch, drop_prob=drop_prob)

        # Decoder (Up-sampling path)
        self.up_conv = nn.ModuleList()
        self.up_transpose_conv = nn.ModuleList()
        
        if self.use_attention_gates:
            self.attention_gates_LR = nn.ModuleList()
            self.attention_gates_HR = nn.ModuleList()

        # The decoder loop runs from the bottleneck up to the input resolution.
        for i in range(num_pool_layers):
            # 'g' signal comes from the up-sampled decoder path. Its size is ch // 2.
            g_size = ch // 2
            # 'x' signal (skip connection) comes from encoder level (num_pool_layers - 1 - i)
            # At level k, after k pooling operations, we have chans * (2**k) channels
            x_size = chans * (2 ** (num_pool_layers - i))
            
            if self.use_attention_gates:
                self.attention_gates_LR.append(AttentionGate(F_g=g_size, F_l=x_size, F_int=x_size // 2))
                self.attention_gates_HR.append(AttentionGate(F_g=g_size, F_l=x_size, F_int=x_size // 2))

            self.up_transpose_conv.append(TransposeConvBlock2d(ch, ch // 2))
            
            # Input to the next conv block is from:
            # 1. Up-sampled decoder path (g_size)
            # 2. LR skip connection (x_size)
            # 3. HR skip connection (x_size)
            self.up_conv.append(ConvBlock2d(g_size + 2 * x_size, ch // 2, drop_prob))
            
            ch //= 2

        # Final layers
        self.final_up_transpose = TransposeConvBlock2d(ch, ch)
        self.final_up_conv = nn.Sequential(
            ConvBlock2d(ch + 2 * chans, ch, drop_prob),  # After cat with initial skip
            nn.Conv2d(ch, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, y_hr_gt: torch.Tensor = None, return_latents: bool = False) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape [B, 4, H, W] with [LR_sodium, PD, T1, T2]
            y_hr_gt: Optional ground truth HR sodium [B, 1, H, W] for PLS loss
            return_latents: Whether to return latent representations for PLS loss
            
        Returns:
            If return_latents=False: output tensor [B, 1, H, W]
            If return_latents=True: (output, z_y, z_x, z_y_gt) tuple
        """
        stack_lr = []
        stack_hr = []
        
        # Split input into LR and HR paths
        # Expects channels as [LR_channels, HR_channels]
        # For 4 channels: [rNa_lr, PD, T1, T2]
        output_lr = x[:, 0:1, :, :]  # First channel (rNa_lr)
        output_hr = x[:, 1:4, :, :]  # Next 3 channels (PD, T1, T2)

        # Encoder
        # Apply first conv layer and push to stack
        output_lr = self.down_sample_layers_LR[0](output_lr)
        output_hr = self.down_sample_layers_HR[0](output_hr)
        stack_lr.append(output_lr)
        stack_hr.append(output_hr)
        
        # Apply remaining down-sampling layers
        for i in range(1, self.num_pool_layers + 1):
            output_lr = F.avg_pool2d(output_lr, 2)
            output_hr = F.avg_pool2d(output_hr, 2)
            output_lr = self.down_sample_layers_LR[i](output_lr)
            output_hr = self.down_sample_layers_HR[i](output_hr)
            stack_lr.append(output_lr)
            stack_hr.append(output_hr)

        # Store latents after final encoder layer (bottleneck features)
        z_y = output_lr  # LR sodium latent
        z_x = output_hr  # HR guide latent
        
        # Compute z_y_gt if ground truth is provided
        z_y_gt = None
        if return_latents and y_hr_gt is not None:
            # Process ground truth through Y_GT encoder
            y_gt_features = self.down_sample_layers_YGT[0](y_hr_gt)
            for i in range(1, self.num_pool_layers + 1):
                y_gt_features = F.avg_pool2d(y_gt_features, 2)
                y_gt_features = self.down_sample_layers_YGT[i](y_gt_features)
            z_y_gt = y_gt_features

        # Bottleneck
        output = torch.cat([output_lr, output_hr], dim=1)
        output = self.conv(output)

        # Decoder
        for i in range(self.num_pool_layers):
            # Pop the skip connections in reverse order
            skip_lr = stack_lr.pop()
            skip_hr = stack_hr.pop()

            # Apply transpose convolution
            output = self.up_transpose_conv[i](output)

            if self.use_attention_gates:
                # Apply attention gates: x from encoder (skip), g from decoder (output)
                skip_lr = self.attention_gates_LR[i](x=skip_lr, g=output)
                skip_hr = self.attention_gates_HR[i](x=skip_hr, g=output)

            # Handle spatial dimension mismatch by adjusting output size to match skip connections
            if output.shape[-2:] != skip_lr.shape[-2:]:
                output = F.interpolate(output, size=skip_lr.shape[-2:], mode='bilinear', align_corners=False)

            # Concatenate and apply convolution
            output = torch.cat([output, skip_lr, skip_hr], dim=1)
            output = self.up_conv[i](output)

        # Final layers
        skip_lr = stack_lr.pop()
        skip_hr = stack_hr.pop()
        output = self.final_up_transpose(output)
        
        # Handle spatial dimension mismatch for final concatenation
        if output.shape[-2:] != skip_lr.shape[-2:]:
            output = F.interpolate(output, size=skip_lr.shape[-2:], mode='bilinear', align_corners=False)
            
        output = torch.cat([output, skip_lr, skip_hr], dim=1)
        output = self.final_up_conv(output)
        
        # Clamp output to [0, 1] range for normalized data
        output = torch.sigmoid(output)
        
        # Return with or without latents
        if return_latents:
            return output, z_y, z_x, z_y_gt
        return output
