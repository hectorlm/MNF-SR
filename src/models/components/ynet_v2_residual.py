"""
YNet V2 with Residual Learning for Deblurring Tasks

This variant predicts residuals instead of the full output, which is better suited
for deblurring problems where the input is an upsampled low-resolution image.
"""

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


class YNetAblationResidual(nn.Module):
    """
    Y-Net architecture with residual learning for deblurring tasks.

    This network processes low-resolution (1 channel) and high-resolution (3 channels)
    inputs separately through parallel encoder paths, then combines them in the decoder.
    
    KEY DIFFERENCE: Predicts residuals instead of the full output, which is more suitable
    for deblurring where the input is an upsampled low-resolution image.
    
    The output is computed as: output = input_lr + alpha * residual
    where alpha is a learnable or fixed scaling factor.
    """

    def __init__(
        self,
        chans: int = 32,
        num_pool_layers: int = 2,
        drop_prob: float = 0.0,
        use_attention_gates: bool = False,
        use_rrdb_bottleneck: bool = False,
        residual_scale: float = 0.1,
        learnable_residual_scale: bool = False,
    ):
        super().__init__()
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob
        self.use_attention_gates = use_attention_gates
        self.use_rrdb_bottleneck = use_rrdb_bottleneck
        
        # Residual scaling factor
        if learnable_residual_scale:
            self.residual_scale = nn.Parameter(torch.tensor(residual_scale))
        else:
            self.register_buffer('residual_scale', torch.tensor(residual_scale))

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

        # Bottleneck
        bottleneck_in_channels = ch * 2  # ch from LR path + ch from HR path
        if use_rrdb_bottleneck:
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

        for i in range(num_pool_layers):
            g_size = ch // 2
            x_size = chans * (2 ** (num_pool_layers - i))
            
            if self.use_attention_gates:
                self.attention_gates_LR.append(AttentionGate(F_g=g_size, F_l=x_size, F_int=x_size // 2))
                self.attention_gates_HR.append(AttentionGate(F_g=g_size, F_l=x_size, F_int=x_size // 2))

            self.up_transpose_conv.append(TransposeConvBlock2d(ch, ch // 2))
            self.up_conv.append(ConvBlock2d(g_size + 2 * x_size, ch // 2, drop_prob))
            
            ch //= 2

        # Final layers - predicts residual
        self.final_up_transpose = TransposeConvBlock2d(ch, ch)
        self.final_up_conv = nn.Sequential(
            ConvBlock2d(ch + 2 * chans, ch, drop_prob),
            nn.Conv2d(ch, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stack_lr = []
        stack_hr = []
        
        # Split input into LR and HR paths
        # For 4 channels: [rNa_lr (upsampled), PD, T1, T2]
        output_lr = x[:, 0:1, :, :]  # First channel (rNa_lr - the blurry upsampled image)
        output_hr = x[:, 1:4, :, :]  # Next 3 channels (PD, T1, T2 - anatomical priors)
        
        # Store the original LR input for residual connection
        input_lr_original = output_lr.clone()

        # Encoder
        output_lr = self.down_sample_layers_LR[0](output_lr)
        output_hr = self.down_sample_layers_HR[0](output_hr)
        stack_lr.append(output_lr)
        stack_hr.append(output_hr)
        
        for i in range(1, self.num_pool_layers + 1):
            output_lr = F.avg_pool2d(output_lr, 2)
            output_hr = F.avg_pool2d(output_hr, 2)
            output_lr = self.down_sample_layers_LR[i](output_lr)
            output_hr = self.down_sample_layers_HR[i](output_hr)
            stack_lr.append(output_lr)
            stack_hr.append(output_hr)

        # Bottleneck
        output = torch.cat([output_lr, output_hr], dim=1)
        output = self.conv(output)

        # Decoder
        for i in range(self.num_pool_layers):
            skip_lr = stack_lr.pop()
            skip_hr = stack_hr.pop()

            output = self.up_transpose_conv[i](output)

            if self.use_attention_gates:
                skip_lr = self.attention_gates_LR[i](x=skip_lr, g=output)
                skip_hr = self.attention_gates_HR[i](x=skip_hr, g=output)

            if output.shape[-2:] != skip_lr.shape[-2:]:
                output = F.interpolate(output, size=skip_lr.shape[-2:], mode='bilinear', align_corners=False)

            output = torch.cat([output, skip_lr, skip_hr], dim=1)
            output = self.up_conv[i](output)

        # Final layers
        skip_lr = stack_lr.pop()
        skip_hr = stack_hr.pop()
        output = self.final_up_transpose(output)
        
        if output.shape[-2:] != skip_lr.shape[-2:]:
            output = F.interpolate(output, size=skip_lr.shape[-2:], mode='bilinear', align_corners=False)
            
        output = torch.cat([output, skip_lr, skip_hr], dim=1)
        residual = self.final_up_conv(output)
        
        # RESIDUAL LEARNING: output = input + scaled_residual
        # Use tanh for residual to allow both positive and negative corrections
        residual = torch.tanh(residual)  # Range: [-1, 1]
        
        # Scale the residual and add to input
        output = input_lr_original + self.residual_scale * residual
        
        # Clamp to [0, 1] range for normalized data
        output = torch.clamp(output, 0.0, 1.0)
        
        return output


if __name__ == "__main__":
    # Test the model
    model = YNetAblationResidual(chans=32, num_pool_layers=2, use_attention_gates=True)
    x = torch.randn(1, 4, 160, 160)  # [batch, channels, height, width]
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output range: [{out.min():.3f}, {out.max():.3f}]")
