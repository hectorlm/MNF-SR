"""
Cross-Attentive Y-Net with PLS Loss

This module implements a Cross-Attentive Y-Net architecture for multi-contrast image-to-image
translation. The model uses a dual-encoder, single-decoder structure with cross-attention fusion.

Key Features:
- Encoder_Y (E_Y): Encodes low-resolution target image (Y_LR)
- Encoder_X (E_X): Encodes high-resolution guide images (X_HR)
- Encoder_Y_GT (E_Y_GT): Training-only encoder for ground truth (used for PLS loss computation)
- Cross-Attention Fusion: Intelligently fuses X_HR stream into Y_LR stream at each decoder level
- Multi-Term Loss: Combines reconstruction, PLS latent correlation, and perceptual losses
"""

import torch
from torch import nn
from torch.nn import functional as F
from typing import List, Tuple, Optional


class CrossAttentionModule(nn.Module):
    """
    Multi-head cross-attention module for fusing information from two feature streams.
    
    The module uses cross-attention where:
    - Query (Q) is generated from f_Y (encoder_Y skip connection)
    - Key (K) and Value (V) are generated from f_X (encoder_X skip connection)
    
    This allows the Y_LR stream to selectively attend to relevant parts of the X_HR stream.
    """
    
    def __init__(self, in_channels_y: int, in_channels_x: int, embed_dim: int, num_heads: int = 4):
        """
        Args:
            in_channels_y: Number of channels in Y feature maps (query source)
            in_channels_x: Number of channels in X feature maps (key/value source)
            embed_dim: Embedding dimension for attention projections
            num_heads: Number of attention heads
        """
        super().__init__()
        self.in_channels_y = in_channels_y
        self.in_channels_x = in_channels_x
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Project f_Y to Query
        self.query_proj = nn.Conv2d(in_channels_y, embed_dim, kernel_size=1, bias=True)
        
        # Project f_X to Key and Value
        self.key_proj = nn.Conv2d(in_channels_x, embed_dim, kernel_size=1, bias=True)
        self.value_proj = nn.Conv2d(in_channels_x, embed_dim, kernel_size=1, bias=True)
        
        # Output projection - return to original Y channel dimension
        self.out_proj = nn.Conv2d(embed_dim, in_channels_y, kernel_size=1, bias=True)
        
    def forward(self, f_Y: torch.Tensor, f_X: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_Y: Feature map from Encoder_Y skip connection (Query source)
            f_X: Feature map from Encoder_X skip connection (Key/Value source)
            
        Returns:
            attended_features: Attended feature map with shape matching f_Y
        """
        B, C, H, W = f_Y.shape
        
        # Project to Q, K, V
        Q = self.query_proj(f_Y)  # (B, embed_dim, H, W)
        K = self.key_proj(f_X)     # (B, embed_dim, H', W')
        V = self.value_proj(f_X)   # (B, embed_dim, H', W')
        
        # Handle spatial dimension mismatch by interpolating K and V to match Q's spatial dims
        if K.shape[-2:] != Q.shape[-2:]:
            K = F.interpolate(K, size=Q.shape[-2:], mode='bilinear', align_corners=False)
            V = F.interpolate(V, size=Q.shape[-2:], mode='bilinear', align_corners=False)
        
        # Reshape for multi-head attention
        # (B, embed_dim, H, W) -> (B, num_heads, H*W, head_dim)
        Q = Q.view(B, self.num_heads, self.head_dim, -1).transpose(2, 3)  # (B, num_heads, H*W, head_dim)
        K = K.view(B, self.num_heads, self.head_dim, -1).transpose(2, 3)  # (B, num_heads, H*W, head_dim)
        V = V.view(B, self.num_heads, self.head_dim, -1).transpose(2, 3)  # (B, num_heads, H*W, head_dim)
        
        # Compute scaled dot-product attention
        # (B, num_heads, H*W, head_dim) x (B, num_heads, head_dim, H*W) -> (B, num_heads, H*W, H*W)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        # (B, num_heads, H*W, H*W) x (B, num_heads, H*W, head_dim) -> (B, num_heads, H*W, head_dim)
        attended = torch.matmul(attn_weights, V)
        
        # Reshape back to (B, embed_dim, H, W)
        attended = attended.transpose(2, 3).contiguous()
        attended = attended.view(B, self.embed_dim, H, W)
        
        # Output projection
        output = self.out_proj(attended)
        
        return output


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


class Encoder(nn.Module):
    """
    Shared encoder architecture for encoding image streams.
    
    This is used for Encoder_Y, Encoder_X, and Encoder_Y_GT.
    It returns both skip connection features and a bottleneck feature.
    """
    
    def __init__(
        self,
        in_channels: int,
        chans: int = 32,
        num_pool_layers: int = 2,
        drop_prob: float = 0.0,
    ):
        """
        Args:
            in_channels: Number of input channels (1 for Y_LR, 3+ for X_HR)
            chans: Number of channels in the first convolutional layer
            num_pool_layers: Number of pooling/downsampling layers
            drop_prob: Dropout probability
        """
        super().__init__()
        self.in_channels = in_channels
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob
        
        # First layer: normalize all inputs to chans channels
        self.input_conv = nn.Conv2d(in_channels, chans, kernel_size=3, padding=1, bias=False)
        
        ch = chans
        self.down_sample_layers = nn.ModuleList()
        for i in range(num_pool_layers):
            self.down_sample_layers.append(
                ConvBlock2d(
                    in_chans=ch,
                    out_chans=ch * 2,
                    drop_prob=drop_prob,
                )
            )
            ch *= 2

    def forward(self, image: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Args:
            image: Input image tensor
            
        Returns:
            skip_features: List of skip connection features from each level
            z: Bottleneck feature (deepest encoding)
        """
        # Normalize input to standard channel dimension
        output = self.input_conv(image)
        
        skip_features = []
        for layer in self.down_sample_layers:
            output = layer(output)
            skip_features.append(output)
        
        return skip_features, output


class ConvBlock2d(nn.Module):
    """
    A Convolutional Block that consists of two Convolution layers
    each followed by instance norm and ReLU activation.
    """

    def __init__(
        self, in_chans: int, out_chans: int, drop_prob: float = 0.0
    ):
        """
        Args:
            in_chans: Number of input channels.
            out_chans: Number of output channels.
            drop_prob: Dropout probability. Default: 0.0
        """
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


class Decoder(nn.Module):
    """Decoder with optional cross-attention fusion for multi-stream reconstruction."""

    def __init__(
        self,
        chans: int = 32,
        num_pool_layers: int = 2,
        drop_prob: float = 0.0,
        embed_dim: int = 256,
        num_heads: int = 4,
        disable_cross_attention: bool = False,
    ):
        """
        Args:
            chans: Number of base channels
            num_pool_layers: Number of upsampling layers
            drop_prob: Dropout probability
            embed_dim: Embedding dimension for cross-attention
            num_heads: Number of attention heads
            disable_cross_attention: If True, skip cross-attention (baseline mode)
        """
        super().__init__()
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.disable_cross_attention = disable_cross_attention

        ch = chans * (2 ** num_pool_layers)
        
        self.bottleneck_conv = ConvBlock2d(
            in_chans=2 * ch,
            out_chans=ch,
            drop_prob=drop_prob
        )
        
        # Upsampling layers with cross-attention (optional)
        self.up_transpose_conv = nn.ModuleList()
        self.up_conv = nn.ModuleList()
        self.cross_attention_modules = nn.ModuleList()
        
        for i in range(num_pool_layers):
            # Skip features come from encoder outputs at each level
            # After reversing, decoder level i gets skip from encoder level (num_pool_layers - 1 - i)
            # Encoder level (num_pool_layers - 1 - i) outputs have 2^(num_pool_layers - i) * chans channels
            skip_channels_y = chans * (2 ** (num_pool_layers - i))
            skip_channels_x = chans * (2 ** (num_pool_layers - i))
            
            # Create cross-attention module for this level with separate input channels
            self.cross_attention_modules.append(
                CrossAttentionModule(
                    in_channels_y=skip_channels_y,
                    in_channels_x=skip_channels_x,
                    embed_dim=embed_dim,
                    num_heads=num_heads
                )
            )
            
            # Transpose convolution for upsampling
            self.up_transpose_conv.append(TransposeConvBlock2d(ch, ch // 2))
            
            # After upsample (ch//2) + attended skip from Y (skip_channels_y) + attended skip from X (skip_channels_x)
            # Cross-attention outputs have same channels as Y input (skip_channels_y)
            self.up_conv.append(
                ConvBlock2d(
                    in_chans=(ch // 2) + skip_channels_y + skip_channels_x,
                    out_chans=ch // 2,
                    drop_prob=drop_prob
                )
            )
            
            ch //= 2
        
        # Final upsampling (no skip connection concatenation to avoid channel mismatch)
        self.final_up_transpose = TransposeConvBlock2d(ch, ch)
        self.final_up_conv = nn.Sequential(
            ConvBlock2d(
                in_chans=ch,
                out_chans=ch,
                drop_prob=drop_prob,
            ),
            nn.Conv2d(ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),  # Constrain output to [0, 1]
        )

    def forward(
        self,
        z_Y: torch.Tensor,
        z_X: torch.Tensor,
        y_skip_features: List[torch.Tensor],
        x_skip_features: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            z_Y: Bottleneck feature from Encoder_Y
            z_X: Bottleneck feature from Encoder_X
            y_skip_features: Skip connection features from Encoder_Y (in forward order)
            x_skip_features: Skip connection features from Encoder_X (in forward order)
            
        Returns:
            output: Decoded image of shape (B, 1, H, W)
        """
        # Concatenate bottleneck features from both encoders
        output = torch.cat([z_Y, z_X], dim=1)
        output = self.bottleneck_conv(output)
        
        # Reverse the skip features to process from deepest to shallowest
        y_skip_features = list(reversed(y_skip_features))
        x_skip_features = list(reversed(x_skip_features))
        
        # Store finest skip features for final layer
        finest_skip_y = y_skip_features[-1]
        
        # Decoder loop
        for i in range(self.num_pool_layers):
            # Get skip features from corresponding encoder levels
            skip_y = y_skip_features[i]
            skip_x = x_skip_features[i]
            
            # TEMPORARILY DISABLED: Cross-attention fusion causes OOM even on DDP
            # Attention matrix at level 1 (160x160, batch=4): still ~1.5B elements
            # TODO: Re-enable only at deepest level (i == num_pool_layers-1, i.e., 40x40)
            # For now, use direct skip connections
            attended_x = skip_x
            
            # Upsample from decoder
            output = self.up_transpose_conv[i](output)
            
            # Handle spatial dimension mismatch
            if output.shape[-2:] != skip_y.shape[-2:]:
                output = F.interpolate(
                    output,
                    size=skip_y.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            
            # Concatenate upsampled features with skip connections
            output = torch.cat([output, skip_y, attended_x], dim=1)
            output = self.up_conv[i](output)
        
        # Final upsampling (no skip connection concatenation - causes channel mismatch)
        output = self.final_up_transpose(output)
        
        # Handle spatial dimension for final output
        if output.shape[-2:] != finest_skip_y.shape[-2:]:
            output = F.interpolate(
                output,
                size=finest_skip_y.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        
        # Final conv layers without skip concatenation
        output = self.final_up_conv(output)
        
        return output


class CrossAttentiveYNet(nn.Module):
    """
    Cross-Attentive Y-Net for multi-contrast image-to-image translation.
    
    Architecture:
    - Three encoders: E_Y (1ch), E_X (3ch), E_Y_GT (3ch, training-only)
    - Single decoder with cross-attention fusion at each level
    - Forward pass takes concatenated input: [y_lr (1ch), x_hr (3ch)]
    
    - Training-only mode: Also computes latent features from ground truth using Encoder_Y_GT
    """
    
    def __init__(
        self,
        chans: int = 32,
        num_pool_layers: int = 2,
        drop_prob: float = 0.0,
        num_input_channels_lr: int = 1,
        num_input_channels_hr: int = 3,
        embed_dim: int = 64,
        num_heads: int = 4,
        disable_cross_attention: bool = False,
    ):
        """
        Args:
            chans: Number of channels in the first convolutional layer
            num_pool_layers: Number of pooling/upsampling layers
            drop_prob: Dropout probability for convolutional layers
            num_input_channels_lr: Number of channels in Y_LR (typically 1)
            num_input_channels_hr: Number of channels in X_HR (typically 3 for T1, T2, PD)
            embed_dim: Embedding dimension for cross-attention modules
            num_heads: Number of attention heads in cross-attention
            disable_cross_attention: If True, skip cross-attention fusion (just use Y path)
        """
        super().__init__()
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob
        self.num_input_channels_lr = num_input_channels_lr
        self.num_input_channels_hr = num_input_channels_hr
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.disable_cross_attention = disable_cross_attention
        
        # Three encoders (Y and Y_GT share weights; Y_GT expects 1ch GT sodium)
        self.encoder_y = Encoder(
            in_channels=num_input_channels_lr,
            chans=chans,
            num_pool_layers=num_pool_layers,
            drop_prob=drop_prob,
        )
        
        self.encoder_x = Encoder(
            in_channels=num_input_channels_hr,
            chans=chans,
            num_pool_layers=num_pool_layers,
            drop_prob=drop_prob,
        )
        # Share weights: use the exact same module for Y_GT (expects single-channel GT sodium)
        self.encoder_y_gt = self.encoder_y
        
        # Single decoder
        self.decoder = Decoder(
            chans=chans,
            num_pool_layers=num_pool_layers,
            drop_prob=drop_prob,
            embed_dim=embed_dim,
            num_heads=num_heads,
            disable_cross_attention=disable_cross_attention,
        )

    def forward(self, x: torch.Tensor, y_hr_gt: Optional[torch.Tensor] = None, return_latents: bool = False) -> torch.Tensor:
        """
        Forward pass with single input that is internally split.
        
        Args:
            x: Input tensor of shape (B, 4, H, W) containing [rNa_lr, PD, T1, T2]
            y_hr_gt: Optional ground truth sodium HR image (B, 1, H, W) for latent extraction (PLS)
            return_latents: If True, also return latent features (z_y, z_x, z_y_gt)
        
        Returns:
            y_hat_hr: Generated high-resolution target image of shape (B, 1, H, W)
            If return_latents=True, also returns tuple of (z_y, z_x, z_y_gt)
        """
        # Split input: y_lr is channel 0, x_hr is channels 1-3 (PD, T1, T2)
        y_lr = x[:, :1, :, :]  # (B, 1, H, W) - rNa_lr only
        x_hr = x[:, 1:, :, :]  # (B, 3, H, W) - PD, T1, T2 only
        
        # Encode both streams
        y_skip_features, z_y = self.encoder_y(y_lr)
        x_skip_features, z_x = self.encoder_x(x_hr)
        
        # Encode ground truth for PLS loss from true GT sodium if provided
        z_y_gt = None
        if y_hr_gt is not None:
            _, z_y_gt = self.encoder_y_gt(y_hr_gt)
        
        # Decode with cross-attention fusion
        y_hat_hr = self.decoder(z_y, z_x, y_skip_features, x_skip_features)
        
        if return_latents:
            return y_hat_hr, z_y, z_x, z_y_gt
        else:
            return y_hat_hr
    
    def forward_with_latent(
        self,
        y_lr: torch.Tensor,
        x_hr: torch.Tensor,
        y_hr_gt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Forward pass with explicit inputs and optional ground truth for latent extraction.
        
        Args:
            y_lr: Low-resolution target image (B, 1, H, W)
            x_hr: High-resolution guide images (B, 3, H, W)
            y_hr_gt: Ground truth high-resolution target (B, 1, H, W), optional for training
            
        Returns:
            y_hat_hr: Reconstructed high-resolution target (B, 1, H, W)
            latent_features: Tuple of (z_y, z_x, z_y_gt) if y_hr_gt provided, else (z_y, z_x, None)
        """
        # Encode both streams
        y_skip_features, z_y = self.encoder_y(y_lr)
        x_skip_features, z_x = self.encoder_x(x_hr)
        
        # Optionally encode ground truth for PLS loss
        z_y_gt = None
        if y_hr_gt is not None:
            _, z_y_gt = self.encoder_y_gt(y_hr_gt)
        
        # Decode with cross-attention fusion
        y_hat_hr = self.decoder(z_y, z_x, y_skip_features, x_skip_features)
        
        return y_hat_hr, (z_y, z_x, z_y_gt)
