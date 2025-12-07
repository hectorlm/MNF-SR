"""UNet model component for super-resolution."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ConvBlock2d(nn.Module):
    """2D Convolutional block with normalization and activation."""
    
    def __init__(self, in_chans: int, out_chans: int, drop_prob: float = 0.0):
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
            nn.InstanceNorm2d(out_chans)
        )
        
        self.res = nn.Sequential(
            nn.ReLU(),
            nn.Dropout2d(drop_prob)
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.res(self.layers(image) + self.conv(image))


class TransposeConvBlock2d(nn.Module):
    """Transpose convolution block for upsampling."""
    
    def __init__(self, in_chans: int, out_chans: int):
        super().__init__()
        
        self.in_chans = in_chans
        self.out_chans = out_chans
        
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.ReLU()
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


class UNet(nn.Module):
    """U-Net architecture for super-resolution."""
    
    def __init__(
        self, 
        in_chans: int = 1, 
        out_chans: int = 1, 
        chans: int = 32, 
        num_pool_layers: int = 4, 
        drop_prob: float = 0.0
    ):
        super().__init__()
        
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob

        # Encoder (downsampling path)
        self.down_sample_layers = nn.ModuleList([ConvBlock2d(in_chans, chans, drop_prob)])
        ch = chans
        for _ in range(num_pool_layers):
            self.down_sample_layers.append(ConvBlock2d(ch, ch * 2, drop_prob))
            ch *= 2

        # Bottleneck
        self.conv = ConvBlock2d(ch, ch * 2, drop_prob)

        # Decoder (upsampling path)
        self.up_conv = nn.ModuleList()
        self.up_transpose_conv = nn.ModuleList()
        for _ in range(num_pool_layers):
            self.up_transpose_conv.append(TransposeConvBlock2d(ch * 2, ch))
            self.up_conv.append(ConvBlock2d(ch * 2, ch, drop_prob))
            ch //= 2

        self.up_transpose_conv.append(TransposeConvBlock2d(ch * 2, ch))
        self.up_conv.append(
            nn.Sequential(
                ConvBlock2d(ch * 2, ch, drop_prob), 
                nn.Conv2d(ch, ch, kernel_size=1, stride=1)
            )
        )
        
        # Final upsampling to output resolution
        #self.up_transpose_last = nn.Sequential(
        #    TransposeConvBlock2d(ch, ch),
        #    nn.Conv2d(ch, self.out_chans, kernel_size=1, stride=1)
        #)
        self.up_transpose_last = nn.Conv2d(ch, self.out_chans, kernel_size=1, stride=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        stack = []
        output = image[:, :self.in_chans, :, :]  # Use only the first in_chans channels

        # Encoder path
        for layer in self.down_sample_layers:
            output = layer(output)
            stack.append(output)
            output = F.avg_pool2d(output, kernel_size=2, stride=2, padding=0)

        # Bottleneck
        output = self.conv(output)

        # Decoder path
        for transpose_conv, conv in zip(self.up_transpose_conv, self.up_conv):
            downsample_layer = stack.pop()
            output = transpose_conv(output)
            
            # Handle size mismatch with padding
            padding = [0, 0, 0, 0]
            if output.shape[-1] != downsample_layer.shape[-1]:
                padding[1] = 1
            if output.shape[-2] != downsample_layer.shape[-2]:
                padding[3] = 1
            if torch.sum(torch.tensor(padding)) != 0:
                output = F.pad(output, padding, "reflect")

            output = torch.cat([output, downsample_layer], dim=1)
            output = conv(output)
            
        # Final upsampling with hardtanh activation to [0, 1] range
        output = self.up_transpose_last(output)
        output = F.hardtanh(output, 0.0, 1.0)
        
        return output