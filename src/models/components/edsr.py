"""EDSR model component for super-resolution."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class ResBlock(nn.Module):
    """Residual block for EDSR."""
    
    def __init__(
        self, 
        n_feats: int, 
        kernel_size: int = 3, 
        bn: bool = False, 
        res_scale: float = 0.1,  # Changed from 0.1 to 1.0
        bias: bool = True, 
        drop_prob: float = 0.05
    ):
        super().__init__()
        
        conv = nn.Conv2d
        act = nn.ReLU(True)
        
        m = []
        for i in range(2):
            m.append(conv(n_feats, n_feats, kernel_size, padding=(kernel_size // 2), bias=bias))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if i == 0:
                m.append(act)
                if drop_prob > 0:  # Only add dropout if specified
                    m.append(nn.Dropout2d(drop_prob))

        self.body = nn.Sequential(*m)
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.body(x).mul(self.res_scale)
        res += x
        return res


class Upsampler(nn.Sequential):
    """Upsampler module for EDSR."""
    
    def __init__(
        self, 
        conv: nn.Module, 
        scale: int, 
        n_feats: int, 
        bn: bool = False, 
        act: Optional[str] = None, 
        bias: bool = True
    ):
        m = []
        if (scale & (scale - 1)) == 0:  # Is scale = 2^n?
            for _ in range(int(np.log2(scale))):
                m.append(conv(n_feats, 4 * n_feats, 3, padding=1, bias=bias))
                m.append(nn.PixelShuffle(2))
                if bn:
                    m.append(nn.BatchNorm2d(n_feats))
                if act == 'relu':
                    m.append(nn.ReLU(True))
                elif act == 'prelu':
                    m.append(nn.PReLU(n_feats))

        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, padding=1, bias=bias))
            m.append(nn.PixelShuffle(3))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if act == 'relu':
                m.append(nn.ReLU(True))
            elif act == 'prelu':
                m.append(nn.PReLU(n_feats))
        else:
            raise NotImplementedError(f"Scale {scale} is not supported")

        super().__init__(*m)


class EDSR(nn.Module):
    """Enhanced Deep Residual Networks for Single Image Super-Resolution."""
    
    def __init__(
        self, 
        scale: int = 2, 
        in_channels: int = 1, 
        out_channels: int = 1,
        drop_prob: float = 0.0,  # Reduced dropout for better learning
        n_resblocks: int = 32,   # Reduced from 32 for faster convergence
        n_feats: int = 256       # Reduced from 256 for faster training
    ):
        super().__init__()
        
        self.scale = scale
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        kernel_size = 3
        conv = nn.Conv2d
        
        # Define head module
        m_head = [conv(in_channels, n_feats, kernel_size, padding=(kernel_size // 2))]

        # Define body module with proper residual scaling
        m_body = [
            ResBlock(n_feats, kernel_size, res_scale=0.1, drop_prob=drop_prob) 
            for _ in range(n_resblocks)
        ]
        m_body.append(conv(n_feats, n_feats, kernel_size, padding=(kernel_size // 2)))

        # Define tail module
        m_tail = [
            Upsampler(conv, scale, n_feats, act=False),
            conv(n_feats, out_channels, kernel_size, padding=(kernel_size // 2), bias=True),
            nn.LeakyReLU(0.2, inplace=True)  # Add leaky ReLU
        ]

        self.head = nn.Sequential(*m_head)
        self.body = nn.Sequential(*m_body)
        self.tail = nn.Sequential(*m_tail)
        
        # Initialize weights properly
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights to prevent artifacts."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Remove the problematic normalization
        x = self.head(x)

        # Residual learning
        res = self.body(x)
        res += x

        # Upsampling without the problematic denormalization
        x = self.tail(res)

        # Ensure output is in valid range
        return torch.sigmoid(x)