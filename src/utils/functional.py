"""Functional utilities for image quality metrics."""

import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple
import math


def gaussian_kernel(size: int, sigma: float = 1.0) -> Tensor:
    """Create a 1D Gaussian kernel.
    
    Args:
        size: Size of the kernel (should be odd).
        sigma: Standard deviation of the Gaussian.
        
    Returns:
        A 1D Gaussian kernel tensor of shape (1, 1, size).
    """
    coords = torch.arange(size, dtype=torch.float32)
    coords -= size // 2
    
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    
    return g.view(1, 1, -1)


def kernel_views(kernel: Tensor, n_dims: int) -> Tensor:
    """Create kernel views for n-dimensional convolution.
    
    Args:
        kernel: 1D kernel tensor of shape (C, 1, K).
        n_dims: Number of spatial dimensions.
        
    Returns:
        Kernel tensor reshaped for n-dimensional convolution.
    """
    if n_dims == 1:
        return kernel
    elif n_dims == 2:
        return kernel.unsqueeze(-1)
    elif n_dims == 3:
        return kernel.unsqueeze(-1).unsqueeze(-1)
    else:
        raise ValueError(f"Unsupported number of dimensions: {n_dims}")


def channel_convs(x: Tensor, kernel: Tensor, padding: int = 0) -> Tensor:
    """Apply channel-wise convolution.
    
    Args:
        x: Input tensor of shape (N, C, ...).
        kernel: Kernel tensor.
        padding: Padding to apply.
        
    Returns:
        Convolved tensor.
    """
    n_dims = x.dim() - 2
    
    if n_dims == 1:
        return F.conv1d(x, kernel, padding=padding, groups=x.shape[1])
    elif n_dims == 2:
        return F.conv2d(x, kernel, padding=padding, groups=x.shape[1])
    elif n_dims == 3:
        return F.conv3d(x, kernel, padding=padding, groups=x.shape[1])
    else:
        raise ValueError(f"Unsupported number of dimensions: {n_dims}")


def reduce_tensor(x: Tensor, reduction: str) -> Tensor:
    """Reduce tensor according to reduction method.
    
    Args:
        x: Input tensor.
        reduction: Reduction method ('none', 'mean', 'sum').
        
    Returns:
        Reduced tensor.
    """
    if reduction == 'none':
        return x
    elif reduction == 'mean':
        return x.mean()
    elif reduction == 'sum':
        return x.sum()
    else:
        raise ValueError(f"Unknown reduction method: {reduction}")