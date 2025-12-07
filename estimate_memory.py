#!/usr/bin/env python3
"""
Estimate GPU memory usage for CrossAttentiveYNet with different hyperparameters.
Calculates model parameters, activations, and attention memory requirements.
"""

import math
from typing import Tuple, Dict, List
from dataclasses import dataclass


@dataclass
class MemoryEstimate:
    """Memory breakdown for a configuration"""
    config: Dict
    model_params_mb: float
    activations_mb: float
    attention_mb: float
    total_mb: float
    batch_size: int
    
    def __str__(self) -> str:
        return (
            f"chans={self.config['chans']}, pool={self.config['num_pool_layers']}, "
            f"embed={self.config['embed_dim']}, heads={self.config['num_heads']}, "
            f"bs={self.batch_size}\n"
            f"  Model: {self.model_params_mb:7.1f} MB | "
            f"Activations: {self.activations_mb:7.1f} MB | "
            f"Attention: {self.attention_mb:7.1f} MB | "
            f"TOTAL: {self.total_mb:7.1f} MB"
        )


def count_conv_params(in_ch: int, out_ch: int, kernel: int = 3) -> int:
    """Count parameters in a convolution layer"""
    return in_ch * out_ch * kernel * kernel + out_ch  # +out_ch for bias


def count_model_params(
    chans: int,
    num_pool_layers: int,
    embed_dim: int,
    num_input_channels_lr: int = 1,
    num_input_channels_hr: int = 3,
) -> int:
    """
    Estimate total model parameters for CrossAttentiveYNet
    
    Architecture:
    - 3 encoders (y, x, y_gt)
    - 1 decoder with cross-attention
    """
    total = 0
    
    # Encoder structure (3 identical after input_conv):
    # input_conv -> 3 down_sample_layers -> bottleneck
    
    # encoder_y: 1 -> chans
    total += count_conv_params(num_input_channels_lr, chans, 3)  # input_conv
    
    # encoder_x: 3 -> chans
    total += count_conv_params(num_input_channels_hr, chans, 3)  # input_conv
    
    # encoder_y_gt: 3 -> chans
    total += count_conv_params(num_input_channels_hr, chans, 3)  # input_conv
    
    # For each encoder, add down_sample layers (simplified):
    # Each down_sample_layer has ConvBlock (2 convs) + stride conv
    # Channel progression: chans -> 2*chans -> 4*chans -> 8*chans
    down_sample_channels = [chans, 2*chans, 4*chans, 8*chans]
    
    for encoder_idx in range(3):
        for layer_idx in range(num_pool_layers):
            in_ch = down_sample_channels[layer_idx]
            out_ch = down_sample_channels[layer_idx + 1]
            
            # ConvBlock: 2 convolutions
            total += 2 * count_conv_params(in_ch, out_ch, 3)
            # Stride conv
            total += count_conv_params(in_ch, out_ch, 1)
    
    # Decoder
    bottleneck_ch = chans * (2 ** num_pool_layers)
    
    # Bottleneck conv (concatenates 2 encoders: 2*bottleneck_ch -> bottleneck_ch)
    total += count_conv_params(2 * bottleneck_ch, bottleneck_ch, 3)
    total += count_conv_params(bottleneck_ch, bottleneck_ch, 3)
    
    # Upsampling layers
    up_channels = [bottleneck_ch // (2**i) for i in range(num_pool_layers + 1)]
    
    for i in range(num_pool_layers):
        # Transpose conv for upsampling
        total += count_conv_params(up_channels[i], up_channels[i+1], 4)
        
        # Skip channels from encoder (2 sources: y and x)
        skip_ch = chans * (2 ** (num_pool_layers - i))
        input_ch = up_channels[i+1] + 2 * skip_ch  # upsampled + 2 skip sources
        output_ch = up_channels[i+1]
        
        # Up conv: 2 convolutions
        total += 2 * count_conv_params(input_ch, output_ch, 3)
        
        # Cross-attention (query, key, value, output projections)
        # Each is embed_dim -> embed_dim
        total += 4 * count_conv_params(skip_ch, embed_dim, 1)
    
    # Final upsampling
    total += count_conv_params(up_channels[-1], up_channels[-1], 4)
    total += 2 * count_conv_params(2 * up_channels[-1], up_channels[-1], 3)
    total += count_conv_params(up_channels[-1], 1, 1)  # Final output
    
    return total


def estimate_activation_memory(
    batch_size: int,
    chans: int,
    num_pool_layers: int,
    embed_dim: int,
    img_size: int = 160,
) -> float:
    """
    Estimate memory for activations (feature maps during forward pass)
    
    Assumes storage of all intermediate activations for backprop
    """
    total_elements = 0
    
    # Encoder outputs at each level (3 encoders)
    # Level 0: img_size x img_size, 2*chans
    # Level 1: img_size/2 x img_size/2, 4*chans
    # etc.
    
    for i in range(num_pool_layers + 1):
        spatial_size = img_size // (2 ** i)
        channels = 2 * chans * (2 ** i)
        # 3 encoders store these features
        total_elements += 3 * batch_size * channels * spatial_size * spatial_size
    
    # Decoder outputs at each level
    for i in range(num_pool_layers + 1):
        spatial_size = img_size // (2 ** (num_pool_layers - i))
        channels = chans * (2 ** (num_pool_layers - i))
        total_elements += batch_size * channels * spatial_size * spatial_size
    
    # Convert to MB (float32 = 4 bytes)
    return total_elements * 4 / (1024 * 1024)


def estimate_attention_memory(
    batch_size: int,
    skip_channels: int,
    embed_dim: int,
    num_heads: int,
    spatial_size: int,
) -> float:
    """
    Estimate peak memory for attention operations
    
    Attention performs: Q @ K.T -> (B, num_heads, N, N) where N = spatial_size^2
    This can be very large!
    """
    # Query and Key projections create: (B, num_heads, N, head_dim)
    head_dim = embed_dim // num_heads
    N = spatial_size * spatial_size
    
    # Attention matrix: (B, num_heads, N, N) - this is the memory peak
    attention_matrix_elements = batch_size * num_heads * N * N
    
    # Also intermediate tensors (Q, K, V, output)
    query_key_value_elements = batch_size * num_heads * N * head_dim * 3
    
    total_elements = attention_matrix_elements + query_key_value_elements
    
    # Convert to MB (float32 = 4 bytes)
    return total_elements * 4 / (1024 * 1024)


def estimate_cross_attention_peak_memory(
    batch_size: int,
    chans: int,
    num_pool_layers: int,
    embed_dim: int,
    num_heads: int,
    img_size: int = 160,
) -> float:
    """
    Calculate peak attention memory across all decoder levels
    """
    peak_memory = 0.0
    
    for i in range(num_pool_layers):
        # Decoder level i processes features at spatial size
        spatial_size = img_size // (2 ** (num_pool_layers - i))
        
        # Skip features have channels: 2^(num_pool_layers - i) * chans
        skip_ch = chans * (2 ** (num_pool_layers - i))
        
        attention_mem = estimate_attention_memory(
            batch_size=batch_size,
            skip_channels=skip_ch,
            embed_dim=embed_dim,
            num_heads=num_heads,
            spatial_size=spatial_size,
        )
        peak_memory = max(peak_memory, attention_mem)
    
    return peak_memory


def estimate_total_memory(
    chans: int,
    num_pool_layers: int,
    embed_dim: int,
    num_heads: int,
    batch_size: int,
    img_size: int = 160,
) -> MemoryEstimate:
    """
    Estimate total GPU memory needed for training
    """
    config = {
        "chans": chans,
        "num_pool_layers": num_pool_layers,
        "embed_dim": embed_dim,
        "num_heads": num_heads,
    }
    
    # Model parameters
    model_params = count_model_params(
        chans=chans,
        num_pool_layers=num_pool_layers,
        embed_dim=embed_dim,
    )
    model_params_mb = model_params * 4 / (1024 * 1024)
    
    # Activations
    activations_mb = estimate_activation_memory(
        batch_size=batch_size,
        chans=chans,
        num_pool_layers=num_pool_layers,
        embed_dim=embed_dim,
        img_size=img_size,
    )
    
    # Attention peak memory
    attention_mb = estimate_cross_attention_peak_memory(
        batch_size=batch_size,
        chans=chans,
        num_pool_layers=num_pool_layers,
        embed_dim=embed_dim,
        num_heads=num_heads,
        img_size=img_size,
    )
    
    # Optimizer states (Adam: 2x model params)
    optimizer_mb = model_params_mb * 2
    
    total_mb = model_params_mb + activations_mb + attention_mb + optimizer_mb
    
    return MemoryEstimate(
        config=config,
        model_params_mb=model_params_mb,
        activations_mb=activations_mb,
        attention_mb=attention_mb,
        total_mb=total_mb,
        batch_size=batch_size,
    )


def main():
    """Compare memory for different configurations"""
    
    print("=" * 100)
    print("GPU MEMORY ESTIMATION FOR CrossAttentiveYNet")
    print("=" * 100)
    print("\nAssumptions:")
    print("  - Image size: 160x160")
    print("  - Mixed precision training (float32 for simplicity, actual usage may be lower with AMP)")
    print("  - Optimizer: Adam (2x model params for momentum + variance)")
    print("  - A100 GPU: 80 GB total VRAM")
    print()
    
    # Configuration grid
    configs = [
        # Original (out of memory)
        {"chans": 128, "num_pool_layers": 3, "embed_dim": 256, "num_heads": 4, "batch_size": 32},
        
        # Attempt 1: Halved channels and embed_dim
        {"chans": 64, "num_pool_layers": 3, "embed_dim": 128, "num_heads": 2, "batch_size": 16},
        
        # Further optimizations
        {"chans": 48, "num_pool_layers": 3, "embed_dim": 96, "num_heads": 2, "batch_size": 16},
        {"chans": 32, "num_pool_layers": 3, "embed_dim": 64, "num_heads": 2, "batch_size": 12},
        
        # Reduce pooling layers
        {"chans": 64, "num_pool_layers": 2, "embed_dim": 128, "num_heads": 2, "batch_size": 24},
        
        # Aggressive reduction (minimum viable)
        {"chans": 32, "num_pool_layers": 2, "embed_dim": 64, "num_heads": 1, "batch_size": 8},
    ]
    
    results: List[MemoryEstimate] = []
    for cfg in configs:
        result = estimate_total_memory(**cfg)
        results.append(result)
    
    # Sort by total memory
    results.sort(key=lambda x: x.total_mb)
    
    print(f"{'Config':<70} {'Memory Breakdown':<50}")
    print("-" * 120)
    
    for est in results:
        print(est)
        
        # Add warning/recommendation
        if est.total_mb > 75:
            print(f"  ⚠️  WARNING: May exceed A100 capacity (80GB)")
        elif est.total_mb > 60:
            print(f"  ⚠️  CAUTION: High memory usage, limited headroom")
        elif est.total_mb > 40:
            print(f"  ✓ GOOD: Reasonable memory usage")
        else:
            print(f"  ✓ EXCELLENT: Low memory usage, can increase batch size")
        print()
    
    print("=" * 100)
    print("\nRECOMMENDATION:")
    print(f"  Current config uses: {results[1].total_mb:.1f} MB")
    print(f"  Best balanced config: {results[2].config} uses {results[2].total_mb:.1f} MB")
    print(f"\n  To trade accuracy for speed: Use config with fewer pool_layers (2 instead of 3)")
    print("=" * 100)


if __name__ == "__main__":
    main()
