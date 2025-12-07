#!/usr/bin/env python3
"""
Practical solutions for GPU memory in CrossAttentiveYNet training
Includes estimation and optimization strategies
"""

import math


def realistic_attention_memory(
    batch_size: int,
    skip_channels: int,
    embed_dim: int,
    num_heads: int,
    spatial_size: int,
    use_sparse: bool = False,
    use_local_window: int = 0,
) -> float:
    """
    Realistic attention memory with optimizations
    
    Args:
        use_sparse: Use sparse attention (experimental, not in current code)
        use_local_window: Use local windowed attention (e.g., 16, 32, 64 pixels)
    """
    head_dim = embed_dim // num_heads
    N = spatial_size * spatial_size
    
    if use_local_window > 0:
        # Local attention: only attend to nearby tokens
        # Memory scales as (window_size)^2 instead of N^2
        window_area = use_local_window * use_local_window
        attention_elements = batch_size * num_heads * N * window_area
    else:
        # Full attention: quadratic in spatial dimension
        attention_elements = batch_size * num_heads * N * N
    
    # Intermediate tensors (Q, K, V, output)
    query_key_value_elements = batch_size * num_heads * N * head_dim * 3
    
    total_elements = attention_elements + query_key_value_elements
    return total_elements * 4 / (1024 * 1024)


def print_solution(title: str, description: str, configs: list):
    """Print a solution section"""
    print(f"\n{'='*90}")
    print(f"SOLUTION: {title}")
    print(f"{'='*90}")
    print(description)
    print("\nRecommended configurations:")
    for cfg in configs:
        print(f"  • {cfg}")


def main():
    print("\n" + "="*90)
    print("GPU MEMORY OPTIMIZATION FOR CrossAttentiveYNet")
    print("="*90)
    
    print("\n🔍 PROBLEM ANALYSIS:")
    print("-" * 90)
    print("Current error: CUDA out of memory trying to allocate 312 GB")
    print("Root cause: Cross-attention creates huge attention matrices")
    print()
    print("At decoder level 0 (highest resolution 320x320 = 102,400 spatial tokens):")
    print("  - Attention matrix: (batch_size, num_heads, 102400, 102400)")
    print("  - With batch_size=16, num_heads=4: 16 * 4 * 102400 * 102400 * 4 bytes = ~25 GB")
    print("  - This is just ONE level - total exceeds 80 GB A100 limit")
    print()
    
    # Solution 1: Reduce input resolution
    print_solution(
        "SOLUTION 1: Reduce Input/Processing Resolution",
        "Process at lower resolution during cross-attention (fastest fix)",
        [
            "img_size=256 (instead of 320): ~60% memory reduction",
            "img_size=224: ~70% memory reduction", 
            "img_size=192: ~75% memory reduction",
        ]
    )
    
    # Solution 2: Use temporal skip connections (compute less attention)
    print_solution(
        "SOLUTION 2: Selective Cross-Attention (Skip Some Levels)",
        "Only apply cross-attention at coarser levels, not at full resolution",
        [
            "Apply cross-attention only at decoder levels 1-2 (skip level 0)",
            "Apply cross-attention only at levels 2+ (coarest only)",
            "This reduces attention from 3 levels to 1-2 levels",
        ]
    )
    
    # Solution 3: Local windowed attention
    print_solution(
        "SOLUTION 3: Local/Windowed Attention (Code modification needed)",
        "Replace full attention with local windowed attention (N^2 -> N*W^2 complexity)",
        [
            "window_size=32: Each token only attends to 32x32 local region",
            "window_size=64: Local region 64x64",
            "Memory reduction: 102k*102k -> 102k*4k = 40x reduction at level 0",
            "⚠️ Requires modifying CrossAttentionModule.forward()",
        ]
    )
    
    # Solution 4: Combined approach (recommended)
    print_solution(
        "SOLUTION 4: RECOMMENDED - Combined Approach",
        "Combine multiple strategies for best results",
        [
            "Set img_size=256 in data config (25% resolution reduction)",
            "chans=48, embed_dim=96, num_heads=2, batch_size=12",
            "Apply cross-attention only at levels 1-2 (skip finest resolution)",
            "Use gradient checkpointing (PyTorch Lightning feature)",
            "Use mixed precision (AMP) - already available",
        ]
    )
    
    print("\n" + "="*90)
    print("IMMEDIATE ACTION: Quick fixes to try")
    print("="*90)
    
    print("\n1️⃣ EASIEST FIX - Reduce image size in data config:")
    print("   Update: configs/data/nasr.yaml")
    print("   Add: target_size: 256  # Instead of 320")
    print()
    print("2️⃣ INTERMEDIATE FIX - Selective cross-attention:")
    print("   Modify: src/models/components/ynet_pls_ca.py")
    print("   In Decoder.forward(), only apply cross_attention_modules[i]")
    print("   if i >= 1  # Skip finest resolution (level 0)")
    print()
    print("3️⃣ AGGRESSIVE FIX - Local windowed attention:")
    print("   Modify: CrossAttentionModule to use local attention")
    print("   def forward(self, f_Y, f_X, window_size=32):")
    print("       # Only attend within local window around each token")
    print()
    
    print("\n" + "="*90)
    print("MEMORY ESTIMATES WITH FIXES")
    print("="*90)
    
    scenarios = [
        ("Original (OOM)", 320, 1.0, False),
        ("Reduced resolution (256)", 256, 1.0, False),
        ("Reduced resolution (192)", 192, 1.0, False),
        ("Skip level 0 (no attention at 320x320)", 320, 1.0, True),
        ("192x192 + skip level 0", 192, 1.0, True),
    ]
    
    print(f"\n{'Scenario':<35} {'Attention Mem':<20} {'Status':<15}")
    print("-" * 70)
    
    # Estimate for decoder level 0 attention (the memory peak)
    batch_size = 16
    skip_channels = 1024  # 8 * 128 at level 0 with chans=128
    embed_dim = 128
    num_heads = 2
    
    for desc, img_size, factor, skip_level0 in scenarios:
        spatial_size = img_size // (2 ** 3)  # Decoder level 0
        
        if skip_level0:
            # Use level 1 spatial size instead (4x smaller)
            spatial_size = img_size // (2 ** 4)
            mem = realistic_attention_memory(batch_size, skip_channels, embed_dim, num_heads, spatial_size)
            status = "✓ OK" if mem < 20000 else "⚠️ Watch"
        else:
            mem = realistic_attention_memory(batch_size, skip_channels, embed_dim, num_heads, spatial_size)
            status = "✓ OK" if mem < 20000 else "❌ OOM" if mem > 60000 else "⚠️ High"
        
        print(f"{desc:<35} {mem:>10.0f} MB{' '*7} {status:<15}")
    
    print("\n" + "="*90)
    print("RECOMMENDED CONFIGURATION FOR A100 (IMMEDIATE)")
    print("="*90)
    print("""
configs/experiment/ynet_pls_ca.yaml:
  data:
    batch_size: 12
    target_size: 256  # Add this if using image resizing
  
  model:
    net:
      chans: 48
      num_pool_layers: 3
      embed_dim: 96
      num_heads: 2

Then modify src/models/components/ynet_pls_ca.py decoder forward():
  # Skip cross-attention at finest resolution to save memory
  if i >= 1:  # Only apply at levels 1, 2 (not level 0)
      attended_x = self.cross_attention_modules[i](skip_y, skip_x)
  else:
      attended_x = skip_x  # Use skip connection directly without attention
    """)
    
    print("="*90)


if __name__ == "__main__":
    main()
