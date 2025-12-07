#!/usr/bin/env python3
"""
Memory debugging helper - Add to your model to track actual memory usage
"""

import torch
import torch.nn as nn
from typing import Dict, List


class MemoryTracker:
    """Track peak GPU memory usage during forward/backward pass"""
    
    def __init__(self, device: torch.device):
        self.device = device
        self.snapshots: List[Dict] = []
        
    def snapshot(self, name: str) -> None:
        """Record current memory state"""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated(self.device) / (1024**3)  # GB
            reserved = torch.cuda.memory_reserved(self.device) / (1024**3)
            
            self.snapshots.append({
                'name': name,
                'allocated_gb': allocated,
                'reserved_gb': reserved,
            })
    
    def report(self) -> None:
        """Print memory usage report"""
        if not self.snapshots:
            return
            
        print("\n" + "="*70)
        print("GPU MEMORY USAGE REPORT")
        print("="*70)
        print(f"{'Checkpoint':<30} {'Allocated':<15} {'Reserved':<15}")
        print("-"*70)
        
        for snap in self.snapshots:
            print(f"{snap['name']:<30} {snap['allocated_gb']:>6.2f} GB{'':<6} {snap['reserved_gb']:>6.2f} GB")
        
        if self.snapshots:
            peak_allocated = max(s['allocated_gb'] for s in self.snapshots)
            peak_reserved = max(s['reserved_gb'] for s in self.snapshots)
            print("-"*70)
            print(f"{'Peak':<30} {peak_allocated:>6.2f} GB{'':<6} {peak_reserved:>6.2f} GB")
        print("="*70 + "\n")


# Usage example in your training script:
# Add this to src/models/sodiumsr_module.py forward method:
"""
def forward(self, x: torch.Tensor) -> torch.Tensor:
    device = x.device
    tracker = MemoryTracker(device)
    
    tracker.snapshot("input")
    
    # Forward pass
    output = self.net(x)
    
    tracker.snapshot("output")
    tracker.report()
    
    return output
"""


def analyze_model_memory(model: nn.Module, input_shape: tuple = (1, 4, 320, 320)) -> None:
    """
    Analyze memory breakdown of model layers
    """
    print("\n" + "="*70)
    print("MODEL LAYER MEMORY ANALYSIS")
    print("="*70)
    
    device = next(model.parameters()).device
    x = torch.randn(*input_shape, device=device)
    
    # Track layer-by-layer
    layer_memory = {}
    
    def hook_fn(module, input, output):
        name = module.__class__.__name__
        if isinstance(output, torch.Tensor):
            elements = output.numel()
            bytes_used = elements * 4  # float32
            mb = bytes_used / (1024 * 1024)
            
            if name not in layer_memory:
                layer_memory[name] = []
            layer_memory[name].append(mb)
    
    hooks = []
    for module in model.modules():
        hooks.append(module.register_forward_hook(hook_fn))
    
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in hooks:
            h.remove()
    
    print(f"{'Layer Type':<30} {'Count':<10} {'Avg/Peak MB':<15}")
    print("-"*70)
    
    for layer_type, mems in sorted(layer_memory.items(), key=lambda x: max(x[1]), reverse=True):
        count = len(mems)
        avg = sum(mems) / len(mems) if mems else 0
        peak = max(mems) if mems else 0
        print(f"{layer_type:<30} {count:<10} {peak:>6.1f} MB (avg: {avg:>5.1f})")
    
    total_peak = sum(max(mems) for mems in layer_memory.values() if mems)
    print("-"*70)
    print(f"{'TOTAL PEAK ACTIVATION':<40} {total_peak:>6.1f} MB")
    print("="*70 + "\n")


if __name__ == "__main__":
    print("Memory tracking utilities for debugging GPU OOM issues")
    print("\nUsage:")
    print("1. Add MemoryTracker to your training loop")
    print("2. Call tracker.snapshot() at key points")
    print("3. Call tracker.report() to see peak memory")
    print("\nExample:")
    print("""
    from memory_tracker import MemoryTracker
    
    tracker = MemoryTracker(device='cuda:0')
    
    # Before forward pass
    tracker.snapshot("before_forward")
    
    # Forward pass
    output = model(x)
    
    # After forward pass
    tracker.snapshot("after_forward")
    
    # After backward pass
    loss.backward()
    tracker.snapshot("after_backward")
    
    # Print report
    tracker.report()
    """)
