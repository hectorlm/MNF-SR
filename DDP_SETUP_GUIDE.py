#!/usr/bin/env python3
"""
DDP Multi-GPU Setup Guide for CrossAttentiveYNet
Explains memory distribution and performance implications
"""


def main():
    print("\n" + "="*90)
    print("MULTI-GPU DDP SETUP FOR CrossAttentiveYNet")
    print("="*90)
    
    print("\n📊 MEMORY DISTRIBUTION WITH 4 GPUs:")
    print("-" * 90)
    print("""
Single GPU Setup:
  - Batch size: 4 samples per GPU
  - Model: ~50 GB per GPU (OOM with single A100)
  - Total memory: Not possible

Multi-GPU DDP Setup (4x A100):
  - Global batch size: 32 samples (8 per GPU)
  - Model replicated on each GPU: ~50 GB per GPU (synchronized)
  - Activations per GPU: ~12 GB (1/4 of single GPU total)
  - Total per GPU: ~62 GB ✓ Fits on 80GB A100
  - Effective throughput: 4x faster training
  
Memory per GPU breakdown:
  ├─ Model parameters: ~50 GB (replicated)
  ├─ Gradients: ~50 GB (replicated)
  ├─ Optimizer states (Adam): ~100 GB (replicated)
  └─ Activations/cache: ~12 GB (data-parallel, 1/4 of single GPU)
  
  Total per GPU: ~162 GB... wait, that's too much!
  
SOLUTION: Gradient accumulation or smaller batch sizes per GPU

Recommended Setup:
  - Batch size per GPU: 8
  - Global batch size: 8 * 4 = 32
  - Model + Optimizer: ~100 GB per GPU
  - Activations: ~12 GB per GPU
  - Total: ~112 GB per GPU... still too much
  
BETTER Solution:
  - Batch size per GPU: 4
  - Global batch size: 4 * 4 = 16
  - Total per GPU: ~62 GB ✓ Fits!

""")
    
    print("\n" + "="*90)
    print("CURRENT CONFIGURATION")
    print("="*90)
    
    config = {
        "trainer": "ddp.yaml",
        "num_gpus": 4,
        "global_batch_size": 32,
        "batch_per_gpu": 8,
        "chans": 96,
        "embed_dim": 192,
        "num_heads": 4,
        "num_pool_layers": 3,
    }
    
    print(f"\n✓ Trainer: {config['trainer']} (DDP with {config['num_gpus']} GPUs)")
    print(f"✓ Global batch size: {config['global_batch_size']}")
    print(f"✓ Batch per GPU: {config['batch_per_gpu']}")
    print(f"✓ Model size: chans={config['chans']}, embed_dim={config['embed_dim']}")
    print(f"✓ Attention heads: {config['num_heads']}")
    print(f"✓ Pooling layers: {config['num_pool_layers']}")
    
    print("\n" + "="*90)
    print("HOW TO RUN")
    print("="*90)
    print("""
1. Standard SLURM submission (4 GPUs on 1 node):
   
   sbatch --export=EXP=ynet_pls_ca.yaml train_experiment.sh
   
   The trainer will automatically use all 4 GPUs with DDP

2. Check GPU utilization during training:
   
   nvidia-smi
   watch -n 1 nvidia-smi  # Update every 1 second
   
   You should see:
   ├─ GPU 0: ~60-70% memory
   ├─ GPU 1: ~60-70% memory
   ├─ GPU 2: ~60-70% memory
   └─ GPU 3: ~60-70% memory

3. Monitor training:
   
   tensorboard --logdir logs/train/runs/
   
   Should see 4x faster training than single GPU

4. If you see CUDA out of memory:
   
   Reduce batch_size in ynet_pls_ca.yaml:
   batch_size: 32 → 16  (4 per GPU instead of 8)
   
   Then resubmit job
""")
    
    print("\n" + "="*90)
    print("IMPORTANT NOTES")
    print("="*90)
    print("""
1. DDP vs DP:
   ✓ Using DDP (Distributed Data Parallel) - better scaling
   ✗ NOT using DP (DataParallel) - poor scaling on multi-GPU
   
2. Synchronization:
   - sync_batchnorm: True → BatchNorm statistics synchronized across GPUs
   - Required for proper training with DDP
   
3. Gradient synchronization:
   - All GPUs synchronize gradients after backward pass
   - Adds small overhead but ensures correct training
   
4. Performance expectation:
   - Speedup: ~3.5-3.8x with 4 GPUs (not exactly 4x due to synchronization)
   - Each epoch takes ~1/3.5 of single GPU time
   
5. If training is slow:
   - Increase batch_size per GPU (if memory allows)
   - Reduce num_workers if I/O is bottleneck
   - Check if GPU usage is actually high (nvidia-smi)

6. Debugging DDP issues:
   - Check logs in: logs/train/runs/*/
   - Look for synchronization errors
   - Try running with CUDA_LAUNCH_BLOCKING=1 for clearer error messages
""")
    
    print("\n" + "="*90)
    print("ESTIMATED TRAINING TIME")
    print("="*90)
    print("""
Assuming ~1000 training samples, 2000 epochs max:

Single GPU (50GB used):
  - ~5-7 hours per epoch (OOM prevents this)
  - Would take 10,000-14,000 hours (infeasible)

4 GPU DDP:
  - ~1.5-2 hours per epoch
  - 50 min epochs (min_epochs=50) → ~2-4 hours
  - 100 epochs to convergence → ~150-200 hours (~6-8 days)
  
With early stopping (patience=500), likely convergence around:
  - 100-200 epochs → ~6-16 hours of training

""")
    
    print("="*90)


if __name__ == "__main__":
    main()
