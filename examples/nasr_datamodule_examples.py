"""
Quick Start Guide for NaSR DataModule
=====================================

This script demonstrates common usage patterns for the NaSR datamodule.
"""

from src.data.nasr_datamodule import NaSRDataModule
import lightning as L


# ============================================================================
# 1. BASIC USAGE
# ============================================================================

def basic_usage():
    """Most common setup with default parameters."""
    dm = NaSRDataModule(
        batch_size=16,
        augment_train=True,
    )
    
    dm.prepare_data()
    dm.setup()
    
    return dm


# ============================================================================
# 2. CUSTOM VALIDATION SPLIT
# ============================================================================

def custom_validation_split():
    """Use different subjects for validation."""
    dm = NaSRDataModule(
        batch_size=16,
        val_subjects=['Subj3', 'Subj4'],  # Different from default
        augment_train=True,
    )
    
    dm.prepare_data()
    dm.setup()
    
    print(f"Training subjects: {dm.train_subjects}")
    print(f"Validation subjects: {dm.val_subjects}")
    print(f"Test subjects: {dm.test_subjects}")
    
    return dm


# ============================================================================
# 3. TRAINING LOOP EXAMPLE
# ============================================================================

def training_example(model):
    """Complete training example with PyTorch Lightning."""
    
    # Initialize datamodule
    datamodule = NaSRDataModule(
        batch_size=16,
        num_workers=4,
        augment_train=True,
    )
    
    # Initialize trainer
    trainer = L.Trainer(
        max_epochs=100,
        accelerator="gpu",
        devices=1,
        gradient_clip_val=1.0,
        log_every_n_steps=10,
    )
    
    # Train
    trainer.fit(model, datamodule=datamodule)
    
    # Test on hold-out set
    trainer.test(model, datamodule=datamodule)
    
    return trainer


# ============================================================================
# 4. MANUAL TRAINING LOOP (Pure PyTorch)
# ============================================================================

def manual_training_loop(model, optimizer, criterion, device='cuda'):
    """Manual training loop without Lightning."""
    
    dm = NaSRDataModule(batch_size=16)
    dm.setup()
    
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    
    # Training loop
    model.train()
    for epoch in range(100):
        train_loss = 0.0
        
        for batch in train_loader:
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['input'].to(device)
                targets = batch['target'].to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        
        print(f"Epoch {epoch}: Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Val Loss: {val_loss/len(val_loader):.4f}")
        
        model.train()


# ============================================================================
# 5. INFERENCE ON TEST SET
# ============================================================================

def inference_on_test_set(model, device='cuda'):
    """Run inference on the hold-out test set (Subj1)."""
    
    dm = NaSRDataModule(batch_size=1)
    dm.setup(stage='test')
    
    test_loader = dm.test_dataloader()
    
    model.eval()
    results = []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            metadata = batch['metadata']
            
            # Forward pass
            outputs = model(inputs)
            
            # Store results
            results.append({
                'input': inputs.cpu(),
                'output': outputs.cpu(),
                'target': targets.cpu(),
                'subject': metadata['subject'],
                'slice': metadata['slice'],
            })
    
    return results


# ============================================================================
# 6. VISUALIZE BATCH
# ============================================================================

def visualize_batch():
    """Visualize a batch of data."""
    import matplotlib.pyplot as plt
    
    dm = NaSRDataModule(batch_size=4)
    dm.setup()
    
    train_loader = dm.train_dataloader()
    batch = next(iter(train_loader))
    
    inputs = batch['input']  # [4, 4, 160, 160]
    targets = batch['target']  # [4, 1, 160, 160]
    
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    
    for i in range(4):
        # Plot 4 input channels
        for c in range(4):
            axes[i, c].imshow(inputs[i, c], cmap='gray')
            axes[i, c].set_title(f"Input Ch {c+1}")
            axes[i, c].axis('off')
        
        # Plot target (twice for visual balance)
        axes[i, 4].imshow(targets[i, 0], cmap='gray')
        axes[i, 4].set_title("Target (HR)")
        axes[i, 4].axis('off')
        
        # Plot one input channel for comparison
        axes[i, 5].imshow(inputs[i, 3], cmap='gray')  # rNa_lr
        axes[i, 5].set_title("Input rNa_lr")
        axes[i, 5].axis('off')
    
    plt.tight_layout()
    plt.savefig('nasr_batch_visualization.png', dpi=150, bbox_inches='tight')
    print("Saved visualization to nasr_batch_visualization.png")


# ============================================================================
# 7. CHECK AUGMENTATION
# ============================================================================

def check_augmentation():
    """Verify that augmentation is working."""
    import matplotlib.pyplot as plt
    
    dm = NaSRDataModule(batch_size=1, augment_train=True)
    dm.setup()
    
    # Get the same sample multiple times
    samples = [dm.data_train[0] for _ in range(9)]
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    for i, sample in enumerate(samples):
        row = i // 3
        col = i % 3
        
        # Show first input channel
        axes[row, col].imshow(sample['input'][0], cmap='gray')
        axes[row, col].set_title(f"Augmented {i+1}")
        axes[row, col].axis('off')
    
    plt.suptitle("Same sample with different augmentations")
    plt.tight_layout()
    plt.savefig('nasr_augmentation_check.png', dpi=150, bbox_inches='tight')
    print("Saved augmentation check to nasr_augmentation_check.png")


# ============================================================================
# 8. DATASET STATISTICS
# ============================================================================

def compute_statistics():
    """Compute dataset statistics."""
    import torch
    
    dm = NaSRDataModule(batch_size=32)
    dm.setup()
    
    train_loader = dm.train_dataloader()
    
    # Compute mean and std for each channel
    input_sum = torch.zeros(4)
    input_sq_sum = torch.zeros(4)
    target_sum = 0.0
    target_sq_sum = 0.0
    count = 0
    
    for batch in train_loader:
        inputs = batch['input']
        targets = batch['target']
        
        batch_size = inputs.size(0)
        count += batch_size * 160 * 160
        
        for c in range(4):
            input_sum[c] += inputs[:, c].sum()
            input_sq_sum[c] += (inputs[:, c] ** 2).sum()
        
        target_sum += targets.sum()
        target_sq_sum += (targets ** 2).sum()
    
    input_mean = input_sum / count
    input_std = torch.sqrt(input_sq_sum / count - input_mean ** 2)
    
    target_mean = target_sum / count
    target_std = torch.sqrt(target_sq_sum / count - target_mean ** 2)
    
    print("Dataset Statistics (Training Set):")
    print(f"\nInput channels:")
    channels = ['PD', 'T1', 'T2', 'rNa_lr']
    for i, ch in enumerate(channels):
        print(f"  {ch}: mean={input_mean[i]:.4f}, std={input_std[i]:.4f}")
    
    print(f"\nTarget (rNa_hr): mean={target_mean:.4f}, std={target_std:.4f}")


# ============================================================================
# 9. HYDRA CONFIG USAGE
# ============================================================================

"""
To use with Hydra config:

1. Create config file: configs/data/nasr.yaml
   (already created in the setup)

2. In your training script:
   
   import hydra
   from omegaconf import DictConfig
   
   @hydra.main(config_path="configs", config_name="train", version_base=None)
   def main(cfg: DictConfig):
       # Hydra automatically instantiates the datamodule
       datamodule = hydra.utils.instantiate(cfg.data)
       
       # Use it
       datamodule.setup()
       train_loader = datamodule.train_dataloader()
       ...

3. Run with different configs:
   
   python train.py data=nasr
   
   # Override parameters:
   python train.py data=nasr data.batch_size=32 data.augment_train=False
"""


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="NaSR DataModule Examples")
    parser.add_argument('--example', type=str, default='basic',
                       choices=['basic', 'custom_split', 'visualize', 
                               'augmentation', 'stats'],
                       help='Which example to run')
    
    args = parser.parse_args()
    
    if args.example == 'basic':
        print("Running basic usage example...")
        dm = basic_usage()
        print(f"✓ Loaded {len(dm.data_train)} training samples")
        print(f"✓ Loaded {len(dm.data_val)} validation samples")
        print(f"✓ Loaded {len(dm.data_test)} test samples")
    
    elif args.example == 'custom_split':
        print("Running custom split example...")
        dm = custom_validation_split()
    
    elif args.example == 'visualize':
        print("Running visualization example...")
        visualize_batch()
    
    elif args.example == 'augmentation':
        print("Running augmentation check...")
        check_augmentation()
    
    elif args.example == 'stats':
        print("Computing dataset statistics...")
        compute_statistics()
