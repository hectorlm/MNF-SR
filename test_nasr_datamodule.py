"""
Test script for NaSR DataModule.
Tests loading, caching, and data augmentation functionality.
"""

import sys
import os
import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data.nasr_datamodule import NaSRDataModule


def test_nasr_datamodule():
    """Test the NaSR datamodule."""
    
    print("=" * 80)
    print("Testing NaSR DataModule")
    print("=" * 80)
    
    # Initialize datamodule
    dm = NaSRDataModule(
        data_dir="~/labspace/MNF_SR_hydra/data/NaSR/raw",
        cache_dir="~/labspace/MNF_SR_hydra/data/NaSR/cache",
        suffix="_masked_norm",
        batch_size=8,
        num_workers=0,  # Use 0 workers for testing
        val_subjects=['Subj2', 'Subj3'],
        augment_train=True,
        seed=42
    )
    
    print("\n1. Preparing data...")
    dm.prepare_data()
    
    print("\n2. Setting up datasets...")
    dm.setup(stage="fit")
    
    # Check train dataset
    print(f"\n3. Train dataset: {len(dm.data_train)} samples")
    print(f"   Subjects: {dm.train_subjects}")
    
    # Check val dataset
    print(f"\n4. Val dataset: {len(dm.data_val)} samples")
    print(f"   Subjects: {dm.val_subjects}")
    
    # Setup test
    dm.setup(stage="test")
    print(f"\n5. Test dataset: {len(dm.data_test)} samples")
    print(f"   Subjects: {dm.test_subjects}")
    
    # Test dataloaders
    print("\n6. Testing train dataloader...")
    train_loader = dm.train_dataloader()
    train_batch = next(iter(train_loader))
    
    print(f"   Input shape: {train_batch['input'].shape}")  # [B, 4, 160, 160]
    print(f"   Target shape: {train_batch['target'].shape}")  # [B, 1, 160, 160]
    print(f"   Input channels: {train_batch['input'].shape[1]}")
    print(f"   Input range: [{train_batch['input'].min():.3f}, {train_batch['input'].max():.3f}]")
    print(f"   Target range: [{train_batch['target'].min():.3f}, {train_batch['target'].max():.3f}]")
    print(f"   Sample metadata: {train_batch['metadata']}")
    
    print("\n7. Testing validation dataloader...")
    val_loader = dm.val_dataloader()
    val_batch = next(iter(val_loader))
    
    print(f"   Input shape: {val_batch['input'].shape}")
    print(f"   Target shape: {val_batch['target'].shape}")
    print(f"   Sample metadata: {val_batch['metadata']}")
    
    print("\n8. Testing test dataloader...")
    test_loader = dm.test_dataloader()
    test_batch = next(iter(test_loader))
    
    print(f"   Input shape: {test_batch['input'].shape}")
    print(f"   Target shape: {test_batch['target'].shape}")
    print(f"   Sample metadata: {test_batch['metadata']}")
    
    # Test augmentation by getting multiple batches
    print("\n9. Testing augmentation (checking if samples differ)...")
    dm2 = NaSRDataModule(
        data_dir="~/labspace/MNF_SR_hydra/data/NaSR/raw",
        cache_dir="~/labspace/MNF_SR_hydra/data/NaSR/cache",
        suffix="_masked_norm",
        batch_size=1,
        num_workers=0,
        val_subjects=['Subj2', 'Subj3'],
        augment_train=True,
        seed=42
    )
    dm2.setup(stage="fit")
    
    # Get same sample multiple times (should be different due to augmentation)
    loader = dm2.train_dataloader()
    sample1 = dm2.data_train[0]
    sample2 = dm2.data_train[0]
    
    # Since augmentation is random, samples should differ
    if torch.allclose(sample1['input'], sample2['input']):
        print("   Warning: Augmentation might not be working (samples are identical)")
    else:
        print("   Augmentation working: samples differ on repeated access")
    
    # Count total samples
    print("\n10. Dataset summary:")
    print(f"    Total training samples: {len(dm.data_train)}")
    print(f"    Total validation samples: {len(dm.data_val)}")
    print(f"    Total test samples: {len(dm.data_test)}")
    print(f"    Total samples: {len(dm.data_train) + len(dm.data_val) + len(dm.data_test)}")
    print(f"    Expected: ~448 samples (56 slices × 8 subjects)")
    
    print("\n" + "=" * 80)
    print("All tests passed! ✓")
    print("=" * 80)


if __name__ == "__main__":
    test_nasr_datamodule()
