#!/usr/bin/env python
"""Quick test to verify the collate_fn fix works."""

import torch
from src.data.nasr_datamodule import NaSRDataModule

# Create datamodule
dm = NaSRDataModule(
    data_dir="~/labspace/MNF_SR_hydra/data/NaSR/raw",
    cache_dir="~/labspace/MNF_SR_hydra/data/NaSR/cache",
    suffix="_masked_norm",
    batch_size=4,
    num_workers=0,  # Use 0 for quick test
    val_subjects=["Subj2", "Subj3"],
    normalization_method="standardize"
)

# Setup and get test dataloader
dm.setup(stage="test")
test_loader = dm.test_dataloader()

print("Testing collate_fn fix...")
print(f"Test dataset size: {len(dm.data_test)} samples")

# Get one batch
for batch in test_loader:
    inputs, targets, metadata_list = batch
    print(f"\n✅ Batch loaded successfully!")
    print(f"   Inputs shape: {inputs.shape}")
    print(f"   Targets shape: {targets.shape}")
    print(f"   Metadata type: {type(metadata_list)}")
    print(f"   Metadata length: {len(metadata_list)}")
    print(f"   First metadata: {metadata_list[0]}")
    
    # Test that we can access metadata like in _save_predictions
    for i in range(len(metadata_list)):
        metadata = metadata_list[i]
        subject = metadata.get('subject', 'unknown')
        slice_idx = metadata.get('slice', i)
        filename_stem = f"{subject}_slice{slice_idx:03d}"
        print(f"   [{i}] {filename_stem}")
    
    print("\n✅ All metadata accessed successfully!")
    break

print("\n🎉 collate_fn fix is working correctly!")
