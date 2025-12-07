# NaSR DataModule

## Overview

The NaSR (Sodium Super Resolution) DataModule is designed for training 2D neural networks on multi-channel sodium MRI super-resolution tasks. It loads NIfTI files from 8 subjects, each containing 4 input channels and 1 target channel.

## Dataset Structure

### Data Organization
```
data/NaSR/raw/
├── Subj1/
│   ├── PD_masked.nii
│   ├── PD_masked_norm.nii
│   ├── T1_masked.nii
│   ├── T1_masked_norm.nii
│   ├── T2_masked.nii
│   ├── T2_masked_norm.nii
│   ├── rNa_lr_masked.nii
│   ├── rNa_lr_masked_norm.nii
│   ├── rNa_hr_registered_masked.nii
│   └── rNa_hr_registered_masked_norm.nii
├── Subj2/
│   └── ... (same structure)
...
└── Subj8/
    └── ... (same structure)
```

### Image Specifications
- **Volume dimensions**: 56 × 160 × 160 (slices × height × width)
- **Input channels** (4):
  1. PD (Proton Density)
  2. T1 (T1-weighted MRI)
  3. T2 (T2-weighted MRI)
  4. rNa_lr (Low-resolution sodium image)
- **Target channel** (1):
  - rNa_hr_registered (High-resolution sodium image)

### Data Format
- Each 3D volume is split into **56 2D slices** along the first dimension
- Each slice has dimensions: 160 × 160
- Input tensor shape: `[4, 160, 160]` (4 channels)
- Target tensor shape: `[1, 160, 160]` (1 channel)

## Dataset Splits

The datamodule automatically splits the 8 subjects as follows:

- **Test Set**: Subj1 (hold-out for final evaluation)
- **Validation Set**: Subj2, Subj3 (default, configurable)
- **Training Set**: Subj4, Subj5, Subj6, Subj7, Subj8

### Sample Distribution
- Training: 280 samples (5 subjects × 56 slices)
- Validation: 112 samples (2 subjects × 56 slices)
- Test: 56 samples (1 subject × 56 slices)
- **Total: 448 samples**

## Data Augmentation

To address the small dataset size, the following augmentation strategies are applied **only to the training set**:

1. **Geometric Transformations**:
   - Random horizontal flips (50% probability)
   - Random vertical flips (50% probability)
   - Random 90° rotations (0°, 90°, 180°, 270°)

2. **Intensity Augmentations** (applied to input only, not target):
   - Random Gaussian noise (up to 2% std, 50% probability)
   - Random brightness adjustment (×0.8 to ×1.2, 50% probability)
   - Random contrast adjustment (×0.8 to ×1.2, 50% probability)

All augmentations are applied consistently across all input channels and the target to maintain spatial correspondence.

## Usage

### Basic Usage with Hydra

```yaml
# configs/data/nasr.yaml
_target_: src.data.nasr_datamodule.NaSRDataModule
data_dir: ~/labspace/MNF_SR_hydra/data/NaSR/raw
cache_dir: ~/labspace/MNF_SR_hydra/data/NaSR/cache
suffix: "_masked_norm"
batch_size: 16
num_workers: 4
pin_memory: True
val_subjects:
  - Subj2
  - Subj3
augment_train: True
seed: 42
```

### Direct Python Usage

```python
from src.data.nasr_datamodule import NaSRDataModule

# Initialize datamodule
dm = NaSRDataModule(
    data_dir="~/labspace/MNF_SR_hydra/data/NaSR/raw",
    cache_dir="~/labspace/MNF_SR_hydra/data/NaSR/cache",
    suffix="_masked_norm",  # or "_masked"
    batch_size=16,
    num_workers=4,
    pin_memory=True,
    val_subjects=['Subj2', 'Subj3'],
    augment_train=True,
    seed=42
)

# Prepare and setup
dm.prepare_data()
dm.setup(stage="fit")

# Get dataloaders
train_loader = dm.train_dataloader()
val_loader = dm.val_dataloader()
test_loader = dm.test_dataloader()

# Iterate over batches
for batch in train_loader:
    inputs = batch['input']    # Shape: [B, 4, 160, 160]
    targets = batch['target']  # Shape: [B, 1, 160, 160]
    metadata = batch['metadata']  # Dict with 'subject' and 'slice'
    # ... train your model
```

### Training with PyTorch Lightning

```python
import lightning as L
from src.data.nasr_datamodule import NaSRDataModule

# Initialize datamodule
datamodule = NaSRDataModule(
    batch_size=16,
    augment_train=True
)

# Initialize trainer
trainer = L.Trainer(
    max_epochs=100,
    accelerator="gpu",
    devices=1
)

# Train model
trainer.fit(model, datamodule=datamodule)

# Test on hold-out set (Subj1)
trainer.test(model, datamodule=datamodule)
```

## Configuration Parameters

### Data Paths
- `data_dir`: Path to raw NIfTI files (default: `~/labspace/MNF_SR_hydra/data/NaSR/raw`)
- `cache_dir`: Path for caching processed data (default: `~/labspace/MNF_SR_hydra/data/NaSR/cache`)
- `suffix`: File suffix, either `"_masked"` or `"_masked_norm"` (recommended: `"_masked_norm"`)

### DataLoader Settings
- `batch_size`: Number of samples per batch (default: 16)
- `num_workers`: Number of worker processes for data loading (default: 4)
- `pin_memory`: Pin memory for faster GPU transfer (default: True)

### Dataset Splits
- `val_subjects`: List of subject IDs for validation (default: `['Subj2', 'Subj3']`)
- Test subjects are always `['Subj1']` (fixed hold-out)
- Training subjects are automatically determined (remaining subjects)

### Augmentation
- `augment_train`: Apply augmentation to training data (default: True)
- `seed`: Random seed for reproducibility (default: 42)

## Caching

The datamodule automatically caches processed data to speed up subsequent runs:

- Cache location: `{cache_dir}/{split}/nasr_cache_{subjects}_{suffix}.pkl`
- Cached data includes: input tensors, target tensors, and metadata
- Cache is automatically regenerated if source files change

To clear cache:
```bash
rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*
```

## Testing

Run the test script to verify the datamodule:

```bash
module load miniconda3/gpu/4.9.2 gcc12/12.2.0
conda activate envNA
cd ~/labspace/MNF_SR_hydra
python test_nasr_datamodule.py
```

Expected output:
```
Testing NaSR DataModule
================================================================================
Subject split:
  Train: ['Subj4', 'Subj5', 'Subj6', 'Subj7', 'Subj8']
  Val: ['Subj2', 'Subj3']
  Test: ['Subj1']

Train dataset: 280 samples
Val dataset: 112 samples
Test dataset: 56 samples
Total samples: 448

All tests passed! ✓
```

## Batch Structure

Each batch returned by the dataloader is a dictionary with:

```python
{
    'input': torch.Tensor,    # Shape: [B, 4, 160, 160]
                              # 4 channels: PD, T1, T2, rNa_lr
    'target': torch.Tensor,   # Shape: [B, 1, 160, 160]
                              # 1 channel: rNa_hr
    'metadata': {
        'subject': List[str], # Subject IDs, e.g., ['Subj4', 'Subj5', ...]
        'slice': torch.Tensor # Slice indices, e.g., tensor([31, 42, ...])
    }
}
```

## Implementation Details

### Normalization
- Each channel is normalized independently to [0, 1] range
- Formula: `(x - min) / (max - min)`
- NaN and Inf values are replaced with 0

### Memory Efficiency
- Caching reduces repeated I/O operations
- Data is loaded as float32 tensors
- Efficient batch loading with PyTorch DataLoader

### Reproducibility
- Fixed random seed for dataset splits
- Deterministic augmentation with seed parameter
- Cache ensures consistent data across runs

## Model Compatibility

This datamodule is compatible with any PyTorch model that accepts:
- **Input**: 4-channel images of size 160×160
- **Output**: 1-channel images of size 160×160 (same resolution) or higher

Example architectures:
- U-Net with 4 input channels
- EDSR with multi-channel input
- Custom CNN architectures
- Attention-based models

## Tips for Small Datasets

Given the limited dataset size (448 samples), consider:

1. **Strong augmentation**: Already implemented in the datamodule
2. **Early stopping**: Monitor validation loss to prevent overfitting
3. **Regularization**: Use dropout, weight decay, or other regularization techniques
4. **Transfer learning**: Pre-train on related tasks if possible
5. **Cross-validation**: Rotate validation subjects for more robust evaluation
6. **Ensemble methods**: Train multiple models with different splits

## Customization

### Changing Validation Subjects

```python
dm = NaSRDataModule(
    val_subjects=['Subj3', 'Subj4'],  # Different validation split
    # ... other parameters
)
# Training will automatically use remaining subjects: Subj2, Subj5, Subj6, Subj7, Subj8
```

### Using Non-Normalized Data

```python
dm = NaSRDataModule(
    suffix="_masked",  # Use non-normalized files
    # ... other parameters
)
```

### Adjusting Batch Size for GPU Memory

```python
# For limited GPU memory
dm = NaSRDataModule(batch_size=8)

# For high-end GPUs
dm = NaSRDataModule(batch_size=32)
```

## Troubleshooting

### Issue: Out of Memory
- **Solution**: Reduce `batch_size` or set `num_workers=0`

### Issue: Slow data loading
- **Solution**: Increase `num_workers` (4-8) and ensure `pin_memory=True`

### Issue: NaN values in data
- **Solution**: The datamodule handles NaN/Inf automatically; check source files

### Issue: Cache not updating
- **Solution**: Delete cache directory: `rm -rf data/NaSR/cache/*`

## Citation

If you use this datamodule in your research, please cite appropriately and acknowledge the data source.

## Contact

For questions or issues, please contact the repository maintainer.
