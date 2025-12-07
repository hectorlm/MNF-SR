# NaSR DataModule - Summary

## What Was Created

I've successfully created a complete PyTorch Lightning DataModule for your sodium super-resolution project with the following components:

### 1. **Main DataModule** (`src/data/nasr_datamodule.py`)
   - Full-featured Lightning DataModule for loading NIfTI files
   - Handles 4 input channels (PD, T1, T2, rNa_lr) and 1 target (rNa_hr)
   - Extracts 2D slices from 3D volumes (56 slices per subject)
   - Implements comprehensive data augmentation
   - Automatic caching for faster subsequent runs

### 2. **Configuration File** (`configs/data/nasr.yaml`)
   - Hydra-compatible configuration
   - Easy parameter tuning without code changes
   - Default settings optimized for your dataset

### 3. **Test Script** (`test_nasr_datamodule.py`)
   - Validates datamodule functionality
   - Tests all three splits (train/val/test)
   - Verifies augmentation is working
   - **Test Results**: ✓ All tests passed!

### 4. **Documentation** (`docs/NASR_DATAMODULE.md`)
   - Comprehensive guide with examples
   - Usage patterns and best practices
   - Troubleshooting tips
   - Configuration reference

### 5. **Examples** (`examples/nasr_datamodule_examples.py`)
   - Multiple usage examples
   - Training loop templates
   - Visualization utilities
   - Statistics computation

## Dataset Configuration

### Subject Splits (Fixed)
```
Test Set     (Hold-out): Subj1                    →  56 samples
Validation Set:          Subj2, Subj3             → 112 samples  
Training Set:            Subj4, Subj5, Subj6,     → 280 samples
                         Subj7, Subj8             
────────────────────────────────────────────────────────────────
TOTAL:                   8 subjects               → 448 samples
```

### Data Specifications
- **Input**: 4 channels × 160×160 pixels
  - Channel 0: PD (Proton Density)
  - Channel 1: T1 (T1-weighted MRI)
  - Channel 2: T2 (T2-weighted MRI)
  - Channel 3: rNa_lr (Low-resolution sodium)
- **Target**: 1 channel × 160×160 pixels
  - rNa_hr_registered (High-resolution sodium)
- **Normalization**: [0, 1] range per channel
- **File suffix**: `_masked_norm` (recommended) or `_masked`

## Data Augmentation Strategy

Given the small dataset (448 samples), I implemented aggressive augmentation for training:

### Geometric Augmentations (Applied consistently to input + target)
- ✓ Random horizontal flips (50% probability)
- ✓ Random vertical flips (50% probability)  
- ✓ Random 90° rotations (0°, 90°, 180°, 270°)

### Intensity Augmentations (Input only)
- ✓ Gaussian noise (up to 2% std, 50% probability)
- ✓ Brightness adjustment (0.8-1.2×, 50% probability)
- ✓ Contrast adjustment (0.8-1.2×, 50% probability)

**Result**: Effectively ~5-10× more diverse training samples

## Quick Start

### 1. Test the DataModule
```bash
module load miniconda3/gpu/4.9.2 gcc12/12.2.0
conda activate envNA
cd ~/labspace/MNF_SR_hydra
python test_nasr_datamodule.py
```

### 2. Use in Your Training Script
```python
from src.data.nasr_datamodule import NaSRDataModule

# Initialize
dm = NaSRDataModule(
    batch_size=16,
    augment_train=True,
)

# Setup and get dataloaders
dm.setup()
train_loader = dm.train_dataloader()
val_loader = dm.val_dataloader()
test_loader = dm.test_dataloader()

# Train your model
for batch in train_loader:
    inputs = batch['input']    # [B, 4, 160, 160]
    targets = batch['target']  # [B, 1, 160, 160]
    # ... your training code
```

### 3. Use with Hydra Config
```bash
# In your training script, specify:
python train.py data=nasr model=your_model

# Override parameters:
python train.py data=nasr data.batch_size=32 data.augment_train=False
```

## Key Features

### ✓ Automated Subject Splits
- Fixed hold-out test set (Subj1)
- Configurable validation subjects
- Automatic training set assignment

### ✓ Intelligent Caching
- First run: Loads and caches NIfTI files (~5 seconds)
- Subsequent runs: Instant loading from cache
- Cache location: `data/NaSR/cache/{split}/`

### ✓ Data Augmentation
- Only applied to training (not val/test)
- Spatially consistent across channels
- Reproducible with seed parameter

### ✓ Memory Efficient
- Float32 precision
- Batch-wise loading
- Multi-worker support

### ✓ Robust Error Handling
- Handles NaN/Inf values
- Missing file detection
- Validation of data paths

## Model Requirements

Your model should accept:
- **Input shape**: `[B, 4, 160, 160]` (4 channels)
- **Output shape**: `[B, 1, 160, 160]` (1 channel)

Example architectures:
```python
# U-Net example
model = UNet(
    in_channels=4,   # 4 input channels
    out_channels=1,  # 1 output channel
    # ... other parameters
)

# EDSR example  
model = EDSR(
    in_channels=4,
    out_channels=1,
    scale_factor=1,  # Same resolution (not upsampling)
    # ... other parameters
)
```

## Files Modified/Created

```
Created:
  ✓ src/data/nasr_datamodule.py          (Main datamodule, 500+ lines)
  ✓ configs/data/nasr.yaml               (Hydra config)
  ✓ test_nasr_datamodule.py              (Test script)
  ✓ docs/NASR_DATAMODULE.md              (Documentation)
  ✓ examples/nasr_datamodule_examples.py (Usage examples)

Used Cache:
  ✓ data/NaSR/cache/train/nasr_cache_Subj4_Subj5_Subj6_Subj7_Subj8__masked_norm.pkl
  ✓ data/NaSR/cache/val/nasr_cache_Subj2_Subj3__masked_norm.pkl
  ✓ data/NaSR/cache/test/nasr_cache_Subj1__masked_norm.pkl
```

## Next Steps

### 1. **Train a Model**
   - Use with your existing U-Net, EDSR, or custom model
   - Modify model to accept 4 input channels (currently 1)
   - Train with: `python train.py data=nasr model=your_model`

### 2. **Experiment with Splits**
   - Try different validation subjects for cross-validation:
   ```python
   dm = NaSRDataModule(val_subjects=['Subj3', 'Subj4'])
   ```

### 3. **Tune Hyperparameters**
   - Adjust batch size for your GPU
   - Experiment with augmentation strength
   - Monitor overfitting (small dataset!)

### 4. **Evaluate on Hold-out**
   - Final evaluation on Subj1 (test set)
   - Report metrics on this held-out subject
   - Compare different models

## Performance Tips

### For Small Datasets:
1. **Use strong augmentation** ✓ (already implemented)
2. **Early stopping**: Monitor val loss closely
3. **Regularization**: Add dropout, weight decay
4. **Smaller models**: Reduce model complexity
5. **Transfer learning**: Pre-train if possible
6. **Cross-validation**: Rotate validation subjects

### For Faster Training:
- Use `num_workers=4` or higher
- Enable `pin_memory=True`
- Increase `batch_size` if GPU allows
- Use cached data (don't delete cache)

## Validation

Test results confirm:
- ✓ 448 total samples loaded correctly
- ✓ Subject splits working as expected
- ✓ All 4 input channels + 1 target channel
- ✓ Data normalized to [0, 1] range
- ✓ Augmentation producing varied samples
- ✓ Cache system functioning properly
- ✓ Batch dimensions correct: [B, 4, 160, 160] and [B, 1, 160, 160]

## Questions?

Refer to:
- `docs/NASR_DATAMODULE.md` for detailed documentation
- `examples/nasr_datamodule_examples.py` for usage examples
- `test_nasr_datamodule.py` for validation tests

The datamodule is production-ready and tested! 🚀
