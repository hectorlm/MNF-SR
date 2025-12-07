# NaN Handling and Normalization Strategy

## Summary of Changes

### 1. NaN Handling (FIXED)
- **Issue**: NaNs should be cleaned BEFORE normalization/standardization
- **Solution**: Added `np.nan_to_num()` call before processing volumes
- **Location**: Lines where volumes are loaded from NIfTI files

### 2. Normalization vs Standardization (NEW FEATURE)

Added support for both normalization and standardization methods.

### 3. Loss Functions Updated for Standardization (FIXED)
- **Issue**: SSIM and VGG losses expected [0, 1] range, but standardization produces values outside this range
- **Solution**: 
  - **SSIM Loss**: Removed value range assertion (SSIM algorithm works with any range)
  - **VGG Loss**: Added automatic min-max rescaling to [0, 1] before VGG feature extraction
- **Result**: Both losses now handle standardized inputs seamlessly

### 4. Output Activation Functions Removed (FIXED)
- **Issue**: All networks had output activations (clamp, hardtanh, sigmoid) constraining outputs to [0, 1]
- **Solution**: Removed all output activation functions from YNetAblation, YNet, UNet, EDSR
- **Result**: Networks can now output any value range, matching standardized targets
- **Details**: See `OUTPUT_ACTIVATION_FIX.md`

### 5. TensorBoard Visualization Fixed (FIXED)
- **Issue**: Images appeared saturated in TensorBoard (standardized values clipped to [0, 1])
- **Solution**: Added per-image min-max normalization for visualization only
- **Result**: Clear, detailed images in TensorBoard while training still uses standardized values
- **Details**: See `TENSORBOARD_VISUALIZATION_FIX.md`

## Technical Details

### NaN Handling Flow

```python
# OLD (problematic):
volume = load_nifti()
volume = normalize(volume)  # normalize handles NaNs internally

# NEW (correct):
volume = load_nifti()
volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)  # Clean first!
volume = process(volume)  # Then normalize or standardize
```

**Why this matters**:
- NaNs can propagate through calculations
- Statistics (mean, std, min, max) become NaN if any value is NaN
- Better to replace with 0 (masked background) before processing

### Normalization Methods

#### Option 1: Min-Max Normalization (`normalize`)
```python
normalized = (volume - min) / (max - min)  # Range: [0, 1]
```

**Pros**:
- ✅ All values in [0, 1] range
- ✅ Works well with sigmoid/tanh activations
- ✅ Easy to visualize
- ✅ Consistent range across batches

**Cons**:
- ❌ Sensitive to outliers (one extreme value compresses everything)
- ❌ Different subjects have different scales
- ❌ Loses information about relative intensities

**Best for**:
- Single-modal images
- When you want consistent [0,1] range
- Simple visualizations

#### Option 2: Z-Score Standardization (`standardize`) **[RECOMMENDED]**
```python
standardized = (volume - mean) / std  # Mean: 0, Std: 1
```

**Pros**:
- ✅ Preserves relative intensity relationships
- ✅ Less sensitive to outliers
- ✅ Works better with BatchNorm/InstanceNorm
- ✅ Better for multi-modal data (PD, T1, T2, Na)
- ✅ Standard in medical imaging literature

**Cons**:
- ❌ Values can be < 0 or > 1
- ❌ Need to handle zero std (constant images)

**Best for**:
- Multi-modal MRI (different contrasts)
- When using BatchNorm/InstanceNorm
- Following medical imaging best practices
- Sodium super-resolution (our case!)

## Recommendation for NaSR

**Use `standardize` for NaSR dataset because:**

1. **Multi-modal data**: PD, T1, T2, and rNa have very different intensity characteristics
2. **Tissue contrast preservation**: Each modality's tissue contrast is important
3. **Network architecture**: YNet uses InstanceNorm, which works well with standardized inputs
4. **Literature support**: Standard practice for multi-contrast MRI super-resolution

## Configuration

### In Config File (`configs/data/nasr.yaml`):

```yaml
# Method 1: Normalization [0, 1]
normalization_method: "normalize"

# Method 2: Standardization (RECOMMENDED)
normalization_method: "standardize"
```

### In Code:

```python
from src.data.nasr_datamodule import NaSRDataModule

# Use standardization (recommended)
dm = NaSRDataModule(
    normalization_method="standardize"  # or "normalize"
)
```

## Cache Impact

**Important**: The normalization method is part of the cache filename!

Cache format: `nasr_cache_{subjects}_{suffix}_{filter_params}_{norm_method}.pkl`

This means:
- ✅ Different normalization methods create separate caches
- ✅ No risk of loading wrong preprocessed data
- ⚠️ Need to clear cache when changing method: `rm -rf data/NaSR/cache/*`

## Testing

### Test both methods:

```bash
# Test with normalization
python train.py data.normalization_method=normalize

# Test with standardization (recommended)
python train.py data.normalization_method=standardize
```

### Compare results:
- Check training loss convergence
- Check validation metrics (PSNR, SSIM)
- Visualize outputs

Expected: Standardization should give slightly better results due to better preservation of tissue contrasts.

## Code Changes Summary

### Files Modified:

1. **`src/data/nasr_datamodule.py`**:
   - Added `normalization_method` parameter to `NaSRDataset.__init__`
   - Added `normalization_method` parameter to `NaSRDataModule.__init__`
   - Added `_process_volume()` method (replaces `_normalize_volume`)
   - Moved `np.nan_to_num()` to **before** normalization/standardization
   - Updated cache filename to include normalization method
   - Passed `normalization_method` to all dataset instantiations

2. **`configs/data/nasr.yaml`**:
   - Added `normalization_method: "standardize"` parameter
   - Added documentation comments

### New Method: `_process_volume()`

```python
def _process_volume(self, volume: np.ndarray) -> np.ndarray:
    """Process volume using selected normalization method."""
    if self.normalization_method == 'normalize':
        # Min-max to [0, 1]
        vmin, vmax = volume.min(), volume.max()
        if vmax > vmin:
            volume = (volume - vmin) / (vmax - vmin)
        else:
            volume = np.zeros_like(volume)
    
    elif self.normalization_method == 'standardize':
        # Z-score: (x - mean) / std
        mean, std = volume.mean(), volume.std()
        if std > 1e-8:
            volume = (volume - mean) / std
        else:
            volume = volume - mean
    
    return volume
```

## Backward Compatibility

- ✅ `_normalize_volume()` still exists (calls `_process_volume()`)
- ✅ Default behavior preserved if `normalization_method` not specified
- ✅ Old cache files still work (different cache names)

## Quick Start

1. **Clear old cache** (different normalization method):
   ```bash
   rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*
   ```

2. **Update config** (already done):
   ```yaml
   normalization_method: "standardize"  # in configs/data/nasr.yaml
   ```

3. **Train**:
   ```bash
   python train.py experiment=ynet_attention
   ```

## Verification

Check that NaNs are properly handled:

```python
from src.data.nasr_datamodule import NaSRDataModule

dm = NaSRDataModule(normalization_method="standardize")
dm.setup("fit")

# Check a sample
sample = dm.train_dataloader().dataset[0]
inputs, target, metadata = sample

import torch
print(f"Input NaNs: {torch.isnan(inputs).sum()}")  # Should be 0
print(f"Target NaNs: {torch.isnan(target).sum()}")  # Should be 0
```

## References

- Reinhold, J. C., et al. (2019). "Evaluating the impact of intensity normalization on MR image synthesis." *Medical Imaging 2019*
- Nyúl, L. G., & Udupa, J. K. (1999). "On standardizing the MR image intensity scale." *Magnetic Resonance in Medicine*

## Loss Function Updates for Standardization

### Problem
Original loss functions expected inputs in [0, 1] range:
- **SSIM Loss**: Had `value_range=(0.0, 1.0)` assertion
- **VGG Loss**: Used `torch.clamp(x, 0, 1)` which corrupted standardized data

With standardization, values have mean=0, std=1, so can be negative or > 1 (e.g., `[-0.3, 10.3]`).

### Solution

#### 1. SSIM Loss (`src/utils/losses.py`)
**Change**: Removed value range assertion
```python
# OLD:
assert_type(
    x, y,
    device=self.kernel.device,
    dim_range=(3, 5),
    n_channels=self.kernel.shape[0],
    value_range=(0.0, self.value_range),  # ❌ Fails for standardized data
)

# NEW:
assert_type(
    x, y,
    device=self.kernel.device,
    dim_range=(3, 5),
    n_channels=self.kernel.shape[0],
    value_range=None,  # ✅ Works with any range
)
```

**Why it works**: SSIM computes structural similarity based on local statistics (mean, variance, covariance). The actual value range doesn't matter - only the relative patterns matter.

#### 2. VGG Loss (`src/utils/losses.py`)
**Change**: Added automatic min-max rescaling before VGG
```python
# OLD:
x = torch.clamp(x, 0, 1)  # ❌ Corrupts standardized data
y = torch.clamp(y, 0, 1)

# NEW:
# Normalize input to [0, 1] range for VGG
x_min, x_max = x.min(), x.max()
y_min, y_max = y.min(), y.max()

if x_max > x_min:
    x = (x - x_min) / (x_max - x_min)  # ✅ Preserves structure
else:
    x = torch.zeros_like(x)
    
if y_max > y_min:
    y = (y - y_min) / (y_max - y_min)
else:
    y = torch.zeros_like(y)
```

**Why it works**: VGG needs [0, 1] inputs (trained on ImageNet). We rescale standardized data to [0, 1] while preserving relative structure, then apply ImageNet normalization.

### Impact
- ✅ **SSIM Loss**: No change in behavior, just removed unnecessary assertion
- ✅ **VGG Loss**: Now works with any input range by rescaling internally
- ✅ **L1 Loss**: Already worked with any range (no changes needed)
- ✅ **Training**: Can now use standardization for better multi-modal performance

## Summary

| Aspect | Before | After |
|--------|--------|-------|
| NaN handling | After normalization | **Before** normalization ✅ |
| Methods | Normalize only | Normalize **or** Standardize ✅ |
| Default | Normalize | **Standardize** (recommended) ✅ |
| Cache | No method in filename | Method included in filename ✅ |
| Multi-modal | Suboptimal | Optimized for multi-modal MRI ✅ |
| SSIM Loss | [0,1] range required | **Any range supported** ✅ |
| VGG Loss | [0,1] range required | **Auto-rescaling to [0,1]** ✅ |

**Result**: More robust preprocessing with better handling of multi-modal MRI data AND loss functions that work with standardization! 🎉
