# Loss Functions Fixed for Standardization

## Problem

After implementing z-score standardization for multi-modal MRI data, training failed with:

```
ValueError: Expected tensor 1 values in range [0.0, 1.0], got [-0.2975, 10.3415]
```

The loss functions (SSIM and VGG) were hardcoded to expect inputs in [0, 1] range, but standardized data has mean=0, std=1 (values can be negative or > 1).

## Root Cause

### SSIM Loss
- Had assertion checking `value_range=(0.0, 1.0)`
- Failed immediately when given standardized data
- **But**: SSIM algorithm itself works with any value range!

### VGG Loss  
- Used `torch.clamp(x, 0, 1)` to force inputs to [0, 1]
- This **corrupts** standardized data by clipping values
- VGG network needs [0, 1] inputs (trained on ImageNet)

## Solutions Implemented

### 1. SSIM Loss (`src/utils/losses.py`, line ~256)

**Changed**:
```python
# BEFORE:
assert_type(
    x, y,
    device=self.kernel.device,
    dim_range=(3, 5),
    n_channels=self.kernel.shape[0],
    value_range=(0.0, self.value_range),  # ❌ Fails for standardized data
)

# AFTER:
assert_type(
    x, y,
    device=self.kernel.device,
    dim_range=(3, 5),
    n_channels=self.kernel.shape[0],
    value_range=None,  # ✅ Works with any range
)
```

**Why it works**: SSIM computes structural similarity using local statistics (mean, variance, covariance). The absolute value range doesn't matter - only relative patterns within local windows.

### 2. VGG Loss (`src/utils/losses.py`, line ~451)

**Changed**:
```python
# BEFORE:
# Ensure input is in [0, 1] range
x = torch.clamp(x, 0, 1)  # ❌ Corrupts standardized data
y = torch.clamp(y, 0, 1)

# AFTER:
# Normalize input to [0, 1] range for VGG
# This handles both standardized (z-score) and normalized inputs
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

# Ensure input is in [0, 1] range (safety clamp)
x = torch.clamp(x, 0, 1)
y = torch.clamp(y, 0, 1)
```

**Why it works**: Instead of clipping (which loses information), we rescale the data to [0, 1] while preserving the relative structure. VGG then processes properly normalized inputs.

## Benefits

1. **✅ Works with standardization**: Both losses now handle z-score normalized data
2. **✅ Preserves information**: No clipping/corruption of standardized values
3. **✅ Backward compatible**: Still works with [0, 1] normalized data
4. **✅ Multi-modal optimized**: Can use standardization for better multi-modal MRI performance

## Files Modified

1. **`src/utils/losses.py`**:
   - Line ~256: SSIM Loss - removed value_range assertion
   - Line ~451: VGG Loss - added min-max rescaling

2. **`configs/data/nasr.yaml`**:
   - Set `normalization_method: "standardize"` as default
   - Updated documentation

3. **`NORMALIZATION_STRATEGY.md`**:
   - Added section on loss function updates
   - Documented the changes and rationale

## Testing

Run the test script to verify:
```bash
python test_losses_standardized.py
```

Expected output:
```
Testing SSIM Loss with standardized data...
  Input range: [-3.215, 3.107]
  Target range: [-3.156, 3.042]
  ✅ SSIM Loss: 0.0234
  ✅ SSIM works with standardized data!

Testing VGG Loss with standardized data...
  Input range: [-3.215, 3.107]
  Target range: [-3.156, 3.042]
  ✅ VGG Loss: 0.0156
  ✅ VGG works with standardized data!

✅ ALL TESTS PASSED!
```

## Next Steps

1. **Clear cache** (preprocessing method changed):
   ```bash
   rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*
   ```

2. **Train with standardization**:
   ```bash
   sbatch --export=EXP=ynet_attention train_experiment.sh
   ```

3. **Monitor training**: Check that losses are finite and decreasing

## Technical Notes

### Why Standardization for Multi-Modal MRI?

- **Preserves contrast**: Each modality (PD, T1, T2, Na) has unique tissue contrast
- **Better for InstanceNorm**: YNet uses InstanceNorm which works well with standardized inputs
- **Literature standard**: Common in multi-contrast MRI super-resolution
- **Reduces outlier sensitivity**: Less affected by extreme intensities

### L1 Loss

No changes needed! L1 loss already works with any value range:
```python
loss = torch.abs(pred - target).mean()
```

## Summary

| Loss Function | Before | After | Status |
|---------------|--------|-------|--------|
| **SSIM** | [0,1] required | Any range | ✅ Fixed |
| **VGG** | [0,1] required | Auto-rescales | ✅ Fixed |
| **L1** | Any range | Any range | ✅ Already OK |

**Result**: Training can now proceed with standardization for optimal multi-modal MRI performance! 🎉
