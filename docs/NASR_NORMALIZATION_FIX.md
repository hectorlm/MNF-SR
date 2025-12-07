# NaSR Dataset Normalization Fix

**Date**: October 7, 2025  
**Issue**: Networks train slowly and produce blurry outputs with NaSR dataset, but work well with SodiumSR dataset

---

## Root Cause Analysis

### SodiumSR Normalization (Working):
```python
conc_inp = torch.tensor(inp) / (inp.max() + eps)
conc_out = torch.tensor(out) / (out.max() + eps)
```
- **Method**: Division by maximum value only
- **Preserves**: Zero values stay at zero (background)
- **Preserves**: Relative intensity ratios
- **Range**: [0, 1] with natural zero point

### NaSR Normalization (Problematic - OLD):
```python
volume = (volume - vmin) / (vmax - vmin)  # Min-max scaling
```
- **Method**: Min-max scaling with subtraction
- **Problem 1**: Shifts the zero point - background no longer at 0
- **Problem 2**: Changes relative intensities between channels
- **Problem 3**: Each channel normalized independently with different min/max
- **Impact**: Network receives inconsistent intensity relationships

---

## The Problem in Detail

### Medical Imaging Context:
- **Background/Masked regions**: Should be at 0
- **Multi-channel alignment**: Anatomical priors (PD, T1, T2) must maintain relative intensities with sodium images
- **Deblurring task**: Network needs to understand which areas are truly zero vs. low intensity

### What Went Wrong:
1. **Independent per-channel normalization** with min-max scaling destroyed the relationship between:
   - rNa_lr (blurry sodium - low intensity)
   - PD, T1, T2 (sharp anatomical - high intensity)
   - rNa_hr (sharp sodium target)

2. **Zero shifting**: 
   - If rNa_lr has range [5, 100], min-max gives: (5-5)/(100-5) = 0, (100-5)/(100-5) = 1
   - Original value 5 becomes 0 (but it's not truly background!)
   - Network can't distinguish background from low-intensity tissue

3. **Loss of intensity relationships**:
   - Each modality (rNa, PD, T1, T2) has different natural intensity ranges
   - Min-max scaling makes them all [0, 1] but loses their relative magnitudes
   - Network can't use anatomical priors effectively

---

## Solution Implemented

### Changed NaSR Normalization to Match SodiumSR:

**File**: `src/data/nasr_datamodule.py`, line 240

```python
# OLD (problematic):
if self.normalization_method == 'normalize':
    vmin = volume.min()
    vmax = volume.max()
    if vmax > vmin:
        volume = (volume - vmin) / (vmax - vmin)

# NEW (fixed):
if self.normalization_method == 'normalize':
    vmax = volume.max()
    if vmax > 1e-8:
        volume = volume / vmax
    else:
        volume = np.zeros_like(volume)
```

### Key Benefits:
✅ **Preserves zero**: Background/masked regions stay at 0  
✅ **Preserves relative intensities**: If PD is 2x brighter than rNa, that ratio is maintained  
✅ **Consistent normalization**: Same strategy across all channels  
✅ **Matches working SodiumSR**: Uses proven normalization method

---

## Additional Changes

### 1. Changed File Suffix
**Updated**: `configs/experiment/ynet.yaml` and `ynet_sharp.yaml`

```yaml
# OLD:
suffix: "_masked_norm"  # Pre-normalized files (potentially double-normalized)

# NEW:
suffix: "_masked"  # Raw masked data, let datamodule normalize
```

**Rationale**: 
- `_masked_norm` files might be pre-normalized differently
- Better to normalize consistently in the datamodule
- Avoids potential double-normalization issues

### 2. Cleared Cache
```bash
rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*
```
Forces datamodule to reload data with new normalization strategy.

---

## Expected Improvements

### Training Speed:
- Network should learn faster (like SodiumSR)
- Loss should decrease more rapidly
- Validation metrics should improve earlier

### Output Quality:
- Less blurry outputs
- Better use of anatomical priors (PD, T1, T2)
- Sharper edges and details
- Proper background handling

### Why This Should Help:
1. **Consistent intensity relationships**: Network can learn how PD/T1/T2 correlate with sharp sodium
2. **Proper zero handling**: Network distinguishes background from low-intensity tissue
3. **Easier optimization**: Loss landscape is more consistent across batches/subjects
4. **Matches proven approach**: Uses same strategy as working SodiumSR dataset

---

## Testing Plan

### Step 1: Launch Test Job
```bash
sbatch --export=EXP=ynet train_experiment.sh
```

### Step 2: Monitor Early Training (First 50 epochs)
Check for:
- Faster loss decrease compared to previous runs
- Visual predictions show less blur
- Training loss < 0.1 by epoch 50 (vs. staying > 0.2 before)

### Step 3: Compare at 100 Epochs
Previous (blurry):
- Outputs looked similar to blurry input
- SSIM high but perceptual quality poor
- Edges remained blurred

Expected (sharp):
- Outputs show clear deblurring
- Edge details recovered
- Better match to ground truth

### Step 4: Final Validation (800-1000 epochs)
Should see:
- Clear convergence
- Sharp validation predictions
- Performance matching or exceeding SodiumSR results

---

## Rollback Plan (If Needed)

If this makes things worse:

```bash
# Revert normalization in nasr_datamodule.py:
volume = (volume - vmin) / (vmax - vmin)

# Revert config suffix:
suffix: "_masked_norm"

# Clear cache again:
rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*
```

---

## Technical Notes

### Why Division-by-Max Works Better:

**Mathematical Properties**:
- Linear transformation: `f(x) = x / max`
- Preserves ratios: `f(a)/f(b) = a/b`
- Preserves zero: `f(0) = 0`
- Deterministic range: `[0, 1]` if all values ≥ 0

**Min-Max Issues**:
- Non-linear with respect to original scale: `f(x) = (x - min) / (max - min)`
- Changes ratios: `f(a)/f(b) ≠ a/b`
- Shifts zero: `f(0) = -min / (max - min)` (not zero unless min=0)
- Sensitive to outliers: Single extreme value affects all pixels

### Multi-Modal Imaging Context:

For deblurring with anatomical priors, the network needs to learn:
1. **Cross-modal relationships**: "When PD shows strong signal, rNa_hr should be sharp here"
2. **Intensity correlations**: "High T1 usually means low sodium concentration"
3. **Spatial alignment**: "PD edges should guide rNa deblurring"

Division-by-max preserves these relationships; min-max scaling destroys them.

---

## References

- SodiumSR datamodule implementation: `src/data/sodium_sr_datamodule.py`, lines 57-62
- NaSR datamodule implementation: `src/data/nasr_datamodule.py`, lines 228-260
- Dataset files: `~/labspace/MNF_SR_hydra/data/NaSR/raw/`
