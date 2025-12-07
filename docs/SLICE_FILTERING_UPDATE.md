# Slice Filtering Update - Quick Summary

## What Changed

Added **automatic slice filtering** to remove empty/low-content slices from your dataset.

## Why This Matters

Your 3D volumes (56 slices each) contain many slices with minimal brain tissue, especially at the edges. Training on these:
- Adds noise to the learning signal
- Wastes computation  
- Can bias the model toward empty predictions

## Results

### Before Filtering
- Training: 280 slices
- Validation: 112 slices
- Test: 56 slices
- **Total: 448 slices**

### After Filtering (Default Settings)
- Training: **103 slices** (filtered 177 = 63%)
- Validation: **39 slices** (filtered 73 = 65%)
- Test: **20 slices** (filtered 36 = 64%)
- **Total: 162 slices** (~36% kept)

## How It Works

A slice is kept only if it passes ALL these checks:
1. **Non-zero pixels**: At least 1% of pixels have intensity > 0.01
2. **Target intensity**: Mean intensity ≥ 0.05 (5%)
3. **Input intensity**: rNa_lr mean intensity ≥ 0.025 (2.5%)

## Configuration

In `configs/data/nasr.yaml`:

```yaml
# Slice filtering (NEW!)
filter_empty_slices: True         # Enable/disable
empty_slice_threshold: 0.01       # Non-zero pixel threshold
min_mean_intensity: 0.05          # Mean intensity threshold
```

## Quick Start

### Option 1: Use Default (Recommended)
The filtering is **already enabled** with sensible defaults. Just use the datamodule as before:

```python
from src.data.nasr_datamodule import NaSRDataModule

dm = NaSRDataModule()  # Filtering enabled by default
dm.setup()
# Training on 103 high-quality slices instead of 280!
```

### Option 2: Disable Filtering
If you want ALL slices (not recommended):

```yaml
# In configs/data/nasr.yaml
filter_empty_slices: False
```

### Option 3: Adjust Thresholds
For more/less aggressive filtering:

```yaml
# More lenient (keep more slices)
empty_slice_threshold: 0.005
min_mean_intensity: 0.03

# More strict (filter more slices)
empty_slice_threshold: 0.02
min_mean_intensity: 0.08
```

## Analyze Your Filtering

Visualize which slices are kept vs. filtered:

```bash
cd ~/labspace/MNF_SR_hydra

# Basic analysis
python analyze_slice_filtering.py

# Compare different thresholds
python analyze_slice_filtering.py --compare_thresholds --subjects Subj1
```

Creates visualizations in `filtering_analysis/`:
- Metrics plots showing why each slice was kept/filtered
- Visual comparison of kept vs. filtered slices
- Threshold comparison to help tune settings

## Cache Behavior

✓ Cache filenames now include filtering parameters
✓ Changing thresholds creates a new cache automatically
✓ Old caches are preserved (useful for comparison)

Example cache names:
```
nasr_cache_Subj4_Subj5_Subj6_Subj7_Subj8__masked_norm_filtered_0.010_0.050.pkl
```

## Testing

The test suite passes with filtering enabled:

```bash
python test_nasr_datamodule.py
```

Output shows filtering statistics:
```
Slice filtering: kept 103/280 slices (filtered 177 = 63.2%)
Dataset loaded: 103 samples from 5 subjects
```

## Impact on Training

### Expected Benefits ✓
- **Cleaner loss signal**: No noise from empty slices
- **Faster epochs**: 36% of original data
- **Better convergence**: Focus on meaningful content
- **Less overfitting**: Smaller effective dataset size

### What to Watch
- May need **more epochs** (fewer samples per epoch)
- **Augmentation is crucial** (already enabled by default)
- Edge slices are filtered (usually not clinically relevant)

## Files Modified

1. **`src/data/nasr_datamodule.py`**
   - Added `filter_empty_slices`, `empty_slice_threshold`, `min_mean_intensity` parameters
   - Added `_is_valid_slice()` method
   - Integrated filtering into `_load_data()`
   - Cache names include filtering parameters

2. **`configs/data/nasr.yaml`** 
   - Added filtering configuration section

3. **NEW: `analyze_slice_filtering.py`**
   - Analyze and visualize filtering results
   - Compare different threshold settings

4. **NEW: `docs/SLICE_FILTERING.md`**
   - Comprehensive documentation

## Recommendations

### For Your Initial Training
✅ **Use the defaults** (already configured)
- They filter ~64% of low-quality slices
- Keeps high-quality central slices
- Good balance for small datasets

### Monitor During Training
- Check if training converges well
- Compare metrics with/without filtering
- Visualize predictions on filtered vs. full dataset

### Adjust If Needed
- **If overfitting**: Keep current or make more strict
- **If underfitting**: Try more lenient thresholds
- **If unsure**: Run `analyze_slice_filtering.py` to inspect

## Example: Compare Filtering Settings

```bash
# Clear cache
rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*

# Test different settings
python -c "
from src.data.nasr_datamodule import NaSRDataModule

# Default
dm1 = NaSRDataModule()
dm1.setup()
print(f'Default: {len(dm1.data_train)} train samples')

# Lenient
dm2 = NaSRDataModule(empty_slice_threshold=0.005, min_mean_intensity=0.03)
dm2.setup()
print(f'Lenient: {len(dm2.data_train)} train samples')

# Strict
dm3 = NaSRDataModule(empty_slice_threshold=0.02, min_mean_intensity=0.08)
dm3.setup()
print(f'Strict: {len(dm3.data_train)} train samples')
"
```

## Summary

✅ Slice filtering is **enabled by default**
✅ Removes **~64% of low-content slices**
✅ Keeps **162/448 high-quality slices**
✅ **Configurable** via YAML or Python API
✅ **Analyzed** with visualization tools
✅ **Cached** for fast loading

This addresses your concern about empty slices hurting training! The datamodule now automatically filters them out while keeping all meaningful content.

## Documentation

- **Full details**: `docs/SLICE_FILTERING.md`
- **Datamodule guide**: `docs/NASR_DATAMODULE.md`
- **Analysis tool**: `analyze_slice_filtering.py --help`

The filtering is production-ready and tested! 🎉
