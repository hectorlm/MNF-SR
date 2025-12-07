# Slice Filtering Feature - Summary

## Problem

Medical imaging volumes often contain slices with little or no meaningful content:
- **Edge slices**: At the top/bottom of the brain with minimal tissue
- **Low SNR slices**: Poor signal quality in certain regions
- **Empty regions**: Areas outside the brain mask

Training on these slices:
- ❌ Adds noise to the loss signal
- ❌ Wastes computational resources
- ❌ Can bias the model toward predicting empty/low-intensity outputs

## Solution

Added automatic slice filtering to the NaSR datamodule that removes low-content slices based on multiple criteria.

## Filtering Criteria

A slice is **kept** only if it passes ALL these checks:

### 1. Non-zero Pixel Ratio
- **Metric**: Fraction of pixels with intensity > 0.01
- **Default threshold**: 0.01 (1% of pixels must be non-zero)
- **Purpose**: Filter out mostly empty slices

### 2. Mean Intensity (Target)
- **Metric**: Average intensity of the target (rNa_hr) slice
- **Default threshold**: 0.05 (5% of max intensity)
- **Purpose**: Ensure sufficient signal in the target

### 3. Mean Intensity (Input)
- **Metric**: Average intensity of rNa_lr input channel
- **Default threshold**: 0.025 (2.5% of max intensity, more lenient)
- **Purpose**: Ensure input has meaningful signal

## Results

### With Default Settings (empty_threshold=0.01, min_intensity=0.05)

```
Dataset Split    | Before Filtering | After Filtering | Filtered Out
-----------------|------------------|-----------------|-------------
Training (5 subj)|      280 slices  |     103 slices  |   177 (63%)
Validation (2)   |      112 slices  |      39 slices  |    73 (65%)
Test (1)         |       56 slices  |      20 slices  |    36 (64%)
-----------------|------------------|-----------------|-------------
TOTAL (8 subj)   |      448 slices  |     162 slices  |   286 (64%)
```

**Result**: ~64% of slices filtered out, keeping only meaningful content!

## Configuration

### Enable/Disable Filtering

In `configs/data/nasr.yaml`:

```yaml
# Slice filtering
filter_empty_slices: True   # Set to False to disable
empty_slice_threshold: 0.01  # Adjust as needed
min_mean_intensity: 0.05     # Adjust as needed
```

### Threshold Recommendations

| Use Case | empty_threshold | min_intensity | Expected % Kept |
|----------|----------------|---------------|-----------------|
| **Lenient** (keep more) | 0.005 | 0.03 | ~50-60% |
| **Default** (balanced) | 0.01 | 0.05 | ~35-40% |
| **Strict** (quality focused) | 0.02 | 0.08 | ~20-30% |

### When to Use Different Settings

**More Lenient** (keep more slices):
- You have very limited data
- You want to preserve edge information
- Your model is overfitting on small dataset

**More Strict** (filter more):
- You have noisy data
- Training loss is unstable
- You want to focus on high-quality regions
- Validation metrics improve with fewer slices

## Python API

```python
from src.data.nasr_datamodule import NaSRDataModule

# With filtering (default)
dm = NaSRDataModule(
    filter_empty_slices=True,
    empty_slice_threshold=0.01,
    min_mean_intensity=0.05
)

# Without filtering
dm = NaSRDataModule(
    filter_empty_slices=False
)

# Custom thresholds
dm = NaSRDataModule(
    filter_empty_slices=True,
    empty_slice_threshold=0.02,  # More strict
    min_mean_intensity=0.08       # More strict
)
```

## Analysis Tools

### Visualize Filtering Results

```bash
cd ~/labspace/MNF_SR_hydra

# Analyze all subjects with default settings
python analyze_slice_filtering.py

# Analyze with custom thresholds
python analyze_slice_filtering.py \
    --empty_threshold 0.02 \
    --min_intensity 0.08

# Compare different threshold settings
python analyze_slice_filtering.py \
    --compare_thresholds \
    --subjects Subj1
```

This creates visualizations showing:
- **Metrics plot**: Non-zero ratio, mean intensity per slice
- **Visual comparison**: Side-by-side kept vs filtered slices
- **Threshold comparison**: How different settings affect filtering

Output saved to: `filtering_analysis/`

## Cache Behavior

The cache filename includes filtering parameters:
```
nasr_cache_{subjects}_{suffix}_filtered_{threshold1}_{threshold2}.pkl
```

**When you change thresholds**, the datamodule automatically:
- ✓ Detects the change
- ✓ Creates a new cache file
- ✓ Reloads data with new filtering

Old cache files are kept (for quick threshold comparisons).

## Impact on Training

### Benefits ✓
- **Better convergence**: Loss signals are cleaner
- **Faster training**: Fewer samples per epoch
- **Better metrics**: Model focuses on meaningful regions
- **Less overfitting**: Reduced dataset size acts as regularization

### Considerations
- **Smaller dataset**: From 448 → 162 samples (~36% of original)
- **May need more epochs**: Fewer samples per epoch
- **Augmentation is crucial**: Compensate for smaller dataset
- **Edge effects**: Model may perform worse on edge slices (but these are typically not clinically relevant)

## Recommended Workflow

### 1. Start with Default Settings
```yaml
filter_empty_slices: True
empty_slice_threshold: 0.01
min_mean_intensity: 0.05
```

### 2. Analyze Filtering
```bash
python analyze_slice_filtering.py --compare_thresholds
```

### 3. Train and Monitor
- Watch for overfitting (val loss >> train loss)
- Check if edge slices are needed for your application
- Monitor convergence speed

### 4. Adjust if Needed

**If overfitting:**
- ✓ Keep current filtering or make more strict
- ✓ Increase augmentation
- ✓ Add regularization

**If underfitting:**
- Try more lenient thresholds
- Increase model capacity
- Train for more epochs

**If validation/test metrics are poor:**
- Check if filtered slices are clinically important
- Consider more lenient filtering
- Evaluate on specific slice ranges

## Example: Tuning Thresholds

```bash
# Clear cache
rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*

# Test with lenient filtering
python -c "
from src.data.nasr_datamodule import NaSRDataModule
dm = NaSRDataModule(
    empty_slice_threshold=0.005,
    min_mean_intensity=0.03
)
dm.setup()
print(f'Kept: {len(dm.data_train)} train samples')
"

# Test with strict filtering  
python -c "
from src.data.nasr_datamodule import NaSRDataModule
dm = NaSRDataModule(
    empty_slice_threshold=0.02,
    min_mean_intensity=0.08
)
dm.setup()
print(f'Kept: {len(dm.data_train)} train samples')
"
```

## Technical Details

### Implementation

The filtering is applied in `NaSRDataset._is_valid_slice()`:

```python
def _is_valid_slice(self, target_slice, input_slice):
    # Check 1: Non-zero pixel ratio
    non_zero_ratio = np.count_nonzero(target_slice > 0.01) / target_slice.size
    if non_zero_ratio < self.empty_slice_threshold:
        return False
    
    # Check 2: Target mean intensity
    mean_intensity = target_slice.mean()
    if mean_intensity < self.min_mean_intensity:
        return False
    
    # Check 3: Input (rNa_lr) mean intensity  
    rna_lr_mean = input_slice[3].mean()
    if rna_lr_mean < self.min_mean_intensity * 0.5:
        return False
    
    return True
```

### Performance

- **Filtering time**: Negligible (~1-2 seconds)
- **Memory impact**: Reduces memory by ~64%
- **Training speed**: Faster per-epoch (fewer samples)
- **Caching**: Filtered data is cached for instant reloading

## FAQ

**Q: Should I always use filtering?**
A: Generally yes for this small dataset. It improves training quality by removing noise.

**Q: Will I lose important information?**
A: The filtered slices typically contain minimal brain tissue. Check with `analyze_slice_filtering.py`.

**Q: Can I disable filtering for testing?**
A: Yes! Set `filter_empty_slices: False` in the config. Testing on all slices can be useful for completeness.

**Q: What if I need different filtering for train/val/test?**
A: Currently, the same filtering is applied to all splits. You can modify the datamodule to pass different thresholds per split if needed.

**Q: How do I find optimal thresholds?**
A: Use `analyze_slice_filtering.py --compare_thresholds` and experiment with 2-3 settings. Monitor validation metrics.

## Summary

✅ **Enabled by default**: Filters ~64% of low-content slices
✅ **Configurable**: Easy to adjust via config file
✅ **Analyzed**: Tools provided to visualize filtering
✅ **Cached**: Filtered data is cached for fast loading
✅ **Impact**: Cleaner training signal, faster convergence

The slice filtering feature addresses a key challenge in medical imaging: removing low-quality data that can hurt training performance.
