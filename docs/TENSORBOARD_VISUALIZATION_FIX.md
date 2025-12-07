# TensorBoard Visualization Fix for Standardized Data

## Problem

When using z-score standardization (`normalization_method: "standardize"`), images logged to TensorBoard appeared **extremely saturated** and washed out, preventing visual inspection of training progress.

### Root Cause

Standardized data has:
- **Mean ≈ 0**
- **Std ≈ 1**  
- **Range**: Typically `[-3, 3]` (99.7% within 3σ), but can be wider

TensorBoard/visualization tools expect images in **[0, 1]** range:
- Values < 0 → clipped to black (0)
- Values > 1 → clipped to white (1)
- Result: Most of image clipped, appearing completely saturated

### Example
```
Standardized image: [-2.5, -1.0, 0.0, 1.5, 3.2]
TensorBoard display:  [0.0,  0.0, 0.0, 1.0, 1.0]
                       ↑    ↑         ↑    ↑
                     Black Black    White White
                     (clipped)      (clipped)
```

## Solution

Added a normalization function in `_log_validation_images()` to rescale images to [0, 1] **only for visualization** (training still uses standardized values).

### Code Changes

**File**: `src/models/sodiumsr_module.py`
**Function**: `_log_validation_images()`

#### Added Normalization Function
```python
def normalize_for_vis(img):
    """Normalize image to [0, 1] range for visualization."""
    img_min = img.min()
    img_max = img.max()
    if img_max > img_min:
        return (img - img_min) / (img_max - img_min)
    else:
        return torch.zeros_like(img)
```

#### Applied to All Images
```python
# BEFORE: Direct visualization of standardized data
x_vis = vutils.make_grid(x_img.unsqueeze(0).to('cpu'), ...)
y_vis = vutils.make_grid(y_img.unsqueeze(0).to('cpu'), ...)
y_hat_vis = vutils.make_grid(y_hat_img.unsqueeze(0).to('cpu'), ...)

# AFTER: Normalize for visualization first
x_img_norm = normalize_for_vis(x_img)
y_img_norm = normalize_for_vis(y_img)
y_hat_img_norm = normalize_for_vis(y_hat_img)

x_vis = vutils.make_grid(x_img_norm.unsqueeze(0).to('cpu'), ...)
y_vis = vutils.make_grid(y_img_norm.unsqueeze(0).to('cpu'), ...)
y_hat_vis = vutils.make_grid(y_hat_img_norm.unsqueeze(0).to('cpu'), ...)
```

## How It Works

### Min-Max Normalization for Visualization
```python
normalized = (img - min) / (max - min)
```

This rescales **any range** to [0, 1]:
- Standardized `[-3, 3]` → [0, 1]
- Normalized `[0, 1]` → [0, 1] (no change)
- Any range `[a, b]` → [0, 1]

### Per-Image Normalization
- Each image normalized **independently**
- Preserves **relative contrast** within each image
- Allows visual comparison even with different value ranges

### Important Notes

⚠️ **Training Still Uses Original Values**
- This normalization is **only for visualization**
- Training, losses, and model outputs still use standardized values
- Network learns to predict standardized targets correctly

✅ **Backward Compatible**
- Works with `normalization_method: "standardize"`
- Works with `normalization_method: "normalize"`
- Works with any value range

## What You'll See Now

### Before Fix (Saturated)
```
TensorBoard Images: [████████] (all white/black, no details)
Value Range: [-3, 3] → Clipped to [0, 1]
Result: ❌ Unusable, can't see structure
```

### After Fix (Proper Visualization)
```
TensorBoard Images: [smooth gradients, visible details]
Value Range: [-3, 3] → Rescaled to [0, 1] for display
Result: ✅ Clear visualization of input/target/prediction
```

## Other Visualization Functions

### Saved Images (Already Handled)
The `on_test_epoch_end()` function uses:
```python
vutils.save_image(x[i], path, normalize=True)
```

The `normalize=True` parameter in `save_image()` automatically handles rescaling, so saved prediction images work correctly with both normalized and standardized data.

## Testing

After this fix:
1. ✅ TensorBoard images show clear details (not saturated)
2. ✅ Can visually inspect training progress
3. ✅ Input, Target, and Prediction are all visible
4. ✅ Works with both "normalize" and "standardize" methods

## Verification

Check TensorBoard images tab:
```bash
tensorboard --logdir logs/train/runs
```

You should now see:
- **Input**: Clear visualization of input features
- **Target**: Clear high-resolution target
- **Prediction**: Clear super-resolved output
- All with visible details and proper contrast

## Technical Details

### Why Per-Image Normalization?

With standardized data, different images/slices can have different ranges:
- Slice 1: [-2.1, 2.8]
- Slice 2: [-1.5, 3.2]
- Slice 3: [-0.8, 2.0]

Per-image normalization ensures each image uses the full [0, 1] display range, maximizing contrast and visibility.

### Alternative Approaches (Not Used)

1. **Fixed Range**: `clamp(img, -3, 3)` then rescale
   - ❌ Loses information beyond ±3σ
   - ❌ Different brightness for different images

2. **Batch Normalization**: Normalize entire batch together
   - ❌ Images with different ranges look inconsistent
   - ❌ Some images too dark, others too bright

3. **Global Statistics**: Use dataset mean/std
   - ❌ Need to store and pass statistics
   - ❌ More complex implementation

Our **per-image min-max** approach is:
- ✅ Simple and robust
- ✅ Works with any value range
- ✅ Maximizes contrast for each image
- ✅ No additional parameters needed

## Summary

| Aspect | Before | After |
|--------|--------|-------|
| TensorBoard images | Saturated (white/black) | Clear with details |
| Value range handling | Clipped to [0, 1] | Rescaled to [0, 1] |
| Training data | Standardized [-3, 3] | Standardized [-3, 3] (unchanged) |
| Visualization | ❌ Unusable | ✅ Clear and informative |
| Compatibility | Only normalized data | Both normalized & standardized |

**Result**: You can now properly visualize training progress with standardized data! 🎉

## Files Modified

- `src/models/sodiumsr_module.py`:
  - Added `normalize_for_vis()` helper function
  - Updated `_log_validation_images()` to normalize images before logging
  - Preserved original training behavior (no impact on losses or gradients)
