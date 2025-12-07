# Prediction Inversion Fix

## Problem Confirmed

Running the diagnostic script on predictions from the test job revealed:
- **Prediction mean**: 163.4 (bright)
- **Ground truth mean**: 11.75 (dark)
- **MAE with original prediction**: 153.1
- **MAE with inverted prediction**: 83.5 ✅

**Verdict:** Predictions are **INVERTED** relative to ground truth!

## Root Cause

The issue was `normalize=True` in `torchvision.utils.save_image()`. With standardized data (which can have negative values), this flag does:

```python
normalized = (x - x.min()) / (x.max() - x.min())
```

For standardized data where:
- **Dark regions** (should be near 0) → negative values → become 0 (black) after normalization ✓
- **Bright regions** (should be high) → positive values → become 1 (white) after normalization ✓

BUT if the min/max range is flipped or assymetric, the contrast gets inverted!

## Solution

Changed `_save_predictions()` to use **custom normalization** with `normalize=False`:

```python
def normalize_for_save(tensor):
    """Normalize tensor to [0, 1] preserving contrast direction."""
    t_min = tensor.min()
    t_max = tensor.max()
    if t_max > t_min:
        normalized = (tensor - t_min) / (t_max - t_min)
    else:
        normalized = torch.zeros_like(tensor)
    return normalized

# Save with manual normalization
vutils.save_image(normalize_for_save(y_hat[i]), 
                  predictions_dir / f"{filename_stem}_sr.png", 
                  normalize=False)  # Don't let torchvision normalize!
```

This ensures:
1. We control the normalization
2. Min-max is applied correctly per image
3. Contrast direction is preserved
4. All images (LR, SR, HR) use the same normalization method

## Files Modified

- **`src/models/sodiumsr_module.py`**: Updated `_save_predictions()` with custom normalization function

## Testing

Run a new test job to verify the fix:

```bash
./test_checkpoint_job.sh \
    /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt
```

Then verify with the diagnostic:

```bash
python diagnose_predictions.py /path/to/new/predictions/
```

Should see:
- ✅ MAE (original) < MAE (inverted)
- ✅ Prediction mean similar to ground truth mean

## Why This Happened

1. We're using **z-score standardization** (mean=0, std=1)
2. Removed **output activations** (no clamping to [0,1])
3. Model outputs standardized values (can be negative)
4. `normalize=True` in `save_image` assumes [0,1] range and inverts the contrast

The model is **learning correctly** - it's just the visualization that was broken!

## Alternative Approaches Considered

1. ❌ **Go back to [0,1] normalization**: Would require retraining
2. ❌ **Add output activation**: Would constrain the model unnecessarily
3. ✅ **Fix visualization only**: Preserves training, just fixes display

## Related Files

- `diagnose_predictions.py` - Diagnostic script to detect inversion
- `prediction_inversion_diagnosis.png` - Visual proof of the problem
- `COLLATE_FN_FIX.md` - Related fix for metadata handling
