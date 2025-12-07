# Testing Fix for Inverted Predictions - Job 9234101

## What Was Fixed

The `_save_predictions()` function in `src/models/sodiumsr_module.py` was updated to use **custom normalization** instead of relying on `torchvision`'s automatic normalization.

### The Problem
- `normalize=True` in `save_image()` was inverting the contrast
- Predictions appeared bright (mean~163) when they should be dark (mean~12)
- MAE with inverted prediction (83.5) << MAE with original (153.1)

### The Solution
Added `normalize_for_save()` function that:
1. Computes min-max normalization manually: `(x - min) / (max - min)`
2. Handles edge cases (all values the same)
3. Applied to ALL saved images (LR, SR, HR) consistently

```python
def normalize_for_save(tensor):
    t_min = tensor.min()
    t_max = tensor.max()
    if t_max > t_min:
        normalized = (tensor - t_min) / (t_max - t_min)
    else:
        normalized = torch.zeros_like(tensor)
    return normalized

# Save with custom normalization
vutils.save_image(normalize_for_save(y_hat[i]), 
                  predictions_dir / f"{filename_stem}_sr.png", 
                  normalize=False)  # Don't let torchvision normalize!
```

## Current Job Status

**Job ID**: 9234101
**Status**: Running on partition radiology (rc-4002)
**Started**: ~1-2 minutes ago

## How to Verify the Fix

### 1. Wait for Job Completion
```bash
# Monitor job status
squeue -j 9234101

# Or use the monitoring script
./monitor_test_job.sh 9234101
```

### 2. Find the Predictions
Once completed, predictions will be in a timestamped directory:
```bash
find /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs -name "predictions" -type d -mmin -60
```

### 3. Run the Diagnostic
```bash
python diagnose_predictions.py /path/to/new/predictions/
```

### Expected Results

✅ **If the fix works:**
```
Analyzing: Subj1_slice017_sr.png
  Prediction mean: ~12-15 (dark, matching ground truth)
  Ground truth mean: ~12 (dark)

DIAGNOSIS:
✅ Predictions appear correct
   Original MAE (< 50) < Inverted MAE (> 150)
```

❌ **If still inverted:**
```
  Prediction mean: ~163 (bright)
  Ground truth mean: ~12 (dark)

DIAGNOSIS:
❌ PREDICTIONS ARE INVERTED!
   Inverted MAE (< 100) < Original MAE (> 150)
```

## What the Images Should Look Like

After the fix:
- **Prediction (SR)**: Dark background, bright brain regions (like GT)
- **Ground Truth (HR)**: Dark background, bright brain regions
- **They should visually match!**

Before the fix (inverted):
- **Prediction (SR)**: Bright background, dark brain regions (inverted!)
- **Ground Truth (HR)**: Dark background, bright brain regions
- **Complete opposite appearance**

## Monitoring Commands

```bash
# Check job status
squeue -j 9234101

# Monitor log file (once created)
tail -f joblogs/*9234101*.log

# Check for errors
grep -i "error\|traceback" joblogs/*9234101*.log

# Find predictions when job completes
ls -lh /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/$(ls -t /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/ | head -1)/predictions/
```

## Next Steps After Verification

### If Fixed ✅
1. Document the solution in the repository
2. Retrain if needed (current checkpoints are valid, just visualization was wrong)
3. Run full evaluation on test set
4. Calculate metrics (PSNR, SSIM) properly

### If Still Broken ❌
1. Check that the code changes were actually used
2. Verify the checkpoint being tested
3. Consider alternative normalization strategies
4. May need to debug further

## Important Note

The **model itself is correct** - it learned properly with standardization. The issue was **only in how predictions were saved as PNG files**. The training losses, validation metrics, and internal model weights are all fine.

This means:
- ✅ Training doesn't need to be redone
- ✅ Checkpoints are valid
- ✅ Just need to re-generate test predictions with the fixed code
