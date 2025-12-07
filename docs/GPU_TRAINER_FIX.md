# GPU Trainer Update Summary

**Date**: October 6, 2025
**Issue**: Training job 9276591 failed to train because it ran on CPU instead of GPU

## Problem Diagnosis

Job log showed:
```
Sanity Checking DataLoader 0: 100%|██████████| 1/1 [00:11<00:00,  0.08it/s]
```

**11 seconds for 1 batch = CPU execution** (should be ~1-2 seconds on GPU)

The trainer was not inheriting the GPU configuration.

## Files Updated

### ✅ Experiment Configs (Added GPU Trainer)

1. **`configs/experiment/ynet_deblur.yaml`**
   ```yaml
   defaults:
     - override /trainer: gpu  # ✅ Added
   ```

2. **`configs/experiment/ynet_deblur_residual.yaml`**
   ```yaml
   defaults:
     - override /trainer: gpu  # ✅ Added
   ```

3. **`configs/experiment/ynet_attention.yaml`**
   ```yaml
   defaults:
     - override /trainer: gpu  # ✅ Added
   ```

4. **`configs/experiment/unet_multichannel.yaml`**
   ```yaml
   defaults:
     - override /trainer: gpu  # ✅ Added
   ```

5. **`configs/experiment/edsr.yaml`**
   ```yaml
   defaults:
     - override /trainer: gpu  # ✅ Added
   ```

### ✅ Loss Weights Already Corrected

**`configs/model/sodiumsr_deblur.yaml`** already has the correct weights:
```yaml
loss_weights:
  accuracy_ssim: 0.60          # Primary: match sharp target structure
  perceptual_vgg: 0.25         # Secondary: recover fine details
  gradient_loss: 0.10          # Tertiary: edge sharpness
  data_consistency_l1: 0.05    # Quaternary: plausibility constraint
```

This balances:
- **High SSIM (60%)**: Primary accuracy to sharp target
- **Moderate VGG (25%)**: Perceptual detail recovery
- **Low Gradient (10%)**: Edge preservation
- **Very Low L1 (5%)**: Just enough data consistency with blurry input

## Expected Behavior After Fix

### Before (CPU):
```
Sanity check: 11 seconds per batch
Training: Would take months
Status: Skipped training entirely
```

### After (GPU):
```
Sanity check: 1-2 seconds per batch
Training: ~30-60 seconds per epoch
Status: Will actually train! ✅
```

## How to Run

Now all experiment configs will use GPU by default:

```bash
# Deblurring with standard YNet
sbatch --export=EXP=ynet_deblur train_experiment.sh

# Deblurring with residual learning (recommended)
sbatch --export=EXP=ynet_deblur_residual train_experiment.sh

# Original attention-based YNet
sbatch --export=EXP=ynet_attention train_experiment.sh

# UNet baseline
sbatch --export=EXP=unet_multichannel train_experiment.sh

# EDSR baseline
sbatch --export=EXP=edsr train_experiment.sh
```

## Verification

After submitting, check the job log for:
```bash
# Should see GPU being used
grep "gpu" <logfile>

# Sanity check should be fast
grep "Sanity Checking" <logfile>
# Should show ~1-2 seconds, not 11 seconds

# Training should start
grep "Starting training" <logfile>
```

## GPU Trainer Config

Base configuration in `configs/trainer/gpu.yaml`:
```yaml
defaults:
  - default

accelerator: gpu
devices: 1
```

All experiment-specific trainer settings (gradient clipping, epochs, etc.) are preserved and override the base config as needed.

## Next Steps

1. ✅ All configs updated to use GPU
2. ✅ Loss weights optimized for deblurring
3. ✅ Ready to submit training jobs

Submit your preferred experiment:
```bash
# Recommended: Residual learning for deblurring
sbatch --export=EXP=ynet_deblur_residual train_experiment.sh
```

Training should now work properly! 🚀
