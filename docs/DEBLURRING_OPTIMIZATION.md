# Deblurring Optimization Guide

**Date**: October 6, 2025
**Purpose**: Optimize the pipeline for deblurring upsampled low-resolution sodium images

---

## Problem Context

The NaSR task has been reframed from **super-resolution** to **deblurring**:

```
Original: LR sodium (56×56) → SR sodium (160×160)
Current:  LR sodium upsampled with bilinear (160×160) → Deblurred sodium (160×160)
```

This changes the optimization strategy significantly.

---

## Key Changes Implemented

### 1. **Gradient Loss Added** ✅
**File**: `src/utils/losses.py`

```python
class GradientLoss(nn.Module):
    """Edge-preserving loss using Sobel operators"""
```

**Why**: Deblurring needs to recover sharp edges that were blurred during interpolation.

**Usage**:
```yaml
loss_functions:
  gradient_loss:
    _target_: src.utils.losses.GradientLoss
    reduction: mean
```

---

### 2. **Residual Learning Network** ✅
**File**: `src/models/components/ynet_v2_residual.py`

**Architecture**:
```python
class YNetAblationResidual(nn.Module):
    """Predicts residuals instead of full output"""
    
    def forward(self, x):
        # ... encoder/decoder ...
        residual = tanh(decoder_output)  # [-1, 1]
        output = input_lr + 0.1 * residual
        return clamp(output, 0, 1)
```

**Benefits**:
- Easier learning (predict correction, not full image)
- More stable training (prevents saturation)
- Standard practice in deblurring/refinement tasks

---

### 3. **Optimized Loss Weights for Deblurring** ✅
**File**: `configs/model/sodiumsr_deblur.yaml`

#### Before (SR-optimized):
```yaml
loss_weights:
  accuracy_ssim: 0.98      # Dominated by structure
  data_consistency_l1: 0.01  # Very low fidelity
  perceptual_vgg: 0.01      # Very low detail recovery
```

#### After (Deblurring-optimized):
```yaml
loss_weights:
  data_consistency_l1: 0.45    # Primary: maintain input
  perceptual_vgg: 0.25          # Secondary: recover details
  gradient_loss: 0.15           # Tertiary: preserve edges
  accuracy_ssim: 0.15           # Quaternary: structure
```

**Rationale**:
- **L1 (45%)**: Keep the upsampled content (data fidelity)
- **VGG (25%)**: Recover textures and fine details
- **Gradient (15%)**: Sharpen edges (critical for deblurring)
- **SSIM (15%)**: Maintain overall structure

---

## How to Use

### Option 1: Standard YNet with Optimized Losses
**Recommended for**: Quick testing, comparing to baseline

```bash
# Submit training job
sbatch --export=EXP=ynet_deblur train_experiment.sh

# Or run directly
python train.py experiment=ynet_deblur
```

**Config**: `configs/experiment/ynet_deblur.yaml`
**Architecture**: Standard YNetAblation (existing)
**Losses**: Deblurring-optimized weights

---

### Option 2: YNet with Residual Learning (Recommended)
**Recommended for**: Best deblurring performance

```bash
# Submit training job
sbatch --export=EXP=ynet_deblur_residual train_experiment.sh

# Or run directly
python train.py experiment=ynet_deblur_residual
```

**Config**: `configs/experiment/ynet_deblur_residual.yaml`
**Architecture**: YNetAblationResidual (new)
**Losses**: Deblurring-optimized weights
**Special**: Predicts residuals, scaled by 0.1

---

## Experiment Configs Comparison

| Feature | ynet_attention | ynet_deblur | ynet_deblur_residual |
|---------|---------------|-------------|----------------------|
| **Architecture** | YNetAblation | YNetAblation | YNetAblationResidual |
| **Loss Weights** | SR-optimized | Deblur-optimized | Deblur-optimized |
| **Residual Learning** | ❌ No | ❌ No | ✅ Yes |
| **Gradient Loss** | ❌ No | ✅ Yes | ✅ Yes |
| **L1 Weight** | 0.01 | 0.45 | 0.45 |
| **VGG Weight** | 0.01 | 0.25 | 0.25 |
| **SSIM Weight** | 0.98 | 0.15 | 0.15 |
| **Use Case** | SR baseline | Deblur baseline | Deblur optimized |

---

## Expected Improvements

### 1. **Better Edge Preservation**
- Gradient loss explicitly optimizes for sharp edges
- Should see crisper boundaries in deblurred images

### 2. **Reduced Saturation Issues**
- Residual learning prevents model from predicting all 1s or 0s
- More stable training dynamics

### 3. **Faster Convergence**
- Predicting residuals is easier than full images
- Should see good results in fewer epochs

### 4. **Better Detail Recovery**
- Higher VGG weight (25% vs 1%) emphasizes texture recovery
- Perceptual loss helps recover high-frequency details lost in upsampling

---

## Training Parameters

All configs use these optimized hyperparameters:

```yaml
optimizer:
  lr: 0.00005              # Conservative for stability
  weight_decay: 1.0e-5     # Light regularization

scheduler:
  patience: 50             # Reduce LR after 50 epochs plateau
  factor: 0.5              # Reduce by 50%

trainer:
  gradient_clip_val: 0.5   # Prevent explosion
  max_epochs: 2000
  
callbacks:
  early_stopping:
    patience: 300          # More patient for deblurring
```

---

## Monitoring Training

### Key Metrics to Watch

1. **val/total_loss**: Should decrease steadily
2. **val/data_consistency_l1**: Should be low (< 0.05)
3. **val/gradient_loss**: Should decrease (indicates sharpening)
4. **val/perceptual_vgg**: Should decrease (detail recovery)
5. **debug/pred_mean**: Should match target_mean
6. **debug/saturation_pct**: Should be low (< 10%)

### TensorBoard

```bash
# View training progress
tensorboard --logdir logs/train/runs/
```

Check:
- **Images tab**: Visual quality of predictions
- **Scalars tab**: Loss curves
- **Debug metrics**: Saturation percentage

---

## Troubleshooting

### Issue 1: Predictions Still Saturated
**Solution**: 
- Check `debug/saturation_pct` in TensorBoard
- If > 50%, reduce learning rate further
- Try increasing `residual_scale` to 0.2

### Issue 2: Predictions Too Blurry
**Solution**:
- Increase `gradient_loss` weight (0.15 → 0.25)
- Increase `perceptual_vgg` weight (0.25 → 0.35)
- Reduce `data_consistency_l1` weight (0.45 → 0.35)

### Issue 3: Training Unstable
**Solution**:
- Reduce learning rate (0.00005 → 0.00001)
- Increase gradient clipping (0.5 → 0.3)
- Use fixed `residual_scale` (not learnable)

### Issue 4: No Improvement Over Baseline
**Solution**:
- Check if input is actually upsampled (not original LR)
- Verify normalization is applied correctly
- Try increasing batch size for more stable gradients

---

## File Structure

```
configs/
  model/
    sodiumsr_deblur.yaml           # Deblurring-optimized losses
  experiment/
    ynet_deblur.yaml               # Standard YNet + deblur losses
    ynet_deblur_residual.yaml      # Residual YNet + deblur losses

src/
  models/
    components/
      ynet_v2_residual.py          # New: Residual learning variant
  utils/
    losses.py                       # Updated: Added GradientLoss
```

---

## Comparison to Previous Approach

### SR Approach (Previous)
- Input: LR 56×56 upsampled to 160×160
- Loss: 98% SSIM + 1% L1 + 1% VGG
- Goal: Increase resolution
- Problem: Not optimized for deblurring

### Deblurring Approach (New)
- Input: LR 56×56 upsampled to 160×160 (same)
- Loss: 45% L1 + 25% VGG + 15% Gradient + 15% SSIM
- Goal: Remove blur, recover details
- Advantage: Optimized for the actual task

---

## Next Steps

1. **Start with Option 2** (residual learning):
   ```bash
   sbatch --export=EXP=ynet_deblur_residual train_experiment.sh
   ```

2. **Monitor first 50 epochs**:
   - Check TensorBoard for saturation
   - Watch gradient_loss decreasing
   - Verify images are getting sharper

3. **Compare to baseline**:
   - Run Option 1 (standard) for comparison
   - Evaluate which gives better visual quality

4. **Fine-tune if needed**:
   - Adjust loss weights based on results
   - Try different `residual_scale` values

---

## References

- Original config: `configs/experiment/ynet_attention.yaml`
- Normalization reversion: `NORMALIZATION_REVERSION.md`
- Dataset format: `DATASET_FORMAT_FIX.md`
