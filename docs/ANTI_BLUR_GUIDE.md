# Anti-Blur Optimization Guide

**Date**: October 7, 2025
**Problem**: Network outputs are blurry, lacking sharp details and edges
**Solution**: Multiple strategies to increase output sharpness

---

## Root Causes of Blur

### 1. **SSIM-Dominated Loss (80%)** ❌
**Problem**: Your original config had `accuracy_ssim: 0.80`
- SSIM optimizes for perceptual similarity
- SSIM doesn't penalize blur strongly
- Result: Smooth, blurry outputs

### 2. **Low Residual Scale (0.1)** ❌
**Problem**: `residual_scale: 0.1` = only 10% corrections allowed
- Network can barely modify the blurry input
- Output limited to: `input + 0.1 × residual`
- Result: Output stays close to blurry input

### 3. **Weak Gradient Loss (15%)** ❌
**Problem**: Not enough emphasis on edge sharpness
- Gradient loss preserves edges
- Low weight = blurry edges
- Result: Smooth transitions instead of sharp boundaries

### 4. **High Regularization** ❌
**Problem**: High dropout (0.1) + weight decay
- Over-regularization smooths predictions
- Result: Conservative, blurry outputs

---

## Solutions Implemented

### ✅ Solution 1: Updated Loss Weights (sodiumsr_deblur.yaml)

**Before (Blurry)**:
```yaml
loss_weights:
  accuracy_ssim: 0.80      # Too high!
  perceptual_vgg: 0.25
  gradient_loss: 0.15      # Too low!
  data_consistency_l1: 0.00
```

**After (Sharp)**:
```yaml
loss_weights:
  perceptual_vgg: 0.35     # PRIMARY: Texture recovery
  gradient_loss: 0.30      # SECONDARY: Edge sharpness (2x increase!)
  accuracy_mse: 0.20       # TERTIARY: Pixel accuracy
  accuracy_ssim: 0.10      # QUATERNARY: Reduced 8x (avoid blur)
  data_consistency_l1: 0.05
```

**Key Changes**:
- Gradient loss: 15% → 30% (100% increase) 🔥
- SSIM: 80% → 10% (87.5% decrease) 🔥
- Added MSE for pixel-level sharpness
- VGG now uses 3 layers [11, 18, 25] for multi-scale details

---

### ✅ Solution 2: Aggressive Config (sodiumsr_sharp.yaml)

Even more aggressive for maximum sharpness:

```yaml
loss_weights:
  gradient_loss: 0.40      # PRIMARY: Maximum edge preservation!
  perceptual_vgg: 0.35     # Multi-scale (4 layers: [6,11,18,25])
  accuracy_mse: 0.20
  accuracy_ssim: 0.05      # MINIMAL (SSIM causes blur)
  data_consistency_l1: 0.00  # Disabled (prioritize sharpness)
```

**When to use**: If `sodiumsr_deblur.yaml` outputs are still blurry

---

### ✅ Solution 3: Increased Residual Scale

**File**: `configs/experiment/ynet_sharp.yaml`

```yaml
model:
  net:
    residual_scale: 0.5              # INCREASED: 50% corrections (was 10%)
    learnable_residual_scale: true   # Let network optimize scale
    drop_prob: 0.05                  # REDUCED: Less smoothing (was 0.1)
```

**Impact**:
- Network can make stronger corrections
- Output range: `input + 0.5 × residual` (was `+ 0.1 × residual`)
- Learnable scale adapts during training

---

### ✅ Solution 4: Reduced Regularization

```yaml
# In ynet_sharp.yaml
model:
  net:
    drop_prob: 0.05  # Reduced from 0.1

optimizer:
  lr: 0.0001         # Slightly higher (was 0.00005)
  weight_decay: 1.0e-6  # Reduced from 1.0e-5

trainer:
  gradient_clip_val: 1.0  # Increased from 0.5 (allow stronger updates)
```

**Impact**:
- Less dropout = less smoothing
- Lower weight decay = less regularization blur
- Higher gradient clipping = stronger edge updates

---

## How to Use

### Option A: Moderate Anti-Blur (Recommended First)

Uses updated `sodiumsr_deblur.yaml`:

```bash
sbatch --export=EXP=ynet_deblur_residual train_experiment.sh
```

**Changes**:
- Gradient loss: 30% (was 15%)
- SSIM: 10% (was 80%)
- MSE: 20% (new)
- VGG: 35% with 3 layers

---

### Option B: Aggressive Anti-Blur (If Still Blurry)

Uses new `sodiumsr_sharp.yaml` + `ynet_sharp.yaml`:

```bash
sbatch --export=EXP=ynet_sharp train_experiment.sh
```

**Changes**:
- Gradient loss: 40% (PRIMARY)
- SSIM: 5% (MINIMAL)
- Residual scale: 0.5 (LEARNABLE)
- Dropout: 0.05 (REDUCED)
- VGG: 4 layers [6,11,18,25]

---

### Option C: Manual Residual Scale Adjustment

Edit your current config:

```yaml
# In ynet_deblur_residual.yaml
model:
  net:
    residual_scale: 0.3  # Try 0.3, 0.5, or 0.7
    learnable_residual_scale: true  # Enable adaptive scaling
```

Then rerun:
```bash
sbatch --export=EXP=ynet_deblur_residual train_experiment.sh
```

---

## Expected Results

### With Updated Configs:

| Metric | Before (Blurry) | After (Sharp) |
|--------|----------------|---------------|
| **Edge clarity** | Smooth | Sharp |
| **Detail recovery** | Moderate | High |
| **Texture quality** | Smooth | Rich |
| **SSIM** | Very high (0.95+) | Moderate (0.85-0.90) |
| **PSNR** | High | Moderate |
| **Perceptual quality** | Blurry but similar | Sharp and detailed |

**Note**: SSIM and PSNR might decrease slightly, but perceptual quality will improve!

---

## Monitoring Training

### In TensorBoard:

Watch these metrics:
```bash
tensorboard --logdir logs/train/runs/
```

**Good signs** (sharpness improving):
- ✅ `val/gradient_loss` decreasing (edges getting sharper)
- ✅ `val/perceptual_vgg` decreasing (better texture)
- ✅ Visual inspection: edges look crisper in Images tab

**Bad signs** (still blurry):
- ❌ `val/accuracy_ssim` too high (> 0.95)
- ❌ Images still smooth in TensorBoard
- ❌ `val/gradient_loss` plateaued high

---

## Troubleshooting

### Issue: Still Blurry After Changes

**Try**:
1. Increase `gradient_loss` weight: 0.30 → 0.50
2. Increase `residual_scale`: 0.5 → 0.7 or 1.0
3. Reduce `accuracy_ssim` weight: 0.10 → 0.05 or 0.00
4. Use `sodiumsr_sharp.yaml` config

### Issue: Too Much Noise/Artifacts

**Try**:
1. Slightly increase `accuracy_ssim`: 0.10 → 0.15
2. Reduce `gradient_loss`: 0.30 → 0.20
3. Reduce `residual_scale`: 0.5 → 0.3
4. Increase dropout: 0.05 → 0.08

### Issue: Training Unstable

**Try**:
1. Reduce learning rate: 0.0001 → 0.00005
2. Increase gradient clipping: 1.0 → 0.5
3. Set `learnable_residual_scale: false`
4. Reduce batch size: 32 → 16

---

## Comparison: Config Files

| Config | SSIM | Gradient | VGG | MSE | Residual Scale | Use Case |
|--------|------|----------|-----|-----|----------------|----------|
| **sodiumsr_deblur.yaml** (updated) | 10% | 30% | 35% | 20% | - | Balanced anti-blur |
| **sodiumsr_sharp.yaml** (new) | 5% | 40% | 35% | 20% | - | Aggressive sharpness |
| **ynet_sharp.yaml** (new) | 5% | 40% | 35% | 20% | 0.5 (learnable) | Maximum sharpness |

---

## Quick Start

### 1. Try Moderate Anti-Blur First:
```bash
sbatch --export=EXP=ynet_deblur_residual train_experiment.sh
```
*(Uses updated sodiumsr_deblur.yaml)*

### 2. If Still Blurry, Try Aggressive:
```bash
sbatch --export=EXP=ynet_sharp train_experiment.sh
```
*(Uses new sodiumsr_sharp.yaml + increased residual scale)*

### 3. Monitor Results:
```bash
# Check latest predictions
ls -lht logs/train/runs/*/predictions/*.png | head -20

# View in TensorBoard
tensorboard --logdir logs/train/runs/
```

---

## Theory: Why This Works

### SSIM Causes Blur:
- SSIM measures structural similarity
- High SSIM can be achieved with blurry images
- Network learns to smooth outputs for higher SSIM

### Gradient Loss Promotes Sharpness:
- Directly penalizes smooth edges
- Uses Sobel operators to detect edge differences
- Forces network to maintain sharp boundaries

### VGG Perceptual Loss:
- Captures texture details at multiple scales
- Higher layers = fine details
- Multi-layer (3-4 layers) = better texture recovery

### MSE for Pixel Accuracy:
- Penalizes pixel-level errors
- Complements perceptual losses
- Helps with fine detail recovery

### Residual Learning:
- Allows network to make corrections to blurry input
- Higher scale = stronger corrections possible
- Learnable scale = optimal adaptation

---

## References

- Original blurry config: Loss weights with 80% SSIM
- Updated configs: `sodiumsr_deblur.yaml`, `sodiumsr_sharp.yaml`
- Experiment configs: `ynet_deblur_residual.yaml`, `ynet_sharp.yaml`
- Architecture: `ynet_v2_residual.py` with adjustable residual scale
