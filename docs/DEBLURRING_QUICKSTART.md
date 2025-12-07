# Quick Start: Deblurring Experiments

## What Changed?

Your problem is now **deblurring** (not SR), so I've optimized everything for that task.

## New Files Created

### 1. **Gradient Loss** (Edge Preservation)
- File: `src/utils/losses.py` (added GradientLoss class)
- What: Uses Sobel operators to preserve edges during deblurring

### 2. **Residual Learning Network** (Better Deblurring)
- File: `src/models/components/ynet_v2_residual.py`
- What: Predicts residuals instead of full output
- Formula: `output = input + 0.1 × residual`

### 3. **Deblurring-Optimized Model Config**
- File: `configs/model/sodiumsr_deblur.yaml`
- Loss weights: L1=45%, VGG=25%, Gradient=15%, SSIM=15%

### 4. **Two New Experiment Configs**
- `configs/experiment/ynet_deblur.yaml` - Standard YNet + optimized losses
- `configs/experiment/ynet_deblur_residual.yaml` - Residual YNet (recommended)

## How to Run

### Recommended: Residual Learning Version
```bash
sbatch --export=EXP=ynet_deblur_residual train_experiment.sh
```

### Alternative: Standard Version
```bash
sbatch --export=EXP=ynet_deblur train_experiment.sh
```

## Key Differences from Previous Setup

| Aspect | Before (SR) | After (Deblurring) |
|--------|-------------|-------------------|
| SSIM weight | 98% | 15% |
| L1 weight | 1% | 45% |
| VGG weight | 1% | 25% |
| Gradient loss | ❌ None | ✅ 15% |
| Residual learning | ❌ No | ✅ Yes (recommended) |

## What to Expect

1. **Better edge sharpness** (gradient loss)
2. **No more saturation** (residual learning)
3. **Smoother convergence** (optimized weights)
4. **Better detail recovery** (higher VGG weight)

## Monitor in TensorBoard

```bash
tensorboard --logdir logs/train/runs/
```

Watch for:
- `val/gradient_loss` decreasing (edges getting sharper)
- `debug/saturation_pct` < 10% (no saturation)
- Visual quality in Images tab

## Full Documentation

See `DEBLURRING_OPTIMIZATION.md` for complete details.
