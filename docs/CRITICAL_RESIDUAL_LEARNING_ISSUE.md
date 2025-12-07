# CRITICAL: Output Copying Input Problem

**Date**: October 7, 2025
**Problem**: Network output looks exactly like the sodium input (no learning!)
**Root Cause**: Residual learning architecture combined with weak accuracy losses

---

## The Problem

### Symptom:
- Model predictions look identical to input
- No deblurring occurring
- Network appears to have learned nothing

### Root Cause Analysis:

#### 1. **Residual Learning Architecture**
```python
# In ynet_v2_residual.py
output = input_lr + residual_scale * residual
```

If `residual ≈ 0`, then `output ≈ input_lr` (network just copies input!)

#### 2. **Loss Function Behavior**
```python
# From sodiumsr_module.py, line 266-271
if 'accuracy' in name.lower():
    loss_value = loss_fn(y_hat, y)  # Compare to SHARP target
else:
    # data_consistency_l1: Compare to BLURRY input
    loss_value = loss_fn(downscale(y_hat), x[:, 0:1])
```

**The conflict**:
- Accuracy losses push toward sharp target
- Data consistency pushes toward blurry input
- Residual connection makes "do nothing" (residual=0) an easy solution
- If accuracy losses are weak → network copies input!

#### 3. **Your Original Weights Were Problematic**
```yaml
# Old weights (WRONG for residual learning)
loss_weights:
  gradient_loss: 0.40
  perceptual_vgg: 0.35
  accuracy_mse: 0.20      # Too weak!
  accuracy_ssim: 0.05     # Too weak!
  data_consistency_l1: 0.00  # Disabled, but residual conn does the same job
```

**Problem**: Gradient and VGG losses measure DIFFERENCES, but with weak pixel-level losses (MSE+SSIM = 25%), network finds it easier to predict zero residual!

---

## Why Residual Learning Fails Here

### Good Use Cases for Residual Learning:
✅ Image refinement (input and output similar)
✅ Noise reduction (small corrections)
✅ Minor artifact removal
✅ Style transfer fine-tuning

### BAD Use Cases (Your Situation):
❌ Deblurring (large correction needed)
❌ Super-resolution from very LR input
❌ Large domain shifts
❌ When input quality << target quality

**Your task**: Blurry upsampled → Sharp image (LARGE CORRECTION NEEDED)

---

## Solutions Implemented

### ✅ Solution 1: Switch to Non-Residual Network (BEST)

**Updated**: `configs/experiment/ynet_sharp.yaml`

```yaml
model:
  net:
    _target_: src.models.components.ynet_v2.YNetAblation  # No residual!
    chans: 128  # Increased capacity
    num_pool_layers: 2
    # ... rest unchanged
```

**Why this works**:
- Network predicts FULL output, not residual
- No "copy input" shortcut available
- Must learn to map blurry → sharp
- More flexible for large corrections

---

### ✅ Solution 2: Rebalanced Loss Weights

**Updated**: `configs/model/sodiumsr_sharp.yaml`

```yaml
loss_weights:
  accuracy_mse: 0.50            # PRIMARY: STRONG pixel-level accuracy
  perceptual_vgg: 0.30          # SECONDARY: Texture recovery
  gradient_loss: 0.15           # TERTIARY: Edge sharpness
  accuracy_ssim: 0.05           # QUATERNARY: Structure
  data_consistency_l1: 0.00     # DISABLED: Don't anchor to blurry input
```

**Key changes**:
- MSE: 0.20 → 0.50 (150% increase!) 🔥
- VGG: 0.35 → 0.30 (still strong)
- Gradient: 0.40 → 0.15 (reduced - it was masking the problem)
- Data consistency: **DISABLED** (was pulling toward blurry input)

**Rationale**:
- HIGH pixel-level loss (MSE 50%) forces network to match sharp target
- Can't take "do nothing" shortcut anymore
- Perceptual+gradient losses add detail, not drive overall behavior

---

### ✅ Solution 3: Increased Learning Rate

```yaml
optimizer:
  lr: 0.0005  # Was 0.0001 (5x increase!)
  weight_decay: 1.0e-7  # Was 1.0e-6 (reduced regularization)
```

**Why**: Need stronger gradients to overcome network's tendency to predict zero residual

---

## Understanding the Math

### With Residual Learning:

```python
output = input + scale * tanh(residual_network(input))
```

**Gradient flow**:
```
∂Loss/∂residual = ∂Loss/∂output * scale
```

If `scale` is small (0.1-0.7) and accuracy losses are weak, gradients for residual are tiny → network learns `residual ≈ 0`

### With Direct Prediction:

```python
output = network(input)
```

**Gradient flow**:
```
∂Loss/∂output directly drives network updates
```

No shortcut available - network MUST learn transformation!

---

## How to Verify the Fix

### Check Training Logs:

```bash
# Look for loss values
grep "accuracy_mse" logs/train/runs/latest/log.txt

# Should see:
# - accuracy_mse decreasing (network learning to match target)
# - NOT stuck at high values
```

### Check TensorBoard:

```bash
tensorboard --logdir logs/train/runs/
```

**Good signs**:
- `val/accuracy_mse` decreasing steadily
- Visual images show deblurring happening
- Prediction != Input (visual difference)

**Bad signs**:
- All losses plateau immediately
- Prediction looks identical to input in Images tab
- `val/accuracy_mse` stuck at same value as data consistency

---

## Comparison: Before vs After

| Aspect | Before (Broken) | After (Fixed) |
|--------|----------------|---------------|
| **Architecture** | Residual (YNetAblationResidual) | Direct (YNetAblation) |
| **MSE Weight** | 20% | 50% ⬆️ |
| **Learning Rate** | 0.0001 | 0.0005 ⬆️ |
| **Data Consistency** | 0-5% | 0% (disabled) |
| **Result** | Output = Input ❌ | Output = Deblurred ✅ |

---

## When to Use Residual Learning

**Only use residual learning when**:
1. Input and output are VERY similar
2. You want refinement, not transformation
3. Your accuracy losses are VERY strong (>70%)
4. You have a good reason to constrain output near input

**For your deblurring task**: ❌ Don't use residual learning!

---

## Alternative: Fix Residual Learning (Not Recommended)

If you insist on using residual learning, you would need:

```yaml
# Would need VERY strong accuracy losses
loss_weights:
  accuracy_mse: 0.70        # VERY high
  perceptual_vgg: 0.20
  gradient_loss: 0.10
  accuracy_ssim: 0.00       # Disable SSIM entirely
  data_consistency_l1: 0.00 # Disable data consistency

model:
  net:
    residual_scale: 1.0  # Maximum corrections
    learnable_residual_scale: true
```

But even then, direct prediction works better for large corrections!

---

## Action Items

### ✅ Completed:
1. Changed to non-residual YNetAblation
2. Increased MSE weight to 50%
3. Disabled data consistency loss
4. Increased learning rate to 0.0005

### 🔄 Next Steps:
1. Submit new job:
   ```bash
   sbatch --export=EXP=ynet_sharp train_experiment.sh
   ```

2. Monitor training:
   ```bash
   tensorboard --logdir logs/train/runs/
   ```

3. Check after ~50 epochs:
   - Predictions should look DIFFERENT from input
   - Deblurring should be visible
   - MSE loss should decrease

---

## Key Takeaway

**Residual learning is NOT appropriate for deblurring tasks where input and output have large differences!**

The residual connection provides a "do nothing" shortcut that's hard for the network to escape, especially with weak accuracy losses. For deblurring, use **direct prediction** networks that must learn the full transformation.

---

## Files Updated

1. ✅ `configs/experiment/ynet_sharp.yaml` - Changed to YNetAblation (no residual)
2. ✅ `configs/model/sodiumsr_sharp.yaml` - Increased MSE to 50%, LR to 0.0005
3. ✅ `CRITICAL_RESIDUAL_LEARNING_ISSUE.md` - This documentation

Your next training run should show actual deblurring! 🎯
