# Output Activation Functions Removed for Standardization

## Problem

All network architectures had output activation functions that constrain outputs to [0, 1] range:
- **YNetAblation**: `torch.clamp(output, 0, 1)` 
- **YNet**: `F.hardtanh(output, 0, 1)`
- **UNet**: `F.hardtanh(output, min_val=0, max_val=1)`
- **EDSR**: `torch.sigmoid(x)`

With z-score standardization, target values can be outside [0, 1] (e.g., `[-0.3, 10.3]`), so these activations would:
1. **Clip/compress** the output to [0, 1]
2. **Prevent** the network from learning the correct standardized values
3. **Cause large errors** since predictions are constrained but targets are not

## Solution

**Removed all output activation functions** from all network architectures.

### Changes Made

#### 1. YNetAblation (`src/models/components/ynet_v2.py`, line ~207)
```python
# BEFORE:
output = self.final_up_conv(output)
output = torch.clamp(output, 0, 1)  # ❌ Clips to [0, 1]
return output

# AFTER:
output = self.final_up_conv(output)
return output  # ✅ Any range
```

#### 2. YNet (`src/models/components/ynet.py`, line ~161)
```python
# BEFORE:
output = self.up_last(output)
output = F.hardtanh(output, 0, 1)  # ❌ Clips to [0, 1]
return output

# AFTER:
output = self.up_last(output)
return output  # ✅ Any range
```

#### 3. UNet (`src/models/components/unet.py`, line ~145)
```python
# BEFORE:
output = self.up_transpose_last(output)
output = F.hardtanh(output, min_val=0, max_val=1)  # ❌ Clips to [0, 1]
return output

# AFTER:
output = self.up_transpose_last(output)
return output  # ✅ Any range
```

#### 4. EDSR (`src/models/components/edsr.py`, line ~150)
```python
# BEFORE:
x = self.tail(res)
return torch.sigmoid(x)  # ❌ Squashes to [0, 1]

# AFTER:
x = self.tail(res)
return x  # ✅ Any range
```

## Why This Works

### For Standardized Data (z-score)
- **Target range**: Typically [-3, 3] (99.7% of values within 3σ)
- **Network output**: Unrestricted - can learn any range
- **Loss functions**: Work with any range (we fixed SSIM and VGG)
- **Result**: Network can properly regress to standardized targets

### For Normalized Data [0, 1]
- **Target range**: [0, 1]
- **Network output**: Unrestricted, but loss will push it toward [0, 1]
- **Result**: Still works! Network learns to output [0, 1] through the loss

### Backward Compatibility
- ✅ Works with `normalization_method: "standardize"`
- ✅ Still works with `normalization_method: "normalize"`
- ✅ Network learns the appropriate range from the data

## Technical Reasoning

1. **Regression task**: Super-resolution is regression, not classification
2. **No range constraint**: Final layer should be linear (just `Conv2d`)
3. **Loss-driven learning**: MSE/L1 loss will guide output to correct range
4. **Universal solution**: Works for any preprocessing method

## What Changed Architecturally

### Before (Constrained Output)
```
Conv Layers → Final Conv → Activation [0,1] → Output
                             ↑
                          Problem!
```

### After (Unconstrained Output)
```
Conv Layers → Final Conv → Output (any range)
                            ↑
                         ✅ Correct!
```

## Impact on Training

### With Normalized Data [0, 1]
- No practical difference
- Network naturally learns to output [0, 1] through loss
- Slightly more freedom (can overshoot/undershoot during training)

### With Standardized Data (z-score)
- **Essential change** - otherwise training would fail
- Network can now learn to output standardized values
- Loss functions guide it to match target distribution

## Testing

After this change, the network should:
1. ✅ Train without errors on standardized data
2. ✅ Output values matching the target range (not clipped to [0, 1])
3. ✅ Achieve better performance on multi-modal MRI

## Files Modified

1. `src/models/components/ynet_v2.py` - Removed `torch.clamp(output, 0, 1)`
2. `src/models/components/ynet.py` - Removed `F.hardtanh(output, 0, 1)`
3. `src/models/components/unet.py` - Removed `F.hardtanh(output, 0, 1)`
4. `src/models/components/edsr.py` - Removed `torch.sigmoid(x)`

## Summary

| Network | Before | After | Status |
|---------|--------|-------|--------|
| **YNetAblation** | `clamp(0, 1)` | No activation | ✅ Fixed |
| **YNet** | `hardtanh(0, 1)` | No activation | ✅ Fixed |
| **UNet** | `hardtanh(0, 1)` | No activation | ✅ Fixed |
| **EDSR** | `sigmoid` | No activation | ✅ Fixed |

**Result**: All networks now support standardization! Training can proceed with z-score normalized multi-modal MRI data. 🎉

## Important Notes

⚠️ **Inference/Visualization**: When visualizing outputs:
- If using standardization, you may need to rescale to [0, 1] for display
- Outputs will have same distribution as targets (mean≈0, std≈1)
- This is **correct behavior** for standardized data!

✅ **Next Steps**:
1. Clear cache: `rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*`
2. Train: `sbatch --export=EXP=ynet_attention train_experiment.sh`
3. Monitor that losses decrease normally
