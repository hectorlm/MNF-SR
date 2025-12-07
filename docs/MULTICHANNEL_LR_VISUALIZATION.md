# Multi-Channel LR Input Visualization Update

**Date**: October 6, 2025
**Change**: Modified prediction saving to create montages for multi-channel LR inputs

## Problem

When saving test predictions, multi-channel LR inputs (e.g., [rNa_lr, PD, T1, T2]) were being overlapped as if they were RGB channels, making it impossible to see individual modalities clearly.

## Solution

Updated `_save_predictions()` to detect multi-channel inputs and create a **tiled montage** instead of overlapping channels.

## Implementation

### Updated Method: `_save_predictions()`

```python
# Check if LR input has multiple channels
if x[i].shape[0] > 1:
    # Multi-channel input: create a tiled montage
    x_montage = self._create_tiled_image(x[i])
    # Convert to tensor and save
    x_montage_tensor = torch.from_numpy(x_montage).unsqueeze(0)
    vutils.save_image(x_montage_tensor, 
                    predictions_dir / f"{filename_stem}_lr.png", 
                    normalize=True)
else:
    # Single channel: save directly
    vutils.save_image(x[i], 
                    predictions_dir / f"{filename_stem}_lr.png", 
                    normalize=True)
```

### Updated Method: `_create_tiled_image()`

Now handles torch tensors in addition to numpy arrays:

```python
def _create_tiled_image(self, multi_channel_image):
    """Create a tiled version of a multi-channel image.
    
    Args:
        multi_channel_image: Tensor of shape [C, H, W] or numpy array
        
    Returns:
        Numpy array with tiled layout
    """
    # Convert to numpy if it's a tensor
    if isinstance(multi_channel_image, torch.Tensor):
        multi_channel_image = multi_channel_image.cpu().numpy()
    
    # ... create grid layout ...
```

## Visual Layout

For 4-channel input (rNa_lr, PD, T1, T2):

### Before:
```
[Overlapped channels - can't distinguish individual modalities]
```

### After:
```
┌─────────┬─────────┐
│ rNa_lr  │   PD    │  <- 2x2 grid
├─────────┼─────────┤
│   T1    │   T2    │
└─────────┴─────────┘
```

Each channel is displayed separately in a grid layout, making it easy to:
- See each anatomical prior (PD, T1, T2) 
- Compare the blurry rNa_lr to the sharp rNa_hr prediction
- Verify data quality for each modality

## File Structure

### Saved Files (per slice):
```
predictions/
  Subj1_slice000_lr.png   <- Montage of 4 channels (2x2 grid)
  Subj1_slice000_sr.png   <- Model prediction (single channel)
  Subj1_slice000_hr.png   <- Ground truth (single channel)
```

### Grid Layout Algorithm:
- **Grid size**: `ceil(sqrt(num_channels))`
- **For 4 channels**: 2×2 grid
- **For 3 channels**: 2×2 grid (one empty slot)
- **For 6 channels**: 3×3 grid (three empty slots)
- **Padding**: 2 pixels between tiles for visual separation

## Benefits

1. **Better Visualization**: Can see each input modality clearly
2. **Easier Debugging**: Verify quality of each anatomical prior
3. **Publication Ready**: Clear visualization for papers/presentations
4. **Backward Compatible**: Single-channel inputs still work as before

## Example Output

For a 4-channel input [rNa_lr, PD, T1, T2] at 160×160 resolution:

- **LR montage**: ~322×322 pixels (2×2 grid with padding)
- **SR prediction**: 160×160 pixels
- **HR target**: 160×160 pixels

Each channel in the montage is individually normalized to [0, 1] for optimal contrast.

## Testing

This change applies to:
- ✅ `ynet_deblur` experiment (4-channel input)
- ✅ `ynet_deblur_residual` experiment (4-channel input)
- ✅ `ynet_attention` experiment (4-channel input)
- ✅ Any experiment with multi-channel inputs

Single-channel experiments are unaffected.

## Notes

- Each channel is normalized independently for best visualization
- Empty grid slots (if any) remain black
- Padding between tiles is 2 pixels (adjustable in code)
- Output format is PNG (lossless)
