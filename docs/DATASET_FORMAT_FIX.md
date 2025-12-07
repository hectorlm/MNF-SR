# Dataset Return Format Fix

## Issue

Training failed with error:
```python
TypeError: string indices must be integers
```

At line in `ynet_v2.py`:
```python
output_lr = x[:, 0:1, :, :]  # First channel (rNa_lr)
```

## Root Cause

The `NaSRDataset.__getitem__()` method was returning a **dictionary**:
```python
return {'input': x, 'target': y, 'metadata': self.metadata[idx]}
```

But `SodiumSRLitModule.model_step()` expected a **tuple**:
```python
def model_step(self, batch: Tuple[torch.Tensor, torch.Tensor, list], training: bool = False):
    x, y, filenames = batch  # Expects tuple unpacking!
```

When Python tried to unpack the dictionary, `x` became the string `'input'` (the first dictionary key), causing the error `string indices must be integers` when trying to slice it.

## Solution

Changed `NaSRDataset.__getitem__()` to return a tuple:

```python
def __getitem__(self, idx):
    x = self.inputs[idx].clone()
    y = self.targets[idx].clone()
    
    if self.augment:
        x, y = self._augment_sample(x, y)
    
    # Return tuple (input, target, metadata) for compatibility with SodiumSRLitModule
    return x, y, self.metadata[idx]
```

## Files Modified

1. **`src/data/nasr_datamodule.py`**
   - Changed `__getitem__` return from dict to tuple
   - Added comment explaining the format requirement

2. **`verify_channel_order.py`**
   - Updated to unpack tuple instead of accessing dict keys

## Testing

After fix, verification passes:
```
✓ Dataset loaded successfully
  Input shape: torch.Size([4, 160, 160])
  Target shape: torch.Size([1, 160, 160])
```

## Important: Clear Cache!

Since the return format changed, you **must** clear the cache:
```bash
rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*
```

## Training Ready

The model now receives the correct tensor format and can train successfully:
```python
x, y, filenames = batch
# x: torch.Tensor [batch, 4, 160, 160]  ✓
# y: torch.Tensor [batch, 1, 160, 160]  ✓
# filenames: list of metadata dicts     ✓
```
