# Test Prediction Saving Fix

## Problem

When running testing after training (`test_after_training: True`), the model crashed with:
```python
KeyError: 0
File "src/models/sodiumsr_module.py", line 607, in _save_predictions
    metadata = metadata_list[i]
```

### Root Cause

The issue had **two parts**:

1. **Initial problem**: The `_save_predictions()` function expected `filenames` to be a list of file paths, but the NaSRDataset returns **metadata dictionaries**.

2. **Deeper problem**: PyTorch's default `collate_fn` doesn't know how to batch dictionaries. When it encounters:
   ```python
   [{'subject': 'Subj1', 'slice': 0}, {'subject': 'Subj1', 'slice': 1}, ...]
   ```
   It tries to create a batched dictionary with keys as indices:
   ```python
   {'subject': ['Subj1', 'Subj1', ...], 'slice': [0, 1, ...]}
   ```
   But instead it was creating `{0: {...}, 1: {...}, ...}` which caused `KeyError: 0` when accessing `metadata_list[i]`.

## Solution

The fix required **two changes**:

### 1. Custom Collate Function (NaSRDataModule)

Added a custom `collate_fn` to properly batch metadata as a list of dictionaries:

**File**: `src/data/nasr_datamodule.py`

```python
@staticmethod
def collate_fn(batch):
    """Custom collate function to handle metadata dictionaries.
    
    PyTorch's default collate tries to batch dictionaries by keys,
    but we want to keep metadata as a list of dicts.
    """
    # Separate the batch into inputs, targets, and metadata
    inputs = torch.stack([item[0] for item in batch])
    targets = torch.stack([item[1] for item in batch])
    metadata = [item[2] for item in batch]  # Keep as list of dicts
    
    return inputs, targets, metadata
```

Then added `collate_fn=self.collate_fn` to all three dataloaders (train, val, test).

### 2. Updated _save_predictions() (SodiumSRModule)

Updated the function to handle metadata dictionaries:

**File**: `src/models/sodiumsr_module.py`

```python
# BEFORE:
x, y, filenames = batch
for i in range(x.size(0)):
    filename_stem = Path(filenames[i]).stem  # ❌ KeyError: filenames is a dict
    
# AFTER:
x, y, metadata_list = batch  # metadata_list is now a proper list
for i in range(x.size(0)):
    metadata = metadata_list[i]  # Access list element (now works!)
    subject = metadata.get('subject', f'unknown')
    slice_idx = metadata.get('slice', i)
    filename_stem = f"{subject}_slice{slice_idx:03d}"  # ✅ Creates proper filename
```

### Generated Filenames

Now creates descriptive filenames from metadata:
- `Subj1_slice028_lr.png` - Low-resolution input
- `Subj1_slice028_sr.png` - Super-resolved output
- `Subj1_slice028_hr.png` - High-resolution ground truth

## Why This Happened

The NaSRDataset was designed to return metadata about the sample (subject and slice number) rather than file paths, which makes more sense for:
1. **Clarity**: Subject and slice are more meaningful than file paths
2. **Flexibility**: Works regardless of file naming conventions
3. **Tracking**: Easy to identify which subject/slice has issues

## Impact

- ✅ **Testing now works** without crashes
- ✅ **Saved predictions** have descriptive, organized names
- ✅ **Easy to identify** which subject/slice each prediction comes from
- ✅ **Compatible** with tuple return format from dataset

## Verification

After this fix, testing completes successfully and saves predictions like:
```
predictions/
├── Subj1_slice000_lr.png
├── Subj1_slice000_sr.png
├── Subj1_slice000_hr.png
├── Subj1_slice001_lr.png
├── Subj1_slice001_sr.png
├── Subj1_slice001_hr.png
...
```

## Related Context

This aligns with the earlier fix where we changed the dataset to return tuples `(inputs, target, metadata)` instead of dictionaries, to maintain compatibility with the model's expectations.

## Files Modified

1. **`src/data/nasr_datamodule.py`**:
   - Added `collate_fn()` static method
   - Updated train_dataloader() to use `collate_fn=self.collate_fn`
   - Updated val_dataloader() to use `collate_fn=self.collate_fn`
   - Updated test_dataloader() to use `collate_fn=self.collate_fn`

2. **`src/models/sodiumsr_module.py`**: 
   - Updated `_save_predictions()` to extract subject/slice from metadata dict

## Status

✅ **Fixed** - Testing now runs successfully and saves predictions with proper filenames

The collate function ensures metadata stays as a clean list of dictionaries throughout the pipeline.
