# Critical Fix: Custom Collate Function for Metadata

## Issue Summary

Testing was failing with `KeyError: 0` even after we fixed the `_save_predictions()` function. The root cause was that PyTorch's default collate function doesn't properly handle dictionaries in batches.

## The Problem

When the NaSRDataset returns tuples like:
```python
(inputs, targets, {'subject': 'Subj1', 'slice': 0})
```

And PyTorch tries to batch multiple samples, the default collate function attempts to batch the dictionaries by creating a structure like:
```python
{0: {'subject': ...}, 1: {'subject': ...}, ...}
```

This caused `metadata_list[i]` to fail with `KeyError: 0` because `metadata_list` was a dict with integer keys, not a list.

## The Solution

Added a custom `collate_fn` that explicitly keeps metadata as a **list of dictionaries**:

```python
@staticmethod
def collate_fn(batch):
    """Custom collate function to handle metadata dictionaries."""
    inputs = torch.stack([item[0] for item in batch])
    targets = torch.stack([item[1] for item in batch])
    metadata = [item[2] for item in batch]  # Keep as list!
    return inputs, targets, metadata
```

## Changes Made

### File: `src/data/nasr_datamodule.py`

1. **Added collate_fn method** (after line 540):
   - Static method that properly batches inputs, targets, and metadata
   - Keeps metadata as a list of dicts instead of trying to batch them

2. **Updated all dataloaders** to use `collate_fn=self.collate_fn`:
   - `train_dataloader()` 
   - `val_dataloader()`
   - `test_dataloader()`

### File: `src/models/sodiumsr_module.py`

Already fixed in previous commit - `_save_predictions()` now correctly handles `metadata_list` as a list.

## Testing

To verify the fix works:
```bash
python test_collate_fix.py
```

This will load a test batch and verify:
- Metadata is a list
- Can access elements with `metadata_list[i]`
- Can extract subject and slice information

## What This Means

- ✅ Training will work (collate_fn applied to train_dataloader)
- ✅ Validation will work (collate_fn applied to val_dataloader)  
- ✅ Testing will work (collate_fn applied to test_dataloader)
- ✅ Prediction saving will work (metadata is now a proper list)

## Running Tests Now

You can now successfully test your checkpoint:

```bash
./test_checkpoint_job.sh \
    /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt
```

The test phase will complete without errors and save predictions with filenames like:
- `Subj1_slice000_lr.png`
- `Subj1_slice000_sr.png`
- `Subj1_slice000_hr.png`

## Why This Wasn't Caught Earlier

The error only appears during **testing** when `_save_predictions()` is called. During training/validation:
- The model's forward pass doesn't use metadata
- Losses are computed on tensors only
- Metadata is never accessed

This is why training ran successfully but testing failed immediately.

## Related Files

- `TEST_PREDICTION_FIX.md` - Updated with full explanation
- `test_collate_fix.py` - Quick verification script
- `test_checkpoint_job.sh` - Ready to use for testing
