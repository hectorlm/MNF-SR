# Batch Padding Solution for Efficient Data Usage

**Date**: October 8, 2025  
**Problem**: With 62 training images and batch_size=32, the last 30 images were being dropped every epoch (only 51.6% data utilization)

---

## The Problem

### Before Fix:
```
Dataset size: 62 images
Batch size: 32
drop_last: True

Epoch breakdown:
- Batch 1: 32 images ✅
- Batch 2: 30 images ❌ DROPPED
- Result: Only 32/62 images used per epoch (51.6% utilization)
```

**Impact:**
- 🔴 30 images wasted every epoch
- 🔴 Network sees only half the training data
- 🔴 Slower convergence
- 🔴 Worse generalization

---

## The Solution: Padded Random Sampler

Created a custom sampler that **fills the last batch with randomly selected duplicate images**.

### How It Works:

1. **Calculate padding needed**:
   - Dataset: 62 images
   - Batch size: 32
   - Need: 64 total (2 complete batches)
   - Padding: 2 images

2. **Each epoch**:
   - Shuffle all 62 indices
   - Randomly select 2 duplicate indices
   - Append duplicates to fill 64 total
   - Result: 2 complete batches of 32

3. **With augmentation** (key insight!):
   - Even though indices are duplicates
   - Augmentation creates different versions each time
   - Network sees fresh variations

### Implementation:

**File**: `src/data/batch_sampler.py`
```python
class PaddedRandomSampler(Sampler):
    """Pads dataset to ensure all data is used."""
    
    def __iter__(self):
        # Shuffle all indices
        indices = torch.randperm(self.num_samples).tolist()
        
        # Randomly sample additional indices to fill last batch
        if self.num_padding > 0:
            padding_indices = torch.randint(
                0, self.num_samples, 
                size=(self.num_padding,)
            ).tolist()
            indices.extend(padding_indices)
        
        return iter(indices)
```

**Updated**: `src/data/nasr_datamodule.py`
```python
def train_dataloader(self):
    sampler = PaddedRandomSampler(
        data_source=self.data_train,
        batch_size=self.batch_size_per_device,
        seed=self.hparams.seed
    )
    
    return DataLoader(
        dataset=self.data_train,
        sampler=sampler,  # Custom sampler
        drop_last=True,   # Safe now (always complete batches)
        ...
    )
```

---

## Results

### After Fix:
```
Dataset size: 62 images
Batch size: 32
Padded size: 64 (62 + 2 duplicates)

Epoch breakdown:
- Batch 1: 32 images (all unique) ✅
- Batch 2: 30 unique + 2 augmented duplicates ✅
- Result: All 62 images used (100% utilization)
```

**Benefits:**
- ✅ 100% data utilization (vs 51.6% before)
- ✅ All samples seen every epoch
- ✅ Consistent batch sizes (good for batch norm)
- ✅ Only 2/64 samples are duplicates (3.1% overlap)
- ✅ Augmentation ensures duplicates are different

---

## Why This Works Better Than Alternatives

### Alternative 1: Remove drop_last=True
```python
drop_last=False
```
**Problem**: Last batch has 30 images while others have 32
- ⚠️ Inconsistent gradient updates
- ⚠️ Batch normalization issues
- ⚠️ Last batch gets different weight in training

### Alternative 2: Change batch_size to 31
```python
batch_size=31  # 62/31 = 2 perfect batches
```
**Problem**: Weird batch size
- ⚠️ Not power of 2 (suboptimal for GPU)
- ⚠️ Can't easily scale to different dataset sizes
- ⚠️ Need to recalculate for each dataset

### Alternative 3: Our Solution (Padding)
```python
sampler=PaddedRandomSampler(...)
```
**Advantages:**
- ✅ Works with any batch_size
- ✅ Works with any dataset_size
- ✅ Maintains consistent batch sizes
- ✅ Minimal overhead (only ~3% duplicates)
- ✅ Augmentation makes duplicates unique

---

## Technical Details

### Epoch-to-Epoch Variation

**Epoch 1**:
```
Indices: [50, 55, 18, 6, ..., 39, 24, 54] (62 unique)
Padding: [12, 57] (random)
```

**Epoch 2** (different shuffle + different padding):
```
Indices: [31, 8, 44, 52, ..., 15, 60] (62 unique, different order)
Padding: [28, 3] (random)
```

### Augmentation Impact

For a duplicated image at index 12:
- **First occurrence**: Random flip, 90° rotation, +5% brightness
- **Second occurrence (duplicate)**: Different flip, no rotation, -3% brightness
- **Result**: Network sees 2 different versions, not the same image twice

### Padding Overhead

```
Padding overhead = num_padding / padded_size
                 = 2 / 64
                 = 3.1%
```

Only 3.1% of training comes from duplicate indices (which are augmented differently anyway).

---

## Validation & Test Sets

For validation and test, we **don't use padding**:
- No shuffling needed
- No augmentation
- Deterministic order
- Can have variable last batch size (doesn't affect inference)

```python
def val_dataloader(self):
    return DataLoader(
        dataset=self.data_val,
        shuffle=False,
        drop_last=False,  # Keep all validation data
        ...
    )
```

---

## When to Use This

### Use Padded Sampler When:
- ✅ Training set size not divisible by batch_size
- ✅ Using data augmentation
- ✅ Want 100% data utilization
- ✅ Need consistent batch sizes

### Don't Use When:
- ❌ Validation/test sets (no augmentation)
- ❌ Dataset size already divisible by batch_size
- ❌ Very large datasets (padding overhead negligible anyway)

---

## Expected Impact

### Training Efficiency:
- **Before**: 32 images/epoch × N epochs
- **After**: 62 images/epoch × N epochs
- **Improvement**: ~1.94× more data per epoch

### Convergence:
- Faster convergence (sees all data)
- Better generalization (more diverse samples)
- More stable loss curves

### GPU Utilization:
- Maintains efficient batch_size=32
- No wasted compute on incomplete batches
- Consistent memory usage

---

## Testing

Verify it works:
```bash
conda run -n envNA python -c "
from src.data.batch_sampler import PaddedRandomSampler

class DummyDataset:
    def __len__(self):
        return 62

sampler = PaddedRandomSampler(DummyDataset(), batch_size=32)
print(f'Padded size: {len(sampler)}')  # Should be 64
print(f'Num batches: {sampler.num_batches}')  # Should be 2
print(f'Padding: {sampler.num_padding}')  # Should be 2
"
```

---

## Summary

**Problem**: 30/62 images dropped every epoch (51.6% waste)  
**Solution**: Pad with 2 random duplicates → 64 total → 2 perfect batches  
**Result**: 100% data utilization with minimal overhead (3.1%)  
**Bonus**: Augmentation ensures duplicates are different samples

This is a **win-win**: full data usage + efficient batching! 🎯
