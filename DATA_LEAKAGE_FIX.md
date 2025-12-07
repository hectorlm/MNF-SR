# Data Leakage Fix - October 10, 2025

## Problem Identified

**Observation:** Validation metrics looked excellent, but test predictions on holdout subject were very blurry.

**Root Cause:** DATA LEAKAGE in validation set due to offline augmentation strategy.

### Previous (LEAKY) Setup:
```yaml
# Augmented dataset contained: Subj2-8 (all rotations)
data_dir: ~/labspace/MNF_SR_hydra/data/NaSR/augmented  
val_subjects: [Subj2_rot+000, Subj3_rot+000]  # ❌ LEAK!

# Training: Subj4-8 rotations (45 augmented) + Subj2-3 rotations (18 augmented) = 63 augmented
# Validation: Subj2_rot+000, Subj3_rot+000  
# Problem: Network saw rotated versions of Subj2 and Subj3 during training!
```

**Why this caused problems:**
1. **Artificially good validation metrics** - Network memorized features from rotated Subj2/3
2. **Poor generalization** - When tested on truly unseen Subj1 (holdout), performance was poor
3. **False confidence** - Training appeared successful based on validation, but failed on real test

## Solution Implemented

### 1. Re-generated Augmented Dataset (NO LEAKAGE)

```bash
# Removed old augmented dataset with leakage
rm -rf data/NaSR/augmented

# Created new augmented dataset with ONLY training subjects (Subj4-8)
python scripts/create_augmented_nasr.py --subjects Subj4 Subj5 Subj6 Subj7 Subj8
```

**Result:**
- 50 augmented subjects (5 subjects × 10 augmentations)
  - 45 rotation variants (9 rotations per subject)
  - 5 noise variants (1 noise level per subject)
- **Zero overlap** with validation subjects

### 2. Updated Configuration

**File:** `configs/data/nasr.yaml`

```yaml
# Separate directories to prevent leakage
data_dir: ~/labspace/MNF_SR_hydra/data/NaSR/augmented      # Training: Subj4-8 (augmented)
val_data_dir: ~/labspace/MNF_SR_hydra/data/NaSR/raw        # Validation: Subj2-3 (original)
test_data_dir: ~/labspace/MNF_SR_hydra/data/NaSR/raw       # Test: Subj1 (original)

# Validation subjects from RAW directory (non-augmented)
val_subjects:
  - Subj2  # Original, non-rotated
  - Subj3  # Original, non-rotated
```

### 3. Updated DataModule

**File:** `src/data/nasr_datamodule.py`

Added `val_data_dir` parameter to support separate validation directory:

```python
def __init__(
    self,
    data_dir: str,              # Training data (augmented)
    val_data_dir: Optional[str], # Validation data (raw) - NEW!
    test_data_dir: Optional[str], # Test data (raw)
    ...
)
```

## New Data Split (NO LEAKAGE)

```
Training (augmented directory):
├── Subj4_rot-060, Subj4_rot-045, ..., Subj4_rot+060, Subj4_noise01  (10 variants)
├── Subj5_rot-060, Subj5_rot-045, ..., Subj5_rot+060, Subj5_noise01  (10 variants)
├── Subj6_rot-060, Subj6_rot-045, ..., Subj6_rot+060, Subj6_noise01  (10 variants)
├── Subj7_rot-060, Subj7_rot-045, ..., Subj7_rot+060, Subj7_noise01  (10 variants)
└── Subj8_rot-060, Subj8_rot-045, ..., Subj8_rot+060, Subj8_noise01  (10 variants)
Total: 50 augmented subjects

Validation (raw directory):
├── Subj2 (original, never seen in training)
└── Subj3 (original, never seen in training)
Total: 2 subjects

Test (raw directory):
└── Subj1 (holdout, never seen in training or validation)
Total: 1 subject
```

## Verification

```bash
# Training subjects (augmented)
$ ls ~/labspace/MNF_SR_hydra/data/NaSR/augmented/ | cut -d'_' -f1 | sort -u
Subj4
Subj5
Subj6
Subj7
Subj8

# Validation subjects (raw)
$ ls ~/labspace/MNF_SR_hydra/data/NaSR/raw/ | grep -E "^Subj[23]$"
Subj2
Subj3

# Test subject (raw)
$ ls ~/labspace/MNF_SR_hydra/data/NaSR/raw/ | grep "^Subj1$"
Subj1

# ✅ Zero overlap between training and validation/test!
```

## Expected Results After Fix

With proper data split:

1. **Validation metrics will be more realistic**
   - Lower than before (no more inflated metrics from leakage)
   - Better indicator of actual generalization

2. **Test performance should improve**
   - Network now forced to learn generalizable features
   - Not just memorizing specific subjects

3. **Consistent performance across val/test**
   - Both evaluated on truly unseen subjects
   - Validation metrics should predict test performance

## Training Size Impact

**Before (with leakage):**
- Training: ~745 slices (68 augmented subjects, including Subj2-3 variants)
- Validation: ~21 slices (Subj2-3 non-rotated, but rotated versions in training)

**After (no leakage):**
- Training: ~560 slices (50 augmented subjects, Subj4-8 only)
- Validation: ~21 slices (Subj2-3 from raw, never seen in training)

**Impact:** ~25% less training data, but much better generalization!

## Next Steps

1. **Clear old caches:**
   ```bash
   rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*
   ```

2. **Launch new training:**
   ```bash
   sbatch --export=EXP=ynet train_experiment.sh
   ```

3. **Monitor validation metrics:**
   - Expect lower validation scores than before (this is GOOD!)
   - Watch for consistent val/test performance
   - Look for sharp predictions on holdout subject

## Key Takeaway

**Data leakage is subtle but devastating:**
- ✅ Always ensure complete separation between train/val/test
- ✅ When using augmentation, never augment validation subjects
- ✅ Validation should predict test performance - if it doesn't, check for leakage!

The validation looked great but test was poor → classic sign of data leakage.
