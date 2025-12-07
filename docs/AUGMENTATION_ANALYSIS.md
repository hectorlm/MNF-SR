# Data Augmentation Analysis - NaSR DataModule

## Current Augmentation Pipeline

### Overview
The current implementation applies **stochastic augmentation** - each time a sample is accessed, it gets a random combination of transformations. This means theoretically **infinite** variations can be generated from a single sample.

## Current Augmentations

### 1. Geometric Transformations (Applied to both input and target)

#### Horizontal Flip
- **Probability**: 50%
- **Variations**: 2 (flipped or not)

#### Vertical Flip  
- **Probability**: 50%
- **Variations**: 2 (flipped or not)

#### 90° Rotation
- **Probability**: 100% (always applied)
- **Variations**: 4 (0°, 90°, 180°, 270°)

**Geometric combinations**: 2 × 2 × 4 = **16 unique geometric variations**

### 2. Intensity Transformations (Applied to input only)

#### Gaussian Noise
- **Probability**: 50%
- **Variations**: Continuous (noise_std randomly chosen from [0, 0.02])
- **Combinations**: Infinite (random noise values)

#### Brightness Adjustment
- **Probability**: 50%
- **Variations**: Continuous (factor randomly chosen from [0.8, 1.2])
- **Combinations**: Infinite

#### Contrast Adjustment
- **Probability**: 50%
- **Variations**: Continuous (factor randomly chosen from [0.8, 1.2])
- **Combinations**: Infinite

## Total Variations Per Sample

### Discrete Variations (Geometric Only)
- **16 unique geometric transformations**

### With Intensity Augmentations
- **Practically infinite** due to continuous random parameters
- Each access creates a unique sample

### Effective Multiplier
With the current augmentation:
- Each epoch sees different variations of the same sample
- Over 100 epochs: potentially 100 unique variations per sample
- With 103 training samples: effectively **10,000+ unique training samples**

## Augmentation Probability Breakdown

| Augmentation | Probability | Discrete Variations | Continuous |
|--------------|-------------|---------------------|------------|
| Horizontal Flip | 50% | 2 | No |
| Vertical Flip | 50% | 2 | No |
| Rotation | 100% | 4 | No |
| Gaussian Noise | 50% | - | Yes |
| Brightness | 50% | - | Yes |
| Contrast | 50% | - | Yes |

## Current Controls

### Enable/Disable All Augmentation
```python
# In configs/data/nasr.yaml
augment_train: True   # or False to disable all augmentation
```

### No Individual Control
⚠️ Currently, you cannot control individual augmentations (e.g., disable noise but keep flips).

## Limitations of Current System

1. **All-or-nothing**: Either all augmentations are on, or all are off
2. **No probability control**: Can't adjust individual probabilities
3. **No intensity range control**: Can't adjust noise level or brightness range
4. **No augmentation scheduling**: Can't reduce augmentation over time

## Calculating Variations

### Example: Single Sample Over Training

```
Original sample: 1
Geometric variations: 16

Over 100 epochs:
- Sample accessed ~100 times (assuming batch_size=16, 103 samples)
- Each time: different rotation, flip combination (16 options)
- Plus: different noise, brightness, contrast (continuous)
- Result: ~100 unique versions seen during training
```

### Full Training Set
```
103 training samples × 100 epochs × varied augmentation
= Effectively 10,000+ unique training samples
```

## Recommendations for Better Control

Would you like me to enhance the augmentation system with:

### Option 1: Individual Augmentation Controls
```yaml
augmentation:
  enabled: True
  geometric:
    horizontal_flip: 0.5
    vertical_flip: 0.5
    rotation: True
  intensity:
    gaussian_noise:
      enabled: True
      probability: 0.5
      std_range: [0.0, 0.02]
    brightness:
      enabled: True
      probability: 0.5
      factor_range: [0.8, 1.2]
    contrast:
      enabled: True
      probability: 0.5
      factor_range: [0.8, 1.2]
```

### Option 2: Augmentation Strength Levels
```yaml
augmentation:
  strength: "medium"  # Options: "none", "light", "medium", "heavy"
```

### Option 3: Deterministic Augmentation
Generate a fixed set of augmented samples (e.g., 16 geometric variations) instead of random augmentation.

```python
# This would expand dataset from 103 → 1,648 samples (103 × 16)
```

## Current Behavior in Practice

### Training Loop
```python
for epoch in range(100):
    for batch in train_loader:
        # Each sample in batch has different augmentation
        # Even the same sample in different epochs gets different augmentation
        inputs = batch['input']   # Augmented uniquely
        targets = batch['target']  # Augmented (geometry only)
```

### Augmentation Visualization
To see augmentation in action:
```bash
python visualize_nasr.py --augmentation
# Creates: visualizations/augmentation_variations.png
# Shows same sample with 9 different random augmentations
```

## Pros & Cons of Current System

### Pros ✓
- **Maximum diversity**: Never see exact same sample twice
- **Simple to use**: Just set `augment_train: True`
- **Prevents overfitting**: Continuous variations
- **Computationally efficient**: Applied on-the-fly

### Cons ✗
- **No fine control**: Can't tune individual augmentations
- **Non-reproducible**: Different run = different augmentations
- **Can't verify**: Hard to see all variations systematically
- **May be too aggressive**: Might want less augmentation

## Impact on Dataset Size

### Without Augmentation
- 103 training samples
- Each seen identically in every epoch

### With Current Augmentation
- 103 base samples
- Effectively 10,000+ unique samples over training
- **~100× effective dataset expansion**

This is crucial for your small dataset!

## How to Verify Augmentation Works

### Test 1: Visual Inspection
```bash
python visualize_nasr.py
# Check filtering_analysis/augmentation_variations.png
```

### Test 2: Programmatic Check
```python
from src.data.nasr_datamodule import NaSRDataModule

dm = NaSRDataModule(augment_train=True)
dm.setup()

# Get same sample multiple times
sample1 = dm.data_train[0]
sample2 = dm.data_train[0]

# Check if different
import torch
print(f"Samples identical: {torch.allclose(sample1['input'], sample2['input'])}")
# Should print: False (they're different due to augmentation)
```

## Summary

### Current State
- ✅ Augmentation is **enabled by default**
- ✅ Creates **infinite variations** per sample
- ✅ Provides **~100× effective dataset expansion**
- ⚠️ **No individual controls** for each augmentation
- ⚠️ **All-or-nothing** configuration

### Theoretical Variations
- **16 discrete geometric variations**
- **Infinite continuous variations** (noise, brightness, contrast)
- Over 100 epochs: **~100 unique versions** per sample

### Effective Training Set
- Base: 103 samples (after filtering)
- With augmentation: **~10,000+ effective samples**

Would you like me to add more granular controls for the augmentation system?
