# Augmentation Controls - Quick Guide

## Current System

### How Many Variations?

**Theoretically: INFINITE** ∞

Each sample can generate unlimited variations because:

1. **16 discrete geometric variations**
   - 2 horizontal flip options × 2 vertical flip options × 4 rotations = 16

2. **Infinite intensity variations**
   - Gaussian noise: random value each time
   - Brightness: continuous range [0.8, 1.2]
   - Contrast: continuous range [0.8, 1.2]

### Effective Dataset Size

```
Base dataset (after filtering): 103 training samples

With augmentation over 100 epochs:
- Each sample accessed ~100 times
- Different augmentation each time
- Effective dataset: ~10,000 unique samples
- Expansion factor: ~100×
```

This is crucial for your small dataset!

## Current Controls

### Global On/Off Switch

In `configs/data/nasr.yaml`:
```yaml
augment_train: True   # All augmentations ON
# or
augment_train: False  # All augmentations OFF
```

### What's Applied (When augment_train=True)

| Augmentation | Applied To | Probability | Range |
|--------------|------------|-------------|-------|
| Horizontal Flip | Input + Target | 50% | On/Off |
| Vertical Flip | Input + Target | 50% | On/Off |
| Rotation (90°) | Input + Target | 100% | 0°/90°/180°/270° |
| Gaussian Noise | Input only | 50% | 0-2% std |
| Brightness | Input only | 50% | 0.8-1.2× |
| Contrast | Input only | 50% | 0.8-1.2× |

### No Individual Controls ⚠️

Currently, you cannot:
- ❌ Disable just noise while keeping flips
- ❌ Adjust probability of each augmentation
- ❌ Change intensity ranges
- ❌ Use different augmentation for different epochs

## Enhanced Control (New!)

I've created `src/data/augmentation_config.py` with fine-grained controls.

### Strength-Based Presets

```python
from src.data.augmentation_config import AugmentationConfig

# Option 1: No augmentation
config = AugmentationConfig.from_strength('none')

# Option 2: Light (geometric only)
config = AugmentationConfig.from_strength('light')
# → Flips + rotations only, no intensity augmentation

# Option 3: Medium (default)
config = AugmentationConfig.from_strength('medium')
# → All augmentations with conservative parameters

# Option 4: Heavy (aggressive)
config = AugmentationConfig.from_strength('heavy')
# → All augmentations with wider ranges and higher probabilities
```

### Custom Configuration

```python
from src.data.augmentation_config import AugmentationConfig

config = AugmentationConfig(
    enabled=True,
    
    # Geometric (adjust probabilities)
    horizontal_flip_prob=0.7,     # 70% chance
    vertical_flip_prob=0.3,       # 30% chance
    rotation_enabled=False,        # Disable rotation
    
    # Intensity (enable/disable individually)
    gaussian_noise_enabled=True,
    gaussian_noise_prob=0.5,
    gaussian_noise_std_range=(0.0, 0.01),  # Less noise
    
    brightness_enabled=False,      # Disable brightness
    
    contrast_enabled=True,
    contrast_prob=0.3,             # Lower probability
    contrast_factor_range=(0.9, 1.1),  # Narrower range
)
```

## Predefined Configurations

### 1. GEOMETRIC_ONLY
Perfect for testing if intensity augmentation helps:
```python
from src.data.augmentation_config import GEOMETRIC_ONLY
# Flips + rotations only (16 discrete variations)
```

### 2. AGGRESSIVE
For very small datasets or when overfitting:
```python
from src.data.augmentation_config import AGGRESSIVE
# All augmentations with high probabilities (70-80%)
```

### 3. CONSERVATIVE  
When model is already performing well:
```python
from src.data.augmentation_config import CONSERVATIVE
# All augmentations with low probabilities (30%)
# Narrow ranges
```

### 4. MINIMAL
For debugging:
```python
from src.data.augmentation_config import MINIMAL
# Only horizontal flips
```

## Calculating Exact Variations

### Geometric Only (Light)
```
Discrete variations:
- H-flip: 2 options
- V-flip: 2 options  
- Rotation: 4 options
Total: 2 × 2 × 4 = 16 unique variations
```

### Medium/Heavy (With Intensity)
```
Geometric: 16 discrete variations
+ Noise: Continuous (infinite)
+ Brightness: Continuous (infinite)
+ Contrast: Continuous (infinite)
Total: Practically infinite
```

### Expected Unique Samples Over Training

```
Example: 103 samples, 100 epochs, batch_size=16

Samples per epoch: 103
Accesses per sample per epoch: ~1
Total accesses: 103 × 100 = 10,300

With random augmentation:
→ ~10,300 unique augmented samples seen
→ 100× effective dataset expansion
```

## Visualization Tools

### See Augmentation in Action

```bash
cd ~/labspace/MNF_SR_hydra

# Current implementation
python visualize_nasr.py

# Test new configuration system
python src/data/augmentation_config.py
```

Creates visualizations showing:
- Same sample with 9 different augmentations
- How different configurations behave

## Integration with DataModule (Future Enhancement)

To use the enhanced config in the datamodule, you could modify `nasr_datamodule.py`:

```python
# Option A: Pass config object
dm = NaSRDataModule(
    augmentation_config=AugmentationConfig.from_strength('heavy')
)

# Option B: Pass strength string
dm = NaSRDataModule(
    augmentation_strength='heavy'  # 'none', 'light', 'medium', 'heavy'
)

# Option C: Pass individual parameters (keep current system)
dm = NaSRDataModule(
    augment_train=True  # Current approach
)
```

Would you like me to integrate the enhanced config into the datamodule?

## Recommendations for Your Dataset

### Current Setup (GOOD ✓)
With 103 filtered samples and default augmentation:
- ✅ Effective dataset: ~10,000 samples
- ✅ Good balance of geometric + intensity augmentation
- ✅ Prevents overfitting

### Consider These Adjustments:

#### If Overfitting:
```yaml
# Use heavier augmentation
augmentation_strength: 'heavy'
```

#### If Underfitting:
```yaml
# Reduce to geometric only
augmentation_strength: 'light'
```

#### If Training is Unstable:
```yaml
# Use conservative augmentation
augmentation_strength: 'medium'
# or disable intensity augmentation
```

## Quick Comparison

| Strength | Geometric | Intensity | Use Case |
|----------|-----------|-----------|----------|
| **None** | ❌ | ❌ | Baseline, debugging |
| **Light** | ✅ | ❌ | When intensity aug hurts |
| **Medium** | ✅ | ✅ (moderate) | **Default, recommended** |
| **Heavy** | ✅ | ✅ (aggressive) | Strong overfitting |

## Summary

### Current System
- ✅ **Enabled by default** with medium strength
- ✅ Creates **~10,000 effective samples** from 103 base samples
- ✅ **Simple**: Just True/False switch
- ⚠️ **No fine control** over individual augmentations

### Variations Per Sample
- **Discrete (geometric)**: 16 variations
- **With intensity**: Infinite variations
- **Over training**: ~100 unique versions per sample

### Enhancement Available
- ✅ Created `augmentation_config.py` with fine-grained controls
- ✅ Strength-based presets (none/light/medium/heavy)
- ✅ Individual augmentation control
- ⏳ Not yet integrated into main datamodule (can add if you want)

### Bottom Line
Your current augmentation is **excellent for your dataset size**. It effectively multiplies your 103 samples by ~100×, giving you the equivalent of 10,000+ training samples. This is crucial for preventing overfitting!

---

**Need more control?** Let me know and I can integrate the enhanced configuration system into the main datamodule!
