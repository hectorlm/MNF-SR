# Poor Registration Issue - Solutions

## Problem Identified

The `rNa_hr_registered` files are **not properly registered** to the input channels (PD, T1, T2, rNa_lr) for some subjects. This causes the model to learn incorrect mappings between anatomically different regions.

## Impact

- **Training**: Model learns spurious correlations, poor performance
- **Validation**: Unreliable metrics, misleading progress
- **Testing**: Invalid results

## Solutions

### Option 1: Identify and Exclude Bad Subjects (RECOMMENDED)

Run the analysis script to identify which subjects have poor registration:

```bash
python analyze_registration_quality.py
```

This will:
1. Compute spatial correlation between rNa_lr and rNa_hr for each subject
2. Classify subjects as GOOD, MARGINAL, or POOR
3. Generate visualization showing registration quality
4. Provide recommendations on which subjects to exclude

**Then update your dataset configuration** to exclude poor subjects:

```yaml
# configs/data/nasr.yaml

# Only use subjects with good registration
train_subjects: ["Subj4", "Subj5", "Subj7", "Subj8"]  # Example - adjust based on analysis
val_subjects: ["Subj2", "Subj3"]  # Example
# Test subject (Subj1) - check if registration is good
```

Or modify `src/data/nasr_datamodule.py` to automatically exclude subjects:

```python
# In __init__ method, add:
self.excluded_subjects = ['Subj3', 'Subj6']  # Based on registration analysis

# In _load_data:
for subj_id in self.subject_ids:
    if subj_id in self.excluded_subjects:
        print(f"Skipping {subj_id} (poor registration)")
        continue
```

### Option 2: Re-register the Data

If you have access to the original unregistered rNa_hr data:

1. **Use proper registration tools**:
   - ANTs (Advanced Normalization Tools)
   - FSL FLIRT/FNIRT
   - SPM registration

2. **Registration strategy**:
   ```bash
   # Example with ANTs
   for subj in Subj1 Subj2 ... Subj8; do
       antsRegistration \
           --dimensionality 3 \
           --fixed data/${subj}/PD_masked.nii \
           --moving data/${subj}/rNa_hr_original.nii \
           --output data/${subj}/rNa_hr_registered_ \
           --transform Rigid[0.1] \
           --metric MI[fixed,moving,1,32] \
           --convergence [1000x500x250x100,1e-6,10] \
           --shrink-factors 8x4x2x1 \
           --smoothing-sigmas 3x2x1x0vox
   done
   ```

3. **Validate registration**:
   ```bash
   python analyze_registration_quality.py
   ```

### Option 3: Use Only rNa_lr → rNa_hr (Single Channel)

If anatomical images (PD, T1, T2) aren't properly aligned either:

1. **Modify the datamodule** to use only rNa_lr as input:
   ```python
   # In nasr_datamodule.py
   input_channels = ['rNa_lr']  # Only use sodium channel
   ```

2. **Update model config**:
   ```yaml
   model:
     net:
       in_chans: 1  # Single channel input
       out_chans: 1
   ```

3. **Train without anatomical priors**:
   - Simpler problem (1 channel → 1 channel)
   - No registration issues with anatomical images
   - But loses potential benefit of anatomical guidance

## Immediate Action Plan

### Step 1: Run Registration Analysis

```bash
cd ~/labspace/MNF_SR_hydra
python analyze_registration_quality.py
```

This creates:
- Console output with correlation metrics per subject
- `registration_quality.png` visualization
- Recommendations for which subjects to exclude

### Step 2: Update Configuration

Based on the analysis output, create a filtered dataset config:

```yaml
# configs/data/nasr_filtered.yaml
_target_: src.data.nasr_datamodule.NaSRDataModule

data_dir: ~/labspace/MNF_SR_hydra/data/NaSR/raw
cache_dir: ~/labspace/MNF_SR_hydra/data/NaSR/cache_filtered

suffix: "_masked_norm"
batch_size: 16
num_workers: 4
pin_memory: true

# ONLY GOOD SUBJECTS (update based on analysis)
val_subjects:
  - Subj2  # Assuming good registration
  - Subj3  # Assuming good registration

# Test subject will be Subj1 (if registration is good)
# Training will use remaining good subjects (Subj4-8 minus any with poor registration)

augment_train: true
seed: 42
filter_empty_slices: true
empty_slice_threshold: 0.01
min_mean_intensity: 0.05
```

### Step 3: Clear Cache and Retrain

```bash
# Clear old cache
rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*

# Train with filtered dataset
python train.py experiment=ynet_attention data=nasr_filtered
```

## Verification

After excluding bad subjects, verify the dataset:

```bash
# Check alignment visually
python visualize_nasr.py --num_samples 5 --output_dir visualizations_filtered/

# Verify training samples look correct
ls visualizations_filtered/train_sample_*.png
```

## Expected Results

With **only properly registered subjects**:
- Input channels (PD, T1, T2, rNa_lr) show same anatomical region
- Target (rNa_hr) shows same anatomical region at higher detail
- Model learns correct super-resolution mapping
- Training converges to reasonable loss values
- Validation metrics are meaningful

## Registration Quality Metrics

- **Good**: Correlation > 0.7, use confidently
- **Marginal**: Correlation 0.6-0.7, use with caution  
- **Poor**: Correlation < 0.6, EXCLUDE

## Documentation

This issue is documented in:
- `REGISTRATION_ISSUE.md` (this file)
- `analyze_registration_quality.py` (diagnostic tool)
- Output: `registration_quality.png` (visualization)

## Summary

1. ✅ **Problem identified**: Poor registration for some subjects
2. ✅ **Diagnostic tool created**: `analyze_registration_quality.py`
3. 🔄 **Action needed**: Run analysis and exclude bad subjects
4. 🔄 **Next step**: Update config and retrain

The registration issue explains why the visualizations show mismatched anatomy. Excluding poorly registered subjects will fix this.
