"""
Quick diagnostic to check if rNa_lr and rNa_hr are spatially aligned.
"""

import os
import numpy as np
import nibabel as nib

def quick_check(data_dir, subject_id, suffix="_masked_norm"):
    """Quick check of alignment between rNa_lr and rNa_hr."""
    
    subj_path = os.path.join(data_dir, subject_id)
    
    # Load volumes
    rna_lr_path = os.path.join(subj_path, f"rNa_lr{suffix}.nii")
    rna_hr_path = os.path.join(subj_path, f"rNa_hr_registered{suffix}.nii")
    
    if not os.path.exists(rna_lr_path) or not os.path.exists(rna_hr_path):
        print(f"Files not found for {subject_id}")
        return
    
    rna_lr = nib.load(rna_lr_path).get_fdata()
    rna_hr = nib.load(rna_hr_path).get_fdata()
    
    print(f"\n{subject_id}:")
    print(f"  rNa_lr shape: {rna_lr.shape}")
    print(f"  rNa_hr shape: {rna_hr.shape}")
    print(f"  rNa_lr range: [{np.nanmin(rna_lr):.4f}, {np.nanmax(rna_lr):.4f}]")
    print(f"  rNa_hr range: [{np.nanmin(rna_hr):.4f}, {np.nanmax(rna_hr):.4f}]")
    
    # Check a few slices
    for slice_idx in [20, 28, 35]:
        if slice_idx < rna_lr.shape[0]:
            lr_slice = rna_lr[slice_idx]
            hr_slice = rna_hr[slice_idx]
            
            # Remove NaNs for correlation
            lr_flat = lr_slice.flatten()
            hr_flat = hr_slice.flatten()
            
            valid_mask = ~(np.isnan(lr_flat) | np.isnan(hr_flat))
            if valid_mask.sum() > 0:
                corr = np.corrcoef(lr_flat[valid_mask], hr_flat[valid_mask])[0, 1]
                print(f"  Slice {slice_idx}: correlation = {corr:.4f}")
            else:
                print(f"  Slice {slice_idx}: all NaN")


def main():
    data_dir = os.path.expanduser("~/labspace/MNF_SR_hydra/data/NaSR/raw")
    
    print("=" * 60)
    print("Quick Alignment Check: rNa_lr vs rNa_hr")
    print("=" * 60)
    print("\nExpected: High correlation (>0.7) indicates good spatial alignment")
    print("          Low correlation (<0.5) indicates misalignment")
    
    for i in range(1, 9):
        subject = f"Subj{i}"
        if os.path.exists(os.path.join(data_dir, subject)):
            quick_check(data_dir, subject)
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
