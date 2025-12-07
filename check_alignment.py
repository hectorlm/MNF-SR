"""
Check alignment between input channels and target in NaSR dataset.
This script helps diagnose if rNa_hr is properly aligned with the input channels.
"""

import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path

def check_subject_alignment(data_dir, subject_id, suffix="_masked_norm", slice_idx=28):
    """Check alignment for a specific subject and slice."""
    
    subj_path = os.path.join(data_dir, subject_id)
    
    # Load all channels
    channels = {
        'rNa_lr': nib.load(os.path.join(subj_path, f"rNa_lr{suffix}.nii")).get_fdata(),
        'PD': nib.load(os.path.join(subj_path, f"PD{suffix}.nii")).get_fdata(),
        'T1': nib.load(os.path.join(subj_path, f"T1{suffix}.nii")).get_fdata(),
        'T2': nib.load(os.path.join(subj_path, f"T2{suffix}.nii")).get_fdata(),
        'rNa_hr': nib.load(os.path.join(subj_path, f"rNa_hr_registered{suffix}.nii")).get_fdata(),
    }
    
    # Print shapes
    print(f"\n{subject_id} - Volume shapes:")
    for name, vol in channels.items():
        print(f"  {name:15s}: {vol.shape}")
    
    # Extract the same slice from all channels
    slices = {name: vol[slice_idx, :, :] for name, vol in channels.items()}
    
    # Check if rNa_lr and rNa_hr have similar non-zero regions
    rna_lr_nonzero = np.count_nonzero(slices['rNa_lr'])
    rna_hr_nonzero = np.count_nonzero(slices['rNa_hr'])
    
    print(f"\nSlice {slice_idx} statistics:")
    print(f"  rNa_lr non-zero pixels: {rna_lr_nonzero}")
    print(f"  rNa_hr non-zero pixels: {rna_hr_nonzero}")
    
    for name, slice_data in slices.items():
        print(f"  {name:15s}: mean={slice_data.mean():.4f}, std={slice_data.std():.4f}, "
              f"min={slice_data.min():.4f}, max={slice_data.max():.4f}")
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Plot all input channels
    axes[0, 0].imshow(slices['rNa_lr'], cmap='gray', vmin=0, vmax=slices['rNa_lr'].max())
    axes[0, 0].set_title(f'rNa_lr (Input Ch 0)\nSlice {slice_idx}')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(slices['PD'], cmap='gray', vmin=0, vmax=slices['PD'].max())
    axes[0, 1].set_title(f'PD (Input Ch 1)\nSlice {slice_idx}')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(slices['T1'], cmap='gray', vmin=0, vmax=slices['T1'].max())
    axes[0, 2].set_title(f'T1 (Input Ch 2)\nSlice {slice_idx}')
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(slices['T2'], cmap='gray', vmin=0, vmax=slices['T2'].max())
    axes[1, 0].set_title(f'T2 (Input Ch 3)\nSlice {slice_idx}')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(slices['rNa_hr'], cmap='hot', vmin=0, vmax=slices['rNa_hr'].max())
    axes[1, 1].set_title(f'rNa_hr (Target)\nSlice {slice_idx}')
    axes[1, 1].axis('off')
    
    # Overlay rNa_lr and rNa_hr to check alignment
    # Normalize both for visualization
    lr_norm = slices['rNa_lr'] / (slices['rNa_lr'].max() + 1e-8)
    hr_norm = slices['rNa_hr'] / (slices['rNa_hr'].max() + 1e-8)
    
    # Create RGB overlay: rNa_lr in red, rNa_hr in green
    overlay = np.zeros((*lr_norm.shape, 3))
    overlay[:, :, 0] = lr_norm  # Red channel = rNa_lr
    overlay[:, :, 1] = hr_norm  # Green channel = rNa_hr
    # If aligned, overlap appears yellow; red=LR only; green=HR only
    
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title(f'Overlay: rNa_lr (Red) + rNa_hr (Green)\nYellow = Good alignment')
    axes[1, 2].axis('off')
    
    plt.suptitle(f'{subject_id} - Alignment Check (Slice {slice_idx})', 
                 fontsize=14, fontweight='bold')
    
    output_path = f'alignment_check_{subject_id}_slice{slice_idx}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {output_path}")
    
    return slices


def check_multiple_slices(data_dir, subject_id, suffix="_masked_norm", num_slices=5):
    """Check multiple slices to see the pattern."""
    
    subj_path = os.path.join(data_dir, subject_id)
    
    # Load rNa_lr and rNa_hr
    rna_lr = nib.load(os.path.join(subj_path, f"rNa_lr{suffix}.nii")).get_fdata()
    rna_hr = nib.load(os.path.join(subj_path, f"rNa_hr_registered{suffix}.nii")).get_fdata()
    
    print(f"\n{subject_id} - Checking multiple slices:")
    print(f"rNa_lr shape: {rna_lr.shape}")
    print(f"rNa_hr shape: {rna_hr.shape}")
    
    # Find slices with content
    slice_indices = []
    for i in range(rna_hr.shape[0]):
        if np.count_nonzero(rna_hr[i]) > 100:  # Has some content
            slice_indices.append(i)
    
    # Select evenly spaced slices
    step = max(1, len(slice_indices) // num_slices)
    selected_slices = slice_indices[::step][:num_slices]
    
    print(f"Selected slices with content: {selected_slices}")
    
    # Create multi-slice visualization
    fig, axes = plt.subplots(num_slices, 3, figsize=(12, 4*num_slices))
    
    if num_slices == 1:
        axes = axes.reshape(1, -1)
    
    for idx, slice_idx in enumerate(selected_slices):
        lr_slice = rna_lr[slice_idx]
        hr_slice = rna_hr[slice_idx]
        
        # rNa_lr
        axes[idx, 0].imshow(lr_slice, cmap='gray', vmin=0, vmax=lr_slice.max())
        axes[idx, 0].set_title(f'rNa_lr - Slice {slice_idx}')
        axes[idx, 0].axis('off')
        
        # rNa_hr
        axes[idx, 1].imshow(hr_slice, cmap='hot', vmin=0, vmax=hr_slice.max())
        axes[idx, 1].set_title(f'rNa_hr - Slice {slice_idx}')
        axes[idx, 1].axis('off')
        
        # Overlay
        lr_norm = lr_slice / (lr_slice.max() + 1e-8)
        hr_norm = hr_slice / (hr_slice.max() + 1e-8)
        overlay = np.zeros((*lr_norm.shape, 3))
        overlay[:, :, 0] = lr_norm
        overlay[:, :, 1] = hr_norm
        
        axes[idx, 2].imshow(overlay)
        axes[idx, 2].set_title(f'Overlay - Slice {slice_idx}')
        axes[idx, 2].axis('off')
        
        # Stats
        correlation = np.corrcoef(lr_slice.flatten(), hr_slice.flatten())[0, 1]
        print(f"  Slice {slice_idx:2d}: LR_nonzero={np.count_nonzero(lr_slice):5d}, "
              f"HR_nonzero={np.count_nonzero(hr_slice):5d}, "
              f"correlation={correlation:.4f}")
    
    plt.suptitle(f'{subject_id} - Multiple Slices Alignment Check', 
                 fontsize=14, fontweight='bold')
    
    output_path = f'alignment_check_{subject_id}_multiple.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {output_path}")


def main():
    data_dir = os.path.expanduser("~/labspace/MNF_SR_hydra/data/NaSR/raw")
    
    print("=" * 80)
    print("NaSR Dataset Alignment Check")
    print("=" * 80)
    
    # Check a few subjects
    subjects = ['Subj1', 'Subj2', 'Subj4']
    
    for subject in subjects:
        if os.path.exists(os.path.join(data_dir, subject)):
            print(f"\n{'='*80}")
            print(f"Checking {subject}")
            print('='*80)
            
            # Check single slice alignment
            check_subject_alignment(data_dir, subject, slice_idx=28)
            
            # Check multiple slices
            check_multiple_slices(data_dir, subject, num_slices=5)
        else:
            print(f"\nWarning: {subject} not found")
    
    print("\n" + "=" * 80)
    print("Alignment check complete!")
    print("=" * 80)
    print("\nInterpretation:")
    print("  - Yellow overlay = Good alignment (LR and HR overlap)")
    print("  - Red areas = Only in rNa_lr (input)")
    print("  - Green areas = Only in rNa_hr (target)")
    print("  - High correlation (>0.8) = Good alignment")
    print("  - Low correlation (<0.5) = Poor alignment or mismatched slices")


if __name__ == "__main__":
    main()
