"""
Detailed check of NIfTI file dimensions and slice extraction.
"""

import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

def check_nifti_orientation(data_dir, subject_id, suffix="_masked_norm"):
    """Check NIfTI file headers and orientations."""
    
    subj_path = os.path.join(data_dir, subject_id)
    
    channels = ['rNa_lr', 'PD', 'T1', 'T2', 'rNa_hr_registered']
    
    print(f"\n{'='*80}")
    print(f"{subject_id} - NIfTI Header Information")
    print('='*80)
    
    nifti_data = {}
    
    for channel in channels:
        filepath = os.path.join(subj_path, f"{channel}{suffix}.nii")
        if os.path.exists(filepath):
            img = nib.load(filepath)
            data = img.get_fdata()
            
            nifti_data[channel] = {'img': img, 'data': data}
            
            print(f"\n{channel}:")
            print(f"  File: {os.path.basename(filepath)}")
            print(f"  Shape: {data.shape}")
            print(f"  Data type: {data.dtype}")
            print(f"  Affine:\n{img.affine}")
            print(f"  Orientation: {nib.aff2axcodes(img.affine)}")
            
    return nifti_data


def compare_slice_extraction(data_dir, subject_id, suffix="_masked_norm"):
    """Compare how slices look when extracted from different axes."""
    
    subj_path = os.path.join(data_dir, subject_id)
    
    # Load rNa_lr and rNa_hr
    rna_lr_img = nib.load(os.path.join(subj_path, f"rNa_lr{suffix}.nii"))
    rna_hr_img = nib.load(os.path.join(subj_path, f"rNa_hr_registered{suffix}.nii"))
    
    rna_lr = rna_lr_img.get_fdata()
    rna_hr = rna_hr_img.get_fdata()
    
    print(f"\n{'='*80}")
    print(f"{subject_id} - Slice Extraction Comparison")
    print('='*80)
    print(f"\nrNa_lr shape: {rna_lr.shape}")
    print(f"rNa_hr shape: {rna_hr.shape}")
    
    # Try extracting slices from different axes
    slice_idx = 28
    
    # Axis 0 (current approach)
    lr_axis0 = rna_lr[slice_idx, :, :]
    hr_axis0 = rna_hr[slice_idx, :, :]
    
    # Axis 1
    if rna_lr.shape[1] > slice_idx:
        lr_axis1 = rna_lr[:, slice_idx, :]
        hr_axis1 = rna_hr[:, slice_idx, :]
    else:
        lr_axis1 = None
        hr_axis1 = None
    
    # Axis 2
    if rna_lr.shape[2] > slice_idx:
        lr_axis2 = rna_lr[:, :, slice_idx]
        hr_axis2 = rna_hr[:, :, slice_idx]
    else:
        lr_axis2 = None
        hr_axis2 = None
    
    # Create visualization
    fig, axes = plt.subplots(3, 2, figsize=(10, 15))
    
    # Axis 0
    axes[0, 0].imshow(lr_axis0, cmap='gray')
    axes[0, 0].set_title(f'rNa_lr [slice_idx, :, :]\n(Axis 0, slice {slice_idx})')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(hr_axis0, cmap='hot')
    axes[0, 1].set_title(f'rNa_hr [slice_idx, :, :]\n(Axis 0, slice {slice_idx})')
    axes[0, 1].axis('off')
    
    # Axis 1
    if lr_axis1 is not None:
        axes[1, 0].imshow(lr_axis1, cmap='gray')
        axes[1, 0].set_title(f'rNa_lr [:, slice_idx, :]\n(Axis 1, slice {slice_idx})')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(hr_axis1, cmap='hot')
        axes[1, 1].set_title(f'rNa_hr [:, slice_idx, :]\n(Axis 1, slice {slice_idx})')
        axes[1, 1].axis('off')
    
    # Axis 2
    if lr_axis2 is not None:
        axes[2, 0].imshow(lr_axis2, cmap='gray')
        axes[2, 0].set_title(f'rNa_lr [:, :, slice_idx]\n(Axis 2, slice {slice_idx})')
        axes[2, 0].axis('off')
        
        axes[2, 1].imshow(hr_axis2, cmap='hot')
        axes[2, 1].set_title(f'rNa_hr [:, :, slice_idx]\n(Axis 2, slice {slice_idx})')
        axes[2, 1].axis('off')
    
    plt.suptitle(f'{subject_id} - Different Axis Slice Extractions\nslice_idx={slice_idx}', 
                 fontsize=14, fontweight='bold')
    
    output_path = f'axis_comparison_{subject_id}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {output_path}")
    
    # Compute correlations for each axis
    print(f"\nCorrelations at slice {slice_idx}:")
    
    lr_flat = lr_axis0.flatten()
    hr_flat = hr_axis0.flatten()
    valid = ~(np.isnan(lr_flat) | np.isnan(hr_flat))
    if valid.sum() > 0:
        corr0 = np.corrcoef(lr_flat[valid], hr_flat[valid])[0, 1]
        print(f"  Axis 0: {corr0:.4f}")
    
    if lr_axis1 is not None:
        lr_flat = lr_axis1.flatten()
        hr_flat = hr_axis1.flatten()
        valid = ~(np.isnan(lr_flat) | np.isnan(hr_flat))
        if valid.sum() > 0:
            corr1 = np.corrcoef(lr_flat[valid], hr_flat[valid])[0, 1]
            print(f"  Axis 1: {corr1:.4f}")
    
    if lr_axis2 is not None:
        lr_flat = lr_axis2.flatten()
        hr_flat = hr_axis2.flatten()
        valid = ~(np.isnan(lr_flat) | np.isnan(hr_flat))
        if valid.sum() > 0:
            corr2 = np.corrcoef(lr_flat[valid], hr_flat[valid])[0, 1]
            print(f"  Axis 2: {corr2:.4f}")


def check_actual_dataloader_sample(subject_id="Subj1"):
    """Check what the actual dataloader returns."""
    
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path.cwd()))
    
    from src.data.nasr_datamodule import NaSRDataModule
    
    print(f"\n{'='*80}")
    print(f"Checking Actual DataLoader Output for {subject_id}")
    print('='*80)
    
    dm = NaSRDataModule(
        data_dir="~/labspace/MNF_SR_hydra/data/NaSR/raw",
        cache_dir="~/labspace/MNF_SR_hydra/data/NaSR/cache",
        suffix="_masked_norm",
        val_subjects=["Subj2", "Subj3"],
        batch_size=1,
        num_workers=0,
        filter_empty_slices=False,  # Disable filtering to see all slices
        augment_train=False,
    )
    
    dm.setup("test")
    
    # Get test dataset (Subj1)
    test_dataset = dm.data_test
    
    print(f"\nTest dataset (Subj1) size: {len(test_dataset)} samples")
    
    # Check first few samples
    for i in range(min(5, len(test_dataset))):
        inputs, target, metadata = test_dataset[i]
        
        print(f"\nSample {i}:")
        print(f"  Metadata: {metadata}")
        print(f"  Input shape: {inputs.shape}")
        print(f"  Target shape: {target.shape}")
        print(f"  Input (rNa_lr) range: [{inputs[0].min():.4f}, {inputs[0].max():.4f}]")
        print(f"  Target (rNa_hr) range: [{target[0].min():.4f}, {target[0].max():.4f}]")
        
        # Check if they correlate
        lr_flat = inputs[0].flatten().numpy()
        hr_flat = target[0].flatten().numpy()
        valid = ~(np.isnan(lr_flat) | np.isnan(hr_flat))
        if valid.sum() > 0:
            corr = np.corrcoef(lr_flat[valid], hr_flat[valid])[0, 1]
            print(f"  Correlation: {corr:.4f}")


def main():
    data_dir = os.path.expanduser("~/labspace/MNF_SR_hydra/data/NaSR/raw")
    
    print("=" * 80)
    print("Detailed NIfTI Dimension and Orientation Check")
    print("=" * 80)
    
    subject = "Subj1"
    
    # Check NIfTI headers
    nifti_data = check_nifti_orientation(data_dir, subject)
    
    # Compare slice extraction from different axes
    compare_slice_extraction(data_dir, subject)
    
    # Check what dataloader actually returns
    try:
        check_actual_dataloader_sample(subject)
    except Exception as e:
        print(f"\nError checking dataloader: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("=" * 80)
    print("\nCheck the generated image 'axis_comparison_Subj1.png'")
    print("to see if slices are being extracted from the correct axis.")


if __name__ == "__main__":
    main()
