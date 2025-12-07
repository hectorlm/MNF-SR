"""
Create offline augmented dataset for NaSR.

This script generates multiple augmented versions of each subject by applying:
- 9 rotations from -60° to 60° (including 0°)
- Optional noise augmentation

This matches the strategy from the successful SodiumSR dataset (10x augmentation).
"""

import os
import sys
import numpy as np
import nibabel as nib
from pathlib import Path
from scipy import ndimage
from tqdm import tqdm
import argparse


def rotate_volume(volume: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate a 3D volume by the specified angle around the slice axis.
    
    Args:
        volume: 3D numpy array of shape (slices, height, width)
        angle: Rotation angle in degrees
        
    Returns:
        Rotated volume with same shape
    """
    if angle == 0:
        return volume
    
    # Rotate each slice independently
    rotated = np.zeros_like(volume)
    for i in range(volume.shape[0]):
        # scipy.ndimage.rotate rotates around the center
        # mode='constant' pads with zeros (background)
        # reshape=False keeps the same size
        rotated[i] = ndimage.rotate(
            volume[i], 
            angle, 
            reshape=False, 
            order=1,  # Bilinear interpolation
            mode='constant', 
            cval=0.0
        )
    
    return rotated


def add_gaussian_noise(volume: np.ndarray, noise_std: float) -> np.ndarray:
    """
    Add Gaussian noise to a volume.
    
    Args:
        volume: 3D numpy array
        noise_std: Standard deviation of noise (relative to volume max)
        
    Returns:
        Noisy volume, clipped to [0, original_max]
    """
    volume_max = volume.max()
    noise = np.random.normal(0, noise_std * volume_max, volume.shape)
    noisy_volume = volume + noise
    # Clip to valid range [0, original_max]
    noisy_volume = np.clip(noisy_volume, 0, volume_max)
    return noisy_volume


def create_augmented_dataset(
    input_dir: str,
    output_dir: str,
    subjects: list = None,
    rotation_angles: list = None,
    add_noise: bool = True,
    noise_levels: list = [0.01],
    suffix: str = "_masked"
):
    """
    Create augmented copies of the NaSR dataset.
    
    Args:
        input_dir: Path to original NaSR/raw directory
        output_dir: Path to save augmented data
        subjects: List of subject IDs to augment (default: all except Subj1)
        rotation_angles: List of rotation angles in degrees
        add_noise: Whether to add noise augmentation
        noise_levels: List of noise standard deviations (relative to max intensity)
        suffix: File suffix (_masked or _masked_norm)
    """
    # Expand paths
    input_dir = os.path.expanduser(input_dir)
    output_dir = os.path.expanduser(output_dir)
    
    # Default subjects: all except Subj1 (test set)
    if subjects is None:
        subjects = [f'Subj{i}' for i in range(2, 9)]  # Subj2-Subj8 (training subjects)
    
    # Default rotation angles: -60° to 60° in 15° steps (9 rotations)
    if rotation_angles is None:
        rotation_angles = list(range(-60, 61, 15))  # [-60, -45, -30, -15, 0, 15, 30, 45, 60]
    
    print(f"Creating augmented dataset:")
    print(f"  Input directory: {input_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Subjects: {subjects}")
    print(f"  Rotation angles: {rotation_angles}")
    print(f"  Noise levels: {noise_levels if add_noise else 'None'}")
    print(f"  File suffix: {suffix}")
    print()
    
    # Define channel names
    input_channels = ['rNa_lr', 'PD', 'T1', 'T2']
    target_channel = 'rNa_hr_registered'
    all_channels = input_channels + [target_channel]
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Statistics
    total_augmented = 0
    
    # Process each subject
    for subj_id in tqdm(subjects, desc="Processing subjects"):
        subj_input_path = os.path.join(input_dir, subj_id)
        
        if not os.path.exists(subj_input_path):
            print(f"Warning: Subject {subj_id} not found at {subj_input_path}")
            continue
        
        # Load all volumes for this subject
        print(f"\nLoading {subj_id}...")
        volumes = {}
        affine = None
        
        for channel in all_channels:
            file_path = os.path.join(subj_input_path, f"{channel}{suffix}.nii")
            
            if not os.path.exists(file_path):
                print(f"Warning: Missing file {file_path}")
                continue
            
            nii = nib.load(file_path)
            volumes[channel] = nii.get_fdata()
            
            if affine is None:
                affine = nii.affine  # Save affine for output
        
        if len(volumes) != len(all_channels):
            print(f"Error: Incomplete data for {subj_id}, skipping...")
            continue
        
        # Create augmented versions
        print(f"Creating augmented versions for {subj_id}...")
        
        # 1. Rotation augmentations
        for angle in tqdm(rotation_angles, desc=f"  Rotations", leave=False):
            aug_subj_id = f"{subj_id}_rot{angle:+04d}"  # e.g., Subj2_rot-060, Subj2_rot+000
            output_subj_path = os.path.join(output_dir, aug_subj_id)
            Path(output_subj_path).mkdir(parents=True, exist_ok=True)
            
            # Rotate and save all channels
            for channel, volume in volumes.items():
                rotated_volume = rotate_volume(volume, angle)
                
                # Save as NIfTI
                nii_out = nib.Nifti1Image(rotated_volume, affine=affine)
                output_path = os.path.join(output_subj_path, f"{channel}{suffix}.nii")
                nib.save(nii_out, output_path)
            
            total_augmented += 1
        
        # 2. Noise augmentations (only for non-rotated version)
        if add_noise:
            for noise_level in tqdm(noise_levels, desc=f"  Noise", leave=False):
                aug_subj_id = f"{subj_id}_noise{int(noise_level*100):02d}"  # e.g., Subj2_noise01
                output_subj_path = os.path.join(output_dir, aug_subj_id)
                Path(output_subj_path).mkdir(parents=True, exist_ok=True)
                
                # Add noise to input channels only, not target
                for channel, volume in volumes.items():
                    if channel == target_channel:
                        # Don't add noise to target
                        output_volume = volume
                    else:
                        # Add Gaussian noise to input channels
                        output_volume = add_gaussian_noise(volume, noise_level)
                    
                    # Save as NIfTI
                    nii_out = nib.Nifti1Image(output_volume, affine=affine)
                    output_path = os.path.join(output_subj_path, f"{channel}{suffix}.nii")
                    nib.save(nii_out, output_path)
                
                total_augmented += 1
    
    # Print summary
    print("\n" + "="*60)
    print("Augmentation Complete!")
    print("="*60)
    print(f"Original subjects: {len(subjects)}")
    print(f"Augmented subjects created: {total_augmented}")
    print(f"Augmentation factor: {total_augmented / len(subjects):.1f}x")
    print(f"Output directory: {output_dir}")
    print()
    print(f"Total subjects in augmented dataset: {total_augmented}")
    print(f"  - Rotation variants: {len(subjects) * len(rotation_angles)}")
    if add_noise:
        print(f"  - Noise variants: {len(subjects) * len(noise_levels)}")
    print()
    print("Next steps:")
    print("1. Update your config to use the augmented dataset:")
    print(f"   data_dir: {output_dir}")
    print("2. Disable online augmentation:")
    print("   augment_train: False")
    print("3. Launch training with the expanded dataset!")


def main():
    parser = argparse.ArgumentParser(
        description="Create offline augmented NaSR dataset"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="~/labspace/MNF_SR_hydra/data/NaSR/raw",
        help="Input directory with original NaSR data"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="~/labspace/MNF_SR_hydra/data/NaSR/augmented",
        help="Output directory for augmented data"
    )
    parser.add_argument(
        "--subjects",
        type=str,
        nargs="+",
        default=None,
        help="List of subjects to augment (default: Subj2-Subj8)"
    )
    parser.add_argument(
        "--rotation_angles",
        type=int,
        nargs="+",
        default=None,
        help="List of rotation angles in degrees (default: -60 to 60 in 15° steps)"
    )
    parser.add_argument(
        "--add_noise",
        action="store_true",
        default=True,
        help="Add noise augmentation"
    )
    parser.add_argument(
        "--noise_levels",
        type=float,
        nargs="+",
        default=[0.01],
        help="Noise levels as fractions of max intensity (default: [0.01])"
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_masked",
        choices=["_masked", "_masked_norm"],
        help="File suffix for NIfTI files"
    )
    
    args = parser.parse_args()
    
    create_augmented_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        subjects=args.subjects,
        rotation_angles=args.rotation_angles,
        add_noise=args.add_noise,
        noise_levels=args.noise_levels,
        suffix=args.suffix
    )


if __name__ == "__main__":
    main()
