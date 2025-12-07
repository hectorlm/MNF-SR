"""
Analyze and visualize slice filtering results.

This script helps you understand which slices are being kept vs filtered,
and allows you to tune the filtering thresholds.
"""

import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path


def analyze_subject_slices(subject_id, data_dir, suffix="_masked_norm", 
                           empty_threshold=0.01, min_intensity=0.05):
    """Analyze all slices from a subject and show which would be filtered."""
    
    subj_path = os.path.join(os.path.expanduser(data_dir), subject_id)
    
    # Load target (rNa_hr)
    target_path = os.path.join(subj_path, f"rNa_hr_registered{suffix}.nii")
    target_nii = nib.load(target_path)
    target_volume = target_nii.get_fdata()
    
    # Load one input for visualization (rNa_lr)
    input_path = os.path.join(subj_path, f"rNa_lr{suffix}.nii")
    input_nii = nib.load(input_path)
    input_volume = input_nii.get_fdata()
    
    # Normalize
    target_volume = normalize_volume(target_volume)
    input_volume = normalize_volume(input_volume)
    
    num_slices = target_volume.shape[0]
    
    # Analyze each slice
    results = []
    for slice_idx in range(num_slices):
        target_slice = target_volume[slice_idx, :, :]
        input_slice = input_volume[slice_idx, :, :]
        
        # Apply same filtering logic
        non_zero_ratio = np.count_nonzero(target_slice > 0.01) / target_slice.size
        mean_intensity = target_slice.mean()
        input_mean = input_slice.mean()
        
        is_valid = (non_zero_ratio >= empty_threshold and 
                   mean_intensity >= min_intensity and
                   input_mean >= min_intensity * 0.5)
        
        results.append({
            'slice': slice_idx,
            'non_zero_ratio': non_zero_ratio,
            'mean_intensity': mean_intensity,
            'input_mean': input_mean,
            'is_valid': is_valid,
            'target_slice': target_slice,
            'input_slice': input_slice
        })
    
    return results


def normalize_volume(volume):
    """Normalize volume to [0, 1] range."""
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)
    vmin = volume.min()
    vmax = volume.max()
    if vmax > vmin:
        volume = (volume - vmin) / (vmax - vmin)
    else:
        volume = np.zeros_like(volume)
    return volume


def visualize_filtering(subject_id, data_dir, suffix="_masked_norm", 
                       empty_threshold=0.01, min_intensity=0.05,
                       output_dir="filtering_analysis"):
    """Create visualizations showing kept vs filtered slices."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\nAnalyzing {subject_id}...")
    results = analyze_subject_slices(subject_id, data_dir, suffix, 
                                     empty_threshold, min_intensity)
    
    num_slices = len(results)
    kept_slices = sum(1 for r in results if r['is_valid'])
    filtered_slices = num_slices - kept_slices
    
    print(f"  Total slices: {num_slices}")
    print(f"  Kept: {kept_slices} ({kept_slices/num_slices*100:.1f}%)")
    print(f"  Filtered: {filtered_slices} ({filtered_slices/num_slices*100:.1f}%)")
    
    # Plot 1: Metrics over slices
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    
    slice_indices = [r['slice'] for r in results]
    non_zero_ratios = [r['non_zero_ratio'] for r in results]
    mean_intensities = [r['mean_intensity'] for r in results]
    input_means = [r['input_mean'] for r in results]
    is_valid = [r['is_valid'] for r in results]
    
    # Color code: green for kept, red for filtered
    colors = ['green' if v else 'red' for v in is_valid]
    
    axes[0].bar(slice_indices, non_zero_ratios, color=colors, alpha=0.6)
    axes[0].axhline(y=empty_threshold, color='blue', linestyle='--', 
                   label=f'Threshold: {empty_threshold}')
    axes[0].set_ylabel('Non-zero Pixel Ratio')
    axes[0].set_title(f'{subject_id}: Slice Filtering Analysis')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].bar(slice_indices, mean_intensities, color=colors, alpha=0.6)
    axes[1].axhline(y=min_intensity, color='blue', linestyle='--', 
                   label=f'Threshold: {min_intensity}')
    axes[1].set_ylabel('Target Mean Intensity')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].bar(slice_indices, input_means, color=colors, alpha=0.6)
    axes[2].axhline(y=min_intensity*0.5, color='blue', linestyle='--', 
                   label=f'Threshold: {min_intensity*0.5}')
    axes[2].set_ylabel('Input Mean Intensity')
    axes[2].set_xlabel('Slice Index')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='green', alpha=0.6, label='Kept'),
                      Patch(facecolor='red', alpha=0.6, label='Filtered')]
    axes[0].legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{subject_id}_filtering_metrics.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Visual comparison of kept vs filtered slices
    kept_results = [r for r in results if r['is_valid']]
    filtered_results = [r for r in results if not r['is_valid']]
    
    # Show first 10 of each
    fig, axes = plt.subplots(2, 10, figsize=(25, 6))
    
    for i in range(min(10, len(kept_results))):
        axes[0, i].imshow(kept_results[i]['target_slice'], cmap='hot', vmin=0, vmax=1)
        axes[0, i].set_title(f"Kept\nSlice {kept_results[i]['slice']}", fontsize=8)
        axes[0, i].axis('off')
    
    for i in range(min(10, len(filtered_results))):
        axes[1, i].imshow(filtered_results[i]['target_slice'], cmap='hot', vmin=0, vmax=1)
        axes[1, i].set_title(f"Filtered\nSlice {filtered_results[i]['slice']}", fontsize=8)
        axes[1, i].axis('off')
    
    # Fill empty plots
    for i in range(len(kept_results), 10):
        axes[0, i].axis('off')
    for i in range(len(filtered_results), 10):
        axes[1, i].axis('off')
    
    plt.suptitle(f'{subject_id}: Kept vs Filtered Slices (Target rNa_hr)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{subject_id}_visual_comparison.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved visualizations to {output_dir}/")
    
    return results


def compare_thresholds(subject_id, data_dir, suffix="_masked_norm", output_dir="filtering_analysis"):
    """Compare different threshold settings."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Test different thresholds
    threshold_configs = [
        (0.005, 0.03, "Lenient"),   # Keep more slices
        (0.01, 0.05, "Default"),    # Current default
        (0.02, 0.08, "Strict"),     # Filter more aggressively
    ]
    
    fig, axes = plt.subplots(len(threshold_configs), 1, figsize=(15, 12))
    
    for idx, (empty_th, intensity_th, label) in enumerate(threshold_configs):
        results = analyze_subject_slices(subject_id, data_dir, suffix, 
                                        empty_th, intensity_th)
        
        kept_count = sum(1 for r in results if r['is_valid'])
        total_count = len(results)
        
        slice_indices = [r['slice'] for r in results]
        mean_intensities = [r['mean_intensity'] for r in results]
        is_valid = [r['is_valid'] for r in results]
        colors = ['green' if v else 'red' for v in is_valid]
        
        axes[idx].bar(slice_indices, mean_intensities, color=colors, alpha=0.6)
        axes[idx].axhline(y=intensity_th, color='blue', linestyle='--', 
                         label=f'Threshold: {intensity_th}')
        axes[idx].set_ylabel('Mean Intensity')
        axes[idx].set_title(f'{label}: empty_th={empty_th}, intensity_th={intensity_th} '
                          f'→ Kept {kept_count}/{total_count} ({kept_count/total_count*100:.1f}%)')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Slice Index')
    plt.suptitle(f'{subject_id}: Comparing Different Filtering Thresholds', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{subject_id}_threshold_comparison.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nThreshold comparison saved to {output_dir}/")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze slice filtering')
    parser.add_argument('--data_dir', type=str, 
                       default='~/labspace/MNF_SR_hydra/data/NaSR/raw',
                       help='Path to NaSR raw data')
    parser.add_argument('--suffix', type=str, default='_masked_norm',
                       help='File suffix (_masked or _masked_norm)')
    parser.add_argument('--subjects', nargs='+', 
                       default=['Subj1', 'Subj2', 'Subj3', 'Subj4', 'Subj5', 
                               'Subj6', 'Subj7', 'Subj8'],
                       help='Subjects to analyze')
    parser.add_argument('--output_dir', type=str, default='filtering_analysis',
                       help='Output directory')
    parser.add_argument('--empty_threshold', type=float, default=0.01,
                       help='Empty slice threshold')
    parser.add_argument('--min_intensity', type=float, default=0.05,
                       help='Minimum mean intensity')
    parser.add_argument('--compare_thresholds', action='store_true',
                       help='Compare different threshold settings')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Slice Filtering Analysis")
    print("=" * 80)
    
    total_kept = 0
    total_slices = 0
    
    for subject_id in args.subjects:
        results = visualize_filtering(
            subject_id, args.data_dir, args.suffix,
            args.empty_threshold, args.min_intensity, args.output_dir
        )
        
        kept = sum(1 for r in results if r['is_valid'])
        total_kept += kept
        total_slices += len(results)
        
        if args.compare_thresholds and subject_id == args.subjects[0]:
            # Only compare for first subject
            compare_thresholds(subject_id, args.data_dir, args.suffix, args.output_dir)
    
    print("\n" + "=" * 80)
    print(f"Overall Statistics:")
    print(f"  Total slices: {total_slices}")
    print(f"  Kept: {total_kept} ({total_kept/total_slices*100:.1f}%)")
    print(f"  Filtered: {total_slices - total_kept} ({(total_slices - total_kept)/total_slices*100:.1f}%)")
    print("=" * 80)
    print(f"\nVisualizations saved to: {args.output_dir}/")
    print("\nTo adjust filtering, modify these parameters in configs/data/nasr.yaml:")
    print(f"  filter_empty_slices: True")
    print(f"  empty_slice_threshold: {args.empty_threshold} (try 0.005-0.02)")
    print(f"  min_mean_intensity: {args.min_intensity} (try 0.03-0.10)")
    print("=" * 80)


if __name__ == "__main__":
    main()
