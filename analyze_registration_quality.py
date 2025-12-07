"""
Identify subjects with poor rNa_hr registration.
This checks the spatial correlation between rNa_lr and rNa_hr for all subjects.
"""

import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path

def analyze_registration_quality(data_dir, suffix="_masked_norm", correlation_threshold=0.7):
    """
    Analyze registration quality for all subjects.
    
    Args:
        data_dir: Path to data directory
        suffix: File suffix to use
        correlation_threshold: Minimum correlation to consider "well registered"
    
    Returns:
        Dictionary with registration quality metrics per subject
    """
    
    results = {}
    
    print("=" * 80)
    print("Registration Quality Analysis")
    print("=" * 80)
    print(f"\nCorrelation threshold for 'good' registration: {correlation_threshold}")
    print(f"Checking suffix: {suffix}\n")
    
    for i in range(1, 9):
        subject = f"Subj{i}"
        subj_path = os.path.join(data_dir, subject)
        
        if not os.path.exists(subj_path):
            print(f"{subject}: MISSING")
            continue
        
        # Load rNa_lr and rNa_hr
        lr_path = os.path.join(subj_path, f"rNa_lr{suffix}.nii")
        hr_path = os.path.join(subj_path, f"rNa_hr_registered{suffix}.nii")
        
        if not os.path.exists(lr_path) or not os.path.exists(hr_path):
            print(f"{subject}: FILES MISSING")
            continue
        
        rna_lr = nib.load(lr_path).get_fdata()
        rna_hr = nib.load(hr_path).get_fdata()
        
        # Compute correlations for all slices
        num_slices = rna_lr.shape[0]
        correlations = []
        
        for slice_idx in range(num_slices):
            lr_slice = rna_lr[slice_idx].flatten()
            hr_slice = rna_hr[slice_idx].flatten()
            
            # Remove NaNs
            valid = ~(np.isnan(lr_slice) | np.isnan(hr_slice))
            
            if valid.sum() > 100:  # Need enough valid pixels
                corr = np.corrcoef(lr_slice[valid], hr_slice[valid])[0, 1]
                correlations.append(corr)
            else:
                correlations.append(np.nan)
        
        correlations = np.array(correlations)
        valid_corrs = correlations[~np.isnan(correlations)]
        
        if len(valid_corrs) > 0:
            mean_corr = valid_corrs.mean()
            min_corr = valid_corrs.min()
            max_corr = valid_corrs.max()
            std_corr = valid_corrs.std()
            
            # Count slices below threshold
            poor_slices = np.sum(valid_corrs < correlation_threshold)
            poor_pct = (poor_slices / len(valid_corrs)) * 100
            
            results[subject] = {
                'mean_correlation': mean_corr,
                'min_correlation': min_corr,
                'max_correlation': max_corr,
                'std_correlation': std_corr,
                'num_slices': len(valid_corrs),
                'poor_slices': poor_slices,
                'poor_percentage': poor_pct,
                'all_correlations': correlations
            }
            
            # Determine status
            if mean_corr >= correlation_threshold and poor_pct < 20:
                status = "✓ GOOD"
                color = "\033[92m"  # Green
            elif mean_corr >= (correlation_threshold - 0.1):
                status = "⚠ MARGINAL"
                color = "\033[93m"  # Yellow
            else:
                status = "✗ POOR"
                color = "\033[91m"  # Red
            
            reset = "\033[0m"
            
            print(f"{subject}: {color}{status}{reset}")
            print(f"  Mean correlation: {mean_corr:.4f}")
            print(f"  Range: [{min_corr:.4f}, {max_corr:.4f}]")
            print(f"  Std: {std_corr:.4f}")
            print(f"  Poor slices (<{correlation_threshold}): {poor_slices}/{len(valid_corrs)} ({poor_pct:.1f}%)")
        else:
            print(f"{subject}: NO VALID SLICES")
            results[subject] = None
    
    return results


def visualize_registration_quality(results, output_path="registration_quality.png"):
    """Create visualization of registration quality across subjects."""
    
    subjects = sorted([s for s in results.keys() if results[s] is not None])
    
    if not subjects:
        print("No valid data to visualize")
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Mean correlation per subject
    means = [results[s]['mean_correlation'] for s in subjects]
    colors = ['green' if m >= 0.7 else 'orange' if m >= 0.6 else 'red' for m in means]
    
    axes[0].bar(subjects, means, color=colors, alpha=0.7, edgecolor='black')
    axes[0].axhline(y=0.7, color='green', linestyle='--', linewidth=2, label='Good (≥0.7)')
    axes[0].axhline(y=0.6, color='orange', linestyle='--', linewidth=2, label='Marginal (≥0.6)')
    axes[0].set_ylabel('Mean Correlation', fontsize=12)
    axes[0].set_title('Registration Quality: Mean Correlation per Subject', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Add values on bars
    for i, (subj, mean) in enumerate(zip(subjects, means)):
        axes[0].text(i, mean + 0.02, f'{mean:.3f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Correlation distribution (box plot)
    corr_data = [results[s]['all_correlations'][~np.isnan(results[s]['all_correlations'])] 
                 for s in subjects]
    
    bp = axes[1].boxplot(corr_data, labels=subjects, patch_artist=True)
    
    # Color boxes
    for patch, mean in zip(bp['boxes'], means):
        if mean >= 0.7:
            patch.set_facecolor('lightgreen')
        elif mean >= 0.6:
            patch.set_facecolor('lightyellow')
        else:
            patch.set_facecolor('lightcoral')
    
    axes[1].axhline(y=0.7, color='green', linestyle='--', linewidth=2, alpha=0.7)
    axes[1].axhline(y=0.6, color='orange', linestyle='--', linewidth=2, alpha=0.7)
    axes[1].set_ylabel('Correlation', fontsize=12)
    axes[1].set_title('Registration Quality: Distribution Across All Slices', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved visualization: {output_path}")


def create_recommendations(results, correlation_threshold=0.7):
    """Create recommendations based on registration quality."""
    
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    
    good_subjects = []
    marginal_subjects = []
    poor_subjects = []
    
    for subject, data in results.items():
        if data is None:
            continue
        
        mean_corr = data['mean_correlation']
        poor_pct = data['poor_percentage']
        
        if mean_corr >= correlation_threshold and poor_pct < 20:
            good_subjects.append(subject)
        elif mean_corr >= (correlation_threshold - 0.1):
            marginal_subjects.append(subject)
        else:
            poor_subjects.append(subject)
    
    print(f"\n✓ GOOD Registration ({len(good_subjects)} subjects):")
    print(f"  {', '.join(good_subjects) if good_subjects else 'None'}")
    print(f"  → Safe to use for training")
    
    print(f"\n⚠ MARGINAL Registration ({len(marginal_subjects)} subjects):")
    print(f"  {', '.join(marginal_subjects) if marginal_subjects else 'None'}")
    print(f"  → Use with caution, may reduce training quality")
    
    print(f"\n✗ POOR Registration ({len(poor_subjects)} subjects):")
    print(f"  {', '.join(poor_subjects) if poor_subjects else 'None'}")
    print(f"  → EXCLUDE from training! Will harm model performance")
    
    print("\n" + "-" * 80)
    print("SUGGESTED ACTIONS:")
    print("-" * 80)
    
    if poor_subjects:
        print(f"\n1. EXCLUDE poor subjects from dataset:")
        print(f"   Update subject lists in nasr_datamodule.py or config")
        print(f"   Poor subjects to exclude: {', '.join(poor_subjects)}")
    
    if marginal_subjects:
        print(f"\n2. REVIEW marginal subjects:")
        print(f"   Visual inspection recommended: {', '.join(marginal_subjects)}")
    
    if good_subjects:
        print(f"\n3. PROCEED with good subjects:")
        print(f"   {len(good_subjects)} subjects have good registration")
        print(f"   Train/Val/Test split should use only these subjects")
    
    # Suggest new splits
    if len(good_subjects) >= 3:
        print(f"\n4. SUGGESTED SPLIT (using only good subjects):")
        print(f"   Test:  {good_subjects[0]} (hold-out)")
        if len(good_subjects) >= 5:
            print(f"   Val:   {good_subjects[1:3]}")
            print(f"   Train: {good_subjects[3:]}")
        elif len(good_subjects) >= 3:
            print(f"   Val:   {good_subjects[1]}")
            print(f"   Train: {good_subjects[2:]}")


def main():
    data_dir = os.path.expanduser("~/labspace/MNF_SR_hydra/data/NaSR/raw")
    
    print("\n" + "=" * 80)
    print("NaSR Dataset: Registration Quality Checker")
    print("=" * 80)
    print("\nThis tool checks if rNa_hr is properly registered to rNa_lr")
    print("by computing spatial correlation between them.\n")
    
    # Analyze registration quality
    results = analyze_registration_quality(data_dir, suffix="_masked_norm", correlation_threshold=0.7)
    
    # Create visualization
    visualize_registration_quality(results)
    
    # Provide recommendations
    create_recommendations(results, correlation_threshold=0.7)
    
    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Review the visualization: registration_quality.png")
    print("2. Exclude subjects with poor registration")
    print("3. Update your config or datamodule to use only good subjects")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
