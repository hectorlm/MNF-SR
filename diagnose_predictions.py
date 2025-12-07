"""Diagnose why predictions appear inverted."""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

def analyze_prediction_values(pred_dir):
    """Analyze the actual values in predictions."""
    pred_dir = Path(pred_dir)
    
    # Find PNG files
    sr_files = sorted(pred_dir.glob("*_sr.png"))
    hr_files = sorted(pred_dir.glob("*_hr.png"))
    lr_files = sorted(pred_dir.glob("*_lr.png"))
    
    if not sr_files:
        print(f"No prediction files found in {pred_dir}")
        print("\nSearching for predictions in parent directories...")
        for p in pred_dir.parent.glob("**/predictions"):
            print(f"  Found: {p}")
            files = list(p.glob("*_sr.png"))
            if files:
                print(f"    Contains {len(files)} prediction files")
        return None
    
    print(f"Found {len(sr_files)} predictions")
    print(f"Found {len(hr_files)} ground truth images")
    print(f"Found {len(lr_files)} low-res input images")
    print()
    
    # Load first prediction, ground truth, and LR input
    sr_file = sr_files[0]
    pred = np.array(Image.open(sr_file))
    
    # Load first prediction, ground truth, and LR input
    sr_file = sr_files[0]
    pred = np.array(Image.open(sr_file))
    
    # Get corresponding files
    subject = sr_file.stem.split('_slice')[0]
    slice_idx = sr_file.stem.split('_slice')[1].split('_')[0]
    
    hr_file = pred_dir / f"{subject}_slice{slice_idx}_hr.png"
    lr_file = pred_dir / f"{subject}_slice{slice_idx}_lr.png"
    
    print(f"Analyzing: {sr_file.name}")
    print(f"Shape: {pred.shape}")
    print(f"Data type: {pred.dtype}")
    print(f"Min value: {pred.min()}")
    print(f"Max value: {pred.max()}")
    print(f"Mean value: {pred.mean():.4f}")
    print(f"Std value: {pred.std():.4f}")
    print()
    
    # Load ground truth and LR for comparison
    if hr_file.exists():
        hr_img = np.array(Image.open(hr_file))
        print(f"Ground truth (HR):")
        print(f"  Min: {hr_img.min()}, Max: {hr_img.max()}, Mean: {hr_img.mean():.2f}")
    else:
        hr_img = None
        print("Ground truth file not found!")
    
    if lr_file.exists():
        lr_img = np.array(Image.open(lr_file))
        print(f"Low-res input (LR):")
        print(f"  Min: {lr_img.min()}, Max: {lr_img.max()}, Mean: {lr_img.mean():.2f}")
    else:
        lr_img = None
    
    print()
    print("🔍 Analysis:")
    print(f"  Prediction range: [0, 255] means it was saved as 8-bit PNG")
    print(f"  The normalize=True in save_image rescales to [0,1] then to [0,255] for PNG")
    
    # Check if bright or dark
    if pred.mean() > 127:
        print(f"  ⚠️ Prediction is BRIGHT (mean={pred.mean():.1f}) - might be inverted!")
    else:
        print(f"  ✓ Prediction is DARK (mean={pred.mean():.1f})")
    
    if hr_img is not None:
        if abs(pred.mean() - hr_img.mean()) > 50:
            print(f"  ⚠️ Prediction mean differs from GT by {abs(pred.mean() - hr_img.mean()):.1f}")
            if pred.mean() > 127 and hr_img.mean() < 127:
                print(f"  ❌ INVERTED: Prediction is bright, GT is dark!")
            elif pred.mean() < 127 and hr_img.mean() > 127:
                print(f"  ❌ INVERTED: Prediction is dark, GT is bright!")
    
    return pred, hr_img, lr_img

def visualize_with_different_normalizations(pred, hr_img=None, lr_img=None):
    """Compare prediction with ground truth and show if inversion occurred."""
    if hr_img is None:
        print("Cannot create comparison without ground truth!")
        return
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Row 1: Original saved images
    if lr_img is not None:
        axes[0, 0].imshow(lr_img, cmap='gray', vmin=0, vmax=255)
        axes[0, 0].set_title(f'LR Input (saved)\nMean: {lr_img.mean():.1f}')
    else:
        axes[0, 0].axis('off')
    
    axes[0, 1].imshow(pred, cmap='gray', vmin=0, vmax=255)
    axes[0, 1].set_title(f'Prediction (saved)\nMean: {pred.mean():.1f}')
    
    axes[0, 2].imshow(hr_img, cmap='gray', vmin=0, vmax=255)
    axes[0, 2].set_title(f'Ground Truth (saved)\nMean: {hr_img.mean():.1f}')
    
    # Difference
    diff = pred.astype(float) - hr_img.astype(float)
    im_diff = axes[0, 3].imshow(diff, cmap='RdBu_r', vmin=-255, vmax=255)
    axes[0, 3].set_title(f'Difference (Pred - GT)\nMAE: {np.abs(diff).mean():.1f}')
    plt.colorbar(im_diff, ax=axes[0, 3])
    
    # Row 2: Inverted versions
    if lr_img is not None:
        axes[1, 0].imshow(255 - lr_img, cmap='gray', vmin=0, vmax=255)
        axes[1, 0].set_title(f'LR Inverted\nMean: {(255-lr_img).mean():.1f}')
    else:
        axes[1, 0].axis('off')
    
    pred_inv = 255 - pred
    axes[1, 1].imshow(pred_inv, cmap='gray', vmin=0, vmax=255)
    axes[1, 1].set_title(f'Prediction INVERTED\nMean: {pred_inv.mean():.1f}')
    
    axes[1, 2].imshow(255 - hr_img, cmap='gray', vmin=0, vmax=255)
    axes[1, 2].set_title(f'GT Inverted\nMean: {(255-hr_img).mean():.1f}')
    
    # Difference with inverted prediction
    diff_inv = pred_inv.astype(float) - hr_img.astype(float)
    im_diff_inv = axes[1, 3].imshow(diff_inv, cmap='RdBu_r', vmin=-255, vmax=255)
    axes[1, 3].set_title(f'Difference (Inverted Pred - GT)\nMAE: {np.abs(diff_inv).mean():.1f}')
    plt.colorbar(im_diff_inv, ax=axes[1, 3])
    
    # Add overall comparison
    mae_original = np.abs(diff).mean()
    mae_inverted = np.abs(diff_inv).mean()
    
    fig.suptitle(
        f'Prediction Analysis: {"INVERTED!" if mae_inverted < mae_original else "CORRECT"}\n'
        f'MAE (original): {mae_original:.1f} vs MAE (inverted): {mae_inverted:.1f}',
        fontsize=14, fontweight='bold'
    )
    
    for ax in axes.flat:
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('prediction_inversion_diagnosis.png', dpi=150, bbox_inches='tight')
    print("\n✅ Saved: prediction_inversion_diagnosis.png")
    plt.close()
    
    # Print verdict
    print("\n" + "="*60)
    print("DIAGNOSIS:")
    print("="*60)
    if mae_inverted < mae_original:
        print("❌ PREDICTIONS ARE INVERTED!")
        print(f"   Inverted MAE ({mae_inverted:.1f}) < Original MAE ({mae_original:.1f})")
        print("\n💡 SOLUTION: Need to fix the normalization in _save_predictions()")
    else:
        print("✅ Predictions appear correct")
        print(f"   Original MAE ({mae_original:.1f}) < Inverted MAE ({mae_inverted:.1f})")
    print("="*60)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        pred_dir = sys.argv[1]
    else:
        pred_dir = "/gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/predictions/test"
    
    print("="*60)
    print("Diagnosing Prediction Visualization")
    print("="*60)
    print()
    
    result = analyze_prediction_values(pred_dir)
    
    if result is not None:
        pred, hr_img, lr_img = result
        visualize_with_different_normalizations(pred, hr_img, lr_img)
        print("\n📊 Check the generated comparison image!")
        print("   File: prediction_inversion_diagnosis.png")