#!/usr/bin/env python
"""
Test a trained model checkpoint on the test set (Subj1).

Usage:
    python test_trained_model.py --ckpt_path <path_to_checkpoint>
    
Example:
    python test_trained_model.py --ckpt_path /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt
"""

import os
import argparse
from pathlib import Path
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# PyTorch Lightning and Hydra imports
from lightning import Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf

# Local imports
from src.models.sodiumsr_module import SodiumSRLitModule
from src.data.nasr_datamodule import NaSRDataModule


def compute_metrics(pred, target):
    """Compute PSNR and SSIM metrics."""
    # PSNR
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        psnr = float('inf')
    else:
        # Since we're using standardized data, we need to compute PSNR on the original scale
        # For now, we'll compute it on the standardized values
        max_val = max(pred.max().item(), target.max().item())
        min_val = min(pred.min().item(), target.min().item())
        data_range = max_val - min_val
        psnr = 20 * torch.log10(torch.tensor(data_range)) - 10 * torch.log10(mse)
    
    # SSIM (using torch_ssim if available, otherwise skip)
    try:
        from pytorch_msssim import ssim
        ssim_val = ssim(pred.unsqueeze(0), target.unsqueeze(0), data_range=data_range, size_average=True)
        return psnr.item(), ssim_val.item()
    except ImportError:
        return psnr.item(), None


def test_model(ckpt_path, output_dir=None, save_predictions=True):
    """
    Test a trained model checkpoint.
    
    Args:
        ckpt_path: Path to the checkpoint file
        output_dir: Directory to save results (default: same as checkpoint dir)
        save_predictions: Whether to save prediction images
    """
    ckpt_path = Path(ckpt_path)
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    print(f"Testing checkpoint: {ckpt_path}")
    
    # Set output directory
    if output_dir is None:
        output_dir = ckpt_path.parent.parent / "test_results"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Results will be saved to: {output_dir}")
    
    # Load the checkpoint to get the hyperparameters
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    
    # Create the datamodule with test set (Subj1)
    print("\nInitializing data module...")
    datamodule = NaSRDataModule(
        data_dir="~/labspace/MNF_SR_hydra/data/NaSR/raw",
        cache_dir="~/labspace/MNF_SR_hydra/data/NaSR/cache",
        suffix="_masked_norm",
        batch_size=32,
        num_workers=4,
        pin_memory=True,
        val_subjects=["Subj2", "Subj3"],  # These become val set, rest are train
        augment_train=False,  # No augmentation for testing
        seed=42,
        filter_empty_slices=True,
        empty_slice_threshold=0.01,
        min_mean_intensity=0.05,
        normalization_method="standardize"
    )
    
    datamodule.setup(stage="test")
    test_dataloader = datamodule.test_dataloader()
    
    print(f"Test set size: {len(datamodule.test_dataset)} slices")
    
    # Load the model
    print("\nLoading model...")
    model = SodiumSRLitModule.load_from_checkpoint(ckpt_path)
    model.eval()
    
    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")
    
    # Test the model
    print("\nRunning inference on test set...")
    all_psnr = []
    all_ssim = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_dataloader, desc="Testing")):
            # Unpack batch
            inputs, targets, metadata_list = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Forward pass
            predictions = model(inputs)
            
            # Compute metrics for each sample in batch
            for i in range(inputs.size(0)):
                pred = predictions[i]
                target = targets[i]
                
                psnr, ssim_val = compute_metrics(pred, target)
                all_psnr.append(psnr)
                if ssim_val is not None:
                    all_ssim.append(ssim_val)
                
                # Save prediction images
                if save_predictions:
                    metadata = metadata_list[i]
                    subject = metadata.get('subject', 'unknown')
                    slice_idx = metadata.get('slice', i)
                    
                    # Save as numpy arrays (standardized values)
                    save_prefix = output_dir / f"{subject}_slice{slice_idx:03d}"
                    np.save(f"{save_prefix}_pred.npy", pred.cpu().numpy())
                    np.save(f"{save_prefix}_target.npy", target.cpu().numpy())
                    np.save(f"{save_prefix}_input.npy", inputs[i].cpu().numpy())
                    
                    # Also save visualization (normalized to [0, 1] for viewing)
                    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
                    
                    # LR input (channel 0)
                    lr_img = inputs[i, 0].cpu().numpy()
                    lr_img = (lr_img - lr_img.min()) / (lr_img.max() - lr_img.min() + 1e-8)
                    axes[0].imshow(lr_img, cmap='gray')
                    axes[0].set_title('LR Input (rNa_lr)')
                    axes[0].axis('off')
                    
                    # One of the HR anatomical images (e.g., PD - channel 1)
                    pd_img = inputs[i, 1].cpu().numpy()
                    pd_img = (pd_img - pd_img.min()) / (pd_img.max() - pd_img.min() + 1e-8)
                    axes[1].imshow(pd_img, cmap='gray')
                    axes[1].set_title('HR Anatomical (PD)')
                    axes[1].axis('off')
                    
                    # Prediction
                    pred_img = pred[0].cpu().numpy()
                    pred_img = (pred_img - pred_img.min()) / (pred_img.max() - pred_img.min() + 1e-8)
                    axes[2].imshow(pred_img, cmap='gray')
                    axes[2].set_title(f'Prediction\nPSNR: {psnr:.2f}')
                    axes[2].axis('off')
                    
                    # Target
                    target_img = target[0].cpu().numpy()
                    target_img = (target_img - target_img.min()) / (target_img.max() - target_img.min() + 1e-8)
                    axes[3].imshow(target_img, cmap='gray')
                    axes[3].set_title('Ground Truth')
                    axes[3].axis('off')
                    
                    plt.tight_layout()
                    plt.savefig(f"{save_prefix}_comparison.png", dpi=150, bbox_inches='tight')
                    plt.close()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    print(f"Number of test slices: {len(all_psnr)}")
    print(f"Average PSNR: {np.mean(all_psnr):.4f} ± {np.std(all_psnr):.4f} dB")
    if all_ssim:
        print(f"Average SSIM: {np.mean(all_ssim):.4f} ± {np.std(all_ssim):.4f}")
    print("="*60)
    
    # Save results to file
    results_file = output_dir / "test_metrics.txt"
    with open(results_file, 'w') as f:
        f.write(f"Checkpoint: {ckpt_path}\n")
        f.write(f"Number of test slices: {len(all_psnr)}\n")
        f.write(f"Average PSNR: {np.mean(all_psnr):.4f} ± {np.std(all_psnr):.4f} dB\n")
        if all_ssim:
            f.write(f"Average SSIM: {np.mean(all_ssim):.4f} ± {np.std(all_ssim):.4f}\n")
        f.write("\nPer-slice results:\n")
        for i, psnr in enumerate(all_psnr):
            if all_ssim:
                f.write(f"Slice {i}: PSNR={psnr:.4f} dB, SSIM={all_ssim[i]:.4f}\n")
            else:
                f.write(f"Slice {i}: PSNR={psnr:.4f} dB\n")
    
    print(f"\nResults saved to: {results_file}")
    print(f"Predictions saved to: {output_dir}")
    
    return np.mean(all_psnr), np.mean(all_ssim) if all_ssim else None


def main():
    parser = argparse.ArgumentParser(description="Test a trained model checkpoint")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to the checkpoint file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save results (default: checkpoint_dir/../test_results)"
    )
    parser.add_argument(
        "--no_save_predictions",
        action="store_true",
        help="Don't save individual prediction images"
    )
    
    args = parser.parse_args()
    
    test_model(
        ckpt_path=args.ckpt_path,
        output_dir=args.output_dir,
        save_predictions=not args.no_save_predictions
    )


if __name__ == "__main__":
    main()
