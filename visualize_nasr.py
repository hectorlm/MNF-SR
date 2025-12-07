"""
Visualize NaSR dataset samples.

This script creates visualizations of the multi-channel input data and targets.

Usage:
    python visualize_nasr.py --num_samples 5 --output_dir visualizations/
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.data.nasr_datamodule import NaSRDataModule


def visualize_samples(dm, num_samples=5, output_dir='visualizations', split='train'):
    """Visualize samples from the dataset.
    
    Args:
        dm: NaSRDataModule instance
        num_samples: Number of samples to visualize
        output_dir: Directory to save visualizations
        split: Which split to visualize ('train', 'val', or 'test')
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get dataset
    if split == 'train':
        dataset = dm.data_train
    elif split == 'val':
        dataset = dm.data_val
    elif split == 'test':
        dataset = dm.data_test
    else:
        raise ValueError(f"Invalid split: {split}")
    
    # Channel names (in correct order: rNa_lr, PD, T1, T2)
    channel_names = ['rNa_lr', 'PD', 'T1', 'T2', 'rNa_hr (Target)']
    
    # Visualize samples
    for i in range(min(num_samples, len(dataset))):
        inputs, target, metadata = dataset[i]  # Unpack tuple: (input, target, metadata)
        # inputs: [4, 160, 160]
        # target: [1, 160, 160]
        # metadata: dict
        
        # Create figure with 5 subplots (4 inputs + 1 target)
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        
        # Plot input channels
        for c in range(4):
            im = axes[c].imshow(inputs[c], cmap='gray', vmin=0, vmax=1)
            axes[c].set_title(f"{channel_names[c]}\n(Input Channel {c+1})", fontsize=12)
            axes[c].axis('off')
            plt.colorbar(im, ax=axes[c], fraction=0.046, pad=0.04)
        
        # Plot target
        im = axes[4].imshow(target[0], cmap='hot', vmin=0, vmax=1)
        axes[4].set_title(f"{channel_names[4]}\n(Ground Truth)", fontsize=12)
        axes[4].axis('off')
        plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)
        
        # Add metadata as suptitle
        subject = metadata['subject']
        slice_idx = metadata['slice']
        fig.suptitle(f'{split.upper()} Sample {i}: {subject}, Slice {slice_idx}', 
                    fontsize=14, fontweight='bold')
        
        # Save figure
        output_path = os.path.join(output_dir, f'{split}_sample_{i:03d}_{subject}_slice{slice_idx:02d}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {output_path}")


def visualize_batch_comparison(dm, output_dir='visualizations'):
    """Visualize a batch from each split side by side."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get one sample from each split (unpack tuples)
    train_inputs, train_target, train_metadata = dm.data_train[0]
    val_inputs, val_target, val_metadata = dm.data_val[0]
    test_inputs, test_target, test_metadata = dm.data_test[0]
    
    samples = [
        (train_inputs, train_target, train_metadata, 'Train', 'viridis'),
        (val_inputs, val_target, val_metadata, 'Val', 'plasma'),
        (test_inputs, test_target, test_metadata, 'Test', 'inferno')
    ]
    
    # Create figure
    fig, axes = plt.subplots(3, 5, figsize=(20, 12))
    channel_names = ['rNa_lr', 'PD', 'T1', 'T2', 'rNa_hr']
    
    for row, (inputs, target, metadata, split_name, cmap) in enumerate(samples):
        
        # Plot input channels
        for c in range(4):
            im = axes[row, c].imshow(inputs[c], cmap='gray', vmin=0, vmax=1)
            if row == 0:
                axes[row, c].set_title(channel_names[c], fontsize=12, fontweight='bold')
            axes[row, c].set_ylabel(f'{split_name}\n{metadata["subject"]}', 
                                   fontsize=10, fontweight='bold')
            axes[row, c].axis('off')
        
        # Plot target
        im = axes[row, 4].imshow(target[0], cmap='hot', vmin=0, vmax=1)
        if row == 0:
            axes[row, 4].set_title(channel_names[4], fontsize=12, fontweight='bold')
        axes[row, 4].axis('off')
    
    plt.suptitle('NaSR Dataset: Sample from Each Split', fontsize=16, fontweight='bold')
    output_path = os.path.join(output_dir, 'split_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")


def visualize_augmentation(dm, num_augmentations=9, output_dir='visualizations'):
    """Visualize the same sample with different augmentations."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get the same sample multiple times (with augmentation)
    # Each call returns a tuple (input, target, metadata)
    samples = [dm.data_train[0] for _ in range(num_augmentations)]
    
    # Create figure with grid
    rows = 3
    cols = 3
    fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
    
    for i, (inputs, target, metadata) in enumerate(samples):
        row = i // cols
        col = i % cols
        
        # Show the rNa_lr input channel (index 0) for visualization
        im = axes[row, col].imshow(inputs[0], cmap='gray', vmin=0, vmax=1)
        axes[row, col].set_title(f'Augmentation {i+1}', fontsize=10)
        axes[row, col].axis('off')
    
    plt.suptitle('Same Sample with Different Random Augmentations\n(Showing rNa_lr channel - Channel 0)', 
                fontsize=14, fontweight='bold')
    output_path = os.path.join(output_dir, 'augmentation_variations.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")


def plot_channel_histograms(dm, output_dir='visualizations'):
    """Plot histograms of pixel intensities for each channel."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Collect data from training set
    train_loader = dm.train_dataloader()
    batch = next(iter(train_loader))
    
    # Unpack batch tuple: (inputs, targets, metadata_list)
    inputs, target, metadata_list = batch
    # inputs: [B, 4, 160, 160]
    # target: [B, 1, 160, 160]
    
    channel_names = ['rNa_lr', 'PD', 'T1', 'T2', 'rNa_hr (Target)']
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    # Plot histograms for each input channel
    for c in range(4):
        data = inputs[:, c].flatten().numpy()
        axes[c].hist(data, bins=50, alpha=0.7, color=f'C{c}')
        axes[c].set_title(f'{channel_names[c]}', fontsize=12)
        axes[c].set_xlabel('Intensity')
        axes[c].set_ylabel('Frequency')
        axes[c].grid(True, alpha=0.3)
        axes[c].set_xlim([0, 1])
    
    # Plot histogram for target
    data = target.flatten().numpy()
    axes[4].hist(data, bins=50, alpha=0.7, color='red')
    axes[4].set_title(f'{channel_names[4]}', fontsize=12)
    axes[4].set_xlabel('Intensity')
    axes[4].set_ylabel('Frequency')
    axes[4].grid(True, alpha=0.3)
    axes[4].set_xlim([0, 1])
    
    plt.suptitle('Intensity Distribution of Each Channel (Training Batch)', 
                fontsize=14, fontweight='bold')
    output_path = os.path.join(output_dir, 'channel_histograms.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize NaSR dataset')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples to visualize per split')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='Output directory for visualizations')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for dataloader')
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'],
                       choices=['train', 'val', 'test'],
                       help='Which splits to visualize')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("NaSR Dataset Visualization")
    print("=" * 80)
    
    # Initialize datamodule
    print("\nInitializing datamodule...")
    dm = NaSRDataModule(
        batch_size=args.batch_size,
        num_workers=0,  # Use 0 for visualization
        augment_train=True,
    )
    
    dm.setup()
    
    print(f"\nDataset loaded:")
    print(f"  Train: {len(dm.data_train)} samples")
    print(f"  Val: {len(dm.data_val)} samples")
    print(f"  Test: {len(dm.data_test)} samples")
    
    # Create visualizations
    print(f"\nCreating visualizations in '{args.output_dir}/'...")
    
    # 1. Visualize individual samples from each split
    for split in args.splits:
        print(f"\nVisualizing {split} samples...")
        visualize_samples(dm, num_samples=args.num_samples, 
                        output_dir=args.output_dir, split=split)
    
    # 2. Visualize batch comparison
    print("\nCreating split comparison...")
    visualize_batch_comparison(dm, output_dir=args.output_dir)
    
    # 3. Visualize augmentation
    if 'train' in args.splits:
        print("\nCreating augmentation visualization...")
        visualize_augmentation(dm, output_dir=args.output_dir)
    
    # 4. Plot channel histograms
    print("\nCreating channel histograms...")
    plot_channel_histograms(dm, output_dir=args.output_dir)
    
    print("\n" + "=" * 80)
    print(f"✓ All visualizations saved to '{args.output_dir}/'")
    print("=" * 80)


if __name__ == "__main__":
    main()
