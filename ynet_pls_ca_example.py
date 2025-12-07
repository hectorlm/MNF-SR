"""
Integration Example: Using CrossAttentiveYNet in a Training Pipeline

This script demonstrates how to integrate the CrossAttentiveYNet model
into a complete training pipeline with PyTorch Lightning.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from typing import Optional
from src.models.components.ynet_pls_ca import CrossAttentiveYNet, PLSLoss


class MultiContrastDataset(Dataset):
    """
    Example dataset class for multi-contrast medical imaging.
    
    Expected to load:
    - y_lr: Low-resolution target image (1 channel)
    - x_hr: High-resolution guide images (3 channels)
    - y_hr_gt: Ground-truth high-resolution target (1 channel)
    """
    
    def __init__(self, data_dir: str, split: str = 'train'):
        """
        Args:
            data_dir: Path to dataset directory
            split: 'train', 'val', or 'test'
        """
        self.data_dir = data_dir
        self.split = split
        # TODO: Load your dataset metadata here
        self.samples = []  # List of (y_lr_path, x_hr_path, y_hr_gt_path) tuples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        # TODO: Load and preprocess your data
        # For now, return dummy tensors
        y_lr = torch.randn(1, 128, 128)        # (1, H, W)
        x_hr = torch.randn(3, 256, 256)        # (3, H, W)
        y_hr_gt = torch.randn(1, 256, 256)     # (1, H, W)
        
        return y_lr, x_hr, y_hr_gt


class CrossAttentiveYNetModule(pl.LightningModule):
    """
    PyTorch Lightning module for training CrossAttentiveYNet.
    
    Handles:
    - Model initialization
    - Forward pass
    - Loss computation
    - Optimization
    - Validation and testing
    """
    
    def __init__(
        self,
        # Model architecture
        chans: int = 32,
        num_pool_layers: int = 2,
        drop_prob: float = 0.1,
        embed_dim: int = 64,
        num_heads: int = 4,
        # Loss function
        lambda_recon: float = 1.0,
        lambda_pls: float = 0.1,
        lambda_perceptual: float = 0.01,
        # Training
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Model
        self.model = CrossAttentiveYNet(
            chans=chans,
            num_pool_layers=num_pool_layers,
            drop_prob=drop_prob,
            num_input_channels_lr=1,
            num_input_channels_hr=3,
            embed_dim=embed_dim,
            num_heads=num_heads,
        )
        
        # Loss function
        self.loss_fn = PLSLoss(
            lambda_recon=lambda_recon,
            lambda_pls=lambda_pls,
            lambda_perceptual=lambda_perceptual,
            use_cosine_similarity=True,
        )
        
        # Metrics
        self.train_loss_history = []
        self.val_loss_history = []
    
    def forward(self, y_lr: torch.Tensor, x_hr: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for image generation.
        
        Args:
            y_lr: Low-resolution target image (B, 1, H, W)
            x_hr: High-resolution guide images (B, 3, H, W)
            
        Returns:
            y_hat_hr: Predicted high-resolution target (B, 1, H, W)
        """
        return self.model(y_lr, x_hr)
    
    def training_step(self, batch, batch_idx):
        """Training step."""
        y_lr, x_hr, y_hr_gt = batch
        
        # Forward pass with latent features
        y_hat_hr, z_x, _ = self.model.forward_with_latent(y_lr, x_hr)
        _, _, z_y_gt = self.model.forward_with_latent(y_lr, x_hr, y_hr_gt)
        
        # Compute loss
        total_loss, loss_dict = self.loss_fn(
            y_hat=y_hat_hr,
            y_gt=y_hr_gt,
            z_x=z_x,
            z_y_gt=z_y_gt,
            use_pls=True,
            use_perceptual=True,
        )
        
        # Log losses
        self.log('train_loss_total', total_loss, prog_bar=True)
        self.log('train_loss_recon', loss_dict['recon'])
        self.log('train_loss_pls', loss_dict['pls'])
        self.log('train_loss_perceptual', loss_dict['perceptual'])
        
        self.train_loss_history.append(total_loss.item())
        
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step."""
        y_lr, x_hr, y_hr_gt = batch
        
        # Forward pass
        y_hat_hr = self.model(y_lr, x_hr)
        
        # Compute reconstruction loss only (simpler for validation)
        val_loss = nn.L1Loss()(y_hat_hr, y_hr_gt)
        
        self.log('val_loss', val_loss, prog_bar=True)
        self.val_loss_history.append(val_loss.item())
        
        return val_loss
    
    def test_step(self, batch, batch_idx):
        """Test step."""
        y_lr, x_hr, y_hr_gt = batch
        
        # Forward pass
        y_hat_hr = self.model(y_lr, x_hr)
        
        # Compute test loss
        test_loss = nn.L1Loss()(y_hat_hr, y_hr_gt)
        
        self.log('test_loss', test_loss)
        
        return test_loss
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=100,  # Adjust based on your num_epochs
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
            }
        }


def main():
    """Example training script."""
    
    # Hyperparameters
    BATCH_SIZE = 8
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-4
    NUM_WORKERS = 4
    
    # Data loading
    train_dataset = MultiContrastDataset(data_dir='path/to/data', split='train')
    val_dataset = MultiContrastDataset(data_dir='path/to/data', split='val')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    
    # Model
    model = CrossAttentiveYNetModule(
        chans=32,
        num_pool_layers=2,
        drop_prob=0.1,
        embed_dim=64,
        num_heads=4,
        lambda_recon=1.0,
        lambda_pls=0.1,
        lambda_perceptual=0.01,
        learning_rate=LEARNING_RATE,
    )
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=NUM_EPOCHS,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1 if torch.cuda.is_available() else None,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )
    
    # Train
    trainer.fit(model, train_loader, val_loader)
    
    # Test
    test_dataset = MultiContrastDataset(data_dir='path/to/data', split='test')
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    trainer.test(model, test_loader)


if __name__ == '__main__':
    main()
