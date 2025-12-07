#!/usr/bin/env python3
"""
Quick Reference: Using Refactored CrossAttentiveYNet with PLS Losses

This demonstrates the new decoupled architecture for production use.
"""

# ============================================================================
# OPTION 1: Direct Instantiation (No YAML)
# ============================================================================

import torch
from src.models.components.ynet_pls_ca import CrossAttentiveYNet
from src.utils.losses import CrossAttentivePLSLoss

# Create model
model = CrossAttentiveYNet(
    in_channels=4,
    out_channels=1,
    chans=128,
    num_pool_layers=3,
    embed_dim=256,
    num_heads=4,
    drop_prob=0.1
)

# Create loss function
loss_fn = CrossAttentivePLSLoss(
    lambda_recon=1.0,
    lambda_pls=0.1,
    lambda_perceptual=0.01,
    use_pls_cosine=True,
    perceptual_layers=[25],
)

# Training loop
batch = {
    'y_lr': torch.randn(32, 4, 64, 64),    # Low-res target
    'x_hr': torch.randn(32, 4, 64, 64),    # High-res guide
    'y_hr_gt': torch.randn(32, 4, 64, 64), # Ground truth
    'y_target': torch.randn(32, 1, 64, 64) # Target image
}

# Forward pass with latent features (for training)
y_hat, z_x, z_y_gt = model.forward_with_latent(
    batch['y_lr'], 
    batch['x_hr'], 
    batch['y_hr_gt']
)

# Compute loss
total_loss, loss_dict = loss_fn(
    y_hat, 
    batch['y_target'],
    z_x, 
    z_y_gt,
    use_pls=True,
    use_perceptual=True
)

# Backward pass
total_loss.backward()
print(f"Total Loss: {loss_dict['total']:.6f}")
print(f"  - Recon: {loss_dict['recon']:.6f}")
print(f"  - PLS: {loss_dict['pls']:.6f}")
print(f"  - Perceptual: {loss_dict['perceptual']:.6f}")


# ============================================================================
# OPTION 2: Hydra Configuration (Recommended for Experiments)
# ============================================================================

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import os

config_dir = os.path.join(os.getcwd(), "configs")

# Load configuration
with initialize_config_dir(version_base=None, config_dir=config_dir):
    cfg = compose(config_name="train", overrides=["experiment=ynet_pls_ca"])

# Instantiate model and loss from config
model = instantiate(cfg.model.net)
loss_fn = instantiate(cfg.loss)

# Use as normal
y_hat, z_x, z_y_gt = model.forward_with_latent(
    batch['y_lr'], 
    batch['x_hr'], 
    batch['y_hr_gt']
)
total_loss, loss_dict = loss_fn(y_hat, batch['y_target'], z_x, z_y_gt)


# ============================================================================
# OPTION 3: Inference Mode (No Ground Truth Needed)
# ============================================================================

# Inference: simpler forward pass without latent features
y_hat_inference = model(batch['y_lr'], batch['x_hr'])

# Can still compute reconstruction and perceptual losses
with torch.no_grad():
    loss_inference, _ = loss_fn(
        y_hat_inference,
        batch['y_target'],
        z_x=None,  # Not needed
        z_y_gt=None,
        use_pls=False,  # Skip PLS loss
        use_perceptual=True
    )


# ============================================================================
# OPTION 4: Individual Loss Components (Testing/Debugging)
# ============================================================================

from src.utils.losses import (
    ReconstructionLoss, 
    PLSLatentLoss, 
    PerceptualLoss
)

# Test individual losses
recon_loss = ReconstructionLoss()
l = recon_loss(y_hat, batch['y_target'])
print(f"Recon Loss Only: {l:.6f}")

pls_loss = PLSLatentLoss(use_cosine_similarity=True)
l = pls_loss(z_x, z_y_gt)
print(f"PLS Loss Only: {l:.6f}")

perc_loss = PerceptualLoss(feature_layers=[25])
l = perc_loss(y_hat, batch['y_target'])
print(f"Perceptual Loss Only: {l:.6f}")


# ============================================================================
# OPTION 5: Custom Loss Combination
# ============================================================================

# Create custom composite loss with different weights
from src.utils.losses import CrossAttentivePLSLoss

# Experiment with different weightings
loss_fns = {
    'reconstruction_only': CrossAttentivePLSLoss(
        lambda_recon=1.0,
        lambda_pls=0.0,
        lambda_perceptual=0.0
    ),
    'pls_focused': CrossAttentivePLSLoss(
        lambda_recon=0.5,
        lambda_pls=1.0,
        lambda_perceptual=0.1
    ),
    'perceptual_focused': CrossAttentivePLSLoss(
        lambda_recon=0.5,
        lambda_pls=0.05,
        lambda_perceptual=1.0
    ),
}

for name, loss_fn in loss_fns.items():
    loss, loss_dict = loss_fn(y_hat, batch['y_target'], z_x, z_y_gt)
    print(f"{name}: {loss.item():.6f}")


# ============================================================================
# KEY DIFFERENCES FROM ORIGINAL
# ============================================================================

# Before (Embedded Loss):
# from src.models.components.ynet_pls_ca import CrossAttentiveYNet, PLSLoss
# loss_fn = PLSLoss()  # Tightly coupled

# After (Decoupled Loss):
# from src.models.components.ynet_pls_ca import CrossAttentiveYNet
# from src.utils.losses import CrossAttentivePLSLoss
# loss_fn = CrossAttentivePLSLoss()  # Independent, reusable

print("\n✅ Refactored architecture is fully functional!")
