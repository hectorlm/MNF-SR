"""
Quick Start Guide - CrossAttentiveYNet

Copy-paste examples for common use cases.
"""

# ============================================================================
# EXAMPLE 1: Simple Model Creation and Forward Pass
# ============================================================================

import torch
from src.models.components.ynet_pls_ca import CrossAttentiveYNet

# Initialize model
model = CrossAttentiveYNet(
    chans=32,
    num_pool_layers=2,
    drop_prob=0.1,
    num_input_channels_lr=1,
    num_input_channels_hr=3,
    embed_dim=64,
    num_heads=4,
)

# Create dummy inputs
batch_size = 4
y_lr = torch.randn(batch_size, 1, 128, 128)   # Low-res target: 128×128
x_hr = torch.randn(batch_size, 3, 256, 256)   # High-res guides: 256×256

# Forward pass
output = model(y_lr, x_hr)
print(f"Input shapes: y_lr={y_lr.shape}, x_hr={x_hr.shape}")
print(f"Output shape: {output.shape}")  # Should be (4, 1, 256, 256)


# ============================================================================
# EXAMPLE 2: Training with Loss Function
# ============================================================================

from src.models.components.ynet_pls_ca import PLSLoss
import torch.optim as optim

# Setup
model = CrossAttentiveYNet(chans=32, num_pool_layers=2)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

loss_fn = PLSLoss(
    lambda_recon=1.0,
    lambda_pls=0.1,
    lambda_perceptual=0.01,
    use_cosine_similarity=True,
)

optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

# Dummy data
y_lr = torch.randn(4, 1, 128, 128, device=device)
x_hr = torch.randn(4, 3, 256, 256, device=device)
y_hr_gt = torch.randn(4, 1, 256, 256, device=device)

# Forward pass with latent features for PLS loss
y_hat_hr, z_x, _ = model.forward_with_latent(y_lr, x_hr)
_, _, z_y_gt = model.forward_with_latent(y_lr, x_hr, y_hr_gt)

# Compute loss
total_loss, loss_dict = loss_fn(
    y_hat=y_hat_hr,
    y_gt=y_hr_gt,
    z_x=z_x,
    z_y_gt=z_y_gt,
    use_pls=True,
    use_perceptual=True,
)

# Backward pass
optimizer.zero_grad()
total_loss.backward()
optimizer.step()

print(f"Loss breakdown:")
print(f"  Total: {loss_dict['total']:.6f}")
print(f"  Reconstruction: {loss_dict['recon']:.6f}")
print(f"  PLS: {loss_dict['pls']:.6f}")
print(f"  Perceptual: {loss_dict['perceptual']:.6f}")


# ============================================================================
# EXAMPLE 3: Training Loop with Early Stopping
# ============================================================================

def train_epoch(model, train_loader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0.0
    
    for batch_idx, (y_lr, x_hr, y_hr_gt) in enumerate(train_loader):
        y_lr = y_lr.to(device)
        x_hr = x_hr.to(device)
        y_hr_gt = y_hr_gt.to(device)
        
        # Forward with latent features
        y_hat_hr, z_x, _ = model.forward_with_latent(y_lr, x_hr)
        _, _, z_y_gt = model.forward_with_latent(y_lr, x_hr, y_hr_gt)
        
        # Compute loss
        loss, _ = loss_fn(
            y_hat=y_hat_hr,
            y_gt=y_hr_gt,
            z_x=z_x,
            z_y_gt=z_y_gt,
            use_pls=True,
            use_perceptual=True,
        )
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}: Loss = {loss.item():.6f}")
    
    return total_loss / len(train_loader)


def validate(model, val_loader, device):
    model.eval()
    total_mae = 0.0
    
    with torch.no_grad():
        for y_lr, x_hr, y_hr_gt in val_loader:
            y_lr = y_lr.to(device)
            x_hr = x_hr.to(device)
            y_hr_gt = y_hr_gt.to(device)
            
            # Forward pass (no latent features needed)
            y_hat_hr = model(y_lr, x_hr)
            
            # Validation metric: MAE
            mae = torch.abs(y_hat_hr - y_hr_gt).mean()
            total_mae += mae.item()
    
    return total_mae / len(val_loader)


# Example usage:
# for epoch in range(100):
#     train_loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
#     val_loss = validate(model, val_loader, device)
#     print(f"Epoch {epoch+1}: Train Loss = {train_loss:.6f}, Val MAE = {val_loss:.6f}")
#     scheduler.step()


# ============================================================================
# EXAMPLE 4: Inference Mode (No PLS Loss)
# ============================================================================

def inference(model, y_lr, x_hr, device):
    """Generate high-resolution image from low-res target and high-res guides."""
    model.eval()
    
    with torch.no_grad():
        y_lr = y_lr.to(device)
        x_hr = x_hr.to(device)
        
        # Forward pass
        y_hat_hr = model(y_lr, x_hr)
        
        # Ensure output is in valid range
        y_hat_hr = torch.clamp(y_hat_hr, 0, 1)
    
    return y_hat_hr


# ============================================================================
# EXAMPLE 5: Using Only Reconstruction Loss (Without Perceptual)
# ============================================================================

# Useful for faster training or when GPU memory is limited
loss_fn_fast = PLSLoss(
    lambda_recon=1.0,
    lambda_pls=0.1,
    lambda_perceptual=0.0,  # Disable perceptual loss
    use_cosine_similarity=True,
)

# Training step with fast loss
y_hat_hr, z_x, _ = model.forward_with_latent(y_lr, x_hr)
_, _, z_y_gt = model.forward_with_latent(y_lr, x_hr, y_hr_gt)

total_loss, loss_dict = loss_fn_fast(
    y_hat=y_hat_hr,
    y_gt=y_hr_gt,
    z_x=z_x,
    z_y_gt=z_y_gt,
    use_pls=True,
    use_perceptual=False,  # Skip perceptual computation
)


# ============================================================================
# EXAMPLE 6: Using MSE for PLS Loss Instead of Cosine Similarity
# ============================================================================

loss_fn_mse_pls = PLSLoss(
    lambda_recon=1.0,
    lambda_pls=0.1,
    lambda_perceptual=0.01,
    use_cosine_similarity=False,  # Use MSE instead
)


# ============================================================================
# EXAMPLE 7: Model Checkpoint Saving and Loading
# ============================================================================

import os

def save_checkpoint(model, optimizer, epoch, checkpoint_dir='checkpoints'):
    """Save model and optimizer state."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch:03d}.pt')
    
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path)
    
    print(f"Checkpoint saved: {checkpoint_path}")
    return checkpoint_path


def load_checkpoint(model, optimizer, checkpoint_path, device):
    """Load model and optimizer state."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    
    print(f"Checkpoint loaded from epoch {epoch}")
    return model, optimizer, epoch


# Usage:
# save_checkpoint(model, optimizer, epoch=10)
# model, optimizer, start_epoch = load_checkpoint(model, optimizer, 'checkpoints/model_epoch_010.pt', device)


# ============================================================================
# EXAMPLE 8: Multi-GPU Training with DataParallel
# ============================================================================

if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs for training")
    model = torch.nn.DataParallel(model)
    model = model.to(device)


# ============================================================================
# EXAMPLE 9: Learning Rate Scheduling
# ============================================================================

import torch.optim.lr_scheduler as lr_scheduler

# Cosine annealing (recommended)
scheduler = lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=100,  # Number of epochs
    eta_min=1e-6,
)

# Alternative: Exponential decay
# scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=0.95)

# Alternative: Step-based
# scheduler = lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

# Usage in training loop:
# for epoch in range(num_epochs):
#     train_loss = train_epoch(...)
#     val_loss = validate(...)
#     scheduler.step()  # Update learning rate after each epoch


# ============================================================================
# EXAMPLE 10: Analyzing Model Architecture
# ============================================================================

def count_parameters(model):
    """Count total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def analyze_model(model):
    """Print model summary and parameter count."""
    print(f"\nModel Summary:")
    print(f"{'='*60}")
    print(f"Total Parameters: {count_parameters(model):,}")
    
    # Parameters per component
    encoder_y_params = sum(p.numel() for p in model.encoder_y.parameters() if p.requires_grad)
    encoder_x_params = sum(p.numel() for p in model.encoder_x.parameters() if p.requires_grad)
    encoder_y_gt_params = sum(p.numel() for p in model.encoder_y_gt.parameters() if p.requires_grad)
    decoder_params = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
    
    print(f"\nComponent Breakdown:")
    print(f"  Encoder_Y:     {encoder_y_params:,} parameters")
    print(f"  Encoder_X:     {encoder_x_params:,} parameters")
    print(f"  Encoder_Y_GT:  {encoder_y_gt_params:,} parameters")
    print(f"  Decoder:       {decoder_params:,} parameters")
    print(f"{'='*60}\n")


# Usage:
# analyze_model(model)


# ============================================================================
# EXAMPLE 11: Mixed Precision Training (for faster training)
# ============================================================================

from torch.cuda.amp import autocast, GradScaler

model = CrossAttentiveYNet(chans=32, num_pool_layers=2)
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scaler = GradScaler()

# In training loop:
# with autocast():
#     y_hat_hr, z_x, _ = model.forward_with_latent(y_lr, x_hr)
#     _, _, z_y_gt = model.forward_with_latent(y_lr, x_hr, y_hr_gt)
#     loss, _ = loss_fn(y_hat=y_hat_hr, y_gt=y_hr_gt, z_x=z_x, z_y_gt=z_y_gt)
#
# scaler.scale(loss).backward()
# scaler.unscale_(optimizer)
# torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# scaler.step(optimizer)
# scaler.update()


# ============================================================================
# EXAMPLE 12: Adversarial Training (Optional Enhancement)
# ============================================================================

# For additional sharpness, you can add adversarial loss with a discriminator:
# 1. Train discriminator on real/fake high-res images
# 2. Add discriminator loss to generator loss
# This requires defining a discriminator network (not included in base implementation)


print("Quick start examples completed successfully!")
