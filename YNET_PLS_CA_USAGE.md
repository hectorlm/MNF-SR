# Cross-Attentive Y-Net with PLS Loss - Usage Guide

## Overview

The **CrossAttentiveYNet** is a dual-encoder, single-decoder architecture designed for multi-contrast medical image-to-image translation. It fuses a low-resolution target image with high-resolution guide images using intelligent cross-attention mechanisms and trains with a composite loss function that includes Partial Least Squares (PLS)-inspired latent space alignment.

### Key Innovations

1. **Cross-Attention Fusion**: Instead of simple concatenation, uses multi-head cross-attention to intelligently select relevant information from the guide images (X_HR) based on the target image (Y_LR).

2. **PLS-Inspired Latent Loss**: Forces the encoder streams to discover a shared latent representation by minimizing the distance between bottleneck features from Encoder_X and Encoder_Y_GT.

3. **Multi-Term Loss Function**: Combines:
   - **L_Recon**: L1 reconstruction loss for pixel accuracy
   - **L_PLS**: Cosine similarity or MSE loss for latent space alignment
   - **L_Perceptual**: VGG-based perceptual loss to combat blurriness

---

## Architecture Components

### 1. CrossAttentionModule

**Purpose**: Fuses two feature streams using multi-head cross-attention.

**Key Features**:
- Generates Query (Q) from low-resolution encoder features (f_Y)
- Generates Key (K) and Value (V) from high-resolution encoder features (f_X)
- Computes scaled dot-product attention: $\text{Attention}(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$
- Handles spatial dimension mismatches via bilinear interpolation

**Parameters**:
```python
embed_dim: int = 64       # Embedding dimension for Q, K, V projections
num_heads: int = 4        # Number of attention heads
```

### 2. Encoder

**Purpose**: Shared encoder architecture for encoding image streams.

**Used For**:
- Encoder_Y: Encodes low-resolution target (Y_LR) with 1 input channel
- Encoder_X: Encodes high-resolution guides (X_HR) with 3+ input channels
- Encoder_Y_GT: Training-only encoder for ground truth (used only for PLS loss)

**Key Features**:
- Standard U-Net contracting path with ConvBlocks and average pooling
- Returns both skip connection features and bottleneck features
- Configurable depth and channel count

**Parameters**:
```python
in_channels: int = 1      # Input channels (1 for Y_LR, 3+ for X_HR)
chans: int = 32           # Base number of channels
num_pool_layers: int = 2  # Number of downsampling levels
drop_prob: float = 0.0    # Dropout probability
```

### 3. Decoder

**Purpose**: U-Net style decoder with cross-attention fusion at each level.

**Key Features**:
- Processes bottleneck features from both encoders
- At each upsampling level:
  1. Applies cross-attention between Y and X skip features
  2. Upsamples previous decoder features
  3. Concatenates upsampled features with attended skip connections
  4. Applies convolutional blocks for feature refinement
- Uses cross-attention instead of simple concatenation for more intelligent fusion

**Parameters**:
```python
chans: int = 32           # Base number of channels
num_pool_layers: int = 2  # Number of upsampling levels
embed_dim: int = 64       # Embedding dimension for cross-attention
num_heads: int = 4        # Number of attention heads
drop_prob: float = 0.0    # Dropout probability
```

### 4. CrossAttentiveYNet

**Purpose**: Main model combining all three encoders and single decoder.

**Forward Pass**:
```
y_lr (1 channel)    ──→ Encoder_Y ──→ (y_skip_features, z_Y)
                                          ↓
x_hr (3+ channels)  ──→ Encoder_X ──→ (x_skip_features, z_X) ──→ Decoder ──→ y_hat_HR
                                                                      ↑
y_hr_gt (1 channel) ──→ Encoder_Y_GT → z_Y_GT (training only)
```

**Key Methods**:
```python
forward(y_lr, x_hr) -> y_hat_hr
    # Generate high-resolution target image

forward_with_latent(y_lr, x_hr, y_hr_gt=None) -> (y_hat_hr, z_x, z_y_gt)
    # Forward pass that also returns latent features for PLS loss computation
```

### 5. PLSLoss

**Purpose**: Composite loss function combining three loss terms.

**Loss Terms**:

1. **L_Recon**: L1 reconstruction loss
   ```
   L_Recon = MAE(y_hat_HR, y_HR_GT)
   ```
   Ensures pixel-wise accuracy between prediction and ground truth.

2. **L_PLS**: Latent space correlation loss
   ```
   L_PLS = 1.0 - CosineSimilarity(z_X, z_Y_GT)  # Option 1: Cosine similarity
   L_PLS = MSE(z_X, z_Y_GT)                      # Option 2: L2 distance
   ```
   Forces Encoder_X and Encoder_Y_GT to map to similar latent representations.

3. **L_Perceptual**: VGG-based perceptual loss
   ```
   L_Perceptual = MAE(VGG(y_hat_HR), VGG(y_HR_GT))
   ```
   Ensures perceptual similarity in high-level feature space.

**Total Loss**:
```
L_total = λ₁·L_Recon + λ₂·L_PLS + λ₃·L_Perceptual
```

**Parameters**:
```python
lambda_recon: float = 1.0           # Weight for reconstruction loss
lambda_pls: float = 0.1             # Weight for PLS latent loss
lambda_perceptual: float = 0.01     # Weight for perceptual loss
use_cosine_similarity: bool = True  # Use cosine similarity for PLS (vs MSE)
perceptual_layer: str = 'relu5_4'   # VGG layer for perceptual features
```

---

## Usage Examples

### 1. Basic Model Instantiation

```python
from src.models.components.ynet_pls_ca import CrossAttentiveYNet, PLSLoss
import torch

# Initialize model
model = CrossAttentiveYNet(
    chans=32,
    num_pool_layers=2,
    drop_prob=0.1,
    num_input_channels_lr=1,    # Y_LR: 1 channel
    num_input_channels_hr=3,    # X_HR: 3 channels (T1, T2, PD)
    embed_dim=64,
    num_heads=4,
)

# Move to device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Example inputs
batch_size = 4
y_lr = torch.randn(batch_size, 1, 128, 128).to(device)   # Low-res target
x_hr = torch.randn(batch_size, 3, 256, 256).to(device)   # High-res guides

# Forward pass for image generation
y_hat_hr = model(y_lr, x_hr)  # Output: (4, 1, 256, 256)
print(f"Output shape: {y_hat_hr.shape}")
```

### 2. Training with Loss

```python
# Initialize loss function
loss_fn = PLSLoss(
    lambda_recon=1.0,
    lambda_pls=0.1,
    lambda_perceptual=0.01,
    use_cosine_similarity=True,
)

# Ground truth
y_hr_gt = torch.randn(batch_size, 1, 256, 256).to(device)

# Forward pass with latent features
y_hat_hr, z_x, z_y_gt_init = model.forward_with_latent(y_lr, x_hr)

# Encode ground truth for PLS loss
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

print(f"Total Loss: {total_loss:.4f}")
print(f"  - Reconstruction Loss: {loss_dict['recon']:.4f}")
print(f"  - PLS Loss: {loss_dict['pls']:.4f}")
print(f"  - Perceptual Loss: {loss_dict['perceptual']:.4f}")
```

### 3. Full Training Loop

```python
import torch.optim as optim

# Initialize components
model = CrossAttentiveYNet(chans=32, num_pool_layers=2)
model.to(device)

loss_fn = PLSLoss(lambda_recon=1.0, lambda_pls=0.1, lambda_perceptual=0.01)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training loop
num_epochs = 100
for epoch in range(num_epochs):
    total_loss_epoch = 0.0
    
    for batch_idx, (y_lr_batch, x_hr_batch, y_hr_gt_batch) in enumerate(train_loader):
        y_lr_batch = y_lr_batch.to(device)
        x_hr_batch = x_hr_batch.to(device)
        y_hr_gt_batch = y_hr_gt_batch.to(device)
        
        # Forward pass with latent features
        y_hat_hr, z_x, _ = model.forward_with_latent(y_lr_batch, x_hr_batch)
        _, _, z_y_gt = model.forward_with_latent(y_lr_batch, x_hr_batch, y_hr_gt_batch)
        
        # Compute loss
        loss, loss_dict = loss_fn(
            y_hat=y_hat_hr,
            y_gt=y_hr_gt_batch,
            z_x=z_x,
            z_y_gt=z_y_gt,
            use_pls=True,
            use_perceptual=True,
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss_epoch += loss.item()
    
    avg_loss = total_loss_epoch / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.4f}")
```

### 4. Inference (Without PLS Loss)

```python
model.eval()

with torch.no_grad():
    # For inference, we only need the forward pass
    y_hat_hr = model(y_lr, x_hr)
    
    # The model outputs are in [0, 1] range (sigmoid applied)
    print(f"Output range: [{y_hat_hr.min():.4f}, {y_hat_hr.max():.4f}]")
```

### 5. Evaluation with Metrics

```python
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio

# Initialize metrics
ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)

# Evaluate on validation set
model.eval()
total_ssim = 0.0
total_psnr = 0.0
num_batches = 0

with torch.no_grad():
    for y_lr_batch, x_hr_batch, y_hr_gt_batch in val_loader:
        y_lr_batch = y_lr_batch.to(device)
        x_hr_batch = x_hr_batch.to(device)
        y_hr_gt_batch = y_hr_gt_batch.to(device)
        
        # Generate predictions
        y_hat_hr = model(y_lr_batch, x_hr_batch)
        
        # Compute metrics
        ssim = ssim_fn(y_hat_hr, y_hr_gt_batch)
        psnr = psnr_fn(y_hat_hr, y_hr_gt_batch)
        
        total_ssim += ssim.item()
        total_psnr += psnr.item()
        num_batches += 1

avg_ssim = total_ssim / num_batches
avg_psnr = total_psnr / num_batches
print(f"Validation - SSIM: {avg_ssim:.4f}, PSNR: {avg_psnr:.4f}")
```

---

## Hyperparameter Tuning

### Model Architecture Hyperparameters

| Parameter | Default | Range | Notes |
|-----------|---------|-------|-------|
| `chans` | 32 | 16-64 | Base channel count; higher = larger model |
| `num_pool_layers` | 2 | 1-4 | Depth of encoder/decoder; 2-3 recommended |
| `drop_prob` | 0.0 | 0.0-0.5 | Dropout rate for regularization |
| `embed_dim` | 64 | 32-128 | Attention embedding dimension |
| `num_heads` | 4 | 1-8 | Attention heads; must divide embed_dim |

### Loss Function Hyperparameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `lambda_recon` | 1.0 | Weight for pixel accuracy |
| `lambda_pls` | 0.1 | Weight for latent alignment; tune for balance |
| `lambda_perceptual` | 0.01 | Weight for perceptual quality |
| `use_cosine_similarity` | True | Cosine similarity typically better than MSE |
| `perceptual_layer` | 'relu5_4' | Deeper layers capture more semantic info |

### Training Hyperparameters

```python
# Recommended settings
learning_rate = 1e-4
batch_size = 8
num_epochs = 100-200
weight_decay = 1e-5
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

# Learning rate scheduling (optional)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
```

---

## Loss Balancing Guidelines

The three loss terms have different scales and importance levels. Here are tuning strategies:

### Strategy 1: Conservative Approach (Stable Training)
```python
lambda_recon = 1.0        # Pixel accuracy is primary objective
lambda_pls = 0.05         # Gentle latent alignment
lambda_perceptual = 0.005 # Minimal perceptual regularization
```

### Strategy 2: Balanced Approach (Recommended)
```python
lambda_recon = 1.0        # Standard pixel accuracy
lambda_pls = 0.1          # Moderate latent alignment
lambda_perceptual = 0.01  # Moderate perceptual loss
```

### Strategy 3: Aggressive Perceptual Focus (Less Blurry)
```python
lambda_recon = 1.0        # Standard pixel accuracy
lambda_pls = 0.1          # Moderate latent alignment
lambda_perceptual = 0.05  # Strong perceptual constraint
```

---

## Common Issues and Solutions

### Issue 1: High PLS Loss Despite Training
**Cause**: Encoder bottlenecks have different distributions/scales.
**Solution**: 
- Try MSE instead of cosine similarity: `use_cosine_similarity=False`
- Reduce `lambda_pls` to allow model to focus on reconstruction
- Check that input shapes match expectations

### Issue 2: Output Images Are Blurry
**Cause**: Insufficient perceptual loss weight or weak attention fusion.
**Solution**:
- Increase `lambda_perceptual` (try 0.02-0.05)
- Verify cross-attention modules are working (check attention weight distributions)
- Ensure `num_heads` is appropriate for `embed_dim`

### Issue 3: Memory Issues During Training
**Cause**: VGG network for perceptual loss requires significant memory.
**Solution**:
- Set `use_perceptual=False` during initial training
- Add perceptual loss later in training
- Reduce `embed_dim` or `num_heads`
- Use gradient accumulation

### Issue 4: Diverging Loss
**Cause**: Learning rate too high or loss weight imbalance.
**Solution**:
- Reduce learning rate (try 1e-5 or 5e-5)
- Reduce `lambda_pls` and `lambda_perceptual`
- Gradient clipping: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`

---

## Performance Tips

1. **Spatial Resolution Mismatch**: The model handles different input/output resolutions via bilinear interpolation. For best performance, keep x_hr and output at similar scales.

2. **Channel Naming Convention**:
   - Y_LR: [T1ρ or target contrast] (1 channel)
   - X_HR: [PD, T1, T2] or [T1, T2, PDW] (3 channels)

3. **Normalization**: Ensure input images are normalized to [0, 1] or [-1, 1] range before passing to model.

4. **Cross-Attention Effectiveness**: Cross-attention works best when X_HR contains complementary information to Y_LR. Verify input guide images are informative.

5. **Batch Size**: Use batch_size ≥ 4 for stable training. VGG features in perceptual loss benefit from larger batches.

---

## References

The architecture combines:
- **Y-Net Architecture**: Dual-encoder single-decoder structure
- **Cross-Attention Mechanism**: Multi-head attention for feature fusion
- **PLS Inspiration**: Latent space alignment mimics Partial Least Squares regression
- **Perceptual Loss**: VGG-based feature matching for quality enhancement

For questions or issues, refer to the source code documentation in `ynet_pls_ca.py`.
