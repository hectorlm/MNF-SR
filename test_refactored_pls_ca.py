#!/usr/bin/env python3
"""Quick test to verify refactored CrossAttentiveYNet and PLS losses work together."""

import torch
import sys

# Test imports
try:
    from src.models.components.ynet_pls_ca import CrossAttentiveYNet
    from src.utils.losses import CrossAttentivePLSLoss, PLSLatentLoss, ReconstructionLoss, PerceptualLoss
    print("✓ All imports successful")
except ImportError as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)

# Test 1: Model instantiation and forward pass
try:
    model = CrossAttentiveYNet(
        in_channels=4,
        out_channels=1,
        chans=64,
        num_pool_layers=2,
        embed_dim=128,
        num_heads=4,
        drop_prob=0.1
    )
    print("✓ CrossAttentiveYNet instantiated")
except Exception as e:
    print(f"✗ Failed to instantiate model: {e}")
    sys.exit(1)

# Test 2: Model forward passes
try:
    batch_size, in_ch, h, w = 2, 4, 64, 64
    y_lr = torch.randn(batch_size, in_ch, h, w)
    x_hr = torch.randn(batch_size, in_ch, h, w)
    y_hr_gt = torch.randn(batch_size, in_ch, h, w)
    
    # Inference mode
    y_hat = model(y_lr, x_hr)
    assert y_hat.shape == (batch_size, 1, h, w), f"Expected shape (2, 1, 64, 64), got {y_hat.shape}"
    print(f"✓ Inference forward pass: {y_hat.shape}")
    
    # Training mode with latent features
    y_hat_train, z_x, z_y_gt = model.forward_with_latent(y_lr, x_hr, y_hr_gt)
    assert y_hat_train.shape == (batch_size, 1, h, w), f"Expected y_hat shape (2, 1, 64, 64), got {y_hat_train.shape}"
    assert z_x.shape[0] == batch_size, f"Expected z_x batch size {batch_size}, got {z_x.shape[0]}"
    assert z_y_gt.shape[0] == batch_size, f"Expected z_y_gt batch size {batch_size}, got {z_y_gt.shape[0]}"
    print(f"✓ Training forward pass: y_hat={y_hat_train.shape}, z_x={z_x.shape}, z_y_gt={z_y_gt.shape}")
except Exception as e:
    print(f"✗ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Individual loss components
try:
    recon_loss = ReconstructionLoss(reduction='mean')
    y_pred = torch.randn(2, 1, 64, 64, requires_grad=True)
    y_true = torch.randn(2, 1, 64, 64)
    loss = recon_loss(y_pred, y_true)
    assert loss.requires_grad, "Reconstruction loss should require grad"
    print(f"✓ ReconstructionLoss works: {loss.item():.6f}")
except Exception as e:
    print(f"✗ ReconstructionLoss failed: {e}")
    sys.exit(1)

# Test 4: PLS Latent Loss
try:
    pls_loss = PLSLatentLoss(use_cosine_similarity=True, reduction='mean')
    z_x = torch.randn(2, 128, 8, 8, requires_grad=True)
    z_y_gt = torch.randn(2, 128, 8, 8)
    loss = pls_loss(z_x, z_y_gt)
    assert loss.requires_grad, "PLS loss should require grad"
    print(f"✓ PLSLatentLoss works: {loss.item():.6f}")
except Exception as e:
    print(f"✗ PLSLatentLoss failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Perceptual Loss
try:
    perc_loss = PerceptualLoss(feature_layers=[25], reduction='mean')
    y_pred = torch.randn(2, 1, 64, 64, requires_grad=True)
    y_true = torch.randn(2, 1, 64, 64)
    loss = perc_loss(y_pred, y_true)
    assert loss.requires_grad, "Perceptual loss should require grad"
    print(f"✓ PerceptualLoss works: {loss.item():.6f}")
except Exception as e:
    print(f"✗ PerceptualLoss failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Composite Loss
try:
    composite_loss = CrossAttentivePLSLoss(
        lambda_recon=1.0,
        lambda_pls=0.1,
        lambda_perceptual=0.01,
        use_pls_cosine=True,
        perceptual_layers=[25],
        reduction='mean'
    )
    
    y_pred = torch.randn(2, 1, 64, 64, requires_grad=True)
    y_true = torch.randn(2, 1, 64, 64)
    z_x = torch.randn(2, 128, 8, 8)
    z_y_gt = torch.randn(2, 128, 8, 8)
    
    loss, loss_dict = composite_loss(y_pred, y_true, z_x, z_y_gt, use_pls=True, use_perceptual=True)
    
    assert loss.requires_grad, "Composite loss should require grad"
    assert 'recon' in loss_dict, "loss_dict should contain 'recon'"
    assert 'pls' in loss_dict, "loss_dict should contain 'pls'"
    assert 'perceptual' in loss_dict, "loss_dict should contain 'perceptual'"
    assert 'total' in loss_dict, "loss_dict should contain 'total'"
    
    print(f"✓ CrossAttentivePLSLoss works:")
    print(f"  - Total Loss: {loss.item():.6f}")
    print(f"  - Recon Loss: {loss_dict['recon']:.6f}")
    print(f"  - PLS Loss: {loss_dict['pls']:.6f}")
    print(f"  - Perceptual Loss: {loss_dict['perceptual']:.6f}")
    
except Exception as e:
    print(f"✗ CrossAttentivePLSLoss failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: End-to-end training step (backward pass)
try:
    model = CrossAttentiveYNet(in_channels=4, out_channels=1, chans=64, num_pool_layers=2)
    composite_loss = CrossAttentivePLSLoss(lambda_recon=1.0, lambda_pls=0.1, lambda_perceptual=0.01)
    
    y_lr = torch.randn(2, 4, 64, 64)
    x_hr = torch.randn(2, 4, 64, 64)
    y_hr_gt = torch.randn(2, 4, 64, 64)
    y_target = torch.randn(2, 1, 64, 64)
    
    y_hat, z_x, z_y_gt = model.forward_with_latent(y_lr, x_hr, y_hr_gt)
    total_loss, loss_dict = composite_loss(y_hat, y_target, z_x, z_y_gt)
    
    total_loss.backward()
    
    # Check that gradients were computed
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            print(f"✓ End-to-end training: gradients computed")
            break
    else:
        raise RuntimeError("No gradients computed")
        
except Exception as e:
    print(f"✗ End-to-end training failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✅ All tests passed!")
