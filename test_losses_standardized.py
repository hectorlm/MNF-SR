"""Test that losses work with standardized (z-score) data."""

import torch
from src.utils.losses import SSIMLoss, VGGLoss

def test_ssim_with_standardized_data():
    """Test SSIM loss with standardized data (values outside [0,1])."""
    print("Testing SSIM Loss with standardized data...")
    
    # Create standardized data (mean=0, std=1, values outside [0,1])
    torch.manual_seed(42)
    x = torch.randn(2, 1, 64, 64)  # mean≈0, std≈1
    y = x + 0.1 * torch.randn_like(x)  # slightly perturbed
    
    print(f"  Input range: [{x.min():.3f}, {x.max():.3f}]")
    print(f"  Target range: [{y.min():.3f}, {y.max():.3f}]")
    
    # Create SSIM loss
    ssim_loss = SSIMLoss(n_channels=1, reduction='mean')
    
    # Compute loss - should NOT raise ValueError
    try:
        loss = ssim_loss(x, y)
        print(f"  ✅ SSIM Loss: {loss.item():.4f}")
        print(f"  ✅ SSIM works with standardized data!")
    except ValueError as e:
        print(f"  ❌ SSIM failed: {e}")
        return False
    
    return True


def test_vgg_with_standardized_data():
    """Test VGG loss with standardized data (values outside [0,1])."""
    print("\nTesting VGG Loss with standardized data...")
    
    # Create standardized data (mean=0, std=1, values outside [0,1])
    torch.manual_seed(42)
    x = torch.randn(2, 1, 128, 128)  # mean≈0, std≈1
    y = x + 0.1 * torch.randn_like(x)  # slightly perturbed
    
    print(f"  Input range: [{x.min():.3f}, {x.max():.3f}]")
    print(f"  Target range: [{y.min():.3f}, {y.max():.3f}]")
    
    # Create VGG loss
    vgg_loss = VGGLoss(feature_layers=[1, 6, 11], reduction='mean')
    
    # Compute loss - should work after auto-rescaling
    try:
        loss = vgg_loss(x, y)
        print(f"  ✅ VGG Loss: {loss.item():.4f}")
        print(f"  ✅ VGG works with standardized data!")
    except Exception as e:
        print(f"  ❌ VGG failed: {e}")
        return False
    
    return True


def test_extreme_values():
    """Test with extreme standardized values."""
    print("\nTesting with extreme standardized values...")
    
    # Create data with large range (common in standardized MRI)
    x = torch.randn(2, 1, 64, 64) * 3  # std=3
    y = x + 0.5 * torch.randn_like(x)
    
    print(f"  Input range: [{x.min():.3f}, {x.max():.3f}]")
    print(f"  Target range: [{y.min():.3f}, {y.max():.3f}]")
    
    # Test SSIM
    ssim_loss = SSIMLoss(n_channels=1)
    try:
        loss_ssim = ssim_loss(x, y)
        print(f"  ✅ SSIM Loss: {loss_ssim.item():.4f}")
    except Exception as e:
        print(f"  ❌ SSIM failed: {e}")
        return False
    
    # Test VGG
    vgg_loss = VGGLoss(feature_layers=[1, 6])
    try:
        loss_vgg = vgg_loss(x, y)
        print(f"  ✅ VGG Loss: {loss_vgg.item():.4f}")
    except Exception as e:
        print(f"  ❌ VGG failed: {e}")
        return False
    
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("Testing Loss Functions with Standardized Data")
    print("=" * 60)
    
    all_passed = True
    
    # Test SSIM
    if not test_ssim_with_standardized_data():
        all_passed = False
    
    # Test VGG
    if not test_vgg_with_standardized_data():
        all_passed = False
    
    # Test extreme values
    if not test_extreme_values():
        all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ ALL TESTS PASSED!")
        print("Losses are ready for standardized data!")
    else:
        print("❌ SOME TESTS FAILED")
        print("Check the loss implementations!")
    print("=" * 60)
