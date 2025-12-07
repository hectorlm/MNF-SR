"""
Enhanced augmentation configuration for NaSR datamodule.
This allows fine-grained control over individual augmentation types.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import torch


@dataclass
class AugmentationConfig:
    """Configuration for data augmentation."""
    
    # Global control
    enabled: bool = True
    
    # Geometric augmentations (applied to both input and target)
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    rotation_enabled: bool = True  # If True, randomly chooses 0°, 90°, 180°, 270°
    
    # Intensity augmentations (applied to input only)
    gaussian_noise_enabled: bool = True
    gaussian_noise_prob: float = 0.5
    gaussian_noise_std_range: Tuple[float, float] = (0.0, 0.02)
    
    brightness_enabled: bool = True
    brightness_prob: float = 0.5
    brightness_factor_range: Tuple[float, float] = (0.8, 1.2)
    
    contrast_enabled: bool = True
    contrast_prob: float = 0.5
    contrast_factor_range: Tuple[float, float] = (0.8, 1.2)
    
    @classmethod
    def from_strength(cls, strength: str) -> 'AugmentationConfig':
        """Create config from predefined strength levels.
        
        Args:
            strength: One of 'none', 'light', 'medium', 'heavy'
        """
        if strength == 'none':
            return cls(enabled=False)
        
        elif strength == 'light':
            return cls(
                enabled=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.5,
                rotation_enabled=True,
                gaussian_noise_enabled=False,  # No noise
                brightness_enabled=False,       # No brightness
                contrast_enabled=False,         # No contrast
            )
        
        elif strength == 'medium':
            return cls(
                enabled=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.5,
                rotation_enabled=True,
                gaussian_noise_enabled=True,
                gaussian_noise_prob=0.5,
                gaussian_noise_std_range=(0.0, 0.02),
                brightness_enabled=True,
                brightness_prob=0.5,
                brightness_factor_range=(0.9, 1.1),  # More conservative
                contrast_enabled=True,
                contrast_prob=0.5,
                contrast_factor_range=(0.9, 1.1),    # More conservative
            )
        
        elif strength == 'heavy':
            return cls(
                enabled=True,
                horizontal_flip_prob=0.5,
                vertical_flip_prob=0.5,
                rotation_enabled=True,
                gaussian_noise_enabled=True,
                gaussian_noise_prob=0.7,  # Higher probability
                gaussian_noise_std_range=(0.0, 0.03),  # More noise
                brightness_enabled=True,
                brightness_prob=0.7,
                brightness_factor_range=(0.7, 1.3),  # Wider range
                contrast_enabled=True,
                contrast_prob=0.7,
                contrast_factor_range=(0.7, 1.3),  # Wider range
            )
        
        else:
            raise ValueError(f"Unknown strength: {strength}. Use 'none', 'light', 'medium', or 'heavy'")


def augment_sample_configurable(
    input_img: torch.Tensor, 
    target_img: torch.Tensor,
    config: AugmentationConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply configurable data augmentation.
    
    Args:
        input_img: Input image tensor [C, H, W]
        target_img: Target image tensor [C, H, W]
        config: Augmentation configuration
    
    Returns:
        Augmented input and target tensors
    """
    if not config.enabled:
        return input_img, target_img
    
    # Geometric transformations (applied to both)
    
    # Horizontal flip
    if torch.rand(1) > (1 - config.horizontal_flip_prob):
        input_img = torch.flip(input_img, dims=[2])
        target_img = torch.flip(target_img, dims=[2])
    
    # Vertical flip
    if torch.rand(1) > (1 - config.vertical_flip_prob):
        input_img = torch.flip(input_img, dims=[1])
        target_img = torch.flip(target_img, dims=[1])
    
    # Rotation
    if config.rotation_enabled:
        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            input_img = torch.rot90(input_img, k=k, dims=[1, 2])
            target_img = torch.rot90(target_img, k=k, dims=[1, 2])
    
    # Intensity transformations (input only)
    
    # Gaussian noise
    if config.gaussian_noise_enabled and torch.rand(1) > (1 - config.gaussian_noise_prob):
        noise_std = (config.gaussian_noise_std_range[0] + 
                    torch.rand(1).item() * (config.gaussian_noise_std_range[1] - 
                                           config.gaussian_noise_std_range[0]))
        noise = torch.randn_like(input_img) * noise_std
        input_img = input_img + noise
        input_img = torch.clamp(input_img, 0, 1)
    
    # Brightness
    if config.brightness_enabled and torch.rand(1) > (1 - config.brightness_prob):
        brightness_factor = (config.brightness_factor_range[0] + 
                           torch.rand(1).item() * (config.brightness_factor_range[1] - 
                                                   config.brightness_factor_range[0]))
        input_img = input_img * brightness_factor
        input_img = torch.clamp(input_img, 0, 1)
    
    # Contrast
    if config.contrast_enabled and torch.rand(1) > (1 - config.contrast_prob):
        contrast_factor = (config.contrast_factor_range[0] + 
                          torch.rand(1).item() * (config.contrast_factor_range[1] - 
                                                  config.contrast_factor_range[0]))
        for c in range(input_img.shape[0]):
            mean_val = input_img[c].mean()
            input_img[c] = (input_img[c] - mean_val) * contrast_factor + mean_val
        input_img = torch.clamp(input_img, 0, 1)
    
    return input_img, target_img


# Example usage configurations

# Configuration 1: Geometric only (for testing if intensity augmentation helps)
GEOMETRIC_ONLY = AugmentationConfig(
    enabled=True,
    horizontal_flip_prob=0.5,
    vertical_flip_prob=0.5,
    rotation_enabled=True,
    gaussian_noise_enabled=False,
    brightness_enabled=False,
    contrast_enabled=False,
)

# Configuration 2: Aggressive augmentation for very small datasets
AGGRESSIVE = AugmentationConfig(
    enabled=True,
    horizontal_flip_prob=0.7,
    vertical_flip_prob=0.7,
    rotation_enabled=True,
    gaussian_noise_enabled=True,
    gaussian_noise_prob=0.8,
    gaussian_noise_std_range=(0.0, 0.03),
    brightness_enabled=True,
    brightness_prob=0.8,
    brightness_factor_range=(0.7, 1.3),
    contrast_enabled=True,
    contrast_prob=0.8,
    contrast_factor_range=(0.7, 1.3),
)

# Configuration 3: Conservative augmentation (when model is already performing well)
CONSERVATIVE = AugmentationConfig(
    enabled=True,
    horizontal_flip_prob=0.3,
    vertical_flip_prob=0.3,
    rotation_enabled=True,
    gaussian_noise_enabled=True,
    gaussian_noise_prob=0.3,
    gaussian_noise_std_range=(0.0, 0.01),
    brightness_enabled=True,
    brightness_prob=0.3,
    brightness_factor_range=(0.95, 1.05),
    contrast_enabled=True,
    contrast_prob=0.3,
    contrast_factor_range=(0.95, 1.05),
)

# Configuration 4: Testing mode (minimal augmentation for debugging)
MINIMAL = AugmentationConfig(
    enabled=True,
    horizontal_flip_prob=0.5,
    vertical_flip_prob=0.0,
    rotation_enabled=False,
    gaussian_noise_enabled=False,
    brightness_enabled=False,
    contrast_enabled=False,
)


if __name__ == "__main__":
    # Test different configurations
    print("Testing Augmentation Configurations\n")
    
    # Create dummy data
    input_tensor = torch.rand(4, 160, 160)
    target_tensor = torch.rand(1, 160, 160)
    
    configs = {
        'None': AugmentationConfig.from_strength('none'),
        'Light': AugmentationConfig.from_strength('light'),
        'Medium': AugmentationConfig.from_strength('medium'),
        'Heavy': AugmentationConfig.from_strength('heavy'),
        'Geometric Only': GEOMETRIC_ONLY,
        'Aggressive': AGGRESSIVE,
        'Conservative': CONSERVATIVE,
        'Minimal': MINIMAL,
    }
    
    for name, config in configs.items():
        print(f"{name}:")
        print(f"  Enabled: {config.enabled}")
        print(f"  H-Flip: {config.horizontal_flip_prob:.1%}")
        print(f"  V-Flip: {config.vertical_flip_prob:.1%}")
        print(f"  Rotation: {config.rotation_enabled}")
        print(f"  Noise: {config.gaussian_noise_enabled}")
        print(f"  Brightness: {config.brightness_enabled}")
        print(f"  Contrast: {config.contrast_enabled}")
        
        # Apply augmentation
        aug_input, aug_target = augment_sample_configurable(
            input_tensor.clone(), target_tensor.clone(), config
        )
        
        # Check if augmentation was applied
        is_same = torch.allclose(aug_input, input_tensor)
        print(f"  Result: {'No change' if is_same else 'Augmented'}")
        print()
