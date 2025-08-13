"""Utility functions for model loading and fine-tuning."""

import torch
import logging
from pathlib import Path
from typing import Dict, Any


def load_pretrained_edsr_weights(lightning_module, pretrained_path: str, strict: bool = False):
    """
    Load pre-trained EDSR weights into a SodiumSRLitModule.
    
    Args:
        lightning_module: The Lightning module instance
        pretrained_path: Path to the .pt file containing pre-trained weights
        strict: Whether to strictly enforce that the keys match
    
    Returns:
        The lightning module with loaded weights
    """
    logger = logging.getLogger(__name__)
    
    # Check if file exists
    if not Path(pretrained_path).exists():
        raise FileNotFoundError(f"Pre-trained model file not found: {pretrained_path}")
    
    # Load the checkpoint
    logger.info(f"Loading pre-trained weights from: {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location='cpu')
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            # Lightning checkpoint format
            state_dict = checkpoint['state_dict']
            logger.info("Detected Lightning checkpoint format")
        elif 'model_state_dict' in checkpoint:
            # Standard PyTorch checkpoint format
            state_dict = checkpoint['model_state_dict']
            logger.info("Detected PyTorch checkpoint format")
        else:
            # Assume the entire dict is the state dict
            state_dict = checkpoint
            logger.info("Assuming entire checkpoint is state_dict")
    else:
        # Direct state dict
        state_dict = checkpoint
        logger.info("Direct state_dict format detected")
    
    # Filter out only the network weights (remove 'net.' prefix if present)
    net_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('net.'):
            # Remove 'net.' prefix for Lightning module
            new_key = key[4:]  # Remove 'net.' prefix
            net_state_dict[new_key] = value
        elif not key.startswith(('train_', 'val_', 'test_', 'optimizer', 'lr_scheduler')):
            # Include keys that don't belong to metrics or optimizers
            net_state_dict[key] = value
    
    # Load weights into the network component
    if hasattr(lightning_module, 'net'):
        try:
            missing_keys, unexpected_keys = lightning_module.net.load_state_dict(net_state_dict, strict=strict)
            
            if missing_keys:
                logger.warning(f"Missing keys in pre-trained model: {missing_keys}")
            if unexpected_keys:
                logger.warning(f"Unexpected keys in pre-trained model: {unexpected_keys}")
                
            logger.info("Successfully loaded pre-trained EDSR weights")
            
        except Exception as e:
            logger.error(f"Failed to load pre-trained weights: {e}")
            raise e
    else:
        raise AttributeError("Lightning module does not have 'net' attribute")
    
    return lightning_module


def setup_finetuning_optimizer(lightning_module, base_lr: float = 1e-5, 
                              freeze_early_layers: bool = False, 
                              freeze_layers_count: int = 5):
    """
    Setup optimizer for fine-tuning with optional layer freezing.
    
    Args:
        lightning_module: The Lightning module instance
        base_lr: Base learning rate for fine-tuning
        freeze_early_layers: Whether to freeze early layers
        freeze_layers_count: Number of early layers to freeze
    
    Returns:
        Modified lightning module
    """
    logger = logging.getLogger(__name__)
    
    if freeze_early_layers and hasattr(lightning_module, 'net'):
        # Freeze early layers for transfer learning
        layer_count = 0
        for name, param in lightning_module.net.named_parameters():
            if layer_count < freeze_layers_count:
                param.requires_grad = False
                logger.info(f"Frozen layer: {name}")
            layer_count += 1
            
        logger.info(f"Frozen {min(layer_count, freeze_layers_count)} early layers")
    
    return lightning_module
