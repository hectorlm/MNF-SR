from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F  # Add this line
import torchvision.transforms
import numpy as np
import h5py
import torchvision.utils as vutils
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric, MeanAbsoluteError
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

# Import your custom MS-SSIM
from src.utils.losses import ssim, ms_ssim, gaussian_kernel


class SodiumSRLitModule(LightningModule):
    """Lightning module for Sodium Super Resolution.

    A `LightningModule` implements 8 key methods:

    ```python
    def __init__(self):
    # Define initialization code here.

    def setup(self, stage):
    # Things to setup before each stage, 'fit', 'validate', 'test', 'predict'.
    # This hook is called on every process when using DDP.

    def training_step(self, batch, batch_idx):
    # The complete training step.

    def validation_step(self, batch, batch_idx):
    # The complete validation step.

    def test_step(self, batch, batch_idx):
    # The complete test step.

    def predict_step(self, batch, batch_idx):
    # The complete predict step.

    def configure_optimizers(self):
    # Define and configure optimizers and LR schedulers.
    ```

    Docs:
        https://lightning.ai/docs/pytorch/latest/common/lightning_module.html
    """

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        loss_functions: Dict[str, torch.nn.Module],
        loss_weights: Dict[str, float],
        predictions_dir: str = None,
        pretrained_weights_path: str = None,
    ) -> None:
        """Initialize a `SodiumSRLitModule`.

        :param net: The model to train.
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
        :param compile: Whether to compile the model.
        :param loss_functions: Dictionary of loss functions {name: loss_function}.
        :param loss_weights: Dictionary of weights for each loss function {name: weight}.
        :param predictions_dir: Directory to save test predictions.
        :param pretrained_weights_path: Path to pre-trained model weights (.pt file).
        """
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        self.net = net

        # Load pre-trained weights if provided
        if pretrained_weights_path is not None:
            self._load_pretrained_weights(pretrained_weights_path)

        # loss functions and weights validation
        if set(loss_functions.keys()) != set(loss_weights.keys()):
            raise ValueError("loss_functions and loss_weights must have the same keys")
        
        if not loss_functions:
            raise ValueError("At least one loss function must be provided")
        
        self.loss_functions = loss_functions
        self.loss_weights = loss_weights
        self.loss_names = list(loss_functions.keys())

        # metric objects for calculating and averaging losses across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        
        # Create individual loss metrics for each named loss function
        self.train_individual_losses = torch.nn.ModuleDict({
            name: MeanMetric() for name in self.loss_names
        })
        self.val_individual_losses = torch.nn.ModuleDict({
            name: MeanMetric() for name in self.loss_names
        })
        self.test_individual_losses = torch.nn.ModuleDict({
            name: MeanMetric() for name in self.loss_names
        })

        # Initialize test metrics (only for test phase)
        self.test_psnr = None
        self.test_ssim = None
        self.test_mae = None
        self.test_ms_ssim = None

        # for tracking best so far validation loss
        self.val_loss_best = MaxMetric()

    def _load_pretrained_weights(self, pretrained_path: str):
        """Load pre-trained weights into the network."""
        import logging
        from pathlib import Path
        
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
        
        # Adapt weights for channel compatibility (RGB -> Grayscale)
        net_state_dict = self._adapt_channel_weights(net_state_dict)
        
        # Load weights into the network component
        try:
            missing_keys, unexpected_keys = self.net.load_state_dict(net_state_dict, strict=False)
            
            if missing_keys:
                logger.warning(f"Missing keys in pre-trained model: {missing_keys}")
            if unexpected_keys:
                logger.warning(f"Unexpected keys in pre-trained model: {unexpected_keys}")
                
            logger.info("Successfully loaded pre-trained EDSR weights")
            
        except Exception as e:
            logger.error(f"Failed to load pre-trained weights: {e}")
            raise e

    def _adapt_channel_weights(self, state_dict):
        """Adapt RGB pre-trained weights to work with grayscale input/output."""
        import logging
        logger = logging.getLogger(__name__)
        
        adapted_dict = {}
        
        for key, weight in state_dict.items():
            if key == 'head.0.weight':
                # Head layer: RGB input -> Grayscale input
                if weight.shape[1] == 3 and self.net.in_channels == 1:
                    # Convert RGB weights to grayscale by averaging across input channels
                    adapted_weight = weight.mean(dim=1, keepdim=True)
                    logger.info(f"Adapted {key} from {weight.shape} to {adapted_weight.shape}")
                    adapted_dict[key] = adapted_weight
                else:
                    adapted_dict[key] = weight
                    
            elif key == 'tail.1.weight':
                # Output layer: RGB output -> Grayscale output  
                if weight.shape[0] == 3 and self.net.out_channels == 1:
                    # Take only the first channel for grayscale output
                    adapted_weight = weight[0:1, :, :, :]
                    logger.info(f"Adapted {key} from {weight.shape} to {adapted_weight.shape}")
                    adapted_dict[key] = adapted_weight
                else:
                    adapted_dict[key] = weight
                    
            elif key == 'tail.1.bias':
                # Output bias: RGB output -> Grayscale output
                if weight.shape[0] == 3 and self.net.out_channels == 1:
                    # Take only the first channel bias
                    adapted_weight = weight[0:1]
                    logger.info(f"Adapted {key} from {weight.shape} to {adapted_weight.shape}")
                    adapted_dict[key] = adapted_weight
                else:
                    adapted_dict[key] = weight
            else:
                # Keep all other weights unchanged
                adapted_dict[key] = weight
                
        return adapted_dict

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through the model `self.net`.

        :param x: A tensor of low-resolution images.
        :return: A tensor of super-resolved images.
        """
        return self.net(x)

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()
        for loss_metric in self.val_individual_losses.values():
            loss_metric.reset()
        self.val_loss_best.reset()

    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, list], training: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Perform a single model step on a batch of data.

        :param batch: A batch of data containing (x, y, filenames).
        :param training: Whether this is a training step.

        :return: A tuple containing (in order):
            - Total weighted loss
            - Dictionary of individual loss values {name: loss_value}
            - Predictions
        """
        x, y, filenames = batch
        y_hat = self.forward(x)
        
        # Calculate individual losses
        individual_losses = {}
        
        for name, loss_fn in self.loss_functions.items():
            if 'accuracy' in name.lower() or 'acc' in name.lower():
                # Accuracy-type losses: prediction vs ground truth
                loss_value = loss_fn(y_hat, y)
            else:
                # Data consistency-type losses: downscaled prediction vs input
                downscale = torchvision.transforms.Resize(list(x.size())[-2:], antialias=True)
                if training or x.shape[-1] == y.shape[-1]:
                    loss_value = loss_fn(downscale(y_hat), x[:, 0:1])
                else:
                    # For validation, handle potential size mismatches
                    if x.shape[-1] != y.shape[-1]:
                        loss_value = loss_fn(downscale(y_hat), x[:, 0:1])
                    else:
                        loss_value = loss_fn(y_hat, x[:, 0:1])
            
            individual_losses[name] = loss_value
        
        # Calculate weighted total loss
        total_loss = sum(
            self.loss_weights[name] * loss_value 
            for name, loss_value in individual_losses.items()
        )
        
        return total_loss, individual_losses, y_hat

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, list], batch_idx: int
    ) -> torch.Tensor:
        """Perform a single training step on a batch of data from the training set.

        :param batch: A batch of data containing (x, y, filenames).
        :param batch_idx: The index of the current batch.
        :return: A tensor of losses between model predictions and targets.
        """
        total_loss, individual_losses, y_hat = self.model_step(batch, training=True)

        # update and log metrics
        self.train_loss(total_loss)
        for name, loss_value in individual_losses.items():
            self.train_individual_losses[name](loss_value)
        
        # Log learning rate
        current_lr = self.optimizers().param_groups[0]['lr']
        self.log('lr/learningrate', current_lr)
        
        # Log total loss
        self.log("train/total_loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        
        # Log individual losses
        for name in self.loss_names:
            self.log(f"train/{name}", self.train_individual_losses[name], on_step=False, on_epoch=True)
            # Also log the current step value for monitoring
            self.log(f"train/{name}_step", individual_losses[name], on_step=True, on_epoch=False)

        # return loss or backpropagation will fail
        return total_loss

    def on_train_epoch_end(self) -> None:
        """Lightning hook that is called when a training epoch ends."""
        pass

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor, list], batch_idx: int) -> None:
        """Perform a single validation step on a batch of data from the validation set.

        :param batch: A batch of data containing (x, y, filenames).
        :param batch_idx: The index of the current batch.
        """
        total_loss, individual_losses, y_hat = self.model_step(batch, training=False)

        # update and log metrics
        self.val_loss(total_loss)
        for name, loss_value in individual_losses.items():
            self.val_individual_losses[name](loss_value)
        
        # Log total loss
        self.log("val/total_loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        
        # Log individual losses
        for name in self.loss_names:
            self.log(f"val/{name}", self.val_individual_losses[name], on_step=False, on_epoch=True)
            # Also log the current step value for monitoring
            self.log(f"val/{name}_step", individual_losses[name], on_step=True, on_epoch=False)
        
        # Log validation images (first 8 batches)
        if batch_idx < 8:
            self._log_validation_images(batch, y_hat, batch_idx)

    def _log_validation_images(self, batch, y_hat, batch_idx):
        """Log validation images to tensorboard."""
        if batch_idx == 0:  # Only log first batch
            x, y, _ = batch
            
            # Get the first sample from the batch
            x_sample = x[0]  # Shape: [C, H, W]
            y_sample = y[0]  # Shape: [C, H, W]  
            y_hat_sample = y_hat[0]  # Shape: [C, H, W]
            
            # Remove channel dimension for visualization (if single channel)
            if x_sample.shape[0] == 1:
                x_img = x_sample.squeeze(0)  # Shape: [H, W]
            else:
                # For multi-channel, use first channel for visualization
                x_img = x_sample[0]  # Shape: [H, W]
                
            y_img = y_sample.squeeze(0) if y_sample.shape[0] == 1 else y_sample[0]
            y_hat_img = y_hat_sample.squeeze(0) if y_hat_sample.shape[0] == 1 else y_hat_sample[0]
            
            try:
                # For different sized inputs/outputs, upscale input to match target size
                if x_img.shape != y_img.shape:
                    x_upscaled = F.interpolate(
                        x_img.unsqueeze(0).unsqueeze(0),  # [H, W] -> [1, 1, H, W]
                        size=y_img.shape,
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0).squeeze(0)  # [1, 1, H, W] -> [H, W]
                    
                    x_vis = vutils.make_grid(
                        x_upscaled.unsqueeze(0).to('cpu'),
                        normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1
                    )
                else:
                    x_vis = vutils.make_grid(
                        x_img.unsqueeze(0).to('cpu'),
                        normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1
                    )
                    
            except Exception as e:
                print(f"Error processing input image: {e}")
                x_vis = vutils.make_grid(
                    x_img.unsqueeze(0).to('cpu'),
                    normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1
                )
            
            y_vis = vutils.make_grid(
                y_img.unsqueeze(0).to('cpu'),
                normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1
            )
            
            y_hat_vis = vutils.make_grid(
                y_hat_img.unsqueeze(0).to('cpu'),
                normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1
            )
            
            # Log to tensorboard
            self.logger.experiment.add_image('Input', x_vis, self.current_epoch)
            self.logger.experiment.add_image('Target', y_vis, self.current_epoch)
            self.logger.experiment.add_image('Prediction', y_hat_vis, self.current_epoch)

    def on_validation_epoch_end(self) -> None:
        """Lightning hook that is called when a validation epoch ends."""
        loss = self.val_loss.compute()  # get current val loss
        self.val_loss_best(-loss)  # update best so far val loss (note: MaxMetric, so we negate)
        # log `val_loss_best` as a value through `.compute()` method, instead of as a metric object
        # otherwise metric would be reset by lightning after each epoch
        self.log("val/loss_best", -self.val_loss_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor, list], batch_idx: int) -> None:
        """Perform a single test step on a batch of data from the test set.

        :param batch: A batch of data containing (x, y, filenames).
        :param batch_idx: The index of the current batch.
        """
        total_loss, individual_losses, y_hat = self.model_step(batch, training=False)
        x, y, filenames = batch

        # update and log loss metrics
        self.test_loss(total_loss)
        for name, loss_value in individual_losses.items():
            self.test_individual_losses[name](loss_value)
        
        # Log total loss
        self.log("test/total_loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        
        # Log individual losses
        for name in self.loss_names:
            self.log(f"test/{name}", self.test_individual_losses[name], on_step=False, on_epoch=True)
            # Also log the current step value for monitoring
            self.log(f"test/{name}_step", individual_losses[name], on_step=True, on_epoch=False)
        
        # Compute and log quality metrics against ground truth
        self._compute_test_metrics(y_hat, y)
        
        # Save predictions if directory is specified
        if self.hparams.predictions_dir is not None:
            self._save_predictions(batch, y_hat)

    def _compute_test_metrics(self, y_hat: torch.Tensor, y: torch.Tensor) -> None:
        """Compute and log test metrics against ground truth.
        
        :param y_hat: Predicted images (N, C, H, W)
        :param y: Ground truth images (N, C, H, W)
        """
        # Ensure values are in [0, 1] range for metric computation
        y_hat_clamped = torch.clamp(y_hat, 0, 1)
        y_clamped = torch.clamp(y, 0, 1)
        
        # Update torchmetrics
        self.test_psnr.update(y_hat_clamped, y_clamped)
        self.test_ssim.update(y_hat_clamped, y_clamped)
        self.test_mae.update(y_hat_clamped, y_clamped)
        
        # Compute MS-SSIM manually using your custom implementation
        try:
            # Compute MS-SSIM for each sample in the batch
            ms_ssim_values = []
            for i in range(y_hat.size(0)):
                # Ensure we have 4D tensors with batch dimension
                pred_sample = y_hat_clamped[i:i+1]  # (1, C, H, W)
                gt_sample = y_clamped[i:i+1]        # (1, C, H, W)
                
                # Compute MS-SSIM
                ms_ssim_val = ms_ssim(
                    pred_sample, 
                    gt_sample,
                    kernel=self.ms_ssim_kernel,
                    weights=self.ms_ssim_weights,
                    padding=False,
                    value_range=1.0,
                )
                ms_ssim_values.append(ms_ssim_val)
            
            # Average MS-SSIM across batch
            batch_ms_ssim = torch.stack(ms_ssim_values).mean()
            self.test_ms_ssim.update(batch_ms_ssim)
            
        except Exception as e:
            # If MS-SSIM computation fails, log the error and skip
            print(f"Warning: MS-SSIM computation failed: {e}")
        
        # Log metrics (will be aggregated at epoch end)
        self.log("test/psnr", self.test_psnr, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/ssim", self.test_ssim, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/mae", self.test_mae, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/ms_ssim", self.test_ms_ssim, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        # Print final test metrics summary
        if self.test_psnr is not None:
            print(f"\n=== Test Results Summary ===")
            print(f"PSNR: {self.test_psnr.compute():.4f}")
            print(f"SSIM: {self.test_ssim.compute():.4f}")
            print(f"MAE: {self.test_mae.compute():.4f}")
            print(f"MS-SSIM: {self.test_ms_ssim.compute():.4f}")
            print(f"Total Loss: {self.test_loss.compute():.4f}")
            print("=" * 30)

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)
        
        # Initialize test metrics only during test stage
        if stage == "test":
            self.test_psnr = PeakSignalNoiseRatio(data_range=1.0)
            self.test_ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
            self.test_mae = MeanAbsoluteError()
            
            # For MS-SSIM, we'll compute it manually using your custom implementation
            self.test_ms_ssim = MeanMetric()
            
            # Create Gaussian kernel for MS-SSIM computation (only if not already registered)
            if not hasattr(self, 'ms_ssim_kernel'):
                self.register_buffer('ms_ssim_kernel', gaussian_kernel(9, 1.5).repeat(1, 1, 1))
            if not hasattr(self, 'ms_ssim_weights'):
                self.register_buffer('ms_ssim_weights', torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333]))

    def load_state_dict(self, state_dict, strict=True):
        """Override load_state_dict to handle missing MS-SSIM buffers."""
        # Check if MS-SSIM buffers are missing and add them
        if 'ms_ssim_kernel' not in state_dict:
            state_dict['ms_ssim_kernel'] = gaussian_kernel(9, 1.5).repeat(1, 1, 1)
        if 'ms_ssim_weights' not in state_dict:
            state_dict['ms_ssim_weights'] = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
        
        # Call parent's load_state_dict with strict=False to handle missing keys
        return super().load_state_dict(state_dict, strict=False)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers

        :return: A dict containing the configured optimizers and learning-rate schedulers to be used for training.
        """
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/total_loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}

    def _save_predictions(self, batch: Tuple[torch.Tensor, torch.Tensor, list], y_hat: torch.Tensor) -> None:
        """Save test predictions to .mat files."""
        import os
        import numpy as np
        from pathlib import Path
        import scipy.io as sio

        if self.hparams.predictions_dir is None:
            return

        x, y, filenames = batch

        # Create predictions directory if it doesn't exist
        predictions_dir = Path(self.hparams.predictions_dir)
        predictions_dir.mkdir(parents=True, exist_ok=True)

        # Save each prediction in the batch
        for i, filename in enumerate(filenames):
            try:
                # Get individual samples
                input_sample = x[i].detach().cpu().numpy()    # Shape: [C, H, W]
                target_sample = y[i].detach().cpu().numpy()   # Shape: [C, H, W]
                pred_sample = y_hat[i].detach().cpu().numpy() # Shape: [C, H, W]
                
                # Handle input based on number of channels
                if input_sample.ndim == 3:  # [C, H, W]
                    num_channels = input_sample.shape[0]
                    
                    if num_channels == 1:
                        # Single channel: [1, H, W] -> [H, W]
                        input_mat = input_sample.squeeze(0)
                    else:
                        # Multi-channel: create tiled version
                        input_mat = self._create_tiled_image(input_sample)
                        
                elif input_sample.ndim == 2:  # [H, W]
                    input_mat = input_sample
                else:
                    raise ValueError(f"Unexpected input dimensions: {input_sample.shape}")
                
                # Handle target (should be single channel)
                if target_sample.ndim == 3 and target_sample.shape[0] == 1:
                    target_mat = target_sample.squeeze(0)  # [1, H, W] -> [H, W]
                elif target_sample.ndim == 2:
                    target_mat = target_sample  # Already [H, W]
                else:
                    target_mat = target_sample[0] if target_sample.ndim == 3 else target_sample
                
                # Handle prediction (should be single channel)
                if pred_sample.ndim == 3 and pred_sample.shape[0] == 1:
                    pred_mat = pred_sample.squeeze(0)  # [1, H, W] -> [H, W]
                elif pred_sample.ndim == 2:
                    pred_mat = pred_sample  # Already [H, W]
                else:
                    pred_mat = pred_sample[0] if pred_sample.ndim == 3 else pred_sample
                
                # Create filename
                base_name = Path(filename).stem
                save_filename = f"test_{base_name}_batch{i}.mat"
                save_path = predictions_dir / save_filename
                
                # Save to .mat file
                mat_data = {
                    'input': input_mat,
                    'target': target_mat,
                    'prediction': pred_mat,
                    'filename': filename,
                    'input_channels': num_channels if input_sample.ndim == 3 else 1,
                    'input_original_shape': input_sample.shape,
                    'target_shape': target_sample.shape,
                    'prediction_shape': pred_sample.shape
                }
                
                sio.savemat(save_path, mat_data)
                
            except Exception as e:
                print(f"Error saving prediction for sample {i}: {e}")
                continue

    def _create_tiled_image(self, multi_channel_image):
        """Create a tiled version of a multi-channel image."""
        import math
        
        num_channels, height, width = multi_channel_image.shape
        
        # Calculate grid size for tiling (try to make it as square as possible)
        grid_size = math.ceil(math.sqrt(num_channels))
        
        # Add padding between tiles for better visualization
        padding = 2
        tile_height = height + padding
        tile_width = width + padding
        
        # Create tiled image with padding
        tiled_height = grid_size * tile_height
        tiled_width = grid_size * tile_width
        tiled_image = np.zeros((tiled_height, tiled_width))
        
        for c in range(num_channels):
            # Calculate position in grid
            row = c // grid_size
            col = c % grid_size
            
            # Calculate pixel coordinates (with padding)
            start_h = row * tile_height
            end_h = start_h + height
            start_w = col * tile_width
            end_w = start_w + width
            
            # Normalize the channel for better visualization
            channel_data = multi_channel_image[c]
            channel_min = channel_data.min()
            channel_max = channel_data.max()
            if channel_max > channel_min:
                channel_normalized = (channel_data - channel_min) / (channel_max - channel_min)
            else:
                channel_normalized = channel_data
            
            # Place the channel in the tiled image
            tiled_image[start_h:end_h, start_w:end_w] = channel_normalized
        
        return tiled_image
