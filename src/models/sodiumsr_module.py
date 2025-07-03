from typing import Any, Dict, Tuple

import torch
import torchvision.transforms
import numpy as np
import h5py
import torchvision.utils as vutils
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric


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
    ) -> None:
        """Initialize a `SodiumSRLitModule`.

        :param net: The model to train.
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
        :param compile: Whether to compile the model.
        :param loss_functions: Dictionary of loss functions {name: loss_function}.
        :param loss_weights: Dictionary of weights for each loss function {name: weight}.
        :param predictions_dir: Directory to save test predictions.
        """
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        self.net = net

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

        # for tracking best so far validation loss
        self.val_loss_best = MaxMetric()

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
        """Log validation images for visualization."""
        x, y, filenames = batch
        
        upscale = torchvision.transforms.Resize(list(y.size())[-2:], antialias=True)
        if x.shape[-1] != y.shape[-1]:
            x_vis = vutils.make_grid(upscale(x[0, 0]).to('cpu'), normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1)
        else:
            x_vis = vutils.make_grid(x[0, 0].to('cpu'), normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1)
        
        y_vis = vutils.make_grid(y[0].to('cpu'), normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1)
        y_hat_vis = vutils.make_grid(y_hat[0].to('cpu'), normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1)
        abs_diff = vutils.make_grid(torch.abs(y_hat_vis - y_vis), normalize=False, scale_each=False, nrow=1, padding=8, pad_value=1)
        
        image_row = torch.cat((x_vis.squeeze(), y_vis.squeeze(), y_hat_vis.squeeze(), abs_diff.squeeze()), dim=1)
        self.logger.experiment.add_image('val/pred_vs_gt_example_' + str(batch_idx), image_row, self.current_epoch)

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

        # update and log metrics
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
        
        # Save predictions if directory is specified
        if self.hparams.predictions_dir is not None:
            self._save_predictions(batch, y_hat)

    def _save_predictions(self, batch, y_hat):
        """Save test predictions to HDF5 files."""
        x, y, filenames = batch
        
        for i, filename in enumerate(filenames):
            output_filename = f"{self.hparams.predictions_dir}/prediction_{filename}"
            with h5py.File(output_filename, "w") as f:
                f.create_dataset("HRpred", data=np.squeeze(y_hat[i].detach().cpu().numpy()))

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        pass

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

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


if __name__ == "__main__":
    _ = SodiumSRLitModule(None, None, None, None, {}, {})
