import warnings
from importlib.util import find_spec
from typing import Any, Callable, Dict, Optional, Tuple

from omegaconf import DictConfig

from src.utils import pylogger, rich_utils

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def extras(cfg: DictConfig) -> None:
    """Applies optional utilities before the task is started.

    Utilities:
        - Ignoring python warnings
        - Setting tags from command line
        - Rich config printing

    :param cfg: A DictConfig object containing the config tree.
    """
    # return if no `extras` config
    if not cfg.get("extras"):
        log.warning("Extras config not found! <cfg.extras=null>")
        return

    # disable python warnings
    if cfg.extras.get("ignore_warnings"):
        log.info("Disabling python warnings! <cfg.extras.ignore_warnings=True>")
        warnings.filterwarnings("ignore")

    # prompt user to input tags from command line if none are provided in the config
    if cfg.extras.get("enforce_tags"):
        log.info("Enforcing tags! <cfg.extras.enforce_tags=True>")
        rich_utils.enforce_tags(cfg, save_to_file=True)

    # pretty print config tree using Rich library
    if cfg.extras.get("print_config"):
        log.info("Printing config tree with Rich! <cfg.extras.print_config=True>")
        rich_utils.print_config_tree(cfg, resolve=True, save_to_file=True)


def task_wrapper(task_func: Callable) -> Callable:
    """Optional decorator that controls the failure behavior when executing the task function.

    This wrapper can be used to:
        - make sure loggers are closed even if the task function raises an exception (prevents multirun failure)
        - save the exception to a `.log` file
        - mark the run as failed with a dedicated file in the `logs/` folder (so we can find and rerun it later)
        - etc. (adjust depending on your needs)

    Example:
    ```
    @utils.task_wrapper
    def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        ...
        return metric_dict, object_dict
    ```

    :param task_func: The task function to be wrapped.

    :return: The wrapped task function.
    """

    def wrap(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        # execute the task
        try:
            metric_dict, object_dict = task_func(cfg=cfg)

        # things to do if exception occurs
        except Exception as ex:
            # save exception to `.log` file
            log.exception("")

            # some hyperparameter combinations might be invalid or cause out-of-memory errors
            # so when using hparam search plugins like Optuna, you might want to disable
            # raising the below exception to avoid multirun failure
            raise ex

        # things to always do after either success or exception
        finally:
            # display output dir path in terminal
            log.info(f"Output dir: {cfg.paths.output_dir}")

            # always close wandb run (even if exception occurs so multirun won't fail)
            if find_spec("wandb"):  # check if wandb is installed
                import wandb

                if wandb.run:
                    log.info("Closing wandb!")
                    wandb.finish()

        return metric_dict, object_dict

    return wrap


def get_metric_value(metric_dict: Dict[str, Any], metric_name: Optional[str]) -> Optional[float]:
    """Safely retrieves value of the metric logged in LightningModule.

    :param metric_dict: A dict containing metric values.
    :param metric_name: If provided, the name of the metric to retrieve.
    :return: If a metric name was provided, the value of the metric.
    """
    # Debug: Print all available metrics
    log.info(f"DEBUG: Available metrics: {list(metric_dict.keys())}")
    log.info(f"DEBUG: Total metrics count: {len(metric_dict)}")
    
    if not metric_name:
        log.info("Metric name is None! Skipping metric value retrieval...")
        return None

    log.info(f"DEBUG: Looking for metric: {metric_name}")
    
    if metric_name not in metric_dict:
        log.error(f"DEBUG: Metric '{metric_name}' not found in available metrics!")
        log.error(f"DEBUG: Available metrics are: {list(metric_dict.keys())}")
        # Return None instead of raising exception for HPO debugging
        return None

    metric_value = metric_dict[metric_name].item()
    log.info(f"Retrieved metric value! <{metric_name}={metric_value}>")

    return metric_value


"""Utility functions for image quality metrics."""

import torch
from torch import Tensor
from typing import Tuple, Optional, Union


def assert_type(
    *tensors: Tensor,
    device: Optional[torch.device] = None,
    dim_range: Optional[Tuple[int, int]] = None,
    n_channels: Optional[int] = None,
    value_range: Optional[Tuple[float, float]] = None,
) -> None:
    """Assert that tensors meet specified requirements.
    
    Args:
        *tensors: Tensors to check.
        device: Expected device.
        dim_range: Expected dimension range (min_dims, max_dims).
        n_channels: Expected number of channels.
        value_range: Expected value range (min_val, max_val).
    """
    for i, tensor in enumerate(tensors):
        if not isinstance(tensor, Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(tensor)} for tensor {i}")
        
        if device is not None and tensor.device != device:
            raise ValueError(f"Expected tensor {i} on device {device}, got {tensor.device}")
        
        if dim_range is not None:
            min_dims, max_dims = dim_range
            if not (min_dims <= tensor.dim() <= max_dims):
                raise ValueError(f"Expected tensor {i} to have {min_dims}-{max_dims} dimensions, got {tensor.dim()}")
        
        if n_channels is not None:
            if tensor.dim() < 2:
                raise ValueError(f"Expected tensor {i} to have at least 2 dimensions for channel check")
            if tensor.shape[1] != n_channels:
                raise ValueError(f"Expected tensor {i} to have {n_channels} channels, got {tensor.shape[1]}")
        
        if value_range is not None:
            min_val, max_val = value_range
            if tensor.min() < min_val or tensor.max() > max_val:
                raise ValueError(f"Expected tensor {i} values in range [{min_val}, {max_val}], got [{tensor.min():.4f}, {tensor.max():.4f}]")


def normalize_tensor(x: Tensor, value_range: Tuple[float, float] = (0.0, 1.0)) -> Tensor:
    """Normalize tensor to specified value range.
    
    Args:
        x: Input tensor.
        value_range: Target value range (min_val, max_val).
        
    Returns:
        Normalized tensor.
    """
    min_val, max_val = value_range
    x_min, x_max = x.min(), x.max()
    
    if x_max == x_min:
        return torch.full_like(x, (min_val + max_val) / 2)
    
    x_norm = (x - x_min) / (x_max - x_min)
    return x_norm * (max_val - min_val) + min_val
