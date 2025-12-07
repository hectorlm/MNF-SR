"""Structural Similarity (SSIM) and Multi-Scale Structural Similarity (MS-SSIM)

This module implements the SSIM and MS-SSIM in PyTorch.

Original:
    https://ece.uwaterloo.ca/~z70wang/research/ssim/

Wikipedia:
    https://wikipedia.org/wiki/Structural_similarity

References:
    | Image quality assessment: From error visibility to structural similarity (Wang et al., 2004)
    | https://ieeexplore.ieee.org/document/1284395

    | Multiscale structural similarity for image quality assessment (Wang et al., 2003)
    | https://ieeexplore.ieee.org/document/1292216
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models import VGG16_Weights

from torch import Tensor
from typing import Tuple, Optional

from .functional import (
    gaussian_kernel,
    kernel_views,
    channel_convs,
    reduce_tensor,
)
from .utils import assert_type


@torch.jit.script_if_tracing
def ssim(
    x: Tensor,
    y: Tensor,
    kernel: Tensor,
    channel_avg: bool = True,
    padding: bool = False,
    value_range: float = 1.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> Tuple[Tensor, Tensor]:
    r"""Returns the SSIM and Contrast Sensitivity (CS) between :math:`x` and :math:`y`.

    .. math::
        \text{SSIM}(x, y) & =
            \frac{2 \mu_x \mu_y + C_1}{\mu^2_x + \mu^2_y + C_1} \text{CS}(x, y) \\
        \text{CS}(x, y) & =
            \frac{2 \sigma_{xy} + C_2}{\sigma^2_x + \sigma^2_y + C_2}

    where :math:`\mu_x`, :math:`\mu_y`, :math:`\sigma^2_x`, :math:`\sigma^2_y` and
    :math:`\sigma_{xy}` are the results of a smoothing convolution over :math:`x`,
    :math:`y`, :math:`(x - \mu_x)^2`, :math:`(y - \mu_y)^2` and :math:`(x - \mu_x)(y -
    \mu_y)`, respectively.

    In practice, SSIM and CS are averaged over the spatial dimensions. If `channel_avg`
    is :py:`True`, they are also averaged over the channels.

    Tip:
        :func:`ssim` and :class:`SSIM` can be applied to images with 1, 2 or even
        3 spatial dimensions.

    Args:
        x: An input tensor, :math:`(N, C, H, *)`.
        y: A target tensor, :math:`(N, C, H, *)`.
        kernel: A smoothing kernel, :math:`(C, 1, K)`.
        channel_avg: Whether to average over the channels or not.
        padding: Whether to pad with :math:`\frac{K}{2}` zeros the spatial
            dimensions or not.
        value_range: The value range :math:`L` of the inputs (usually 1 or 255).

    Note:
        For the remaining arguments, refer to Wang et al. (2004).

    Returns:
        The SSIM and CS tensors, both :math:`(N, C)` or :math:`(N,)`
        depending on `channel_avg`.

    Example:
        >>> x = torch.rand(5, 3, 64, 64, 64)
        >>> y = torch.rand(5, 3, 64, 64, 64)
        >>> kernel = gaussian_kernel(7).repeat(3, 1, 1)
        >>> ss, cs = ssim(x, y, kernel)
        >>> ss.shape, cs.shape
        (torch.Size([5]), torch.Size([5]))
    """

    c1 = (k1 * value_range) ** 2
    c2 = (k2 * value_range) ** 2

    window = kernel_views(kernel, x.dim() - 2)

    if padding:
        pad = kernel.shape[-1] // 2
    else:
        pad = 0

    # Mean (mu)
    mu_x = channel_convs(x, window, pad)
    mu_y = channel_convs(y, window, pad)

    mu_xx = mu_x ** 2
    mu_yy = mu_y ** 2
    mu_xy = mu_x * mu_y

    # Variance (sigma)
    sigma_xx = channel_convs(x ** 2, window, pad) - mu_xx
    sigma_yy = channel_convs(y ** 2, window, pad) - mu_yy
    sigma_xy = channel_convs(x * y, window, pad) - mu_xy

    # Contrast sensitivity (CS)
    cs = (2 * sigma_xy + c2) / (sigma_xx + sigma_yy + c2)

    # Structural similarity (SSIM)
    ss = (2 * mu_xy + c1) / (mu_xx + mu_yy + c1) * cs

    # Average
    if channel_avg:
        ss, cs = ss.flatten(1), cs.flatten(1)
    else:
        ss, cs = ss.flatten(2), cs.flatten(2)

    return ss.mean(dim=-1), cs.mean(dim=-1)


@torch.jit.script_if_tracing
def ms_ssim(
    x: Tensor,
    y: Tensor,
    kernel: Tensor,
    weights: Tensor,
    padding: bool = False,
    value_range: float = 1.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> Tensor:
    r"""Returns the MS-SSIM between :math:`x` and :math:`y`.

    .. math::
        \text{MS-SSIM}(x, y) = \text{SSIM}(x^M, y^M)^{\gamma_M}
            \prod^{M - 1}_{i = 1} \text{CS}(x^i, y^i)^{\gamma_i}

    where :math:`x^i` and :math:`y^i` are obtained by downsampling the initial tensors
    by a factor :math:`2^{i - 1}`.

    Args:
        x: An input tensor, :math:`(N, C, H, W)`.
        y: A target tensor, :math:`(N, C, H, W)`.
        kernel: A smoothing kernel, :math:`(C, 1, K)`.
        weights: The weights :math:`\gamma_i` of the scales, :math:`(M,)`.
        padding: Whether to pad with :math:`\frac{K}{2}` zeros the spatial
            dimensions or not.
        value_range: The value range :math:`L` of the inputs (usually 1 or 255).

    Note:
        For the remaining arguments, refer to Wang et al. (2003).

    Returns:
        The MS-SSIM vector, :math:`(N,)`.

    Example:
        >>> x = torch.rand(5, 3, 256, 256)
        >>> y = torch.rand(5, 3, 256, 256)
        >>> kernel = gaussian_kernel(7).repeat(3, 1, 1)
        >>> weights = torch.rand(5)
        >>> l = ms_ssim(x, y, kernel, weights)
        >>> l.shape
        torch.Size([5])
    """

    css = []

    m = weights.numel()
    for i in range(m):
        if i > 0:
            x = F.avg_pool2d(x, kernel_size=2, ceil_mode=True)
            y = F.avg_pool2d(y, kernel_size=2, ceil_mode=True)

        ss, cs = ssim(
            x, y,
            kernel=kernel,
            channel_avg=False,
            padding=padding,
            value_range=value_range,
            k1=k1,
            k2=k2,
        )

        css.append(torch.relu(cs) if i + 1 < m else torch.relu(ss))

    msss = torch.stack(css, dim=-1) ** weights
    msss = msss.prod(dim=-1).mean(dim=-1)

    return msss


class SSIMLoss(nn.Module):
    r"""Measures the SSIM between an input and a target.

    Args:
        window_size: The size of the window.
        sigma: The standard deviation of the window.
        n_channels: The number of channels :math:`C`.
        reduction: Specifies the reduction to apply to the output:
            `'none'`, `'mean'` or `'sum'`.
        kwargs: Keyword arguments passed to :func:`ssim`.

    Example:
        >>> criterion = SSIMLoss()
        >>> x = torch.rand(5, 3, 256, 256, requires_grad=True)
        >>> y = torch.rand(5, 3, 256, 256)
        >>> l = criterion(x, y)
        >>> l.shape
        torch.Size([])
        >>> l.backward()
    """

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        n_channels: int = 1,
        reduction: str = 'mean',
        **kwargs,
    ):
        super().__init__()

        kernel = gaussian_kernel(window_size, sigma)

        self.register_buffer('kernel', kernel.repeat(n_channels, 1, 1))

        self.reduction = reduction
        self.value_range = kwargs.get('value_range', 1.0)
        self.kwargs = kwargs

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        r"""
        Args:
            x: An input tensor, :math:`(N, C, H, W)`.
            y: A target tensor, :math:`(N, C, H, W)`.

        Returns:
            The SSIM loss vector, :math:`(N,)` or :math:`()` depending on `reduction`.
        """
        # Move kernel to same device as input tensors
        if self.kernel.device != x.device:
            self.kernel = self.kernel.to(x.device)
        
        # Ensure inputs are in [0, 1] range for normalized data
        assert_type(
            x, y,
            device=self.kernel.device,
            dim_range=(3, 5),
            n_channels=self.kernel.shape[0],
            value_range=(0.0, 1.0),
        )

        l = ssim(x, y, kernel=self.kernel, **self.kwargs)[0]

        return 1 - reduce_tensor(l, self.reduction)


class MSSSIMLoss(nn.Module):
    r"""Measures the MS-SSIM between an input and a target.

    Args:
        window_size: The size of the window.
        sigma: The standard deviation of the window.
        n_channels: The number of channels :math:`C`.
        weights: The weights of the scales, :math:`(M,)`.
            If :py:`None`, use :const:`MSSSIMLoss.WEIGHTS` instead.
        reduction: Specifies the reduction to apply to the output:
            `'none'`, `'mean'` or `'sum'`.
        kwargs: Keyword arguments passed to :func:`ms_ssim`.

    Example:
        >>> criterion = MSSSIMLoss()
        >>> x = torch.rand(5, 3, 256, 256, requires_grad=True)
        >>> y = torch.rand(5, 3, 256, 256)
        >>> l = criterion(x, y)
        >>> l.shape
        torch.Size([])
        >>> l.backward()
    """

    WEIGHTS: Tensor = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    r"""Scale weights of Wang et al. (2003)."""

    def __init__(
        self,
        window_size: int = 9,
        sigma: float = 1.5,
        n_channels: int = 1,
        weights: Optional[Tensor] = None,
        reduction: str = 'mean',
        **kwargs,
    ):
        super().__init__()

        kernel = gaussian_kernel(window_size, sigma)

        self.register_buffer('kernel', kernel.repeat(n_channels, 1, 1))

        if weights is None:
            weights = self.WEIGHTS

        self.register_buffer('weights', weights)

        self.reduction = reduction
        self.value_range = kwargs.get('value_range', 1.0)
        self.kwargs = kwargs

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        r"""
        Args:
            x: An input tensor, :math:`(N, C, H, W)`.
            y: A target tensor, :math:`(N, C, H, W)`.

        Returns:
            The MS-SSIM loss vector, :math:`(N,)` or :math:`()` depending on `reduction`.
        """
        # Move kernel to same device as input tensors
        if self.kernel.device != x.device:
            self.kernel = self.kernel.to(x.device)
            self.weights = self.weights.to(x.device)

        assert_type(
            x, y,
            device=self.kernel.device,
            dim_range=(4, 4),
            n_channels=self.kernel.shape[0],
            value_range=(0.0, self.value_range),
        )

        l = ms_ssim(
            x, y,
            kernel=self.kernel,
            weights=self.weights,
            **self.kwargs,
        )

        return 1 - reduce_tensor(l, self.reduction)


# Aliases for backward compatibility
SSIM_loss = SSIMLoss
MS_SSIM_loss = MSSSIMLoss

class VGGLoss(nn.Module):
    r"""VGG Perceptual Loss.
    
    Uses pre-trained VGG16 features to compute perceptual loss between images.
    This loss captures high-level perceptual and semantic differences.
    
    Args:
        feature_layers: List of VGG layer indices to extract features from.
            Default: [1, 6, 11, 20] (relu1_1, relu2_1, relu3_1, relu4_1)
        weights: Weights for each feature layer. If None, uses equal weights.
        reduction: Specifies the reduction to apply to the output:
            `'none'`, `'mean'` or `'sum'`.
        requires_grad: Whether to require gradients for VGG model (False for efficiency).
        device: Device to run VGG model on.
        
    Example:
        >>> criterion = VGGLoss()
        >>> x = torch.rand(5, 3, 256, 256, requires_grad=True)
        >>> y = torch.rand(5, 3, 256, 256)
        >>> l = criterion(x, y)
        >>> l.shape
        torch.Size([])
        >>> l.backward()
    """
    
    def __init__(
        self,
        feature_layers: list = [1, 6, 11, 18, 25],
        weights: Optional[list] = None,
        reduction: str = 'mean',
        requires_grad: bool = False,
        normalize_input: bool = True,
    ):
        super().__init__()
        
        # Load pre-trained VGG16
        vgg = models.vgg16(weights=VGG16_Weights.DEFAULT)
        self.features = vgg.features
        
        # Freeze VGG parameters for efficiency
        for param in self.features.parameters():
            param.requires_grad = requires_grad
            
        self.features.eval()
        
        self.feature_layers = feature_layers
        self.normalize_input = normalize_input
        
        if weights is None:
            weights = [1.0] * len(feature_layers)
        
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.reduction = reduction
        
        # ImageNet normalization for VGG
        if normalize_input:
            self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def _normalize(self, x: Tensor) -> Tensor:
        """Normalize input for VGG (ImageNet normalization)."""
        if self.normalize_input:
            return (x - self.mean) / self.std
        return x
    
    def _extract_features(self, x: Tensor) -> list:
        """Extract features from specified layers."""
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.feature_layers:
                features.append(x)
        return features
    
    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        r"""
        Args:
            x: An input tensor, :math:`(N, C, H, W)` in [0, 1] range. Should be RGB if using normalization.
            y: A target tensor, :math:`(N, C, H, W)` in [0, 1] range. Should be RGB if using normalization.

        Returns:
            The VGG perceptual loss, :math:`(N,)` or :math:`()` depending on `reduction`.
        """
        
        # Ensure VGG features are on the same device as input
        if x.device != next(self.features.parameters()).device:
            self.features = self.features.to(x.device)
        if y.device != next(self.features.parameters()).device:
            self.features = self.features.to(y.device) 
        if y.device != self.mean.device:
            self.mean = self.mean.to(y.device)
        if y.device != self.std.device:
            self.std = self.std.to(y.device)

        # Handle single channel images by repeating to 3 channels
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if y.shape[1] == 1:
            y = y.repeat(1, 3, 1, 1)
        
        # Normalize for VGG (ImageNet normalization)
        x_norm = self._normalize(x)
        y_norm = self._normalize(y)
        
        # Extract features
        x_features = self._extract_features(x_norm)
        y_features = self._extract_features(y_norm)
        
        # Compute loss for each feature layer
        losses = []
        for i, (x_feat, y_feat) in enumerate(zip(x_features, y_features)):
            loss = F.mse_loss(x_feat, y_feat, reduction='none')
            loss = loss.view(loss.shape[0], -1).mean(dim=1)  # Average over spatial and channel dims
            losses.append(self.weights[i] * loss)
        
        # Combine losses
        total_loss = torch.stack(losses, dim=0).sum(dim=0)
        
        return reduce_tensor(total_loss, self.reduction)


def reduce_tensor(tensor: Tensor, reduction: str) -> Tensor:
    """Helper function to reduce tensor based on reduction type."""
    if reduction == 'mean':
        return tensor.mean()
    elif reduction == 'sum':
        return tensor.sum()
    elif reduction == 'none':
        return tensor
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


class GradientLoss(nn.Module):
    r"""Gradient Loss for edge preservation in deblurring tasks.
    
    Computes L1 loss on image gradients using Sobel operators.
    This helps preserve edges and fine details during deblurring.
    
    Args:
        reduction: Specifies the reduction to apply to the output:
            `'none'`, `'mean'` or `'sum'`.
        
    Example:
        >>> criterion = GradientLoss()
        >>> x = torch.rand(5, 1, 256, 256, requires_grad=True)
        >>> y = torch.rand(5, 1, 256, 256)
        >>> l = criterion(x, y)
        >>> l.shape
        torch.Size([])
        >>> l.backward()
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        
        # Sobel operators for gradient computation
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
    
    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        r"""
        Args:
            pred: Predicted tensor, :math:`(N, C, H, W)`.
            target: Target tensor, :math:`(N, C, H, W)`.

        Returns:
            The gradient loss, :math:`()` depending on `reduction`.
        """
        # Move Sobel operators to same device as input
        if self.sobel_x.device != pred.device:
            self.sobel_x = self.sobel_x.to(pred.device)
            self.sobel_y = self.sobel_y.to(pred.device)
        
        # Handle multi-channel images by processing each channel
        total_loss = 0.0
        for c in range(pred.shape[1]):
            pred_c = pred[:, c:c+1, :, :]
            target_c = target[:, c:c+1, :, :]
            
            # Compute gradients using Sobel operators
            pred_grad_x = F.conv2d(pred_c, self.sobel_x, padding=1)
            pred_grad_y = F.conv2d(pred_c, self.sobel_y, padding=1)
            target_grad_x = F.conv2d(target_c, self.sobel_x, padding=1)
            target_grad_y = F.conv2d(target_c, self.sobel_y, padding=1)
            
            # L1 loss on gradients
            loss_x = F.l1_loss(pred_grad_x, target_grad_x, reduction=self.reduction)
            loss_y = F.l1_loss(pred_grad_y, target_grad_y, reduction=self.reduction)
            total_loss += (loss_x + loss_y)
        
        # Average over channels
        return total_loss / pred.shape[1]


class PLSLatentLoss(nn.Module):
    r"""Partial Least Squares (PLS) Latent Space Alignment Loss.
    
    Forces two encoder bottleneck features to map to a similar latent space by minimizing
    the distance between their latent representations. This encourages the encoders to
    discover shared representations.
    
    The loss can use either cosine similarity or MSE-based distance metrics.
    
    Args:
        use_cosine_similarity: If True, use cosine similarity loss; if False, use MSE.
        reduction: Specifies the reduction to apply to the output:
            `'none'`, `'mean'` or `'sum'`.
        
    Example:
        >>> criterion = PLSLatentLoss(use_cosine_similarity=True)
        >>> z_x = torch.rand(8, 128, 4, 4, requires_grad=True)  # From Encoder_X
        >>> z_y_gt = torch.rand(8, 128, 4, 4)                   # From Encoder_Y_GT
        >>> loss = criterion(z_x, z_y_gt)
        >>> loss.backward()
    """
    
    def __init__(self, use_cosine_similarity: bool = True, reduction: str = 'mean'):
        super().__init__()
        self.use_cosine_similarity = use_cosine_similarity
        self.reduction = reduction
        
        if use_cosine_similarity:
            self.similarity_fn = nn.CosineSimilarity(dim=1)
        else:
            self.mse_loss = nn.MSELoss(reduction='none')
    
    def forward(self, z_x: Tensor, z_y_gt: Tensor) -> Tensor:
        r"""
        Args:
            z_x: Bottleneck features from Encoder_X, :math:`(B, C, H, W)`.
            z_y_gt: Bottleneck features from Encoder_Y_GT, :math:`(B, C, H, W)`.

        Returns:
            The PLS latent loss.
        """
        # Flatten spatial dimensions for loss computation
        B, C, H, W = z_x.shape
        z_x_flat = z_x.view(B, C, -1)  # (B, C, H*W)
        z_y_gt_flat = z_y_gt.view(B, C, -1)
        
        if self.use_cosine_similarity:
            # Cosine similarity: minimize 1 - similarity
            # Compute similarity along channel dimension
            similarity = self.similarity_fn(z_x_flat, z_y_gt_flat)  # (B, H*W)
            loss = 1.0 - similarity.mean()
        else:
            # MSE loss
            loss = self.mse_loss(z_x_flat, z_y_gt_flat).mean()
        
        return reduce_tensor(loss, self.reduction)


class ReconstructionLoss(nn.Module):
    r"""L1 Reconstruction Loss for pixel-wise accuracy.
    
    Simple L1 (MAE) loss between predicted and target images.
    Preferred over L2 (MSE) as it's less sensitive to outliers and produces
    less blurry results.
    
    Args:
        reduction: Specifies the reduction to apply to the output:
            `'none'`, `'mean'` or `'sum'`.
        
    Example:
        >>> criterion = ReconstructionLoss()
        >>> y_hat = torch.rand(8, 1, 256, 256, requires_grad=True)
        >>> y_gt = torch.rand(8, 1, 256, 256)
        >>> loss = criterion(y_hat, y_gt)
        >>> loss.backward()
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.l1_loss = nn.L1Loss(reduction='none')
        self.reduction = reduction
    
    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        r"""
        Args:
            pred: Predicted image tensor, :math:`(N, C, H, W)`.
            target: Target image tensor, :math:`(N, C, H, W)`.

        Returns:
            The reconstruction loss.
        """
        loss = self.l1_loss(pred, target).mean()
        return reduce_tensor(loss, self.reduction)


class PerceptualLoss(nn.Module):
    r"""Perceptual Loss using VGG16 Features.
    
    Computes L1 loss in VGG feature space to ensure perceptual similarity.
    This helps combat blurriness and ensure outputs look natural.
    
    Args:
        feature_layers: List of VGG layer indices to use for perceptual loss.
            Default: [25] (relu5_4, high-level features)
        weights: Weights for each feature layer. If None, uses equal weights.
        reduction: Specifies the reduction to apply to the output:
            `'none'`, `'mean'` or `'sum'`.
        requires_grad: Whether to require gradients for VGG model (False for efficiency).
        
    Example:
        >>> criterion = PerceptualLoss()
        >>> y_hat = torch.rand(8, 1, 256, 256, requires_grad=True)
        >>> y_gt = torch.rand(8, 1, 256, 256)
        >>> loss = criterion(y_hat, y_gt)
        >>> loss.backward()
    """
    
    def __init__(
        self,
        feature_layers: list = [25],  # relu5_4
        weights: Optional[list] = None,
        reduction: str = 'mean',
        requires_grad: bool = False,
        normalize_input: bool = True,
    ):
        super().__init__()
        
        # Load pre-trained VGG16
        vgg = models.vgg16(weights=VGG16_Weights.DEFAULT)
        self.features = vgg.features
        
        # Freeze VGG parameters for efficiency
        for param in self.features.parameters():
            param.requires_grad = requires_grad
        
        self.features.eval()
        
        self.feature_layers = feature_layers
        self.normalize_input = normalize_input
        
        if weights is None:
            weights = [1.0] * len(feature_layers)
        
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        self.reduction = reduction
        
        # ImageNet normalization for VGG
        if normalize_input:
            self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def _normalize(self, x: Tensor) -> Tensor:
        """Normalize input for VGG (ImageNet normalization)."""
        if self.normalize_input:
            return (x - self.mean) / self.std
        return x
    
    def _extract_features(self, x: Tensor) -> list:
        """Extract features from specified layers."""
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.feature_layers:
                features.append(x)
        return features
    
    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        r"""
        Args:
            pred: Predicted image tensor, :math:`(N, C, H, W)` in [0, 1].
            target: Target image tensor, :math:`(N, C, H, W)` in [0, 1].

        Returns:
            The perceptual loss.
        """
        # Ensure VGG features are on the same device as input
        if pred.device != next(self.features.parameters()).device:
            self.features = self.features.to(pred.device)
        if target.device != next(self.features.parameters()).device:
            self.features = self.features.to(target.device)
        
        if self.normalize_input:
            if target.device != self.mean.device:
                self.mean = self.mean.to(target.device)
            if target.device != self.std.device:
                self.std = self.std.to(target.device)
        
        # Handle single channel images by repeating to 3 channels
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
        if target.shape[1] == 1:
            target = target.repeat(1, 3, 1, 1)
        
        # Normalize for VGG (ImageNet normalization)
        pred_norm = self._normalize(pred)
        target_norm = self._normalize(target)
        
        # Extract features
        with torch.no_grad():
            target_features = self._extract_features(target_norm)
        
        pred_features = self._extract_features(pred_norm)
        
        # Compute loss for each feature layer
        losses = []
        for i, (pred_feat, target_feat) in enumerate(zip(pred_features, target_features)):
            loss = F.l1_loss(pred_feat, target_feat, reduction='none')
            loss = loss.view(loss.shape[0], -1).mean(dim=1)  # Average over spatial and channel dims
            losses.append(self.weights[i] * loss)
        
        # Combine losses
        total_loss = torch.stack(losses, dim=0).sum(dim=0)
        
        return reduce_tensor(total_loss, self.reduction)

