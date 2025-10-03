import torch
from torch import nn
from torch.nn import functional as F


class AttentionGate(nn.Module):
    """Attention Gate to focus on salient features from skip connections."""

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU()

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        
        # Handle spatial dimension mismatch by upsampling g1 to match x1
        if g1.shape[-2:] != x1.shape[-2:]:
            g1 = F.interpolate(g1, size=x1.shape[-2:], mode='bilinear', align_corners=False)
        
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block used in RRDB."""

    def __init__(self, nf=64, gc=32, bias=True):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, nf, gc=32):
        super().__init__()
        self.RDB1 = ResidualDenseBlock(nf, gc)
        self.RDB2 = ResidualDenseBlock(nf, gc)
        self.RDB3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x


class TransposeRRDB(nn.Module):
    """
    Upsampling Residual in Residual Dense Block.
    This block combines an upsampling step (via ConvTranspose2d) with the
    feature extraction capabilities of Residual Dense Blocks.
    """

    def __init__(self, in_channels: int, out_channels: int, gc: int = 32, num_blocks: int = 3, scale_factor: int = 2):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            gc: Growth channel (inner channel count for dense blocks).
            num_blocks: Number of ResidualDenseBlocks within this block.
            scale_factor: The factor by which to upscale the spatial dimensions.
        """
        super().__init__()

        # Upsampling layer
        self.upsample = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=scale_factor,
            padding=1,
            output_padding=scale_factor - 1,
        )

        # A series of Residual Dense Blocks
        self.rdbs = nn.Sequential(*[ResidualDenseBlock(out_channels, gc) for _ in range(num_blocks)])

        # Local Feature Fusion
        self.lff = nn.Conv2d(out_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        The forward pass consists of:
        1. Upsampling the input tensor.
        2. Passing the upsampled tensor through several ResidualDenseBlocks.
        3. Applying a residual connection from the upsampled tensor to the output.
        """
        upsampled_x = self.upsample(x)

        # The output of the RDBs is fused and then added to the upsampled input
        rdb_out = self.rdbs(upsampled_x)
        fused_out = self.lff(rdb_out)

        # Return the sum of the upsampled input and the processed features
        return fused_out + upsampled_x
