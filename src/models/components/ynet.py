import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock2d(nn.Module):
    """2D Convolutional block with normalization and residual connection."""
    
    def __init__(self, in_chans: int, out_chans: int, drop_prob: float):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.drop_prob = drop_prob
        self.layers = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.ReLU(),
            nn.Dropout2d(drop_prob),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=1, bias=False),
            nn.InstanceNorm2d(out_chans))
        self.res = nn.Sequential(nn.ReLU(),
                                 nn.Dropout2d(drop_prob))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.res(self.layers(image) + self.conv(image))


class TransposeConvBlock2d(nn.Module):
    """2D Transpose convolutional block for upsampling."""

    def __init__(self, in_chans: int, out_chans: int):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.ReLU()
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


class YNet(nn.Module):
    """Y-Net architecture for dual-path image processing.
    
    This network processes low-resolution (1 channel) and high-resolution (3 channels)
    inputs separately through parallel encoder paths, then combines them in the decoder.
    Always expects exactly 4 input channels.
    """

    def __init__(
        self,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.0,
    ) -> None:
        """Initialize a `YNet` module.

        :param chans: The number of output features of the first convolutional layer.
        :param num_pool_layers: The number of down-sampling/up-sampling layers.
        :param drop_prob: The dropout probability.
        """
        super().__init__()

        self.in_chans = 4  # YNet always uses exactly 4 input channels
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob

        # Separate encoder paths for LR (first channel) and HR (remaining 3 channels)
        self.down_sample_layers_LR = nn.ModuleList([ConvBlock2d(1, chans, drop_prob)])
        self.down_sample_layers_HR = nn.ModuleList([ConvBlock2d(3, chans, drop_prob)])
        
        ch = chans
        for _ in range(num_pool_layers):
            self.down_sample_layers_LR.append(ConvBlock2d(ch, ch * 2, drop_prob))
            self.down_sample_layers_HR.append(ConvBlock2d(ch, ch * 2, drop_prob))
            ch *= 2

        # Bottleneck layer that combines LR and HR features
        self.conv = ConvBlock2d(ch * 2, ch * 2, drop_prob)

        # Decoder path
        self.up_conv = nn.ModuleList()
        self.up_transpose_conv = nn.ModuleList()
        for _ in range(num_pool_layers):
            self.up_transpose_conv.append(TransposeConvBlock2d(ch * 2, ch))
            # Combines upsampled features with LR and HR skip connections
            self.up_conv.append(ConvBlock2d(ch * 3, ch, drop_prob))
            ch //= 2

        self.up_transpose_conv.append(TransposeConvBlock2d(ch * 2, ch))
        self.up_conv.append(
            nn.Sequential(ConvBlock2d(ch * 3, ch, drop_prob), nn.Conv2d(ch, ch, kernel_size=1, stride=1)))
        
        # Final output layer
        self.up_last = nn.Conv2d(ch, 1, kernel_size=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a single forward pass through the network.

        :param x: The input tensor with shape (batch, 4, height, width).
        :return: A tensor of predictions with shape (batch, 1, height, width).
        """
        if x.size(1) != 4:
            raise ValueError(f"Expected 4 input channels, got {x.size(1)}")

        stackLR = []
        stackHR = []
        
        # Split input into LR (first channel) and HR (3 remaining channels)
        imageLR = x[:, 0:1]  # Low-resolution input (1 channel)
        imageHR = x[:, 1:]   # High-resolution inputs (3 channels)

        # Parallel encoding paths
        for layer_idx in range(len(self.down_sample_layers_LR)):
            # Process LR path
            imageLR = self.down_sample_layers_LR[layer_idx](imageLR)
            stackLR.append(imageLR)
            imageLR = F.avg_pool2d(imageLR, kernel_size=2, stride=2, padding=0)
            
            # Process HR path
            imageHR = self.down_sample_layers_HR[layer_idx](imageHR)
            stackHR.append(imageHR)
            imageHR = F.avg_pool2d(imageHR, kernel_size=2, stride=2, padding=0)

        # Combine features at bottleneck
        output = self.conv(torch.cat([imageLR, imageHR], dim=1))
        
        # Clear intermediate variables
        imageLR = None
        imageHR = None
        
        # Decoding path with skip connections from both LR and HR paths
        for transpose_conv, conv in zip(self.up_transpose_conv, self.up_conv):
            downsample_layerLR = stackLR.pop()
            downsample_layerHR = stackHR.pop()
            output = transpose_conv(output)
            
            # Handle dimension mismatches with padding
            padding = [0, 0, 0, 0]
            if output.shape[-1] != downsample_layerLR.shape[-1]:
                padding[1] = 1
            if output.shape[-2] != downsample_layerLR.shape[-2]:
                padding[3] = 1
            if torch.sum(torch.tensor(padding)) != 0:
                output = F.pad(output, padding, "reflect")
            
            # Concatenate features from LR path, HR path, and upsampled output
            output = torch.cat([downsample_layerLR, downsample_layerHR, output], dim=1)
            output = conv(output)

        # Final output layer with hardtanh activation to [0, 1] range
        output = self.up_last(output)
        output = F.hardtanh(output, 0.0, 1.0)
        return output


if __name__ == "__main__":
    _ = YNet()
