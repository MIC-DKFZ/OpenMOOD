# Copyright (C) 2023-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch implementation of the EfficientAd model architecture.

This module contains the PyTorch implementation of the student, teacher and
autoencoder networks used in EfficientAd for fast and accurate anomaly detection.

The model consists of:
    - A pre-trained EfficientNet teacher network
    - A lightweight student network
    - Knowledge distillation training
    - Anomaly detection via feature comparison

Example:
    >>> import torch
    >>> model = EfficientAdModel()
    >>> model.eval()
    >>> input_tensor = torch.randn(32, 3, 256, 256)
    >>> output = model(input_tensor)
    >>> output.anomaly_map.shape
    torch.Size([32, 1, 256, 256])

Paper:
    "EfficientAd: Accurate Visual Anomaly Detection at
    Millisecond-Level Latencies"
    https://arxiv.org/pdf/2303.14535.pdf

See Also:
    :class:`anomalib.models.image.efficient_ad.lightning_model.EfficientAd`:
        Lightning implementation of the EfficientAd model.
"""

import logging
import math
from enum import Enum
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812
from torchvision import transforms

from anomalib.data import InferenceBatch

logger = logging.getLogger(__name__)

DEFAULT_ENCODER_CONFIG = {
    "n_stages": 4,
    "features_per_stage": [32, 64, 128, 256],
    "kernel_sizes": [[3, 3, 3]] * 4,
    "strides": [[1, 2, 2]] * 4,
    "n_blocks_per_stage": 1,
    "n_conv_per_stage_decoder": 2,
}


def imagenet_norm_batch(x: torch.Tensor) -> torch.Tensor:
    """Normalize batch of images using ImageNet mean and standard deviation.

    This function normalizes a batch of images using the standard ImageNet mean and
    standard deviation values. The normalization is done channel-wise.

    Args:
        x (torch.Tensor): Input batch tensor of shape ``(N, C, H, W)`` where
            ``N`` is batch size, ``C`` is number of channels (3 for RGB),
            ``H`` is height and ``W`` is width.

    Returns:
        torch.Tensor: Normalized batch tensor with same shape as input, where each
            channel is normalized using ImageNet statistics:
            - Red channel: mean=0.485, std=0.229
            - Green channel: mean=0.456, std=0.224
            - Blue channel: mean=0.406, std=0.225
    """
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None].to(x.device)
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None].to(x.device)
    return (x - mean) / std


def reduce_tensor_elems(tensor: torch.Tensor, m: int = 2**24) -> torch.Tensor:
    """Reduce the number of elements in a tensor by random sampling.

    This function flattens an n-dimensional tensor and randomly samples at most ``m``
    elements from it. This is used to handle the limitation of ``torch.quantile``
    operation which supports a maximum of 2^24 elements.

    Reference:
        https://github.com/pytorch/pytorch/blob/b9f81a483a7879cd3709fd26bcec5f1ee33577e6/aten/src/ATen/native/Sorting.cpp#L291

    Args:
        tensor (torch.Tensor): Input tensor of any shape from which elements will be
            sampled.
        m (int, optional): Maximum number of elements to sample. If the flattened
            tensor has more elements than ``m``, random sampling is performed.
            Defaults to ``2**24``.

    Returns:
        torch.Tensor: A flattened tensor containing at most ``m`` elements randomly
            sampled from the input tensor.

    Example:
        >>> import torch
        >>> tensor = torch.randn(1000, 1000)  # 1M elements
        >>> reduced = reduce_tensor_elems(tensor, m=1000)
        >>> reduced.shape
        torch.Size([1000])
    """
    tensor = torch.flatten(tensor)
    if len(tensor) > m:
        # select a random subset with m elements.
        perm = torch.randperm(len(tensor), device=tensor.device)
        idx = perm[:m]
        tensor = tensor[idx]
    return tensor


class EfficientAdModelSize(str, Enum):
    """Supported EfficientAd model sizes.

    The EfficientAd model comes in two sizes:
        - ``M`` (medium): Uses a larger architecture with more parameters
        - ``S`` (small): Uses a smaller architecture with fewer parameters

    Example:
        >>> from anomalib.models.image.efficient_ad.torch_model import (
        ...     EfficientAdModelSize
        ... )
        >>> model_size = EfficientAdModelSize.S
        >>> model_size
        <EfficientAdModelSize.S: 'small'>
        >>> model_size = EfficientAdModelSize.M
        >>> model_size
        <EfficientAdModelSize.M: 'medium'>
    """

    M = "medium"
    S = "small"


class SmallPatchDescriptionNetwork(nn.Module):
    """Small variant of the Patch Description Network.

    This network processes input images through a series of convolutional and pooling
    layers to extract patch-level features. It uses a smaller architecture compared
    to the medium variant.

    Args:
        out_channels (int): Number of output channels in the final convolution layer.
        padding (bool, optional): Whether to use padding in convolutional layers.
            Defaults to ``False``.

    Example:
        >>> import torch
        >>> from anomalib.models.image.efficient_ad.torch_model import (
        ...     SmallPatchDescriptionNetwork
        ... )
        >>> model = SmallPatchDescriptionNetwork(out_channels=384)
        >>> input_tensor = torch.randn(32, 3, 64, 64)
        >>> output = model(input_tensor)
        >>> output.shape
        torch.Size([32, 384, 8, 8])

    Note:
        The network applies ImageNet normalization to the input before processing.
    """

    def __init__(self, out_channels: int, padding: bool = False) -> None:
        super().__init__()
        pad_mult = 1 if padding else 0
        self.conv1 = nn.Conv2d(3, 128, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv2 = nn.Conv2d(128, 256, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1 * pad_mult)
        self.conv4 = nn.Conv2d(256, out_channels, kernel_size=4, stride=1, padding=0 * pad_mult)
        self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape ``(N, 3, H, W)``.

        Returns:
            torch.Tensor: Output feature maps of shape
                ``(N, out_channels, H', W')``, where ``H'`` and ``W'`` are
                determined by the network architecture and padding settings.
        """
        x = imagenet_norm_batch(x)
        x = F.relu(self.conv1(x))
        x = self.avgpool1(x)
        x = F.relu(self.conv2(x))
        x = self.avgpool2(x)
        x = F.relu(self.conv3(x))
        return self.conv4(x)


class MediumPatchDescriptionNetwork(nn.Module):
    """Medium-sized patch description network.

    This network processes input images through a series of convolutional and
    pooling layers to extract descriptive features from image patches.

    Args:
        out_channels (int): Number of output channels in the final convolution
            layer.
        padding (bool, optional): Whether to use padding in convolutional layers.
            Defaults to ``False``.

    Example:
        >>> import torch
        >>> from anomalib.models.image.efficient_ad.torch_model import (
        ...     MediumPatchDescriptionNetwork
        ... )
        >>> model = MediumPatchDescriptionNetwork(out_channels=384)
        >>> input_tensor = torch.randn(32, 3, 64, 64)
        >>> output = model(input_tensor)
        >>> output.shape
        torch.Size([32, 384, 8, 8])

    Note:
        The network applies ImageNet normalization to the input before
        processing.
    """

    def __init__(self, out_channels: int, padding: bool = False) -> None:
        super().__init__()
        pad_mult = 1 if padding else 0
        self.conv1 = nn.Conv2d(3, 256, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv2 = nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv3 = nn.Conv2d(512, 512, kernel_size=1, stride=1, padding=0 * pad_mult)
        self.conv4 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1 * pad_mult)
        self.conv5 = nn.Conv2d(512, out_channels, kernel_size=4, stride=1, padding=0 * pad_mult)
        self.conv6 = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0 * pad_mult)
        self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape ``(N, 3, H, W)``.

        Returns:
            torch.Tensor: Output feature maps of shape
                ``(N, out_channels, H', W')``, where ``H'`` and ``W'`` are
                determined by the network architecture and padding settings.
        """
        x = imagenet_norm_batch(x)
        x = F.relu(self.conv1(x))
        x = self.avgpool1(x)
        x = F.relu(self.conv2(x))
        x = self.avgpool2(x)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))
        return self.conv6(x)


class Encoder(nn.Module):
    """Encoder module for the autoencoder architecture.

    The encoder consists of 6 convolutional layers that progressively reduce the
    spatial dimensions while increasing the number of channels.

    Example:
        >>> import torch
        >>> from anomalib.models.image.efficient_ad.torch_model import Encoder
        >>> model = Encoder()
        >>> input_tensor = torch.randn(32, 3, 256, 256)
        >>> output = model(input_tensor)
        >>> output.shape
        torch.Size([32, 64, 1, 1])

    Note:
        The encoder uses ReLU activation after each convolutional layer except
        the last one.
    """

    def __init__(self) -> None:
        super().__init__()
        self.enconv1 = nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1)
        self.enconv2 = nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1)
        self.enconv3 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.enconv4 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.enconv5 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.enconv6 = nn.Conv2d(64, 64, kernel_size=8, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the encoder network.

        Args:
            x (torch.Tensor): Input tensor of shape ``(N, 3, H, W)``.

        Returns:
            torch.Tensor: Encoded features of shape ``(N, 64, H', W')``, where
                ``H'`` and ``W'`` are determined by the network architecture.
        """
        x = F.relu(self.enconv1(x))
        x = F.relu(self.enconv2(x))
        x = F.relu(self.enconv3(x))
        x = F.relu(self.enconv4(x))
        x = F.relu(self.enconv5(x))
        return self.enconv6(x)


class Decoder(nn.Module):
    """Decoder module for the autoencoder architecture.

    The decoder consists of 8 convolutional layers with upsampling that
    progressively increase spatial dimensions while maintaining or reducing
    channel dimensions.

    Args:
        out_channels (int): Number of output channels in final conv layer.
        padding (int): Whether to use padding in convolutional layers.

    Example:
        >>> import torch
        >>> from anomalib.models.image.efficient_ad.torch_model import Decoder
        >>> model = Decoder(out_channels=384, padding=True)
        >>> input_tensor = torch.randn(32, 64, 1, 1)
        >>> image_size = (256, 256)
        >>> output = model(input_tensor, image_size)
        >>> output.shape
        torch.Size([32, 384, 64, 64])

    Note:
        - Uses ReLU activation and dropout after most convolutional layers
        - Performs bilinear upsampling between conv layers to increase spatial
          dimensions
        - Final output size depends on ``padding`` parameter and input
          ``image_size``
    """

    def __init__(self, out_channels: int, padding: int, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.padding = padding
        # use ceil to match output shape of PDN
        self.deconv1 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv2 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv3 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv4 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv5 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv6 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv7 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.deconv8 = nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)
        self.dropout1 = nn.Dropout(p=0.2)
        self.dropout2 = nn.Dropout(p=0.2)
        self.dropout3 = nn.Dropout(p=0.2)
        self.dropout4 = nn.Dropout(p=0.2)
        self.dropout5 = nn.Dropout(p=0.2)
        self.dropout6 = nn.Dropout(p=0.2)

    def forward(self, x: torch.Tensor, image_size: tuple[int, int] | torch.Size) -> torch.Tensor:
        """Perform a forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape ``(N, 64, H, W)``.
            image_size (tuple[int, int] | torch.Size): Target output size
                ``(H, W)``.

        Returns:
            torch.Tensor: Decoded features of shape
                ``(N, out_channels, H', W')``, where ``H'`` and ``W'`` are
                determined by the network architecture and padding settings.
        """
        last_upsample = (
            math.ceil(image_size[0] / 4) if self.padding else math.ceil(image_size[0] / 4) - 8,
            math.ceil(image_size[1] / 4) if self.padding else math.ceil(image_size[1] / 4) - 8,
        )
        x = F.interpolate(x, size=(image_size[0] // 64 - 1, image_size[1] // 64 - 1), mode="bilinear")
        x = F.relu(self.deconv1(x))
        x = self.dropout1(x)
        x = F.interpolate(x, size=(image_size[0] // 32, image_size[1] // 32), mode="bilinear")
        x = F.relu(self.deconv2(x))
        x = self.dropout2(x)
        x = F.interpolate(x, size=(image_size[0] // 16 - 1, image_size[1] // 16 - 1), mode="bilinear")
        x = F.relu(self.deconv3(x))
        x = self.dropout3(x)
        x = F.interpolate(x, size=(image_size[0] // 8, image_size[1] // 8), mode="bilinear")
        x = F.relu(self.deconv4(x))
        x = self.dropout4(x)
        x = F.interpolate(x, size=(image_size[0] // 4 - 1, image_size[1] // 4 - 1), mode="bilinear")
        x = F.relu(self.deconv5(x))
        x = self.dropout5(x)
        x = F.interpolate(x, size=(image_size[0] // 2 - 1, image_size[1] // 2 - 1), mode="bilinear")
        x = F.relu(self.deconv6(x))
        x = self.dropout6(x)
        x = F.interpolate(x, size=last_upsample, mode="bilinear")
        x = F.relu(self.deconv7(x))
        return self.deconv8(x)


class AutoEncoder(nn.Module):
    """EfficientAd Autoencoder.

    The autoencoder consists of an encoder and decoder network. The encoder extracts features
    from the input image which are then reconstructed by the decoder.

    Args:
        out_channels (int): Number of convolution output channels in the decoder.
        padding (int): Whether to use padding in convolutional layers.
        *args: Variable length argument list passed to parent class.
        **kwargs: Arbitrary keyword arguments passed to parent class.

    Example:
        >>> from torch import randn
        >>> autoencoder = AutoEncoder(out_channels=384, padding=True)
        >>> input_tensor = randn(32, 3, 256, 256)
        >>> output = autoencoder(input_tensor, image_size=(256, 256))
        >>> output.shape
        torch.Size([32, 384, 64, 64])

    Note:
        The input images are normalized using ImageNet statistics before being passed
        through the encoder.
    """

    def __init__(self, out_channels: int, padding: int, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.encoder = Encoder()
        self.decoder = Decoder(out_channels, padding)

    def forward(self, x: torch.Tensor, image_size: tuple[int, int] | torch.Size) -> torch.Tensor:
        """Forward pass through the autoencoder.

        Args:
            x (torch.Tensor): Input tensor of shape ``(N, C, H, W)``.
            image_size (tuple[int, int] | torch.Size): Target output size ``(H, W)``.

        Returns:
            torch.Tensor: Reconstructed features of shape ``(N, out_channels, H', W')``,
                where ``H'`` and ``W'`` are determined by the decoder architecture and
                padding settings.
        """
        x = imagenet_norm_batch(x)
        x = self.encoder(x)
        return self.decoder(x, image_size)


class AutoEncoder3D(nn.Module):
    """3D EfficientAd Autoencoder.

    The autoencoder consists of an encoder and decoder network for 3D volumetric data.

    Args:
        out_channels (int): Number of convolution output channels in the decoder.
        padding (int): Whether to use padding in convolutional layers.
        in_channels (int): Number of input channels. Defaults to 3.
        sizes (tuple[int, ...]): Grid edge of each decoder stage, see :class:`Decoder3D`.
    """

    def __init__(
        self, out_channels: int, padding: int, in_channels: int = 3, sizes: tuple[int, ...] = (2, 4, 8, 16, 16)
    ) -> None:
        super().__init__()
        self.padding = padding
        self.encoder = Encoder3D(in_channels=in_channels)
        self.decoder = Decoder3D(out_channels, padding, sizes)

    def forward(self, x: torch.Tensor, volume_size: tuple[int, int, int] | torch.Size) -> torch.Tensor:
        """Forward pass through the 3D autoencoder.

        Args:
            x (torch.Tensor): Input tensor of shape ``(N, C, D, H, W)``.
            volume_size (tuple[int, int, int] | torch.Size): Target volume size ``(D, H, W)``.

        Returns:
            torch.Tensor: Reconstructed features.
        """
        x = self.encoder(x)
        return self.decoder(x, volume_size)


class Encoder3D(nn.Module):
    """The paper's autoencoder encoder in 3D: a global bottleneck.

    Five stride-2 convolutions and a final 4^3 convolution compress a 128^3 volume into one 64-dim vector (larger
    volumes are averaged to it), so the autoencoder cannot reproduce local anomalies, as in EfficientAd's design.

    Args:
        in_channels (int): Number of input channels.
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        channels = [in_channels, 32, 32, 64, 64, 64]
        layers: list[nn.Module] = []
        for c_in, c_out in zip(channels, channels[1:], strict=False):
            layers += [nn.Conv3d(c_in, c_out, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers, nn.Conv3d(64, 64, kernel_size=4))  # no norm layers, as in the paper

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(N, C, D, H, W)`` volumes into ``(N, 64, 1, 1, 1)``."""
        return F.adaptive_avg_pool3d(self.net(x), 1)


class Decoder3D(nn.Module):
    """The paper's autoencoder decoder in 3D.

    Alternates trilinear upsampling and 3^3 convolutions (ReLU, dropout 0.2) from the 1^3 bottleneck up to a 16^3
    grid (the last of ``sizes``) and projects to the teacher's channels; the caller interpolates to the teacher's
    token grid.

    Args:
        out_channels (int): Number of output channels in final conv layer.
        padding (int): Unused in 3D (kept for the 2D signature).
        sizes (tuple[int, ...]): Grid edge after each upsampling step. Defaults to ``(2, 4, 8, 16, 16)``.
    """

    def __init__(self, out_channels: int, padding: int, sizes: tuple[int, ...] = (2, 4, 8, 16, 16)) -> None:
        super().__init__()
        self.padding = padding
        self.sizes = sizes
        self.convs = nn.ModuleList(nn.Conv3d(64, 64, kernel_size=3, padding=1) for _ in self.sizes)
        self.dropout = nn.Dropout(p=0.2)
        self.fin_out = nn.Conv3d(64, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, volume_size: tuple[int, int, int] | torch.Size) -> torch.Tensor:
        """Decode ``(N, 64, 1, 1, 1)`` into ``(N, out_channels, s, s, s)``, ``s = sizes[-1]`` (default 16)."""
        del volume_size
        for size, conv in zip(self.sizes, self.convs, strict=True):
            x = self.dropout(F.relu(conv(F.interpolate(x, size=(size,) * 3, mode="trilinear"))))
        return self.fin_out(x)


class PDN3D(nn.Module):
    """Lightweight 4-layer 3D Patch Description Network (student) replacing 300M+ scratch ViTs."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        hid = min(256, max(128, out_channels // 2))
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, 128, kernel_size=4, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool3d(kernel_size=2, stride=2),
            nn.Conv3d(128, hid, kernel_size=4, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool3d(kernel_size=2, stride=2),
            nn.Conv3d(hid, hid, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(hid, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _match_grid_3d(feat: torch.Tensor, target_grid: tuple[int, int, int] | torch.Size) -> torch.Tensor:
    """Match 5D tensor spatial shape to ``target_grid`` cleanly."""
    if feat.shape[-3:] == tuple(target_grid):
        return feat
    if all(s >= t for s, t in zip(feat.shape[-3:], target_grid, strict=True)):
        return F.adaptive_avg_pool3d(feat, target_grid)
    return F.interpolate(feat, size=target_grid, mode="trilinear", align_corners=False)


class EfficientAdModel(nn.Module):
    """EfficientAd model.

    The EfficientAd model consists of a teacher and student network for anomaly
    detection. The teacher network is pre-trained and frozen, while the student
    network is trained to match the teacher's outputs.

    Args:
        encoder_name (str | None): Name of 3D encoder for volumetric data.
            Options: ``"primus"``, ``"residual_unet"``. Defaults to ``None``.
        input_channels (int): Number of input channels (e.g., 1 for CT/MRI).
            Defaults to ``3``.
        encoder_config (dict[str, Any] | None): Configuration for 3D encoder.
            Defaults to ``None``.
        teacher_out_channels (int): Number of convolution output channels of the
            pre-trained teacher model.
            Defaults to ``384``.
        model_size (EfficientAdModelSize): Size of student and teacher model.
            Defaults to ``EfficientAdModelSize.S``.
        padding (bool): Whether to use padding in convolutional layers.
            Defaults to ``False``.
        pad_maps (bool): Whether to pad output anomaly maps when ``padding=False``
            to match size of padded case. Only relevant if ``padding=False``.
            Defaults to ``True``.

    Example:
        >>> from anomalib.models.image.efficient_ad.torch_model import (
        ...     EfficientAdModel,
        ... )
        >>> model = EfficientAdModel()
        >>> model.eval()
        >>> input_tensor = torch.randn(32, 3, 256, 256)
        >>> output = model(input_tensor)
        >>> output.anomaly_map.shape
        torch.Size([32, 1, 256, 256])

    Notes:
        The model uses a student-teacher architecture where:
        - Teacher network is pre-trained and frozen
        - Student network learns to match teacher outputs
        - Autoencoder provides additional feature extraction
        - Anomaly scores are computed from student-teacher differences
    """

    def __init__(
        self,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
        teacher_out_channels: int = 384,
        model_size: EfficientAdModelSize = EfficientAdModelSize.S,
        padding: bool = False,
        pad_maps: bool = True,
    ) -> None:
        super().__init__()

        self.encoder_name = encoder_name
        self.input_channels = input_channels
        self.encoder_config = encoder_config or {}
        self.use_3d_encoder = encoder_name is not None
        self.pad_maps = pad_maps

        if self.use_3d_encoder:
            self._init_3d_components(teacher_out_channels, model_size, padding)
        else:
            self._init_2d_components(teacher_out_channels, model_size, padding)

        self.use_2d_student = not self.use_3d_encoder

    def _init_3d_components(self, teacher_out_channels: int, model_size: EfficientAdModelSize, padding: bool) -> None:
        """Initialize 3D components for volumetric data."""
        from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor

        vol_config = dict(self.encoder_config) if self.encoder_config else {}
        vol_config.setdefault("aggregation", "3d")

        n_stages = len(self.encoder_config.get("features_per_stage", [32, 64, 128, 256])) if self.encoder_config else 4
        target_layer = f"layer{n_stages - 1}"
        ae_sizes = (2, 4, 8, 16, 16)
        if self.encoder_name == "resencl":
            # CNN pyramid: the paper's teacher (PDN) outputs stride-4 features, so the target is the stride-4 layer1
            # (layer3, stride 16, also has a constant channel that breaks the channel normalisation), and the AE
            # decodes to that grid (32^3 at 128^3) as the paper's AE decodes to the teacher's
            target_layer, ae_sizes = "layer1", (2, 4, 8, 16, 32, 32)

        encoder_channels = self.encoder_config.get("features_per_stage", [32, 64, 128, 256])[n_stages - 1]

        self.teacher = VolumetricFeatureExtractor(
            encoder_name=self.encoder_name,
            input_channels=self.input_channels,
            output_channels=encoder_channels,
            encoder_config=vol_config,
            layers=[target_layer],
        )
        # A pretrained encoder (e.g. SPECTRE) fixes its own channel count.
        encoder_channels = self.teacher.out_dims[0]
        # Lightweight 4-layer 3D PDN student (keeps memory/compute tiny and prevents ViT overfitting on normals).
        self.student = PDN3D(in_channels=self.input_channels, out_channels=encoder_channels * 2)
        self.student_proj = nn.Identity()
        self.ae = AutoEncoder3D(
            out_channels=encoder_channels, padding=padding, in_channels=self.input_channels, sizes=ae_sizes
        )
        self.teacher_out_channels: int = encoder_channels

        self.mean_std: nn.ParameterDict = nn.ParameterDict(
            {
                "mean": torch.zeros((1, self.teacher_out_channels, 1, 1, 1)),
                "std": torch.zeros((1, self.teacher_out_channels, 1, 1, 1)),
            },
        )

        self.quantiles: nn.ParameterDict = nn.ParameterDict(
            {
                "qa_st": torch.tensor(0.0),
                "qb_st": torch.tensor(0.0),
                "qa_ae": torch.tensor(0.0),
                "qb_ae": torch.tensor(0.0),
            },
        )

    def _init_2d_components(self, teacher_out_channels: int, model_size: EfficientAdModelSize, padding: bool) -> None:
        """Initialize 2D components for image data."""
        self.teacher: MediumPatchDescriptionNetwork | SmallPatchDescriptionNetwork
        self.student: MediumPatchDescriptionNetwork | SmallPatchDescriptionNetwork

        if model_size == EfficientAdModelSize.M:
            self.teacher = MediumPatchDescriptionNetwork(out_channels=teacher_out_channels, padding=padding).eval()
            self.student = MediumPatchDescriptionNetwork(out_channels=teacher_out_channels * 2, padding=padding)

        elif model_size == EfficientAdModelSize.S:
            self.teacher = SmallPatchDescriptionNetwork(out_channels=teacher_out_channels, padding=padding).eval()
            self.student = SmallPatchDescriptionNetwork(out_channels=teacher_out_channels * 2, padding=padding)

        else:
            msg = f"Unknown model size {model_size}"
            raise ValueError(msg)

        self.ae: AutoEncoder = AutoEncoder(out_channels=teacher_out_channels, padding=padding)
        self.teacher_out_channels: int = teacher_out_channels

        self.mean_std: nn.ParameterDict = nn.ParameterDict(
            {
                "mean": torch.zeros((1, self.teacher_out_channels, 1, 1)),
                "std": torch.zeros((1, self.teacher_out_channels, 1, 1)),
            },
        )

        self.quantiles: nn.ParameterDict = nn.ParameterDict(
            {
                "qa_st": torch.tensor(0.0),
                "qb_st": torch.tensor(0.0),
                "qa_ae": torch.tensor(0.0),
                "qb_ae": torch.tensor(0.0),
            },
        )

    @staticmethod
    def is_set(p_dic: nn.ParameterDict) -> bool:
        """Check if any parameters in the dictionary are non-zero.

        Args:
            p_dic (nn.ParameterDict): Parameter dictionary to check.

        Returns:
            bool: ``True`` if any parameter is non-zero, ``False`` otherwise.
        """
        return any(value.sum() != 0 for _, value in p_dic.items())

    @staticmethod
    def choose_random_aug_image(image: torch.Tensor) -> torch.Tensor:
        """Apply random augmentation to input image.

        Randomly selects and applies one of: brightness, contrast or saturation
        adjustment with coefficient sampled from U(0.8, 1.2).

        Args:
            image (torch.Tensor): Input image tensor (2D or 3D).

        Returns:
            torch.Tensor: Augmented image tensor.
        """
        transform_functions = [
            transforms.functional.adjust_brightness,
            transforms.functional.adjust_contrast,
            transforms.functional.adjust_saturation,
        ]
        coefficient = torch.FloatTensor(1).uniform_(0.8, 1.2).item()
        idx = int(torch.randint(0, len(transform_functions), (1,)).item())
        transform_function = transform_functions[idx]

        if image.ndim == 5:
            b, _c, d, h, w = image.shape
            grid = (max(2, d // 16), max(2, h // 16), max(2, w // 16))
            blend = F.interpolate(
                torch.rand(b, 1, *grid, device=image.device),
                size=(d, h, w),
                mode="trilinear",
                align_corners=False,
            )
            gamma = float(torch.empty(1, device=image.device).uniform_(0.6, 1.6).item())
            fg = (image > 0).float()
            local_gamma = image.clamp_min(0.0) ** gamma
            noise = 0.08 * torch.randn_like(image)
            return image * (1.0 - blend * fg) + (local_gamma + noise) * (blend * fg)
        return transform_function(image, coefficient)

    def forward(
        self,
        batch: torch.Tensor,
        batch_imagenet: torch.Tensor | None = None,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | InferenceBatch:
        """Forward pass through the model.

        Args:
            batch (torch.Tensor): Input batch of images or volumes.
            batch_imagenet (torch.Tensor | None): Optional batch of ImageNet
                images for training. Defaults to ``None``.
            normalize (bool): Whether to normalize anomaly maps.
                Defaults to ``True``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | InferenceBatch:
                If training:
                    - Loss components (student-teacher, autoencoder,
                      student-autoencoder)
                If inference:
                    - Batch containing anomaly maps and scores
        """
        if self.use_3d_encoder:
            return self._forward_3d(batch, batch_imagenet, normalize)

        student_output, distance_st = self.compute_student_teacher_distance(batch)
        if self.training:
            return self.compute_losses(batch, batch_imagenet, distance_st)

        map_st, map_stae = self.compute_maps(batch, student_output, distance_st, normalize)
        anomaly_map = 0.5 * map_st + 0.5 * map_stae
        pred_score = torch.amax(anomaly_map, dim=(-2, -1))
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)

    def _forward_3d(
        self,
        batch: torch.Tensor,
        batch_imagenet: torch.Tensor | None = None,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | InferenceBatch:
        """Forward pass for 3D volumetric input."""
        with torch.no_grad():
            teacher_features = self.teacher(batch)
            if isinstance(teacher_features, dict):
                teacher_output = next(iter(teacher_features.values()))
            else:
                teacher_output = teacher_features
            if self.is_set(self.mean_std):
                teacher_output = (teacher_output - self.mean_std["mean"]) / self.mean_std["std"]

        student_features = self.student(batch)
        if isinstance(student_features, dict):
            student_output = next(iter(student_features.values()))
        else:
            student_output = student_features
        student_output = self.student_proj(student_output)
        if teacher_output.ndim == 5:
            student_output = _match_grid_3d(student_output, teacher_output.shape[-3:])

        if teacher_output.ndim == 5:
            c = teacher_output.shape[1]
            teacher_output_2d = teacher_output.reshape(teacher_output.shape[0], c, -1)
            student_output_2d = student_output.reshape(student_output.shape[0], student_output.shape[1], -1)
            distance_st = torch.pow(teacher_output_2d - student_output_2d[:, :c, :], 2)
            distance_st = distance_st.reshape(distance_st.shape[0], distance_st.shape[1], *teacher_output.shape[2:])
        elif teacher_output.ndim == 2:
            c = teacher_output.shape[1]
            student_teacher = student_output[:, :c]
            distance_st = torch.pow(teacher_output - student_teacher, 2)
        else:
            distance_st = torch.pow(teacher_output - student_output[:, : self.teacher_out_channels, :, :], 2)

        if self.training:
            return self._compute_losses_3d(batch, batch_imagenet, distance_st, teacher_output, student_output)

        map_st, map_stae = self._compute_maps_3d(batch, student_output, distance_st, normalize)
        anomaly_map = 0.5 * map_st + 0.5 * map_stae
        pred_score = torch.amax(anomaly_map, dim=(-2, -3, -1))
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)

    def _compute_losses_3d(
        self,
        batch: torch.Tensor,
        batch_imagenet: torch.Tensor,
        distance_st: torch.Tensor,
        teacher_output: torch.Tensor,
        student_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute training losses for 3D input."""
        distance_st_flat = distance_st.reshape(-1)
        distance_st_flat = reduce_tensor_elems(distance_st_flat)
        d_hard = torch.quantile(distance_st_flat, 0.999)
        loss_hard = torch.mean(distance_st_flat[distance_st_flat >= d_hard])

        # Synthetic 3D OOD penalty (block-permuted volume + noise) when batch_imagenet is None
        if batch_imagenet is not None:
            ood = F.interpolate(batch_imagenet.mean(1, keepdim=True)[:, :, None], size=batch.shape[-3:], mode="trilinear")
            if ood.shape[1] != batch.shape[1]:
                ood = ood.repeat(1, batch.shape[1], 1, 1, 1)
        else:
            b, c, d, h, w = batch.shape
            kd, kh, kw = min(4, d), min(4, h), min(4, w)
            dd, hh, ww = (d // kd) * kd, (h // kh) * kh, (w // kw) * kw
            ood = batch[:, :, :dd, :hh, :ww].reshape(b, c, kd, dd // kd, kh, hh // kh, kw, ww // kw)
            perm_d = torch.randperm(kd, device=batch.device)
            perm_h = torch.randperm(kh, device=batch.device)
            perm_w = torch.randperm(kw, device=batch.device)
            ood = ood[:, :, perm_d][:, :, :, :, perm_h][:, :, :, :, :, :, perm_w].reshape(b, c, dd, hh, ww)
            if ood.shape[-3:] != (d, h, w):
                ood = F.interpolate(ood, size=(d, h, w), mode="trilinear", align_corners=False)
            ood = (ood + 0.1 * torch.randn_like(ood)).clamp(0.0, 1.0)
        ood_features = self.student(ood)
        ood_output = next(iter(ood_features.values())) if isinstance(ood_features, dict) else ood_features
        loss_penalty = torch.mean(self.student_proj(ood_output)[:, : self.teacher_out_channels] ** 2)
        loss_st = loss_hard + loss_penalty

        aug_img = self.choose_random_aug_image(batch)
        ae_output_aug = self.ae(aug_img, batch.shape[-3:])

        with torch.no_grad():
            teacher_features_aug = self.teacher(aug_img)
            if isinstance(teacher_features_aug, dict):
                teacher_output_aug = next(iter(teacher_features_aug.values()))
            else:
                teacher_output_aug = teacher_features_aug
            if self.is_set(self.mean_std):
                teacher_output_aug = (teacher_output_aug - self.mean_std["mean"]) / self.mean_std["std"]

        if ae_output_aug.shape[-3:] != teacher_output_aug.shape[-3:]:
            # AE works at 1/8 resolution; ViT teachers (e.g. SPECTRE) use a different token grid
            ae_output_aug = F.interpolate(ae_output_aug, size=teacher_output_aug.shape[-3:], mode="trilinear")

        student_features_aug = self.student(aug_img)
        if isinstance(student_features_aug, dict):
            student_output_ae_aug = next(iter(student_features_aug.values()))
        else:
            student_output_ae_aug = student_features_aug
        student_output_ae_aug = self.student_proj(student_output_ae_aug)
        if teacher_output_aug.ndim == 5:
            student_output_ae_aug = _match_grid_3d(student_output_ae_aug, teacher_output_aug.shape[-3:])

        if teacher_output_aug.ndim == 5:
            c = teacher_output_aug.shape[1]
            teacher_aug_2d = teacher_output_aug.reshape(teacher_output_aug.shape[0], c, -1)
            ae_output_2d = ae_output_aug.reshape(ae_output_aug.shape[0], c, -1)
            student_2d = student_output_ae_aug.reshape(student_output_ae_aug.shape[0], student_output_ae_aug.shape[1], -1)
            distance_ae = torch.pow(teacher_aug_2d - ae_output_2d[:, :c, :], 2)
            distance_stae = torch.pow(ae_output_2d - student_2d[:, self.teacher_out_channels:, :], 2)
        else:
            distance_ae = torch.pow(teacher_output_aug - ae_output_aug, 2)
            distance_stae = torch.pow(ae_output_aug - student_output_ae_aug[:, self.teacher_out_channels :, :, :], 2)

        loss_ae = torch.mean(distance_ae)
        loss_stae = torch.mean(distance_stae)
        return (loss_st, loss_ae, loss_stae)

    def _compute_distance_3d(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute student output and teacher-student distance for 3D input."""
        with torch.no_grad():
            teacher_features = self.teacher(batch)
            if isinstance(teacher_features, dict):
                teacher_output = next(iter(teacher_features.values()))
            else:
                teacher_output = teacher_features
            if self.is_set(self.mean_std):
                teacher_output = (teacher_output - self.mean_std["mean"]) / self.mean_std["std"]

        student_features = self.student(batch)
        if isinstance(student_features, dict):
            student_output = next(iter(student_features.values()))
        else:
            student_output = student_features
        student_output = self.student_proj(student_output)
        if teacher_output.ndim == 5:
            student_output = _match_grid_3d(student_output, teacher_output.shape[-3:])

        c = teacher_output.shape[1]
        teacher_2d = teacher_output.reshape(teacher_output.shape[0], c, -1)
        student_2d = student_output.reshape(student_output.shape[0], student_output.shape[1], -1)
        distance_st = torch.pow(teacher_2d - student_2d[:, :c, :], 2)
        distance_st = distance_st.reshape(distance_st.shape[0], c, *teacher_output.shape[2:])
        return student_output, distance_st

    def _compute_maps_3d(
        self,
        batch: torch.Tensor,
        student_output: torch.Tensor,
        distance_st: torch.Tensor,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute anomaly maps for 3D input."""
        volume_size = batch.shape[-3:]
        with torch.no_grad():
            ae_output = self.ae(batch, volume_size)

            map_st = torch.mean(distance_st, dim=1, keepdim=True)

            if student_output.ndim == 5:
                c = self.teacher_out_channels
                # Compare on the student's feature grid (as in training); only the 1-channel map is
                # upsampled below, so wide teachers (SPECTRE: 1080 ch) don't blow up memory.
                grid = student_output.shape[-3:]
                if ae_output.shape[-3:] != grid:
                    ae_output = F.interpolate(ae_output.float(), size=grid, mode="trilinear")
                map_stae = torch.mean((ae_output - student_output[:, c:]) ** 2, dim=1, keepdim=True)
            else:
                c = self.teacher_out_channels
                ae_flat = ae_output.reshape(ae_output.shape[0], c, -1)
                student_ae = student_output[:, c:].reshape(ae_output.shape[0], -1, c).transpose(1, 2)
                map_stae = torch.mean((ae_flat - student_ae) ** 2, dim=-1).unsqueeze(1)
                map_stae = map_stae.reshape(map_stae.shape[0], 1, *volume_size)

        if self.pad_maps and map_st.ndim == 4:
            map_st = F.pad(map_st, (4, 4, 4, 4))
            map_stae = F.pad(map_stae, (4, 4, 4, 4))
        map_st = F.interpolate(map_st, size=volume_size, mode="trilinear")
        map_stae = F.interpolate(map_stae, size=volume_size, mode="trilinear")

        if self.is_set(self.quantiles) and normalize:
            map_st = 0.1 * (map_st - self.quantiles["qa_st"]) / (self.quantiles["qb_st"] - self.quantiles["qa_st"]).clamp_min(1e-6)
            map_stae = 0.1 * (map_stae - self.quantiles["qa_ae"]) / (self.quantiles["qb_ae"] - self.quantiles["qa_ae"]).clamp_min(1e-6)
        return map_st, map_stae

    def compute_student_teacher_distance(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the student-teacher distance vectors.

        Args:
            batch (torch.Tensor): Input batch of images.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - Student network output features
                - Squared distance between normalized teacher and student features
        """
        with torch.no_grad():
            teacher_output = self.teacher(batch)
            if self.is_set(self.mean_std):
                teacher_output = (teacher_output - self.mean_std["mean"]) / self.mean_std["std"]

        student_output = self.student(batch)
        distance_st = torch.pow(teacher_output - student_output[:, : self.teacher_out_channels, :, :], 2)
        return student_output, distance_st

    def compute_losses(
        self,
        batch: torch.Tensor,
        batch_imagenet: torch.Tensor,
        distance_st: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute training losses.

        Computes three loss components:
        - Student-teacher loss (hard examples + ImageNet penalty)
        - Autoencoder reconstruction loss
        - Student-autoencoder consistency loss

        Args:
            batch (torch.Tensor): Input batch of images.
            batch_imagenet (torch.Tensor): Batch of ImageNet images.
            distance_st (torch.Tensor): Student-teacher distances.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - Student-teacher loss
                - Autoencoder loss
                - Student-autoencoder loss
        """
        # Student loss
        distance_st = reduce_tensor_elems(distance_st)
        d_hard = torch.quantile(distance_st, 0.999)
        loss_hard = torch.mean(distance_st[distance_st >= d_hard])
        student_output_penalty = self.student(batch_imagenet)[:, : self.teacher_out_channels, :, :]
        loss_penalty = torch.mean(student_output_penalty**2)
        loss_st = loss_hard + loss_penalty

        # Autoencoder and Student AE Loss
        aug_img = self.choose_random_aug_image(batch)
        ae_output_aug = self.ae(aug_img, batch.shape[-2:])

        with torch.no_grad():
            teacher_output_aug = self.teacher(aug_img)
            if self.is_set(self.mean_std):
                teacher_output_aug = (teacher_output_aug - self.mean_std["mean"]) / self.mean_std["std"]

        student_output_ae_aug = self.student(aug_img)[:, self.teacher_out_channels :, :, :]

        distance_ae = torch.pow(teacher_output_aug - ae_output_aug, 2)
        distance_stae = torch.pow(ae_output_aug - student_output_ae_aug, 2)

        loss_ae = torch.mean(distance_ae)
        loss_stae = torch.mean(distance_stae)
        return (loss_st, loss_ae, loss_stae)

    def compute_maps(
        self,
        batch: torch.Tensor,
        student_output: torch.Tensor,
        distance_st: torch.Tensor,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute anomaly maps from model outputs.

        Args:
            batch (torch.Tensor): Input batch of images.
            student_output (torch.Tensor): Student network output features.
            distance_st (torch.Tensor): Student-teacher distances.
            normalize (bool): Whether to normalize maps with pre-computed
                quantiles. Defaults to ``True``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - Student-teacher anomaly map
                - Student-autoencoder anomaly map
        """
        image_size = batch.shape[-2:]
        # Eval mode.
        with torch.no_grad():
            ae_output = self.ae(batch, image_size)

            map_st = torch.mean(distance_st, dim=1, keepdim=True)
            map_stae = torch.mean(
                (ae_output - student_output[:, self.teacher_out_channels :]) ** 2,
                dim=1,
                keepdim=True,
            )

        if self.pad_maps:
            map_st = F.pad(map_st, (4, 4, 4, 4))
            map_stae = F.pad(map_stae, (4, 4, 4, 4))
        map_st = F.interpolate(map_st, size=image_size, mode="bilinear")
        map_stae = F.interpolate(map_stae, size=image_size, mode="bilinear")

        if self.is_set(self.quantiles) and normalize:
            map_st = 0.1 * (map_st - self.quantiles["qa_st"]) / (self.quantiles["qb_st"] - self.quantiles["qa_st"]).clamp_min(1e-6)
            map_stae = 0.1 * (map_stae - self.quantiles["qa_ae"]) / (self.quantiles["qb_ae"] - self.quantiles["qa_ae"]).clamp_min(1e-6)
        return map_st, map_stae

    def get_maps(self, batch: torch.Tensor, normalize: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute anomaly maps for a batch of images.

        Convenience method that combines distance computation and map generation.

        Args:
            batch (torch.Tensor): Input batch of images.
            normalize (bool): Whether to normalize maps. Defaults to ``False``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - Student-teacher anomaly map
                - Student-autoencoder anomaly map
        """
        if self.use_3d_encoder:
            if batch.ndim == 4:
                batch = batch.unsqueeze(0)
            map_st, map_stae = self._compute_maps_3d(batch, *self._compute_distance_3d(batch), normalize)
            return map_st, map_stae
        student_output, distance_st = self.compute_student_teacher_distance(batch)
        return self.compute_maps(batch, student_output, distance_st, normalize)
