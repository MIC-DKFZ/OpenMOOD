# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Torch Implementation of the CFA Model.

CFA: Coupled-hypersphere-based Feature Adaptation for Target-Oriented Anomaly
Localization.

This module provides the PyTorch implementation of the CFA model for anomaly
detection and localization. The model learns discriminative features by adapting
them to coupled hyperspheres in the feature space.

The model consists of:
    - A backbone CNN feature extractor
    - A descriptor network that generates target-oriented features
    - A memory bank that stores prototypical normal features
    - An anomaly map generator for localization

Paper: https://arxiv.org/abs/2206.04325

Example:
    >>> import torch
    >>> from anomalib.models.image.cfa.torch_model import CfaModel
    >>> # Initialize model
    >>> model = CfaModel(
    ...     backbone="resnet18",
    ...     gamma_c=1,
    ...     gamma_d=1,
    ...     num_nearest_neighbors=3,
    ...     num_hard_negative_features=3,
    ...     radius=0.5
    ... )
    >>> # Forward pass
    >>> x = torch.randn(32, 3, 256, 256)
    >>> predictions = model(x)
"""

import torch
import torchvision
from einops import rearrange
from sklearn.cluster import KMeans
from torch import nn
from torch.fx.graph_module import GraphModule
from torch.nn import functional as F  # noqa: N812
from torch.nn.common_types import _size_2_t
from torch.utils.data import DataLoader
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm

from typing import Any

from anomalib.data import InferenceBatch
from anomalib.models.components import DynamicBufferMixin

from .anomaly_map import AnomalyMapGenerator

SUPPORTED_BACKBONES = ("vgg19_bn", "resnet18", "wide_resnet50_2", "efficientnet_b5")


def get_return_nodes(backbone: str) -> list[str]:
    """Get the return nodes for feature extraction from a backbone network.

    Args:
        backbone (str): Name of the backbone CNN. Must be one of
            ``{"resnet18", "wide_resnet50_2", "vgg19_bn", "efficientnet_b5"}``.

    Raises:
        NotImplementedError: If ``backbone`` is "efficientnet_b5".
        ValueError: If ``backbone`` is not one of the supported backbones.

    Returns:
        list[str]: List of layer names to extract features from.

    Example:
        >>> nodes = get_return_nodes("resnet18")
        >>> print(nodes)
        ['layer1', 'layer2', 'layer3']
    """
    if backbone == "efficientnet_b5":
        msg = "EfficientNet feature extractor has not implemented yet."
        raise NotImplementedError(msg)

    return_nodes: list[str]
    if backbone in {"resnet18", "wide_resnet50_2"}:
        return_nodes = ["layer1", "layer2", "layer3"]
    elif backbone == "vgg19_bn":
        return_nodes = ["features.25", "features.38", "features.52"]
    else:
        msg = f"Backbone {backbone} is not supported. Supported backbones are {SUPPORTED_BACKBONES}."
        raise ValueError(msg)
    return return_nodes


# TODO(samet-akcay): Replace this with the new torchfx feature extractor.
# CVS-122673
def get_feature_extractor(backbone: str, return_nodes: list[str]) -> GraphModule:
    """Create a feature extractor from a backbone CNN.

    Args:
        backbone (str): Name of the backbone CNN network.
        return_nodes (list[str]): List of layer names to extract features from.

    Raises:
        NotImplementedError: When ``backbone`` is efficientnet_b5.
        ValueError: When ``backbone`` is not supported.

    Returns:
        GraphModule: Feature extractor module.

    Example:
        >>> nodes = ["layer1", "layer2", "layer3"]
        >>> extractor = get_feature_extractor("resnet18", nodes)
        >>> x = torch.randn(1, 3, 224, 224)
        >>> features = extractor(x)
    """
    model = getattr(torchvision.models, backbone)(pretrained=True)
    feature_extractor = create_feature_extractor(model=model, return_nodes=return_nodes)
    feature_extractor.eval()

    return feature_extractor


class CfaModel(DynamicBufferMixin):
    """Torch implementation of the CFA Model.

    The model learns discriminative features by adapting them to coupled
    hyperspheres in the feature space. It uses a teacher-student architecture
    where the teacher network extracts features from normal samples to guide the
    student network.

    Args:
        backbone (str): Name of the backbone CNN network.
        gamma_c (int): Weight for centroid loss.
        gamma_d (int): Weight for distance loss.
        num_nearest_neighbors (int): Number of nearest neighbors for score
            computation.
        num_hard_negative_features (int): Number of hard negative features to use.
        radius (float): Initial radius of the hypersphere decision boundary.

    Example:
        >>> model = CfaModel(
        ...     backbone="resnet18",
        ...     gamma_c=1,
        ...     gamma_d=1,
        ...     num_nearest_neighbors=3,
        ...     num_hard_negative_features=3,
        ...     radius=0.5
        ... )
    """

    def __init__(
        self,
        backbone: str,
        gamma_c: int,
        gamma_d: int,
        num_nearest_neighbors: int,
        num_hard_negative_features: int,
        radius: float,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.gamma_c = gamma_c
        self.gamma_d = gamma_d

        self.num_nearest_neighbors = num_nearest_neighbors
        self.num_hard_negative_features = num_hard_negative_features

        self.register_buffer("memory_bank", torch.tensor(0.0))
        self.memory_bank: torch.Tensor

        self.backbone = backbone
        self.encoder_name = encoder_name
        self.encoder_config = encoder_config or {}
        self.input_channels = input_channels

        if encoder_name is not None:
            self.feature_extractor = self._create_volumetric_extractor(encoder_name, input_channels, encoder_config)
            self.use_3d_encoder = True
            actual_dims = self.feature_extractor._get_actual_out_dims()
            total_channels = sum(d for d in actual_dims if d > 0)
            self.descriptor = DescriptorFor3D(self.gamma_d, total_channels, first_grid=encoder_name == "resencl")
            self.radius = nn.Parameter(torch.ones(1) * radius)
        else:
            self.use_3d_encoder = False
            return_nodes = get_return_nodes(backbone)
            self.feature_extractor = get_feature_extractor(backbone, return_nodes)
            descriptor_backbone = backbone
            self.descriptor = Descriptor(self.gamma_d, descriptor_backbone)
            self.radius = nn.Parameter(torch.ones(1) * radius)

        self.anomaly_map_generator = AnomalyMapGenerator(
            num_nearest_neighbors=num_nearest_neighbors,
        )

    def _create_volumetric_extractor(
        self,
        encoder_name: str,
        input_channels: int,
        encoder_config: dict[str, Any],
    ):
        """Create a volumetric feature extractor for 3D input."""
        from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor

        vol_config = dict(encoder_config) if encoder_config else {}
        vol_config["aggregation"] = "3d"

        n_stages = len(encoder_config.get("features_per_stage", [32, 64, 128, 256])) if encoder_config else 4
        available_layers = [f"layer{i+1}" for i in range(n_stages - 1)]
        return VolumetricFeatureExtractor(
            encoder_name=encoder_name,
            input_channels=input_channels,
            output_channels=encoder_config.get("output_channels", 512) if encoder_config else 512,
            encoder_config=vol_config,
            layers=available_layers,
        )

    def initialize_centroid(self, data_loader: DataLoader) -> None:
        """Initialize the centroid of the memory bank.

        Computes the average feature representation of normal samples to
        initialize the memory bank centroids.

        Args:
            data_loader (DataLoader): DataLoader containing normal training
                samples.

        Example:
            >>> from torch.utils.data import DataLoader
            >>> model = CfaModel(...)
            >>> train_loader = DataLoader(...)
            >>> model.initialize_centroid(train_loader)
        """
        device = next(self.feature_extractor.parameters()).device
        total_samples = 0
        feat_sum: torch.Tensor | None = None
        last_features: torch.Tensor | None = None
        with torch.no_grad():
            for data in tqdm(data_loader):
                batch = data.image.to(device)
                features = self.feature_extractor(batch)
                features = list(features.values())
                target_features = self.descriptor(features)
                last_features = target_features
                batch_sum = target_features.sum(dim=0, keepdim=True)
                feat_sum = batch_sum if feat_sum is None else (feat_sum + batch_sum)
                total_samples += batch.shape[0]
        self.memory_bank = feat_sum / max(1, total_samples)

        self.memory_bank = rearrange(self.memory_bank, "b c ... -> (b ...) c")

        if self.gamma_c > 1:
            # TODO(samet-akcay): Create PyTorch KMeans class.
            # CVS-122673
            k_means = KMeans(
                n_clusters=self.memory_bank.shape[0] // self.gamma_c,
                max_iter=3000,
            )
            cluster_centers = k_means.fit(self.memory_bank.cpu()).cluster_centers_
            self.memory_bank = torch.tensor(
                cluster_centers,
                dtype=torch.float32,
                requires_grad=False,
            ).to(device)

        self.memory_bank = rearrange(self.memory_bank, "h w -> w h")
        if self.use_3d_encoder and last_features is not None:
            with torch.no_grad():
                d = self.compute_distance(last_features)
                k_nn = min(self.num_nearest_neighbors, d.shape[-1])
                nearest = d.topk(k_nn, largest=False).values.clamp_min(1e-8).sqrt()
                adaptive_r = float((0.5 * nearest.median()).item())
                self.radius.data.fill_(max(1e-3, adaptive_r))

    def compute_distance(self, target_oriented_features: torch.Tensor) -> torch.Tensor:
        """Compute distances between features and memory bank centroids.

        Args:
            target_oriented_features (torch.Tensor): Features from the descriptor
                network.

        Returns:
            torch.Tensor: Distance tensor.

        Example:
            >>> model = CfaModel(...)
            >>> features = torch.randn(32, 256, 32, 32)  # B x C x H x W
            >>> distances = model.compute_distance(features)
        """
        if target_oriented_features.ndim > 3:
            target_oriented_features = rearrange(target_oriented_features, "b c ... -> b (...) c")

        features = target_oriented_features.pow(2).sum(dim=2, keepdim=True)
        centers = self.memory_bank.pow(2).sum(dim=0, keepdim=True).to(features.device)
        f_c = 2 * torch.matmul(
            target_oriented_features,
            (self.memory_bank.to(features.device)),
        )
        return features + centers - f_c

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor | InferenceBatch:
        """Forward pass through the model.

        Args:
            input_tensor (torch.Tensor): Input image tensor.

        Raises:
            ValueError: When the memory bank is not initialized.

        Returns:
            torch.Tensor | InferenceBatch: During training, returns distance
                tensor. During inference, returns anomaly predictions.

        Example:
            >>> model = CfaModel(...)
            >>> x = torch.randn(32, 3, 256, 256)
            >>> predictions = model(x)
        """
        if self.memory_bank.ndim == 0:
            msg = "Memory bank is not initialized. Run `initialize_centroid` method first."
            raise ValueError(msg)

        self.feature_extractor.eval()
        with torch.no_grad():
            features = self.feature_extractor(input_tensor)
            features = list(features.values())

        target_features = self.descriptor(features)
        distance = self.compute_distance(target_features)

        if self.training:
            return distance

        anomaly_map = self.anomaly_map_generator(
            distance=distance,
            scale=target_features.shape[2:],
            image_size=input_tensor.shape[2:],
        ).squeeze(dim=1)
        pred_score = anomaly_map.flatten(1).amax(1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)


class DescriptorFor3D(nn.Module):
    """Descriptor network for 3D (volumetric) feature maps.

    3D counterpart of :class:`Descriptor`: every ``(B, C, D, H, W)`` map is 3x3x3 average pooled
    and area-resampled to the coarsest grid among the layers, the maps are concatenated and a 1x1x1
    CoordConv (normalised x, y, z coordinate channels) produces the target-oriented features.
    The coarsest grid keeps the memory bank small for CNN pyramids; ViT encoders such as SPECTRE
    give all layers on the same (possibly anisotropic) token grid. ``first_grid`` (ResEnc-L) instead upsamples
    every map trilinearly to the first layer's grid, as the 2D :class:`Descriptor` does.
    """

    def __init__(self, gamma_d: int, total_channels: int, first_grid: bool = False) -> None:
        super().__init__()
        self.first_grid = first_grid
        self.layer = nn.Conv3d(total_channels + 3, total_channels // gamma_d, kernel_size=1)

    def forward(
        self,
        features: list[torch.Tensor] | dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Forward pass through the descriptor network for 3D features.

        Args:
            features (list[torch.Tensor] | dict[str, torch.Tensor]): ``(B, C, D, H, W)`` feature
                maps from the 3D backbone network (empty tensors of missing layers are skipped).

        Returns:
            torch.Tensor: Target-oriented features of shape ``(B, C', d, h, w)``.
        """
        if isinstance(features, dict):
            features = list(features.values())
        features = [feature for feature in features if feature.numel() > 0]
        pooled = [F.avg_pool3d(F.pad(feature, (1,) * 6), 3, 1) for feature in features]
        if self.first_grid:  # resencl (CNN pyramid): as the 2D Descriptor, layer2/3 upsampled to layer1's grid
            grid = features[0].shape[2:]
            patch_features = torch.cat([F.interpolate(p, size=grid, mode="trilinear") for p in pooled], dim=1)
        else:
            grid = min((feature.shape[2:] for feature in features), key=torch.Size.numel)
            patch_features = torch.cat([F.adaptive_avg_pool3d(p, grid) for p in pooled], dim=1)
        coords = torch.meshgrid(*[torch.linspace(-1, 1, n, device=patch_features.device) for n in grid], indexing="ij")
        coords = torch.stack(coords)[None].expand(len(patch_features), -1, -1, -1, -1)
        return self.layer(torch.cat([patch_features, coords], dim=1))


class Descriptor(nn.Module):
    """Descriptor network for 2D feature extraction.

    This is the original Descriptor class that works with standard 2D
    image backbones like ResNet, WideResNet, etc.
    """

    def __init__(self, gamma_d: int, backbone: str) -> None:
        super().__init__()

        self.backbone = backbone
        if self.backbone not in SUPPORTED_BACKBONES:
            msg = f"Supported backbones are {SUPPORTED_BACKBONES}. Got {self.backbone} instead."
            raise ValueError(msg)

        backbone_dims = {
            "vgg19_bn": 1280,
            "resnet18": 448,
            "wide_resnet50_2": 1792,
            "efficientnet_b5": 568,
        }
        dim = backbone_dims[backbone]
        out_channels = 2 * dim // gamma_d if backbone == "efficientnet_b5" else dim // gamma_d

        self.layer = CoordConv2d(
            in_channels=dim,
            out_channels=out_channels,
            kernel_size=1,
        )

    def forward(
        self,
        features: list[torch.Tensor] | dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Forward pass through the descriptor network.

        Args:
            features (list[torch.Tensor] | dict[str, torch.Tensor]): Features
                from the backbone network.

        Returns:
            torch.Tensor: Target-oriented features.

        Example:
            >>> descriptor = Descriptor(gamma_d=1, backbone="resnet18")
            >>> features = [torch.randn(32, 64, 64, 64)]
            >>> target_features = descriptor(features)
        """
        if isinstance(features, dict):
            features = list(features.values())

        patch_features: torch.Tensor | None = None
        for feature in features:
            if feature.ndim == 5:
                feature = torch.mean(feature, dim=2)
            if feature.numel() == 0:
                continue
            pooled_features = (
                F.avg_pool2d(feature, min(3, feature.shape[-1]), 1, 1) / feature.size(1)
                if self.backbone == "efficientnet_b5"
                else F.avg_pool2d(feature, min(3, feature.shape[-1]), 1, 1)
            )
            patch_features = (
                pooled_features
                if patch_features is None
                else torch.cat(
                    (
                        patch_features,
                        F.interpolate(pooled_features, patch_features.size(2), mode="bilinear"),
                    ),
                    dim=1,
                )
            )

        return self.layer(patch_features)


class CoordConv2d(nn.Conv2d):
    """CoordConv layer that adds coordinate channels to input features.

    Implementation based on the paper "An Intriguing Failing of Convolutional
    Neural Networks and the CoordConv Solution".

    MIT License
    Copyright (c) 2018 Walsvid

    Paper: https://arxiv.org/abs/1807.03247
    Code: https://github.com/walsvid/CoordConv

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (_size_2_t): Size of the convolution kernel.
        stride (_size_2_t, optional): Stride of the convolution.
            Defaults to ``1``.
        padding (str | _size_2_t, optional): Padding added to input.
            Defaults to ``0``.
        dilation (_size_2_t, optional): Dilation of the kernel.
            Defaults to ``1``.
        groups (int, optional): Number of blocked connections. Defaults to ``1``.
        bias (bool, optional): If True, adds learnable bias. Defaults to ``True``.
        with_r (bool, optional): If True, adds radial coordinate channel.
            Defaults to ``False``.

    Example:
        >>> conv = CoordConv2d(64, 128, kernel_size=3)
        >>> x = torch.randn(32, 64, 32, 32)
        >>> out = conv(x)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: _size_2_t,
        stride: _size_2_t = 1,
        padding: str | _size_2_t = 0,
        dilation: _size_2_t = 1,
        groups: int = 1,
        bias: bool = True,
        with_r: bool = False,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        # AddCoord layer.
        self.add_coords = AddCoords(with_r)

        # Create conv layer on top of add_coords layer.
        self.conv2d = nn.Conv2d(
            in_channels=in_channels + 2 + int(with_r),  # 2 for rank-2, 1 for r
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CoordConv layer.

        Args:
            input_tensor (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after applying coordinates and
                convolution.

        Example:
            >>> conv = CoordConv2d(64, 128, kernel_size=3)
            >>> x = torch.randn(32, 64, 32, 32)
            >>> out = conv(x)
        """
        out = self.add_coords(input_tensor)
        return self.conv2d(out)


class AddCoords(nn.Module):
    """Module that adds coordinate channels to input tensor.

    MIT License
    Copyright (c) 2018 Walsvid

    Paper: https://arxiv.org/abs/1807.03247
    Code: https://github.com/walsvid/CoordConv

    Args:
        with_r (bool, optional): If True, adds radial coordinate channel.
            Defaults to ``False``.

    Example:
        >>> coord_adder = AddCoords()
        >>> x = torch.randn(32, 64, 32, 32)
        >>> out = coord_adder(x)  # adds x,y coordinate channels
    """

    def __init__(self, with_r: bool = False) -> None:
        super().__init__()
        self.with_r = with_r

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Add coordinate channels to input tensor.

        Args:
            input_tensor (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Tensor with added coordinate channels.

        Example:
            >>> coord_adder = AddCoords()
            >>> x = torch.randn(32, 64, 32, 32)
            >>> out = coord_adder(x)  # adds x,y coordinate channels
        """
        # NOTE: This is a modified version of the original implementation,
        #   which only supports rank 2 tensors.
        batch, _, x_dim, y_dim = input_tensor.shape
        xx_ones = torch.ones([1, 1, 1, y_dim], dtype=torch.int32)
        yy_ones = torch.ones([1, 1, 1, x_dim], dtype=torch.int32)

        xx_range = torch.arange(x_dim, dtype=torch.int32)
        yy_range = torch.arange(y_dim, dtype=torch.int32)
        xx_range = xx_range[None, None, :, None]
        yy_range = yy_range[None, None, :, None]

        xx_channel = torch.matmul(xx_range, xx_ones)
        yy_channel = torch.matmul(yy_range, yy_ones)

        # Transpose y
        yy_channel = yy_channel.permute(0, 1, 3, 2)

        xx_channel = xx_channel.float() / (x_dim - 1)
        yy_channel = yy_channel.float() / (y_dim - 1)

        xx_channel = xx_channel * 2 - 1
        yy_channel = yy_channel * 2 - 1

        xx_channel = xx_channel.repeat(batch, 1, 1, 1).to(input_tensor.device)
        yy_channel = yy_channel.repeat(batch, 1, 1, 1).to(input_tensor.device)

        out = torch.cat([input_tensor, xx_channel, yy_channel], dim=1)

        if self.with_r:
            rr_channel = torch.sqrt(
                torch.pow(xx_channel - 0.5, 2) + torch.pow(yy_channel - 0.5, 2),
            )
            out = torch.cat([out, rr_channel], dim=1)

        return out
