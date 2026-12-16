# Copyright (C) 2022-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for the PaDiM model implementation.

This module implements the PaDiM model architecture using PyTorch. PaDiM models the
distribution of patch embeddings at each spatial location using multivariate
Gaussian distributions.

The model extracts features from multiple layers of pretrained CNN backbones to
capture both semantic and low-level visual information. During inference, it
computes Mahalanobis distances between test patch embeddings and their
corresponding reference distributions.

Example:
    >>> from anomalib.models.image.padim.torch_model import PadimModel
    >>> model = PadimModel(
    ...     backbone="resnet18",
    ...     layers=["layer1", "layer2", "layer3"],
    ...     pre_trained=True,
    ...     n_features=100
    ... )
    >>> input_tensor = torch.randn(32, 3, 224, 224)
    >>> output = model(input_tensor)

    >>> # 3D volumetric model
    >>> from anomalib.models.image.padim.torch_model import PadimModel
    >>> model = PadimModel(
    ...     backbone="resnet18",
    ...     layers=["layer1", "layer2", "layer3"],
    ...     pre_trained=True,
    ...     n_features=100
    ... )
    >>> volume = torch.randn(2, 1, 16, 64, 64)
    >>> output = model(volume)

Paper: https://arxiv.org/abs/2011.08785

See Also:
    - :class:`anomalib.models.image.padim.lightning_model.Padim`:
        Lightning implementation of the PaDiM model
    - :class:`anomalib.models.image.padim.anomaly_map.AnomalyMapGenerator`:
        Anomaly map generation for PaDiM using Mahalanobis distance
    - :class:`anomalib.models.components.MultiVariateGaussian`:
        Multivariate Gaussian distribution modeling
"""

from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from anomalib.data import InferenceBatch
from anomalib.models.components import MultiVariateGaussian, TimmFeatureExtractor
from anomalib.models.components.feature_extractors import dryrun_find_featuremap_dims

from .anomaly_map import AnomalyMapGenerator

if TYPE_CHECKING:
    from anomalib.data.utils.tiler import Tiler

_N_FEATURES_DEFAULTS = {
    "resnet18": 100,
    "wide_resnet50_2": 550,
}


def _deduce_dims(
    feature_extractor: TimmFeatureExtractor,
    input_size: tuple[int, int],
    layers: list[str],
) -> tuple[int, int]:
    """Run a dry run to deduce the dimensions of the extracted features."""
    dimensions_mapping = dryrun_find_featuremap_dims(feature_extractor, input_size, layers)

    first_layer_resolution = dimensions_mapping[layers[0]]["resolution"]
    n_patches = torch.tensor(first_layer_resolution).prod().int().item()

    n_features_original = sum(dimensions_mapping[layer]["num_features"] for layer in layers)

    return n_features_original, n_patches


class PadimModel(nn.Module):
    """PaDiM Module for 2D and 3D anomaly detection.

    Args:
        layers (list[str]): Layers used for feature extraction.
        backbone (str, optional): Pre-trained model backbone. Defaults to
            ``resnet18``.
        pre_trained (bool, optional): Boolean to check whether to use a
            pre-trained backbone. Defaults to ``True``.
        n_features (int, optional): Number of features to retain in the dimension
            reduction step. Default values from the paper are available for:
            resnet18 (100), wide_resnet50_2 (550). Defaults to ``None``.
        encoder_name (str, optional): Name of 3D encoder for volumetric data.
            Options: ``"primus"``, ``"residual_unet"``. Defaults to ``None``.
        input_channels (int, optional): Number of input channels. For 3D, typically 1.
            Defaults to 3.
        encoder_config (dict[str, Any], optional): Configuration for 3D encoder.
            For primus: patch_embed_size, input_shape, eva_depth, etc.
            For residual_unet: n_stages, features_per_stage, kernel_sizes, etc.
            Defaults to ``None``.
    """

    def __init__(
        self,
        layers: list[str] = ["layer1", "layer2", "layer3"],
        backbone: str = "resnet18",
        pre_trained: bool = True,
        n_features: int | None = None,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.tiler: Tiler | None = None

        self.backbone = backbone
        self.layers = layers
        self.encoder_name = encoder_name
        self.encoder_config = encoder_config or {}

        if encoder_name is not None:
            self.feature_extractor = self._create_volumetric_extractor(
                encoder_name, input_channels, encoder_config, layers
            )
            self.n_features_original = sum(self.feature_extractor.out_dims)
        else:
            self.feature_extractor = TimmFeatureExtractor(
                backbone=self.backbone,
                layers=layers,
                pre_trained=pre_trained,
            ).eval()
            self.n_features_original = sum(self.feature_extractor.out_dims)

        if encoder_name is not None and n_features is None:
            self.n_features = self.n_features_original
        else:
            self.n_features = n_features or _N_FEATURES_DEFAULTS.get(self.backbone)
            if self.n_features is None:
                msg = (
                    f"n_features must be specified for backbone {self.backbone}. "
                    f"Default values are available for: {sorted(_N_FEATURES_DEFAULTS.keys())}"
                )
                raise ValueError(msg)

        if not (0 < self.n_features <= self.n_features_original):
            msg = f"For backbone {self.backbone}, 0 < n_features <= {self.n_features_original}, found {self.n_features}"
            raise ValueError(msg)

        self.register_buffer(
            "idx",
            torch.randperm(self.n_features_original)[: self.n_features],
        )
        self.idx: torch.Tensor
        self.loss = None
        self.anomaly_map_generator = AnomalyMapGenerator()

        self.gaussian = MultiVariateGaussian()
        self.memory_bank: list[torch.Tensor] = []

    def _create_volumetric_extractor(
        self,
        encoder_name: str,
        input_channels: int,
        encoder_config: dict[str, Any],
        layers: list[str],
    ):
        """Create a volumetric feature extractor for 3D input."""
        from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor

        vol_config = dict(encoder_config) if encoder_config else {}
        vol_config["aggregation"] = "3d"

        return VolumetricFeatureExtractor(
            encoder_name=encoder_name,
            input_channels=input_channels,
            output_channels=encoder_config.get("output_channels", 512) if encoder_config else 512,
            encoder_config=vol_config,
            layers=layers,
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor | InferenceBatch:
        """Forward-pass image-batch (N, C, H, W) or volume-batch (N, C, D, H, W) into model.

        Args:
            input_tensor (torch.Tensor): Image batch with shape (N, C, H, W) or
                volume batch with shape (N, C, D, H, W) for 3D input.

        Returns:
            torch.Tensor | InferenceBatch: If training, returns the embeddings.
                If inference, returns ``InferenceBatch`` containing prediction
                scores and anomaly maps.
        """
        is_3d = input_tensor.ndim == 5
        output_size = input_tensor.shape[-3:] if is_3d else input_tensor.shape[-2:]

        if self.tiler:
            input_tensor = self.tiler.tile(input_tensor)

        with torch.no_grad():
            features = self.feature_extractor(input_tensor)
            embeddings = self.generate_embedding(features)

        if self.tiler:
            embeddings = self.tiler.untile(embeddings)

        if self.training:
            self.memory_bank.append(embeddings.cpu())  # the Gaussian fit moves chunks to the GPU
            return embeddings

        anomaly_map = self.anomaly_map_generator(
            embedding=embeddings,
            mean=self.gaussian.mean,
            inv_covariance=self.gaussian.inv_covariance,
            image_size=output_size,
        )
        pred_score = torch.amax(anomaly_map, dim=(-3, -2, -1)) if is_3d else torch.amax(anomaly_map, dim=(-2, -1))
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)

    def generate_embedding(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """Generate embedding from hierarchical feature map.

        Args:
            features (dict[str, torch.Tensor]): Dictionary mapping layer names to
                their feature tensors extracted from the backbone.

        Returns:
            torch.Tensor: Embedding tensor combining features from all specified
                layers, with dimensions reduced according to ``n_features``.
        """
        embeddings = features[self.layers[0]]
        is_3d = embeddings.ndim == 5
        output_size = embeddings.shape[-3:] if is_3d else embeddings.shape[-2:]
        for layer in self.layers[1:]:
            layer_embedding = features[layer]
            if is_3d and layer_embedding.ndim == 5 and self.encoder_name == "resencl":
                # CNN pyramid: nearest-neighbour upsampling to layer1's grid, as the 2D branch (the original PaDiM)
                layer_embedding = F.interpolate(layer_embedding, size=output_size, mode="nearest")
            elif is_3d and layer_embedding.ndim == 5:
                layer_embedding = F.interpolate(layer_embedding, size=output_size, mode="trilinear", align_corners=False)
            elif layer_embedding.ndim == 4:
                layer_embedding = F.interpolate(layer_embedding, size=embeddings.shape[-2:], mode="nearest")
            embeddings = torch.cat((embeddings, layer_embedding), 1)

        idx = self.idx.to(embeddings.device)
        return torch.index_select(embeddings, 1, idx)

    def fit(self) -> None:
        """Fits a Gaussian model to the current contents of the memory bank."""
        if len(self.memory_bank) == 0:
            msg = "Memory bank is empty. Cannot perform coreset selection."
            raise ValueError(msg)

        self.gaussian.fit(self.memory_bank)

        self.memory_bank = []
