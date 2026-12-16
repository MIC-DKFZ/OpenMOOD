# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Volumetric feature extractor for 3D medical images.

This module provides a feature extractor wrapper that adapts 3D medical image
encoders to work with anomalib models expecting a TimmFeatureExtractor-like interface.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

from anomalib.models.components.medical_encoders import (
    MedicalImageEncoder,
    build_medical_encoder,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig


class VolumetricFeatureExtractor(nn.Module):
    """Feature extractor wrapper for 3D medical image encoders.

    This class wraps 3D medical encoders (Primus, ResidualEncoderUNet) to provide
    an interface compatible with ``TimmFeatureExtractor`` used in 2D anomaly models.

    The wrapper:
    1. Takes 3D volumetric input ``(B, C, D, H, W)``
    2. Processes through the 3D encoder
    3. Returns features in dict format with requested layer names

    For multi-layer extraction (layer1, layer2, layer3), the encoder must support
    multi-scale outputs, or the extractor will use pooling to create them.

    Args:
        encoder_name (str): Name of the 3D encoder ("primus" or "residual_unet").
        input_channels (int): Number of input channels (e.g., 1 for CT/MRI).
        output_channels (int): Embedding dimension for output features.
        encoder_config (dict[str, Any] | None): Additional encoder configuration.
            For primus: patch_embed_size, input_shape, eva_depth, etc.
            For residual_unet: n_stages, features_per_stage, kernel_sizes, etc.
        layers (Sequence[str], optional): Layer names for feature extraction.
            Defaults to ``["layer0"]``.
        aggregation (str, optional): Aggregation method for multi-scale features.
            Options: "mean", "max", "none". Defaults to ``"none"``.

    Attributes:
        encoder (MedicalImageEncoder): The wrapped 3D encoder.
        out_dims (list[int]): Output dimensions for each layer.
        layers (list[str]): Layer names for feature extraction.

    Example:
        >>> from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor
        >>> extractor = VolumetricFeatureExtractor(
        ...     encoder_name="residual_unet",
        ...     input_channels=1,
        ...     output_channels=512,
        ...     encoder_config={
        ...         "n_stages": 6,
        ...         "features_per_stage": [32, 64, 128, 256, 512, 512],
        ...         "kernel_sizes": [[3, 3, 3]] * 6,
        ...         "strides": [[1, 2, 2]] * 6,
        ...         "n_blocks_per_stage": 2,
        ...         "n_conv_per_stage_decoder": 2,
        ...     },
        ...     layers=["layer1", "layer2", "layer3"],
        ... )
        >>> volume = torch.randn(2, 1, 16, 64, 64)
        >>> features = extractor(volume)
        >>> for name, feat in features.items():
        ...     print(f"{name}: {feat.shape}")
        layer1: torch.Size([32768, 128])
        layer2: torch.Size([4096, 256])
        layer3: torch.Size([512, 512])
    """

    def __init__(
        self,
        encoder_name: str,
        input_channels: int,
        output_channels: int,
        encoder_config: dict[str, Any] | None = None,
        layers: Sequence[str] | None = None,
        aggregation: str = "none",
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.layers = list(layers) if layers else ["layer0"]

        encoder_config = encoder_config or {}
        encoder_config["name"] = encoder_name
        encoder_config["input_channels"] = input_channels
        encoder_config["output_channels"] = output_channels
        self.aggregation = encoder_config.get("aggregation", aggregation)
        encoder_config["aggregation"] = self.aggregation

        self.encoder: MedicalImageEncoder = build_medical_encoder(type("Config", (), encoder_config)())

        self._compute_out_dims()

    def _flatten_3d_features(
        self, features: dict[str, torch.Tensor], pool_depth: bool = True
    ) -> dict[str, torch.Tensor]:
        """Flatten 3D features to 2D-compatible format.

        Converts 5D features (B, C, D, H, W) to 4D (B, C, H, W) by pooling depth,
        or to (B, C, D*H*W) by flattening spatial dimensions.

        Args:
            features: Dictionary of features, possibly with 5D shapes
            pool_depth: If True, pool depth to get 4D (B, C, H, W). If False,
                       flatten to (B, C, D*H*W) for models that can handle arbitrary spatial.

        Returns:
            Dictionary with all features flattened to (B, C, S) or (B, C, H, W) format
        """
        if len(features) <= 1:
            feat = next(iter(features.values()))
            if feat.ndim == 5:
                if pool_depth:
                    feat = torch.mean(feat, dim=2)
                else:
                    batch_size, channels, depth, height, width = feat.shape
                    feat = feat.reshape(batch_size, channels, depth * height * width)
                return {next(iter(features.keys())): feat}
            return features

        target_d = None
        target_h = None
        target_w = None

        for name, feat in features.items():
            if feat.ndim == 5:
                _, _, d, h, w = feat.shape
                if target_h is None or h > target_h:
                    target_h = h
                if target_w is None or w > target_w:
                    target_w = w
                if target_d is None or d > target_d:
                    target_d = d

        if target_h is None or target_w is None or target_d is None:
            return features

        result = {}
        for name, feat in features.items():
            if feat.ndim == 5:
                _, c, d, h, w = feat.shape
                if h != target_h or w != target_w or d != target_d:
                    feat = F.interpolate(
                        feat, size=(target_d, target_h, target_w), mode="trilinear", align_corners=False
                    )
                if pool_depth:
                    feat = torch.mean(feat, dim=2)
                else:
                    batch_size, channels, depth, height, width = feat.shape
                    feat = feat.reshape(batch_size, channels, depth * height * width)
            result[name] = feat

        return result

    def _prepare_3d_features_for_padim(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Prepare 3D multi-scale features for Padim-style models.

        For 3D features (B, C, D, H, W):
        1. Pool depth dimension using mean to get (B, C, H, W) per depth slice
           OR interpolate spatial dims and pool depth
        2. Ensure all layers have the same (H, W) spatial dimensions
        3. Return 4D features (B, C, H, W) for each layer

        This produces 4D features compatible with Padim's generate_embedding.

        Args:
            features: Dictionary of 3D features

        Returns:
            Dictionary with 3D features converted to 4D (B, C, H, W)
        """
        if len(features) <= 1:
            feat = next(iter(features.values()))
            if feat.ndim == 5:
                batch_size, channels, depth, height, width = feat.shape
                feat_4d = torch.mean(feat, dim=2)
                return {next(iter(features.keys())): feat_4d}
            return features

        target_h = None
        target_w = None

        for name, feat in features.items():
            if feat.ndim == 5:
                _, _, d, h, w = feat.shape
                if target_h is None or h > target_h:
                    target_h = h
                if target_w is None or w > target_w:
                    target_w = w

        if target_h is None or target_w is None:
            return features

        result = {}
        for name, feat in features.items():
            if feat.ndim == 5:
                _, c, d, h, w = feat.shape
                if h != target_h or w != target_w:
                    feat = F.interpolate(feat, size=(d, target_h, target_w), mode="trilinear", align_corners=False)
                feat_4d = torch.mean(feat, dim=2)
            else:
                feat_4d = feat
            result[name] = feat_4d

        return result

    def _compute_out_dims(self) -> None:
        """Compute output dimensions for each layer based on encoder type."""
        if self.encoder_name == "residual_unet" and self.aggregation != "none":
            if len(self.layers) == 1 and self.layers[0] == "layer0":
                self.out_dims = [self.output_channels]
            else:
                n_stages = len(self.encoder.features_per_stage)
                layer_to_stage = {}
                for i, layer in enumerate(["layer0", "layer1", "layer2", "layer3", "layer4", "layer5"]):
                    if i < n_stages:
                        layer_to_stage[layer] = i
                actual_out_dims = []
                for layer in self.layers:
                    stage_idx = layer_to_stage.get(layer, 0)
                    if stage_idx < n_stages:
                        actual_out_dims.append(self.encoder.features_per_stage[stage_idx])
                    else:
                        actual_out_dims.append(0)
                self.out_dims = actual_out_dims
                if len(self.out_dims) != len(self.layers):
                    self.out_dims = [self.out_dims[i] if i < len(self.out_dims) else 0 for i in range(len(self.layers))]
        elif self.encoder_name == "resencl":  # CNN pyramid: channels differ per stage
            self.output_channels = self.encoder.output_channels
            self.out_dims = [self.encoder.layer_channels[layer] for layer in self.layers]
        elif self.encoder_name in ("spectre", "primus"):
            # ViT encoders: embed_dim is fixed by the architecture/checkpoint, not by the model-level output_channels
            self.output_channels = self.encoder.output_channels
            self.out_dims = [self.output_channels] * len(self.layers)
        else:
            self.out_dims = [self.output_channels]

    def _get_actual_out_dims(self) -> list[int]:
        """Get actual output dimensions by probing the encoder with a forward pass."""
        if self.encoder_name != "residual_unet":
            return self.out_dims
        with torch.inference_mode():
            dummy_input = torch.randn(1, self.input_channels, 8, 32, 32)
            features = self.encoder.forward_dict(dummy_input)
        actual_dims = []
        for layer in self.layers:
            if layer in features and features[layer].numel() > 0:
                feat = features[layer]
                if feat.ndim == 5:
                    actual_dims.append(feat.shape[1])
                elif feat.ndim == 4:
                    actual_dims.append(feat.shape[1])
                elif feat.ndim == 2:
                    actual_dims.append(feat.shape[-1])
                else:
                    actual_dims.append(0)
            else:
                actual_dims.append(0)
        return actual_dims

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract features from 3D volumetric input.

        Args:
            inputs (torch.Tensor): Input volume of shape
                ``(batch_size, channels, depth, height, width)``.

        Returns:
            dict[str, torch.Tensor]: Dictionary mapping layer names to their
                feature tensors.

        Example:
            >>> extractor = VolumetricFeatureExtractor(
            ...     encoder_name="residual_unet",
            ...     input_channels=1,
            ...     output_channels=512,
            ...     encoder_config={
            ...         "n_stages": 6,
            ...         "features_per_stage": [32, 64, 128, 256, 512, 512],
            ...         "kernel_sizes": [[3, 3, 3]] * 6,
            ...         "strides": [[1, 2, 2]] * 6,
            ...         "n_blocks_per_stage": 2,
            ...         "n_conv_per_stage_decoder": 2,
            ...     },
            ...     layers=["layer1", "layer2", "layer3"],
            ...     aggregation="mean",
            ... )
            >>> inputs = torch.randn(2, 1, 16, 64, 64)
            >>> features = extractor(inputs)
            >>> for name, feat in features.items():
            ...     print(f"{name}: {feat.shape}")
            layer1: torch.Size([32768, 128])
            layer2: torch.Size([4096, 256])
            layer3: torch.Size([512, 512])
        """
        if self.training:
            features = self.encoder.forward_dict(inputs)
        else:
            with torch.no_grad():
                features = self.encoder.forward_dict(inputs)

        if not isinstance(features, dict):
            features = dict(zip(self.layers, features, strict=True))

        feature_keys = list(features.keys())
        if self.layers != feature_keys:
            filtered_features = {}
            for layer in self.layers:
                if layer in features:
                    filtered_features[layer] = features[layer]
                else:
                    filtered_features[layer] = features.get(
                        f"layer{feature_keys.index(layer) if layer in feature_keys else 0}", torch.empty(0)
                    )
            features = filtered_features

        if self.aggregation == "3d":
            pass
        elif self.aggregation != "none":
            first_feat = next(iter(features.values()))
            if first_feat.ndim == 5:
                features = self._prepare_3d_features_for_padim(features)

        return features


__all__ = ["VolumetricFeatureExtractor"]
