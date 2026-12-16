# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Base interface for medical image encoders.

This module defines the abstract base class for 3D medical image encoders
that can be used with anomalib models.
"""

from abc import ABC, abstractmethod

import torch
from torch import nn


class MedicalImageEncoder(nn.Module, ABC):
    """Abstract base class for 3D medical image encoders.

    This class defines the interface that all 3D medical image encoders
    must implement to be compatible with anomalib models.

    Args:
        input_channels (int): Number of input channels (e.g., 1 for CT, MRI).
        output_channels (int): Number of output channels/embedding dimension.
        spatial_dims (int): Number of spatial dimensions (always 3 for 3D).
        depth (int | None): Depth dimension of input volume.

    Attributes:
        input_channels (int): Number of input channels.
        output_channels (int): Number of output channels.
        embed_dim (int): Embedding dimension (same as output_channels).
        out_dims (list[int]): Output dimensions for each layer (for dict compatibility).
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        spatial_dims: int = 3,
        depth: int | None = None,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.spatial_dims = spatial_dims
        self.depth = depth
        self.embed_dim = output_channels
        self.out_dims = [output_channels]
        self._feature_scale: dict[str, float] = {}

    def set_feature_scale(self, scale: dict[str, float] | None) -> None:
        """Set per-layer multiplicative feature scale factors (picklable, zero-overhead when empty)."""
        self._feature_scale = {str(k): float(v) for k, v in scale.items()} if scale else {}

    def _apply_feature_scale(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self._feature_scale:
            return features
        return {k: v * float(self._feature_scale.get(k, 1.0)) for k, v in features.items()}

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from 3D volumetric input.

        Args:
            x (torch.Tensor): Input volume of shape ``(B, C, D, H, W)`` where
                B is batch, C is channels, D is depth, H is height, W is width.

        Returns:
            torch.Tensor: Raw features. For single-stage encoders, returns
                features of shape ``(B, D, H, W, C)`` or ``(B, C, D, H, W)``.
        """
        msg = "Subclasses must implement forward()"
        raise NotImplementedError(msg)

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract features and return in dict format compatible with TimmFeatureExtractor.

        This method wraps forward() to return features in the same dict format
        as TimmFeatureExtractor. Subclasses can override this for custom behavior.

        Args:
            x (torch.Tensor): Input volume of shape ``(B, C, D, H, W)``.

        Returns:
            dict[str, torch.Tensor]: Dictionary mapping layer names to feature tensors.
                For single-stage encoders, returns ``{"layer0": features}``.
        """
        features = self.forward(x)
        return self._apply_feature_scale({"layer0": features} if not isinstance(features, dict) else features)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Get the output shape for a given input shape.

        Args:
            input_shape (tuple[int, ...]): Input shape without batch dimension.
                For 3D: ``(C, D, H, W)``.

        Returns:
            tuple[int, ...]: Output shape without batch dimension.
        """
        return (self.output_channels,)


@torch.no_grad()
def calibrate_encoder_feature_scale(
    encoder: MedicalImageEncoder,
    volumes: object,
    n_vols: int = 32,
    target_std: float = 1.0,
) -> dict[str, float]:
    """Estimate per-layer scale factors ``target_std / std(layer(x))`` on normal training volumes.

    Args:
        encoder: Medical encoder instance.
        volumes: Iterable yielding volume tensors ``(1, C, D, H, W)`` / ``(C, D, H, W)`` or Anomalib items.
        n_vols: Maximum number of normal volumes to sample.
        target_std: Desired per-layer output feature standard deviation.

    Returns:
        Mapping ``{layer_name: factor}`` ready for :meth:`MedicalImageEncoder.set_feature_scale`.
    """
    prev_scale = dict(getattr(encoder, "_feature_scale", {}))
    prev_mode = encoder.training
    device = next(encoder.parameters()).device
    encoder.set_feature_scale(None)
    encoder.eval()
    stds: dict[str, list[float]] = {}
    try:
        for i, item in enumerate(volumes):
            if i >= n_vols:
                break
            x = item.image if hasattr(item, "image") else item
            if x.ndim == 4:
                x = x.unsqueeze(0)
            feats = encoder.forward_dict(x.to(device=device, dtype=torch.float32))
            for k, v in feats.items():
                stds.setdefault(k, []).append(float(v.float().std()))
    finally:
        encoder.set_feature_scale(prev_scale)
        encoder.train(prev_mode)
    return {k: float(target_std / max(sum(vs) / len(vs), 1e-6)) for k, vs in stds.items() if vs}
