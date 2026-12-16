# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model implementation for Student-Teacher Feature Pyramid Matching.

This module implements the core PyTorch model architecture for the STFPM anomaly
detection method as described in `Wang et al. (2021)
<https://arxiv.org/abs/2103.04257>`_.

The model consists of:
- A pre-trained teacher network that extracts multi-scale features
- A student network that learns to match the teacher's feature representations
- Feature pyramid matching between student and teacher features
- Anomaly detection based on feature discrepancy

Example:
    >>> from anomalib.models.image.stfpm.torch_model import STFPMModel
    >>> model = STFPMModel(
    ...     backbone="resnet18",
    ...     layers=["layer1", "layer2", "layer3"]
    ... )
    >>> features = model(torch.randn(1, 3, 256, 256))

See Also:
    - :class:`STFPMModel`: Main PyTorch model implementation
    - :class:`STFPMLoss`: Loss function for training
    - :class:`AnomalyMapGenerator`: Anomaly map generation from features
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from anomalib.data import InferenceBatch
from anomalib.models.components import TimmFeatureExtractor

from .anomaly_map import AnomalyMapGenerator

if TYPE_CHECKING:
    from anomalib.data.utils.tiler import Tiler


class STFPMModel(nn.Module):
    """PyTorch implementation of the STFPM model.

    The Student-Teacher Feature Pyramid Matching model consists of a pre-trained
    teacher network and a student network that learns to match the teacher's
    feature representations. The model detects anomalies by comparing feature
    discrepancies between the teacher and student networks.

    Args:
        layers (Sequence[str]): Names of layers from which to extract features.
            For example ``["layer1", "layer2", "layer3"]``.
        backbone (str, optional): Name of the backbone CNN architecture used for
            both teacher and student networks. Supported backbones can be found
            in timm library. Defaults to ``"resnet18"``.
        encoder_name (str, optional): Name of 3D encoder for volumetric data.
            Options: ``"primus"``, ``"residual_unet"``. Defaults to ``None``.
        input_channels (int, optional): Number of input channels. For 3D, typically 1.
            Defaults to 3.
        encoder_config (dict[str, Any], optional): Configuration for 3D encoder.
            Defaults to ``None``.

    Example:
        >>> import torch
        >>> from anomalib.models.image.stfpm.torch_model import STFPMModel
        >>> model = STFPMModel(
        ...     backbone="resnet18",
        ...     layers=["layer1", "layer2", "layer3"]
        ... )
        >>> input_tensor = torch.randn(1, 3, 256, 256)
        >>> features = model(input_tensor)

    Attributes:
        tiler (Tiler | None): Optional tiler for processing large images in patches.
        teacher_model: Pre-trained teacher network for feature extraction.
        student_model: Student network that learns to match teacher features.
        anomaly_map_generator (AnomalyMapGenerator): Module to generate anomaly maps.
    """

    def __init__(
        self,
        layers: Sequence[str],
        backbone: str = "resnet18",
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.tiler: Tiler | None = None

        self.backbone = backbone
        self.encoder_name = encoder_name
        self.encoder_config = encoder_config or {}

        if encoder_name is not None:
            self.teacher_model = self._create_volumetric_extractor(encoder_name, input_channels, encoder_config, layers)
            # Same architecture, trained from scratch (as the 2D student): a pretrained copy of the
            # teacher would also match it on anomalies.
            student_config = {**self.encoder_config, "pretrained_path": None}
            self.student_model = self._create_volumetric_extractor(encoder_name, input_channels, student_config, layers)
        else:
            self.teacher_model = TimmFeatureExtractor(backbone=self.backbone, pre_trained=True, layers=layers).eval()
            self.student_model = TimmFeatureExtractor(
                backbone=self.backbone,
                pre_trained=False,
                layers=layers,
                requires_grad=True,
            )

        for parameters in self.teacher_model.parameters():
            parameters.requires_grad = False

        self.anomaly_map_generator = AnomalyMapGenerator()

    def _create_volumetric_extractor(
        self,
        encoder_name: str,
        input_channels: int,
        encoder_config: dict[str, Any],
        layers: Sequence[str],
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
            layers=list(layers),
        )

    def forward(
        self,
        images: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | InferenceBatch:
        """Forward pass through teacher and student networks.

        Args:
            images: Batch of input images ``(N, C, H, W)`` or volumes ``(N, C, D, H, W)``.

        Returns:
            Training mode: tuple of teacher and student feature dicts.
            Evaluation mode: InferenceBatch with anomaly maps and scores.
        """
        output_size = images.shape[2:]
        if self.tiler:
            images = self.tiler.tile(images)
        teacher_features: dict[str, torch.Tensor] = self.teacher_model(images)
        student_features: dict[str, torch.Tensor] = self.student_model(images)

        if self.tiler:
            for layer, data in teacher_features.items():
                teacher_features[layer] = self.tiler.untile(data)
            for layer, data in student_features.items():
                student_features[layer] = self.tiler.untile(data)

        if self.training:
            return teacher_features, student_features

        anomaly_map = self.anomaly_map_generator(
            teacher_features=teacher_features,
            student_features=student_features,
            image_size=output_size,
        )
        pred_score = torch.amax(anomaly_map, dim=tuple(range(2, anomaly_map.ndim)))
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
