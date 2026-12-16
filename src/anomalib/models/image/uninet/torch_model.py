# Original Code
# Copyright (c) 2025 Shun Wei
# https://github.com/pangdatangtt/UniNet
# SPDX-License-Identifier: MIT
#
# Modified
# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for UniNet.

See Also:
    :class:`anomalib.models.image.uninet.lightning_model.UniNet`:
        UniNet Lightning model.
"""

import os
from typing import Any

import torch
import torchvision
from torch import nn
from torch.fx import GraphModule
from torch.nn import functional as F  # noqa: N812
from torchvision.models.feature_extraction import create_feature_extractor

from anomalib.data import InferenceBatch
from anomalib.models.components.backbone import get_decoder
from anomalib.models.components.backbone.resnet_decoder import ResNetDecoder3D

from .components import AttentionBottleneck, AttentionBottleneck3D, BottleneckLayer, BottleneckLayer3D, DomainRelatedFeatureSelection, DomainRelatedFeatureSelection3D, weighted_decision_mechanism


class UniNetModel(nn.Module):
    """UniNet PyTorch model.

    It consists of teachers, student, and bottleneck modules.

    Args:
        student_backbone (str): Student backbone model.
        teacher_backbone (str): Teacher backbone model.
        loss (nn.Module): Loss function.
        encoder_name (str | None, optional): Name of 3D encoder for volumetric data.
            Defaults to None.
        input_channels (int, optional): Number of input channels for 3D encoder.
            Defaults to 3.
        encoder_config (dict[str, Any] | None, optional): Configuration for 3D encoder.
            Defaults to None.
    """

    def __init__(
        self,
        student_backbone: str,
        teacher_backbone: str,
        loss: nn.Module,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        self.encoder_name = encoder_name
        self.is_3d = encoder_name is not None

        if self.is_3d:
            self.teachers = Teachers3D(encoder_name, input_channels, encoder_config)
            # channels of the teachers' layer1..3 (e.g. 1080 each for SPECTRE)
            feature_channels = self.teachers.source_teacher.out_dims
            decoder_in_channels = encoder_config.get("bottleneck_channels", 512) if encoder_config else 512
            self.student = ResNetDecoder3D(in_channels=decoder_in_channels, feature_channels=feature_channels[::-1])
            self.bottleneck = BottleneckLayer3D(
                block=AttentionBottleneck3D,
                layers=3,
                feature_channels=feature_channels,
                out_channels=decoder_in_channels,
                # the original fuses a CNN's layer1-3 on layer3's grid via stride-2 convs (ResEnc-L pyramid alike)
                stride=2 if encoder_name == "resencl" else 1,
            )
            decoder_out_channels = feature_channels[0]
        else:
            self.teachers = Teachers(teacher_backbone)
            self.student = get_decoder(student_backbone)
            self.bottleneck = BottleneckLayer(block=AttentionBottleneck, layers=3)
            decoder_out_channels = 256

        if self.is_3d:
            self.dfs = DomainRelatedFeatureSelection3D(feature_channels)
        else:
            self.dfs = DomainRelatedFeatureSelection()

        self.loss = loss
        self.bce_loss = torch.nn.BCEWithLogitsLoss()

        if self.is_3d:
            self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
            self.fc = nn.Linear(decoder_out_channels, 1)
        else:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(decoder_out_channels, 1)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor | InferenceBatch:
        """Forward pass of the UniNet model.

        Args:
            images (torch.Tensor): Input images or 3D volumes.
            masks (torch.Tensor | None): Ground truth masks.
            labels (torch.Tensor | None): Ground truth labels.

        Returns:
            torch.Tensor | InferenceBatch: Loss or InferenceBatch.
        """
        source_target_features, bottleneck_inputs = self.teachers(images)
        bottleneck_outputs = self.bottleneck(bottleneck_inputs)

        if self.is_3d:
            student_features = self.student(bottleneck_outputs, [f.shape[2:] for f in bottleneck_inputs])
        else:
            student_features = self.student(bottleneck_outputs)

        predictions = self.avgpool(student_features[0])
        predictions = torch.flatten(predictions, 1)
        predictions = self.fc(predictions).squeeze(-1)
        predictions = predictions.chunk(dim=0, chunks=2)

        student_features = [d.chunk(dim=0, chunks=2) for d in student_features]
        student_features = [
            student_features[0][0],
            student_features[1][0],
            student_features[2][0],
            student_features[0][1],
            student_features[1][1],
            student_features[2][1],
        ]
        if self.training:
            student_features = self._feature_selection(source_target_features, student_features)
            return self._compute_loss(
                student_features,
                source_target_features,
                predictions,
                labels,
                masks,
            )

        output_list: list[torch.Tensor] = []
        for target_feature, student_feature in zip(source_target_features, student_features, strict=True):
            if self.is_3d:
                if student_feature.shape[2:] != target_feature.shape[2:]:
                    student_feature = F.adaptive_avg_pool3d(student_feature, target_feature.shape[2:])
                output = 1 - F.cosine_similarity(target_feature, student_feature, dim=1)
            else:
                output = 1 - F.cosine_similarity(target_feature, student_feature)
            output_list.append(output)

        anomaly_score, anomaly_map = weighted_decision_mechanism(
            batch_size=images.shape[0],
            output_list=output_list,
            alpha=0.01,
            beta=3e-05,
            output_size=images.shape[2:],
            is_3d=self.is_3d,
        )
        return InferenceBatch(
            pred_score=anomaly_score,
            anomaly_map=anomaly_map,
        )

    def _compute_loss(
        self,
        student_features: list[torch.Tensor],
        teacher_features: list[torch.Tensor],
        predictions: tuple[torch.Tensor, torch.Tensor] | None = None,
        label: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        stop_gradient: bool = False,
    ) -> torch.Tensor:
        """Compute the loss.

        Args:
            student_features (list[torch.Tensor]): Student features.
            teacher_features (list[torch.Tensor]): Teacher features.
            predictions (tuple[torch.Tensor, torch.Tensor] | None): Predictions is (B, B)
            label (torch.Tensor | None): Label for the prediction.
            mask (torch.Tensor | None): Mask for the prediction. Mask is of shape BxHxW or BxDxHxW
            stop_gradient (bool): Whether to stop the gradient into teacher features.

        Returns:
            torch.Tensor: Loss.
        """
        if mask is not None:
            mask_ = mask.float().unsqueeze(1)
        else:
            assert label is not None, "Label is required when mask is not provided"
            mask_ = label.float()

        loss = self.loss(student_features, teacher_features, mask=mask_, stop_gradient=stop_gradient)
        if predictions is not None and label is not None and (
            os.environ.get("ANOMALIB_UNINET_V2_BCE") == "1"
            or (label.numel() > 0 and torch.unique(label).numel() > 1)
        ):
            loss += self.bce_loss(predictions[0], label.float()) + self.bce_loss(predictions[1], label.float())

        return loss

    def _feature_selection(
        self,
        target_features: list[torch.Tensor],
        source_features: list[torch.Tensor],
        maximize: bool = True,
    ) -> list[torch.Tensor]:
        """Feature selection.

        Args:
            source_features (list[torch.Tensor]): Source features.
            target_features (list[torch.Tensor]): Target features.
            maximize (bool): Used for weights computation. If True, the weights are computed by subtracting the
                max value from the target feature. Defaults to True.
        """
        return self.dfs(source_features, target_features, maximize=maximize)


class Teachers(nn.Module):
    """Teachers module for UniNet.

    Args:
        source_teacher (nn.Module): Source teacher model.
        target_teacher (nn.Module | None): Target teacher model.
    """

    def __init__(self, teacher_backbone: str) -> None:
        super().__init__()
        self.source_teacher = self._get_teacher(teacher_backbone).eval()
        self.target_teacher = self._get_teacher(teacher_backbone)

    @staticmethod
    def _get_teacher(backbone: str) -> GraphModule:
        """Get the teacher model.

        In the original code, the teacher resnet model is used to extract features from the input image.
        We can just use the feature extractor from torchvision to extract the features.

        Args:
            backbone (str): The backbone model to use.

        Returns:
            GraphModule: The teacher model.
        """
        model = getattr(torchvision.models, backbone)(pretrained=True)
        return create_feature_extractor(model, return_nodes=["layer3", "layer2", "layer1"])

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass of the teachers.

        Args:
            images (torch.Tensor): Input images.

        Returns:
            torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]: Source features or source and target features.
        """
        with torch.no_grad():
            source_features = self.source_teacher(images)

        target_features = self.target_teacher(images)

        bottleneck_inputs = [
            torch.cat([a, b], dim=0) for a, b in zip(target_features.values(), source_features.values(), strict=True)
        ]

        return list(source_features.values()) + list(target_features.values()), bottleneck_inputs


class Teachers3D(nn.Module):
    """3D Teachers module for UniNet volumetric data.

    Args:
        encoder_name (str): Name of 3D encoder.
        input_channels (int): Number of input channels.
        encoder_config (dict[str, Any] | None): Configuration for 3D encoder.
    """

    def __init__(
        self,
        encoder_name: str,
        input_channels: int,
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor

        vol_config = dict(encoder_config) if encoder_config else {}
        vol_config["aggregation"] = "3d"

        self.source_teacher = VolumetricFeatureExtractor(
            encoder_name=encoder_name,
            input_channels=input_channels,
            output_channels=encoder_config.get("output_channels", 512) if encoder_config else 512,
            encoder_config=vol_config,
            layers=["layer1", "layer2", "layer3"],
        )
        self.target_teacher = VolumetricFeatureExtractor(
            encoder_name=encoder_name,
            input_channels=input_channels,
            output_channels=encoder_config.get("output_channels", 512) if encoder_config else 512,
            encoder_config=vol_config,
            layers=["layer1", "layer2", "layer3"],
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass of the 3D teachers.

        Args:
            images (torch.Tensor): Input 3D volumes.

        Returns:
            tuple[torch.Tensor, list[torch.Tensor]]: Source features and target features.
        """
        with torch.no_grad():
            source_features = self.source_teacher(images)

        target_features = self.target_teacher(images)

        bottleneck_inputs = [
            torch.cat([a, b], dim=0) for a, b in zip(target_features.values(), source_features.values(), strict=True)
        ]

        return list(source_features.values()) + list(target_features.values()), bottleneck_inputs
