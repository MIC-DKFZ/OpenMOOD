# Original Code
# Copyright (c) 2024 Blaž Rolih
# https://github.com/blaz-r/SuperSimpleNet.
# SPDX-License-Identifier: MIT
#
# Modified
# Copyright (C) 2024-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for the SuperSimpleNet model implementation.

See Also:
    :class:`anomalib.models.image.supersimplenet.lightning_model.Supersimplenet`:
        SuperSimpleNet Lightning model.
"""

import math
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch
from anomalib.models.components import GaussianBlur2d, TimmFeatureExtractor
from anomalib.models.image.supersimplenet.anomaly_generator import AnomalyGenerator


class SupersimplenetModel(nn.Module):
    """SuperSimpleNet Pytorch model.

    It consists of feature extractor, feature adaptor, anomaly generation mechanism and segmentation-detection module.

    Args:
        perlin_threshold (float): threshold value for Perlin noise thresholding during anomaly generation.
        backbone (str): backbone name. IMPORTANT! use only backbones with torchvision V1 weights ending on ".tv".
        layers (list[str]): backbone layers utilised
        stop_grad (bool): whether to stop gradient from class. to seg. head.
        adapt_cls_features (bool): whether to adapt classification features (ICPR - True, JIMS - False (default)).
        encoder_name (str | None, optional): Name of 3D encoder for volumetric data.
            Defaults to None.
        input_channels (int, optional): Number of input channels for 3D encoder.
            Defaults to 3.
        encoder_config (dict[str, Any] | None, optional): Configuration for 3D encoder.
            Defaults to None.
        noise_std (float): Std of the Gaussian feature noise forming the synthetic anomalies; it must be scaled
            to the encoder's feature magnitude. Defaults to ``0.015`` (tuned for WideResNet).
    """

    def __init__(
        self,
        perlin_threshold: float = 0.2,
        backbone: str = "wide_resnet50_2.tv_in1k",
        layers: list[str] = ["layer2", "layer3"],
        stop_grad: bool = True,
        adapt_cls_features: bool = False,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
        noise_std: float = 0.015,
    ) -> None:
        super().__init__()

        self.encoder_name = encoder_name
        self.is_3d = encoder_name is not None

        self.feature_extractor = UpscalingFeatureExtractor(
            backbone=backbone,
            layers=layers,
            encoder_name=encoder_name,
            input_channels=input_channels,
            encoder_config=encoder_config,
        )

        channels = self.feature_extractor.get_channels_dim()
        self.adapt_cls_features = adapt_cls_features
        self.adaptor = FeatureAdapter(channels, is_3d=self.is_3d)
        self.segdec = SegmentationDetectionModule(channel_dim=channels, stop_grad=stop_grad, is_3d=self.is_3d)
        self.anomaly_generator = AnomalyGenerator(noise_mean=0, noise_std=noise_std, threshold=perlin_threshold)

        self.anomaly_map_generator = AnomalyMapGenerator(sigma=4, is_3d=self.is_3d)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> InferenceBatch | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """SuperSimpleNet forward pass.

        Extract and process features, adapt them, generate anomalies (train only) and predict anomaly map and score.

        Args:
            images (torch.Tensor): Input images or 3D volumes.
            masks (torch.Tensor): GT masks.
            labels (torch.Tensor): GT labels.

        Returns:
            inference: anomaly map and score
            training: anomaly map, score and GT masks and labels
        """
        output_size = images.shape[2:]

        features = self.feature_extractor(images)
        adapted = self.adaptor(features)

        if self.training:
            if masks is None:
                if labels is not None and labels.any():
                    msg = "Training with anomalous samples without GT masks is currently not supported!"
                    raise RuntimeError(msg)
                if self.is_3d:
                    b, _, d, h, w = features.shape
                    masks = torch.zeros((b, 1, d, h, w), dtype=torch.float32, device=features.device)
                else:
                    b, _, h, w = features.shape
                    masks = torch.zeros((b, 1, h, w), dtype=torch.float32, device=features.device)
            else:
                masks = self.downsample_mask(masks, *features.shape[2:])
            if labels is not None:
                labels = labels.type(torch.float32)

            if self.adapt_cls_features:
                _, noised_adapt, masks, labels = self.anomaly_generator(
                    input_features=None,
                    adapted_features=adapted,
                    masks=masks,
                    labels=labels,
                )
                seg_feats = noised_adapt
                cls_feats = noised_adapt
            else:
                noised_feat, noised_adapt, masks, labels = self.anomaly_generator(
                    input_features=features,
                    adapted_features=adapted,
                    masks=masks,
                    labels=labels,
                )
                seg_feats = noised_adapt
                cls_feats = noised_feat

            anomaly_map, anomaly_score = self.segdec(seg_features=seg_feats, cls_features=cls_feats)
            return anomaly_map, anomaly_score, masks, labels

        seg_feats = adapted
        cls_feats = adapted if self.adapt_cls_features else features

        anomaly_map, anomaly_score = self.segdec(seg_features=seg_feats, cls_features=cls_feats)
        anomaly_map = self.anomaly_map_generator(anomaly_map, final_size=output_size)

        anomaly_score = anomaly_score.sigmoid()
        anomaly_map = anomaly_map.sigmoid()

        return InferenceBatch(anomaly_map=anomaly_map, pred_score=anomaly_score)

    @staticmethod
    def downsample_mask(masks: torch.Tensor, *feat_size: int) -> torch.Tensor:
        """Downsample the masks according to the feature dimensions.

        Primarily used in supervised setting.

        Args:
            masks (torch.Tensor): input GT masks, ``(B, [1,] H, W)`` or ``(B, [1,] D, H, W)``.
            *feat_size (int): feature size, ``(h, w)`` or ``(d, h, w)``.

        Returns:
            (torch.Tensor): downsampled masks, ``(B, 1, *feat_size)``.
        """
        masks = masks.type(torch.float32)
        if masks.ndim == len(feat_size) + 1:
            masks = masks.unsqueeze(1)
        # best downsampling proposed by DestSeg
        masks = F.interpolate(masks, size=feat_size, mode="trilinear" if len(feat_size) == 3 else "bilinear")
        return torch.where(
            masks < 0.5,
            torch.zeros_like(masks),
            torch.ones_like(masks),
        )


def init_weights(module: nn.Module) -> None:
    """Init weight of the model.

    Args:
        module (nn.Module): torch module.
    """
    if isinstance(module, nn.Linear | nn.Conv2d | nn.Conv3d):
        nn.init.xavier_normal_(module.weight)
    elif isinstance(module, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d):
        nn.init.constant_(module.weight, 1)


class UpscalingFeatureExtractor(nn.Module):
    """Feature extractor module.

    Args:
        backbone (str): backbone name.
        layers (list[str]): list of layers used for extraction.
        encoder_name (str, optional): Name of 3D encoder for volumetric data.
        input_channels (int, optional): Number of input channels. For 3D, typically 1.
            Defaults to 3.
        encoder_config (dict[str, Any], optional): Configuration for 3D encoder.
            Defaults to None.
    """

    def __init__(
        self,
        backbone: str,
        layers: list[str],
        patch_size: int = 3,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        self.encoder_name = encoder_name
        self.encoder_config = encoder_config or {}
        self.is_3d = encoder_name is not None

        if encoder_name is not None:
            from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor

            vol_config = dict(encoder_config) if encoder_config else {}
            vol_config["aggregation"] = "3d"

            self.feature_extractor = VolumetricFeatureExtractor(
                encoder_name=encoder_name,
                input_channels=input_channels,
                output_channels=encoder_config.get("output_channels", 512) if encoder_config else 512,
                encoder_config=vol_config,
                layers=layers,
            )
        else:
            self.feature_extractor = TimmFeatureExtractor(
                backbone=backbone,
                layers=layers,
            )

        if self.is_3d:
            self.pooler = nn.AvgPool3d(
                kernel_size=patch_size,
                stride=1,
                padding=patch_size // 2,
            )
        else:
            self.pooler = nn.AvgPool2d(
                kernel_size=patch_size,
                stride=1,
                padding=patch_size // 2,
            )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Extract features from input tensor.

        Args:
            input_tensor: input tensor (images or 3D volumes)

        Returns:
            (torch.Tensor): extracted feature map.
        """
        self.feature_extractor.eval()
        with torch.no_grad():
            features = self.feature_extractor(input_tensor)

        features = list(features.values())

        if self.is_3d:
            d, h, w = features[0].shape[-3:]
            target_size = (d * 2, h * 2, w * 2)
            feature_map = []
            for layer in features:
                resized = F.interpolate(
                    layer,
                    size=target_size,
                    mode="trilinear",
                )
                feature_map.append(resized)
            feature_map = torch.cat(feature_map, dim=1)
            return self.pooler(feature_map)

        _, _, h, w = features[0].shape
        feature_map = []
        for layer in features:
            resized = F.interpolate(
                layer,
                size=(h * 2, w * 2),
                mode="bilinear",
            )
            feature_map.append(resized)
        feature_map = torch.cat(feature_map, dim=1)

        return self.pooler(feature_map)

    def get_channels_dim(self) -> int:
        """Get feature channel dimension.

        Returns:
            (int): feature channel dimension.
        """
        if self.is_3d:
            return sum(self.feature_extractor._get_actual_out_dims())  # noqa: SLF001
        self.feature_extractor.eval()
        with torch.no_grad():
            features = self.feature_extractor(torch.rand(1, 3, 256, 256))
        return sum(feature.shape[1] for feature in features.values())


class FeatureAdapter(nn.Module):
    """Feature adapter used to adapt raw features for the task of anomaly detection.

    Args:
        channel_dim (int): channel dimension of features.
        is_3d (bool): whether the model is processing 3D volumetric data.
    """

    def __init__(self, channel_dim: int, is_3d: bool = False) -> None:
        super().__init__()
        self.is_3d = is_3d
        if is_3d:
            self.projection = nn.Conv3d(
                in_channels=channel_dim,
                out_channels=channel_dim,
                kernel_size=1,
                stride=1,
            )
        else:
            self.projection = nn.Conv2d(
                in_channels=channel_dim,
                out_channels=channel_dim,
                kernel_size=1,
                stride=1,
            )
        self.apply(init_weights)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Adapt features.

        Args:
            features (torch.Tensor): input features

        Returns:
            (torch.Tensor) adapted features
        """
        return self.projection(features)


class SegmentationDetectionModule(nn.Module):
    """SegmentationDetection module responsible for prediction of anomaly map and score.

    Args:
        channel_dim (int): channel dimension of features.
        stop_grad (bool): whether to stop gradient from class. head to seg. head.
        is_3d (bool): whether the model is processing 3D volumetric data.
    """

    def __init__(
        self,
        channel_dim: int,
        stop_grad: bool = False,
        is_3d: bool = False,
    ) -> None:
        super().__init__()
        self.stop_grad = stop_grad
        self.is_3d = is_3d

        if is_3d:
            self.seg_head = nn.Sequential(
                nn.Conv3d(
                    in_channels=channel_dim,
                    out_channels=1024,
                    kernel_size=1,
                    stride=1,
                ),
                # InstanceNorm, not BatchNorm: volumes train one at a time, where BatchNorm trains on per-volume statistics
                # but would test with running averages, i.e. a different function than the one trained
                nn.InstanceNorm3d(1024, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv3d(
                    in_channels=1024,
                    out_channels=1,
                    kernel_size=1,
                    stride=1,
                    bias=False,
                ),
            )

            self.map_avg_pool = nn.AdaptiveAvgPool3d(output_size=(1, 1, 1))
            self.map_max_pool = nn.AdaptiveMaxPool3d(output_size=(1, 1, 1))

            self.dec_avg_pool = nn.AdaptiveAvgPool3d(output_size=(1, 1, 1))
            self.dec_max_pool = nn.AdaptiveMaxPool3d(output_size=(1, 1, 1))

            self.cls_conv = nn.Sequential(
                nn.Conv3d(
                    in_channels=channel_dim + 1,
                    out_channels=128,
                    kernel_size=5,
                    padding=2,
                ),
                nn.InstanceNorm3d(128, affine=True),
                nn.ReLU(inplace=True),
            )

            self.cls_fc = nn.Linear(in_features=128 * 2 + 2, out_features=1)
        else:
            self.seg_head = nn.Sequential(
                nn.Conv2d(
                    in_channels=channel_dim,
                    out_channels=1024,
                    kernel_size=1,
                    stride=1,
                ),
                nn.BatchNorm2d(1024),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(
                    in_channels=1024,
                    out_channels=1,
                    kernel_size=1,
                    stride=1,
                    bias=False,
                ),
            )

            self.map_avg_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
            self.map_max_pool = nn.AdaptiveMaxPool2d(output_size=(1, 1))

            self.dec_avg_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
            self.dec_max_pool = nn.AdaptiveMaxPool2d(output_size=(1, 1))

            self.cls_conv = nn.Sequential(
                nn.Conv2d(
                    in_channels=channel_dim + 1,
                    out_channels=128,
                    kernel_size=5,
                    padding="same",
                ),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
            )

            self.cls_fc = nn.Linear(in_features=128 * 2 + 2, out_features=1)

        self.apply(init_weights)

    def forward(self, seg_features: torch.Tensor, cls_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict anomaly map and anomaly score.

        Args:
            seg_features: segmentation head features.
            cls_features: classification head features.

        Returns:
            predicted anomaly map and score.
        """
        ano_map = self.seg_head(seg_features)

        map_dec_copy = ano_map
        if self.stop_grad:
            map_dec_copy = map_dec_copy.detach()

        mask_cat = torch.cat((cls_features, map_dec_copy), dim=1)
        dec_out = self.cls_conv(mask_cat)

        dec_max = self.dec_max_pool(dec_out)
        dec_avg = self.dec_avg_pool(dec_out)

        map_max = self.map_max_pool(ano_map)
        if self.stop_grad:
            map_max = map_max.detach()

        map_avg = self.map_avg_pool(ano_map)
        if self.stop_grad:
            map_avg = map_avg.detach()

        dec_cat = torch.cat((dec_max, dec_avg, map_max, map_avg), dim=1)
        batch_size = dec_cat.shape[0]
        dec_cat = dec_cat.reshape(batch_size, -1)
        ano_score = self.cls_fc(dec_cat).squeeze(dim=1)

        return ano_map, ano_score


class AnomalyMapGenerator(nn.Module):
    """Final anomaly map generator, responsible for upscaling and smoothing.

    Args:
        sigma (float) Gaussian kernel sigma value.
        is_3d (bool): whether the model is processing 3D volumetric data.
    """

    def __init__(self, sigma: float, is_3d: bool = False) -> None:
        super().__init__()
        self.is_3d = is_3d
        if is_3d:
            self.smoothing = None
        else:
            kernel_size = 2 * math.ceil(3 * sigma) + 1
            self.smoothing = GaussianBlur2d(kernel_size=kernel_size, sigma=4)

    def forward(self, out_map: torch.Tensor, final_size: tuple[int, ...]) -> torch.Tensor:
        """Upscale and smooth anomaly map to get final anomaly map of same size as input image.

        Args:
            out_map (torch.Tensor): output anomaly map from seg. head.
            final_size (tuple[int, ...]): size (h, w) or (d, h, w) of final anomaly map.

        Returns:
            torch.Tensor: final anomaly map.
        """
        if self.is_3d:
            anomaly_map = F.interpolate(out_map, size=final_size, mode="trilinear")
        else:
            anomaly_map = F.interpolate(out_map, size=final_size, mode="bilinear")
        if self.smoothing:
            anomaly_map = self.smoothing(anomaly_map)
        return anomaly_map
