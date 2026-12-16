# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Anomaly generator for the SuperSimplenet model implementation."""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data.utils.generators import generate_perlin_noise
from anomalib.data.utils.generators.perlin import generate_smooth_noise_3d


class AnomalyGenerator(nn.Module):
    """Anomaly generator for the SuperSimpleNet model.

    Args:
        noise_mean (float): Mean of the Gaussian noise distribution.
        noise_std (float): Standard deviation of the Gaussian noise distribution.
        threshold (float): Threshold used to binarize Perlin noise.
    """

    def __init__(
        self,
        noise_mean: float,
        noise_std: float,
        threshold: float,
    ) -> None:
        super().__init__()

        self.noise_mean = noise_mean
        self.noise_std = noise_std

        self.threshold = threshold

    @staticmethod
    def next_power_2(num: int) -> int:
        """Get the next power of 2 for given number.

        Args:
            num (int): value of interest

        Returns:
            next power of 2 value for given number
        """
        return 1 << (num - 1).bit_length()

    def generate_perlin(self, batches: int, height: int, width: int, depth: int = 1) -> torch.Tensor:
        """Generate perlin noise masks.

        Args:
            batches (int): number of batches (different masks)
            height (int): height of features
            width (int): width of features
            depth (int, optional): depth for 3D. Defaults to 1 (2D case).

        Returns:
            tensor with b perlin binarized masks
        """
        if depth > 1:
            return self.generate_perlin_3d(batches, depth, height, width)
        return self.generate_perlin_2d(batches, height, width)

    def generate_perlin_2d(self, batches: int, height: int, width: int) -> torch.Tensor:
        """Generate 2D perlin noise masks with dims [b, 1, h, w].

        Args:
            batches (int): number of batches (different masks)
            height (int): height of features
            width (int): width of features

        Returns:
            tensor with b perlin binarized masks
        """
        perlin = []
        for _ in range(batches):
            perlin_height = self.next_power_2(height)
            perlin_width = self.next_power_2(width)

            perlin_noise = generate_perlin_noise(height=perlin_height, width=perlin_width)

            if not (perlin_noise > self.threshold).any():
                perlin_noise = (perlin_noise - perlin_noise.min()) / (perlin_noise.max() - perlin_noise.min())
                perlin_noise = (perlin_noise * 2) - 1

            perlin_noise = F.interpolate(
                perlin_noise.reshape(1, 1, perlin_height, perlin_width),
                size=(height, width),
                mode="bilinear",
            )
            thresholded_perlin = torch.where(perlin_noise > self.threshold, 1, 0)

            if torch.rand(1).item() > 0.5:
                thresholded_perlin = torch.zeros_like(thresholded_perlin)

            perlin.append(thresholded_perlin)
        return torch.cat(perlin)

    @staticmethod
    def generate_perlin_3d(batches: int, depth: int, height: int, width: int) -> torch.Tensor:
        """Generate 3D blob masks with dims [b, 1, d, h, w]: thresholded [0, 1]-normalized smooth 3D noise, half empty."""
        masks = []
        for _ in range(batches):
            if torch.rand(1).item() > 0.5:
                masks.append(torch.zeros((1, depth, height, width), dtype=torch.int64))
                continue
            noise = generate_smooth_noise_3d((depth, height, width), torch.device("cpu"))
            m = (noise > 0.65).int()
            if not m.any():
                m = (noise >= noise.quantile(0.9)).int()
            masks.append(m)
        return torch.stack(masks)

    def forward(
        self,
        input_features: torch.Tensor | None,
        adapted_features: torch.Tensor,
        masks: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate anomaly on features using thresholded perlin noise and Gaussian noise.

        Also update GT masks and labels with new anomaly information.

        Args:
            input_features  (torch.Tensor): input features. Set to None if we only need adapted.
            adapted_features (torch.Tensor): adapted input features.
            masks (torch.Tensor): GT masks.
            labels (torch.Tensor): GT labels.

        Returns:
            perturbed features (if not None), perturbed adapted, updated GT masks and labels.
        """
        is_3d = adapted_features.ndim == 5

        if is_3d:
            b, _, d, h, w = masks.shape
        else:
            b, _, h, w = masks.shape
            d = 1

        adapted_features = torch.cat((adapted_features, adapted_features))
        mask = torch.cat((masks, masks))
        labels = torch.cat((labels, labels))
        if input_features is not None:
            input_features = torch.cat((input_features, input_features))

        noise = torch.normal(
            mean=self.noise_mean,
            std=self.noise_std,
            size=adapted_features.shape,
            device=adapted_features.device,
            requires_grad=False,
        )

        noise_mask = 1 - mask  # (2B, 1, H, W) or (2B, 1, D, H, W)

        # noise on every feature cell, as in the original; restricting it to the head stopped SuperSimpleNet3D with
        # SPECTRE from learning at all (sample ROC-AUC 0.46, toy 0.31 vs 0.70, toy 0.98 unrestricted)
        perlin_mask = self.generate_perlin(b * 2, h, w, d).to(adapted_features.device)
        noise_mask = noise_mask * perlin_mask

        mask = mask + noise_mask
        mask = torch.where(mask > 0, torch.ones_like(mask), torch.zeros_like(mask))

        new_anomalous = noise_mask.reshape(b * 2, -1).any(dim=1).type(torch.float32)
        labels = labels + new_anomalous
        labels = torch.where(labels > 0, torch.ones_like(labels), torch.zeros_like(labels))

        perturbed_adapt = adapted_features + noise * noise_mask
        perturbed_feat = input_features + noise * noise_mask if input_features is not None else None

        return perturbed_feat, perturbed_adapt, mask, labels
