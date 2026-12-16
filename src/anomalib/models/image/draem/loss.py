# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Loss function for the DRAEM model implementation.

This module implements the loss function used to train the DRAEM model for anomaly
detection. The loss combines L2 reconstruction loss, focal loss for anomaly
segmentation, and structural similarity (SSIM) loss.

Example:
    >>> import torch
    >>> from anomalib.models.image.draem.loss import DraemLoss
    >>> criterion = DraemLoss()
    >>> input_image = torch.randn(8, 3, 256, 256)
    >>> reconstruction = torch.randn(8, 3, 256, 256)
    >>> anomaly_mask = torch.randint(0, 2, (8, 1, 256, 256))
    >>> prediction = torch.randn(8, 2, 256, 256)
    >>> loss = criterion(input_image, reconstruction, anomaly_mask, prediction)
"""

import os

import torch
import torch.nn.functional as F  # noqa: N812
from kornia.losses import FocalLoss, SSIMLoss
from torch import nn


def _ssim3d_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Isotropic 3D Structural Similarity loss ``(1 - SSIM) / 2`` using uniform ``avg_pool3d``."""
    pad = window_size // 2
    mu_x = F.avg_pool3d(pred, kernel_size=window_size, stride=1, padding=pad)
    mu_y = F.avg_pool3d(target, kernel_size=window_size, stride=1, padding=pad)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = F.avg_pool3d(pred * pred, kernel_size=window_size, stride=1, padding=pad) - mu_x2
    sigma_y2 = F.avg_pool3d(target * target, kernel_size=window_size, stride=1, padding=pad) - mu_y2
    sigma_xy = F.avg_pool3d(pred * target, kernel_size=window_size, stride=1, padding=pad) - mu_xy
    c1, c2 = 0.01**2, 0.03**2
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim = num / den.clamp_min(1e-8)
    return ((1.0 - ssim) * 0.5).mean()


class DraemLoss(nn.Module):
    """Overall loss function of the DRAEM model.

    The total loss consists of three components:
    1. L2 loss between the reconstructed and input images
    2. Focal loss between predicted and ground truth anomaly masks
    3. Structural Similarity (SSIM) loss between reconstructed and input images

    The final loss is computed as: ``loss = l2_loss + ssim_loss + focal_loss``

    Example:
        >>> criterion = DraemLoss()
        >>> loss = criterion(input_image, reconstruction, anomaly_mask, prediction)
    """

    def __init__(self) -> None:
        """Initialize loss components with default parameters."""
        super().__init__()

        self.l2_loss = nn.modules.loss.MSELoss()
        # alpha=None: no class weighting. kornia 0.8 applies alpha as (1 - alpha, alpha) per class, so the
        # former alpha=1 gave the normal class zero weight and false positives were never penalised.
        self.focal_loss = FocalLoss(alpha=None, reduction="mean")
        self.ssim_loss = SSIMLoss(window_size=11)

    def forward(
        self,
        input_image: torch.Tensor,
        reconstruction: torch.Tensor,
        anomaly_mask: torch.Tensor,
        prediction: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the combined loss over a batch for the DRAEM model.

        Args:
            input_image: Original input images of shape
                ``(batch_size, num_channels, height, width)``
            reconstruction: Reconstructed images from the model of shape
                ``(batch_size, num_channels, height, width)``
            anomaly_mask: Ground truth anomaly masks of shape
                ``(batch_size, 1, height, width)``
            prediction: Model predictions of shape
                ``(batch_size, num_classes, height, width)``

        Returns:
            torch.Tensor: Combined loss value
        """
        l2_loss_val = self.l2_loss(reconstruction, input_image)
        if reconstruction.ndim == 5:
            if os.environ.get("ANOMALIB_DRAEM_V2_LOSS") == "1":
                b, c, d, h, w = reconstruction.shape
                rec_4d = reconstruction.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
                img_4d = input_image.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
                pred_4d = prediction.permute(0, 2, 1, 3, 4).reshape(b * d, -1, h, w)
                mask_4d = anomaly_mask.permute(0, 2, 1, 3, 4).reshape(b * d, 1, h, w)
                ssim_loss_val = self.ssim_loss(rec_4d, img_4d) * 2
                focal_loss_val = self.focal_loss(pred_4d, mask_4d.squeeze(1).long())
            else:
                ssim_loss_val = _ssim3d_loss(reconstruction, input_image, window_size=11) * 2
                focal_loss_val = self.focal_loss(prediction, anomaly_mask.squeeze(1).long())
        else:
            focal_loss_val = self.focal_loss(prediction, anomaly_mask.squeeze(1).long())
            ssim_loss_val = self.ssim_loss(reconstruction, input_image) * 2
        return l2_loss_val + ssim_loss_val + focal_loss_val
