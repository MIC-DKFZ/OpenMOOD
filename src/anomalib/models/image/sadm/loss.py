# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Loss function for the SADM 3D model.

Combines:
- MSE reconstruction loss   (encourages clean reconstruction)
- BCE segmentation loss     (per-voxel binary cross-entropy)
- Dice segmentation loss    (overlap-based, handles class imbalance)
"""

import torch
from torch import nn


class SadmLoss(nn.Module):
    """SADM training loss.

    total = recon_weight * MSE(recon, clean)
          + BCE(seg_logits, mask)
          + dice_weight * Dice(seg_logits, mask)

    Args:
        recon_weight: Weight for the reconstruction MSE term. Defaults to ``1.0``.
        dice_weight: Weight for the Dice term. Defaults to ``0.5``.
    """

    def __init__(self, recon_weight: float = 1.0, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.recon_weight = recon_weight
        self.dice_weight = dice_weight
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()

    @staticmethod
    def _dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        # Only compute Dice over volumes that actually contain foreground synthetic anomalies;
        # empty normal masks otherwise suffer pathological 1 - 1e-5/(prob.sum() + 1e-5) gradients.
        has_pos = target.flatten(1).sum(dim=1) > 0
        if not has_pos.any():
            return logits.new_zeros(())
        p_pos = prob[has_pos]
        t_pos = target[has_pos]
        inter = (p_pos * t_pos).flatten(1).sum(dim=1)
        denom = p_pos.flatten(1).sum(dim=1) + t_pos.flatten(1).sum(dim=1)
        return (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

    def forward(
        self,
        input_image: torch.Tensor,
        reconstruction: torch.Tensor,
        anomaly_mask: torch.Tensor,
        seg_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute combined loss.

        Args:
            input_image: Clean original volumes ``(B, C, D, H, W)``.
            reconstruction: Reconstructed volumes ``(B, C, D, H, W)``.
            anomaly_mask: Binary synthetic mask ``(B, 1, D, H, W)`` in {0, 1}.
            seg_logits: Segmentation logits ``(B, 1, D, H, W)``.

        Returns:
            Scalar loss tensor.
        """
        recon_loss = self.mse(reconstruction, input_image)
        target = anomaly_mask.float()
        bce_loss = self.bce(seg_logits, target)
        dice_loss = self._dice_loss(seg_logits, target)
        return self.recon_weight * recon_loss + bce_loss + self.dice_weight * dice_loss
