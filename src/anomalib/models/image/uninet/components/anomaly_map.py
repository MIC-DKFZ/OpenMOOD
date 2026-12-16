"""Utilities for computing anomaly maps."""

# Original Code
# Copyright (c) 2025 Shun Wei
# https://github.com/pangdatangtt/UniNet
# SPDX-License-Identifier: MIT
#
# Modified
# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import math

import einops
import torch
from torch.nn import functional as F  # noqa: N812

from anomalib.models.components.filters import GaussianBlur2d


def weighted_decision_mechanism(
    batch_size: int,
    output_list: list[torch.Tensor],
    alpha: float,
    beta: float,
    output_size: tuple[int, ...] = (256, 256),
    is_3d: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute anomaly maps using weighted decision mechanism.

    Args:
        batch_size (int): Batch size.
        output_list (list[torch.Tensor]): List of output tensors, each with shape [batch_size, H, W] or [batch_size, D, H, W].
        alpha (float): Alpha parameter. Used for controlling the upper limit
        beta (float): Beta parameter. Used for controlling the lower limit
        output_size (tuple[int, ...]): Output size, ``(H, W)`` or ``(D, H, W)``.
        is_3d (bool): Whether processing 3D volumetric data.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Anomaly score and anomaly map.
    """
    device = output_list[0].device
    num_outputs = len(output_list)

    total_weights = torch.zeros(batch_size, device=device)
    gaussian_blur = GaussianBlur2d(sigma=4.0, kernel_size=(5, 5), channels=1).to(device)

    for i in range(batch_size):
        max_values = torch.zeros(num_outputs, device=device)
        for j, output_tensor in enumerate(output_list):
            max_values[j] = torch.max(output_tensor[i])

        probs = F.softmax(max_values, dim=0)

        prob_mean = torch.mean(probs)
        mask = probs > prob_mean

        if mask.any():
            weight_tensor = max_values[mask]
            weight = torch.max(torch.stack([torch.mean(weight_tensor) * alpha, torch.tensor(beta, device=device)]))
        else:
            weight = torch.tensor(beta, device=device)

        total_weights[i] = weight

    processed_anomaly_maps = torch.zeros(batch_size, *output_size, device=device)

    for output_tensor in output_list:
        output_resized = F.interpolate(
            output_tensor.unsqueeze(1),
            output_size,
            mode="trilinear" if is_3d else "bilinear",
            align_corners=True,
        ).squeeze(1)

        processed_anomaly_maps += output_resized

    anomaly_scores = torch.zeros(batch_size, device=device)

    for idx in range(batch_size):
        top_k = int(math.prod(output_size) * total_weights[idx])
        top_k = max(top_k, 1)

        single_anomaly_score_exp = processed_anomaly_maps[idx]

        # ponytail: no 3D Gaussian blur (trilinear upsampling of the token grid is already smooth)
        if not is_3d:
            single_anomaly_score_exp = einops.rearrange(single_anomaly_score_exp, "h w -> 1 1 h w")
            single_anomaly_score_exp = gaussian_blur(single_anomaly_score_exp)
            single_anomaly_score_exp = single_anomaly_score_exp.squeeze()

        single_map_flat = single_anomaly_score_exp.reshape(-1)
        top_k_values = torch.topk(single_map_flat, top_k).values
        single_anomaly_score = top_k_values.mean()  # official weighted_decision_mechanism: mean of the top k
        anomaly_scores[idx] = single_anomaly_score.detach()

    return anomaly_scores.unsqueeze(1), processed_anomaly_maps.detach()
