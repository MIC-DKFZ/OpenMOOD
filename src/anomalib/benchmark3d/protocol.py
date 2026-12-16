# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Protocol / base contract for custom 3D volumetric anomaly detection models."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from anomalib.data import InferenceBatch


@runtime_checkable
class Base3DAnomalyModel(Protocol):
    """Contract satisfied by any 3D AD model pluggable into the benchmark runner.

    Either implement a Lightning ``AnomalibModule`` whose underlying model outputs
    ``InferenceBatch(pred_score=(B,), anomaly_map=(B, 1, D, H, W))`` or a plain
    ``nn.Module`` returning ``InferenceBatch`` (optionally exposing ``fit()``).
    """

    def forward(self, batch: torch.Tensor) -> torch.Tensor | InferenceBatch:
        """Compute loss during training (if trainable) or ``InferenceBatch`` during eval."""
        ...
