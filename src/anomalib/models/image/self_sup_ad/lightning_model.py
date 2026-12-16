# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning module for 3D Self-Supervised Anomaly Detection.

Supports four synthetic augmentation strategies from MedIAnomaly:
  - ``"cutpaste"`` : CutPaste (Li et al., CVPR 2021)
  - ``"fpi"``      : Foreign Patch Interpolation (uniform blend)
  - ``"pii"``      : Poisson Image Interpolation (smooth-edge blend)
  - ``"nsa"``      : Natural Synthetic Anomalies (Schlüter et al., 2022)
"""

from __future__ import annotations

from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT

from anomalib import LearningType
from anomalib.data import Batch
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .torch_model import SelfSupADModel

__all__ = ["SelfSupAD"]


class SelfSupAD(AnomalibModule):
    """3D Self-Supervised Anomaly Detection via synthetic patch augmentation.

    Args:
        aug_type: Augmentation strategy — "cutpaste", "fpi", "pii", or "nsa".
            Defaults to ``"cutpaste"``.
        base_width: U-Net base channel width (channels: bw, 2bw, 4bw, 8bw).
            Defaults to ``16``.
        lr: Adam learning rate. Defaults to ``1e-4``.
        pre_processor: Pre-processor. Defaults to ``True``.
        post_processor: Post-processor. Defaults to ``True``.
        evaluator: Evaluator. Defaults to ``True``.
        visualizer: Visualizer. Defaults to ``True``.
    """

    def __init__(
        self,
        aug_type: str = "cutpaste",
        base_width: int = 16,
        lr: float = 1e-4,
        in_channels: int = 1,
        pre_processor: PreProcessor | bool = True,
        post_processor: PostProcessor | bool = True,
        evaluator: Evaluator | bool = True,
        visualizer: Visualizer | bool = True,
    ) -> None:
        super().__init__(
            pre_processor=pre_processor,
            post_processor=post_processor,
            evaluator=evaluator,
            visualizer=visualizer,
        )
        self.lr = lr
        self.model = SelfSupADModel(in_channels=in_channels, base_width=base_width, aug_type=aug_type)

    def training_step(self, batch: Batch, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        """Generate synthetic anomalies and compute BCE detection loss."""
        del args, kwargs
        loss = self.model(batch.image)
        self.log("train_loss", loss.item(), on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss}

    def validation_step(self, batch: Batch, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        """Run U-Net inference and return anomaly map."""
        del args, kwargs
        predictions = self.model(batch.image)
        return batch.update(**predictions._asdict())

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        return {"gradient_clip_val": 1.0, "num_sanity_val_steps": 0}

    @property
    def learning_type(self) -> LearningType:
        return LearningType.ONE_CLASS

    @classmethod
    def configure_pre_processor(cls, image_size: tuple[int, int] | None = None) -> None:
        return None

    def configure_optimizers(self) -> tuple[list, list]:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        return [optimizer], []
