# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Lightning module for axial-slice DINOv2 PatchCore baseline."""

from __future__ import annotations

from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import nn

from anomalib import LearningType
from anomalib.data import Batch
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule, MemoryBankMixin
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .torch_model import SliceDINOv2PatchCoreModel

__all__ = ["SliceDINOv2PatchCore"]


class SliceDINOv2PatchCore(MemoryBankMixin, AnomalibModule):
    """Frozen DINOv2 ViT-S/14 applied over 2D axial slices with PatchCore NN scoring."""

    def __init__(
        self,
        input_channels: int = 1,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        pretrained: bool = True,
        slice_stride: int = 2,
        max_bank_tokens: int = 16384,
        num_neighbors: int = 9,
        triplanar: bool = False,
        in_channels: int | None = None,
        pre_processor: nn.Module | bool = False,
        post_processor: PostProcessor | bool = False,
        evaluator: Evaluator | bool = False,
        visualizer: Visualizer | bool = False,
    ) -> None:
        if pre_processor is True:
            pre_processor = False
        super().__init__(
            pre_processor=pre_processor,
            post_processor=post_processor,
            evaluator=evaluator,
            visualizer=visualizer,
        )
        channels = input_channels if in_channels is None else in_channels
        self.model = SliceDINOv2PatchCoreModel(
            input_channels=channels,
            model_name=model_name,
            pretrained=pretrained,
            slice_stride=slice_stride,
            max_bank_tokens=max_bank_tokens,
            num_neighbors=num_neighbors,
            triplanar=triplanar,
        )

    @classmethod
    def configure_pre_processor(cls, image_size: tuple[int, int] | None = None) -> PreProcessor | None:
        del image_size
        return None

    @staticmethod
    def configure_optimizers() -> None:
        return

    def training_step(self, batch: Batch, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        del args, kwargs
        _ = self.model(batch.image)
        return torch.tensor(0.0, requires_grad=True, device=self.device)

    def fit(self) -> None:
        self.model.fit()
        self._is_fitted = torch.tensor([True], device=self.device)

    def validation_step(self, batch: Batch, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        del args, kwargs
        predictions = self.model(batch.image)
        return batch.update(**predictions._asdict())

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        return {"gradient_clip_val": 0, "max_epochs": 1, "num_sanity_val_steps": 0, "devices": 1}

    @property
    def learning_type(self) -> LearningType:
        return LearningType.ONE_CLASS
