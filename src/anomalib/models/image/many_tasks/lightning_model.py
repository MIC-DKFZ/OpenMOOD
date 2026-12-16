# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Many-Tasks-Make-Light-Work (Baugh et al., MICCAI 2023): Lightning module for one fold, as in the original code.

Reference: https://github.com/matt-baugh/many-tasks-make-light-work
Paper: https://arxiv.org/abs/2307.00899
"""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch.optim import lr_scheduler

from anomalib import LearningType
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .torch_model import ManyTasksModel

__all__ = ["ManyTasks"]


class ManyTasks(AnomalibModule):
    """Many-Tasks-Make-Light-Work for 3D volumes: one fold of the paper's ensemble.

    A U-Net learns to segment synthetic anomalies (Poisson blending within and across datasets, sink/source
    deformations, smooth intensity changes) with a soft label of how much each voxel changed. The data loaders must
    yield the ``(normal, augmented, label)`` items of :func:`~anomalib.models.image.many_tasks.tasks.fold_datasets`,
    which apply the tasks in the data-loader workers: 4 tasks train, the held-out task validates. As in the
    original, training stops once the validation loss (held-out task plus the same volumes without anomalies) has not
    improved for ``patience_steps`` optimiser steps, and the best weights are restored. The paper's model averages
    the 5 fold networks: ``ManyTasksModel(num_networks=5)`` with each fold's ``model.networks[0]`` loaded.

    The synthetic validation data carries no anomaly scores, so post-processing, evaluator and visualizer are off by
    default.

    Args:
        in_channels: Input volume channels. Defaults to ``1``.
        lr: Peak learning rate of AdamW. Defaults to ``1e-3``.
        patience_steps: Early-stopping patience in optimiser steps. Defaults to ``5000``.
        pre_processor: Pre-processor or flag. Defaults to ``False``.
        post_processor: Post-processor or flag. Defaults to ``False``.
        evaluator: Evaluator or flag. Defaults to ``False``.
        visualizer: Visualizer or flag. Defaults to ``False``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        lr: float = 1e-3,
        patience_steps: int = 5000,
        pre_processor: PreProcessor | bool = False,
        post_processor: PostProcessor | bool = False,
        evaluator: Evaluator | bool = False,
        visualizer: Visualizer | bool = False,
    ) -> None:
        super().__init__(
            pre_processor=pre_processor,
            post_processor=post_processor,
            evaluator=evaluator,
            visualizer=visualizer,
        )
        self.model = ManyTasksModel(in_channels=in_channels)
        self.lr = lr
        self.patience_steps = patience_steps
        self.val_losses: list[float] = []
        self.best_val_loss, self.best_step, self.best_weights = np.inf, 0, None

    def training_step(self, batch: tuple[torch.Tensor, ...], *args, **kwargs) -> STEP_OUTPUT:
        """MSE between the raw map of the augmented volumes and their labels."""
        del args, kwargs
        _, augmented, label = batch
        loss = F.mse_loss(self.model.raw_map(augmented), label)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, ...], *args, **kwargs) -> None:
        """Loss on the held-out task's volumes plus the same volumes without anomalies."""
        del args, kwargs
        normal, augmented, label = batch
        loss = F.mse_loss(self.model.raw_map(normal), torch.zeros_like(label))
        self.val_losses.append((loss + F.mse_loss(self.model.raw_map(augmented), label)).item())

    def on_validation_epoch_end(self) -> None:
        """Keep the best weights; stop once the validation loss has not improved for ``patience_steps`` steps."""
        val_loss = float(np.mean(self.val_losses))
        self.val_losses.clear()
        self.log("val_loss", val_loss, prog_bar=True)
        if val_loss < self.best_val_loss:
            self.best_val_loss, self.best_step = val_loss, self.global_step
            self.best_weights = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        if self.global_step > self.best_step + self.patience_steps:
            self.trainer.should_stop = True

    def on_train_end(self) -> None:
        """Restore the weights with the lowest validation loss (the original predicts with ``best_model_val_loss``)."""
        if self.best_weights is not None:
            self.model.load_state_dict(self.best_weights)

    def configure_optimizers(self) -> dict[str, Any]:
        """AdamW; 100 warm-up steps, then exponential decay to 1/20 of the peak learning rate (period 8000 steps)."""
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0)
        warmup, decay, min_factor = 100, 0.9997122182804811, 1 / 20
        constant = np.round(np.log(min_factor) / np.log(decay)) + warmup
        scheduler = lr_scheduler.SequentialLR(
            optimizer,
            [lr_scheduler.LinearLR(optimizer, start_factor=1e-2, total_iters=warmup),
             lr_scheduler.ExponentialLR(optimizer, decay),
             lr_scheduler.ConstantLR(optimizer, min_factor, total_iters=torch.inf)],
            milestones=[warmup, constant],
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Validate every epoch for early stopping; the original's epoch limit."""
        return {"max_epochs": 2000, "check_val_every_n_epoch": 1, "num_sanity_val_steps": 0}

    @classmethod
    def configure_pre_processor(cls, image_size: tuple[int, int] | None = None) -> None:
        """No pre-processor: the network normalises volumes itself."""
        del image_size

    @property
    def learning_type(self) -> LearningType:
        """Learning type of the model."""
        return LearningType.ONE_CLASS
