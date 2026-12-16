# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning module for cDDPM 3D anomaly detection.

cDDPM trains a DDPM on healthy brain MRI volumes. At inference, noise is added
at a fixed timestep and then denoised via DDIM — anomalous regions are "corrected"
toward the healthy distribution. The anomaly map is the absolute difference
between the original and reconstructed volume.
"""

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

from .torch_model import CddpmModel

__all__ = ["Cddpm"]


class Cddpm(AnomalibModule):
    """cDDPM: Conditional DDPM for 3D volumetric anomaly detection.

    Trains a denoising diffusion probabilistic model on healthy brain MRI
    volumes. At inference, a fixed amount of noise is added to the test volume
    and then removed via deterministic DDIM denoising. Regions that deviate
    from the healthy distribution are highlighted as anomalies.

    Training:
        - Standard DDPM noise-prediction objective (L1) on healthy volumes.
        - No anomaly labels required.

    Inference:
        - Add noise at ``test_timestep`` → DDIM denoise (``sampling_timesteps`` steps).
        - anomaly_map = |x0 - x0_hat|
        - pred_score = mean of top-1% voxels.

    Args:
        base_width: Base channel width of the denoising U-Net. Defaults to ``32``.
        timesteps: Total DDPM training timesteps T. Defaults to ``1000``.
        sampling_timesteps: Number of DDIM denoising steps at inference. Defaults to ``50``.
        test_timestep: Fixed noise level t* applied during inference. Defaults to ``150``.
        lr: Learning rate for the Adam optimizer. Defaults to ``1e-4``.
        pre_processor: Pre-processor or flag. Defaults to ``True``.
        post_processor: Post-processor or flag. Defaults to ``True``.
        evaluator: Evaluator or flag. Defaults to ``True``.
        visualizer: Visualizer or flag. Defaults to ``True``.
    """

    def __init__(
        self,
        base_width: int = 32,
        timesteps: int = 1000,
        sampling_timesteps: int = 50,
        test_timestep: int = 300,
        n_ensemble: int = 4,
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
        self.model = CddpmModel(
            base_width=base_width,
            timesteps=timesteps,
            sampling_timesteps=sampling_timesteps,
            test_timestep=test_timestep,
            n_ensemble=n_ensemble,
            in_channels=in_channels,
        )

    def training_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Training step: predict noise, compute L1 loss.

        Args:
            batch: Input batch with ``.image`` of shape ``(B, C, D, H, W)`` in [0, 1].

        Returns:
            Dict with ``"loss"`` key.
        """
        del args, kwargs
        loss = self.model(batch.image)
        self.log("train_loss", loss.item(), on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss}

    def on_train_batch_end(self, outputs: STEP_OUTPUT, batch: Batch, batch_idx: int) -> None:
        """Update EMA diffusion weights after each optimizer step."""
        del outputs, batch, batch_idx
        self.model.update_ema()

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Validation step: reconstruct and compute anomaly map.

        Args:
            batch: Input batch with ``.image`` of shape ``(B, 1, D, H, W)`` in [0, 1].

        Returns:
            Updated batch with predictions (anomaly_map, pred_score).
        """
        del args, kwargs
        prediction = self.model(batch.image)
        return batch.update(**prediction._asdict())

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Trainer defaults for cDDPM."""
        return {"gradient_clip_val": 1.0, "num_sanity_val_steps": 0}

    @property
    def learning_type(self) -> LearningType:
        """One-class learning (no anomaly labels during training)."""
        return LearningType.ONE_CLASS

    @classmethod
    def configure_pre_processor(cls, image_size: tuple[int, int] | None = None) -> None:
        """No pre-processing — volumetric data arrives already normalized."""
        return None

    def configure_optimizers(self) -> tuple[list, list]:
        """Adam optimizer over trainable weights only (excludes frozen EMA shadow weights)."""
        optimizer = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=self.lr)
        return [optimizer], []
