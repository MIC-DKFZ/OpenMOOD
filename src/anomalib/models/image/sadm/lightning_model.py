# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SADM: Supervised Anomaly Detection with Diffusion Models (3D adaptation).

3D re-implementation for volumetric brain MRI, adapted from:
  Behrendt et al., "Combining Reconstruction-based Unsupervised Anomaly Detection
  with Supervised Segmentation for Brain MRIs", MIDL 2024.
  https://github.com/FinnBehrendt/Supervised-Anomaly-Detection-with-Diffusion-Models

Design differences vs. the original 2D paper:
- The reconstruction backbone uses a 3D VolumetricFeatureExtractor-based autoencoder
  (same as DRAEM3D) rather than a DDPM.  This avoids the expensive two-stage
  DDPM pre-training while preserving the core Siamese discriminator idea.
- Training uses 3D Perlin anomaly augmentation (no DTD textures needed).
- Loss: MSE + BCE + Dice.
"""

from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT

from anomalib import LearningType
from anomalib.data import Batch
from anomalib.data.utils.generators.perlin import PerlinAnomalyGenerator
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .loss import SadmLoss
from .torch_model import SadmModel

__all__ = ["Sadm"]

_DEFAULT_ENCODER_CONFIG: dict[str, Any] = {
    "input_shape": (8, 32, 32),
    "n_stages": 4,
    "features_per_stage": [32, 64, 128, 256],
    "kernel_sizes": [3, 3, 3, 3],
    "strides": [1, 2, 2, 2],
    "n_blocks_per_stage": [1, 1, 1, 1],
    "n_conv_per_stage_decoder": [1, 1, 1, 1],
}


class Sadm(AnomalibModule):
    """SADM 3D anomaly detection model.

    Trains a joint reconstruction + Siamese segmentation network:

    1. A Perlin-noise anomaly is pasted onto the clean training volume.
    2. The reconstruction network learns to recover the clean image.
    3. The Siamese discriminator compares reconstruction vs. augmented input and
       predicts a per-voxel anomaly mask (supervised by the synthetic mask).

    At inference, both networks run on the unseen image; the Siamese network
    detects deviations between the input and its pseudo-healthy reconstruction.

    Args:
        in_channels: Number of input channels. Defaults to ``1``.
        base_width: Base channel width for the Siamese discriminator.
            Defaults to ``32``.
        encoder_name: 3D encoder name for the reconstruction backbone.
            Defaults to ``"residual_unet"``.
        encoder_config: Encoder configuration dict.
            If ``None``, uses a standard 4-stage ResNet config.
        beta: Perlin anomaly blend factor (scalar or ``(min, max)`` range).
            Defaults to ``(0.1, 1.0)``.
        recon_weight: Weight for the MSE reconstruction loss. Defaults to ``1.0``.
        dice_weight: Weight for the Dice segmentation loss. Defaults to ``0.5``.
        pre_processor: Pre-processor or flag. Defaults to ``True``.
        post_processor: Post-processor or flag. Defaults to ``True``.
        evaluator: Evaluator or flag. Defaults to ``True``.
        visualizer: Visualizer or flag. Defaults to ``True``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_width: int = 32,
        encoder_name: str = "residual_unet",
        encoder_config: dict[str, Any] | None = None,
        beta: float | tuple[float, float] = (0.1, 1.0),
        recon_weight: float = 1.0,
        dice_weight: float = 0.5,
        input_channels: int | None = None,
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
        channels = in_channels if input_channels is None else input_channels
        cfg = encoder_config if encoder_config is not None else _DEFAULT_ENCODER_CONFIG
        self.model = SadmModel(
            in_channels=channels,
            base_width=base_width,
            encoder_name=encoder_name,
            encoder_config=cfg,
        )
        self.loss = SadmLoss(recon_weight=recon_weight, dice_weight=dice_weight)
        # anomaly_source_path=None → pure Perlin noise (no DTD needed for 3D MRI)
        self.augmenter = PerlinAnomalyGenerator(anomaly_source_path=None, blend_factor=beta)

    def training_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Training step: augment → reconstruct → discriminate → loss.

        Args:
            batch: Input batch with ``.image`` of shape ``(B, C, D, H, W)``.

        Returns:
            Dict with ``"loss"`` key.
        """
        del args, kwargs
        input_image = batch.image
        augmented_image, anomaly_mask = self.augmenter(input_image)
        reconstruction, seg_logits = self.model(augmented_image)
        loss = self.loss(input_image, reconstruction, anomaly_mask, seg_logits)
        self.log("train_loss", loss.item(), on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss}

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Validation step: inference on clean images.

        Args:
            batch: Input batch with ``.image`` of shape ``(B, C, D, H, W)``.

        Returns:
            Updated batch with predictions.
        """
        del args, kwargs
        prediction = self.model(batch.image)
        return batch.update(**prediction._asdict())

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Trainer defaults for SADM."""
        return {"gradient_clip_val": 0, "num_sanity_val_steps": 0}

    @property
    def learning_type(self) -> LearningType:
        """One-class learning (no anomaly labels during training)."""
        return LearningType.ONE_CLASS

    @classmethod
    def configure_pre_processor(cls, image_size: tuple[int, int] | None = None) -> None:
        """No pre-processing — volumetric data arrives already normalized."""
        return None

    def configure_optimizers(self) -> tuple[list, list]:
        """Adam with multi-step LR decay."""
        # a frozen pretrained encoder (e.g. SPECTRE) is left out
        optimizer = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=1e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[400, 600], gamma=0.1
        )
        return [optimizer], [scheduler]
