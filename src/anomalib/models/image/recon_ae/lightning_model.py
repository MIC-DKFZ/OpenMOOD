# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning module for 3D Reconstruction Autoencoder family.

Ports reconstruction-based methods from MedIAnomaly (caiyu6666/MedIAnomaly) to 3D
volumetric anomaly detection via a shared bottleneck-autoencoder architecture.

Supported model types
---------------------
- ``"ae"``          : standard MSE autoencoder
- ``"vae"``         : variational AE (ELBO = MSE + KL)
- ``"constrained"`` : latent-consistency AE (MSE + ||z - Enc(Dec(z))||²)
- ``"memae"``       : memory-augmented AE (MSE + entropy on attention)
- ``"dae"``         : denoising AE (coarse input noise, U-Net)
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

from .torch_model import ReconAEModel

__all__ = ["ReconAE"]


class ReconAE(AnomalibModule):
    """3D Reconstruction Autoencoder family for volumetric anomaly detection.

    Args:
        model_type: Reconstruction variant — "ae", "vae", "constrained", "memae", "dae", "cevae".
            Defaults to ``"ae"``.
        base_width: Base channel width of the 3D U-Net encoder/decoder. Defaults to ``32``.
        latent_dim: Bottleneck latent vector dimension. Defaults to ``512``.
        mem_dim: Memory slots for MemAE. Defaults to ``100``.
        shrink_thres: Hard-shrinkage threshold for MemAE attention. Defaults to ``0.0025``.
        noise_std: Std of the coarse noise added to the input during DAE training. Defaults to ``0.2``.
        kl_weight: KL divergence weight for VAE/ceVAE (β). Defaults to ``None``: 2.5e-6 (VAE), 1e-5 (ceVAE).
        latent_weight: Latent consistency loss weight for ConstrainedAE. Defaults to ``1.0``.
        mem_entropy_weight: Entropy regularisation weight for MemAE. Defaults to ``0.0002``.
        grad_type: For VAE, use gradient of this term as anomaly map at inference.
            One of None, "elbo", "rec", "kl", "combi". Defaults to ``None``.
        ce_factor: For ceVAE, mix between VAE ELBO (0.0) and CE reconstruction (1.0). Defaults to ``0.5``.
        ce_score_mode: For ceVAE, pixel scoring mode: "rec", "grad", or "combi". Defaults to ``"rec"``.
        ce_n_runs: For ceVAE grad/combi scoring, SmoothGrad repetitions. Defaults to ``2``.
        lr: Adam learning rate. Defaults to ``1e-4``.
        input_size: Input volume size (D, H, W), each divisible by 16. Defaults to ``(64, 64, 64)``.
        pre_processor: Pre-processor. Defaults to ``True``.
        post_processor: Post-processor. Defaults to ``True``.
        evaluator: Evaluator. Defaults to ``True``.
        visualizer: Visualizer. Defaults to ``True``.
    """

    def __init__(
        self,
        model_type: str = "ae",
        base_width: int = 32,
        latent_dim: int = 512,
        mem_dim: int = 100,
        shrink_thres: float = 0.0025,
        noise_std: float = 0.2,
        kl_weight: float | None = None,
        latent_weight: float = 1.0,
        mem_entropy_weight: float = 0.0002,
        grad_type: str | None = None,
        ce_factor: float = 0.5,
        ce_score_mode: str = "combi",
        ce_n_runs: int = 2,
        lr: float = 1e-4,
        input_size: tuple[int, int, int] = (64, 64, 64),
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
        self.model = ReconAEModel(
            in_channels=in_channels,
            base_width=base_width,
            latent_dim=latent_dim,
            model_type=model_type,
            mem_dim=mem_dim,
            shrink_thres=shrink_thres,
            noise_std=noise_std,
            kl_weight=kl_weight,
            latent_weight=latent_weight,
            mem_entropy_weight=mem_entropy_weight,
            grad_type=grad_type,
            ce_factor=ce_factor,
            ce_score_mode=ce_score_mode,
            ce_n_runs=ce_n_runs,
            input_size=input_size,
        )

    def training_step(self, batch: Batch, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        """Compute reconstruction loss."""
        del args, kwargs
        loss = self.model(batch.image)
        self.log("train_loss", loss.item(), on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss}

    def validation_step(self, batch: Batch, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        """Reconstruct and compute anomaly map."""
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
