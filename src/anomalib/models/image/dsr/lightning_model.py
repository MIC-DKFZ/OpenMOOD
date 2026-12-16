# Copyright (C) 2023-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""DSR - A Dual Subspace Re-Projection Network for Surface Anomaly Detection.

This module implements the DSR model for surface anomaly detection. DSR uses a dual
subspace re-projection approach to detect anomalies by comparing input images with
their reconstructions in two different subspaces.

The model consists of three training phases:
1. A discrete model pre-training phase (using pre-trained weights)
2. Training of the main reconstruction and anomaly detection modules
3. Training of the upsampling module

Paper: https://link.springer.com/chapter/10.1007/978-3-031-19821-2_31

Example:
    >>> from anomalib.models.image import Dsr
    >>> model = Dsr(
    ...     latent_anomaly_strength=0.2,
    ...     upsampling_train_ratio=0.7
    ... )

The model can be used with any of the supported datasets and task modes in
anomalib.

Notes:
    The model requires pre-trained weights for the discrete model which are
    downloaded automatically during training.

See Also:
    :class:`anomalib.models.image.dsr.torch_model.DsrModel`:
        PyTorch implementation of the DSR model architecture.
"""

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from lightning.pytorch.utilities.types import STEP_OUTPUT, OptimizerLRScheduler
from torchvision.transforms.v2 import Compose, Normalize, Resize

from anomalib import LearningType
from anomalib.data import Batch
from anomalib.data.transforms.utils import extract_transforms_by_type
from anomalib.data.utils import DownloadInfo, download_and_extract
from anomalib.data.utils.generators.perlin import PerlinAnomalyGenerator
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.models.image.dsr.anomaly_generator import DsrAnomalyGenerator
from anomalib.models.image.dsr.loss import DsrSecondStageLoss, DsrThirdStageLoss
from anomalib.models.image.dsr.torch_model import DsrModel
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

DEFAULT_ENCODER_CONFIG = {
    "n_stages": 4,
    "features_per_stage": [32, 64, 128, 256],
    "kernel_sizes": [[3, 3, 3]] * 4,
    "strides": [[1, 2, 2]] * 4,
    "n_blocks_per_stage": 1,
    "n_conv_per_stage_decoder": 2,
}

__all__ = ["Dsr"]

logger = logging.getLogger(__name__)

WEIGHTS_DOWNLOAD_INFO = DownloadInfo(
    name="vq_model_pretrained_128_4096.pckl",
    url="https://github.com/open-edge-platform/anomalib/releases/download/"
    "dsr_pretrained_weights/dsr_vq_model_pretrained.zip",
    hashsum="52fe7504ec8e9df70b4382f287ab26269dcfe000cd7a7e146a52c6f146f34afb",
)


class Dsr(AnomalibModule):
    """DSR: A Dual Subspace Re-Projection Network for Surface Anomaly Detection.

    The model uses a dual subspace approach with three training phases:
    1. Pre-trained discrete model (loaded from weights)
    2. Training of reconstruction and anomaly detection modules
    3. Training of the upsampling module for final anomaly map generation

    Args:
        encoder_name (str | None): Name of 3D encoder for volumetric data.
            Options: ``"primus"``, ``"residual_unet"``. Defaults to ``None``.
        input_channels (int): Number of input channels (e.g., 1 for CT/MRI).
            Defaults to ``3``.
        encoder_config (dict[str, Any] | None): Configuration for 3D encoder.
            Defaults to ``None``.
        latent_anomaly_strength (float, optional): Strength of the generated
            anomalies in the latent space. Defaults to ``0.2``.
        upsampling_train_ratio (float, optional): Ratio of training steps for
            the upsampling module. Defaults to ``0.7``.
        spatial_dims (int, optional): ``3`` without an encoder trains DSR on volumes from scratch: the 3D
            discrete (VQ) model is first learned on the normal volumes, then frozen. Defaults to ``2``.
        vq_train_ratio (float, optional): Fraction of the epochs spent training that discrete model
            (3D from-scratch path only). Defaults to ``0.3``.
        pre_processor (PreProcessor | bool, optional): Pre-processor instance or
            flag to use default. Defaults to ``True``.
        post_processor (PostProcessor | bool, optional): Post-processor instance
            or flag to use default. Defaults to ``True``.
        evaluator (Evaluator | bool, optional): Evaluator instance or flag to
            use default. Defaults to ``True``.
        visualizer (Visualizer | bool, optional): Visualizer instance or flag to
            use default. Defaults to ``True``.

    Example:
        >>> from anomalib.models.image import Dsr
        >>> model = Dsr(
        ...     encoder_name="residual_unet",
        ...     input_channels=1,
        ...     encoder_config={
        ...         "n_stages": 4,
        ...         "features_per_stage": [32, 64, 128, 256],
        ...     },
        ...     latent_anomaly_strength=0.2,
        ...     upsampling_train_ratio=0.7
        ... )
        >>> model.trainer_arguments
        {'num_sanity_val_steps': 0}
    """

    def __init__(
        self,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
        latent_anomaly_strength: float = 0.2,
        upsampling_train_ratio: float = 0.7,
        spatial_dims: int = 2,
        vq_train_ratio: float = 0.3,
        pre_processor: PreProcessor | bool = True,
        post_processor: PostProcessor | bool = True,
        evaluator: Evaluator | bool = True,
        visualizer: Visualizer | bool = True,
    ) -> None:
        if (encoder_name is not None or spatial_dims == 3) and pre_processor is True:
            pre_processor = False
        super().__init__(
            pre_processor=pre_processor,
            post_processor=post_processor,
            evaluator=evaluator,
            visualizer=visualizer,
        )

        self.automatic_optimization = False
        self.upsampling_train_ratio = upsampling_train_ratio
        self.vq_train_ratio = vq_train_ratio
        self.encoder_name = encoder_name
        self.input_channels = input_channels
        self.encoder_config = encoder_config or {}

        self.quantized_anomaly_generator = DsrAnomalyGenerator()
        self.perlin_generator = PerlinAnomalyGenerator()
        self.model = DsrModel(
            latent_anomaly_strength=latent_anomaly_strength,
            encoder_name=encoder_name,
            input_channels=input_channels,
            encoder_config=encoder_config,
            spatial_dims=spatial_dims,
        )
        self.second_stage_loss = DsrSecondStageLoss()
        self.third_stage_loss = DsrThirdStageLoss()

        self.vq_phase = 0  # epochs [0, vq_phase): train the 3D discrete model (from-scratch path only)
        self.second_phase: int

    @staticmethod
    def prepare_pretrained_model() -> Path:
        """Download pre-trained models if they don't exist.

        Returns:
            Path: Path to the downloaded pre-trained model weights.

        Example:
            >>> model = Dsr()
            >>> weights_path = model.prepare_pretrained_model()
            >>> weights_path.name
            'vq_model_pretrained_128_4096.pckl'
        """
        pretrained_models_dir = Path("./pre_trained/")
        if not (pretrained_models_dir / "vq_model_pretrained_128_4096.pckl").is_file():
            download_and_extract(pretrained_models_dir, WEIGHTS_DOWNLOAD_INFO)
        return pretrained_models_dir / "vq_model_pretrained_128_4096.pckl"

    def configure_optimizers(
        self,
    ) -> OptimizerLRScheduler:
        """Configure the Adam optimizer for training phases 2 and 3.

        Does not train the discrete model (phase 1)

        Returns:
            dict[str, torch.optim.Optimizer | torch.optim.lr_scheduler.LRScheduler]:
                Dictionary containing optimizers and schedulers.

        Example:
            >>> model = Dsr()
            >>> optimizers = model.configure_optimizers()
            >>> isinstance(optimizers, tuple)
            True
            >>> len(optimizers)
            2
        """
        num_steps = max(
            self.trainer.max_steps // len(self.trainer.datamodule.train_dataloader()),
            self.trainer.max_epochs,
        )
        self.vq_phase = int(num_steps * self.vq_train_ratio) if self.model.use_vq3d else 0
        self.second_phase = self.vq_phase + int((num_steps - self.vq_phase) * self.upsampling_train_ratio)
        anneal = max(1, int(0.8 * (self.second_phase - self.vq_phase)))  # epochs of phase 2 (StepLR needs >= 1)
        d_params = (
            list(self.model.image_reconstruction_network.parameters())
            + list(self.model.subspace_restriction_module_hi.parameters())
            + list(self.model.subspace_restriction_module_lo.parameters())
            + list(self.model.anomaly_detection_module.parameters())
        )
        if getattr(self.model, "general_reconstruction_network", None) is not None:
            d_params += list(self.model.general_reconstruction_network.parameters())
        optimizer_d = torch.optim.Adam(
            params=d_params,
            lr=0.0002,
        )
        scheduler_d = torch.optim.lr_scheduler.StepLR(optimizer_d, anneal, gamma=0.1)

        optimizer_u = torch.optim.Adam(params=self.model.upsampling_module.parameters(), lr=0.0002)
        optimizers = ({"optimizer": optimizer_d, "lr_scheduler": scheduler_d}, {"optimizer": optimizer_u})
        if self.model.use_vq3d:  # the codebooks follow EMA updates; the optimiser trains encoders and decoder
            params = [p for p in self.model.discrete_latent_model.parameters() if p.requires_grad]
            return (*optimizers, {"optimizer": torch.optim.Adam(params=params, lr=0.0002)})
        return optimizers

    def on_train_start(self) -> None:
        """Set up model before training begins.

        Performs the following steps:
        1. Validates that pre_processor uses no normalization
        2. Load pretrained weights of the discrete model (only for 2D models)

        Raises:
            ValueError: If transforms contain normalization.
        """
        if self.pre_processor and extract_transforms_by_type(self.pre_processor.transform, Normalize):
            msg = "Transforms for DSR should not contain Normalize."
            raise ValueError(msg)

        # Only 2D models load the pretrained discrete model (3D: frozen encoder, or a VQ model trained here)
        if not (self.model.use_3d_encoder or self.model.use_vq3d):
            ckpt: Path = self.prepare_pretrained_model()
            self.model.load_pretrained_discrete_model_weights(ckpt, self.device)

    def on_train_epoch_start(self) -> None:
        """Display a message when starting to train the upsampling module; switch the 3D VQ model's phase."""
        if self.current_epoch == self.second_phase:
            logger.info("Now training upsampling module.")
        if self.model.use_vq3d:  # learn codebooks (EMA) and train the discrete model only in its own phase
            learn = self.current_epoch < self.vq_phase
            self.model.discrete_latent_model.vq_vae_top.learn = learn
            self.model.discrete_latent_model.vq_vae_bot.learn = learn
            for name, parameter in self.model.discrete_latent_model.named_parameters():
                parameter.requires_grad = learn and "_embedding" not in name

    def on_train_epoch_end(self) -> None:
        """Step the phase-2 learning-rate decay (manual optimisation never steps schedulers itself)."""
        if self.vq_phase <= self.current_epoch < self.second_phase:
            self.lr_schedulers().step()

    def training_step(self, batch: Batch) -> STEP_OUTPUT:
        """Training Step of DSR.

        During the first phase, feeds the original image and simulated anomaly
        mask. During second phase, feeds a generated anomalous image to train
        the upsampling module.

        Args:
            batch (Batch): Input batch containing image, label and mask

        Returns:
            STEP_OUTPUT: Dictionary containing the loss value

        Example:
            >>> from anomalib.data import Batch
            >>> model = Dsr()
            >>> batch = Batch(
            ...     image=torch.randn(8, 3, 256, 256),
            ...     label=torch.zeros(8)
            ... )
            >>> output = model.training_step(batch)
            >>> isinstance(output, dict)
            True
            >>> "loss" in output
            True
        """
        ph1_opt, ph2_opt, *vq_opt = self.optimizers()

        if self.current_epoch < self.vq_phase:
            # 3D from scratch: learn the discrete model on normal volumes (reconstruction + commitment losses)
            dlm = self.model.discrete_latent_model
            loss = (
                F.mse_loss(dlm(batch.image)["recon_image"], batch.image) + dlm.vq_vae_top.loss + dlm.vq_vae_bot.loss
            )
            vq_opt[0].zero_grad()
            self.manual_backward(loss)
            vq_opt[0].step()

        elif self.current_epoch < self.second_phase:
            # we are not yet training the upsampling module: we are only using
            # the first optimizer
            input_image = batch.image
            # Create anomaly masks
            anomaly_mask = self.quantized_anomaly_generator.augment_batch(input_image)
            # Generate model prediction
            model_outputs = self.model(input_image, anomaly_mask)
            # Compute loss
            loss = self.second_stage_loss(
                model_outputs["recon_feat_hi"],
                model_outputs["recon_feat_lo"],
                model_outputs["embedding_bot"],
                model_outputs["embedding_top"],
                input_image,
                model_outputs["obj_spec_image"],
                model_outputs["anomaly_map"],
                model_outputs["true_anomaly_map"],
            )

            # compute manual optimizer step (backprop general reconstruction separately to halve peak 3D VRAM)
            ph1_opt.zero_grad()
            self.manual_backward(loss)
            if self.model.use_3d_encoder and getattr(self.model, "general_reconstruction_network", None) is not None:
                gen_clean = self.model._reconstruct_3d_general(
                    model_outputs["embedding_bot"],
                    model_outputs["embedding_top"],
                    input_image.shape[2:],
                )
                gen_loss = 10.0 * F.mse_loss(gen_clean, input_image)
                self.manual_backward(gen_loss)
                loss = loss + gen_loss.detach()
            ph1_opt.step()

        else:
            # we are training the upsampling module
            input_image = batch.image
            # Generate anomalies
            input_image, anomaly_maps = self.perlin_generator(input_image)
            # Get model prediction
            model_outputs = self.model(input_image)
            # Calculate loss
            loss = self.third_stage_loss(model_outputs["anomaly_map"], anomaly_maps)

            # compute manual optimizer step
            ph2_opt.zero_grad()
            self.manual_backward(loss)
            ph2_opt.step()

        self.log("train_loss", loss.item(), on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss}

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Validation step of DSR.

        The Softmax predictions of the anomalous class are used as anomaly map.

        Args:
            batch (Batch): Input batch containing image, label and mask
            *args: Additional positional arguments (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            STEP_OUTPUT: Dictionary containing predictions and batch information

        Example:
            >>> from anomalib.data import Batch
            >>> model = Dsr()
            >>> batch = Batch(
            ...     image=torch.randn(8, 3, 256, 256),
            ...     label=torch.zeros(8)
            ... )
            >>> output = model.validation_step(batch)
            >>> isinstance(output, Batch)
            True
        """
        del args, kwargs  # These variables are not used.

        predictions = self.model(batch.image)
        return batch.update(**predictions._asdict())

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Required trainer arguments.

        Returns:
            dict[str, Any]: Dictionary of trainer arguments

        Example:
            >>> model = Dsr()
            >>> model.trainer_arguments
            {'num_sanity_val_steps': 0, 'max_epochs': 1}
        """
        return {"num_sanity_val_steps": 0, "max_epochs": 1}

    @property
    def learning_type(self) -> LearningType:
        """Return the learning type of the model.

        Returns:
            LearningType: Learning type of the model.

        Example:
            >>> model = Dsr()
            >>> model.learning_type
            <LearningType.ONE_CLASS: 'one_class'>
        """
        return LearningType.ONE_CLASS

    @classmethod
    def configure_pre_processor(cls, image_size: tuple[int, int] | None = None) -> PreProcessor | None:
        """Configure default pre-processor for DSR.

        Note:
            Imagenet normalization is not used in this model.
            Returns None when using 3D encoder (volumetric data).

        Args:
            image_size (tuple[int, int] | None, optional): Target image size.
                Defaults to ``(256, 256)``.

        Returns:
            PreProcessor | None: Configured pre-processor with resize transform,
                or None if using 3D volumetric data.
        """
        image_size = image_size or (256, 256)
        transform = Compose([Resize(image_size, antialias=True)])
        return PreProcessor(transform=transform)
