# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PatchCore3D: Volumetric Anomaly Detection using 3D Medical Image Encoders.

This module implements the PatchCore3D model for anomaly detection in 3D
volumetric medical images using pretrained 3D encoders (Primus, ResidualEncoderUNet).

The model uses a memory bank of patch features extracted from a 3D CNN backbone
to detect anomalies by comparing test volume patches against stored features
using nearest neighbor search.

Example:
    >>> from anomalib.data import MedicalMVTec3D
    >>> from anomalib.models import Patchcore3D
    >>> from anomalib.engine import Engine

    >>> # Initialize model and data
    >>> datamodule = MedicalMVTec3D()
    >>> model = Patchcore3D(
    ...     encoder_name="primus",
    ...     input_channels=1,
    ...     output_channels=512,
    ...     encoder_config={
    ...         "patch_embed_size": (2, 4, 4),
    ...         "input_shape": (16, 64, 64),
    ...         "eva_depth": 16,
    ...     },
    ...     coreset_sampling_ratio=0.1,
    ... )

    >>> # Train using the Engine
    >>> engine = Engine()
    >>> engine.fit(model=model, datamodule=datamodule)

    >>> # Get predictions
    >>> predictions = engine.predict(model=model, datamodule=datamodule)

Paper: https://arxiv.org/abs/2106.08265 (adapted for 3D)

See Also:
    - :class:`anomalib.models.image.patchcore3d.torch_model.Patchcore3DModel`:
        PyTorch implementation of the PatchCore3D model architecture
    - :class:`anomalib.models.components.medical_encoders.PrimusAdapter`:
        Primus 3D encoder adapter
    - :class:`anomalib.models.components.medical_encoders.ResidualEncoderUNetAdapter`:
        ResidualEncoderUNet 3D encoder adapter
"""

import logging
from collections.abc import Sequence
from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import nn

from anomalib import LearningType, PrecisionType
from anomalib.data import Batch
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule, MemoryBankMixin
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .torch_model import Patchcore3DModel

logger = logging.getLogger(__name__)


class Patchcore3D(MemoryBankMixin, AnomalibModule):
    """PatchCore3D Lightning Module for volumetric anomaly detection.

    This class implements the PatchCore algorithm adapted for 3D volumetric
    medical imaging data. Features are extracted from a 3D CNN backbone and
    stored in a memory bank. Anomalies are detected by comparing test volume
    patches with the stored features using nearest neighbor search.

    The model works in two phases:
    1. Training: Extract and store patch features from normal training volumes
    2. Inference: Compare test volume patches against stored features to detect
       anomalies

    Args:
        encoder_name (str): Name of the 3D encoder. Options: ``"primus"``,
            ``"residual_unet"``.
        input_channels (int): Number of input channels (e.g., 1 for CT/MRI).
        output_channels (int): Embedding dimension for output features.
        encoder_config (dict[str, Any] | None, optional): Additional encoder
            configuration. For primus: patch_embed_size, input_shape, eva_depth.
            For residual_unet: n_stages, features_per_stage, kernel_sizes, etc.
            Defaults to ``None``.
        coreset_sampling_ratio (float, optional): Ratio for coreset sampling to
            subsample embeddings. Defaults to ``0.1``.
        num_neighbors (int, optional): Number of nearest neighbors to use.
            Defaults to ``9``.
        max_tokens_per_volume (int | None, optional): Random tokens per training volume kept in the memory
            bank. Defaults to ``None`` (all).
        precision (str | PrecisionType, optional): Precision type for model
            computations. Can be either a string (``"float32"``, ``"float16"``)
            or a :class:`PrecisionType` enum value. Defaults to ``float32``.
        pre_processor (PreProcessor | bool, optional): Pre-processor instance or
            bool flag. Defaults to ``True``.
        post_processor (PostProcessor | bool, optional): Post-processor instance
            or bool flag. Defaults to ``True``.
        evaluator (Evaluator | bool, optional): Evaluator instance or bool flag.
            Defaults to ``True``.
        visualizer (Visualizer | bool, optional): Visualizer instance or bool
            flag. Defaults to ``True``.

    Example:
        >>> from anomalib.models import Patchcore3D
        >>> model = Patchcore3D(
        ...     encoder_name="primus",
        ...     input_channels=1,
        ...     output_channels=512,
        ...     encoder_config={
        ...         "patch_embed_size": (2, 4, 4),
        ...         "input_shape": (16, 64, 64),
        ...     },
        ...     coreset_sampling_ratio=0.1,
        ... )

    See Also:
        - :class:`anomalib.models.components.AnomalibModule`:
            Base class for all anomaly detection models
        - :class:`anomalib.models.components.MemoryBankMixin`:
            Mixin class for models using feature memory banks
    """

    def __init__(
        self,
        encoder_name: str,
        input_channels: int,
        output_channels: int,
        encoder_config: dict[str, Any] | None = None,
        coreset_sampling_ratio: float = 0.1,
        num_neighbors: int = 9,
        max_tokens_per_volume: int | None = None,
        precision: str | PrecisionType = PrecisionType.FLOAT32,
        pre_processor: nn.Module | bool = True,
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

        self.model: Patchcore3DModel = Patchcore3DModel(
            encoder_name=encoder_name,
            input_channels=input_channels,
            output_channels=output_channels,
            encoder_config=encoder_config,
            num_neighbors=num_neighbors,
            max_tokens_per_volume=max_tokens_per_volume,
        )
        self.coreset_sampling_ratio = coreset_sampling_ratio

        if isinstance(precision, str):
            precision = PrecisionType(precision.lower())

        if precision == PrecisionType.FLOAT16:
            self.model = self.model.half()
        elif precision == PrecisionType.FLOAT32:
            self.model = self.model.float()
        else:
            msg = f"""Unsupported precision type: {precision}.
            Supported types are: {PrecisionType.FLOAT16}, {PrecisionType.FLOAT32}."""
            raise ValueError(msg)

    @classmethod
    def configure_pre_processor(
        cls,
        image_size: tuple[int, int] | None = None,
        center_crop_size: tuple[int, int] | None = None,
    ) -> PreProcessor:
        """Configure the default pre-processor for PatchCore3D.

        Args:
            image_size (tuple[int, int] | None, optional): Target size for
                resizing. Defaults to ``(256, 256)``.
            center_crop_size (tuple[int, int] | None, optional): Size for
                center cropping. Defaults to ``None``.

        Returns:
            PreProcessor: Configured pre-processor instance.
        """
        from torchvision.transforms.v2 import CenterCrop, Compose, Normalize, Resize

        image_size = image_size or (256, 256)

        if center_crop_size is not None:
            if center_crop_size[0] > image_size[0] or center_crop_size[1] > image_size[1]:
                msg = f"Center crop size {center_crop_size} cannot be larger than image size {image_size}."
                raise ValueError(msg)
            transform = Compose([
                Resize(image_size, antialias=True),
                CenterCrop(center_crop_size),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            transform = Compose([
                Resize(image_size, antialias=True),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        return PreProcessor(transform=transform)

    @staticmethod
    def configure_optimizers() -> None:
        """Configure optimizers.

        Returns:
            None: PatchCore3D requires no optimization.
        """
        return

    def training_step(self, batch: Batch, *args, **kwargs) -> None:
        """Generate feature embedding of the batch.

        Args:
            batch (Batch): Input batch containing volume and metadata
            *args: Additional arguments (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            torch.Tensor: Dummy loss tensor for Lightning compatibility

        Note:
            The method stores embeddings in ``self.embeddings`` for later use in
            ``fit()``.
        """
        del args, kwargs
        _ = self.model(batch.image)
        return torch.tensor(0.0, requires_grad=True, device=self.device)

    def fit(self) -> None:
        """Apply subsampling to the embedding collected from the training set.

        This method applies coreset subsampling to reduce memory requirements.
        """
        logger.info("Applying core-set subsampling to get the embedding.")
        self.model.subsample_embedding(self.coreset_sampling_ratio)
        self._is_fitted = torch.tensor([True], device=self.device)

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Generate predictions for a batch of volumes.

        Args:
            batch (Batch): Input batch containing volumes and metadata
            *args: Additional arguments (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            STEP_OUTPUT: Batch with added predictions
        """
        del args, kwargs

        predictions = self.model(batch.image)

        return batch.update(**predictions._asdict())

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Get default trainer arguments for PatchCore3D.

        Returns:
            dict[str, Any]: Trainer arguments
                - ``gradient_clip_val``: ``0`` (no gradient clipping needed)
                - ``max_epochs``: ``1`` (single pass through training data)
                - ``num_sanity_val_steps``: ``0`` (skip validation sanity checks)
                - ``devices``: ``1`` (only single gpu supported)
        """
        return {"gradient_clip_val": 0, "max_epochs": 1, "num_sanity_val_steps": 0, "devices": 1}

    @property
    def learning_type(self) -> LearningType:
        """Get the learning type.

        Returns:
            LearningType: Always ``LearningType.ONE_CLASS`` as PatchCore3D only
                trains on normal samples
        """
        return LearningType.ONE_CLASS

    @staticmethod
    def configure_post_processor() -> PostProcessor:
        """Configure the default post-processor.

        Returns:
            PostProcessor: Post-processor for one-class models that
                converts raw scores to anomaly predictions
        """
        return PostProcessor()
