# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning Implementation of the CFA Model.

CFA: Coupled-hypersphere-based Feature Adaptation for Target-Oriented Anomaly
Localization.

Paper: https://arxiv.org/abs/2206.04325

This implementation uses PyTorch Lightning for training and inference.

Example:
    >>> from anomalib.data import MVTecAD
    >>> from anomalib.models import Cfa
    >>> from anomalib.engine import Engine

    >>> # Initialize model and data
    >>> datamodule = MVTecAD()
    >>> model = Cfa()

    >>> # Train using the Engine
    >>> engine = Engine()
    >>> engine.fit(model=model, datamodule=datamodule)

    >>> # Get predictions
    >>> predictions = engine.predict(model=model, datamodule=datamodule)

    >>> # Configure pre-processor to reproduce paper settings
    >>> pre_processor = Cfa.configure_pre_processor(
    ...     image_size=(256, 256),
    ...     center_crop_size=(224, 224)
    ... )
"""

import logging
from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torchvision.transforms.v2 import CenterCrop, Compose, Normalize, Resize

from anomalib import LearningType
from anomalib.data import Batch
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .loss import CfaLoss
from .torch_model import CfaModel

logger = logging.getLogger(__name__)

__all__ = ["Cfa"]


class Cfa(AnomalibModule):
    """CFA Lightning Module.

    The CFA model performs anomaly detection and localization using coupled
    hypersphere-based feature adaptation.

    Args:
        backbone (str): Name of the backbone CNN network.
            Defaults to ``"wide_resnet50_2"``.
        gamma_c (int, optional): Centroid loss weight parameter.
            Defaults to ``1``.
        gamma_d (int, optional): Distance loss weight parameter.
            Defaults to ``1``.
        num_nearest_neighbors (int): Number of nearest neighbors to consider.
            Defaults to ``3``.
        num_hard_negative_features (int): Number of hard negative features to use.
            Defaults to ``3``.
        radius (float): Radius of the hypersphere for soft boundary search.
            Defaults to ``1e-5``.
        pre_processor (PreProcessor | bool, optional): Pre-processor instance or
            boolean flag.
            Defaults to ``True``.
        post_processor (PostProcessor | bool, optional): Post-processor instance or
            boolean flag.
            Defaults to ``True``.
        evaluator (Evaluator | bool, optional): Evaluator instance or boolean flag.
            Defaults to ``True``.
        visualizer (Visualizer | bool, optional): Visualizer instance or boolean
            flag.
            Defaults to ``True``.
    """

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        gamma_c: int = 1,
        gamma_d: int = 1,
        num_nearest_neighbors: int = 3,
        num_hard_negative_features: int = 3,
        radius: float = 1e-5,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
        # Anomalib's Auxiliary Components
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
        self.model: CfaModel = CfaModel(
            backbone=backbone,
            gamma_c=gamma_c,
            gamma_d=gamma_d,
            num_nearest_neighbors=num_nearest_neighbors,
            num_hard_negative_features=num_hard_negative_features,
            radius=radius,
            encoder_name=encoder_name,
            input_channels=input_channels,
            encoder_config=encoder_config,
        )
        self.loss = CfaLoss(
            num_nearest_neighbors=num_nearest_neighbors,
            num_hard_negative_features=num_hard_negative_features,
            radius=radius,
            scale_relative_margin=encoder_name is not None,
        )

    @classmethod
    def configure_pre_processor(
        cls,
        image_size: tuple[int, int] | None = None,
        center_crop_size: tuple[int, int] | None = None,
    ) -> PreProcessor | None:
        """Configure the default pre-processor for CFA.

        If valid center_crop_size is provided, the pre-processor will
        also perform center cropping, according to the official implementation.
        https://github.com/sungwool/CFA_for_anomaly_localization/blob/07080868be8dbf7fd5573255bd32c7f7785e7c34/trainer_cfa.py#L68C41-L68C72

        Returns None when no preprocessing is needed (e.g., for 3D volumetric data).

        Args:
            image_size (tuple[int, int] | None, optional): Target size for
                resizing. Defaults to ``(256, 256)``.
            center_crop_size (tuple[int, int] | None, optional): Size for center
                cropping. Defaults to ``None``.

        Returns:
            PreProcessor | None: Configured pre-processor instance, or None for 3D data.

        Raises:
            ValueError: If at least one dimension of ``center_crop_size`` is larger
                than correspondent ``image_size`` dimension.

        Example:
            >>> pre_processor = CFA.configure_pre_processor(
            ...     image_size=(256, 256)
            ... )
            >>> transformed_image = pre_processor(image)
        """
        return None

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

    def on_train_start(self) -> None:
        """Initialize the centroid for memory bank computation and sync adaptive radius."""
        self.model.initialize_centroid(data_loader=self.trainer.datamodule.train_dataloader())
        with torch.no_grad():
            self.loss.radius.data.copy_(self.model.radius.data.to(self.loss.radius.device))

    def training_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Perform a training step.

        Args:
            batch (Batch): Input batch containing images and metadata.
            *args: Additional positional arguments (unused).
            **kwargs: Additional keyword arguments (unused).

        Returns:
            STEP_OUTPUT: Dictionary containing the loss value.
        """
        del args, kwargs  # These variables are not used.

        distance = self.model(batch.image)
        loss = self.loss(distance)
        return {"loss": loss}

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Perform a validation step.

        Args:
            batch (Batch): Input batch containing images and metadata.
            *args: Additional positional arguments (unused).
            **kwargs: Additional keyword arguments (unused).

        Returns:
            STEP_OUTPUT: Batch object updated with model predictions.
        """
        del args, kwargs  # These variables are not used.

        predictions = self.model(batch.image)
        return batch.update(**predictions._asdict())

    @staticmethod
    def backward(loss: torch.Tensor, *args, **kwargs) -> None:
        """Perform backward pass.

        Args:
            loss (torch.Tensor): Computed loss value.
            *args: Additional positional arguments (unused).
            **kwargs: Additional keyword arguments (unused).

        Note:
            Uses ``retain_graph=True`` due to computational graph requirements.
            See CVS-122673 for more details.
        """
        del args, kwargs  # These variables are not used.

        # TODO(samet-akcay): Investigate why retain_graph is needed.
        # CVS-122673
        loss.backward(retain_graph=True)

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Get CFA-specific trainer arguments.

        Returns:
            dict[str, Any]: Dictionary containing trainer configuration:
                - ``gradient_clip_val``: Set to ``0`` to disable gradient clipping
                - ``num_sanity_val_steps``: Set to ``0`` to skip validation sanity
                  checks
        """
        return {"gradient_clip_val": 0, "num_sanity_val_steps": 0, "max_epochs": 1}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Configure the optimizer.

        Returns:
            torch.optim.Optimizer: AdamW optimizer configured with:
                - Learning rate: ``1e-3``
                - Weight decay: ``5e-4``
                - AMSGrad: ``True``
        """
        return torch.optim.AdamW(
            params=self.model.descriptor.parameters(),  # the backbone is a frozen feature extractor
            lr=1e-3,
            weight_decay=5e-4,
            amsgrad=True,
        )

    @property
    def learning_type(self) -> LearningType:
        """Get the learning type.

        Returns:
            LearningType: Indicates this is a one-class classification model.
        """
        return LearningType.ONE_CLASS
