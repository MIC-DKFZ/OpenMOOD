"""Lightning model for UniNet."""

# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch.optim.lr_scheduler import MultiStepLR

from anomalib import LearningType
from anomalib.data import Batch
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .components import UniNetLoss
from .torch_model import UniNetModel


class UniNet(AnomalibModule):
    """UniNet model for anomaly detection.

    Args:
        student_backbone (str): The backbone model to use for the student network. Defaults to "wide_resnet50_2".
        teacher_backbone (str): The backbone model to use for the teacher network. Defaults to "wide_resnet50_2".
        temperature (float): Temperature parameter used for contrastive loss. Controls the temperature of the student
            and teacher similarity computation. Defaults to 0.1.
        encoder_name (str | None, optional): Name of 3D encoder for volumetric data.
            Defaults to None.
        input_channels (int, optional): Number of input channels for 3D encoder.
            Defaults to 3.
        encoder_config (dict[str, Any] | None, optional): Configuration for 3D encoder.
            Defaults to None.
        pre_processor (PreProcessor | bool, optional): Preprocessor instance or bool flag. Defaults to True.
        post_processor (PostProcessor | bool, optional): Postprocessor instance or bool flag. Defaults to True.
        evaluator (Evaluator | bool, optional): Evaluator instance or bool flag. Defaults to True.
        visualizer (Visualizer | bool, optional): Visualizer instance or bool flag. Defaults to True.
    """

    def __init__(
        self,
        student_backbone: str = "wide_resnet50_2",
        teacher_backbone: str = "wide_resnet50_2",
        temperature: float = 0.1,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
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

        self._encoder_name = encoder_name
        self._encoder_config = encoder_config
        self.is_3d = encoder_name is not None

        # The original builds the full (positions x positions) similarity per layer; for ResEnc-L's 32^3 layer1 (128^3
        # input) that loss peaks at ~28 GiB, so the same softmax diagonal is computed from row blocks instead
        self.loss = UniNetLoss(temperature=temperature, row_chunk=4096 if encoder_name == "resencl" else None)
        self.model = UniNetModel(
            student_backbone=student_backbone,
            teacher_backbone=teacher_backbone,
            loss=self.loss,
            encoder_name=encoder_name,
            input_channels=input_channels,
            encoder_config=encoder_config,
        )

    @classmethod
    def configure_pre_processor(cls) -> None:
        """Configure the default pre-processor for UniNet3D.

        Returns:
            None: No pre-processing needed for 3D volumetric input.
        """
        return None

    def training_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Perform a training step of UniNet."""
        del args, kwargs

        loss = self.model(images=batch.image, masks=batch.gt_mask, labels=batch.gt_label)

        self.log("train_loss", loss.item(), on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss}

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Perform a validation step of UniNet."""
        del args, kwargs
        if batch.image is None or not isinstance(batch.image, torch.Tensor):
            msg = "Expected batch.image to be a tensor, but got None or non-tensor type"
            raise ValueError(msg)

        predictions = self.model(batch.image)
        return batch.update(**predictions._asdict())

    def configure_optimizers(self) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
        """Configure optimizers for training.

        Returns:
            tuple[torch.optim.Optimizer, torch.optim.Optimizer]: Optimizers for student and target teacher.
        """
        optimizer = torch.optim.AdamW(
            [
                {"params": self.model.student.parameters()},
                {"params": self.model.bottleneck.parameters()},
                {"params": self.model.dfs.parameters()},
                {"params": self.model.teachers.target_teacher.parameters(), "lr": 1e-6}
                if self.is_3d
                else {"params": self.model.teachers.target_teacher.parameters(), "lr": 1e-6},
            ],
            lr=5e-3,
            betas=(0.9, 0.999),
            weight_decay=1e-5,
            eps=1e-10,
            amsgrad=True,
        )
        milestones = [
            int(self.trainer.max_steps * 0.8) if self.trainer.max_steps != -1 else (self.trainer.max_epochs * 0.8),
        ]
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.2)
        return [optimizer], [scheduler]

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Does not require any trainer arguments."""
        return {"max_epochs": 1}

    @property
    def learning_type(self) -> LearningType:
        """The model uses one-class learning."""
        return LearningType.ONE_CLASS
