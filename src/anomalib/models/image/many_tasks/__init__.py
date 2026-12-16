# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Many-Tasks-Make-Light-Work (MTMTLW) 3D anomaly detection model."""

from .lightning_model import ManyTasks
from .tasks import fold_datasets
from .torch_model import ManyTasksModel

__all__ = ["ManyTasks", "ManyTasksModel", "fold_datasets"]
