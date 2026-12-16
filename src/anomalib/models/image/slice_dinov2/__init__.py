# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""2D foundation-model (DINOv2) axial-slice PatchCore baseline for 3D volumes."""

from .lightning_model import SliceDINOv2PatchCore
from .torch_model import SliceDINOv2PatchCoreModel

__all__ = ["SliceDINOv2PatchCore", "SliceDINOv2PatchCoreModel"]
