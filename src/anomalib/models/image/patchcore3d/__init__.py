# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PatchCore3D model for volumetric anomaly detection.

This module provides the PatchCore3D model implementation for anomaly detection
in 3D volumetric medical images using pretrained 3D encoders.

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
    ... )
"""

from .lightning_model import Patchcore3D

__all__ = ["Patchcore3D"]
