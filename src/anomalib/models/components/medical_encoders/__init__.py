# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Medical image encoders for 3D volumetric anomaly detection.

This module provides encoder wrappers that adapt 3D medical imaging encoders
(Primus, ResidualEncoderUNet) to work with the anomalib model interface.

Classes:
    MedicalImageEncoder: Base interface for 3D medical image encoders.
    PrimusAdapter: Adapter for Primus 3D encoder.
    ResidualEncoderUNetAdapter: Adapter for ResidualEncoderUNet 3D encoder.
    SliceAggregator: Aggregates 3D features across depth dimension.

Example:
    >>> from anomalib.models.components.medical_encoders import PrimusAdapter
    >>> from anomalib.models.components.medical_encoders import build_medical_encoder
    >>> # Build encoder from config
    >>> encoder = build_medical_encoder(config)
    >>> # Forward pass with 3D input
    >>> features = encoder(volume)  # (B, C, D, H, W)
"""

from .base import MedicalImageEncoder
from .primus_adapter import PrimusAdapter
from .resenc_adapter import ResEncLAdapter, ResidualEncoderUNetAdapter
from .spectre_adapter import SpectreAdapter
from .factory import build_medical_encoder

__all__ = [
    "MedicalImageEncoder",
    "PrimusAdapter",
    "ResEncLAdapter",
    "ResidualEncoderUNetAdapter",
    "SpectreAdapter",
    "build_medical_encoder",
]
