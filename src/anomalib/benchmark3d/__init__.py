# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Plugin protocol, external model registry, and CLI for the 3D medical anomaly detection benchmark."""

from .protocol import Base3DAnomalyModel
from .registry import get_registered_models, load_custom_model, register_3d_model
from .resolution import DEFAULT_RESOLUTION, format_resolution_display, format_resolution_tag, parse_resolution

__all__ = [
    "Base3DAnomalyModel",
    "DEFAULT_RESOLUTION",
    "format_resolution_display",
    "format_resolution_tag",
    "get_registered_models",
    "load_custom_model",
    "parse_resolution",
    "register_3d_model",
]
