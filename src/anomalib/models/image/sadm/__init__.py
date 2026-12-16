# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SADM: Supervised Anomaly Detection with Diffusion Models (3D adaptation).

Paper: https://github.com/FinnBehrendt/Supervised-Anomaly-Detection-with-Diffusion-Models
MIDL 2024 - "Combining Reconstruction-based Unsupervised Anomaly Detection with
Supervised Segmentation for Brain MRIs"
"""

from .lightning_model import Sadm

__all__ = ["Sadm"]
