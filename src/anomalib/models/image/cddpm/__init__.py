# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""cDDPM: Conditional DDPM for 3D Anomaly Detection.

3D adaptation of "Unsupervised anomaly localization using iterative image editing
with diffusion models" for volumetric brain MRI anomaly detection.

Reference:
  Behrendt et al., "Supervised Anomaly Detection with Diffusion Models", MIDL 2024.
  https://github.com/FinnBehrendt/Supervised-Anomaly-Detection-with-Diffusion-Models
"""

from .lightning_model import Cddpm

__all__ = ["Cddpm"]
