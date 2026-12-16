# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ResEnc-L encoder: the stage pyramid the methods see through VolumetricFeatureExtractor (random weights, CPU)."""

import torch

from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor


def test_resencl_pyramid() -> None:
    extractor = VolumetricFeatureExtractor("resencl", 1, 0, {}, layers=["layer1", "layer2", "layer3", "layer4"])
    assert extractor.out_dims == [128, 256, 320, 320]  # ResEnc-L stages at strides 4, 8, 16, 32
    features = extractor(torch.randn(1, 1, 64, 64, 64))
    assert [tuple(f.shape[1:]) for f in features.values()] == [(128, 16, 16, 16), (256, 8, 8, 8), (320, 4, 4, 4),
                                                               (320, 2, 2, 2)]
    assert all(torch.isfinite(f).all() for f in features.values())
