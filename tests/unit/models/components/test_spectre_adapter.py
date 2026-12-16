# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SPECTRE adapter: crop tiling/stitching and Patchcore3D's 3D anomaly map (random weights, no download)."""

import pytest
import torch

pytest.importorskip("spectre")

from anomalib.models import Patchcore3D  # noqa: E402
from anomalib.models.components.medical_encoders import SpectreAdapter  # noqa: E402

CFG = {"pretrained_path": None, "block_indices": (1,), "crop_size": (16, 16, 16)}


def test_tiled_features_match_per_crop_forward() -> None:
    enc = SpectreAdapter(pretrained_path=None, block_indices=(1,), crop_size=(16, 16, 16)).eval()
    x = torch.rand(1, 1, 32, 32, 32)
    with torch.no_grad():
        out = enc(x)["layer0"]  # 2x2x2 crops, each a 1x1x2 token grid
        assert out.shape == (1, enc.output_channels, 2, 2, 4)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    crop = x[:, :, 16 * i : 16 * i + 16, 16 * j : 16 * j + 16, 16 * k : 16 * k + 16]
                    ref = enc.backbone.forward_intermediates(crop, indices=[1], norm=True, intermediates_only=True)[0]
                    torch.testing.assert_close(out[..., i : i + 1, j : j + 1, 2 * k : 2 * k + 2], ref)


def test_patchcore3d_returns_volume_sized_map() -> None:
    model = Patchcore3D(encoder_name="spectre", input_channels=1, output_channels=0, encoder_config=dict(CFG))
    x = torch.rand(2, 1, 32, 32, 32)
    model.model.train()
    model.model(x)
    model.model.subsample_embedding(0.5)
    model.model.eval()
    pred = model.model(x)
    assert pred.anomaly_map.shape == (2, 1, 32, 32, 32)
    assert pred.pred_score.shape == (2,)
