# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Primus adapter: strict nnssl checkpoint loading with position-embedding resize (tiny random model, CPU)."""

from pathlib import Path

import pytest
import torch

pytest.importorskip("dynamic_network_architectures")

from dynamic_network_architectures.architectures.primus import Primus  # noqa: E402

from anomalib.models.components.medical_encoders import PrimusAdapter  # noqa: E402

ARCH = {"input_channels": 1, "embed_dim": 48, "patch_embed_size": (8, 8, 8), "input_shape": (64, 64, 64),
        "encoder_eva_depth": 3, "encoder_eva_numheads": 2, "init_values": None, "scale_attn_inner": False}


def _fake_checkpoint(path: Path) -> None:
    net = Primus(input_channels=1, embed_dim=48, patch_embed_size=(8, 8, 8), num_classes=1, eva_depth=3,
                 eva_numheads=2, input_shape=(64, 64, 64), use_rot_pos_emb=True)
    torch.nn.init.normal_(net.eva.pos_embed)  # make the resize visible
    plan = {"architecture_plans": {"arch_class_name": "PrimusX", "arch_kwargs": ARCH}}
    torch.save({"network_weights": net.state_dict(), "nnssl_adaptation_plan": plan}, path)


def test_loads_resizes_and_matches_eva(tmp_path: Path) -> None:
    _fake_checkpoint(tmp_path / "ckpt.pth")
    enc = PrimusAdapter(input_shape=(32, 32, 32), pretrained_path=str(tmp_path / "ckpt.pth")).eval()
    assert enc.eva.pos_embed.shape == (1, 4**3, 48)  # 8^3 pretraining grid resized to 4^3
    x = torch.rand(2, 1, 32, 32, 32)
    with torch.no_grad():
        out = enc(x)
        z = (x - x.mean(dim=(1, 2, 3, 4), keepdim=True)) / x.std(dim=(1, 2, 3, 4), keepdim=True)
        ref, _ = enc.eva.forward_features(enc.patch_embed(z).flatten(2).transpose(1, 2))
    assert out["layer0"].shape == (2, 48, 4, 4, 4)
    assert all(t.is_contiguous() for t in out.values())
    torch.testing.assert_close(out["layer0"].flatten(2).transpose(1, 2), ref)
    with torch.no_grad():
        assert enc(torch.rand(1, 1, 16, 32, 48))["layer1"].shape == (1, 48, 2, 4, 6)  # other grids work too
