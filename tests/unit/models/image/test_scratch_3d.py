# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""From-scratch 3D GANomaly and DSR: every training phase and inference on tiny volumes (CPU)."""

import torch

from anomalib.models.image.dsr.torch_model import DsrModel
from anomalib.models.image.ganomaly.torch_model import GanomalyModel


def test_ganomaly_native_3d() -> None:
    model = GanomalyModel(input_size=(32, 32, 32), num_input_channels=1, n_features=8, latent_vec_size=16)
    x = torch.rand(2, 1, 32, 32, 32)
    _, fake, latent_i, latent_o = model(x)
    assert fake.shape == x.shape
    assert latent_i.shape == latent_o.shape == (2, 16, 1, 1, 1)
    assert model.discriminator(x)[0].shape == (2,)
    conv = model.generator.encoder1.pyramid_features[0]
    assert 0.015 < conv.weight.std() < 0.025  # the DCGAN init reaches the inner layers
    assert not any(isinstance(m, torch.nn.BatchNorm3d) for m in model.modules())  # batch size 1: InstanceNorm
    assert not any(isinstance(m, torch.nn.Sigmoid) for m in model.discriminator.modules())  # logits
    model.eval()
    out = model(x)
    assert out.pred_score.shape == (2,)
    assert out.anomaly_map.shape == (2, 1, 32, 32, 32)


def test_dsr_from_scratch_3d_phases() -> None:
    torch.manual_seed(0)
    model = DsrModel(input_channels=1, spatial_dims=3, num_hiddens=16, num_residual_hiddens=8, embedding_dim=8)
    dlm = model.discrete_latent_model
    x = torch.rand(2, 1, 64, 64, 64)  # lo codes at 8^3: the restriction U-Net pools twice
    dlm.vq_vae_top.learn = dlm.vq_vae_bot.learn = True  # phase 0: codebooks learn from the encoder outputs
    recon = dlm(x)["recon_image"]
    assert recon.shape == x.shape
    assert dlm.vq_vae_bot.initialised and dlm.vq_vae_bot.loss > 0
    (torch.nn.functional.mse_loss(recon, x) + dlm.vq_vae_top.loss + dlm.vq_vae_bot.loss).backward()
    assert dlm._encoder_b._conv_1.weight.grad.abs().sum() > 0  # the encoder learns through both quantizers
    dlm.vq_vae_top.learn = dlm.vq_vae_bot.learn = False
    mask = torch.zeros(2, 1, 64, 64, 64)
    mask[:, :, 16:48, 16:48, 16:48] = 1
    out = model(x, mask)  # phase 2: codebook defects inside the mask
    assert out["anomaly_map"].shape == (2, 2, 64, 64, 64)
    assert out["true_anomaly_map"].shape == (2, 1, 64, 64, 64)
    assert out["true_anomaly_map"][:, :, 0].sum() == 0  # the defect stays inside the (blocky) mask
    assert out["recon_feat_hi"].shape == out["embedding_bot"].shape == (2, 8, 16, 16, 16)
    assert model(x)["anomaly_map"].shape == (2, 2, 64, 64, 64)  # phase 3
    model.eval()
    res = model(x)
    assert res.pred_score.shape == (2,)
    assert res.anomaly_map.shape == (2, 64, 64, 64)
