# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Bayesian Inverse-Problem UAD with Diffusion Prior (Roy et al., MICCAI 2026, UAD-DAPS).

Faithful plugin implementation of HuguesRoy/UAD_DAPS (arXiv:2609.24265) for Anomalib-3D:
  - Trains a 2D axial EDM score/denoiser UNet (Karras et al. preconditioning + EMA) on
    foreground axial slices extracted from the healthy 3D training volumes.
  - At inference, solves the annealed Bayesian inverse problem jointly over healthy
    reconstruction x0 and anomaly-mask logits a (M = sigmoid(a), anomaly map = 1 - M)
    via decoupled annealing posterior sampling (DAPS) with RMS-normalized Langevin
    updates, auto-balanced logit prior, and 2D spatial smoothness regularization.

Usage:
  python run_mood3d.py run daps_uad --dataset mood_brain --encoder spectre \
      --model-spec anomalib.benchmark3d.plugins.daps_uad:DAPSUAD --early-stop
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from monai.networks.nets.diffusion_model_unet import DiffusionModelUNet

from anomalib import LearningType
from anomalib.benchmark3d.registry import register_3d_model
from anomalib.data import InferenceBatch
from anomalib.models.components import AnomalibModule


class _EDMSchedule:
    """Karras EDM noise schedule matching HuguesRoy/UAD_DAPS var_schedule.py."""

    def __init__(
        self,
        p_mean: float = -1.2,
        p_std: float = 1.2,
        sigma_min: float = 0.05,
        sigma_max: float = 20.0,
        sigma_data: float = 0.5,
        rho: float = 7.0,
    ) -> None:
        self.p_mean = p_mean
        self.p_std = p_std
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.rho = rho

    def time_steps(self, step: torch.Tensor) -> torch.Tensor:
        smax = self.sigma_max ** (1.0 / self.rho)
        smin = self.sigma_min ** (1.0 / self.rho)
        return (smax + step * (smin - smax)) ** self.rho

    def sample_sigma(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.exp(self.p_mean + self.p_std * torch.randn((batch_size, 1, 1, 1), device=device, dtype=dtype))

    def c_skip(self, sigma: torch.Tensor) -> torch.Tensor:
        return (self.sigma_data**2) / (sigma**2 + self.sigma_data**2)

    def c_out(self, sigma: torch.Tensor) -> torch.Tensor:
        return (sigma * self.sigma_data) / torch.sqrt(self.sigma_data**2 + sigma**2)

    def c_in(self, sigma: torch.Tensor) -> torch.Tensor:
        return 1.0 / torch.sqrt(sigma**2 + self.sigma_data**2)

    def c_noise(self, sigma: torch.Tensor) -> torch.Tensor:
        return 0.25 * torch.log(sigma.clamp_min(1e-8))

    def loss_weight(self, sigma: torch.Tensor) -> torch.Tensor:
        return (self.sigma_data**2 + sigma**2) / ((sigma * self.sigma_data) ** 2 + 1e-8)


class DAPSUADModel(nn.Module):
    """Core EDM + DAPS Bayesian inverse-problem module returning InferenceBatch on 3D volumes."""

    def __init__(
        self,
        input_channels: int = 1,
        slice_stride: int = 4,
        train_slices_per_vol: int = 32,
        n_outer: int = 50,
        n_inner: int = 15,
        ode_steps: int = 2,
        c_anneal: float = 0.02,
        lam_logit_init: float = 0.1,
        lam_smooth: float = 1.0,
        mu_logit: float = 2.5,
        alpha: float = 1.0,
        delta_a: float = 1e-3,
        delta_x: float = 5e-3,
        eta_a_min: float = 1e-4,
        eta_a_max: float = 1e-2,
        ema_decay: float = 0.995,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.slice_stride = slice_stride
        self.train_slices_per_vol = train_slices_per_vol
        self.n_outer = n_outer
        self.n_inner = n_inner
        self.ode_steps = ode_steps
        self.c_anneal = c_anneal
        self.lam_logit_init = lam_logit_init
        self.lam_smooth = lam_smooth
        self.mu_logit = mu_logit
        self.alpha = alpha
        self.delta_a = delta_a
        self.delta_x = delta_x
        self.eta_a_min = eta_a_min
        self.eta_a_max = eta_a_max
        self.ema_decay = ema_decay

        self.schedule = _EDMSchedule()
        self.net = DiffusionModelUNet(
            spatial_dims=2,
            in_channels=input_channels,
            out_channels=input_channels,
            channels=(64, 128, 256, 256),
            attention_levels=(False, False, True, True),
            num_res_blocks=2,
            num_head_channels=(0, 0, 32, 32),
            norm_num_groups=32,
        )
        self.ema_net = copy.deepcopy(self.net)
        self.ema_net.requires_grad_(False)
        self.ema_net.eval()
        # Fixed 2D 4-neighbor Laplacian kernel for vectorized smoothness gradient in _grad_a_parts
        lap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32)
        self.register_buffer("_lap_kernel", lap.view(1, 1, 3, 3).repeat(input_channels, 1, 1, 1), persistent=False)

    @torch.no_grad()
    def update_ema(self) -> None:
        d = self.ema_decay
        for p_ema, p in zip(self.ema_net.parameters(), self.net.parameters(), strict=True):
            p_ema.data.mul_(d).add_(p.data, alpha=1.0 - d)

    def _predict_x0(self, net: nn.Module, x_sigma: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        c_skip = self.schedule.c_skip(sigma)
        c_out = self.schedule.c_out(sigma)
        c_in = self.schedule.c_in(sigma)
        # Scale c_noise to positive timestep range cleanly for sinusoidal embedding
        t_emb = (self.schedule.c_noise(sigma).reshape(-1) + 4.0) * 100.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x_sigma.is_cuda):
            f_pred = net(x=(c_in * x_sigma).to(torch.float32), timesteps=t_emb)
        return c_skip * x_sigma + c_out * f_pred.float()

    def training_loss(self, vol: torch.Tensor) -> torch.Tensor:
        """Compute EDM weighted denoising loss on foreground axial slices of a 3D volume (B,C,X,Y,Z)."""
        # Reshape (B, C, X, Y, Z) -> (B*Z, C, X, Y)
        b, c, x, y, z = vol.shape
        slices = vol.permute(0, 4, 1, 2, 3).reshape(b * z, c, x, y)
        # Prefer slices with non-zero foreground
        fg_mask = slices.amax(dim=(1, 2, 3)) > 1e-4
        fg_idx = torch.nonzero(fg_mask, as_tuple=False).reshape(-1)
        if fg_idx.numel() == 0:
            fg_idx = torch.arange(slices.shape[0], device=vol.device)
        k = min(self.train_slices_per_vol, fg_idx.numel())
        perm = fg_idx[torch.randperm(fg_idx.numel(), device=vol.device)[:k]]
        x0 = slices[perm].float() * 2.0 - 1.0  # [0,1] -> [-1,1]

        sigma = self.schedule.sample_sigma(k, vol.device, torch.float32)
        x_noisy = x0 + sigma * torch.randn_like(x0)
        x0_hat = self._predict_x0(self.net, x_noisy, sigma)
        weight = self.schedule.loss_weight(sigma)
        return (weight * (x0_hat - x0).square()).mean()

    @torch.no_grad()
    def _sample_ode_from_xt(self, x_t: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Deterministic EDM Heun/Euler ODE denoiser from (x_t, sigma) -> x0_hat (Roy et al.)."""
        steps = self.ode_steps
        x = x_t
        sig_cur = sigma
        for s in range(steps):
            frac_next = (steps - 1 - s) / float(steps)
            sig_next = sigma * frac_next
            x0_hat = self._predict_x0(self.ema_net, x, sig_cur)
            if s == steps - 1:
                return x0_hat
            d = (x - x0_hat) / sig_cur.clamp_min(1e-6)
            x = x + (sig_next - sig_cur) * d
            sig_cur = sig_next.clamp_min(self.schedule.sigma_min)
        return x

    @staticmethod
    def _grad_rms(t: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return torch.sqrt(torch.mean(t * t) + eps)

    def _grad_a_parts(
        self,
        x0: torch.Tensor,
        a: torch.Tensor,
        y: torch.Tensor,
        lambda_obs: torch.Tensor,
        lam_logit: torch.Tensor,
        lam_smooth: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = torch.sigmoid(a).clamp(1e-6, 1.0 - 1e-6)
        r = y - x0
        inv_lam2 = 1.0 / (lambda_obs * lambda_obs).clamp_min(1e-8)
        g_meas = (m * m) * (1.0 - m) * (r * r) * inv_lam2
        g_log = -(1.0 - m)
        g_logit = lam_logit * (a - self.mu_logit)
        if lam_smooth != 0.0:
            # Exact Neumann-boundary 4-neighbor discrete Laplacian via single F.conv2d kernel
            a_pad = F.pad(a, (1, 1, 1, 1), mode="replicate")
            g_smooth = lam_smooth * F.conv2d(a_pad, self._lap_kernel.to(a.dtype), groups=a.shape[1])
            return g_meas + g_logit + g_smooth + g_log, g_log
        return g_meas + g_logit + g_log, g_log

    @torch.no_grad()
    def _daps_infer_slices(self, y_slices: torch.Tensor) -> torch.Tensor:
        """Run Roy et al. DAPS posterior sampler on a batch of 2D slices y in [-1, 1] -> (B,1,H,W)."""
        device = y_slices.device
        dtype = torch.float32
        y = y_slices.to(dtype)
        b = y.shape[0]

        gen = torch.Generator(device=device).manual_seed(0)
        t_grid = torch.linspace(0.0, 0.99, steps=self.n_outer, device=device)
        a = torch.full_like(y, float(self.mu_logit))

        sigma0 = self.schedule.time_steps(torch.full((b, 1, 1, 1), float(t_grid[0]), device=device, dtype=dtype))
        x_t = y + sigma0 * torch.randn(y.shape, generator=gen, device=device, dtype=dtype)

        lam_logit = torch.tensor(self.lam_logit_init, device=device, dtype=dtype)
        lam_logit_ema = lam_logit.clone()
        lambda_floor = 5e-3

        for k in range(self.n_outer):
            sigma = self.schedule.time_steps(torch.full((b, 1, 1, 1), float(t_grid[k]), device=device, dtype=dtype))
            x0_hat = self._sample_ode_from_xt(x_t, sigma)
            x0 = 0.5 * (y + x0_hat)

            lambda_k = torch.clamp(self.c_anneal * sigma, min=lambda_floor)
            r_k = lambda_k
            lam_obs_a = torch.clamp(lambda_k, min=5e-2)

            # Auto-balance logit prior weight against measurement gradient RMS
            g_tot0, g_log0 = self._grad_a_parts(
                x0=x0, a=a, y=y, lambda_obs=lam_obs_a,
                lam_logit=torch.tensor(0.0, device=device, dtype=dtype), lam_smooth=0.0,
            )
            g_meas_base = g_tot0 - g_log0
            rms_meas = self._grad_rms(g_meas_base)
            rms_b = self._grad_rms(a - self.mu_logit)
            lam_raw = torch.clamp(rms_meas / (self.alpha * (rms_b + 1e-8) + 1e-8), 1e-3, 1e2)
            lam_logit_ema = torch.clamp(0.95 * lam_logit_ema + 0.05 * lam_raw, 1e-3, 1e2)
            lam_logit = lam_logit_ema

            inv_r2 = 1.0 / (r_k * r_k).clamp_min(1e-8)
            inv_lam2 = 1.0 / (lambda_k * lambda_k).clamp_min(1e-8)
            add_noise_x = k < (self.n_outer - 1)

            for _ in range(self.n_inner):
                ga, _ = self._grad_a_parts(
                    x0=x0, a=a, y=y, lambda_obs=lam_obs_a, lam_logit=lam_logit, lam_smooth=self.lam_smooth,
                )
                eta_a = torch.clamp(self.delta_a / (self._grad_rms(ga) + 1e-8), self.eta_a_min, self.eta_a_max)
                ga_c = torch.clamp(ga, -50.0, 50.0)
                a = a - eta_a * ga_c + torch.sqrt(2.0 * eta_a) * torch.randn(a.shape, generator=gen, device=device, dtype=dtype)

                m = torch.sigmoid(a).clamp(1e-6, 1.0 - 1e-6)
                gx0 = (x0 - x0_hat) * inv_r2 + (m * m) * (x0 - y) * inv_lam2
                eta_x = torch.clamp(self.delta_x / (self._grad_rms(gx0) + 1e-8), 1e-5, 2e-2)
                gx0_c = torch.clamp(gx0, -8e3, 8e3)
                if add_noise_x:
                    x0 = x0 - eta_x * gx0_c + torch.sqrt(2.0 * eta_x) * torch.randn(x0.shape, generator=gen, device=device, dtype=dtype)
                else:
                    x0 = x0 - eta_x * gx0_c

            if k < self.n_outer - 1:
                sigma_next = self.schedule.time_steps(
                    torch.full((b, 1, 1, 1), float(t_grid[k + 1]), device=device, dtype=dtype)
                )
                x_t = x0 + sigma_next * torch.randn(x0.shape, generator=gen, device=device, dtype=dtype)

        # Posterior anomaly probability: 1 - sigmoid(a), averaged across channels -> (B, 1, H, W)
        amap = (1.0 - torch.sigmoid(a).clamp(1e-6, 1.0 - 1e-6)).mean(dim=1, keepdim=True)
        return amap

    def forward(self, batch: torch.Tensor) -> torch.Tensor | InferenceBatch:
        if self.training:
            return self.training_loss(batch)
        # Eval: process each 3D volume (B, C, X, Y, Z) slice-wise along Z with stride
        b, c, x, y, z = batch.shape
        out_maps = []
        for bi in range(b):
            vol = batch[bi]  # (C, X, Y, Z)
            z_idx = torch.arange(0, z, self.slice_stride, device=batch.device)
            slices = vol.permute(3, 0, 1, 2)[z_idx]  # (Zs, C, X, Y)
            fg = slices.amax(dim=(1, 2, 3)) > 1e-4
            amap_sub = torch.zeros((len(z_idx), 1, x, y), device=batch.device, dtype=torch.float32)
            active = torch.nonzero(fg, as_tuple=False).reshape(-1)
            if active.numel() > 0:
                # Chunk to <=64 slices to keep VRAM under ~8GB
                for s0 in range(0, active.numel(), 64):
                    idx_chunk = active[s0 : s0 + 64]
                    y_in = slices[idx_chunk].float() * 2.0 - 1.0
                    amap_sub[idx_chunk] = self._daps_infer_slices(y_in)
            # Reassemble (1, 1, X, Y, Zs) and upsample along Z back to (1, 1, X, Y, Z)
            amap_3d = amap_sub.permute(1, 2, 3, 0).unsqueeze(0)  # (1, 1, X, Y, Zs)
            if amap_3d.shape[-1] != z:
                amap_3d = F.interpolate(amap_3d, size=(x, y, z), mode="trilinear", align_corners=False)
            out_maps.append(amap_3d)
        amap_all = torch.cat(out_maps, dim=0)  # (B, 1, X, Y, Z)
        pred_score = amap_all.amax(dim=(-4, -3, -2, -1))
        return InferenceBatch(pred_score=pred_score, anomaly_map=amap_all)


@register_3d_model("daps_uad", default_epochs=8)
class DAPSUAD(AnomalibModule):
    """Lightning AnomalibModule plugin for Roy et al. (2026) UAD-DAPS."""

    def __init__(
        self,
        input_channels: int = 1,
        input_size: tuple[int, int, int] = (128, 128, 128),
        lr: float = 1e-4,
        max_epochs: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(pre_processor=False, post_processor=False, evaluator=False, visualizer=False)
        del input_size
        self.model = DAPSUADModel(input_channels=input_channels, **kwargs)
        self._lr = lr
        self._max_epochs = max_epochs

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.net.parameters(), lr=self._lr, weight_decay=1e-4)

    def training_step(self, batch, *args, **kwargs):
        del args, kwargs
        loss = self.model.training_loss(batch.image)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return {"loss": loss}

    def optimizer_step(self, *args, **kwargs) -> None:
        super().optimizer_step(*args, **kwargs)
        self.model.update_ema()

    def validation_step(self, batch, *args, **kwargs):
        del args, kwargs
        pred = self.model(batch.image)
        return batch.update(**pred._asdict())

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        return {"gradient_clip_val": 1.0, "num_sanity_val_steps": 0, "max_epochs": self._max_epochs}

    @property
    def learning_type(self) -> LearningType:
        return LearningType.ONE_CLASS
