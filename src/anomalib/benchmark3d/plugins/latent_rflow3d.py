# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Image-Conditioned 3D Latent Rectified Flow (Baugh et al., Frontiers in Radiology 2026).

Faithful plugin implementation of matt-baugh/img-cond-latent-rflow-model-ad for Anomalib-3D:
  - Uses NVIDIA's pretrained 3D MAISI AutoencoderKL (NV-Generate-CT v1 for CT,
    NV-Generate-MR v2 for MRI; 4x spatial downsampling: 128^3 -> 4x32^3 latents).
  - Warm-starts MONAI's 3D DiffusionModelUNetMaisi from pretrained NV-Generate-{CT,MR}
    RFlow weights and adapts conv_in via Marigold weight duplication (4 -> 8 channels)
    to condition directly on the corrupted latent.
  - Trains with rectified-flow velocity matching (L1 loss) on 3D latent-space synthetic
    restoration corruptions (patch blending, smooth intensity shift, sink/source warps)
    with conditioning dropout and cached training latents for fast convergence.
  - At inference, performs full 30-step rectified-flow restoration from Gaussian noise
    conditioned on the input latent and scores via 3D local SSIM dissimilarity against
    the input's VAE reconstruction (Baugh et al.'s ``restore_diff=True``).

Usage:
  python run_mood3d.py run latent_rflow3d --dataset bhsd --encoder spectre \
      --model-spec anomalib.benchmark3d.plugins.latent_rflow3d:LatentRFlow3DCT --early-stop
  python run_mood3d.py run latent_rflow3d --dataset mood_brain --encoder spectre \
      --model-spec anomalib.benchmark3d.plugins.latent_rflow3d:LatentRFlow3DMR --early-stop
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from huggingface_hub import hf_hub_download
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import DiffusionModelUNetMaisi
from monai.networks.schedulers.rectified_flow import RFlowScheduler

from anomalib import LearningType
from anomalib.benchmark3d.registry import register_3d_model
from anomalib.data import InferenceBatch
from anomalib.models.components import AnomalibModule

_MAISI_SPECS = {
    "ct": {
        "repo_id": "nvidia/NV-Generate-CT",
        "vae_file": "models/autoencoder_v1.pt",
        "unet_file": "models/diff_unet_3d_rflow-ct.pt",
        "modality_id": 1,
    },
    "mr": {
        "repo_id": "nvidia/NV-Generate-MR",
        "vae_file": "models/autoencoder_v2.pt",
        "unet_file": "models/diff_unet_3d_rflow-mr.pt",
        "modality_id": 0,
    },
}


def _replace_maisi_conv_in(unet: DiffusionModelUNetMaisi, repeat: int = 2) -> None:
    """Marigold input-channel duplication matching Baugh et al. (2026)."""
    old_conv = unet.conv_in.conv
    w = old_conv.weight.detach().clone().repeat((1, repeat, 1, 1, 1)) / float(repeat)
    b = old_conv.bias.detach().clone() if old_conv.bias is not None else None
    new_conv = nn.Conv3d(
        in_channels=old_conv.in_channels * repeat,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=b is not None,
    )
    new_conv.weight = nn.Parameter(w)
    if b is not None:
        new_conv.bias = nn.Parameter(b)
    unet.conv_in.conv = new_conv
    unet.in_channels = old_conv.in_channels * repeat


def _ssim3d_dissimilarity(a: torch.Tensor, b: torch.Tensor, win: int = 7) -> torch.Tensor:
    """3D local structural dissimilarity (1 - SSIM) / 2 in [0, 1] using box pooling."""
    a = a.float().clamp(0.0, 1.0)
    b = b.float().clamp(0.0, 1.0)
    pad = win // 2
    mu_a = F.avg_pool3d(a, win, stride=1, padding=pad)
    mu_b = F.avg_pool3d(b, win, stride=1, padding=pad)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = (F.avg_pool3d(a * a, win, stride=1, padding=pad) - mu_a2).clamp_min(0.0)
    sig_b2 = (F.avg_pool3d(b * b, win, stride=1, padding=pad) - mu_b2).clamp_min(0.0)
    sig_ab = F.avg_pool3d(a * b, win, stride=1, padding=pad) - mu_ab
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)) / ((mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2) + 1e-8)
    return (0.5 * (1.0 - ssim.clamp(-1.0, 1.0))).mean(dim=1, keepdim=True)


def _corrupt_latent_3d(
    z: torch.Tensor,
    donor: torch.Tensor | None = None,
    p_no_aug: float = 0.10,
) -> torch.Tensor:
    """Apply Baugh et al.'s 4 synthetic restoration tasks directly in 3D latent space (B,C,D,H,W)."""
    b, c, d, h, w = z.shape
    device = z.device
    out = z.clone()
    zz = torch.linspace(-1.0, 1.0, d, device=device)
    yy = torch.linspace(-1.0, 1.0, h, device=device)
    xx = torch.linspace(-1.0, 1.0, w, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")

    for i in range(b):
        if torch.rand((), device=device).item() < p_no_aug:
            continue
        task = int(torch.randint(0, 4, (1,), device=device).item())
        # Random ellipsoid center & radii in [-0.7, 0.7] and [0.15, 0.45]
        cz = (torch.rand((), device=device) * 1.4 - 0.7).item()
        cy = (torch.rand((), device=device) * 1.4 - 0.7).item()
        cx = (torch.rand((), device=device) * 1.4 - 0.7).item()
        rz = (torch.rand((), device=device) * 0.30 + 0.15).item()
        ry = (torch.rand((), device=device) * 0.30 + 0.15).item()
        rx = (torch.rand((), device=device) * 0.30 + 0.15).item()

        dist2 = ((gz - cz) / rz) ** 2 + ((gy - cy) / ry) ** 2 + ((gx - cx) / rx) ** 2
        alpha = torch.clamp(1.0 - dist2, min=0.0).pow(1.5)  # smooth [0, 1] 3D mask

        if task == 0:
            # Foreign / shifted healthy patch blend (latent-space Poisson-like smooth blend)
            src = donor[i] if donor is not None else torch.roll(z[i], shifts=(d // 4, h // 4, w // 4), dims=(1, 2, 3))
            strength = float(torch.rand((), device=device).item() * 0.5 + 0.5)
            m = (alpha * strength).unsqueeze(0)
            out[i] = (1.0 - m) * z[i] + m * src
        elif task == 1:
            # Smooth local intensity/channel perturbation
            noise = torch.randn((1, c, d, h, w), device=device, dtype=z.dtype)
            noise = F.avg_pool3d(noise, kernel_size=3, stride=1, padding=1)[0]
            scale = float(z[i].std().item() * (torch.rand((), device=device).item() * 1.5 + 0.8))
            out[i] = z[i] + alpha.unsqueeze(0) * noise * scale
        else:
            # Sink (task==2) or Source (task==3) radial spatial deformation
            sign = 1.0 if task == 2 else -1.0
            disp = sign * 0.35 * alpha
            grid_z = (gz + disp * (gz - cz)).clamp(-1.0, 1.0)
            grid_y = (gy + disp * (gy - cy)).clamp(-1.0, 1.0)
            grid_x = (gx + disp * (gx - cx)).clamp(-1.0, 1.0)
            # grid_sample expects (N, D, H, W, 3) in (x, y, z) order
            grid = torch.stack([grid_x, grid_y, grid_z], dim=-1).unsqueeze(0)
            warped = F.grid_sample(z[i : i + 1].float(), grid.float(), mode="bilinear", padding_mode="border", align_corners=True)
            out[i] = warped[0].to(z.dtype)
    return out


class LatentRFlow3DModel(nn.Module):
    """Frozen NVIDIA MAISI 3D VAE + Marigold-adapted MAISI 3D RFlow UNet."""

    def __init__(
        self,
        modality: str = "ct",
        num_inference_steps: int = 30,
        n_eval_samples: int = 2,
        uncond_p: float = 0.10,
        restore_diff: bool = True,
        latent_weight: float = 0.35,
    ) -> None:
        super().__init__()
        if modality not in _MAISI_SPECS:
            msg = f"Expected modality in {list(_MAISI_SPECS)}, got {modality!r}"
            raise ValueError(msg)
        spec = _MAISI_SPECS[modality]
        self.modality = modality
        self.modality_id = int(spec["modality_id"])
        self.num_inference_steps = num_inference_steps
        self.n_eval_samples = n_eval_samples
        self.uncond_p = uncond_p
        self.restore_diff = restore_diff
        self.latent_weight = latent_weight

        # 1. Load frozen pretrained NVIDIA MAISI 3D AutoencoderKL
        self.autoencoder = AutoencoderKlMaisi(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            latent_channels=4,
            num_channels=(64, 128, 256),
            num_res_blocks=(2, 2, 2),
            norm_num_groups=32,
            norm_eps=1e-6,
            attention_levels=(False, False, False),
            with_encoder_nonlocal_attn=False,
            with_decoder_nonlocal_attn=False,
            use_checkpointing=False,
            use_convtranspose=False,
            norm_float16=True,
            num_splits=4,
            dim_split=1,
        )
        vae_path = hf_hub_download(repo_id=spec["repo_id"], filename=spec["vae_file"])
        vae_ckpt = torch.load(vae_path, map_location="cpu", weights_only=False)
        vae_sd = vae_ckpt["unet_state_dict"] if (isinstance(vae_ckpt, dict) and "unet_state_dict" in vae_ckpt) else vae_ckpt
        self.autoencoder.load_state_dict(vae_sd, strict=True)
        self.autoencoder.requires_grad_(False)
        self.autoencoder.eval()

        # 2. Load pretrained NVIDIA MAISI 3D RFlow UNet & apply Marigold conv_in doubling (4 -> 8)
        use_flash = bool(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
        self.unet = DiffusionModelUNetMaisi(
            spatial_dims=3,
            in_channels=4,
            out_channels=4,
            num_channels=(64, 128, 256, 512),
            attention_levels=(False, False, True, True),
            num_head_channels=(0, 0, 32, 32),
            num_res_blocks=2,
            use_flash_attention=use_flash,
            include_top_region_index_input=False,
            include_bottom_region_index_input=False,
            include_spacing_input=True,
            num_class_embeds=128,
            resblock_updown=True,
            include_fc=True,
        )
        unet_path = hf_hub_download(repo_id=spec["repo_id"], filename=spec["unet_file"])
        unet_ckpt = torch.load(unet_path, map_location="cpu", weights_only=False)
        unet_sd = unet_ckpt["unet_state_dict"] if (isinstance(unet_ckpt, dict) and "unet_state_dict" in unet_ckpt) else unet_ckpt
        self.unet.load_state_dict(unet_sd, strict=True)
        _replace_maisi_conv_in(self.unet, repeat=2)

        sf = float(unet_ckpt.get("scale_factor", 1.0)) if isinstance(unet_ckpt, dict) else 1.0
        self.register_buffer("scale_factor", torch.tensor(sf, dtype=torch.float32))
        # MONAI RFlowScheduler subclasses nn.Module without calling super().__init__(), so keep it out of _modules
        self._rflow_box = (
            RFlowScheduler(
                num_train_timesteps=1000,
                use_discrete_timesteps=False,
                sample_method="logit-normal",
            ),
        )

    @property
    def scheduler(self) -> RFlowScheduler:
        return self._rflow_box[0]

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep pretrained MAISI VAE strictly frozen in eval mode
        self.autoencoder.eval()
        return self

    @torch.no_grad()
    def encode_latent(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 1:
            x = x[:, :1]
        self.autoencoder.eval()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            z = self.autoencoder.encode_stage_2_inputs(x.float())
        return z.float()

    @torch.no_grad()
    def decode_latent(self, z_scaled: torch.Tensor) -> torch.Tensor:
        self.autoencoder.eval()
        z_unscaled = z_scaled.float() / self.scale_factor.clamp_min(1e-6)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z_scaled.is_cuda):
            recon = self.autoencoder.decode_stage_2_outputs(z_unscaled)
        return recon.float()

    def _cond_tensors(self, b: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        spacing = torch.full((b, 3), 150.0, device=device, dtype=torch.float32)  # 1.5mm * 100 (MAISI convention)
        cls_lbl = torch.full((b,), self.modality_id, device=device, dtype=torch.long)
        return spacing, cls_lbl

    def latent_training_loss(self, z_clean: torch.Tensor, donor: torch.Tensor | None = None) -> torch.Tensor:
        """Rectified-flow velocity L1 loss directly on scaled 3D latents (B,4,32,32,32)."""
        device = z_clean.device
        z_s = z_clean.float() * self.scale_factor
        donor_s = donor.float() * self.scale_factor if donor is not None else None
        z_corr = _corrupt_latent_3d(z_s, donor=donor_s, p_no_aug=0.10)

        b = z_s.shape[0]
        if self.uncond_p > 0.0:
            drop = (torch.rand((b, 1, 1, 1, 1), device=device) < self.uncond_p).to(z_corr.dtype)
            z_corr = z_corr * (1.0 - drop)

        noise = torch.randn_like(z_s)
        timesteps = self.scheduler.sample_timesteps(z_s)
        noisy = self.scheduler.add_noise(original_samples=z_s, noise=noise, timesteps=timesteps)
        model_in = torch.cat([noisy, z_corr], dim=1)
        spacing, cls_lbl = self._cond_tensors(b, device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v_pred = self.unet(x=model_in, timesteps=timesteps, spacing_tensor=spacing, class_labels=cls_lbl)
        v_target = z_s - noise
        return F.l1_loss(v_pred.float(), v_target.float())

    @torch.no_grad()
    def forward(self, batch: torch.Tensor) -> torch.Tensor | InferenceBatch:
        if self.training:
            z = self.encode_latent(batch)
            return self.latent_training_loss(z)

        device = batch.device
        x_in = batch[:, :1].float()
        b = x_in.shape[0]
        target_spatial = tuple(x_in.shape[2:])

        z_scaled = self.encode_latent(x_in) * self.scale_factor
        spacing, cls_lbl = self._cond_tensors(b, device)

        num_el = int(math.prod(z_scaled.shape[2:]))
        self.scheduler.set_timesteps(num_inference_steps=self.num_inference_steps, input_img_size_numel=num_el)
        timesteps = self.scheduler.timesteps.to(device)
        next_timesteps = torch.cat([timesteps[1:], torch.zeros((1,), dtype=timesteps.dtype, device=device)])

        # Average over n_eval_samples deterministic noise draws for low-variance restoration
        z_restored_sum = torch.zeros_like(z_scaled)
        for s_idx in range(self.n_eval_samples):
            gen = torch.Generator(device=device).manual_seed(1000 + s_idx)
            zt = torch.randn(z_scaled.shape, generator=gen, device=device, dtype=z_scaled.dtype)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for t, nt in zip(timesteps, next_timesteps, strict=True):
                    t_scalar = float(t.item())
                    nt_scalar = float(nt.item())
                    t_vec = torch.full((b,), t_scalar, device=device, dtype=torch.float32)
                    v_pred = self.unet(
                        x=torch.cat([zt, z_scaled], dim=1),
                        timesteps=t_vec,
                        spacing_tensor=spacing,
                        class_labels=cls_lbl,
                    )
                    zt, _ = self.scheduler.step(v_pred.float(), t_scalar, zt, nt_scalar)
            z_restored_sum += zt.float()
        z_restored = z_restored_sum / float(self.n_eval_samples)

        restored_img = self.decode_latent(z_restored)
        ref_img = self.decode_latent(z_scaled) if self.restore_diff else x_in

        # Image-space 3D local SSIM dissimilarity + upsampled latent L1 residual (no per-volume max scaling!)
        pix_map = _ssim3d_dissimilarity(restored_img, ref_img, win=7)
        if self.latent_weight > 0.0:
            lat_diff = (z_restored - z_scaled).abs().mean(dim=1, keepdim=True)
            lat_up = F.interpolate(lat_diff, size=target_spatial, mode="trilinear", align_corners=False)
            amap = pix_map + self.latent_weight * lat_up
        else:
            amap = pix_map

        # Mask zero-background border so air cannot create spurious max peaks
        fg = (x_in > 0).float()
        amap = amap * fg
        pred_score = amap.amax(dim=(-4, -3, -2, -1))
        return InferenceBatch(pred_score=pred_score, anomaly_map=amap)


class LatentRFlow3D(AnomalibModule):
    """Lightning AnomalibModule plugin for Baugh et al. (2026) with epoch-0 latent caching."""

    def __init__(
        self,
        modality: str = "ct",
        input_channels: int = 1,
        input_size: tuple[int, int, int] = (128, 128, 128),
        lr: float = 5e-5,
        max_epochs: int = 6,
        latent_batch_size: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__(pre_processor=False, post_processor=False, evaluator=False, visualizer=False)
        del input_channels, input_size
        self.model = LatentRFlow3DModel(modality=modality, **kwargs)
        self._lr = lr
        self._max_epochs = max_epochs
        self._latent_bs = latent_batch_size
        self._latent_bank: list[torch.Tensor] = []  # cached CPU float16 latents (4, 32, 32, 32)
        self._scale_calibrated = False

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.unet.parameters(), lr=self._lr, weight_decay=1e-4)

    def _sample_bank_batch(self, bs: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self._latent_bank)
        idx = torch.randint(0, n, (bs,)).tolist()
        d_idx = torch.randint(0, n, (bs,)).tolist()
        z = torch.stack([self._latent_bank[i] for i in idx], dim=0).to(device, dtype=torch.float32)
        donor = torch.stack([self._latent_bank[i] for i in d_idx], dim=0).to(device, dtype=torch.float32)
        return z, donor

    def training_step(self, batch, *args, **kwargs):
        del args, kwargs
        if self.current_epoch == 0:
            z = self.model.encode_latent(batch.image)  # (B, 4, 32, 32, 32)
            for bi in range(z.shape[0]):
                self._latent_bank.append(z[bi].detach().to(dtype=torch.float16, device="cpu"))
            donor = self._latent_bank[int(torch.randint(0, len(self._latent_bank), (1,)).item())].unsqueeze(0).to(z.device, dtype=torch.float32)
            loss = self.model.latent_training_loss(z, donor=donor)
        else:
            if not self._scale_calibrated and len(self._latent_bank) >= 2:
                # Calibrate latent scale factor once on epoch 1 (Baugh et al. calculate_scale_factor)
                sample = torch.stack(self._latent_bank[: min(128, len(self._latent_bank))], dim=0).float()
                emp_sf = 1.0 / sample.std().clamp_min(1e-4)
                self.model.scale_factor.fill_(float(emp_sf.item()))
                self._scale_calibrated = True
            z, donor = self._sample_bank_batch(self._latent_bs, self.device)
            loss = self.model.latent_training_loss(z, donor=donor)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return {"loss": loss}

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


@register_3d_model("latent_rflow3d_ct", default_epochs=6)
class LatentRFlow3DCT(LatentRFlow3D):
    """Baugh et al. (2026) 3D Latent Rectified Flow initialized from NVIDIA NV-Generate-CT."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(modality="ct", **kwargs)


@register_3d_model("latent_rflow3d_mr", default_epochs=6)
class LatentRFlow3DMR(LatentRFlow3D):
    """Baugh et al. (2026) 3D Latent Rectified Flow initialized from NVIDIA NV-Generate-MR."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(modality="mr", **kwargs)
