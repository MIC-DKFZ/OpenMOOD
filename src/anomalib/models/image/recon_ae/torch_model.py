# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""3D Reconstruction Autoencoder family for volumetric anomaly detection.

Ports the MedIAnomaly (caiyu6666/MedIAnomaly) reconstruction-based methods to 3D:
  - AE            : standard bottleneck autoencoder
  - VAE           : variational autoencoder (ELBO loss)
  - ConstrainedAE : latent-consistency constraint (z ≈ Enc(Dec(z)))
  - MemAE         : memory-augmented AE with attention retrieval
  - DAE           : denoising AE (coarse noise on the input, U-Net; Kascenas et al., 2022)
  - ceVAE         : context-encoding VAE (Zimmerer et al., 2019, arXiv:1812.05941)

Architecture
------------
Encoder  : 4 × [ConvBlock3D → MaxPool3d(2)], channels 1→32→64→128→256
Bottleneck: flat MLP | VAE reparametrisation | memory attention
Decoder  : 4 × [ConvTranspose3d(stride=2) → ConvBlock3D] + Sigmoid output
No skip connections — the bottleneck is the only information pathway.
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch
from anomalib.models.image.self_sup_ad.torch_model import UNet3D


# ---------------------------------------------------------------------------
# Shared 3D building block
# ---------------------------------------------------------------------------

class _ConvBlock3D(nn.Module):
    """Conv3D-BN-ReLU × 2."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            # InstanceNorm, not BatchNorm: volumes train one at a time, where BatchNorm trains on per-volume statistics
            # but would test with running averages, i.e. a different function than the one trained
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ---------------------------------------------------------------------------
# Encoder  (shared across all variants)
# ---------------------------------------------------------------------------

class Encoder3D(nn.Module):
    """4-stage 3D encoder. Input (B,1,64,64,64) → bottleneck (B,256,4,4,4).

    Args:
        in_channels: Input channels (1 for single-channel MRI).
        base_width: Base channel width. Defaults to 32.
    """

    def __init__(self, in_channels: int = 1, base_width: int = 32) -> None:
        super().__init__()
        bw = base_width
        self.enc1 = _ConvBlock3D(in_channels, bw)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = _ConvBlock3D(bw, bw * 2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = _ConvBlock3D(bw * 2, bw * 4)
        self.pool3 = nn.MaxPool3d(2)
        self.enc4 = _ConvBlock3D(bw * 4, bw * 8)
        self.pool4 = nn.MaxPool3d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.enc1(x))
        x = self.pool2(self.enc2(x))
        x = self.pool3(self.enc3(x))
        x = self.pool4(self.enc4(x))
        return x  # (B, 256, D/16, H/16, W/16)


# ---------------------------------------------------------------------------
# Decoder  (shared across all variants)
# ---------------------------------------------------------------------------

class Decoder3D(nn.Module):
    """4-stage 3D decoder without skip connections.

    Input (B,256,4,4,4) → reconstruction (B,1,64,64,64).

    Args:
        base_width: Base channel width. Defaults to 32.
        out_channels: Output channels. Defaults to 1.
    """

    def __init__(self, base_width: int = 32, out_channels: int = 1) -> None:
        super().__init__()
        bw = base_width

        def up_block(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2),
                nn.InstanceNorm3d(out_ch, affine=True),
                nn.ReLU(inplace=True),
                nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
                nn.ReLU(inplace=True),
            )

        self.up1 = up_block(bw * 8, bw * 4)
        self.up2 = up_block(bw * 4, bw * 2)
        self.up3 = up_block(bw * 2, bw)
        self.up4 = up_block(bw, bw // 2)
        self.out_conv = nn.Sequential(
            nn.Conv3d(bw // 2, out_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.up1(z)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        return self.out_conv(x)


# ---------------------------------------------------------------------------
# Bottleneck variants
# ---------------------------------------------------------------------------

class FlatBottleneck(nn.Module):
    """Flatten → Linear → ReLU → Linear → Reshape (standard AE / ConstrainedAE / DAE).

    Args:
        spatial_shape: Spatial shape at encoder output (D, H, W). Defaults to (4, 4, 4).
        n_channels: Encoder output channels. Defaults to 256.
        latent_dim: Latent vector size. Defaults to 512.
    """

    def __init__(
        self,
        spatial_shape: tuple[int, int, int] = (4, 4, 4),
        n_channels: int = 256,
        latent_dim: int = 512,
    ) -> None:
        super().__init__()
        flat_dim = n_channels * spatial_shape[0] * spatial_shape[1] * spatial_shape[2]
        self.spatial_shape = spatial_shape
        self.n_channels = n_channels
        self.flat_dim = flat_dim
        self.enc_fc = nn.Linear(flat_dim, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, flat_dim)

    def encode(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.shape[2:] != self.spatial_shape:
            feat = F.adaptive_avg_pool3d(feat, self.spatial_shape)
        return F.relu(self.enc_fc(feat.flatten(1)))

    def decode(self, z: torch.Tensor, target_shape: tuple[int, int, int] | torch.Size | None = None) -> torch.Tensor:
        out = self.dec_fc(z).view(-1, self.n_channels, *self.spatial_shape)
        if target_shape is not None and tuple(target_shape) != tuple(self.spatial_shape):
            out = F.interpolate(out, size=target_shape, mode="trilinear", align_corners=False)
        return out

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(feat)
        return self.decode(z, target_shape=feat.shape[2:]), z


class VAEBottleneck(nn.Module):
    """VAE reparametrisation bottleneck.

    Args:
        spatial_shape: Spatial shape at encoder output. Defaults to (4, 4, 4).
        n_channels: Encoder output channels. Defaults to 256.
        latent_dim: Latent vector size. Defaults to 512.
    """

    def __init__(
        self,
        spatial_shape: tuple[int, int, int] = (4, 4, 4),
        n_channels: int = 256,
        latent_dim: int = 512,
    ) -> None:
        super().__init__()
        flat_dim = n_channels * spatial_shape[0] * spatial_shape[1] * spatial_shape[2]
        self.spatial_shape = spatial_shape
        self.n_channels = n_channels
        self.flat_dim = flat_dim
        self.mu_fc = nn.Linear(flat_dim, latent_dim)
        self.logvar_fc = nn.Linear(flat_dim, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, flat_dim)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = feat.shape[2:]
        if orig_shape != self.spatial_shape:
            feat = F.adaptive_avg_pool3d(feat, self.spatial_shape)
        flat = feat.flatten(1)
        mu = self.mu_fc(flat)
        logvar = self.logvar_fc(flat)
        if self.training:
            std = (0.5 * logvar).exp()
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        feat_out = self.dec_fc(z).view(-1, self.n_channels, *self.spatial_shape)
        if tuple(orig_shape) != tuple(self.spatial_shape):
            feat_out = F.interpolate(feat_out, size=orig_shape, mode="trilinear", align_corners=False)
        return feat_out, mu, logvar


class MemoryUnit(nn.Module):
    """Attention-based memory retrieval with hard shrinkage (Gong et al., ICCV 2019).

    Args:
        mem_dim: Number of memory slots. Defaults to 100.
        fea_dim: Feature dimension. Defaults to 512.
        shrink_thres: Hard-shrinkage threshold. Defaults to 0.0025.
    """

    def __init__(self, mem_dim: int = 100, fea_dim: int = 512, shrink_thres: float = 0.0025) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        # initialisation of the official code (donggong1/memae-anomaly-detection, copied by MedIAnomaly)
        bound = 1.0 / fea_dim**0.5
        self.memory = nn.Parameter(torch.empty(mem_dim, fea_dim).uniform_(-bound, bound))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z: (B, fea_dim). Dot-product logits as in the official code: cosine logits lie in [-1, 1], where the softmax
        # over 100 slots stays near uniform (<= 0.07 per slot) and the hard shrinkage never triggers
        att = torch.softmax(F.linear(z, self.memory), dim=1)  # (B, mem_dim)
        # hard shrinkage
        if self.shrink_thres > 0:
            att = F.relu(att - self.shrink_thres) + self.shrink_thres * (att >= self.shrink_thres).float()
            att = att / (att.sum(dim=1, keepdim=True) + 1e-8)
        out = torch.matmul(att, self.memory)  # (B, fea_dim)
        return out, att


class MemoryBottleneck(nn.Module):
    """Memory addressed at every location of the encoder feature map, as in the official MemAE (Gong et al., 2019).

    One memory read for the whole volume (MedIAnomaly's flat latent) collapsed onto a single slot with dot-product
    addressing, i.e. the same reconstruction for every volume; per location the reads stay sparse but vary.

    Args:
        n_channels: Encoder output channels, the memory feature size. Defaults to 256.
        mem_dim: Memory slots. Defaults to 100.
        shrink_thres: Hard-shrinkage threshold. Defaults to 0.0025.
    """

    def __init__(self, n_channels: int = 256, mem_dim: int = 100, shrink_thres: float = 0.0025) -> None:
        super().__init__()
        self.memory = MemoryUnit(mem_dim, n_channels, shrink_thres)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, *spatial = feat.shape
        z = feat.permute(0, 2, 3, 4, 1).reshape(-1, c)  # one query per location
        z_mem, att = self.memory(z)
        return z_mem.reshape(b, *spatial, c).permute(0, 4, 1, 2, 3), z, att


# ---------------------------------------------------------------------------
# Top-level torch model
# ---------------------------------------------------------------------------

_BOTTLENECK_TYPES = ("ae", "vae", "constrained", "memae", "dae", "aeu", "cevae")
_GRAD_TYPES = ("elbo", "rec", "kl", "combi")
_CE_SCORE_MODES = ("rec", "grad", "combi")
# KL weights (KL summed over the latent, reconstruction averaged over voxels); 1e-4 collapsed both to the prior.
# VAE: MedIAnomaly's balance (0.005 x per-dim mean, [-1, 1] inputs); ceVAE: the MOOD ceVAE's (0.01 x per-dim mean, L1).
_KL_WEIGHT = {"vae": 2.5e-6, "cevae": 1e-5}


class ReconAEModel(nn.Module):
    """3D Reconstruction AE family (AE / VAE / ConstrainedAE / MemAE / DAE / ceVAE).

    Args:
        in_channels: Input channels. Defaults to 1.
        base_width: Base channel width. Defaults to 32.
        latent_dim: Bottleneck latent vector dimension. Defaults to 512.
        model_type: One of "ae", "vae", "constrained", "memae", "dae", "cevae". Defaults to "ae".
        mem_dim: Memory slots for MemAE. Defaults to 100.
        shrink_thres: Hard-shrinkage threshold for MemAE. Defaults to 0.0025.
        noise_std: Std of the coarse DAE input noise. Defaults to 0.2.
        kl_weight: KL divergence weight for VAE/ceVAE (β). Defaults to None: 2.5e-6 (VAE), 1e-5 (ceVAE).
        latent_weight: Latent consistency weight for ConstrainedAE. Defaults to 1.0.
        mem_entropy_weight: Entropy regularisation weight for MemAE. Defaults to 0.0002.
        grad_type: For model_type="vae", use gradient of this loss term as anomaly map.
            One of None, "elbo", "rec", "kl", "combi". Defaults to None (reconstruction error).
        ce_factor: For ceVAE, mix between VAE ELBO (0) and CE reconstruction (1). Defaults to 0.5.
        ce_score_mode: For ceVAE, pixel scoring mode: "rec", "grad", or "combi". Defaults to "rec".
        ce_n_runs: For ceVAE grad/combi scoring, SmoothGrad repetitions. Defaults to 2.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_width: int = 32,
        latent_dim: int = 512,
        model_type: str = "ae",
        mem_dim: int = 100,
        shrink_thres: float = 0.0025,
        noise_std: float = 0.2,
        kl_weight: float | None = None,
        latent_weight: float = 1.0,
        mem_entropy_weight: float = 0.0002,
        grad_type: str | None = None,
        ce_factor: float = 0.5,
        ce_score_mode: str = "combi",
        ce_n_runs: int = 2,
        input_size: tuple[int, int, int] = (64, 64, 64),
    ) -> None:
        super().__init__()
        if model_type not in _BOTTLENECK_TYPES:
            msg = f"model_type must be one of {_BOTTLENECK_TYPES}, got {model_type!r}"
            raise ValueError(msg)
        if grad_type is not None and grad_type not in _GRAD_TYPES:
            msg = f"grad_type must be one of {_GRAD_TYPES} or None, got {grad_type!r}"
            raise ValueError(msg)
        if grad_type is not None and model_type != "vae":
            msg = f"grad_type requires model_type='vae', got {model_type!r}"
            raise ValueError(msg)
        if model_type == "cevae" and ce_score_mode not in _CE_SCORE_MODES:
            msg = f"ce_score_mode must be one of {_CE_SCORE_MODES}, got {ce_score_mode!r}"
            raise ValueError(msg)

        self.model_type = model_type
        self.grad_type = grad_type
        self.noise_std = noise_std
        base_kl = _KL_WEIGHT.get(model_type, 0.0)
        self.kl_weight = (base_kl * ((64**3) / max(1, math.prod(input_size)))) if kl_weight is None else kl_weight
        self.latent_weight = latent_weight
        self.mem_entropy_weight = mem_entropy_weight
        self.ce_factor = ce_factor
        self.ce_score_mode = ce_score_mode
        self.ce_n_runs = ce_n_runs

        bw = base_width
        if model_type == "dae":
            # Kascenas et al. 2022 (as MedIAnomaly): a U-Net with skip connections, which the coarse input noise keeps
            # from learning the identity; linear output, as intensities leave [0, 1]
            self.unet = UNet3D(in_channels=in_channels, sigmoid=False)
            return
        spatial_shape = tuple(min(4, max(1, s // 16)) for s in input_size)  # cap at (4,4,4) so 128^3 stays compact

        self.encoder = Encoder3D(in_channels=in_channels, base_width=bw)
        self.decoder = Decoder3D(base_width=bw, out_channels=in_channels)

        if model_type in ("vae", "cevae"):
            self.bottleneck: nn.Module = VAEBottleneck(spatial_shape, bw * 8, latent_dim)
        elif model_type == "memae":
            self.bottleneck = MemoryBottleneck(bw * 8, mem_dim, shrink_thres)
        else:
            self.bottleneck = FlatBottleneck(spatial_shape, bw * 8, latent_dim)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reconstruct(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Run encoder → bottleneck → decoder, returning (recon, aux)."""
        if self.model_type == "dae":
            return self.unet(x), {}
        feat = self.encoder(x)
        aux: dict = {}

        if self.model_type in ("vae", "cevae"):
            feat_dec, mu, logvar = self.bottleneck(feat)
            aux = {"mu": mu, "logvar": logvar}
        elif self.model_type == "memae":
            feat_dec, z, att = self.bottleneck(feat)
            aux = {"z": z, "att": att}
        elif self.model_type == "constrained":
            feat_dec, z = self.bottleneck(feat)
            aux = {"z": z, "feat_orig": feat}
        else:
            feat_dec, z = self.bottleneck(feat)
            aux = {"z": z}

        recon = self.decoder(feat_dec)
        return recon, aux

    def _loss_train(self, x: torch.Tensor) -> torch.Tensor:
        """Compute training loss for the selected model type."""
        if self.model_type == "cevae":
            return self._loss_train_cevae(x)

        if self.model_type == "dae":
            recon, _ = self._reconstruct(self._coarse_noise(x))
        else:
            recon, aux = self._reconstruct(x)

        recon_loss = F.mse_loss(recon, x)

        if self.model_type == "vae":
            kl = -0.5 * (1 + aux["logvar"] - aux["mu"].pow(2) - aux["logvar"].exp()).sum(dim=1).mean()
            return recon_loss + self.kl_weight * kl

        if self.model_type == "constrained":
            # re-encode the reconstruction; without detach the constraint also trains the decoder (Chen & Konukoglu
            # 2018; MedIAnomaly's ConstrainedAE)
            feat_hat = self.encoder(recon)
            _, z_hat = self.bottleneck(feat_hat)
            lat_loss = F.mse_loss(z_hat, aux["z"])
            return recon_loss + self.latent_weight * lat_loss

        if self.model_type == "memae":
            # entropy regularisation on memory attention weights
            att = aux["att"]
            entropy = (-att * (att + 1e-8).log()).sum(dim=1).mean()
            return recon_loss + self.mem_entropy_weight * entropy

        return recon_loss

    def _coarse_noise(self, x: torch.Tensor) -> torch.Tensor:
        """DAE input: the coarse noise of Kascenas et al. 2022 (as MedIAnomaly's dae_worker), in 3D.

        Gaussian noise (std ``noise_std``) on a 16^3 grid, upsampled, randomly rolled, added in the foreground only.
        """
        ns = self.noise_std * torch.randn(*x.shape[:2], 16, 16, 16, device=x.device)
        ns = F.interpolate(ns, size=x.shape[2:], mode="trilinear", align_corners=True)
        ns = torch.roll(ns, shifts=[random.randrange(s) for s in x.shape[2:]], dims=(2, 3, 4))
        return x + ns * (x > 0.01).any(dim=1, keepdim=True)  # foreground mask (multi-channel safe)

    # ------------------------------------------------------------------
    # VAE-Grad helpers
    # ------------------------------------------------------------------

    def _grad_forward(self, x: torch.Tensor) -> InferenceBatch:
        """VAE-Grad inference: anomaly map = |∂loss/∂x| (Zimmerer et al. style).

        Variants controlled by self.grad_type:
          "elbo"  — gradient of full ELBO (recon + kl_weight*KL)
          "rec"   — gradient of reconstruction loss only
          "kl"    — gradient of KL divergence only
          "combi" — element-wise product of |∂KL/∂x| and recon_loss (Combi)
        """
        with torch.enable_grad():
            return self._grad_forward_inner(x)

    def _grad_forward_inner(self, x: torch.Tensor) -> InferenceBatch:
        x_in = x.detach().requires_grad_(True)

        feat = self.encoder(x_in)
        feat_dec, mu, logvar = self.bottleneck(feat)
        recon = self.decoder(feat_dec)

        recon_loss_map = (x_in - recon).pow(2).mean(dim=1, keepdim=True)  # (B,1,D,H,W)
        kl_per_sample = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
        kl_scalar = kl_per_sample.mean()

        if self.grad_type == "combi":
            kl_grad = torch.autograd.grad(kl_scalar, x_in, create_graph=False)[0].abs().mean(dim=1, keepdim=True)
            anomaly_map = (recon_loss_map * kl_grad).detach()
        else:
            if self.grad_type == "elbo":
                target = recon_loss_map.mean() + self.kl_weight * kl_scalar
            elif self.grad_type == "rec":
                target = recon_loss_map.mean()
            else:  # "kl"
                target = kl_scalar
            grad = torch.autograd.grad(target, x_in, create_graph=False)[0]
            anomaly_map = grad.abs().mean(dim=1, keepdim=True).detach()

        flat = anomaly_map.flatten(start_dim=1)
        k = max(1, int(flat.shape[1] * 0.01))
        pred_score = flat.topk(k, dim=1).values.mean(dim=1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)

    # ------------------------------------------------------------------
    # ceVAE helpers
    # ------------------------------------------------------------------

    def _rand_box_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Replace 0–3 random 3D cuboids per sample with uniform noise."""
        B, C, D, H, W = x.shape
        max_size = max(D, H, W) // 2
        x_noisy = x.clone()
        for b in range(B):
            n_boxes = random.randint(0, 3)
            x_min = x[b].min().item()
            x_max = x[b].max().item()
            for _ in range(n_boxes):
                sd = random.randint(1, max_size)
                sh = random.randint(1, max_size)
                sw = random.randint(1, max_size)
                d0 = random.randint(0, max(0, D - sd))
                h0 = random.randint(0, max(0, H - sh))
                w0 = random.randint(0, max(0, W - sw))
                noise = torch.empty(C, sd, sh, sw, device=x.device).uniform_(x_min, x_max)
                x_noisy[b, :, d0:d0 + sd, h0:h0 + sh, w0:w0 + sw] = noise
        return x_noisy

    @staticmethod
    def _normalize_map(x: torch.Tensor) -> torch.Tensor:
        """Normalize each sample in batch to [0, 1]."""
        flat = x.flatten(1)
        xmin = flat.min(1).values
        xmax = flat.max(1).values
        # reshape for broadcasting over spatial dims
        for _ in range(x.dim() - 1):
            xmin = xmin.unsqueeze(-1)
            xmax = xmax.unsqueeze(-1)
        return (x - xmin) / (xmax - xmin + 1e-8)

    @staticmethod
    def _box_smooth3d(x: torch.Tensor, k: int = 5) -> torch.Tensor:
        """Isotropic 3D box-filter smoothing via avg_pool3d (stride=1)."""
        return F.avg_pool3d(x, kernel_size=k, stride=1, padding=k // 2)

    def _smooth_grad(
        self,
        x: torch.Tensor,
        err_fn,
        n_runs: int = 2,
        noise_std: float = 0.05,
    ) -> torch.Tensor:
        """SmoothGrad: average |gradient| over n_runs noisy passes."""
        grads = []
        for _ in range(n_runs):
            x_n = (x.detach() + noise_std * torch.randn_like(x)).requires_grad_(True)
            err = err_fn(x_n)
            grad = torch.autograd.grad(err, x_n, create_graph=False)[0]
            grads.append(grad.abs().detach())
        return torch.stack(grads).mean(0)

    def _loss_train_cevae(self, x: torch.Tensor) -> torch.Tensor:
        """ceVAE training: (1-α)·ELBO + α·CE_rec  (both using L1 reconstruction)."""
        loss = x.new_tensor(0.0)

        if self.ce_factor < 1.0:
            recon, aux = self._reconstruct(x)
            rec_loss = F.l1_loss(recon, x)
            kl = -0.5 * (1 + aux["logvar"] - aux["mu"].pow(2) - aux["logvar"].exp()).sum(dim=1).mean()
            loss = loss + (1.0 - self.ce_factor) * (rec_loss + self.kl_weight * kl)

        if self.ce_factor > 0.0:
            x_noisy = self._rand_box_mask(x)
            recon_ce, _ = self._reconstruct(x_noisy)
            loss = loss + self.ce_factor * F.l1_loss(recon_ce, x)

        return loss

    def _cevae_forward(self, x: torch.Tensor) -> InferenceBatch:
        """ceVAE inference — routes to rec (no grad) or grad/combi (enable_grad)."""
        if self.ce_score_mode == "rec":
            return self._cevae_rec_forward(x)
        with torch.enable_grad():
            return self._cevae_grad_forward_inner(x)

    def _cevae_rec_forward(self, x: torch.Tensor) -> InferenceBatch:
        recon, _ = self._reconstruct(x)
        anomaly_map = (x - recon).pow(2).mean(dim=1, keepdim=True)
        flat = anomaly_map.flatten(start_dim=1)
        k = max(1, int(flat.shape[1] * 0.01))
        pred_score = flat.topk(k, dim=1).values.mean(dim=1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)

    def _cevae_grad_forward_inner(self, x: torch.Tensor) -> InferenceBatch:
        x_det = x.detach()

        if self.ce_score_mode == "grad":
            def err_fn(x_in: torch.Tensor) -> torch.Tensor:
                feat = self.encoder(x_in)
                feat_dec, mu, logvar = self.bottleneck(feat)
                recon = self.decoder(feat_dec)
                rec = F.l1_loss(recon, x_in)
                kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
                return rec + self.kl_weight * kl

            grad_map = self._smooth_grad(x_det, err_fn, n_runs=self.ce_n_runs).mean(dim=1, keepdim=True)
            anomaly_map = self._box_smooth3d(self._normalize_map(grad_map))

        else:  # "combi": normalize(|∂KL/∂x|) * rec_map
            def kl_err_fn(x_in: torch.Tensor) -> torch.Tensor:
                feat = self.encoder(x_in)
                _, mu, logvar = self.bottleneck(feat)
                return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()

            kl_grad = self._smooth_grad(x_det, kl_err_fn, n_runs=self.ce_n_runs).mean(dim=1, keepdim=True)
            kl_grad_norm = self._box_smooth3d(self._normalize_map(kl_grad))

            with torch.no_grad():
                recon, _ = self._reconstruct(x)
            rec_map = (x - recon).pow(2).mean(dim=1, keepdim=True)

            anomaly_map = kl_grad_norm * rec_map

        flat = anomaly_map.flatten(start_dim=1)
        k = max(1, int(flat.shape[1] * 0.01))
        pred_score = flat.topk(k, dim=1).values.mean(dim=1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor | InferenceBatch:
        if self.training:
            return self._loss_train(x)

        if self.model_type == "cevae":
            return self._cevae_forward(x)

        if self.grad_type is not None:
            return self._grad_forward(x)

        recon, _ = self._reconstruct(x)
        anomaly_map = (x - recon).abs().mean(dim=1, keepdim=True)  # (B, 1, D, H, W)
        flat = anomaly_map.flatten(start_dim=1)
        k = max(1, int(flat.shape[1] * 0.01))
        pred_score = flat.topk(k, dim=1).values.mean(dim=1)     # (B,)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
