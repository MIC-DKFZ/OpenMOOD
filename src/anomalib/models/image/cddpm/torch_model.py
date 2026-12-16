# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for cDDPM 3D anomaly detection.

Implements a conditional DDPM (Denoising Diffusion Probabilistic Model) for
3D volumetric brain MRI anomaly detection.

Key idea: A DDPM trained on healthy data will "correct" anomalous regions
toward the healthy distribution during DDIM denoising. The anomaly map is
the absolute difference between the original and the reconstructed volume.

Architecture:
- DenoisingUNet3D: lightweight 3D U-Net with FiLM time-conditioning
- GaussianDiffusion3D: cosine schedule DDPM with DDIM sampling
- CddpmModel: wraps both, normalizes [-1,1], returns loss (train) or InferenceBatch (eval)

References:
  Behrendt et al., MIDL 2024
  https://github.com/FinnBehrendt/Supervised-Anomaly-Detection-with-Diffusion-Models
"""

import copy
import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Create sinusoidal timestep embeddings.

    Args:
        timesteps: 1-D integer tensor of shape ``(B,)``.
        dim: Output embedding dimension (must be even).

    Returns:
        Float tensor of shape ``(B, dim)``.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)  # (B, half)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class Block3D(nn.Module):
    """FiLM-conditioned double-conv 3D block with residual connection.

    Architecture per block:
    1. Pre-norm (GroupNorm, 8 groups) → SiLU → Conv3d(3×3×3)
    2. FiLM conditioning: scale + shift projected from time_emb
    3. SiLU → Conv3d(3×3×3)
    4. Residual connection (1×1×1 conv if channel mismatch)

    Args:
        in_ch: Number of input channels.
        out_ch: Number of output channels.
        time_dim: Dimension of the time embedding vector.
    """

    def __init__(self, in_ch: int, out_ch: int, time_dim: int) -> None:
        super().__init__()
        # Use the largest divisor of in_ch that is ≤ 8 for GroupNorm
        n_groups_in = max(1, min(8, in_ch)) if in_ch % min(8, in_ch) == 0 else 1
        n_groups_out = max(1, min(8, out_ch)) if out_ch % min(8, out_ch) == 0 else 1
        self.norm1 = nn.Identity() if in_ch == 1 else nn.GroupNorm(n_groups_in, in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        # FiLM: project time_emb → (scale, shift) for out_ch channels
        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.norm2 = nn.Identity() if out_ch == 1 else nn.GroupNorm(n_groups_out, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        # Residual projection if needed
        self.res_conv = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor ``(B, in_ch, D, H, W)``.
            time_emb: Time embedding ``(B, time_dim)``.

        Returns:
            Output tensor ``(B, out_ch, D, H, W)``.
        """
        residual = self.res_conv(x)

        # First conv with pre-norm
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # FiLM conditioning
        film = self.time_proj(F.silu(time_emb))  # (B, 2*out_ch)
        scale, shift = film.chunk(2, dim=1)  # each (B, out_ch)
        h = self.norm2(h)
        h = h * (1 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]

        # Second conv
        h = F.silu(h)
        h = self.conv2(h)

        return h + residual


# ---------------------------------------------------------------------------
# Denoising U-Net
# ---------------------------------------------------------------------------


class DenoisingUNet3D(nn.Module):
    """Lightweight 3-stage 3D U-Net for denoising with time conditioning.

    Channel progression (base_width = bw):
        input: 1 → bw(32) → bw*2(64) → bw*4(128) [bottleneck with self-attention]

    Time embedding:
        sinusoidal(t, bw*4) → Linear → SiLU → Linear → time_dim (= bw*4)

    Args:
        in_channels: Number of input channels (1 for single-channel MRI).
        base_width: Base channel width. Defaults to ``32``.
    """

    def __init__(self, in_channels: int = 1, base_width: int = 32) -> None:
        super().__init__()
        bw = base_width
        time_dim = bw * 4

        # Time embedding MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self._time_dim = time_dim

        # Encoder
        self.enc1 = Block3D(in_channels, bw, time_dim)
        self.enc2 = Block3D(bw, bw * 2, time_dim)
        self.enc3 = Block3D(bw * 2, bw * 4, time_dim)

        # Bottleneck with spatial self-attention
        self.bottleneck = Block3D(bw * 4, bw * 4, time_dim)
        self.attn = nn.MultiheadAttention(embed_dim=bw * 4, num_heads=4, batch_first=True)
        self.attn_norm = nn.GroupNorm(8, bw * 4)

        # Decoder: up(bot=bw*4) cat s3(bw*4) → bw*8; out bw*4
        #          up(bw*4)    cat s2(bw*2) → bw*6; out bw*2
        #          up(bw*2)    cat s1(bw)   → bw*3; out bw
        self.dec3 = Block3D(bw * 4 + bw * 4, bw * 4, time_dim)
        self.dec2 = Block3D(bw * 4 + bw * 2, bw * 2, time_dim)
        self.dec1 = Block3D(bw * 2 + bw, bw, time_dim)

        # Output projection
        self.out = nn.Conv3d(bw, in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """Predict noise given noisy input and timestep.

        Args:
            x: Noisy volume ``(B, 1, D, H, W)``.
            timestep: Integer timestep tensor ``(B,)``.

        Returns:
            Predicted noise of same shape as ``x``.
        """
        # Time embedding
        t_emb = sinusoidal_embedding(timestep, self._time_dim)
        t_emb = self.time_mlp(t_emb)  # (B, time_dim)

        # Encoder with downsampling
        s1 = self.enc1(x, t_emb)                         # (B, bw, D, H, W)
        s2 = self.enc2(F.max_pool3d(s1, 2), t_emb)       # (B, bw*2, D/2, H/2, W/2)
        s3 = self.enc3(F.max_pool3d(s2, 2), t_emb)       # (B, bw*4, D/4, H/4, W/4)

        # Bottleneck
        bot = self.bottleneck(F.max_pool3d(s3, 2), t_emb)  # (B, bw*4, D/8, H/8, W/8)

        # Self-attention at bottleneck
        b, c, d, h, w = bot.shape
        bot_flat = bot.view(b, c, d * h * w).permute(0, 2, 1)  # (B, DHW, C)
        bot_norm = self.attn_norm(bot)
        bot_norm_flat = bot_norm.view(b, c, d * h * w).permute(0, 2, 1)
        attn_out, _ = self.attn(bot_norm_flat, bot_norm_flat, bot_norm_flat)
        bot = bot + attn_out.permute(0, 2, 1).view(b, c, d, h, w)

        # Decoder with trilinear upsampling + skip concat
        up3 = F.interpolate(bot, size=s3.shape[2:], mode="trilinear", align_corners=False)
        d3 = self.dec3(torch.cat([up3, s3], dim=1), t_emb)

        up2 = F.interpolate(d3, size=s2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([up2, s2], dim=1), t_emb)

        up1 = F.interpolate(d2, size=s1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([up1, s1], dim=1), t_emb)

        return self.out(d1)


# ---------------------------------------------------------------------------
# Gaussian Diffusion
# ---------------------------------------------------------------------------


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine noise schedule (Nichol & Dhariwal, 2021).

    Args:
        timesteps: Number of diffusion timesteps T.
        s: Small offset to prevent beta from being too small near t=0.

    Returns:
        Beta tensor of shape ``(T,)``.
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((t / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(0, 0.9999).float()


class GaussianDiffusion3D(nn.Module):
    """Gaussian diffusion process for 3D volumetric data.

    Implements:
    - Cosine noise schedule with T timesteps
    - q_sample: forward diffusion (add noise at timestep t)
    - p_losses: training loss (L1 on predicted noise)
    - ddim_reconstruct: deterministic DDIM sampling from test_timestep → 0

    All schedule tensors are registered as non-trainable buffers.

    Args:
        model: Denoising U-Net (DenoisingUNet3D).
        timesteps: Total number of diffusion timesteps T. Defaults to ``1000``.
        sampling_timesteps: Number of DDIM steps during inference. Defaults to ``50``.
        test_timestep: Fixed timestep t* for adding noise during inference. Defaults to ``150``.
    """

    def __init__(
        self,
        model: nn.Module,
        timesteps: int = 1000,
        sampling_timesteps: int = 50,
        test_timestep: int = 300,
    ) -> None:
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.sampling_timesteps = sampling_timesteps
        self.test_timestep = test_timestep

        # Compute schedule
        betas = _cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Register all schedule tensors as float32 buffers
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt().float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt().float())

    def _extract(self, arr: torch.Tensor, t: torch.Tensor, shape: tuple) -> torch.Tensor:
        """Gather schedule values at timestep t and broadcast to shape.

        Args:
            arr: Schedule buffer of shape ``(T,)``.
            t: Timestep indices of shape ``(B,)``.
            shape: Target shape to broadcast to.

        Returns:
            Tensor of the target shape.
        """
        out = arr.gather(0, t.long())
        return out.view(t.shape[0], *((1,) * (len(shape) - 1)))

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward diffusion: add noise at timestep t.

        x_t = sqrt(ā_t) * x0 + sqrt(1 - ā_t) * noise

        Args:
            x0: Clean input ``(B, C, D, H, W)``, expected in [-1, 1].
            t: Timestep indices ``(B,)``.
            noise: Optional pre-sampled Gaussian noise. If ``None``, sampled fresh.

        Returns:
            Noisy volume x_t of same shape as x0.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_1mac = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_ac * x0 + sqrt_1mac * noise

    def p_losses(self, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Training loss: predict noise from x_t.

        Args:
            x0: Clean input in [-1, 1], shape ``(B, C, D, H, W)``.
            t: Timestep indices ``(B,)``.

        Returns:
            Scalar L1 loss.
        """
        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)
        pred_noise = self.model(x_noisy, t)
        return F.l1_loss(pred_noise, noise)

    @torch.no_grad()
    def ddim_reconstruct(self, x0: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Reconstruct a (potentially anomalous) volume via DDIM denoising."""
        b = x0.shape[0]
        t_star = self.test_timestep

        # Add noise at t*
        noise = (
            torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, generator=generator)
            if generator is not None
            else torch.randn_like(x0)
        )
        t_tensor = torch.full((b,), t_star, device=x0.device, dtype=torch.long)
        x_t = self.q_sample(x0, t_tensor, noise)

        # DDIM timestep schedule: linearly spaced from t* to 0
        times = torch.linspace(t_star, 0, self.sampling_timesteps + 1, device=x0.device)
        times = times.long()

        for i in range(len(times) - 1):
            t_now = times[i].item()
            t_next = times[i + 1].item()

            t_batch = torch.full((b,), t_now, device=x0.device, dtype=torch.long)
            pred_noise = self.model(x_t, t_batch)

            # Predict x0 from x_t
            sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t_batch, x_t.shape)
            sqrt_1mac = self._extract(self.sqrt_one_minus_alphas_cumprod, t_batch, x_t.shape)
            pred_x0 = (x_t - sqrt_1mac * pred_noise) / sqrt_ac.clamp(min=1e-8)
            pred_x0 = pred_x0.clamp(-1, 1)

            if t_next <= 0:
                x_t = pred_x0
                break

            # DDIM step to t_next
            t_next_batch = torch.full((b,), t_next, device=x0.device, dtype=torch.long)
            sqrt_ac_next = self._extract(self.sqrt_alphas_cumprod, t_next_batch, x_t.shape)
            sqrt_1mac_next = self._extract(self.sqrt_one_minus_alphas_cumprod, t_next_batch, x_t.shape)
            x_t = sqrt_ac_next * pred_x0 + sqrt_1mac_next * pred_noise

        return x_t


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class CddpmModel(nn.Module):
    """cDDPM 3D anomaly detection model.

    Wraps DenoisingUNet3D and GaussianDiffusion3D.

    Training mode (``self.training=True``):
        - Normalizes input to [-1, 1]
        - Samples random timesteps
        - Returns scalar training loss (L1 on predicted noise)

    Eval mode (``self.training=False``):
        - Normalizes input to [-1, 1]
        - Reconstructs via DDIM denoising
        - Denormalizes to [0, 1]
        - Returns :class:`InferenceBatch` with anomaly_map and pred_score

    Args:
        base_width: Base channel width for the U-Net. Defaults to ``32``.
        timesteps: Total diffusion timesteps T. Defaults to ``1000``.
        sampling_timesteps: Number of DDIM steps at inference. Defaults to ``50``.
        test_timestep: Fixed noise timestep t* for inference. Defaults to ``150``.
    """

    def __init__(
        self,
        base_width: int = 32,
        timesteps: int = 1000,
        sampling_timesteps: int = 50,
        test_timestep: int = 300,
        n_ensemble: int = 4,
        in_channels: int = 1,
        ema_decay: float = 0.995,
    ) -> None:
        super().__init__()
        self.n_ensemble = n_ensemble
        self.ema_decay = float(ema_decay)
        unet = DenoisingUNet3D(in_channels=in_channels, base_width=base_width)
        self.diffusion = GaussianDiffusion3D(
            model=unet,
            timesteps=timesteps,
            sampling_timesteps=sampling_timesteps,
            test_timestep=test_timestep,
        )
        ema_unet = copy.deepcopy(unet).eval()
        ema_unet.requires_grad_(False)
        self.ema_diffusion = GaussianDiffusion3D(
            model=ema_unet,
            timesteps=timesteps,
            sampling_timesteps=sampling_timesteps,
            test_timestep=test_timestep,
        )

    @torch.no_grad()
    def update_ema(self) -> None:
        """Update EMA denoiser parameters from live training weights."""
        d = self.ema_decay
        for p_ema, p_live in zip(
            self.ema_diffusion.model.parameters(),
            self.diffusion.model.parameters(),
            strict=True,
        ):
            p_ema.data.mul_(d).add_(p_live.data, alpha=1.0 - d)

    def forward(self, x: torch.Tensor) -> torch.Tensor | InferenceBatch:
        """Forward pass.

        Args:
            x: Input volume ``(B, C, D, H, W)`` in [0, 1].

        Returns:
            Training: scalar loss tensor.
            Inference: :class:`InferenceBatch` with ``anomaly_map`` (B,1,D,H,W)
                and ``pred_score`` (B,).
        """
        x_norm = 2.0 * x - 1.0

        if self.training:
            b = x_norm.shape[0]
            t = torch.randint(0, self.diffusion.timesteps, (b,), device=x_norm.device)
            return self.diffusion.p_losses(x_norm, t)

        # Average n_ensemble reconstructed volumes first before taking |x0 - mean_x_hat|
        # and use a deterministic RNG generator so validation & test scores are reproducible.
        x0 = (x_norm + 1.0) / 2.0
        gen = torch.Generator(device=x_norm.device).manual_seed(0)
        x_hats = []
        for _ in range(self.n_ensemble):
            x_hat_norm = self.ema_diffusion.ddim_reconstruct(x_norm, generator=gen)
            x_hats.append((x_hat_norm + 1.0) / 2.0)
        x_hat_mean = torch.stack(x_hats).mean(0)
        anomaly_map = (x0 - x_hat_mean).abs().mean(dim=1, keepdim=True).clamp(0, 1)

        flat = anomaly_map.flatten(start_dim=1)
        k = max(1, int(flat.shape[1] * 0.01))
        pred_score = flat.topk(k, dim=1).values.mean(dim=1)

        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
