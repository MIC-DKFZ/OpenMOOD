# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Adapter for the Primus 3D ViT encoder (EVA, MAE-pretrained with nnssl, e.g. ``small_primus.pth``).

Returns per-token feature maps with the same interface as :class:`SpectreAdapter`.
"""

import torch
from torch.nn import functional as F  # noqa: N812

from .base import MedicalImageEncoder


class PrimusAdapter(MedicalImageEncoder):
    """Primus EVA encoder returning per-token feature maps.

    With ``pretrained_path`` the architecture is rebuilt from the checkpoint's nnssl plan and the stem and
    encoder weights are loaded strictly. Primus was MAE-pretrained on per-volume z-scored inputs with rotary
    position embeddings (without RoPE the pretrained encoder reconstructs masked patches no better than
    predicting zero), so inputs are z-scored here and RoPE is always on. The learned position embedding of the
    pretraining grid (24^3 tokens for 192^3 crops) is resized trilinearly to the token grid of ``input_shape``;
    other input sizes (any multiple of the patch size) get a resized embedding and their own RoPE table.

    Args:
        input_channels: Input channels (1 for the published checkpoints).
        input_shape: Main volume size ``(D, H, W)``; every axis a multiple of the patch size.
        pretrained_path: nnssl checkpoint. ``None`` builds a randomly initialised encoder from the arguments below.
        block_indices: EVA blocks (0-based) returned as ``layer1``, ``layer2``, ...; ``layer0`` is the last one.
            Defaults to the blocks at 1/3, 2/3 and the full depth.
        embed_dim, patch_embed_size, eva_depth, eva_numheads: Architecture when no checkpoint is given.

    Output: ``{"layer0", "layer1", ...}`` each ``(B, embed_dim, D/p, H/p, W/p)``.
    """

    def __init__(
        self,
        input_channels: int = 1,
        input_shape: tuple[int, int, int] = (128, 128, 128),
        pretrained_path: str | None = None,
        block_indices: tuple[int, ...] | None = None,
        embed_dim: int = 864,
        patch_embed_size: tuple[int, int, int] = (8, 8, 8),
        eva_depth: int = 16,
        eva_numheads: int = 12,
        transpose_zyx: bool = False,
    ) -> None:
        from dynamic_network_architectures.architectures.primus import Primus

        arch = {"embed_dim": embed_dim, "patch_embed_size": patch_embed_size, "encoder_eva_depth": eva_depth,
                "encoder_eva_numheads": eva_numheads, "init_values": None, "scale_attn_inner": False}
        weights = None
        if pretrained_path is not None:
            checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            arch = checkpoint["nnssl_adaptation_plan"]["architecture_plans"]["arch_kwargs"]
            weights = checkpoint["network_weights"]
        super().__init__(input_channels=input_channels, output_channels=arch["embed_dim"])
        self.transpose_zyx = bool(transpose_zyx)
        raw_shape = tuple(input_shape)
        self.input_shape = (raw_shape[2], raw_shape[1], raw_shape[0]) if self.transpose_zyx else raw_shape
        self.patch = tuple(arch["patch_embed_size"])
        net = Primus(
            input_channels=input_channels,
            embed_dim=arch["embed_dim"],
            patch_embed_size=self.patch,
            num_classes=1,
            eva_depth=arch["encoder_eva_depth"],
            eva_numheads=arch["encoder_eva_numheads"],
            input_shape=self.input_shape,
            init_values=arch["init_values"],
            scale_attn_inner=arch["scale_attn_inner"],
            use_rot_pos_emb=True,
        )
        self.patch_embed, self.eva = net.down_projection, net.eva  # the MAE decoder / up-projection are not needed
        if weights is not None:
            self._load(weights, tuple(arch["input_shape"]))
        self._grids: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        depth = len(self.eva.blocks)
        self.block_indices = list(block_indices or (depth // 3 - 1, 2 * depth // 3 - 1, depth - 1))
        self.out_dims = [self.output_channels] * len(self.block_indices)

    def _load(self, weights: dict[str, torch.Tensor], pretrain_shape: tuple[int, int, int]) -> None:
        stem = {k.removeprefix("down_projection."): v for k, v in weights.items() if k.startswith("down_projection.")}
        if self.input_channels > 1:
            for k, v in list(stem.items()):
                if v.ndim == 5 and v.shape[1] == 1:
                    stem[k] = v.repeat(1, self.input_channels, 1, 1, 1) / float(self.input_channels)
        eva = {k.removeprefix("eva."): v for k, v in weights.items() if k.startswith("eva.")}
        pt_grid = tuple(s // p for s, p in zip(pretrain_shape, self.patch, strict=True))
        grid = tuple(s // p for s, p in zip(self.input_shape, self.patch, strict=True))
        if pt_grid != grid:  # (1, N, C) token order is (D, H, W) row-major, as produced by the patch embedding
            pe = eva["pos_embed"]
            c = pe.shape[-1]
            pe = F.interpolate(pe.reshape(1, *pt_grid, c).permute(0, 4, 1, 2, 3), size=grid, mode="trilinear")
            eva["pos_embed"] = pe.permute(0, 2, 3, 4, 1).reshape(1, -1, c)
        self.patch_embed.load_state_dict(stem, strict=True)
        self.eva.load_state_dict(eva, strict=True)

    def _position(self, grid: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        """Absolute position embedding and RoPE table for a token grid (cached; built grid = loaded weights)."""
        if grid == tuple(self.eva.rope.feat_shape):
            return self.eva.pos_embed, self.eva.rope.get_embed()
        key = (grid, str(self.eva.pos_embed.device))  # the model may be moved after a probe call
        if key not in self._grids:
            from timm.layers import RotaryEmbeddingCat

            pe = self.eva.pos_embed
            c = pe.shape[-1]
            built = tuple(self.eva.rope.feat_shape)
            pe = F.interpolate(pe.reshape(1, *built, c).permute(0, 4, 1, 2, 3), size=grid, mode="trilinear")
            rope = RotaryEmbeddingCat(self.eva.rope.dim, in_pixels=False, feat_shape=list(grid), ref_feat_shape=list(grid))
            self._grids[key] = (pe.permute(0, 2, 3, 4, 1).reshape(1, -1, c), rope.get_embed().to(pe.device))
        return self._grids[key]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract per-token feature maps from ``(B, C, D, H, W)``."""
        if self.transpose_zyx:
            x = x.permute(0, 1, 4, 3, 2)
        b = x.shape[0]
        dims = tuple(range(1, x.ndim))
        x = (x - x.mean(dim=dims, keepdim=True)) / x.std(dim=dims, keepdim=True).clamp_min(1e-6)  # nnssl z-score
        x = self.patch_embed(x)
        grid = tuple(x.shape[2:])
        pos_embed, rope = self._position(grid)
        x = x.flatten(2).transpose(1, 2) + pos_embed
        features = {}
        for i, block in enumerate(self.eva.blocks[: max(self.block_indices) + 1]):
            x = block(x, rope=rope)
            if i in self.block_indices:
                feat = self.eva.norm(x).transpose(1, 2).reshape(b, -1, *grid)
                if self.transpose_zyx:
                    feat = feat.permute(0, 1, 4, 3, 2)
                features[f"layer{self.block_indices.index(i) + 1}"] = feat.contiguous()
        features["layer0"] = features[f"layer{len(self.block_indices)}"]
        return self._apply_feature_scale(features)

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Same as :meth:`forward` (already returns a dict)."""
        return self.forward(x)
