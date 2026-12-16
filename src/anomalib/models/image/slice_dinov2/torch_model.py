# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for axial-slice DINOv2 PatchCore over 3D volumes."""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch
from anomalib.models.components import DynamicBufferMixin


class SliceDINOv2PatchCoreModel(DynamicBufferMixin, nn.Module):
    """Frozen 2D DINOv2 ViT applied over axial slices with a PatchCore memory bank."""

    def __init__(
        self,
        input_channels: int = 1,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        pretrained: bool = True,
        slice_stride: int = 2,
        img_size: int = 224,
        max_bank_tokens: int = 16384,
        num_neighbors: int = 9,
        slice_batch_size: int = 32,
        layer_indices: tuple[int, ...] = (5, 8, 11),
        triplanar: bool = False,
    ) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        self.model_name = model_name
        self.slice_stride = max(1, int(slice_stride))
        self.img_size = int(img_size)
        self.max_bank_tokens = int(max_bank_tokens)
        self.num_neighbors = max(1, int(num_neighbors))
        self.slice_batch_size = max(1, int(slice_batch_size))
        self.layer_indices = tuple(layer_indices)
        self.triplanar = bool(triplanar)

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
        ).eval()
        self.backbone.requires_grad_(False)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("memory_bank", torch.empty(0))
        self._embedding_store: list[torch.Tensor] = []
        if self.triplanar:
            self.register_buffer("memory_bank_coronal", torch.empty(0))
            self.register_buffer("memory_bank_sagittal", torch.empty(0))
            self._plane_stores: dict[str, list[torch.Tensor]] = {
                "axial": self._embedding_store,
                "coronal": [],
                "sagittal": [],
            }
        else:
            self._plane_stores = {"axial": self._embedding_store}

    def _prepare_slices_rgb(self, vol: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert single RAS volume ``(C, X, Y, Z)`` into normalized axial slices ``(N_z, 3, S, S)`` and fg mask."""
        c, _x, _y, z = vol.shape
        stride = 1 if z <= 32 else self.slice_stride
        sl_raw = vol[:, :, :, ::stride].permute(3, 0, 1, 2)  # (N_z, C, X, Y)
        fg_raw = (sl_raw > 0).any(dim=1, keepdim=True).float()
        if c == 1:
            sl = sl_raw.repeat(1, 3, 1, 1)
        elif c == 2:
            mid = 0.5 * (sl_raw[:, 0:1] + sl_raw[:, 1:2])
            sl = torch.cat([sl_raw, mid], dim=1)
        elif c > 3:
            sl = sl_raw[:, :3]
        else:
            sl = sl_raw
        if (sl.shape[-2], sl.shape[-1]) != (self.img_size, self.img_size):
            sl = F.interpolate(sl.float(), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            fg_raw = F.interpolate(fg_raw, size=(self.img_size, self.img_size), mode="nearest")
        else:
            sl = sl.float()
        sl_norm = (sl - self.mean.to(sl.device, sl.dtype)) / self.std.to(sl.device, sl.dtype)
        return sl_norm, fg_raw

    @torch.no_grad()
    def _extract_tokens(self, slices_rgb: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        self.backbone.eval()
        chunks = []
        gh = gw = 0
        for i in range(0, slices_rgb.shape[0], self.slice_batch_size):
            sub = slices_rgb[i : i + self.slice_batch_size]
            feats = self.backbone.forward_intermediates(
                sub,
                indices=self.layer_indices,
                norm=True,
                return_prefix_tokens=False,
                output_fmt="NCHW",
                intermediates_only=True,
            )
            # Local 3x3 PatchCore-style neighborhood aggregation + per-layer L2 normalization
            pooled = [F.normalize(F.avg_pool2d(f.float(), kernel_size=3, stride=1, padding=1), dim=1) for f in feats]
            cat = F.normalize(torch.cat(pooled, dim=1), dim=1)  # (B_sl, C_cat, gh, gw)
            gh, gw = int(cat.shape[-2]), int(cat.shape[-1])
            chunks.append(cat.permute(0, 2, 3, 1).reshape(sub.shape[0], gh * gw, -1))
        return torch.cat(chunks, dim=0), (gh, gw)

    @staticmethod
    def _sample_volume_tokens(flat: torch.Tensor, fg_flat: torch.Tensor, cap: int) -> torch.Tensor:
        """Uniformly random-sample tokens without stride aliasing, prioritizing foreground anatomy."""
        n = flat.shape[0]
        if n <= cap:
            return flat
        fg_idx = torch.nonzero(fg_flat, as_tuple=False).squeeze(1)
        bg_idx = torch.nonzero(~fg_flat, as_tuple=False).squeeze(1)
        n_fg_target = min(int(fg_idx.numel()), int(round(0.9 * cap)))
        n_bg_target = min(int(bg_idx.numel()), cap - n_fg_target)
        # Backfill from foreground if background has fewer tokens than target
        if n_fg_target + n_bg_target < cap and fg_idx.numel() > n_fg_target:
            n_fg_target = min(int(fg_idx.numel()), cap - n_bg_target)
        chosen = []
        if n_fg_target > 0:
            perm_fg = torch.randperm(int(fg_idx.numel()), device=flat.device)[:n_fg_target]
            chosen.append(fg_idx[perm_fg])
        if n_bg_target > 0:
            perm_bg = torch.randperm(int(bg_idx.numel()), device=flat.device)[:n_bg_target]
            chosen.append(bg_idx[perm_bg])
        idx = torch.cat(chosen, dim=0) if chosen else torch.randperm(n, device=flat.device)[:cap]
        return flat[idx]

    @staticmethod
    def _permute_vol(vol: torch.Tensor, plane: str) -> torch.Tensor:
        """Permute ``(C, X, Y, Z)`` so the sliced axis becomes last."""
        if plane == "axial":
            return vol
        if plane == "coronal":
            return vol.permute(0, 1, 3, 2).contiguous()
        return vol.permute(0, 2, 3, 1).contiguous()

    @staticmethod
    def _unpermute_map(amap: torch.Tensor, plane: str) -> torch.Tensor:
        """Restore ``(1, 1, ...)`` plane map back to ``(1, 1, X, Y, Z)``."""
        if plane == "axial":
            return amap
        if plane == "coronal":
            return amap.permute(0, 1, 2, 4, 3).contiguous()
        return amap.permute(0, 1, 4, 2, 3).contiguous()

    @torch.no_grad()
    def fit(self) -> None:
        """Build subsampled DINOv2 patch memory bank(s) on device."""
        planes = ("axial", "coronal", "sagittal") if self.triplanar else ("axial",)
        for plane in planes:
            store = self._plane_stores[plane]
            if not store:
                msg = f"SliceDINOv2PatchCoreModel has no embeddings collected for plane {plane!r} before fit()."
                raise ValueError(msg)
            full = torch.cat(store, dim=0)
            store.clear()
            if full.shape[0] > self.max_bank_tokens:
                idx = torch.randperm(full.shape[0])[: self.max_bank_tokens]
                full = full[idx.to(full.device)]
            attr = "memory_bank" if plane == "axial" else f"memory_bank_{plane}"
            setattr(self, attr, full.contiguous())

    def _knn_distances(
        self,
        queries: torch.Tensor,
        bank_tensor: torch.Tensor | None = None,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        bank = (self.memory_bank if bank_tensor is None else bank_tensor).to(queries.device, queries.dtype)
        k = min(self.num_neighbors, bank.shape[0])
        dists = []
        for i in range(0, queries.shape[0], chunk_size):
            dmat = torch.cdist(queries[i : i + chunk_size], bank)
            knn = dmat.topk(k, dim=1, largest=False).values.mean(dim=1)
            dists.append(knn)
        return torch.cat(dists, dim=0)

    def forward(self, batch: torch.Tensor) -> torch.Tensor | InferenceBatch:
        planes = ("axial", "coronal", "sagittal") if self.triplanar else ("axial",)
        if self.training:
            cap_per_vol = max(128, self.max_bank_tokens // 16)
            for b in range(batch.shape[0]):
                for plane in planes:
                    vol_p = self._permute_vol(batch[b], plane)
                    slices, fg_raw = self._prepare_slices_rgb(vol_p)
                    tok, (gh, gw) = self._extract_tokens(slices)
                    fg_grid = F.adaptive_max_pool2d(fg_raw, (gh, gw)).reshape(-1) > 0
                    flat = tok.reshape(-1, tok.shape[-1])
                    sampled = self._sample_volume_tokens(flat, fg_grid.to(flat.device), cap_per_vol)
                    self._plane_stores[plane].append(sampled.detach().cpu())
            return batch.new_zeros(())

        if self.memory_bank.numel() == 0:
            msg = "SliceDINOv2PatchCoreModel memory bank is empty; call fit() first."
            raise ValueError(msg)

        amaps = []
        x_full, y_full, z_full = batch.shape[2:]
        for b in range(batch.shape[0]):
            plane_maps = []
            for plane in planes:
                bank_p = self.memory_bank if plane == "axial" else getattr(self, f"memory_bank_{plane}")
                vol_p = self._permute_vol(batch[b], plane)
                p_shape = vol_p.shape[1:]
                slices, _ = self._prepare_slices_rgb(vol_p)
                tok, (gh, gw) = self._extract_tokens(slices)
                n_sl = tok.shape[0]
                scores = self._knn_distances(tok.reshape(-1, tok.shape[-1]), bank_tensor=bank_p).reshape(n_sl, gh, gw)
                scores_xyz = scores.permute(1, 2, 0)[None, None]
                amap_p = F.interpolate(scores_xyz, size=p_shape, mode="trilinear", align_corners=False)
                plane_maps.append(self._unpermute_map(amap_p, plane))
            amap = sum(plane_maps) / float(len(plane_maps))
            if amap.shape[2:] != (x_full, y_full, z_full):
                amap = F.interpolate(amap, size=(x_full, y_full, z_full), mode="trilinear", align_corners=False)
            amaps.append(amap)
        anomaly_map = torch.cat(amaps, dim=0)
        pred_score = anomaly_map.flatten(1).amax(1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
