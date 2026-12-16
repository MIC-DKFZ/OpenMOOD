#!/usr/bin/env python3
"""Forensic probes for shortcut leakage, 2.5D tri-planar DINOv2, 192^3 resolution, and raw-HU z-scoring.

Portable OpenMOOD port of the MIDL 2027 Tier B shortcut and resolution probes.

Usage:
    python paper/scripts/shortcut_probes.py --data-dir "$OPENMOOD_DATA" --out-dir "$OPENMOOD_OUT/shortcut_probes"
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from anomalib.benchmark3d import runner as R
from anomalib.metrics.volumetric_clinical import ExactVoxelEvaluator
from anomalib.models.components.medical_encoders.primus_adapter import PrimusAdapter
from anomalib.models.components.medical_encoders.resenc_adapter import ResEncLAdapter
from anomalib.models.components.medical_encoders.spectre_adapter import SpectreAdapter
from anomalib.models.image.patchcore3d.torch_model import Patchcore3DModel
from anomalib.models.image.slice_dinov2.torch_model import SliceDINOv2PatchCoreModel

CLIN6_SPEC = [
    ("bhsd", "bhsd_128", "ct"),
    ("lidc", "lidc_128", "ct"),
    ("autopet", "autopet_128", "ct"),
    ("picai", "picai_v3_128", "mri"),
    ("pants", "pants_128", "ct"),
    ("ctrate", "ctrate_hemi_intact_128", "ct"),
]


def _resolve_cache(data_dir: Path, cache_name: str, ds: str) -> Path | None:
    candidates = [data_dir / cache_name]
    if ds == "picai":
        candidates.append(data_dir / "picai_128")
    elif ds == "mood_brain":
        candidates.extend([data_dir / "mood_brain_128_v2", data_dir / "mood_brain_128"])
    for p in candidates:
        if (p / "train").is_dir() and (p / "test/imgs/normal").is_dir():
            return p
    return None


def fg_roi(img_np: np.ndarray, ds: str) -> np.ndarray:
    fg = img_np > 0
    if ds == "ctrate":
        return fg
    if ds in ("picai", "pants"):
        return ndimage.binary_erosion(fg, iterations=max(1, round(4 * fg.shape[0] / 128)))
    if ds == "mood_brain":
        return ndimage.binary_fill_holes(ndimage.binary_dilation(fg, iterations=max(1, round(8 * fg.shape[0] / 128))))
    return ndimage.binary_fill_holes(ndimage.binary_dilation(fg, iterations=max(1, round(2 * fg.shape[0] / 128))))


def list_test_volumes(cache: Path) -> list[tuple[str, Path, Path]]:
    items: list[tuple[str, Path, Path]] = []
    for np_f in sorted((cache / "test/imgs/normal").glob("*.npy")):
        items.append(("normal", np_f, cache / "test/labels/normal" / np_f.name))
    abn_root = cache / "test/imgs/abnormal"
    for cat_dir in sorted(abn_root.iterdir()):
        if not cat_dir.is_dir() or cat_dir.name == "toy_val":
            continue
        cat = f"abnormal/{cat_dir.name}"
        for np_f in sorted(cat_dir.glob("*.npy")):
            items.append((cat, np_f, cache / "test/labels/abnormal" / cat_dir.name / np_f.name))
    return items


def list_train_volumes(cache: Path) -> list[Path]:
    all_tr = sorted(p for p in (cache / "train").glob("*.npy") if not p.name.startswith(("cache_volumetric_", "cache_2d_volumetric_")))
    return all_tr[: int(round(0.9 * len(all_tr)))]


def cv_logreg_auroc(X: np.ndarray, y: np.ndarray, seed: int = 42) -> float:
    n_splits = max(2, min(5, int((y == 0).sum()), int((y == 1).sum())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        sc = StandardScaler()
        x_tr = sc.fit_transform(X[tr])
        x_va = sc.transform(X[va])
        clf = LogisticRegression(C=0.01, max_iter=500, random_state=seed)
        clf.fit(x_tr, y[tr])
        oof[va] = clf.predict_proba(x_va)[:, 1]
    return float(roc_auc_score(y, oof))


def run_lesion_masked_shortcut_probe(
    data_dir: Path,
    spectre: SpectreAdapter,
    primus: PrimusAdapter,
    device: torch.device,
) -> dict:
    """Probe whether deep token features retain pathology signal outside dilated lesion masks."""
    out = {}
    for ds, cache_name, mod in CLIN6_SPEC:
        cache = _resolve_cache(data_dir, cache_name, ds)
        if cache is None:
            continue
        enc = primus if mod == "mri" else spectre
        enc_name = "primus" if mod == "mri" else "spectre"
        items = list_test_volumes(cache)
        tok_maps, fg_tok_masks, les_tok_masks, labels = [], [], [], []
        with torch.no_grad():
            for cat, ip, lp in items:
                img = np.load(ip).astype(np.float32)
                if img.ndim == 4:
                    img = img[0]
                mask = (np.load(lp) > 0) if lp.is_file() else np.zeros_like(img, dtype=bool)
                x = torch.from_numpy(img[None, None]).to(device)
                fmap = enc(x)["layer3"][0].float().cpu().numpy()
                gshape = fmap.shape[1:]
                fg = (img > 0).astype(np.float32)
                fg_g = F.interpolate(torch.from_numpy(fg)[None, None], size=gshape, mode="area")[0, 0].numpy() > 0.05
                if mask.any():
                    dil = ndimage.binary_dilation(mask, iterations=4).astype(np.float32)
                    les_g = F.adaptive_max_pool3d(torch.from_numpy(dil)[None, None], gshape)[0, 0].numpy() > 0.5
                else:
                    les_g = np.zeros(gshape, dtype=bool)
                tok_maps.append(fmap.astype(np.float16))
                fg_tok_masks.append(fg_g)
                les_tok_masks.append(les_g)
                labels.append(int(cat != "normal"))

        y = np.asarray(labels, dtype=int)
        abn_idx = np.flatnonzero(y == 1)
        norm_idx = np.flatnonzero(y == 0)
        if len(abn_idx) < 2 or len(norm_idx) < 2:
            continue

        def _pool(fmap16: np.ndarray, keep: np.ndarray) -> np.ndarray:
            f = fmap16.astype(np.float32)
            if not keep.any():
                keep = np.ones(f.shape[1:], dtype=bool)
            pts = f[:, keep]
            return np.concatenate([pts.mean(axis=1), pts.std(axis=1)], axis=0)

        x_unmasked = np.stack([_pool(tok_maps[i], fg_tok_masks[i]) for i in range(len(y))], axis=0)
        au_unmasked = cv_logreg_auroc(x_unmasked, y, seed=42)

        au_masked_seeds = []
        frac_masked_abn = float(np.mean([les_tok_masks[i].sum() / max(fg_tok_masks[i].sum(), 1) for i in abn_idx]))
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            yoked = rng.choice(abn_idx, size=len(norm_idx), replace=True)
            norm_map = {int(ni): int(ai) for ni, ai in zip(norm_idx, yoked)}
            x_m = np.stack(
                [
                    _pool(tok_maps[i], fg_tok_masks[i] & (~(les_tok_masks[i] if y[i] == 1 else les_tok_masks[norm_map[i]])))
                    for i in range(len(y))
                ],
                axis=0,
            )
            au_masked_seeds.append(cv_logreg_auroc(x_m, y, seed=42 + seed))

        out[ds] = {
            "encoder": enc_name,
            "n_test": len(y),
            "mean_lesion_token_frac_masked": frac_masked_abn,
            "unmasked_deep_probe_auroc": au_unmasked,
            "lesion_masked_deep_probe_mean": float(np.mean(au_masked_seeds)),
            "lesion_masked_deep_probe_sd": float(np.std(au_masked_seeds, ddof=1)),
        }
        print(f"  [{ds:7s}] ({enc_name:7s}) unmasked={au_unmasked:.4f} | masked={np.mean(au_masked_seeds):.4f}", flush=True)
    return out


def run_triplanar_25d_dinov2(data_dir: Path, device: torch.device) -> dict:
    """Evaluate axial 2D vs tri-planar 2.5D DINOv2 PatchCore sharing one DINOv2 backbone."""
    tracks = CLIN6_SPEC + [("mood_brain", "mood_brain_128", "mri")]
    base = SliceDINOv2PatchCoreModel(input_channels=1, pretrained=True, slice_stride=2, max_bank_tokens=16384).eval().to(device)
    shared_backbone = base.backbone
    out = {}
    for ds, cache_name, _ in tracks:
        cache = _resolve_cache(data_dir, cache_name, ds)
        if cache is None:
            continue
        tr_paths = list_train_volumes(cache)
        test_items = list_test_volumes(cache)
        cats = ["normal"] + sorted({c for c, _, _ in test_items if c != "normal"})

        model_2d = SliceDINOv2PatchCoreModel(input_channels=1, pretrained=False, slice_stride=2, max_bank_tokens=16384, triplanar=False)
        model_2d.backbone = shared_backbone
        model_25d = SliceDINOv2PatchCoreModel(input_channels=1, pretrained=False, slice_stride=2, max_bank_tokens=16384, triplanar=True)
        model_25d.backbone = shared_backbone
        model_2d.train().to(device)
        model_25d.train().to(device)

        with torch.no_grad():
            for p in tr_paths:
                arr = np.load(p).astype(np.float32)
                if arr.ndim == 3:
                    arr = arr[None]
                elif arr.ndim == 4 and arr.shape[0] > 1:
                    arr = arr[:1]
                if ds == "mood_brain":
                    arr = np.stack([ndimage.gaussian_filter(arr[c], sigma=0.7) for c in range(arr.shape[0])], axis=0)
                x = torch.from_numpy(arr[None]).to(device)
                model_2d(x)
                model_25d(x)
        model_2d.fit()
        model_25d.fit()
        model_2d.eval()
        model_25d.eval()

        ev_2d, ev_25d = ExactVoxelEvaluator(cats), ExactVoxelEvaluator(cats)
        y_list, s2d_fg, s25d_fg = [], [], []
        with torch.no_grad():
            for cat, ip, lp in test_items:
                arr = np.load(ip).astype(np.float32)
                if arr.ndim == 3:
                    arr = arr[None]
                elif arr.ndim == 4 and arr.shape[0] > 1:
                    arr = arr[:1]
                if ds == "mood_brain":
                    arr = np.stack([ndimage.gaussian_filter(arr[c], sigma=0.7) for c in range(arr.shape[0])], axis=0)
                mask = (np.load(lp) > 0) if lp.is_file() else np.zeros(arr.shape[1:], dtype=bool)
                roi = fg_roi(arr[0], ds)
                x = torch.from_numpy(arr[None]).to(device)
                am_2d = model_2d(x).anomaly_map[0, 0].float().cpu().numpy()
                am_25d = model_25d(x).anomaly_map[0, 0].float().cpu().numpy()
                ev_2d.add(am_2d, mask, cat)
                ev_25d.add(am_25d, mask, cat)
                y_list.append(int(cat != "normal"))
                s2d_fg.append(float(am_2d[roi].max() if roi.any() else am_2d.max()))
                s25d_fg.append(float(am_25d[roi].max() if roi.any() else am_25d.max()))

        y_arr = np.asarray(y_list, dtype=int)
        m2d, m25d = ev_2d.compute(), ev_25d.compute()
        out[ds] = {
            "2d_axial_fg": float(roc_auc_score(y_arr, s2d_fg)),
            "2d_axial_vap": float(m2d["voxel_ap_pooled"]),
            "25d_triplanar_fg": float(roc_auc_score(y_arr, s25d_fg)),
            "25d_triplanar_vap": float(m25d["voxel_ap_pooled"]),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run OpenMOOD shortcut, 2.5D DINOv2, and resolution probes.")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("OPENMOOD_DATA") or os.environ.get("MOOD3D_DATA") or (Path.cwd() / "data")),
        help="Prepared OpenMOOD dataset cache root.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("OPENMOOD_OUT") or (Path.cwd() / "results")) / "shortcut_probes",
        help="Directory where probe JSON results are saved.",
    )
    p.add_argument("--primus", type=str, default=None, help="Optional override path for Primus checkpoint.")
    p.add_argument("--resencl", type=str, default=None, help="Optional override path for ResEnc-L checkpoint.")
    a = p.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    if a.primus:
        os.environ["OPENMOOD_PRIMUS"] = a.primus
    if a.resencl:
        os.environ["OPENMOOD_RESENC"] = a.resencl
    primus_ckpt = R._resolve_encoder_checkpoint("primus")

    spectre = SpectreAdapter(input_channels=1).eval().to(device)
    spectre.requires_grad_(False)
    primus128 = PrimusAdapter(input_channels=1, input_shape=(128, 128, 128), pretrained_path=primus_ckpt).eval().to(device)
    primus128.requires_grad_(False)

    res_shortcut = run_lesion_masked_shortcut_probe(a.data_dir, spectre, primus128, device)
    del spectre, primus128
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res_25d = run_triplanar_25d_dinov2(a.data_dir, device)
    out_obj = {
        "lesion_masked_shortcut_probe": res_shortcut,
        "triplanar_25d_dinov2": res_25d,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (a.out_dir / "tier_b_shortcut_25d_res.json").write_text(json.dumps(out_obj, indent=2))
    print(f"DONE shortcut_probes in {time.time() - t0:.1f}s -> {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
