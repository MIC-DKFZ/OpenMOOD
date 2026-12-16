#!/usr/bin/env python3
"""Lesion-level mixed-effects analysis, prevalence-calibrated vAP, and fixed-FPR normal FP audit.

Portable OpenMOOD port of the MIDL 2027 Tier B lesion and localization analysis across the six
clinical cohorts using saved ManyTasks3D 5-fold weights and 1-pass frozen SPECTRE PatchCore3D / PaDiM3D.

Usage:
    python paper/scripts/lesion_analysis.py --data-dir "$OPENMOOD_DATA" --runs-dir "$OPENMOOD_OUT"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import minimize
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from anomalib.metrics.volumetric_clinical import (
    ExactVoxelEvaluator,
    FROCEvaluator,
    compute_prevalence_calibrated_ap,
)
from anomalib.models.components.medical_encoders.spectre_adapter import SpectreAdapter
from anomalib.models.image.many_tasks.torch_model import ManyTasksModel
from anomalib.models.image.padim.torch_model import PadimModel
from anomalib.models.image.patchcore3d.torch_model import Patchcore3DModel

CLIN6_SPEC = [
    ("bhsd", "bhsd_128", "bhsd", 1.7 * 1.7 * 1.4),
    ("lidc", "lidc_128", "lidc", 1.6 * 2.0 * 2.3),
    ("autopet", "autopet_128", "autopet", 3.8 * 2.8 * 5.9),
    ("picai", "picai_v3_128", "picai_v3", 0.9 * 0.9 * 0.7),
    ("pants", "pants_128", "pants", 2.7 * 1.8 * 1.6),
    ("ctrate", "ctrate_hemi_intact_128", "ctrate_hemi_intact", 1.5 * 1.9 * 2.5),
]


def _resolve_cache(data_dir: Path, cache_name: str, ds: str) -> Path | None:
    candidates = [data_dir / cache_name]
    if ds == "picai":
        candidates.append(data_dir / "picai_128")
    for p in candidates:
        if (p / "train").is_dir() and (p / "test/imgs/normal").is_dir():
            return p
    return None


def _find_mt_dir(runs_dir: Path, ds_dir_name: str) -> Path | None:
    for cand in (
        runs_dir / ds_dir_name / "runs/spectre128_smooth0",
        runs_dir / ds_dir_name / "runs/spectre_r128_smooth0",
        runs_dir / ds_dir_name,
    ):
        if (cand / "manytasks3d_fold0/network.pt").is_file():
            return cand
    return None


def fg_roi(img_np: np.ndarray, ds: str) -> np.ndarray:
    fg = img_np > 0
    if ds == "ctrate":
        return fg
    if ds in ("picai", "pants"):
        return ndimage.binary_erosion(fg, iterations=4)
    return ndimage.binary_fill_holes(ndimage.binary_dilation(fg, iterations=2))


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


def fit_random_intercept_lmm(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> dict:
    """Exact REML random-intercept linear mixed model: y = X beta + u_g + eps."""
    uniq = np.unique(groups)
    g_idx = [np.flatnonzero(groups == g) for g in uniq]
    _, p = X.shape

    def neg_loglik(params: np.ndarray) -> float:
        sig2 = math.exp(float(params[0]))
        tau2 = math.exp(float(params[1]))
        xtvix = np.zeros((p, p), dtype=np.float64)
        xtviy = np.zeros(p, dtype=np.float64)
        logdet = 0.0
        for idx in g_idx:
            ng = len(idx)
            xg, yg = X[idx], y[idx]
            c = tau2 / (sig2 + ng * tau2)
            sx, sy = xg.sum(axis=0), yg.sum()
            xtvix += (xg.T @ xg - c * np.outer(sx, sx)) / sig2
            xtviy += (xg.T @ yg - c * sx * sy) / sig2
            logdet += (ng - 1) * math.log(sig2) + math.log(sig2 + ng * tau2)
        beta = np.linalg.solve(xtvix + 1e-12 * np.eye(p), xtviy)
        r = y - X @ beta
        quad = 0.0
        for idx in g_idx:
            ng = len(idx)
            rg = r[idx]
            c = tau2 / (sig2 + ng * tau2)
            quad += (float(rg @ rg) - c * float(rg.sum()) ** 2) / sig2
        sign, ld_xvx = np.linalg.slogdet(xtvix)
        if sign <= 0:
            return 1e12
        return 0.5 * (logdet + ld_xvx + quad)

    x0 = np.array([math.log(max(float(np.var(y)), 1e-4)), math.log(max(float(np.var(y)) * 0.2, 1e-4))])
    res = minimize(neg_loglik, x0=x0, method="BFGS")
    sig2 = math.exp(float(res.x[0]))
    tau2 = math.exp(float(res.x[1]))

    xtvix = np.zeros((p, p), dtype=np.float64)
    xtviy = np.zeros(p, dtype=np.float64)
    for idx in g_idx:
        ng = len(idx)
        xg, yg = X[idx], y[idx]
        c = tau2 / (sig2 + ng * tau2)
        sx, sy = xg.sum(axis=0), yg.sum()
        xtvix += (xg.T @ xg - c * np.outer(sx, sx)) / sig2
        xtviy += (xg.T @ yg - c * sx * sy) / sig2
    cov_beta = np.linalg.inv(xtvix)
    beta = cov_beta @ xtviy
    se = np.sqrt(np.diag(cov_beta))
    z = beta / np.maximum(se, 1e-12)
    pvals = [float(2.0 * norm.sf(abs(zi))) for zi in z]
    var_fixed = float(np.var(X[:, 1:] @ beta[1:]))
    denom = max(var_fixed + tau2 + sig2, 1e-12)
    return {
        "beta": [float(b) for b in beta],
        "se": [float(s) for s in se],
        "z": [float(zi) for zi in z],
        "p": pvals,
        "sigma2_resid": sig2,
        "tau2_cohort": tau2,
        "icc_cohort": tau2 / max(tau2 + sig2, 1e-12),
        "r2_marginal": var_fixed / denom,
        "r2_conditional": (var_fixed + tau2) / denom,
    }


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Partial Spearman correlation between x and y controlling for z."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    rxy = float(np.corrcoef(rx, ry)[0, 1])
    rxz = float(np.corrcoef(rx, rz)[0, 1])
    ryz = float(np.corrcoef(ry, rz)[0, 1])
    denom = math.sqrt(max((1.0 - rxz**2) * (1.0 - ryz**2), 1e-12))
    pr = float(np.clip((rxy - rxz * ryz) / denom, -0.9999, 0.9999))
    n = len(x)
    t_stat = pr * math.sqrt(max(n - 3, 1) / max(1.0 - pr**2, 1e-12))
    p_val = float(2.0 * norm.sf(abs(t_stat)))
    return pr, p_val


class _CachedEncoder(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.out_dims = inner.out_dims
        self._last_ptr: int | None = None
        self._last_out: dict[str, torch.Tensor] | None = None

    def clear_cache(self) -> None:
        self._last_ptr = None
        self._last_out = None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        ptr = x.data_ptr()
        if self._last_ptr == ptr and self._last_out is not None:
            return self._last_out
        dev_type = x.device.type
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
            out = self.inner(x)
        out = {k: v.float() for k, v in out.items()}
        self._last_ptr = ptr
        self._last_out = out
        return out

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.forward(x)


def load_or_fit_models(
    ds: str,
    cache: Path,
    mt_dir: Path | None,
    spectre_encoder: _CachedEncoder,
    device: torch.device,
) -> dict[str, torch.nn.Module]:
    models: dict[str, torch.nn.Module] = {}
    if mt_dir is not None:
        mt = ManyTasksModel(in_channels=1, num_networks=5)
        ok_mt = True
        for k in range(5):
            wp = mt_dir / f"manytasks3d_fold{k}/network.pt"
            if not wp.is_file():
                ok_mt = False
                break
            mt.networks[k].load_state_dict(torch.load(wp, map_location="cpu", weights_only=True))
        if ok_mt:
            models["manytasks3d"] = mt.eval().to(device)
            print(f"  [{ds}] Loaded ManyTasks3D (5-fold) from {mt_dir}", flush=True)

    tr_paths = list_train_volumes(cache)
    max_tok = max(128, min(1024, 240_000 // max(len(tr_paths), 1)))
    pc = Patchcore3DModel(
        encoder_name="spectre",
        input_channels=1,
        output_channels=0,
        encoder_config={"pretrained_path": None},
        max_tokens_per_volume=max_tok,
        num_neighbors=9,
    )
    pc.encoder = spectre_encoder
    pc.eval().to(device)

    padim = PadimModel(
        backbone="wide_resnet50_2",
        layers=["layer1", "layer2", "layer3"],
        pre_trained=False,
        n_features=550,
        encoder_name="spectre",
        input_channels=1,
        encoder_config={"pretrained_path": None},
    )
    padim.feature_extractor = spectre_encoder
    padim.eval().to(device)

    pc.train()
    padim.train()
    with torch.no_grad():
        for p in tr_paths:
            arr = np.load(p).astype(np.float32)
            if arr.ndim == 3:
                arr = arr[None]
            elif arr.ndim == 4 and arr.shape[0] > 1:
                arr = arr[:1]
            x = torch.from_numpy(arr[None]).to(device)
            spectre_encoder.clear_cache()
            pc(x)
            padim(x)
    spectre_encoder.clear_cache()
    pc.subsample_embedding(sampling_ratio=0.1)
    padim.fit()
    pc.eval()
    padim.eval()
    models["patchcore3d_sp"] = pc
    models["padim3d_sp"] = padim
    return models


def extract_lesion_meta_for_volume(img: np.ndarray, mask: np.ndarray, ds: str, vox_mm3: float) -> list[dict]:
    struct26 = np.ones((3, 3, 3), dtype=int)
    lbl, n_cc = ndimage.label(mask, structure=struct26)
    if n_cc == 0:
        return []
    fg = fg_roi(img, ds)
    slices = ndimage.find_objects(lbl)
    lesions = []
    for cid in range(1, n_cc + 1):
        sl = slices[cid - 1]
        if sl is None:
            continue
        sl_pad = tuple(slice(max(0, s.start - 5), min(img.shape[ax], s.stop + 5)) for ax, s in enumerate(sl))
        sub_lbl = lbl[sl_pad] == cid
        sub_img = img[sl_pad]
        sub_fg = fg[sl_pad]
        nvox = int(sub_lbl.sum())
        dil = ndimage.binary_dilation(sub_lbl, iterations=4)
        ring = dil & (~sub_lbl) & sub_fg & (sub_img < 0.98)
        if ring.sum() < 5:
            ring = dil & (~sub_lbl) & sub_fg
        if ring.sum() < 1:
            es = float("nan")
        else:
            m_les = float(np.median(sub_img[sub_lbl]))
            m_rng = float(np.median(sub_img[ring]))
            sd_rng = float(np.std(sub_img[ring]))
            es = abs(m_les - m_rng) / max(sd_rng, 1e-4)
        lesions.append({
            "cid": cid,
            "sl_pad": sl_pad,
            "sub_lbl": sub_lbl,
            "voxels": nvox,
            "ml": nvox * vox_mm3 / 1000.0,
            "contrast_es": es,
        })
    return lesions


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Lesion-level mixed-effects & prevalence-calibrated vAP analysis.")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("OPENMOOD_DATA") or os.environ.get("MOOD3D_DATA") or (Path.cwd() / "data")),
        help="Prepared OpenMOOD dataset cache root.",
    )
    p.add_argument(
        "--runs-dir",
        type=Path,
        default=Path(os.environ.get("OPENMOOD_OUT") or os.environ.get("MOOD3D_OUT") or (Path.cwd() / "results/openmood")),
        help="OpenMOOD runs directory (used to locate saved ManyTasks3D folds if present).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("OPENMOOD_OUT") or (Path.cwd() / "results")) / "lesion_analysis",
        help="Output directory for lesion analysis JSON and qualitative slice archive.",
    )
    a = p.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    _raw_spectre = SpectreAdapter(input_channels=1).eval().to(device)
    _raw_spectre.requires_grad_(False)
    spectre_encoder = _CachedEncoder(_raw_spectre)

    all_lesions_by_model: dict[str, list[dict]] = defaultdict(list)
    prevalence_cal_summary: dict[str, dict] = {}
    qualitative_arrays: dict[str, np.ndarray] = {}
    qualitative_meta: dict[str, dict] = {}
    top_normal_fps: dict[str, dict] = {}

    for ds, cache_name, ds_dir_name, vox_mm3 in CLIN6_SPEC:
        cache = _resolve_cache(a.data_dir, cache_name, ds)
        if cache is None:
            print(f"[{ds}] Cache not found under {a.data_dir}, skipping.", flush=True)
            continue
        mt_dir = _find_mt_dir(a.runs_dir, ds_dir_name)
        models = load_or_fit_models(ds, cache, mt_dir, spectre_encoder, device)
        test_items = list_test_volumes(cache)
        cats = ["normal"] + sorted({c for c, _, _ in test_items if c != "normal"})

        evaluators = {m: ExactVoxelEvaluator(cats) for m in models}
        froc_evs = {m: FROCEvaluator(nms_radius=5) for m in models}
        norm_fg_max: dict[str, list[float]] = {m: [] for m in models}
        norm_fp_peaks: dict[str, list[float]] = {m: [] for m in models}
        scan_records: dict[str, list[dict]] = {m: [] for m in models}
        raw_lesion_scores: dict[str, list[dict]] = {m: [] for m in models}
        qual_abn_target = None
        qual_norm_top: dict[str, tuple[float, str, np.ndarray, np.ndarray]] = {}

        with torch.no_grad():
            for idx_v, (cat, ip, lp) in enumerate(test_items):
                img = np.load(ip).astype(np.float32)
                if img.ndim == 4:
                    img = img[0]
                mask = (np.load(lp) > 0) if lp.is_file() else np.zeros_like(img, dtype=bool)
                roi = fg_roi(img, ds)
                x_t = torch.from_numpy(img[None, None]).to(device)
                lesions = extract_lesion_meta_for_volume(img, mask, ds, vox_mm3) if (cat != "normal" and mask.any()) else []

                spectre_encoder.clear_cache()
                amaps_this: dict[str, np.ndarray] = {}
                for mname, model in models.items():
                    if mname == "manytasks3d" and device.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pred = model(x_t)
                    else:
                        pred = model(x_t)
                    am = pred.anomaly_map
                    if am.ndim == 4:
                        am = am[:, None]
                    if am.shape[-3:] != img.shape:
                        am = F.interpolate(am.float(), size=img.shape, mode="trilinear", align_corners=False)
                    amap = am[0, 0].float().cpu().numpy()
                    amaps_this[mname] = amap
                    evaluators[mname].add(amap, mask, cat)
                    fg_vals = amap[roi] if roi.any() else amap.ravel()
                    s_fg = float(fg_vals.max())
                    s_raw = float(pred.pred_score.item())
                    scan_records[mname].append({"cat": cat, "file": ip.name, "label": int(cat != "normal"), "fg": s_fg, "raw": s_raw})
                    if cat == "normal":
                        norm_fg_max[mname].append(s_fg)
                        froc_evs[mname].add(amap, np.zeros_like(mask, dtype=bool), roi)
                        norm_fp_peaks[mname].extend(froc_evs[mname]._scans[-1].fp_scores)
                        prev_top = qual_norm_top.get(mname)
                        if prev_top is None or s_fg > prev_top[0]:
                            am_roi = np.where(roi, amap, -np.inf)
                            z_pk = int(np.unravel_index(int(np.argmax(am_roi)), amap.shape)[2])
                            qual_norm_top[mname] = (s_fg, ip.name, img[:, :, z_pk].copy(), amap[:, :, z_pk].copy())
                    else:
                        for les in lesions:
                            sub_am = amap[les["sl_pad"]][les["sub_lbl"]]
                            raw_lesion_scores[mname].append({
                                "cohort": ds,
                                "file": ip.name,
                                "voxels": les["voxels"],
                                "ml": les["ml"],
                                "contrast_es": les["contrast_es"],
                                "lesion_max": float(sub_am.max()),
                                "lesion_mean": float(sub_am.mean()),
                            })
                if cat != "normal" and lesions and qual_abn_target is None and idx_v > len(test_items) // 2:
                    biggest = max(lesions, key=lambda l: l["voxels"])
                    if biggest["voxels"] >= (40 if ds == "lidc" else 200):
                        z_pk = int(np.argmax(mask.sum(axis=(0, 1))))
                        qual_abn_target = {"file": ip.name, "cat": cat, "z": z_pk, "voxels": biggest["voxels"]}
                        qualitative_arrays[f"{ds}_abn_img"] = img[:, :, z_pk].astype(np.float32)
                        qualitative_arrays[f"{ds}_abn_mask"] = mask[:, :, z_pk].astype(np.uint8)
                        for mname, amap in amaps_this.items():
                            qualitative_arrays[f"{ds}_abn_{mname}"] = amap[:, :, z_pk].astype(np.float32)

        prevalence_cal_summary[ds] = {}
        qualitative_meta[ds] = {"abn_case": qual_abn_target}
        top_normal_fps[ds] = {}
        n_norm = len(norm_fg_max[next(iter(models))])
        for mname in models:
            n_max_arr = np.sort(np.asarray(norm_fg_max[mname], dtype=np.float64))
            thr_90spec = float(np.quantile(n_max_arr, 0.90)) if len(n_max_arr) else 0.0
            peaks_sorted = np.sort(np.asarray(norm_fp_peaks[mname], dtype=np.float64))[::-1]
            thr_1fp = float(peaks_sorted[min(n_norm - 1, len(peaks_sorted) - 1)]) if len(peaks_sorted) else thr_90spec
            if mname in qual_norm_top:
                s_pk, fn_pk, im_sl, am_sl = qual_norm_top[mname]
                top_normal_fps[ds][mname] = {"file": fn_pk, "fg_score": s_pk, "thr_90spec": thr_90spec}
                qualitative_arrays[f"{ds}_topnorm_{mname}_img"] = im_sl.astype(np.float32)
                qualitative_arrays[f"{ds}_topnorm_{mname}_map"] = am_sl.astype(np.float32)
            for rec in raw_lesion_scores[mname]:
                rec["norm_pct"] = float(np.searchsorted(n_max_arr, rec["lesion_max"], side="right") / max(len(n_max_arr), 1))
                rec["hit_90spec"] = int(rec["lesion_max"] >= thr_90spec)
                rec["hit_1fp"] = int(rec["lesion_max"] >= thr_1fp)
                all_lesions_by_model[mname].append(rec)

            m_vox = evaluators[mname].compute()
            vap_cal_002 = compute_prevalence_calibrated_ap(evaluators[mname]._pos_by_cat, evaluators[mname]._neg_by_cat, pi0=0.002)
            vap_cal_010 = compute_prevalence_calibrated_ap(evaluators[mname]._pos_by_cat, evaluators[mname]._neg_by_cat, pi0=0.01)
            y_all = np.array([r["label"] for r in scan_records[mname]], dtype=int)
            s_fg_all = np.array([r["fg"] for r in scan_records[mname]], dtype=np.float64)
            s_raw_all = np.array([r["raw"] for r in scan_records[mname]], dtype=np.float64)
            prevalence_cal_summary[ds][mname] = {
                "auroc_fg": float(roc_auc_score(y_all, s_fg_all)),
                "auroc_raw": float(roc_auc_score(y_all, s_raw_all)),
                "vap_exact": float(m_vox["voxel_ap_pooled"]),
                "vap_cal_pi002": vap_cal_002,
                "vap_cal_pi010": vap_cal_010,
                "n_lesions": len(raw_lesion_scores[mname]),
                "lesion_hit_rate_90spec": float(np.mean([r["hit_90spec"] for r in raw_lesion_scores[mname]])) if raw_lesion_scores[mname] else float("nan"),
                "lesion_hit_rate_1fp": float(np.mean([r["hit_1fp"] for r in raw_lesion_scores[mname]])) if raw_lesion_scores[mname] else float("nan"),
            }
        del models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    lesion_models_out = {}
    for mname, rows in all_lesions_by_model.items():
        valid = [r for r in rows if np.isfinite(r["contrast_es"]) and r["voxels"] > 0 and r["ml"] > 0]
        if len(valid) < 10:
            continue
        cohorts = np.array([r["cohort"] for r in valid])
        log_vox = np.log10(np.array([r["voxels"] for r in valid], dtype=np.float64))
        log_ml = np.log10(np.array([r["ml"] for r in valid], dtype=np.float64))
        es = np.array([r["contrast_es"] for r in valid], dtype=np.float64)
        log_es = np.log1p(np.clip(es, 0.0, 10.0))
        y_pct = np.array([r["norm_pct"] for r in valid], dtype=np.float64)
        y_h90 = np.array([r["hit_90spec"] for r in valid], dtype=int)

        z_lvox = (log_vox - log_vox.mean()) / max(float(log_vox.std()), 1e-12)
        z_lml = (log_ml - log_ml.mean()) / max(float(log_ml.std()), 1e-12)
        z_es = (log_es - log_es.mean()) / max(float(log_es.std()), 1e-12)
        lmm_vox = fit_random_intercept_lmm(y_pct, np.column_stack([np.ones(len(valid)), z_lvox, z_es]), cohorts)
        lmm_ml = fit_random_intercept_lmm(y_pct, np.column_stack([np.ones(len(valid)), z_lml, z_es]), cohorts)

        uniq_c = sorted(set(cohorts))
        c_dummies = np.column_stack([(cohorts == c).astype(np.float64) for c in uniq_c[1:]]) if len(uniq_c) > 1 else np.empty((len(valid), 0))
        x_log = np.column_stack([z_lvox, z_es, c_dummies])
        lr_90 = LogisticRegression(C=100.0, max_iter=500).fit(x_log, y_h90) if len(set(y_h90)) > 1 else None

        per_cohort = {}
        for c in uniq_c:
            sel = cohorts == c
            lv_c, es_c, yp_c = log_vox[sel], es[sel], y_pct[sel]
            r_v, p_v = spearmanr(lv_c, yp_c)
            r_e, p_e = spearmanr(es_c, yp_c)
            pr_v, pp_v = partial_spearman(lv_c, yp_c, es_c)
            pr_e, pp_e = partial_spearman(es_c, yp_c, lv_c)
            per_cohort[c] = {
                "n": int(sel.sum()),
                "rho_vol": float(r_v),
                "p_vol": float(p_v),
                "rho_es": float(r_e),
                "p_es": float(p_e),
                "partial_rho_vol_given_es": pr_v,
                "partial_p_vol": pp_v,
                "partial_rho_es_given_vol": pr_e,
                "partial_p_es": pp_e,
            }

        lesion_models_out[mname] = {
            "n_lesions_total": len(valid),
            "lmm_norm_pct_vs_logvox_loges": lmm_vox,
            "lmm_norm_pct_vs_logml_loges": lmm_ml,
            "logit_hit90spec_or_per_sd": (
                {
                    "or_log10_voxels": float(math.exp(lr_90.coef_[0, 0])),
                    "or_log1p_contrast_es": float(math.exp(lr_90.coef_[0, 1])),
                }
                if lr_90 is not None
                else {}
            ),
            "per_cohort_spearman": per_cohort,
        }

    out_json = {
        "elapsed_s": round(time.time() - t_start, 1),
        "prevalence_calibrated_summary": prevalence_cal_summary,
        "lesion_mixed_models": lesion_models_out,
        "qualitative_meta": qualitative_meta,
        "top_normal_fps": top_normal_fps,
    }
    (a.out_dir / "tier_b_lesion_results.json").write_text(json.dumps(out_json, indent=2))
    np.savez_compressed(a.out_dir / "qualitative_fixed_fpr_slices.npz", **qualitative_arrays)
    print(f"DONE lesion_analysis in {time.time() - t_start:.1f}s -> {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
