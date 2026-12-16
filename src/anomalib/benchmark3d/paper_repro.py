# Copyright (C) 2026 OpenMOOD Contributors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end statistical evaluation, LaTeX/CSV/Markdown table generation, and figures for OpenMOOD."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import friedmanchisquare, norm, rankdata, studentized_range, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

CLIN6 = ["bhsd", "lidc", "autopet", "picai", "pants", "ctrate"]
CLIN5 = ["bhsd", "lidc", "autopet", "picai", "pants"]
ABV_SH4 = ["bhsd", "lidc", "autopet", "ctrate"]
MOOD2 = ["mood", "abd"]
ALL8 = MOOD2 + CLIN6

CORE_DS_CANON = {
    "mood_brain": "mood",
    "mood": "mood",
    "mood_abdom": "abd",
    "abd": "abd",
    "bhsd": "bhsd",
    "lidc": "lidc",
    "autopet": "autopet",
    "picai_v3": "picai",
    "picai": "picai",
    "pants": "pants",
    "ctrate_hemi_intact": "ctrate",
    "ctrate": "ctrate",
}

METHOD_META: dict[str, tuple[str, str]] = {
    "manytasks3d": ("ManyTasks3D", "synth"),
    "manytasks3d_1fold_matched": ("ManyTasks3D (1-fold 20ep)", "synth"),
    "manytasks3d_1fold_conv": ("ManyTasks3D (1-fold conv.)", "synth"),
    "sadm3d": ("SADM3D", "synth"),
    "sadm3d_scratch": ("SADM3D (scratch)", "synth"),
    "draem3d": ("DRAEM3D", "synth"),
    "draem3d_scratch": ("DRAEM3D (scratch)", "synth"),
    "dsr3d": ("DSR3D", "synth"),
    "dsr3d_scratch": ("DSR3D (scratch)", "synth"),
    "selfsupad_cutpaste": ("SelfSupAD-CutPaste", "synth"),
    "selfsupad_fpi": ("SelfSupAD-FPI", "synth"),
    "selfsupad_pii": ("SelfSupAD-PII", "synth"),
    "selfsupad_nsa": ("SelfSupAD-NSA", "synth"),
    "stfpm3d": ("STFPM3D", "distill"),
    "reverse_distillation3d": ("RevDistill3D", "distill"),
    "efficientad3d": ("EfficientAD3D", "distill"),
    "uninet3d": ("UniNet3D", "distill"),
    "patchcore3d": ("PatchCore3D", "mem"),
    "padim3d": ("PaDiM3D", "mem"),
    "dfm3d": ("DFM3D", "mem"),
    "dfkde3d": ("DFKDE3D", "mem"),
    "cflow3d": ("CFlow3D", "flow"),
    "fastflow3d": ("FastFlow3D", "flow"),
    "csflow3d": ("CS-Flow3D", "flow"),
    "reconae_ae": ("ReconAE-AE", "recon"),
    "reconae_vae": ("ReconAE-VAE", "recon"),
    "reconae_constrained": ("ReconAE-Constrained", "recon"),
    "reconae_memae": ("ReconAE-MemAE", "recon"),
    "reconae_dae": ("ReconAE-DAE", "recon"),
    "reconae_cevae": ("ReconAE-ceVAE", "recon"),
    "ganomaly3d": ("GANomaly3D", "recon"),
    "ganomaly3d_scratch": ("GANomaly3D (scratch)", "recon"),
    "cddpm3d": ("cDDPM3D (64^3)", "recon"),
    "cddpm3d_128": ("cDDPM3D (128^3)", "recon"),
    "cfa3d": ("CFA3D", "feat"),
    "fre3d": ("FRE3D", "feat"),
    "supersimplenet3d": ("SuperSimpleNet3D", "feat"),
    "atlas_zscore3d": ("AtlasZScore3D", "baseline"),
    "slice_dinov2_patchcore": ("SliceDINOv2PatchCore", "baseline"),
    "slice_dinov2_triplanar": ("SliceDINOv2Triplanar", "baseline"),
    "latent_rflow3d_ct": ("LatentRFlow3DCT", "plugin"),
    "latent_rflow3d_mr": ("LatentRFlow3DMR", "plugin"),
    "daps_uad": ("DAPSUAD", "plugin"),
}

FAM_LABEL = {
    "synth": ("Synthetic / Self-Sup", "Synth"),
    "distill": ("Knowledge Distillation", "Distill"),
    "mem": ("Memory / Statistical", "Mem"),
    "flow": ("Normalizing Flows", "Flow"),
    "recon": ("Recon / Generative", "Recon"),
    "feat": ("Feature Adapt. / Disc.", "Feat"),
    "baseline": ("Diagnostic Baselines", "Base"),
    "plugin": ("Diffusion-Prior Plugins", "Plugin"),
}

ENC_LABEL = {
    "spectre": ("SPECTRE", "SP"),
    "primus": ("Primus", "PR"),
    "resencl": ("ResEnc-L", "RE"),
    "own": ("Own", "Own"),
}

FAM_COLORS = {
    "synth": "#D95F02",
    "distill": "#1F78B4",
    "mem": "#1B9E77",
    "flow": "#7570B3",
    "recon": "#E6AB02",
    "feat": "#0EA5E9",
    "baseline": "#475569",
    "plugin": "#BE185D",
}

PODIUM_COLORS = [
    ("#E69F00", "1st place"),
    ("#009E73", "2nd\u20133rd"),
    ("#0284C7", "4th\u20135th"),
    ("#64748B", "6th\u201310th"),
    ("#E2E8F0", ">10th"),
]

DS_LABELS = {
    "mood": "MOOD Brain\n(Synth. MRI)",
    "abd": "MOOD Abdomen\n(Synth.+Real CT)",
    "bhsd": "BHSD\n(Head CT)",
    "lidc": "LIDC\n(Lung CT)",
    "ctrate": "CT-RATE\n(Thorax CT)",
    "autopet": "autoPET\n(Body CT)",
    "picai": "PI-CAI\n(Prostate MRI)",
    "pants": "PanTS\n(Pancreas CT)",
}

FULLRES_METHODS = {
    "ManyTasks3D",
    "SADM3D",
    "DRAEM3D",
    "DSR3D",
    "SelfSupAD-NSA",
    "SelfSupAD-CutPaste",
    "SelfSupAD-FPI",
    "SelfSupAD-PII",
    "ReconAE-AE",
    "ReconAE-VAE",
    "ReconAE-Constrained",
    "ReconAE-MemAE",
    "ReconAE-DAE",
    "ReconAE-ceVAE",
    "GANomaly3D",
    "cDDPM3D",
}


def find_default_reference_dir() -> Path | None:
    """Locate bundled ``paper/reference_stats`` directory."""
    candidates = [
        Path.cwd() / "paper/reference_stats",
        Path(__file__).resolve().parents[3] / "paper/reference_stats",
    ]
    for p in candidates:
        if (p / "verified_stats.json").is_file():
            return p
    return None


def base_method_name(r: dict[str, Any]) -> str:
    return (
        str(r.get("display_method", r.get("method", "")))
        .replace(" (scratch)", "")
        .replace(" (64^3)", "")
        .replace(" (128^3)", "")
    )


def _method_enc_key(r: dict[str, Any], tex: bool = False) -> str:
    m = str(r.get("display_method", r.get("method", "")))
    if tex:
        m_fmt = m.replace("64^3", "$64^3$").replace("128^3", "$128^3$")
        if m == "ManyTasks3D":
            m_fmt = "ManyTasks3D (5-fold)"
        elif m in ("AtlasZScore3D", "SliceDINOv2PatchCore", "SliceDINOv2Triplanar"):
            m_fmt = f"\\texttt{{{m}}}"
    else:
        m_fmt = "ManyTasks3D (5-fold)" if m == "ManyTasks3D" else m
    return f"{m_fmt} ({r.get('encoder_label', 'Own')})"


def t1_fg(r: dict[str, Any], ds: str) -> float | None:
    if ds == "mood":
        return r.get("t1_auroc", {}).get("mood")
    if ds == "abd":
        return r.get("abd", {}).get("t1_fg")
    return r.get("t1_fg", {}).get(ds)


def t2_ap(r: dict[str, Any], ds: str) -> float | None:
    if ds == "mood":
        return r.get("t2_vap_macro", {}).get("mood")
    if ds == "abd":
        return r.get("abd", {}).get("map_syn")
    return r.get("t2_vap_pooled", {}).get(ds)


def get_fixed30(all74: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Select the 30 canonical fixed-encoder methods (SPECTRE for encoder methods, native for standalone)."""
    core = [r for r in all74 if r.get("is_core71") and all(t1_fg(r, d) is not None for d in ALL8)]
    if not core:
        core = [r for r in all74 if r.get("is_core71")]
    by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in core:
        by_m[base_method_name(r)].append(r)
    fixed30: list[tuple[str, dict[str, Any]]] = []
    for m, rs in sorted(by_m.items()):
        sp = [r for r in rs if r.get("encoder") == "spectre"]
        own = [
            r
            for r in rs
            if r.get("encoder") == "own"
            and "scratch" not in str(r.get("display_method", ""))
            and "128^3" not in str(r.get("display_method", ""))
        ]
        fixed30.append((m, sp[0] if sp else (own[0] if own else rs[0])))
    return fixed30


def paired_delong(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict[str, float]:
    """Exact paired DeLong test between two sample-level score vectors."""
    y = np.asarray(y, dtype=int)
    s1 = np.asarray(s1, dtype=np.float64)
    s2 = np.asarray(s2, dtype=np.float64)
    pos, neg = (y == 1), (y == 0)
    m, n = int(pos.sum()), int(neg.sum())
    if m < 2 or n < 2:
        return {"auc1": float("nan"), "auc2": float("nan"), "diff": float("nan"), "se": float("nan"), "z": 0.0, "p": 1.0}

    def _v_comps(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sp, sn = s[pos], s[neg]
        sn_s, sp_s = np.sort(sn), np.sort(sp)
        v10 = (np.searchsorted(sn_s, sp, "left") + 0.5 * (np.searchsorted(sn_s, sp, "right") - np.searchsorted(sn_s, sp, "left"))) / n
        v01 = (m - np.searchsorted(sp_s, sn, "right") + 0.5 * (np.searchsorted(sp_s, sn, "right") - np.searchsorted(sp_s, sn, "left"))) / m
        return v10, v01

    v10_1, v01_1 = _v_comps(s1)
    v10_2, v01_2 = _v_comps(s2)
    a1, a2 = float(v10_1.mean()), float(v10_2.mean())
    d10, d01 = v10_1 - v10_2, v01_1 - v01_2
    var = float(np.var(d10, ddof=1) / m + np.var(d01, ddof=1) / n)
    se = float(math.sqrt(max(var, 1e-18)))
    z = (a1 - a2) / se
    p = float(2.0 * norm.sf(abs(z)))
    return {"auc1": a1, "auc2": a2, "diff": a1 - a2, "se": se, "z": z, "p": p}


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down multiple-testing correction."""
    if not pvals:
        return []
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return [float(x) for x in adj]


def friedman_and_nemenyi(mat: np.ndarray) -> dict[str, float]:
    """Compute Friedman chi2/p and exact Nemenyi critical difference for a (k_methods, N_datasets) score matrix."""
    k, n_ds = mat.shape
    if k < 3 or n_ds < 2:
        return {"k": float(k), "n": float(n_ds), "chi2": float("nan"), "p": float("nan"), "cd": float("nan")}
    stat, pval = friedmanchisquare(*[mat[i] for i in range(k)])
    q_alpha = float(studentized_range.isf(0.05, k, np.inf) / math.sqrt(2.0))
    cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_ds))
    return {"k": float(k), "n": float(n_ds), "chi2": float(stat), "p": float(pval), "cd": float(cd)}


def _batch_auroc(mat: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray) -> np.ndarray:
    pos_s = mat[:, pos_idx]
    neg_s = mat[:, neg_idx]
    diff = pos_s[:, :, None] - neg_s[:, None, :]
    return ((diff > 0).sum(axis=(1, 2)) + 0.5 * (diff == 0).sum(axis=(1, 2))) / float(len(pos_idx) * len(neg_idx))


def bootstrap_ranks_and_ci(
    scores_by_ds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    methods: list[str],
    ds_list: list[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Patient/scan-stratified bootstrap AUROC, mean rank 95% CIs, and P(top5)."""
    valid_ds = [d for d in ds_list if d in scores_by_ds and all(m in scores_by_ds[d] for m in methods)]
    if not valid_ds or len(methods) < 2:
        return []
    rng = np.random.default_rng(seed)
    k, n_d = len(methods), len(valid_ds)
    boot_au = np.empty((n_boot, k, n_d), dtype=np.float64)
    obs_au = np.empty((k, n_d), dtype=np.float64)

    for j, ds in enumerate(valid_ds):
        y0 = scores_by_ds[ds][methods[0]][0]
        pos = np.where(y0 == 1)[0]
        neg = np.where(y0 == 0)[0]
        mat = np.stack([scores_by_ds[ds][m][1] for m in methods], axis=0)
        obs_au[:, j] = _batch_auroc(mat, pos, neg)
        for b in range(n_boot):
            bp = rng.choice(pos, size=len(pos), replace=True)
            bn = rng.choice(neg, size=len(neg), replace=True)
            boot_au[b, :, j] = _batch_auroc(mat, bp, bn)

    obs_rks = np.array([rankdata(-obs_au[:, j], method="average") for j in range(n_d)]).T
    obs_mean_rk = obs_rks.mean(axis=1)
    obs_mean_fg = obs_au.mean(axis=1)

    boot_mean_fg = boot_au.mean(axis=2)
    boot_mean_rk = np.empty((n_boot, k), dtype=np.float64)
    for b in range(n_boot):
        rks_b = np.array([rankdata(-boot_au[b, :, j], method="average") for j in range(n_d)]).T
        boot_mean_rk[b] = rks_b.mean(axis=1)
    rank_of_mean = np.array([rankdata(boot_mean_rk[b], method="min") for b in range(n_boot)])

    out = []
    for i, m in enumerate(methods):
        out.append({
            "method": m,
            "obs_mean_fg": float(obs_mean_fg[i]),
            "obs_mean_rk": float(obs_mean_rk[i]),
            "ci_fg": [float(np.percentile(boot_mean_fg[:, i], 2.5)), float(np.percentile(boot_mean_fg[:, i], 97.5))],
            "ci_rk": [float(np.percentile(boot_mean_rk[:, i], 2.5)), float(np.percentile(boot_mean_rk[:, i], 97.5))],
            "p_top5": float((rank_of_mean[:, i] <= 5).mean()),
        })
    out.sort(key=lambda r: (r["obs_mean_rk"], -r["obs_mean_fg"]))
    return out


def _clean_record(
    method: str,
    encoder: str,
    per_ds: dict[str, dict[str, Any]],
    train_times: list[float],
    peak_gbs: list[float],
) -> dict[str, Any]:
    """Assemble one config entry matching ``verified_stats['all74']`` schema."""
    disp, fam = METHOD_META.get(method, (method, "plugin"))
    enc_label, enc_short = ENC_LABEL.get(encoder, (encoder, encoder))
    fam_full, fam_short = FAM_LABEL.get(fam, ("Other", "Other"))
    t1_auroc = {d: per_ds[d].get("sample_auroc") for d in per_ds}
    t1_fg_map = {d: per_ds[d].get("sample_auroc_fg", per_ds[d].get("sample_auroc")) for d in per_ds}
    t1_ap_fg = {d: per_ds[d].get("sample_ap_fg", per_ds[d].get("sample_ap")) for d in per_ds}
    t2_vap = {d: per_ds[d].get("voxel_ap_pooled") for d in per_ds}
    t2_map = {d: per_ds[d].get("voxel_ap") for d in per_ds}
    t2_dice = {d: per_ds[d].get("max_dice") for d in per_ds}
    t2_f1 = {d: per_ds[d].get("mood_object_f1") for d in per_ds}

    clin_fg = [float(t1_fg_map[d]) for d in CLIN6 if t1_fg_map.get(d) is not None]
    clin_raw = [float(t1_auroc[d]) for d in CLIN6 if t1_auroc.get(d) is not None]
    clin_ap = [float(t1_ap_fg[d]) for d in CLIN6 if t1_ap_fg.get(d) is not None]
    clin_vap = [float(t2_vap[d]) for d in CLIN6 if t2_vap.get(d) is not None]
    clin_dice = [float(t2_dice[d]) for d in CLIN6 if t2_dice.get(d) is not None]

    abd_d = per_ds.get("abd")
    abd_obj: dict[str, Any] = {}
    if abd_d is not None:
        abd_obj = {
            "t1_fg": abd_d.get("sample_auroc_fg", abd_d.get("sample_auroc")),
            "t1_raw": abd_d.get("sample_auroc"),
            "map_syn": abd_d.get("mood_abdom_synth_map", abd_d.get("voxel_ap")),
            "pap_med": abd_d.get("mood_abdom_med_vap"),
            "groups": {
                "synthetic": abd_d.get("mood_abdom_synth7_auroc_fg"),
                "mood5": abd_d.get("mood_abdom_mood5_auroc_fg"),
                "medical": abd_d.get("mood_abdom_med_auroc_fg"),
            },
        }

    is_core = (
        method not in ("atlas_zscore3d", "slice_dinov2_patchcore", "slice_dinov2_triplanar", "manytasks3d_1fold_matched", "manytasks3d_1fold_conv")
        and not method.startswith("manytasks3d_fold")
        and fam != "plugin"
    )

    return {
        "id": f"{method}|{encoder}",
        "method": method,
        "display_method": disp,
        "encoder": encoder,
        "encoder_label": enc_label,
        "encoder_short": enc_short,
        "family": fam,
        "family_label": fam_full,
        "family_short": fam_short,
        "is_core71": is_core,
        "t1_auroc": t1_auroc,
        "t1_fg": t1_fg_map,
        "t1_ap_fg": t1_ap_fg,
        "t2_vap_pooled": t2_vap,
        "t2_vap_macro": t2_map,
        "t2_max_dice": t2_dice,
        "t2_mood_f1": t2_f1,
        "abd": abd_obj,
        "clin_mean_t1": float(np.mean(clin_raw)) if clin_raw else None,
        "clin_mean_fg": float(np.mean(clin_fg)) if clin_fg else None,
        "clin_mean_ap_fg": float(np.mean(clin_ap)) if clin_ap else None,
        "clin_mean_vap_pooled": float(np.mean(clin_vap)) if clin_vap else None,
        "clin_mean_dice": float(np.mean(clin_dice)) if clin_dice else None,
        "n_clin": len(clin_fg),
        "n_all8": sum(1 for d in ALL8 if d in per_ds),
        "median_train_s": float(np.median(train_times)) if train_times else 0.0,
        "max_gpu_gb": float(max(peak_gbs)) if peak_gbs else 0.0,
    }


def _collect_runs_tree(runs_dir: Path, include_smoke: bool = False) -> list[dict[str, Any]]:
    """Scan ``runs_dir`` for all ``metrics.json`` files and attach metadata + optional ``scores.json`` paths."""
    records: list[dict[str, Any]] = []
    for mf in sorted(runs_dir.rglob("metrics.json")):
        parts = mf.parts
        if not include_smoke and "smoke" in parts:
            continue
        if "_scale_cache" in parts:
            continue
        try:
            d = json.loads(mf.read_text())
        except json.JSONDecodeError:
            continue
        # Detect dataset + variant from path relative to runs_dir
        rel = mf.relative_to(runs_dir)
        rparts = rel.parts
        if rparts[0] in ("runs", "smoke"):
            raw_ds = "mood_brain"
            variant = rparts[1]
        elif len(rparts) >= 4 and rparts[1] in ("runs", "smoke"):
            raw_ds = rparts[0]
            variant = rparts[2]
        else:
            raw_ds = rparts[0]
            variant = rparts[1] if len(rparts) > 2 else "default"

        method = str(d.get("method", mf.parent.name))
        if ":" in method:
            # Map plugin class spec back to canonical short name if matched
            for k, sp in (
                ("LatentRFlow3DCT", "latent_rflow3d_ct"),
                ("LatentRFlow3DMR", "latent_rflow3d_mr"),
                ("DAPSUAD", "daps_uad"),
            ):
                if k in method:
                    method = sp
                    break
        encoder = str(d.get("encoder", "own"))
        seed = int(d.get("seed", 0) or 0)
        res = tuple(d.get("resolution", [d.get("size", 128)] * 3))
        sp = mf.parent / "scores.json"
        records.append({
            "raw_ds": raw_ds,
            "canon_ds": CORE_DS_CANON.get(raw_ds, raw_ds),
            "variant": variant,
            "method": method,
            "encoder": encoder,
            "seed": seed,
            "res": res,
            "metrics": d,
            "scores_path": sp if sp.is_file() else None,
        })
    return records


def build_from_runs_dir(
    runs_dir: Path,
    n_boot: int = 2000,
    seed: int = 42,
    include_smoke: bool = False,
) -> dict[str, Any]:
    """Aggregate fresh benchmark runs from ``runs_dir`` into structured OpenMOOD results."""
    raw_recs = _collect_runs_tree(runs_dir, include_smoke=include_smoke)
    if not raw_recs:
        msg = f"No metrics.json files found under {runs_dir}"
        raise FileNotFoundError(msg)

    # Filter seed=0 core dataset runs; prefer 128^3 when present, else most common resolution
    def _variant_priority(r: dict[str, Any]) -> tuple[int, int]:
        v = r["variant"]
        bad = any(tok in v for tok in ("_orizyx", "_ov32", "_sw", "_budget4x", "_randinit", "_cfconcat"))
        cal = "_calscale" in v
        return (0 if not bad else 1, 0 if cal else 1)

    res_counts: dict[tuple[int, ...], int] = defaultdict(int)
    for r in raw_recs:
        if r["seed"] == 0 and r["raw_ds"] in CORE_DS_CANON:
            res_counts[r["res"]] += 1
    if (128, 128, 128) in res_counts or not res_counts:
        target_res: tuple[int, ...] = (128, 128, 128)
    else:
        target_res = max(res_counts, key=lambda k: res_counts[k])

    core_best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in raw_recs:
        if r["seed"] != 0 or r["res"] != target_res:
            continue
        if r["raw_ds"] not in CORE_DS_CANON:
            continue
        key = (r["canon_ds"], r["method"], r["encoder"])
        if key not in core_best or _variant_priority(r) < _variant_priority(core_best[key]):
            core_best[key] = r

    # Group by (method, encoder)
    by_cfg: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    scores_by_ds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    times_by_cfg: dict[tuple[str, str], list[float]] = defaultdict(list)
    gbs_by_cfg: dict[tuple[str, str], list[float]] = defaultdict(list)

    for (ds, m, enc), r in core_best.items():
        if m.startswith("manytasks3d_fold"):
            continue
        by_cfg[(m, enc)][ds] = r["metrics"]
        times_by_cfg[(m, enc)].append(float(r["metrics"].get("train_s", 0.0)))
        gbs_by_cfg[(m, enc)].append(float(r["metrics"].get("peak_gpu_gb", 0.0)))
        if r["scores_path"] is not None:
            try:
                sd = json.loads(r["scores_path"].read_text())
                y = np.asarray(sd["labels"], dtype=int)
                s_fg = np.asarray(sd.get("scores_fg", sd["scores"]), dtype=np.float64)
                scores_by_ds[ds][f"{m}|{enc}"] = (y, s_fg)
            except Exception:
                pass

    all74 = [
        _clean_record(m, enc, per_ds, times_by_cfg[(m, enc)], gbs_by_cfg[(m, enc)])
        for (m, enc), per_ds in sorted(by_cfg.items())
    ]

    # ManyTasks 1-fold converged summary from fold0..4
    mt_folds = defaultdict(list)
    for (ds, m, _), r in core_best.items():
        if m.startswith("manytasks3d_fold"):
            mt_folds[ds].append(r["metrics"])
    manytasks_compute: list[list[str]] = []
    if mt_folds:
        for ds in ALL8:
            if ds not in mt_folds:
                continue
            fs = mt_folds[ds]
            fg_vals = [float(x.get("sample_auroc_fg", x.get("sample_auroc", 0.0))) for x in fs]
            vp_vals = [float(x.get("voxel_ap_pooled", 0.0)) for x in fs]
            ens = by_cfg.get(("manytasks3d", "own"), {}).get(ds, {})
            manytasks_compute.append([
                ds,
                f"{ens.get('sample_auroc_fg', float('nan')):.4f}" if ens else "--",
                f"{ens.get('train_s', '--')}",
                f"{np.mean(fg_vals):.4f} +/- {np.std(fg_vals, ddof=1) if len(fg_vals) > 1 else 0.0:.4f} ({np.median(fg_vals):.4f})",
                f"{np.mean(vp_vals):.4f} ({np.median(vp_vals):.4f})",
                f"{int(round(np.mean([float(x.get('train_s', 0)) for x in fs]))):,}",
                "--",
            ])

    # Multi-seed grouping
    ms_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in raw_recs:
        if r["res"] == (128, 128, 128) and r["raw_ds"] in CORE_DS_CANON:
            ms_groups[(r["raw_ds"], r["method"], r["encoder"])].append(r)
    multiseed_rows = []
    for (ds, m, enc), rs in sorted(ms_groups.items()):
        seeds_u = sorted({r["seed"] for r in rs})
        if len(seeds_u) < 2:
            continue
        # keep one run per seed
        per_s = {}
        for r in sorted(rs, key=lambda x: _variant_priority(x)):
            per_s.setdefault(r["seed"], r["metrics"])
        ms_list = [per_s[s] for s in sorted(per_s)]
        au_raw = [float(x["sample_auroc"]) for x in ms_list]
        au_fg = [float(x.get("sample_auroc_fg", x["sample_auroc"])) for x in ms_list]
        au_z = [float(x.get("sample_auroc_fg_zcal", x["sample_auroc"])) for x in ms_list]
        vap = [float(x.get("voxel_ap" if ds == "mood_brain" else "voxel_ap_pooled", 0.0)) for x in ms_list]
        multiseed_rows.append({
            "dataset": ds,
            "method_label": f"{METHOD_META.get(m, (m, ''))[0]} ({ENC_LABEL.get(enc, (enc, enc))[0]})",
            "seeds": f"{len(ms_list)} {list(sorted(per_s))}",
            "raw_mean": float(np.mean(au_raw)), "raw_sd": float(np.std(au_raw, ddof=1)),
            "fg_mean": float(np.mean(au_fg)), "fg_sd": float(np.std(au_fg, ddof=1)),
            "zcal_mean": float(np.mean(au_z)), "zcal_sd": float(np.std(au_z, ddof=1)),
            "loc_mean": float(np.mean(vap)), "loc_sd": float(np.std(vap, ddof=1)),
        })

    # Bilateral CT-RATE
    bilateral_rows = [
        r["metrics"] | {"dataset": r["raw_ds"], "variant": r["variant"]}
        for r in raw_recs
        if r["raw_ds"] == "ctrate_hemi_bilateral" and r["seed"] == 0
    ]

    # Plugins
    plugins_data = {"latent_rflow3d": [], "daps_uad": []}
    for r in raw_recs:
        if r["method"] in ("latent_rflow3d_ct", "latent_rflow3d_mr", "daps_uad") and r["seed"] == 0:
            mm = r["metrics"]
            key = "daps_uad" if r["method"] == "daps_uad" else "latent_rflow3d"
            plugins_data[key].append({
                "dataset": r["raw_ds"],
                "variant": r["method"],
                "raw_au": f"{mm.get('sample_auroc', float('nan')):.4f}",
                "fg_au": f"{mm.get('sample_auroc_fg', float('nan')):.4f}",
                "smooth_fg": f"{mm.get('sample_auroc_fg_smooth', float('nan')):.4f}",
                "zcal_fg": f"{mm.get('sample_auroc_fg_zcal', float('nan')):.4f}",
                "loc_ap": f"{mm.get('voxel_ap' if r['raw_ds'] == 'mood_brain' else 'voxel_ap_pooled', float('nan')):.4f}",
                "oracle_dice": f"{mm.get('max_dice', float('nan')):.4f}",
                "froc": f"{mm.get('froc_mean', float('nan')):.4f}",
                "vram_gb": f"{mm.get('peak_gpu_gb', 0.0):.1f}",
                "s_per_vol": f"{mm.get('ms_per_vol', 0.0) / 1000.0:.1f}",
                "train_h": f"{mm.get('train_s', 0.0) / 3600.0:.1f}",
            })

    # Fixed30 Friedman + Nemenyi + Patient Bootstrap + Top-10 Paired DeLong (when >=2 datasets available)
    fixed30 = get_fixed30(all74)
    present_all8 = [d for d in ALL8 if all(t1_fg(r, d) is not None for _, r in fixed30)]
    present_clin6 = [d for d in CLIN6 if all(t1_fg(r, d) is not None for _, r in fixed30)]

    t1_friedman_all8 = {}
    t2_friedman_all8 = {}
    boot_rows = []
    delong_top10: dict[str, Any] = {}
    if fixed30 and len(present_all8) >= 2:
        mat1 = np.array([[float(t1_fg(r, d)) for d in present_all8] for _, r in fixed30], dtype=np.float64)
        t1_friedman_all8 = friedman_and_nemenyi(mat1)
        if all(t2_ap(r, d) is not None for _, r in fixed30 for d in present_all8):
            mat2 = np.array([[float(t2_ap(r, d)) for d in present_all8] for _, r in fixed30], dtype=np.float64)
            t2_friedman_all8 = friedman_and_nemenyi(mat2)

        f30_ids = [r["id"] for _, r in fixed30]
        boot_raw = bootstrap_ranks_and_ci(scores_by_ds, f30_ids, present_all8, n_boot=n_boot, seed=seed)
        if boot_raw:
            id_to_m = {r["id"]: m for m, r in fixed30}
            id_to_enc = {r["id"]: r["encoder_short"] for _, r in fixed30}
            boot_clin = {
                x["method"]: x
                for x in bootstrap_ranks_and_ci(scores_by_ds, f30_ids, present_clin6, n_boot=n_boot, seed=seed)
            }
            for x in boot_raw:
                cid = x["method"]
                c_row = boot_clin.get(cid, {})
                boot_rows.append({
                    "method": id_to_m[cid],
                    "encoder_short": id_to_enc[cid],
                    "obs_mean_fg_8": x["obs_mean_fg"],
                    "pat_boot_fg8_ci": x["ci_fg"],
                    "obs_mean_rk_8": x["obs_mean_rk"],
                    "pat_boot_rk8_ci": x["ci_rk"],
                    "pat_p_top5_8": x["p_top5"],
                    "obs_mean_fg_6": c_row.get("obs_mean_fg", float("nan")),
                    "pat_boot_fg6_ci": c_row.get("ci_fg", [float("nan"), float("nan")]),
                    "obs_mean_rk_6": c_row.get("obs_mean_rk", float("nan")),
                    "pat_boot_rk6_ci": c_row.get("ci_rk", [float("nan"), float("nan")]),
                })

    # Top-10 clinical pairwise DeLong tests with Holm correction
    top10_ids = [
        r["id"]
        for r in sorted(
            [r for _, r in fixed30],
            key=lambda x: -float(x.get("clin_mean_fg") or -1.0),
        )[:10]
    ]
    for ds in present_clin6:
        ds_sc = scores_by_ds.get(ds, {})
        avail = [cid for cid in top10_ids if cid in ds_sc]
        if len(avail) < 2:
            continue
        pvals, pairs = [], []
        for i in range(len(avail)):
            for j in range(i + 1, len(avail)):
                y_i, s_i = ds_sc[avail[i]]
                _, s_j = ds_sc[avail[j]]
                dl = paired_delong(y_i, s_i, s_j)
                pvals.append(dl["p"])
                pairs.append((avail[i], avail[j], dl))
        padj = holm_adjust(pvals)
        delong_top10[ds] = {
            "n_pairs": len(pairs),
            "n_holm_sig_005": sum(1 for p in padj if p < 0.05),
        }

    return {
        "source": str(runs_dir),
        "mode": "runs_dir",
        "all74": all74,
        "present_all8": present_all8,
        "present_clin6": present_clin6,
        "friedman_t1_all8": t1_friedman_all8,
        "friedman_t2_all8": t2_friedman_all8,
        "bootstrap_rows": boot_rows,
        "delong_top10": delong_top10,
        "multiseed_table": multiseed_rows,
        "manytasks_compute": manytasks_compute,
        "bilateral_ctrate": bilateral_rows,
        "plugins": plugins_data,
        "baselines11": [
            r
            for r in raw_recs
            if r["method"] in ("atlas_zscore3d", "slice_dinov2_patchcore", "slice_dinov2_triplanar") and r["seed"] == 0
        ],
    }


def load_from_reference(ref_dir: Path) -> dict[str, Any]:
    """Load the archived MIDL 2027 reference statistics JSON bundle."""
    vs = json.loads((ref_dir / "verified_stats.json").read_text())
    j8 = json.loads((ref_dir / "joint8_bootstrap_stats.json").read_text())
    ta = json.loads((ref_dir / "tier_a_stats.json").read_text())
    t2 = json.loads((ref_dir / "tier2_review_stats.json").read_text())
    sup = json.loads((ref_dir / "paper_tables_supplement.json").read_text())
    les_p = ref_dir / "tier_b_lesion_results.json"
    tb_les = json.loads(les_p.read_text()) if les_p.is_file() else None
    return {
        "source": str(ref_dir),
        "mode": "reference",
        "vs": vs,
        "j8": j8,
        "ta": ta,
        "t2": t2,
        "sup": sup,
        "tb_les": tb_les,
        "all74": vs["all74"],
        "present_all8": ALL8,
        "present_clin6": CLIN6,
        "friedman_t1_all8": j8.get("friedman_t1_all8", {}),
        "friedman_t1_clin6": j8.get("friedman_t1_clin6", {}),
        "bootstrap_rows": j8.get("rows_all8", []),
        "multiseed_table": sup.get("multiseed_table", []),
        "manytasks_compute": sup.get("manytasks_compute", []),
        "bilateral_ctrate_table": sup.get("bilateral_ctrate_table", []),
        "plugins": sup.get("plugins", {}),
        "baselines11": sup.get("baselines11", []),
        "runtime_all": sup.get("runtime_all", []),
    }


def _fmt_num(val: float | None, best: float | None = None, dec: int = 3, suf: str = "", tex: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "--"
    s = f"{val:.{dec}f}"
    if tex and best is not None and abs(val - best) < 1e-9:
        return f"\\textbf{{{s}}}{suf}"
    return f"{s}{suf}"


def _write_table_bundle(
    tab_dir: Path,
    name: str,
    headers: list[str],
    plain_rows: list[list[str]],
    tex_rows: list[list[str]] | None = None,
    align: str | None = None,
) -> None:
    """Write ``<name>.csv``, ``<name>.md``, and ``<name>.tex`` cleanly."""
    tab_dir.mkdir(parents=True, exist_ok=True)
    with open(tab_dir / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(plain_rows)

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in plain_rows:
        md_lines.append("| " + " | ".join(str(x) for x in r) + " |")
    (tab_dir / f"{name}.md").write_text("\n".join(md_lines) + "\n")

    t_rows = tex_rows if tex_rows is not None else plain_rows
    col_spec = align or ("l" + "c" * (len(headers) - 1))
    tex_lines = [
        r"\resizebox{0.99\linewidth}{!}{%",
        r"\renewcommand{\arraystretch}{1.0}%",
        rf"\begin{{tabular}}{{@{{}}{col_spec}@{{}}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for r in t_rows:
        if len(r) == 1 and r[0] == "__MIDRULE__":
            tex_lines.append(r"\midrule")
        else:
            tex_lines.append(" & ".join(str(x) for x in r) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}}"])
    (tab_dir / f"{name}.tex").write_text("\n".join(tex_lines) + "\n")


def _generate_all_tables(bundle: dict[str, Any], tab_dir: Path) -> dict[str, Any]:
    """Generate all benchmark tables and return computed leaderboard summary stats."""
    all74 = bundle["all74"]
    sup = bundle.get("sup", {})
    ap_map = sup.get("clin_ap", {})
    f1_map = sup.get("mood_f1", {})
    ta = bundle.get("ta", {})
    j8 = bundle.get("j8", {})

    ds_all = bundle.get("present_all8") or [d for d in ALL8 if any(t1_fg(r, d) is not None for r in all74)]
    ds_clin = bundle.get("present_clin6") or [d for d in CLIN6 if any(t1_fg(r, d) is not None for r in all74)]

    core = [r for r in all74 if r.get("is_core71") and all(t1_fg(r, d) is not None for d in ds_all)]
    if not core:
        core = [r for r in all74 if r.get("is_core71")]
    if not core:
        core = list(all74)

    # ---- 1. Task 1 Leaderboard ----
    for r in core:
        vals8 = [float(t1_fg(r, d)) for d in ds_all if t1_fg(r, d) is not None]
        vals6 = [float(t1_fg(r, d)) for d in ds_clin if t1_fg(r, d) is not None]
        r["_fg_all8"] = float(np.mean(vals8)) if vals8 else float("nan")
        r["_fg_clin6"] = float(np.mean(vals6)) if vals6 else float("nan")
    core_t1 = sorted(core, key=lambda r: (-(r["_fg_all8"] if np.isfinite(r["_fg_all8"]) else -1.0), -(r["_fg_clin6"] if np.isfinite(r["_fg_clin6"]) else -1.0)))

    col_max_t1: dict[str, float] = {}
    for d in ALL8:
        vs_d = [float(t1_fg(r, d)) for r in core_t1 if t1_fg(r, d) is not None]
        if vs_d:
            col_max_t1[d] = max(vs_d)
    for key, fn in (
        ("all8", lambda r: r["_fg_all8"]),
        ("clin6", lambda r: r["_fg_clin6"]),
        ("raw6", lambda r: r.get("clin_mean_t1")),
        ("picai_ctr", lambda r: r.get("picai_strat_center")),
    ):
        vals_k = [float(fn(r)) for r in core_t1 if fn(r) is not None and np.isfinite(fn(r))]
        if vals_k:
            col_max_t1[key] = max(vals_k)

    t1_headers = [
        "#", "Method (Encoder)", "Fam.", "MOOD", "MOOD Abd.", "BHSD", "LIDC",
        "autoPET", "PI-CAI", "PI-CAI (Ctr, raw)", "PanTS", "CT-RATE",
        "All-8 FG", "Clin-6 FG", "Clin-6 Raw", "Clin. AP",
    ]
    t1_plain, t1_tex = [], []
    for rk, r in enumerate(core_t1, 1):
        k_plain = _method_enc_key(r, tex=False)
        k_tex = _method_enc_key(r, tex=True)
        ap_v = ap_map.get(k_tex) or ap_map.get(k_plain)
        if ap_v is None and r.get("clin_mean_ap_fg") is not None:
            ap_v = f"{r['clin_mean_ap_fg']:.4f}"
        ap_plain = (ap_v or "--").replace("\\textbf{", "").replace("}", "")
        ap_tex = ap_v or "--"
        ct_suf = "$^{\\ddagger}$" if r.get("ctrate_is_v3") else ""
        t1_plain.append([
            str(rk), k_plain, r["family_short"],
            _fmt_num(t1_fg(r, "mood")), _fmt_num(t1_fg(r, "abd")),
            _fmt_num(t1_fg(r, "bhsd")), _fmt_num(t1_fg(r, "lidc")),
            _fmt_num(t1_fg(r, "autopet")), _fmt_num(t1_fg(r, "picai")),
            _fmt_num(r.get("picai_strat_center")), _fmt_num(t1_fg(r, "pants")),
            _fmt_num(t1_fg(r, "ctrate")),
            _fmt_num(r["_fg_all8"], dec=4), _fmt_num(r["_fg_clin6"], dec=4),
            _fmt_num(r.get("clin_mean_t1"), dec=4), ap_plain,
        ])
        t1_tex.append([
            str(rk), k_tex, r["family_short"],
            _fmt_num(t1_fg(r, "mood"), col_max_t1.get("mood"), tex=True),
            _fmt_num(t1_fg(r, "abd"), col_max_t1.get("abd"), tex=True),
            _fmt_num(t1_fg(r, "bhsd"), col_max_t1.get("bhsd"), tex=True),
            _fmt_num(t1_fg(r, "lidc"), col_max_t1.get("lidc"), tex=True),
            _fmt_num(t1_fg(r, "autopet"), col_max_t1.get("autopet"), tex=True),
            _fmt_num(t1_fg(r, "picai"), col_max_t1.get("picai"), tex=True),
            _fmt_num(r.get("picai_strat_center"), col_max_t1.get("picai_ctr"), tex=True),
            _fmt_num(t1_fg(r, "pants"), col_max_t1.get("pants"), tex=True),
            _fmt_num(t1_fg(r, "ctrate"), col_max_t1.get("ctrate"), suf=ct_suf, tex=True),
            _fmt_num(r["_fg_all8"], col_max_t1.get("all8"), dec=4, tex=True),
            _fmt_num(r["_fg_clin6"], col_max_t1.get("clin6"), dec=4, tex=True),
            _fmt_num(r.get("clin_mean_t1"), col_max_t1.get("raw6"), dec=4, tex=True),
            ap_tex,
        ])
    _write_table_bundle(tab_dir, "task1_leaderboard", t1_headers, t1_plain, t1_tex, align="rllccccccccccccc")
    if len(t1_tex) > 38:
        _write_table_bundle(tab_dir, "task1_part1", t1_headers, t1_plain[:38], t1_tex[:15] + [["__MIDRULE__"]] + t1_tex[15:38], align="rllccccccccccccc")
        _write_table_bundle(tab_dir, "task1_part2", t1_headers, t1_plain[38:], t1_tex[38:], align="rllccccccccccccc")

    # ---- 2. Task 2 Leaderboard ----
    core_t2_pool = [r for r in core if all(t2_ap(r, d) is not None for d in ds_all)] or core
    if ds_all and core_t2_pool:
        mat2_all = np.array([[float(t2_ap(r, d) or 0.0) for d in ds_all] for r in core_t2_pool], dtype=np.float64)
        rk2_all = np.array([rankdata(-mat2_all[:, j], method="average") for j in range(len(ds_all))]).T
        for i, r in enumerate(core_t2_pool):
            r["_eq_rk8"] = float(rk2_all[i].mean())
            if ds_clin:
                clin_idx = [ds_all.index(d) for d in ds_clin if d in ds_all]
                if clin_idx:
                    rk_c = np.array([rankdata(-mat2_all[:, j], method="average") for j in clin_idx]).T
                    r["_eq_rk6"] = float(rk_c[i].mean())
                else:
                    r["_eq_rk6"] = float("nan")
            else:
                r["_eq_rk6"] = float("nan")
            noct_vals = [float(r.get("t2_vap_pooled", {}).get(d)) for d in CLIN5 if r.get("t2_vap_pooled", {}).get(d) is not None]
            r["_vap_noct"] = float(np.mean(noct_vals)) if noct_vals else float("nan")
    core_t2 = sorted(
        core_t2_pool,
        key=lambda r: (
            r.get("_eq_rk8", 999.0),
            r.get("t2_eq_mean_rank", r.get("_eq_rk6", 999.0)),
            -(r.get("clin_mean_vap_pooled") or -1.0),
        ),
    )

    t2_headers = [
        "#", "Method (Encoder)", "Fam.", "MOOD mAP", "MOOD F1", "Abd. mAP",
        "BHSD", "LIDC", "autoPET", "PI-CAI", "PanTS", "CT-RATE",
        "Eq. Rk 8", "Clin. Rk 6", "Clin. vAP", "No-CT vAP", "Clin. Dice",
    ]
    t2_plain, t2_tex = [], []
    for rk, r in enumerate(core_t2, 1):
        k_plain = _method_enc_key(r, tex=False)
        k_tex = _method_enc_key(r, tex=True)
        f1_v = f1_map.get(k_tex) or f1_map.get(k_plain)
        if f1_v is None and r.get("t2_mood_f1", {}).get("mood") is not None:
            f1_v = f"{r['t2_mood_f1']['mood']:.3f}"
        f1_plain = (f1_v or "--").replace("\\textbf{", "").replace("}", "")
        f1_tex = f1_v or "--"
        t2_plain.append([
            str(rk), k_plain, r["family_short"],
            _fmt_num(t2_ap(r, "mood"), dec=3), f1_plain, _fmt_num(t2_ap(r, "abd"), dec=3),
            _fmt_num(r.get("t2_vap_pooled", {}).get("bhsd"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("lidc"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("autopet"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("picai"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("pants"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("ctrate"), dec=4),
            _fmt_num(r.get("_eq_rk8"), dec=1),
            _fmt_num(r.get("t2_eq_mean_rank", r.get("_eq_rk6")), dec=1),
            _fmt_num(r.get("clin_mean_vap_pooled"), dec=4),
            _fmt_num(r.get("_vap_noct"), dec=4),
            _fmt_num(r.get("clin_mean_dice"), dec=3),
        ])
        t2_tex.append([
            str(rk), k_tex, r["family_short"],
            _fmt_num(t2_ap(r, "mood"), dec=3), f1_tex, _fmt_num(t2_ap(r, "abd"), dec=3),
            _fmt_num(r.get("t2_vap_pooled", {}).get("bhsd"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("lidc"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("autopet"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("picai"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("pants"), dec=4),
            _fmt_num(r.get("t2_vap_pooled", {}).get("ctrate"), dec=4),
            _fmt_num(r.get("_eq_rk8"), dec=1),
            _fmt_num(r.get("t2_eq_mean_rank", r.get("_eq_rk6")), dec=1),
            _fmt_num(r.get("clin_mean_vap_pooled"), dec=4),
            _fmt_num(r.get("_vap_noct"), dec=4),
            _fmt_num(r.get("clin_mean_dice"), dec=3),
        ])
    _write_table_bundle(tab_dir, "task2_leaderboard", t2_headers, t2_plain, t2_tex, align="rllcccccccccccccc")
    if len(t2_tex) > 38:
        _write_table_bundle(tab_dir, "task2_part1", t2_headers, t2_plain[:38], t2_tex[:15] + [["__MIDRULE__"]] + t2_tex[15:38], align="rllcccccccccccccc")
        _write_table_bundle(tab_dir, "task2_part2", t2_headers, t2_plain[38:], t2_tex[38:], align="rllcccccccccccccc")

    # ---- 3. Subgroup Robustness (Fixed-30 Top 12) ----
    fixed30 = get_fixed30(all74)
    boot_rows = bundle.get("bootstrap_rows", [])
    if fixed30 and boot_rows:
        mat2_f30 = np.array([[float(t2_ap(r, d) or 0.0) for d in ds_all] for _, r in fixed30], dtype=np.float64)
        rk2_8 = np.array([rankdata(-mat2_f30[:, j], method="average") for j in range(len(ds_all))]).T
        t2_info = {}
        for i, (m, r) in enumerate(fixed30):
            clin_idx = [ds_all.index(d) for d in ds_clin if d in ds_all]
            rk6 = float(np.mean([rankdata(-mat2_f30[:, j], method="average")[i] for j in clin_idx])) if clin_idx else float("nan")
            m2 = [float(t2_ap(r, d)) for d in MOOD2 if t2_ap(r, d) is not None]
            c6 = [float(t2_ap(r, d)) for d in CLIN6 if t2_ap(r, d) is not None]
            n5 = [float(t2_ap(r, d)) for d in CLIN5 if t2_ap(r, d) is not None]
            t2_info[m] = {
                "rk8": float(rk2_8[i].mean()),
                "rk6": rk6,
                "mood_map": float(np.mean(m2)) if m2 else float("nan"),
                "clin_vap": float(np.mean(c6)) if c6 else float("nan"),
                "noct_vap": float(np.mean(n5)) if n5 else float("nan"),
            }
        sg_headers = ["Method (Fixed Enc.)", "All-8 FG [95% CI]", "All-8 Rk [CI]", "6-Clin. FG [CI]", "5-No-CT FG [CI]", "4-Abv-Sh. FG [CI]", "T2 Rk 8 (6)", "MOOD mAP", "Clin. vAP (No-CT)"]
        sg_rows = []
        for r in boot_rows[:12]:
            m = r["method"]
            lbl = "ManyTasks3D (5f)" if m == "ManyTasks3D" else f"{m} ({r['encoder_short']})"
            t2i = t2_info.get(m, {"rk8": float("nan"), "rk6": float("nan"), "mood_map": float("nan"), "clin_vap": float("nan"), "noct_vap": float("nan")})
            fg5 = r.get("obs_mean_fg_5")
            ci5 = r.get("pat_boot_fg5_ci")
            fg4 = r.get("obs_mean_fg_4")
            ci4 = r.get("pat_boot_fg4_ci")
            sg_rows.append([
                lbl,
                f"{r['obs_mean_fg_8']:.3f} [{r['pat_boot_fg8_ci'][0]:.3f}, {r['pat_boot_fg8_ci'][1]:.3f}]",
                f"{r['obs_mean_rk_8']:.1f} [{r['pat_boot_rk8_ci'][0]:.1f}, {r['pat_boot_rk8_ci'][1]:.1f}]",
                f"{r['obs_mean_fg_6']:.3f} [{r['pat_boot_fg6_ci'][0]:.3f}, {r['pat_boot_fg6_ci'][1]:.3f}]" if np.isfinite(r.get("obs_mean_fg_6", float("nan"))) else "--",
                f"{fg5:.3f} [{ci5[0]:.3f}, {ci5[1]:.3f}]" if fg5 is not None and ci5 is not None else "--",
                f"{fg4:.3f} [{ci4[0]:.3f}, {ci4[1]:.3f}]" if fg4 is not None and ci4 is not None else "--",
                f"{t2i['rk8']:.1f} ({t2i['rk6']:.1f})",
                f"{t2i['mood_map']:.3f}",
                f"{t2i['clin_vap']:.4f} ({t2i['noct_vap']:.4f})",
            ])
        _write_table_bundle(tab_dir, "subgroup_robustness", sg_headers, sg_rows, align="lcccccccc")

    # ---- 4. Families & Encoders ----
    baselines = [r for r in all74 if r["method"] in ("atlas_zscore3d", "slice_dinov2_patchcore", "slice_dinov2_triplanar")]
    fam_specs = [
        ("Synthetic / Self-Sup", [r for r in core_t2 if r["family"] == "synth"]),
        ("Normalizing Flows", [r for r in core_t2 if r["family"] == "flow"]),
        ("Memory / Statistical", [r for r in core_t2 if r["family"] == "mem"]),
        ("Knowledge Distillation", [r for r in core_t2 if r["family"] == "distill"]),
        ("Feature Adapt. / Disc.", [r for r in core_t2 if r["family"] == "feat"]),
        ("Recon / Generative", [r for r in core_t2 if r["family"] == "recon"]),
        ("Diagnostic Baselines", baselines),
    ]
    enc_specs = [
        ("SPECTRE ViT-L", [r for r in core_t2 if r["encoder"] == "spectre"]),
        ("Primus EVA-3D", [r for r in core_t2 if r["encoder"] == "primus"]),
        ("ResEnc-L", [r for r in core_t2 if r["encoder"] == "resencl"]),
        ("Own / Scratch", [r for r in core_t2 if r["encoder"] == "own"]),
    ]
    fe_headers = ["Group (n)", "All-8 Mean/Best T1 FG", "T2 Eq. Rk 8", "MOOD T1/mAP", "MOOD Abd. T1/mAP", "Clin-6 T1 FG", "Clin-6 vAP", "T2 Eq. Rk 6"]
    fe_plain: list[list[str]] = []
    for grp_name, sub in fam_specs + enc_specs:
        if not sub:
            continue
        is_b = grp_name == "Diagnostic Baselines"
        a8 = [float(r["_fg_all8"]) for r in sub if np.isfinite(r.get("_fg_all8", float("nan")))]
        c6 = [float(r["_fg_clin6"]) for r in sub if np.isfinite(r.get("_fg_clin6", float("nan")))]
        mb_t1 = [float(t1_fg(r, "mood")) for r in sub if t1_fg(r, "mood") is not None]
        mb_m = [float(t2_ap(r, "mood")) for r in sub if t2_ap(r, "mood") is not None]
        ma_t1 = [float(t1_fg(r, "abd")) for r in sub if t1_fg(r, "abd") is not None]
        ma_m = [float(t2_ap(r, "abd")) for r in sub if t2_ap(r, "abd") is not None]
        c_vp = [float(r["clin_mean_vap_pooled"]) for r in sub if r.get("clin_mean_vap_pooled") is not None]
        rk8 = [float(r["_eq_rk8"]) for r in sub if r.get("_eq_rk8") is not None and np.isfinite(r["_eq_rk8"])]
        rk6 = [
            float(val)
            for r in sub
            for val in (r.get("t2_eq_mean_rank") if r.get("t2_eq_mean_rank") is not None else r.get("_eq_rk6"),)
            if val is not None and np.isfinite(val)
        ]
        fe_plain.append([
            f"{grp_name} ({len(sub)})",
            f"{np.mean(a8):.4f} / {max(a8):.3f}" if a8 else "--",
            "--" if (is_b or not rk8) else f"{np.mean(rk8):.1f}",
            f"{np.mean(mb_t1):.3f} / {np.mean(mb_m):.3f}" if mb_t1 and mb_m else "--",
            f"{np.mean(ma_t1):.3f} / {np.mean(ma_m):.3f}" if ma_t1 and ma_m else "--",
            f"{np.mean(c6):.4f}" if c6 else "--",
            f"{np.mean(c_vp):.4f}" if c_vp else "--",
            "--" if (is_b or not rk6) else f"{np.mean(rk6):.1f}",
        ])
    _write_table_bundle(tab_dir, "families_encoders", fe_headers, fe_plain, align="lccccccc")

    # ---- 5. Encoder Modality Wilcoxon Stats ----
    paired: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in core_t1:
        if r["encoder"] in ("spectre", "primus", "resencl"):
            paired[r["method"]][r["encoder"]] = r
    p_methods = [m for m, d in sorted(paired.items()) if len(d) == 3]
    em_headers = ["Evaluation Slice", "SPECTRE", "Primus", "ResEnc-L", "SP vs. PR (p_Holm)", "SP vs. RE (p_Holm)", "PR vs. RE (p_Holm)"]
    em_rows: list[list[str]] = []
    if len(p_methods) >= 5:
        slices_spec = [
            (f"All 8 Datasets (T1 FG, n={len(p_methods)})", lambda r: r["_fg_all8"]),
            (f"6 CT Cohorts incl. MOOD Abd. (T1 FG, n={len(p_methods)})", lambda r: np.mean([float(t1_fg(r, d)) for d in ["abd", *CLIN5[:3], "pants", "ctrate"] if t1_fg(r, d) is not None])),
            (f"MOOD Abdomen CT (T1 FG, n={len(p_methods)})", lambda r: t1_fg(r, "abd")),
            (f"4 Clinical CT excl. CT-RATE (T1 FG, n={len(p_methods)})", lambda r: np.mean([float(t1_fg(r, d)) for d in ["bhsd", "lidc", "autopet", "pants"] if t1_fg(r, d) is not None])),
            (f"PI-CAI Prostate MRI (T1 FG, n={len(p_methods)})", lambda r: t1_fg(r, "picai")),
            (f"MOOD Brain MRI (T1, n={len(p_methods)})", lambda r: t1_fg(r, "mood")),
            (f"5 Clinical CT Cohorts (T2 vAP, n={len(p_methods)})", lambda r: np.mean([float(r["t2_vap_pooled"][d]) for d in ["bhsd", "lidc", "autopet", "pants", "ctrate"] if r.get("t2_vap_pooled", {}).get(d) is not None])),
        ]
        for lbl, fn in slices_spec:
            vals = {}
            ok = True
            for e in ("spectre", "primus", "resencl"):
                arr = [fn(paired[m][e]) for m in p_methods]
                if any(v is None or not np.isfinite(v) for v in arr):
                    ok = False
                    break
                vals[e] = np.asarray(arr, dtype=float)
            if not ok:
                continue
            means = {e: float(vals[e].mean()) for e in vals}
            pairs = [("spectre", "primus"), ("spectre", "resencl"), ("primus", "resencl")]
            ps = [float(wilcoxon(vals[a], vals[b]).pvalue) if np.any(vals[a] != vals[b]) else 1.0 for a, b in pairs]
            phs = holm_adjust(ps)
            pair_cells = []
            for (a, b), ph in zip(pairs, phs, strict=True):
                diff = means[a] - means[b]
                wins = int((vals[a] > vals[b]).sum())
                pstr = f"{ph:.4f}" if ph < 0.01 else f"{ph:.3f}"
                pair_cells.append(f"{diff:+.4f} ({wins}/{len(p_methods)}, {pstr})")
            em_rows.append([lbl, f"{means['spectre']:.4f}", f"{means['primus']:.4f}", f"{means['resencl']:.4f}", *pair_cells])
    _write_table_bundle(tab_dir, "encoder_modality_stats", em_headers, em_rows, align="lcccccc")

    # ---- 6. MOOD Abdomen Top 15 ----
    abd_cands = [r for r in core_t1 if r.get("abd") and r["abd"].get("t1_fg") is not None]
    abd_cands.sort(key=lambda r: -float(r["abd"]["t1_fg"]))
    abd_headers = ["#", "Method (Encoder)", "Fam.", "AUROC", "Raw", "Synthetic", "MOOD-5", "Medical", "Synth. mAP", "Med. vAP"]
    abd_rows = []
    for rk, r in enumerate(abd_cands[:15], 1):
        a = r["abd"]
        ci = a.get("t1_fg_ci")
        au_s = f"{a['t1_fg']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{a['t1_fg']:.3f}"
        gr = a.get("groups", {})
        abd_rows.append([
            str(rk),
            _method_enc_key(r, tex=False),
            r["family_short"],
            au_s,
            _fmt_num(a.get("t1_raw"), dec=3),
            _fmt_num(gr.get("synthetic"), dec=3),
            _fmt_num(gr.get("mood5"), dec=3),
            _fmt_num(gr.get("medical"), dec=3),
            _fmt_num(a.get("map_syn"), dec=3),
            _fmt_num(a.get("pap_med"), dec=4),
        ])
    _write_table_bundle(tab_dir, "mood_abdom_top", abd_headers, abd_rows, align="rllccccccc")

    # ---- 7. Multi-seed, Bilateral CT-RATE, ManyTasks Compute, Baselines, Plugins, Runtime ----
    ms_rows = [
        [
            r["dataset"], r["method_label"], r["seeds"],
            f"{r['raw_mean']:.4f} +/- {r['raw_sd']:.4f}",
            f"{r['fg_mean']:.4f} +/- {r['fg_sd']:.4f}",
            f"{r['zcal_mean']:.4f} +/- {r['zcal_sd']:.4f}",
            f"{r['loc_mean']:.4f} +/- {r['loc_sd']:.4f}",
        ]
        for r in bundle.get("multiseed_table", [])
    ]
    _write_table_bundle(tab_dir, "multiseed", ["Dataset", "Method (Encoder)", "Seeds", "Raw AUROC", "FG AUROC", "Z-Cal", "vAP / MOOD mAP"], ms_rows, align="llccccc")

    bilat_tbl = bundle.get("bilateral_ctrate_table")
    if bilat_tbl:
        _write_table_bundle(tab_dir, "bilateral_ctrate", ["Method", "Encoder", "Crop AU", "Bilat AU (Delta)", "Crop fg", "Bilat fg (Delta)", "Bilat Z-Cal", "Clin. vAP", "FROC"], bilat_tbl, align="llrrrrrrr")
    else:
        b_rows = [
            [
                METHOD_META.get(r["method"], (r["method"], ""))[0],
                ENC_LABEL.get(r["encoder"], (r["encoder"], r["encoder"]))[0],
                _fmt_num(r.get("sample_auroc"), dec=4),
                _fmt_num(r.get("bilateral_sample_auroc"), dec=4),
                _fmt_num(r.get("sample_auroc_fg"), dec=4),
                _fmt_num(r.get("bilateral_sample_auroc_fg"), dec=4),
                _fmt_num(r.get("bilateral_sample_auroc_fg_zcal"), dec=4),
                _fmt_num(r.get("voxel_ap_pooled"), dec=4),
                _fmt_num(r.get("froc_mean"), dec=4),
            ]
            for r in sorted(bundle.get("bilateral_ctrate", []), key=lambda x: -(x.get("bilateral_sample_auroc_fg") or 0.0))
        ]
        _write_table_bundle(tab_dir, "bilateral_ctrate", ["Method", "Encoder", "Crop AU", "Bilat AU", "Crop fg", "Bilat fg", "Bilat Z-Cal", "Clin. vAP", "FROC"], b_rows, align="llrrrrrrr")

    mt_rows = bundle.get("manytasks_compute", [])
    _write_table_bundle(tab_dir, "manytasks_compute", ["Dataset", "5-Fold Ens. AU", "5-Fold Time (s)", "1-Fold Conv. Mean +/- SD", "1-Fold vAP", "1-Fold Time (s)", "20-Ep Low-Budget"], mt_rows, align="lrrrrrr")

    if bundle["mode"] == "reference":
        base_rows = [[b["track"], b["atlas_zscore3d"], b["slice_dinov2_patchcore"]] for b in bundle.get("baselines11", [])]
        _write_table_bundle(tab_dir, "baselines", ["Dataset Track", "AtlasZScore3D (AU / Z-Cal / vAP)", "SliceDINOv2PatchCore (AU / Z-Cal / vAP)"], base_rows, align="lcc")
    else:
        base_rows = [
            [r["raw_ds"], r["method"], _fmt_num(r["metrics"].get("sample_auroc"), dec=4), _fmt_num(r["metrics"].get("sample_auroc_fg"), dec=4), _fmt_num(r["metrics"].get("sample_auroc_fg_zcal"), dec=4), _fmt_num(r["metrics"].get("voxel_ap_pooled"), dec=4)]
            for r in bundle.get("baselines11", [])
        ]
        _write_table_bundle(tab_dir, "baselines", ["Dataset", "Method", "Raw AU", "FG AU", "Z-Cal", "Clin. vAP"], base_rows, align="llcccc")

    plug_rows = []
    for pname, rows_p in bundle.get("plugins", {}).items():
        for rp in rows_p:
            plug_rows.append([
                pname, rp["dataset"], rp["variant"], rp["raw_au"], rp["fg_au"],
                rp["smooth_fg"], rp["zcal_fg"], rp["loc_ap"], rp["oracle_dice"],
                rp["froc"], rp["vram_gb"], rp["s_per_vol"], rp["train_h"],
            ])
    _write_table_bundle(tab_dir, "plugins", ["Plugin", "Dataset", "Variant", "Raw AU", "FG AU", "Smooth FG", "Z-Cal FG", "vAP / mAP", "Oracle Dice", "FROC", "VRAM (GB)", "s / vol", "Train (h)"], plug_rows, align="lllcccccccccc")

    rt_rows = bundle.get("runtime_all")
    if rt_rows:
        rt_plain = [[r["method"], r["family"], r["encoders"], r["max_ep"], r["med_train_s"], r["max_gpu_gb"]] for r in rt_rows]
    else:
        by_m_rt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in all74:
            by_m_rt[r["display_method"]].append(r)
        rt_plain = [
            [
                m,
                rs[0]["family_label"],
                ", ".join(sorted({x["encoder_label"] for x in rs})),
                "--",
                f"{int(round(np.median([x['median_train_s'] for x in rs]))):,}",
                f"{max(x['max_gpu_gb'] for x in rs):.1f}",
            ]
            for m, rs in sorted(by_m_rt.items())
        ]
    _write_table_bundle(tab_dir, "runtime", ["Method", "Family", "Encoders Tested", "Max Ep.", "Med. Train (s)", "Max GPU (GB)"], rt_plain, align="lllrrr")

    return {"core_t1": core_t1, "core_t2": core_t2, "fixed30": fixed30, "ds_all": ds_all, "ds_clin": ds_clin}


def _tier_counts(rks: list[float]) -> list[int]:
    return [
        sum(x <= 1.0 for x in rks),
        sum(1.0 < x <= 3.0 for x in rks),
        sum(3.0 < x <= 5.0 for x in rks),
        sum(5.0 < x <= 10.0 for x in rks),
        sum(x > 10.0 for x in rks),
    ]


def _build_joint8_podium_rows(fixed30: list[tuple[str, dict[str, Any]]], score_fn, ds_all: list[str], ds_clin: list[str]) -> list[dict[str, Any]]:
    mat = np.array([[float(score_fn(r, d) or 0.0) for d in ds_all] for _, r in fixed30], dtype=np.float64)
    rks = np.array([rankdata(-mat[:, j], method="average") for j in range(len(ds_all))]).T
    mood_idx = [ds_all.index(d) for d in MOOD2 if d in ds_all]
    clin_idx = [ds_all.index(d) for d in ds_clin if d in ds_all]
    noct_idx = [ds_all.index(d) for d in CLIN5 if d in ds_all]
    rows = []
    for idx in np.argsort(rks.mean(axis=1)):
        m, r = fixed30[idx]
        rks_m = [float(rks[idx, j]) for j in mood_idx]
        rks_c = [float(rks[idx, j]) for j in clin_idx]
        rows.append({
            "method": m,
            "encoder_short": r["encoder_short"],
            "family": r["family"],
            "mean_rk8": float(rks[idx].mean()),
            "mean_rk6": float(np.mean(rks_c)) if rks_c else float("nan"),
            "mean_all8": float(mat[idx].mean()),
            "mean_mood2": float(np.mean(mat[idx, mood_idx])) if mood_idx else float("nan"),
            "mean_clin6": float(np.mean(mat[idx, clin_idx])) if clin_idx else float("nan"),
            "mean_noct5": float(np.mean(mat[idx, noct_idx])) if noct_idx else float("nan"),
            "tiers_mood": _tier_counts(rks_m),
            "tiers_clin": _tier_counts(rks_c),
        })
    return rows


def _fmt_fixed_label(row: dict[str, Any]) -> str:
    m = row["method"]
    if m == "ManyTasks3D":
        return "ManyTasks3D (5f)"
    if row["encoder_short"] == "Own":
        return m
    return f"{m} ({row['encoder_short']})"


def _draw_joint8_podium(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    cols: list[tuple[float, str, Any, str]],
    title: str,
    top_n: int = 12,
    use_res_shapes: bool = False,
) -> None:
    show = list(rows[:top_n])
    n = len(show)
    y_pos = np.arange(n)[::-1]
    bar_h = 0.66
    clin_offset = 2.55

    ax.axvspan(-0.08, 2.08, ymin=0.02, ymax=0.93, color="#F1F5F9", alpha=0.90, zorder=0)
    ax.axvline(2.28, ymin=0.02, ymax=0.93, color="#94A3B8", linestyle="--", linewidth=0.9, zorder=1)

    for idx, row in enumerate(show):
        y = y_pos[idx]
        left = 0.0
        for tier_i, cnt in enumerate(row["tiers_mood"]):
            if cnt > 0:
                ax.barh(y, cnt, left=left, height=bar_h, color=PODIUM_COLORS[tier_i][0], edgecolor="white", linewidth=0.9, zorder=3)
                if cnt >= 1 and tier_i <= 3:
                    ax.text(left + cnt / 2.0, y, str(cnt), ha="center", va="center", fontsize=8.4, fontweight="bold", color="white", zorder=4)
                left += cnt
        left = clin_offset
        for tier_i, cnt in enumerate(row["tiers_clin"]):
            if cnt > 0:
                ax.barh(y, cnt, left=left, height=bar_h, color=PODIUM_COLORS[tier_i][0], edgecolor="white", linewidth=0.9, zorder=3)
                if cnt >= 1 and tier_i <= 3:
                    ax.text(left + cnt / 2.0, y, str(cnt), ha="center", va="center", fontsize=8.4, fontweight="bold", color="white", zorder=4)
                left += cnt
        fam_col = FAM_COLORS.get(row["family"], "#475569")
        if use_res_shapes:
            mk = "*" if row["method"] == "ManyTasks3D" else ("s" if row["method"] in FULLRES_METHODS else "o")
            sz = 90 if mk == "*" else 48
        else:
            mk, sz = "s", 48
        ax.scatter([-0.38], [y], s=sz, marker=mk, color=fam_col, edgecolors="none", clip_on=False, zorder=5)
        for cx, _, fn, color in cols:
            ax.text(cx, y, fn(row), ha="right", va="center", fontsize=8.3, color=color, fontweight="bold" if idx == 0 else "normal")

    ax.text(1.0, n - 0.30, "MOOD\n(2)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#334155")
    ax.text(clin_offset + 3.0, n - 0.30, "Clinical\n(6)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#334155")
    for cx, hdr, _, color in cols:
        ax.text(cx, n - 0.30, hdr, ha="right", va="bottom", fontsize=7.9, fontweight="bold", color=color)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([_fmt_fixed_label(r) for r in show], fontsize=8.8)
    ax.tick_params(axis="y", pad=15, length=0)
    max_x = max(c[0] for c in cols) + 0.22
    ax.set_xlim(0, max_x)
    ax.set_xticks([0, 1, 2, clin_offset, clin_offset + 2, clin_offset + 4, clin_offset + 6])
    ax.set_xticklabels(["0", "1", "2", "0", "2", "4", "6"], fontsize=8.4)
    ax.set_xlabel("Cohorts in each rank tier:  MOOD (of 2)  |  Clinical (of 6)", fontsize=9.2)
    ax.set_ylim(-0.65, n + 0.45)
    ax.set_title(title, pad=24, loc="left")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.40, color="#94A3B8", zorder=0)


def _generate_all_figures(bundle: dict[str, Any], summary: dict[str, Any], fig_dir: Path) -> list[str]:
    """Generate publication figures cleanly into ``fig_dir`` (PDF and PNG)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    saved: list[str] = []
    fixed30 = summary["fixed30"]
    core_t1 = summary["core_t1"]
    all74 = bundle["all74"]
    ds_all = summary["ds_all"]
    ds_clin = summary["ds_clin"]
    boot_map = {r["method"]: r for r in bundle.get("bootstrap_rows", [])}

    if fixed30 and ds_all:
        # ---- Fig 1: Task 1 Podium + Spread ----
        rows1 = _build_joint8_podium_rows(fixed30, t1_fg, ds_all, ds_clin)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.85), gridspec_kw={"width_ratios": [1.38, 1.02]})
        plt.subplots_adjust(wspace=0.42, top=0.77, bottom=0.14, left=0.155, right=0.985)
        cols1 = [
            (10.85, "Rk 8\n(Clin 6)", lambda r: f"{r['mean_rk8']:4.1f} ({r['mean_rk6']:4.1f})", "#334155"),
            (12.40, "All-8\nFG AU", lambda r: f"{r['mean_all8']:.3f}", "#0F172A"),
            (13.95, "Clin-6\nFG AU", lambda r: f"{r['mean_clin6']:.3f}" if np.isfinite(r["mean_clin6"]) else "--", "#475569"),
            (15.25, "P8\n(top5)", lambda r: f"{int(round(100 * boot_map[r['method']]['pat_p_top5_8'])):d}%" if r["method"] in boot_map else "--", "#334155"),
        ]
        _draw_joint8_podium(ax1, rows1, cols1, "(a) Task 1: Joint 8-Dataset Podium", top_n=12, use_res_shapes=False)

        order_ds = [d for d in ["mood", "abd", "bhsd", "lidc", "ctrate", "autopet", "picai", "pants"] if d in ds_all]
        y_ds = np.arange(len(order_ds))[::-1]
        rng = np.random.default_rng(17)
        for i, ds in enumerate(order_ds):
            y = y_ds[i]
            vals = np.array([float(t1_fg(r, ds)) for r in core_t1 if t1_fg(r, ds) is not None])
            cols_d = [FAM_COLORS.get(r["family"], "#475569") for r in core_t1 if t1_fg(r, ds) is not None]
            if len(vals):
                ax2.scatter(vals, y + rng.uniform(-0.18, 0.18, size=len(vals)), s=16, c=cols_d, alpha=0.45, edgecolors="none", zorder=2)
                med = float(np.median(vals))
                ax2.plot([med, med], [y - 0.27, y + 0.27], color="#0F172A", linewidth=1.8, zorder=4)
        ax2.axvline(0.50, color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
        ax2.set_yticks(y_ds)
        ax2.set_yticklabels([DS_LABELS.get(d, d) for d in order_ds], fontsize=8.6)
        ax2.set_xlim(0.35, 0.96)
        ax2.set_xlabel("Sample-level FG AUROC (black ticks = median)")
        ax2.set_title("(b) Task 1 Spread Across Datasets", pad=24, loc="left")
        ax2.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig1_task1_podium.{ext}", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        saved.append("fig1_task1_podium")

        # ---- Fig 2: Task 2 Podium + Log Spread ----
        if all(t2_ap(r, d) is not None for _, r in fixed30 for d in ds_all):
            rows2 = _build_joint8_podium_rows(fixed30, t2_ap, ds_all, ds_clin)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.85), gridspec_kw={"width_ratios": [1.38, 1.02]})
            plt.subplots_adjust(wspace=0.42, top=0.77, bottom=0.14, left=0.155, right=0.985)
            cols2 = [
                (10.75, "Rk 8\n(Clin 6)", lambda r: f"{r['mean_rk8']:4.1f} ({r['mean_rk6']:4.1f})", "#334155"),
                (12.25, "MOOD\nmAP", lambda r: f"{r['mean_mood2']:.3f}" if np.isfinite(r["mean_mood2"]) else "--", "#0F172A"),
                (13.70, "Clin.\nvAP", lambda r: f"{r['mean_clin6']:.3f}" if np.isfinite(r["mean_clin6"]) else "--", "#0F172A"),
                (15.10, "No-CT\nvAP", lambda r: f"{r['mean_noct5']:.3f}" if np.isfinite(r["mean_noct5"]) else "--", "#475569"),
            ]
            _draw_joint8_podium(ax1, rows2, cols2, "(a) Task 2: Joint 8-Dataset Localization Podium", top_n=12, use_res_shapes=True)
            rng2 = np.random.default_rng(29)
            for i, ds in enumerate(order_ds):
                y = y_ds[i]
                vals = np.clip(np.array([float(t2_ap(r, ds)) for r in core_t1 if t2_ap(r, ds) is not None]), 4.5e-5, 1.0)
                cols_d = [FAM_COLORS.get(r["family"], "#475569") for r in core_t1 if t2_ap(r, ds) is not None]
                if len(vals):
                    ax2.scatter(vals, y + rng2.uniform(-0.18, 0.18, size=len(vals)), s=16, c=cols_d, alpha=0.45, edgecolors="none", zorder=2)
                    med = float(np.median(vals))
                    ax2.plot([med, med], [y - 0.27, y + 0.27], color="#0F172A", linewidth=1.8, zorder=4)
            ax2.set_xscale("log")
            ax2.set_xlim(4.0e-5, 0.85)
            ax2.set_yticks(y_ds)
            ax2.set_yticklabels([DS_LABELS.get(d, d) for d in order_ds], fontsize=8.6)
            ax2.set_xlabel("Voxel AP: MOOD mAP / Clinical vAP (black = median)")
            ax2.set_title("(b) Task 2 Spread Across Datasets (Log Scale)", pad=24, loc="left")
            ax2.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8", zorder=0)
            for ext in ("pdf", "png"):
                fig.savefig(fig_dir / f"fig2_task2_podium.{ext}", bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)
            saved.append("fig2_task2_podium")

    # ---- Fig 4: Encoder Alignment & Stability (works in reference and full runs mode) ----
    paired: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in core_t1:
        if r["encoder"] in ("spectre", "primus", "resencl"):
            paired[r["method"]][r["encoder"]] = r
    p_methods = [m for m, d in sorted(paired.items()) if len(d) == 3]
    ms_rows = bundle.get("multiseed_table", [])
    if p_methods or ms_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.05, 1.05]})
        plt.subplots_adjust(wspace=0.42, top=0.86, bottom=0.16, left=0.08, right=0.98)
        if p_methods:
            slices = []
            for lbl, dlist in (
                ("All Datasets", ds_all),
                ("CT Cohorts", [d for d in ds_all if d not in ("mood", "picai")]),
                ("Prostate MRI", ["picai"] if "picai" in ds_all else []),
                ("Brain MRI", ["mood"] if "mood" in ds_all else []),
            ):
                if dlist:
                    slices.append((
                        lbl,
                        {
                            e: float(np.mean([np.mean([float(t1_fg(paired[m][e], d)) for d in dlist if t1_fg(paired[m][e], d) is not None]) for m in p_methods]))
                            for e in ("spectre", "primus", "resencl")
                        },
                    ))
            x = np.arange(len(slices))
            offsets = {"spectre": -0.18, "primus": 0.0, "resencl": 0.18}
            ax1.axhline(0.50, color="#64748B", linestyle="--", linewidth=0.9)
            for ek, elbl, col, mk in (
                ("spectre", "SPECTRE (CT)", "#D95F02", "o"),
                ("primus", "Primus (3D MAE)", "#1F78B4", "s"),
                ("resencl", "ResEnc-L (3D MAE)", "#1B9E77", "^"),
            ):
                vals = [m[ek] for _, m in slices]
                ax1.scatter(x + offsets[ek], vals, s=58, marker=mk, color=col, edgecolors="white", label=elbl, zorder=4)
            ax1.set_xticks(x)
            ax1.set_xticklabels([s[0] for s in slices], fontsize=8.5)
            ax1.set_ylabel("Mean Task 1 FG AUROC")
            ax1.set_title("(a) 3D Encoder Modality Alignment", pad=10, loc="left")
            ax1.legend(loc="best", fontsize=8.0)
            ax1.grid(axis="y", linestyle=":", alpha=0.45)

        if ms_rows:
            show_ms = ms_rows[:12]
            y3 = np.arange(len(show_ms))[::-1]
            ax2.axvline(0.50, color="#64748B", linestyle="--", linewidth=0.9)
            for i, rm in enumerate(show_ms):
                col = "#1F78B4" if any(t in rm["method_label"] for t in ("PatchCore", "PaDiM")) else "#D95F02"
                ax2.errorbar(rm["fg_mean"], y3[i], xerr=rm["fg_sd"], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=2.8, markersize=5.0)
            ax2.set_yticks(y3)
            ax2.set_yticklabels([f"{rm['dataset']} {rm['method_label']}"[:28] for rm in show_ms], fontsize=7.8)
            ax2.set_xlabel("3-Seed FG AUROC (Mean +/- SD)")
            ax2.set_title("(b) Cross-Seed Stability", pad=10, loc="left")
            ax2.grid(axis="x", linestyle=":", alpha=0.45)

        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig4_ablations.{ext}", bbox_inches="tight")
        plt.close(fig)
        saved.append("fig4_ablations")

    # ---- Fig Rank Uncertainty ----
    boot_rows = bundle.get("bootstrap_rows", [])[:10]
    if boot_rows:
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        y = np.arange(len(boot_rows))[::-1]
        for i, r in enumerate(boot_rows):
            lo8, hi8 = r["pat_boot_rk8_ci"]
            mu8 = r["obs_mean_rk_8"]
            ax.errorbar(mu8, y[i], xerr=[[mu8 - lo8], [hi8 - mu8]], fmt="o", color="#1F78B4", ecolor="#1F78B4", elinewidth=1.9, capsize=2.8, markersize=5.4, zorder=4)
            if "pat_boot_rk6_ci" in r and np.isfinite(r.get("obs_mean_rk_6", float("nan"))):
                lo6, hi6 = r["pat_boot_rk6_ci"]
                mu6 = r["obs_mean_rk_6"]
                ax.plot([lo6, hi6], [y[i] - 0.25, y[i] - 0.25], color="#D95F02", lw=2.0, alpha=0.85, zorder=3)
                ax.scatter([mu6], [y[i] - 0.25], s=18, color="#D95F02", zorder=4)
        fr8 = bundle.get("friedman_t1_all8", {})
        if fr8.get("cd") and np.isfinite(fr8["cd"]):
            ax.text(0.03, 0.96, f"Friedman p = {fr8.get('p', float('nan')):.2e}\nNemenyi CD = {fr8['cd']:.1f}", transform=ax.transAxes, ha="left", va="top", fontsize=8.4, bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
        ax.set_yticks(y)
        ax.set_yticklabels([_fmt_fixed_label(r) for r in boot_rows], fontsize=8.8)
        ax.set_xlabel("Mean FG AUROC Rank (95% Stratified Bootstrap CI)")
        ax.set_title("Task 1 Rank Uncertainty (All-8 Blue / Clin-6 Orange)", loc="left")
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig_rank_uncertainty.{ext}", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        saved.append("fig_rank_uncertainty")

    return saved


def _compare_with_reference(bundle: dict[str, Any], ref_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Compare reproduced runs against archived MIDL 2027 reference numbers."""
    ref = load_from_reference(ref_dir)
    ref_by_id = {r["id"]: r for r in ref["all74"]}
    deltas: list[dict[str, Any]] = []
    lines = [
        "# OpenMOOD Reproduction vs. MIDL 2027 Reference Comparison",
        "",
        "| Config ID | Ref All-8 FG | Repro All-8 FG | Delta All-8 | Ref Clin-6 FG | Repro Clin-6 FG | Delta Clin-6 | Ref Clin. vAP | Repro Clin. vAP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in bundle["all74"]:
        rr = ref_by_id.get(r["id"])
        if rr is None:
            continue
        ref_a8 = float(np.mean([float(t1_fg(rr, d)) for d in ALL8]))
        ref_c6 = float(np.mean([float(t1_fg(rr, d)) for d in CLIN6]))
        ref_vp = float(rr.get("clin_mean_vap_pooled") or float("nan"))
        rep_a8 = float(r.get("_fg_all8", float("nan")))
        rep_c6 = float(r.get("_fg_clin6", float("nan")))
        rep_vp = float(r.get("clin_mean_vap_pooled") or float("nan"))
        row = {
            "id": r["id"],
            "ref_all8_fg": ref_a8,
            "repro_all8_fg": rep_a8,
            "delta_all8_fg": rep_a8 - ref_a8 if np.isfinite(rep_a8) else None,
            "ref_clin6_fg": ref_c6,
            "repro_clin6_fg": rep_c6,
            "delta_clin6_fg": rep_c6 - ref_c6 if np.isfinite(rep_c6) else None,
            "ref_clin_vap": ref_vp,
            "repro_clin_vap": rep_vp,
        }
        deltas.append(row)
        d8_s = f"{row['delta_all8_fg']:+.4f}" if row["delta_all8_fg"] is not None else "--"
        d6_s = f"{row['delta_clin6_fg']:+.4f}" if row["delta_clin6_fg"] is not None else "--"
        lines.append(
            f"| {r['id']} | {ref_a8:.4f} | {_fmt_num(rep_a8, dec=4)} | "
            f"{d8_s} | "
            f"{ref_c6:.4f} | {_fmt_num(rep_c6, dec=4)} | "
            f"{d6_s} | "
            f"{ref_vp:.4f} | {_fmt_num(rep_vp, dec=4)} |"
        )
    (out_dir / "reference_comparison.md").write_text("\n".join(lines) + "\n")
    return deltas


def _write_html_report(out_dir: Path, bundle: dict[str, Any], saved_figs: list[str], tab_dir: Path) -> None:
    fig_imgs = "".join(
        f'<div class="fig"><h3>{html.escape(f)}</h3><img src="figures/{html.escape(f)}.png" style="max-width:100%"></div>'
        for f in saved_figs
        if (out_dir / "figures" / f"{f}.png").is_file()
    )
    t1_rows = ""
    t1_csv = tab_dir / "task1_leaderboard.csv"
    if t1_csv.is_file():
        with open(t1_csv, newline="") as f:
            reader = list(csv.reader(f))
        if reader:
            ths = "".join(f"<th>{html.escape(h)}</th>" for h in reader[0])
            trs = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in reader[1:35])
            t1_rows = f"<h2>Task 1 Leaderboard (Top 34)</h2><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"

    t2_rows = ""
    t2_csv = tab_dir / "task2_leaderboard.csv"
    if t2_csv.is_file():
        with open(t2_csv, newline="") as f:
            reader = list(csv.reader(f))
        if reader:
            ths = "".join(f"<th>{html.escape(h)}</th>" for h in reader[0])
            trs = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in reader[1:35])
            t2_rows = f"<h2>Task 2 Leaderboard (Top 34)</h2><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>OpenMOOD Paper Reproduction Report</title>
<style>
body{{font-family:system-ui,sans-serif;margin:28px;color:#0f172a;background:#f8fafc}}
table{{border-collapse:collapse;width:100%;font-size:12px;background:#fff;margin-bottom:24px}}
th,td{{border:1px solid #cbd5e1;padding:5px 7px;text-align:right}}
th:nth-child(-n+3),td:nth-child(-n+3){{text-align:left}}
th{{background:#e2e8f0}}
.fig{{background:#fff;border:1px solid #cbd5e1;padding:12px;margin-bottom:20px}}
</style></head><body>
<h1>OpenMOOD Benchmark Report ({html.escape(bundle['mode'])})</h1>
<p>Source: <code>{html.escape(bundle['source'])}</code> | Configurations: {len(bundle['all74'])}</p>
{fig_imgs}
{t1_rows}
{t2_rows}
</body></html>"""
    (out_dir / "report.html").write_text(doc)


def reproduce_paper(
    *,
    runs_dir: Path | None = None,
    out_dir: Path = Path("paper_repro"),
    from_reference: bool = False,
    reference_dir: Path | None = None,
    compare_reference: bool = False,
    include_smoke: bool = False,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate benchmark JSON, LaTeX/CSV/Markdown tables, figures, and HTML report."""
    ref_dir = reference_dir or find_default_reference_dir()
    if from_reference:
        if ref_dir is None:
            msg = "Could not locate paper/reference_stats; pass --reference-dir explicitly."
            raise FileNotFoundError(msg)
        bundle = load_from_reference(ref_dir)
    else:
        if runs_dir is None:
            msg = "Specify either --runs-dir PATH or --from-reference."
            raise ValueError(msg)
        bundle = build_from_runs_dir(runs_dir, n_boot=n_boot, seed=seed, include_smoke=include_smoke)

    out_dir.mkdir(parents=True, exist_ok=True)
    tab_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    summary = _generate_all_tables(bundle, tab_dir)
    saved_figs = _generate_all_figures(bundle, summary, fig_dir)

    deltas: list[dict[str, Any]] = []
    if compare_reference and not from_reference and ref_dir is not None:
        deltas = _compare_with_reference(bundle, ref_dir, out_dir)

    results_payload = {
        "mode": bundle["mode"],
        "source": bundle["source"],
        "n_configs": len(bundle["all74"]),
        "present_all8": summary["ds_all"],
        "present_clin6": summary["ds_clin"],
        "friedman_t1_all8": bundle.get("friedman_t1_all8", {}),
        "friedman_t1_clin6": bundle.get("friedman_t1_clin6", {}),
        "bootstrap_rows": bundle.get("bootstrap_rows", []),
        "delong_top10": bundle.get("delong_top10", {}),
        "task1_top10": [
            {"id": r["id"], "all8_fg": r.get("_fg_all8"), "clin6_fg": r.get("_fg_clin6"), "clin_raw": r.get("clin_mean_t1")}
            for r in summary["core_t1"][:10]
        ],
        "task2_top10": [
            {"id": r["id"], "eq_rk8": r.get("_eq_rk8"), "clin_vap": r.get("clin_mean_vap_pooled")}
            for r in summary["core_t2"][:10]
        ],
        "figures": saved_figs,
        "reference_deltas": deltas,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(results_payload, indent=2, default=str))
    _write_html_report(out_dir, bundle, saved_figs, tab_dir)
    print(f"[openmood reproduce-paper] mode={bundle['mode']} configs={len(bundle['all74'])} tables={tab_dir} figures={fig_dir}")
    return results_payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproduce OpenMOOD MIDL 2027 tables, statistics, and figures.")
    mode_grp = p.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--runs-dir", type=Path, help="Directory containing OpenMOOD runs (metrics.json / scores.json).")
    mode_grp.add_argument("--from-reference", action="store_true", help="Regenerate from bundled MIDL 2027 reference statistics.")
    p.add_argument("--out-dir", type=Path, default=Path("results/paper_repro"), help="Output directory for tables, figures, JSON, HTML.")
    p.add_argument("--reference-dir", type=Path, default=None, help="Override path to paper/reference_stats.")
    p.add_argument("--compare-reference", action="store_true", help="Compare fresh --runs-dir metrics against bundled paper reference.")
    p.add_argument("--include-smoke", action="store_true", help="Include smoke runs when scanning --runs-dir.")
    p.add_argument("--n-boot", type=int, default=5000, help="Patient/scan bootstrap draws for --runs-dir mode.")
    p.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_arg_parser().parse_args(argv)
    reproduce_paper(
        runs_dir=a.runs_dir,
        out_dir=a.out_dir,
        from_reference=a.from_reference,
        reference_dir=a.reference_dir,
        compare_reference=a.compare_reference,
        include_smoke=a.include_smoke,
        n_boot=a.n_boot,
        seed=a.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
