"""Audit a prepared 3D anomaly detection cache for duplicates, leakage, mask coverage, and shortcut statistics.

Usage:
    openmood audit CACHE_DIR [DATASET]
"""

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def eval_head_mask(x: np.ndarray, dataset: str) -> np.ndarray:
    """Foreground mask used for label-free head/ROI scoring in anomalib.benchmark3d.runner."""
    base = dataset.split("_")[0]
    if dataset in ("ctrate_cavity", "ctrate_cavity_w0", "ctrate_lung", "ctrate_lung_w0", "ctrate_hemi"):
        return x > 0
    if base == "pants":
        return ndi.binary_erosion(x > 0, iterations=max(1, round(1 * x.shape[0] / 128)))
    if base == "picai":
        return ndi.binary_erosion(x > 0, iterations=max(1, round(2 * x.shape[0] / 128)))
    iters = 2 if base in ("bhsd", "autopet", "lidc", "ctrate") else 8
    return ndi.binary_fill_holes(ndi.binary_dilation(x > 0, iterations=iters))


def pool_2x_vec(path: str) -> np.ndarray:
    a = np.load(path).astype(np.float32)
    if a.ndim == 4:
        a = a[0]
    s = a.shape[0]
    a = a.reshape(s // 2, 2, s // 2, 2, s // 2, 2).mean((1, 3, 5)).ravel()
    return (a - a.mean()) / max(float(a.std()), 1e-8)


def vol_stats(path: str, dataset: str, is_test: bool) -> dict:
    raw = np.load(path).astype(np.float32)
    x = raw[0] if raw.ndim == 4 else raw
    lab_path = path.replace("/imgs/", "/labels/")
    if is_test and Path(lab_path).exists():
        m = np.load(lab_path) > 0
    else:
        m = np.zeros(x.shape, dtype=bool)
    head = eval_head_mask(x, dataset)
    fg = x > 0
    keep = ~ndi.binary_dilation(m, iterations=3)
    interior = ndi.binary_erosion(fg, iterations=2) & keep
    if not interior.any():
        interior = head & keep
    vals = x[interior]

    lap_xy = (
        x[2:, 1:-1, 1:-1] + x[:-2, 1:-1, 1:-1] + x[1:-1, 2:, 1:-1] + x[1:-1, :-2, 1:-1] - 4.0 * x[1:-1, 1:-1, 1:-1]
    )
    lap_z = x[1:-1, 1:-1, 2:] + x[1:-1, 1:-1, :-2] - 2.0 * x[1:-1, 1:-1, 1:-1]
    sub_int = interior[1:-1, 1:-1, 1:-1]
    lxy = lap_xy[sub_int]
    lz = lap_z[sub_int]

    # 3-region features (shape_only, outer_shell, far_interior > 10 vox from lesion)
    s = x.shape[0]
    coords = np.argwhere(fg)
    if len(coords) > 0:
        c_mean = coords.mean(0) / float(s)
        c_std = coords.std(0) / float(s)
    else:
        c_mean, c_std = np.zeros(3), np.zeros(3)
    z_prof = fg.reshape(s, s, 8, s // 8).mean((0, 1, 3))
    y_prof = fg.reshape(s, 8, s // 8, s).mean((0, 2, 3))
    shape_feat = np.concatenate([[float(fg.mean())], c_mean, c_std, z_prof, y_prof])

    inner4 = ndi.binary_erosion(fg, iterations=4)
    shell = fg & (~inner4) & keep
    sh_v = x[shell] if shell.any() else vals
    shell_feat = np.array([
        float((x >= 0.99).mean()),
        float(sh_v.mean()),
        float(sh_v.std()),
        float(np.percentile(sh_v, 25)),
        float(np.percentile(sh_v, 50)),
        float(np.percentile(sh_v, 90)),
    ])

    far_keep = ~ndi.binary_dilation(m, iterations=10)
    far_mask = inner4 & far_keep & (x < 0.98)
    if int(far_mask.sum()) < 100:
        far_mask = interior
    fv = x[far_mask]
    far_sub = far_mask[1:-1, 1:-1, 1:-1]
    flxy = lap_xy[far_sub] if int(far_sub.sum()) > 20 else lxy
    flz = lap_z[far_sub] if int(far_sub.sum()) > 20 else lz
    far_feat = np.array([
        float(fv.mean()),
        float(fv.std()),
        float(np.percentile(fv, 25)),
        float(np.percentile(fv, 50)),
        float(np.percentile(fv, 75)),
        float(np.median(np.abs(flxy - np.median(flxy)))),
        float(np.median(np.abs(flz - np.median(flz)))),
    ])

    contrast_diff = np.nan
    contrast_eff = np.nan
    if int(m.sum()) > 0:
        ring = ndi.binary_dilation(m, iterations=4) & (~m) & fg & (x < 0.98)
        if int(ring.sum()) > 10:
            les_v = x[m]
            rng_v = x[ring]
            contrast_diff = float(np.median(les_v) - np.median(rng_v))
            contrast_eff = float(abs(contrast_diff) / max(float(rng_v.std()), 1e-4))

    return {
        "feats": [
            float(fg.mean()),
            float(vals.mean()),
            float(vals.std()),
            float(np.percentile(vals, 50)),
            float(np.percentile(vals, 99)),
            float(np.median(np.abs(lxy - np.median(lxy)))),
            float(np.median(np.abs(lz - np.median(lz)))),
        ],
        "shape_feat": shape_feat,
        "shell_feat": shell_feat,
        "far_feat": far_feat,
        "contrast_diff": contrast_diff,
        "contrast_eff": contrast_eff,
        "mask_voxels": int(m.sum()),
        "mask_outside_head": int((m & ~head).sum()),
    }


def _cv_region_auroc(X0: np.ndarray, X1: np.ndarray) -> float:
    if len(X0) == 0 or len(X1) == 0:
        return 0.5
    X = np.vstack([X0, X1])
    sd = X.std(0)
    keep = sd > 1e-7
    if not keep.any():
        return 0.5
    X = (X[:, keep] - X[:, keep].mean(0)) / sd[keep]
    y = np.r_[np.zeros(len(X0), dtype=int), np.ones(len(X1), dtype=int)]
    n_splits = min(5, int(np.bincount(y).min()))
    if n_splits < 2:
        return 0.5
    pr = cross_val_predict(
        LogisticRegression(C=0.2, max_iter=500),
        X,
        y,
        cv=StratifiedKFold(n_splits, shuffle=True, random_state=0),
        method="predict_proba",
    )[:, 1]
    return float(roc_auc_score(y, pr))


def _md5_one(p: str) -> tuple[str, str]:
    return hashlib.md5(np.load(p).tobytes()).hexdigest(), p


def _vol_stats_task(args: tuple[str, str, bool]) -> dict:
    return vol_stats(*args)


def audit_cache(cache: Path, dataset: str | None = None, json_out: Path | None = None) -> dict:
    """Audit a prepared 3D anomaly detection cache and optionally write JSON metrics."""
    dataset = dataset or cache.name.split("_")[0]
    train_all = sorted(p for p in glob.glob(str(cache / "train/*.npy")) if "cache_volumetric_" not in Path(p).name)
    n_train = int(0.9 * len(train_all))
    train_tr, train_val = train_all[:n_train], train_all[n_train:]
    test_norm = sorted(glob.glob(str(cache / "test/imgs/normal/*.npy")))
    abn_root = cache / "test/imgs/abnormal"
    test_abn_cats = sorted(p.name for p in abn_root.iterdir() if p.is_dir()) if abn_root.is_dir() else []
    test_abn_by_cat = {c: sorted(glob.glob(str(cache / f"test/imgs/abnormal/{c}/*.npy"))) for c in test_abn_cats}
    test_all = test_norm + [p for c in test_abn_cats for p in test_abn_by_cat[c]]

    print(f"=== Audit {cache} (dataset={dataset}) ===")
    print(f"counts: train={len(train_tr)} val={len(train_val)} test_normal={len(test_norm)} "
          + " ".join(f"{c}={len(ps)}" for c, ps in test_abn_by_cat.items()))

    ctx = mp.get_context("fork")
    hashes: dict[str, list[str]] = {}
    with ProcessPoolExecutor(8, mp_context=ctx) as pool:
        for h, p in pool.map(_md5_one, train_all + test_all, chunksize=16):
            hashes.setdefault(h, []).append(str(Path(p).relative_to(cache)))
    dups = [v for v in hashes.values() if len(v) > 1]
    print(f"1. duplicate groups: {len(dups)}")
    for d in dups[:10]:
        print("  ", d)

    audit_res: dict = {
        "cache": str(cache),
        "dataset": dataset,
        "counts": {
            "train": len(train_tr),
            "val": len(train_val),
            "test_normal": len(test_norm),
            **{c: len(ps) for c, ps in test_abn_by_cat.items()},
        },
        "n_duplicate_groups": len(dups),
        "duplicates": dups[:50],
    }

    manifest_p = cache / "split_manifest.json"
    if manifest_p.exists():
        mf = json.loads(manifest_p.read_text())
        print("2. manifest summary:", {k: v for k, v in mf.items() if k != "splits"})
        if "splits" in mf:
            pids = {s: {r["patient_id"] for r in recs} for s, recs in mf["splits"].items() if recs and "patient_id" in recs[0]}
            tr_p = pids.get("train_all", set())
            tn_p = pids.get("test_normal", set())
            ta_p = pids.get("test_abnormal", set())
            print(f"   patient overlaps: train&test_norm={len(tr_p & tn_p)} train&test_abn={len(tr_p & ta_p)} norm&abn={len(tn_p & ta_p)}")
            audit_res["patient_overlaps"] = {
                "train_test_normal": len(tr_p & tn_p),
                "train_test_abnormal": len(tr_p & ta_p),
                "normal_abnormal": len(tn_p & ta_p),
            }
            if tn_p and ta_p and mf["splits"].get("test_normal") and "center" in mf["splits"]["test_normal"][0]:
                from sklearn.preprocessing import OneHotEncoder
                c_tn = [[r["center"]] for r in mf["splits"]["test_normal"]]
                c_ta = [[r["center"]] for r in mf["splits"]["test_abnormal"]]
                enc = OneHotEncoder(sparse_output=False).fit(c_tn + c_ta)
                X_c = enc.transform(c_tn + c_ta)
                y_c = np.r_[np.zeros(len(c_tn)), np.ones(len(c_ta))]
                clf = LogisticRegression().fit(X_c, y_c)
                center_au = float(roc_auc_score(y_c, clf.predict_proba(X_c)[:, 1]))
                audit_res["center_shortcut_auroc"] = center_au
                print(f"   center shortcut AUROC (test normal vs test abnormal): {center_au:.4f}")
            tr_recs = mf["splits"].get("train_all", [])
            if tr_recs and "center" in tr_recs[0]:
                from collections import Counter
                n_tr_m = int(0.9 * len(tr_recs))
                c_tr90 = Counter(r["center"] for r in tr_recs[:n_tr_m])
                c_val10 = Counter(r["center"] for r in tr_recs[n_tr_m:])
                fold_cs = [dict(Counter(r["center"] for r in part)) for part in np.array_split(tr_recs[:n_tr_m], 5)]
                print(f"   train center balance: train_tr={dict(c_tr90)} train_val={dict(c_val10)}")
                print(f"   5-fold center counts: {fold_cs}")

    if test_all and train_all:
        with ProcessPoolExecutor(8, mp_context=ctx) as pool:
            T = np.stack(list(pool.map(pool_2x_vec, test_all, chunksize=16)))
            R = np.stack(list(pool.map(pool_2x_vec, train_all[::max(1, len(train_all) // 400)], chunksize=16)))
        corr_tr = (T @ R.T) / T.shape[1]
        audit_res["max_2x_corr_median"] = float(np.median(corr_tr.max(1)))
        audit_res["max_2x_corr_max"] = float(corr_tr.max())
        print(f"3. max 2x-pooled corr test vs train: median={audit_res['max_2x_corr_median']:.4f} max={audit_res['max_2x_corr_max']:.4f}")

    stat_names = ["fg_frac", "mean", "std", "p50", "p99", "lapMAD_xy", "lapMAD_z"]
    with ProcessPoolExecutor(8, mp_context=ctx) as pool:
        groups = {
            "train_tr": list(pool.map(_vol_stats_task, [(p, dataset, False) for p in train_tr], chunksize=8)),
            "train_val": list(pool.map(_vol_stats_task, [(p, dataset, False) for p in train_val], chunksize=8)),
            "test_normal": list(pool.map(_vol_stats_task, [(p, dataset, True) for p in test_norm], chunksize=8)),
        }
        for c in test_abn_cats:
            groups[f"test_{c}"] = list(pool.map(_vol_stats_task, [(p, dataset, True) for p in test_abn_by_cat[c]], chunksize=8))

    empty_abn, outside_abn, non_empty_norm = 0, 0, 0
    total_gt_vox, outside_gt_vox = 0, 0
    for r in groups["test_normal"]:
        if r["mask_voxels"] > 0:
            non_empty_norm += 1
    for c in test_abn_cats:
        for r in groups[f"test_{c}"]:
            total_gt_vox += r["mask_voxels"]
            outside_gt_vox += r["mask_outside_head"]
            if r["mask_voxels"] == 0:
                empty_abn += 1
            if r["mask_outside_head"] > 0:
                outside_abn += 1
    out_frac = outside_gt_vox / max(1, total_gt_vox)
    audit_res["mask_check"] = {
        "empty_abn": empty_abn,
        "outside_eval_head": outside_abn,
        "non_empty_norm": non_empty_norm,
        "gt_outside_fg_roi_frac": out_frac,
        "outside_gt_vox": outside_gt_vox,
        "total_gt_vox": total_gt_vox,
    }
    print(f"4. mask check: empty_abn={empty_abn} outside_eval_head={outside_abn} non_empty_norm={non_empty_norm} "
          f"gt_outside_fg_roi_frac={out_frac:.4f} ({outside_gt_vox}/{total_gt_vox})")

    print("5. texture/intensity medians [IQR]:")
    arrs = {k: np.array([r["feats"] for r in rs]) if rs else np.empty((0, len(stat_names))) for k, rs in groups.items()}
    for k, A in arrs.items():
        if len(A) == 0:
            continue
        print(f"   {k:22s} n={len(A):3d} " + " ".join(
            f"{nm}={np.median(A[:, j]):.4f}[{np.percentile(A[:, j], 25):.4f},{np.percentile(A[:, j], 75):.4f}]"
            for j, nm in enumerate(stat_names)))

    A_tn = arrs["test_normal"]
    A_ta = np.concatenate([arrs[f"test_{c}"] for c in test_abn_cats], axis=0) if test_abn_cats else np.empty((0, len(stat_names)))
    A_tr = arrs["train_tr"]
    A_tv = arrs["train_val"]
    shortcut_au = {}
    for title, G0, G1 in [
        ("test_normal vs test_abnormal", A_tn, A_ta),
        ("train_tr vs test_normal", A_tr, A_tn),
        ("train_tr vs train_val", A_tr, A_tv),
    ]:
        if len(G0) == 0 or len(G1) == 0:
            continue
        y = np.r_[np.zeros(len(G0)), np.ones(len(G1))]
        aucs = [float(roc_auc_score(y, np.r_[G0[:, j], G1[:, j]])) for j in range(len(stat_names))]
        shortcut_au[title] = dict(zip(stat_names, aucs, strict=True))
        print(f"6. shortcut AUROC ({title}): " + "  ".join(f"{nm}={u:.3f}" for nm, u in zip(stat_names, aucs)))
    audit_res["shortcut_auroc"] = shortcut_au

    # 7. 3-region CV-AUROC (shape_only, outer_shell, far_interior > 10 vox)
    abn_rs = [r for c in test_abn_cats for r in groups[f"test_{c}"]]
    region_cv = {}
    if groups["test_normal"] and abn_rs:
        for rk, label in [("shape_feat", "shape_only"), ("shell_feat", "outer_shell"), ("far_feat", "far_interior_gt10v")]:
            X0 = np.array([r[rk] for r in groups["test_normal"]])
            X1 = np.array([r[rk] for r in abn_rs])
            Xt = np.array([r[rk] for r in groups["train_tr"]]) if groups["train_tr"] else np.empty((0, X0.shape[1]))
            nv_a = _cv_region_auroc(X0, X1)
            tv_n = _cv_region_auroc(Xt, X0)
            region_cv[label] = {"norm_vs_abn": nv_a, "train_vs_norm": tv_n}
            print(f"7. region CV-AUROC ({label:18s}): norm_vs_abn={nv_a:.3f}  train_vs_norm={tv_n:.3f}")
    audit_res["region_cv_auroc"] = region_cv

    # 8. Local lesion contrast vs 4-voxel surrounding ring
    diffs = np.array([r["contrast_diff"] for r in abn_rs if np.isfinite(r["contrast_diff"])])
    effs = np.array([r["contrast_eff"] for r in abn_rs if np.isfinite(r["contrast_eff"])])
    if len(diffs) > 0:
        audit_res["lesion_contrast"] = {
            "median_diff": float(np.median(diffs)),
            "median_effect_size": float(np.median(effs)),
        }
        print(f"8. lesion vs ring contrast: median_diff={np.median(diffs):+.4f}  median_effect_size={np.median(effs):.3f}")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(audit_res, indent=2))
    return audit_res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Audit a prepared 3D anomaly detection cache.")
    p.add_argument("cache", type=Path, help="Prepared dataset cache directory")
    p.add_argument("dataset", nargs="?", default=None, help="Optional dataset name override")
    p.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path for structured audit results")
    args = p.parse_args(argv)
    audit_cache(args.cache, dataset=args.dataset, json_out=args.json_out)


if __name__ == "__main__":
    main()
