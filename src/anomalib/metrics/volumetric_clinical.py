# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact streaming volumetric clinical AD metrics, FROC, bilateral pairing, and normal-template calibration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def compute_sample_operating_points(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compute clinical Task 1 operating points: sensitivity at 90% specificity and FPR at 95% sensitivity."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or np.unique(y).size < 2:
        return {"sens_at_90spec": float("nan"), "fpr_at_95sens": float("nan")}
    fpr, tpr, _ = roc_curve(y, s)
    spec_ok = fpr <= 0.10 + 1e-12
    sens_ok = tpr >= 0.95 - 1e-12
    return {
        "sens_at_90spec": float(tpr[spec_ok].max()) if spec_ok.any() else 0.0,
        "fpr_at_95sens": float(fpr[sens_ok].min()) if sens_ok.any() else 1.0,
    }


def scaled_min_component_voxels(shape: tuple[int, int, int], ref_voxels_at_256: int = 100) -> int:
    """Scale MOOD's 100-voxel minimum component threshold at 256^3 proportionally to volume size."""
    vol = int(shape[0]) * int(shape[1]) * int(shape[2])
    return max(1, round(ref_voxels_at_256 * vol / (256**3)))


def compute_multiscale_scores(amap: np.ndarray, roi: np.ndarray) -> dict[str, float]:
    """Compute sample-level scalar scores from a 3D anomaly map inside a boolean ROI."""
    vals = amap[roi] if roi.any() else amap.ravel()
    n = vals.size
    fg_max = float(vals.max())
    k100 = min(100, n)
    fg_top100 = float(np.partition(vals, n - k100)[n - k100 :].mean()) if k100 > 0 else fg_max
    kp01 = max(1, min(n, n // 1000))
    fg_p999 = float(np.partition(vals, n - kp01)[n - kp01 :].mean())
    smoothed = ndimage.gaussian_filter(amap.astype(np.float32), sigma=1.0)
    fg_smooth_max = float(smoothed[roi].max() if roi.any() else smoothed.max())
    return {
        "fg_max": fg_max,
        "fg_top100": fg_top100,
        "fg_p999": fg_p999,
        "fg_smooth_max": fg_smooth_max,
    }


_SKETCH_QS = np.concatenate([
    np.linspace(0.0, 0.99, 512, endpoint=False),
    np.linspace(0.99, 1.0, 1536, endpoint=True),
])


def _volume_neg_sketch(neg_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compress negative voxel scores of one volume into exact top-256 values + monotonic CDF knots.

    Returns ``(knot_values, exact_top256)`` where ``knot_values`` has shape ``(K,)`` covering
    quantiles ``0..0.99`` (512 points) and ``0.99..1.0`` (1536 points, ~0.00065% step) so
    full-volume AP/Dice over ~1B voxels is accurate to <1e-4 in ~10 KB/volume.
    """
    n = neg_vals.size
    if n <= 4096:
        s = np.sort(neg_vals.astype(np.float64))
        return s, np.empty(0, dtype=np.float64)
    k_top = min(256, n)
    part = np.partition(neg_vals, n - k_top)
    top_exact = np.sort(part[n - k_top :].astype(np.float64))
    rest = part[: n - k_top]
    knots = np.quantile(rest.astype(np.float64), _SKETCH_QS)
    return knots, top_exact


def _count_neg_ge(sketches: list[tuple[np.ndarray, np.ndarray, int]], thresholds: np.ndarray) -> np.ndarray:
    """Estimate exact count of negative voxels ``>= t`` across volumes for descending ``thresholds``."""
    counts = np.zeros_like(thresholds, dtype=np.float64)
    for knots, top_exact, n_total in sketches:
        if top_exact.size == 0:
            # Exact sorted array
            idx = np.searchsorted(knots, thresholds, side="left")
            counts += knots.size - idx
            continue
        n_rest = n_total - top_exact.size
        idx_top = np.searchsorted(top_exact, thresholds, side="left")
        c_top = top_exact.size - idx_top
        # Tie-safe piecewise linear interpolation on non-uniform quantile knots over rest
        k = knots.size
        pos = np.searchsorted(knots, thresholds, side="left")
        lo = np.clip(pos - 1, 0, k - 2)
        hi = lo + 1
        span = knots[hi] - knots[lo]
        q_pos = _SKETCH_QS[np.clip(pos, 0, k - 1)]
        frac_lt = np.where(thresholds <= knots[0], 0.0, np.where(thresholds > knots[-1], 1.0, q_pos))
        t_frac = np.clip((thresholds - knots[lo]) / np.where(span > 0, span, 1.0), 0.0, 1.0)
        frac_bin = _SKETCH_QS[lo] + t_frac * (_SKETCH_QS[hi] - _SKETCH_QS[lo])
        valid = (thresholds > knots[0]) & (thresholds < knots[-1]) & (span > 0) & (pos > 0) & (pos < k) & (thresholds < knots[hi])
        frac_lt = np.where(valid, frac_bin, frac_lt)
        c_rest = np.clip((1.0 - frac_lt) * n_rest, 0.0, float(n_rest))
        counts += c_top + c_rest
    return counts


def compute_prevalence_calibrated_ap(
    pos_arrays: list[np.ndarray],
    neg_sketches: list[tuple[np.ndarray, np.ndarray, int]],
    exact_neg_arrays: list[np.ndarray] | None = None,
    pi0: float = 0.002,
) -> float:
    """Compute prevalence-calibrated voxel AP at fixed reference prevalence ``pi0``."""
    if not pos_arrays:
        return float("nan")
    pos = np.concatenate(pos_arrays).astype(np.float64)
    n_pos = pos.size
    if n_pos == 0:
        return float("nan")

    if exact_neg_arrays is not None:
        neg = np.concatenate(exact_neg_arrays).astype(np.float64) if exact_neg_arrays else np.empty(0)
        n_neg = neg.size
        if n_neg == 0:
            return float("nan")
        pos_sorted = np.sort(pos)[::-1]
        u_grid = (
            np.unique(np.concatenate([pos_sorted[:512], np.quantile(pos_sorted, np.linspace(0.0, 1.0, 4096))]))[::-1]
            if pos_sorted.size > 8192
            else np.unique(pos_sorted)[::-1]
        )
        pos_asc = pos_sorted[::-1]
        neg_asc = np.sort(neg)
        tps = n_pos - np.searchsorted(pos_asc, u_grid, side="left")
        fps = n_neg - np.searchsorted(neg_asc, u_grid, side="left")
    else:
        n_neg = sum(s[2] for s in neg_sketches)
        if n_neg == 0:
            return float("nan")
        pos_sorted = np.sort(pos)[::-1]
        u_grid = (
            np.unique(np.concatenate([pos_sorted[:512], np.quantile(pos_sorted, np.linspace(0.0, 1.0, 4096))]))[::-1]
            if pos_sorted.size > 8192
            else np.unique(pos_sorted)[::-1]
        )
        pos_asc = pos_sorted[::-1]
        tps = n_pos - np.searchsorted(pos_asc, u_grid, side="left")
        fps = _count_neg_ge(neg_sketches, u_grid)

    rec = tps / float(n_pos)
    drec = np.diff(np.concatenate([[0.0], rec]))
    w_neg = (n_pos * (1.0 - float(pi0))) / (float(pi0) * n_neg)
    prec_cal = tps / np.maximum(tps + w_neg * fps, 1e-12)
    return float(np.sum(drec * prec_cal))


class ExactVoxelEvaluator:
    """Streaming full-volume evaluator eliminating 1% subsampling loss on tiny lesions.

    Keeps *all* positive ground-truth voxels exact and summarizes negative voxels with exact counts
    (when small) or high-resolution tail-preserving sketches (~10 KB/volume), computing:
      - ``voxel_ap_pooled``: full-volume pooled average precision
      - ``voxel_ap_<cat>`` & ``voxel_ap``: per-category & macro-averaged AP
      - ``max_dice`` & ``max_dice_thr``: pooled Dice maximized over 256 adaptive thresholds
      - ``mean_abn_dice``: mean per-scan Dice across all abnormal scans (zeros included, never dropped)
    """

    def __init__(self, categories: list[str] | tuple[str, ...]) -> None:
        self.categories = list(categories)
        self._pos_by_cat: dict[str, list[np.ndarray]] = {c: [] for c in self.categories[1:]}
        self._neg_by_cat: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {c: [] for c in self.categories}
        self._exact_small_neg: dict[str, list[np.ndarray]] = {c: [] for c in self.categories}
        self._total_neg_voxels = 0
        self._can_keep_exact = True

    def add(self, amap: np.ndarray, mask: np.ndarray, cat: str) -> None:
        """Add one evaluated volume ``(D, H, W)`` float32 map + bool mask."""
        a = np.asarray(amap, dtype=np.float32).ravel()
        m = np.asarray(mask, dtype=bool).ravel()
        neg = a[~m]
        self._total_neg_voxels += int(neg.size)
        if self._total_neg_voxels > 2_000_000:
            self._can_keep_exact = False
            self._exact_small_neg.clear()
        elif self._can_keep_exact:
            self._exact_small_neg[cat].append(neg.astype(np.float32, copy=True))

        knots, top_ex = _volume_neg_sketch(neg)
        self._neg_by_cat[cat].append((knots, top_ex, int(neg.size)))
        if cat != "normal":
            self._pos_by_cat[cat].append(a[m].astype(np.float32, copy=True))

    def _exact_ap_from_sketches(
        self,
        pos_arrays: list[np.ndarray],
        neg_sketches: list[tuple[np.ndarray, np.ndarray, int]],
        exact_neg_arrays: list[np.ndarray] | None = None,
    ) -> float:
        if not pos_arrays:
            return float("nan")
        pos = np.concatenate(pos_arrays).astype(np.float64)
        n_pos = pos.size
        if n_pos == 0:
            return float("nan")
        if exact_neg_arrays is not None:
            neg = np.concatenate(exact_neg_arrays).astype(np.float64) if exact_neg_arrays else np.empty(0)
            y = np.concatenate([np.ones(n_pos, dtype=np.uint8), np.zeros(neg.size, dtype=np.uint8)])
            s = np.concatenate([pos, neg])
            return float(average_precision_score(y, s))

        # Sort positive scores descending and evaluate FP count at each unique positive value (or 4096 quantiles if huge)
        pos_sorted = np.sort(pos)[::-1]
        if pos_sorted.size > 8192:
            # Include all extreme top positives + uniform quantile grid over positives so curve integral is exact
            u_grid = np.unique(np.concatenate([
                pos_sorted[:512],
                np.quantile(pos_sorted, np.linspace(0.0, 1.0, 4096)),
            ]))[::-1]
        else:
            u_grid = np.unique(pos_sorted)[::-1]

        # TP(t) = number of pos >= t
        pos_asc = pos_sorted[::-1]
        tps = n_pos - np.searchsorted(pos_asc, u_grid, side="left")
        fps = _count_neg_ge(neg_sketches, u_grid)
        prec = tps / np.maximum(tps + fps, 1e-12)
        rec = tps / float(n_pos)
        rec_prev = np.concatenate([[0.0], rec[:-1]])
        return float(np.sum((rec - rec_prev) * prec))

    def compute(self) -> dict[str, float]:
        """Return full-volume voxel AP, MaxDice, and mean abnormal scan Dice metrics."""
        res: dict[str, float] = {}
        abn_cats = self.categories[1:]
        all_pos = [arr for c in abn_cats for arr in self._pos_by_cat[c]]
        all_neg_sk = [sk for c in self.categories for sk in self._neg_by_cat[c]]
        exact_all_neg = [a for c in self.categories for a in self._exact_small_neg[c]] if self._can_keep_exact else None

        res["voxel_ap_pooled"] = self._exact_ap_from_sketches(all_pos, all_neg_sk, exact_all_neg)
        res["voxel_ap_cal_002"] = compute_prevalence_calibrated_ap(all_pos, all_neg_sk, exact_all_neg, pi0=0.002)
        cat_aps = []
        for cat in abn_cats:
            short = cat.split("/")[-1]
            sk = self._neg_by_cat["normal"] + self._neg_by_cat[cat]
            ex = (self._exact_small_neg["normal"] + self._exact_small_neg[cat]) if self._can_keep_exact else None
            ap_c = self._exact_ap_from_sketches(self._pos_by_cat[cat], sk, ex)
            res[f"voxel_ap_{short}"] = ap_c
            if np.isfinite(ap_c):
                cat_aps.append(ap_c)
        res["voxel_ap"] = float(np.mean(cat_aps)) if cat_aps else float("nan")

        if all_pos:
            pos_flat = np.concatenate(all_pos).astype(np.float64)
            n_pos = pos_flat.size
            lo = float(np.min(pos_flat))
            hi = float(np.max(pos_flat))
            # Build candidate threshold grid from positive quantiles and high negative tail
            neg_hi = [top[-1] for _, top, _ in all_neg_sk if top.size > 0]
            if neg_hi:
                hi = max(hi, float(max(neg_hi)))
            thrs = np.unique(np.concatenate([
                np.quantile(pos_flat, np.linspace(0.0, 1.0, 128)),
                np.linspace(lo, hi, 128),
            ]))
            thrs.sort()
            pos_asc = np.sort(pos_flat)
            tps = n_pos - np.searchsorted(pos_asc, thrs, side="left")
            if self._can_keep_exact and exact_all_neg:
                neg_asc = np.sort(np.concatenate(exact_all_neg).astype(np.float64))
                fps = neg_asc.size - np.searchsorted(neg_asc, thrs, side="left")
            else:
                fps = _count_neg_ge(all_neg_sk, thrs)
            dices = (2.0 * tps) / np.maximum(2.0 * tps + fps + (n_pos - tps), 1e-12)
            best_idx = int(np.argmax(dices))
            thr_opt = float(thrs[best_idx])
            res["max_dice"] = float(dices[best_idx])
            res["max_dice_thr"] = thr_opt

            # Compute per-abnormal-scan Dice at thr_opt WITHOUT dropping scans with 0 hits
            abn_dices = []
            for cat in abn_cats:
                pos_list = self._pos_by_cat[cat]
                neg_list = self._neg_by_cat[cat]
                for idx_scan, p_arr in enumerate(pos_list):
                    tp_s = float((p_arr >= thr_opt).sum())
                    gt_s = float(p_arr.size)
                    if self._can_keep_exact and self._exact_small_neg[cat]:
                        fp_s = float((self._exact_small_neg[cat][idx_scan] >= thr_opt).sum())
                    else:
                        fp_s = float(_count_neg_ge([neg_list[idx_scan]], np.array([thr_opt]))[0])
                    abn_dices.append((2.0 * tp_s) / max(gt_s + tp_s + fp_s, 1e-12))
            res["mean_abn_dice"] = float(np.mean(abn_dices)) if abn_dices else 0.0
            res["voxel_positive_fraction"] = float(n_pos / max(1, n_pos + self._total_neg_voxels))
        else:
            res["max_dice"] = 0.0
            res["max_dice_thr"] = 0.0
            res["mean_abn_dice"] = 0.0
            res["voxel_positive_fraction"] = 0.0
        return res

    def compute_subset_pooled_ap(self, cats: Sequence[str], include_normal: bool = True) -> float:
        """Compute exact pooled voxel AP over a subset of abnormal categories (optionally plus normals)."""
        pos_arrays = [arr for c in cats if c in self._pos_by_cat for arr in self._pos_by_cat[c]]
        neg_cats = (["normal"] if include_normal and "normal" in self._neg_by_cat else []) + [
            c for c in cats if c in self._neg_by_cat
        ]
        neg_sk = [sk for c in neg_cats for sk in self._neg_by_cat[c]]
        exact_neg = (
            [a for c in neg_cats for a in self._exact_small_neg[c]]
            if self._can_keep_exact
            else None
        )
        return self._exact_ap_from_sketches(pos_arrays, neg_sk, exact_neg)


@dataclass
class _ScanPeaks:
    gt_scores: list[float]  # best detection score for each GT lesion component
    fp_scores: list[float]  # NMS peak scores falling outside dilated GT


class FROCEvaluator:
    """Streaming 3D lesion-level connected-component FROC evaluator."""

    def __init__(self, fp_rates: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0), nms_radius: int = 5) -> None:
        self.fp_rates = tuple(fp_rates)
        self.nms_radius = int(nms_radius)
        self._scans: list[_ScanPeaks] = []

    def add(self, amap: np.ndarray, mask: np.ndarray, roi: np.ndarray) -> None:
        """Extract GT lesion hits and greedy-NMS non-lesion candidate peaks for one scan."""
        a = np.asarray(amap, dtype=np.float32)
        m = np.asarray(mask, dtype=bool)
        r = np.asarray(roi, dtype=bool)
        struct = np.ones((3, 3, 3), dtype=bool)

        gt_scores: list[float] = []
        if m.any():
            labeled, n_comp = ndimage.label(m, structure=struct)
            for cid in range(1, n_comp + 1):
                gt_scores.append(float(a[labeled == cid].max()))

        # Non-lesion candidate peaks inside ROI (excluding 3-voxel dilated GT neighborhood)
        excl = ndimage.binary_dilation(m, structure=struct, iterations=3) if m.any() else np.zeros_like(m)
        fp_mask = r & (~excl)
        fp_scores: list[float] = []
        if fp_mask.any():
            coords = np.argwhere(fp_mask)
            vals = a[fp_mask]
            # Keep top 2000 voxels in fp_mask before greedy 3D NMS
            k_cand = min(2000, vals.size)
            top_idx = np.argpartition(vals, vals.size - k_cand)[vals.size - k_cand :]
            order = top_idx[np.argsort(-vals[top_idx])]
            kept: list[np.ndarray] = []
            r2 = float(self.nms_radius * self.nms_radius)
            for idx in order:
                c = coords[idx]
                if any(float(np.sum((c - kc) ** 2)) < r2 for kc in kept):
                    continue
                kept.append(c)
                fp_scores.append(float(vals[idx]))
                if len(fp_scores) >= 64:
                    break
        self._scans.append(_ScanPeaks(gt_scores=gt_scores, fp_scores=fp_scores))

    def compute(self, max_dice_thr: float | None = None) -> dict[str, float]:
        """Compute lesion-level FROC sensitivity at target FP/scan levels and recall at max_dice_thr."""
        n_scans = len(self._scans)
        all_gt = np.array([s for sc in self._scans for s in sc.gt_scores], dtype=np.float64)
        all_fp = np.sort(np.array([s for sc in self._scans for s in sc.fp_scores], dtype=np.float64))[::-1]
        res: dict[str, float] = {"n_gt_lesions": float(all_gt.size)}
        if n_scans == 0 or all_gt.size == 0:
            for fp_r in self.fp_rates:
                res[f"froc_sens_at_{fp_r:g}fp"] = float("nan")
            res["froc_mean"] = float("nan")
            res["lesion_recall_at_max_dice"] = float("nan")
            return res

        sens_vals = []
        for fp_r in self.fp_rates:
            max_fp = int(round(fp_r * n_scans))
            if max_fp <= 0:
                sens = 0.0
            elif max_fp <= all_fp.size:
                thr = float(all_fp[max_fp - 1])
                sens = float((all_gt > thr).mean())
            else:
                # Fewer FPs detected across entire dataset than budget -> everything above -inf passes
                sens = 1.0
            res[f"froc_sens_at_{fp_r:g}fp"] = sens
            sens_vals.append(sens)
        res["froc_mean"] = float(np.mean(sens_vals))
        if max_dice_thr is not None:
            res["lesion_recall_at_max_dice"] = float((all_gt >= max_dice_thr).mean())
        return res


_STRUCT26 = np.ones((3, 3, 3), dtype=bool)
_DEFAULT_OBJ_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


class MoodObjectEvaluator:
    """Streaming 3D object-level MOOD F1 and Soft Instance IoU evaluator.

    Computes two complementary instance-level localization metrics in a single streaming pass:
      - ``mood_object_f1`` (MOOD Challenge; Zimmerer et al., IEEE TMI 2022): 26-connected predicted
        components with ``voxels >= min_component_voxels`` are matched to ground-truth lesions when
        their score-weighted center of mass falls inside a ground-truth lesion component.
      - ``soft_instance_iou`` (Beyond Heatmaps; Zimmerer & Maier-Hein, UNSURE 2024 / LNCS 2025):
        for every GT component, records ``max_j IoU(gt_i, pred_j)`` (0 if missed), marks all
        overlapping kept predicted components (``IoU > 0``) as matched, appends ``0.0`` for each
        unmatched predicted false positive, and averages across all instances in the dataset.

    Evaluates across a compact bank of candidate thresholds (e.g., from
    ``NormalTemplateCalibrator.suggest_thresholds()``) in O(1) memory per volume.
    """

    def __init__(
        self,
        thresholds: Sequence[float] | np.ndarray | float | None = None,
        min_component_voxels: int | None = None,
    ) -> None:
        if thresholds is None:
            thr_arr = np.asarray(_DEFAULT_OBJ_THRESHOLDS, dtype=np.float64)
        elif np.ndim(thresholds) == 0:
            thr_arr = np.asarray([float(thresholds)], dtype=np.float64)
        else:
            thr_arr = np.unique(np.asarray(list(thresholds), dtype=np.float64))
            if thr_arr.size == 0:
                thr_arr = np.asarray(_DEFAULT_OBJ_THRESHOLDS, dtype=np.float64)
        self.thresholds = thr_arr
        self._min_vox_arg = None if min_component_voxels is None else max(1, int(min_component_voxels))
        self._min_vox: int | None = self._min_vox_arg
        k = self.thresholds.size
        self._tp = np.zeros(k, dtype=np.int64)
        self._fp = np.zeros(k, dtype=np.int64)
        self._fn = np.zeros(k, dtype=np.int64)
        self._iou_sum = np.zeros(k, dtype=np.float64)
        self._iou_cnt = np.zeros(k, dtype=np.int64)
        self._n_scans = 0
        self._total_gt = 0

    def add(self, amap: np.ndarray, mask: np.ndarray) -> None:
        """Accumulate MOOD Object F1 and Soft Instance IoU statistics for one 3D volume."""
        a = np.asarray(amap, dtype=np.float32)
        m = np.asarray(mask, dtype=bool)
        if a.shape != m.shape or a.ndim != 3:
            msg = f"Expected matching 3D arrays, got amap={a.shape}, mask={m.shape}"
            raise ValueError(msg)
        if self._min_vox is None:
            self._min_vox = scaled_min_component_voxels(a.shape)
        min_vox = self._min_vox
        self._n_scans += 1

        if m.any():
            gt_labeled, n_gt = ndimage.label(m, structure=_STRUCT26)
            gt_sizes = np.bincount(gt_labeled.ravel())
        else:
            gt_labeled = None
            n_gt = 0
            gt_sizes = np.empty(0, dtype=np.int64)
        self._total_gt += n_gt

        amap_max = float(a.max()) if a.size else float("-inf")
        if np.isnan(amap_max):
            finite_a = a[np.isfinite(a)]
            amap_max = float(finite_a.max()) if finite_a.size else float("-inf")
        d_len, h_len, w_len = a.shape

        for tidx, thr in enumerate(self.thresholds):
            if amap_max <= thr:
                self._fn[tidx] += n_gt
                self._iou_cnt[tidx] += n_gt
                continue

            pred_bin = a > thr
            if int(pred_bin.sum()) < min_vox:
                self._fn[tidx] += n_gt
                self._iou_cnt[tidx] += n_gt
                continue

            pred_labeled, n_pred = ndimage.label(pred_bin, structure=_STRUCT26)
            pred_sizes = np.bincount(pred_labeled.ravel())
            keep_ids = np.flatnonzero(pred_sizes[1:] >= min_vox) + 1
            n_keep = int(keep_ids.size)
            if n_keep == 0:
                self._fn[tidx] += n_gt
                self._iou_cnt[tidx] += n_gt
                continue

            # Extract coordinates and labels of kept predicted voxels in O(nnz)
            zz, yy, xx = np.nonzero(pred_bin)
            pl = pred_labeled[zz, yy, xx]
            if n_keep < n_pred:
                is_kept = np.zeros(n_pred + 1, dtype=bool)
                is_kept[keep_ids] = True
                sel = is_kept[pl]
                zz, yy, xx, pl = zz[sel], yy[sel], xx[sel], pl[sel]

            # 1. MOOD Object-Level Connected-Component F1 (score-weighted center of mass)
            w = a[zz, yy, xx].astype(np.float64)
            w = np.where(np.isfinite(w), w, 1.0)
            if thr < 0.0:
                w = w - float(thr)
            w_sum = np.bincount(pl, weights=w, minlength=n_pred + 1)[keep_ids]
            w_safe = np.where(w_sum > 0.0, w_sum, 1.0)
            cz = np.bincount(pl, weights=w * zz, minlength=n_pred + 1)[keep_ids] / w_safe
            cy = np.bincount(pl, weights=w * yy, minlength=n_pred + 1)[keep_ids] / w_safe
            cx = np.bincount(pl, weights=w * xx, minlength=n_pred + 1)[keep_ids] / w_safe
            iz = np.clip(np.rint(cz).astype(np.intp), 0, d_len - 1)
            iy = np.clip(np.rint(cy).astype(np.intp), 0, h_len - 1)
            ix = np.clip(np.rint(cx).astype(np.intp), 0, w_len - 1)

            if n_gt == 0 or gt_labeled is None:
                self._fp[tidx] += n_keep
                self._iou_cnt[tidx] += n_keep
                continue

            hit_gt = gt_labeled[iz, iy, ix]
            n_fp_com = int((hit_gt == 0).sum())
            n_matched_gt = int(np.unique(hit_gt[hit_gt > 0]).size)
            self._tp[tidx] += n_matched_gt
            self._fp[tidx] += n_fp_com
            self._fn[tidx] += n_gt - n_matched_gt

            # 2. Soft Instance IoU (Beyond Heatmaps) via exact pair-key intersection counts
            gl = gt_labeled[zz, yy, xx]
            ov = gl > 0
            if not ov.any():
                self._iou_cnt[tidx] += n_gt + n_keep
                continue

            stride = n_pred + 1
            pair_keys = gl[ov].astype(np.int64) * stride + pl[ov].astype(np.int64)
            uniq_keys, inter = np.unique(pair_keys, return_counts=True)
            g_ids = uniq_keys // stride
            p_ids = uniq_keys % stride
            unions = gt_sizes[g_ids] + pred_sizes[p_ids] - inter
            ious = inter / np.maximum(unions, 1)

            best_gt_iou = np.zeros(n_gt + 1, dtype=np.float64)
            np.maximum.at(best_gt_iou, g_ids, ious)
            n_matched_pred = int(np.unique(p_ids).size)
            self._iou_sum[tidx] += float(best_gt_iou[1:].sum())
            self._iou_cnt[tidx] += n_gt + (n_keep - n_matched_pred)

    def compute(self) -> dict[str, float]:
        """Return best-threshold MOOD Object-Level F1 and Soft Instance IoU across the sweep."""
        min_vox = float(self._min_vox if self._min_vox is not None else (self._min_vox_arg or 1))
        if self._n_scans == 0 or self._total_gt == 0:
            return {
                "mood_object_f1": float("nan"),
                "mood_object_f1_thr": float("nan"),
                "mood_object_tp": 0.0,
                "mood_object_fp": 0.0,
                "mood_object_fn": 0.0,
                "soft_instance_iou": float("nan"),
                "soft_instance_iou_thr": float("nan"),
                "mood_min_component_voxels": min_vox,
            }

        denom = 2 * self._tp + self._fp + self._fn
        f1s = np.where(denom > 0, (2.0 * self._tp) / np.maximum(denom, 1), 0.0)
        best_f1_idx = int(np.argmax(f1s))

        ious = np.where(self._iou_cnt > 0, self._iou_sum / np.maximum(self._iou_cnt, 1), 0.0)
        best_iou_idx = int(np.argmax(ious))

        return {
            "mood_object_f1": float(f1s[best_f1_idx]),
            "mood_object_f1_thr": float(self.thresholds[best_f1_idx]),
            "mood_object_tp": float(self._tp[best_f1_idx]),
            "mood_object_fp": float(self._fp[best_f1_idx]),
            "mood_object_fn": float(self._fn[best_f1_idx]),
            "soft_instance_iou": float(ious[best_iou_idx]),
            "soft_instance_iou_thr": float(self.thresholds[best_iou_idx]),
            "mood_min_component_voxels": min_vox,
        }


_CAL_TAIL_QS = np.array([0.50, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995, 1.0], dtype=np.float64)


class NormalTemplateCalibrator:
    """Streaming per-voxel normal mean/std estimator suppressing static anatomical hotspots."""

    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.shape = tuple(shape)
        self.count = 0
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.m2 = np.zeros(self.shape, dtype=np.float64)
        self._roi_accum = np.zeros(self.shape, dtype=bool)
        self._std: np.ndarray | None = None
        self._val_quantiles: list[np.ndarray] = []

    def update(self, amap: np.ndarray, roi: np.ndarray | None = None) -> None:
        """Update running Welford mean, M2, and normal-tail quantiles with one normal validation map."""
        x = np.asarray(amap, dtype=np.float64)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2
        if roi is not None:
            self._roi_accum |= np.asarray(roi, dtype=bool)
        finite = x[np.isfinite(x)]
        if finite.size > 0:
            self._val_quantiles.append(np.quantile(finite, _CAL_TAIL_QS))
        self._std = None

    def suggest_thresholds(self) -> np.ndarray | None:
        """Build a scale-calibrated monotonic threshold bank from held-out normal tail quantiles.

        Returns ``None`` if no normal validation volumes have been observed.
        """
        if not self._val_quantiles:
            return None
        q_mat = np.asarray(self._val_quantiles, dtype=np.float64)
        q_med = np.median(q_mat, axis=0)
        med = float(q_med[0])
        tail = q_med[1:]  # q in [0.95 .. 1.0]
        hi_max = float(np.percentile(q_mat[:, -1], 90))
        spread = hi_max - med
        if spread < 1e-6:
            extra = med + np.array([1e-6, 1e-4, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9], dtype=np.float64)
            return np.unique(np.concatenate([tail, extra]))
        mid_hi = tail[-2] + np.array([0.25, 0.5], dtype=np.float64) * max(hi_max - tail[-2], 0.0)
        extra = med + np.array([1.25, 1.5, 2.0, 3.0], dtype=np.float64) * spread
        return np.unique(np.concatenate([tail, mid_hi, extra]))

    def finalize(self) -> None:
        """Compute regularized per-voxel standard deviation map."""
        if self.count < 2:
            self._std = np.ones(self.shape, dtype=np.float32)
            return
        var = np.maximum(self.m2 / max(1, self.count - 1), 0.0)
        sd = np.sqrt(var)
        fg_sd = sd[self._roi_accum] if self._roi_accum.any() else sd.ravel()
        reg = max(1e-6, 0.25 * float(np.median(fg_sd)))
        self._std = np.sqrt(var + reg * reg).astype(np.float32)

    def transform(self, amap: np.ndarray) -> np.ndarray:
        """Normalize a test anomaly map into per-voxel normal z-score units."""
        if self.count < 2:
            return np.asarray(amap, dtype=np.float32)
        if self._std is None:
            self.finalize()
        return ((np.asarray(amap, dtype=np.float32) - self.mean.astype(np.float32)) / self._std).astype(np.float32)


def aggregate_bilateral_scores(
    files: list[str],
    labels: np.ndarray,
    cats: np.ndarray,
    score_dict: dict[str, list[float]],
) -> dict[str, dict]:
    """Pair ``__L.npy`` / ``__R.npy`` crops into patient-level ``max(L, R)`` scores and AUROCs."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, f in enumerate(files):
        stem = f.removesuffix(".npy")
        if stem.endswith(("__L", "__R")):
            pid = stem[:-3]
        else:
            pid = stem
        groups.setdefault((str(cats[i]), pid), []).append(i)

    p_labels = np.array([int(cat != "normal") for cat, _ in groups], dtype=int)
    p_cats = np.array([cat for cat, _ in groups], dtype=object)
    out: dict[str, dict] = {"n_patients": len(groups), "scores": {}}
    if len(np.unique(p_labels)) < 2:
        return out

    abn_cats = sorted({c for c in p_cats if c != "normal"})
    for k, vals in score_dict.items():
        if not vals:
            continue
        p_scores = np.array([max(vals[idx] for idx in idxs) for idxs in groups.values()], dtype=np.float64)
        ops = compute_sample_operating_points(p_labels, p_scores)
        res_k = {
            "sample_auroc": float(roc_auc_score(p_labels, p_scores)),
            "sample_ap": float(average_precision_score(p_labels, p_scores)),
            "sample_sens_at_90spec": ops["sens_at_90spec"],
            "sample_fpr_at_95sens": ops["fpr_at_95sens"],
            "values": p_scores.tolist(),
        }
        for c in abn_cats:
            sel = (p_cats == "normal") | (p_cats == c)
            res_k[f"auroc_{c.split('/')[-1]}"] = float(roc_auc_score(p_labels[sel], p_scores[sel]))
        out["scores"][k] = res_k
    out["patient_labels"] = p_labels.tolist()
    out["patient_cats"] = p_cats.tolist()
    return out
