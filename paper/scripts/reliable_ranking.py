"""Ranking of all MOOD3D methods with uncertainty from both the test set and repeated training runs.

Every entry (method x encoder, or an own-network method) has 1-3 training runs, each with per-volume scores on the
same test volumes (scores.json). One bootstrap replicate resamples the normal volumes and, per category, the
anomalous volumes (paired across all entries), and resamples each entry's runs; the entry's value is its mean
ROC-AUC over the drawn runs. From 2000 replicates: 95% CIs, rank intervals, and P(row beats column).
toy_val is dropped (its volumes are copies of 10 "toy" volumes), so 50 normal + 250 anomalous volumes remain.

Training budget: runs at k times an entry's epoch budget live in <variant>_budget<k>x[_repK]. Each entry is ranked
at its best budget (highest mean ROC-AUC over runs), chosen again inside every bootstrap replicate, so the intervals
include the choice; "selection_bias" is the bootstrap estimate of what picking the best budget on the test set adds.
Only budgets with the entry's full number of runs compete (a 1-run budget does not race a 3-run one).

AUROC with multiplicities is w_n @ P @ w_a / (n m), where P[i, j] = 1[a_j > n_i] + 0.5 * 1[a_j == n_i] and w are
the bootstrap counts, so one matrix product per run covers all replicates.

Usage: python reliable_ranking.py RUNS_ROOT OUT.json [KEY]   (RUNS_ROOT holds <variant>[_repK]/<method>/scores.json;
KEY: "scores_fg" = map maximum inside the head (default, the main protocol), "scores" = each method's own score,
"scores_loc" = object level: per anomalous volume the ROC-AUC of the map inside the object vs the rest of the head
(norm_score.py); an entry's value is then the mean over objects instead of the ROC-AUC against the normal volumes),
"voxel" = voxel level: voxel AP as in evaluate() (the 1% voxel subsample of the normal volumes + one category's volumes;
overall = mean over categories), from per-volume histograms of the map values (voxhist.py, voxhist.npz next to scores.json),
"scores_t2" = MOOD task 2 (object level, task2_2026.py): per anomalous volume [tp, fn, fp]; F1 = 2 tp / (2 tp + fn + fp)
summed over the volumes (overall: all categories pooled, as MOOD)
"""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# MOOD3D_CATS=toy,toy_val,... for the regenerated 2026 test set (toy_val is independent there)
CATS = os.environ.get("MOOD3D_CATS", "toy,toy_harder,remove,pixelshuffle,animals").split(",")
# MOOD3D_EXTRA=animals_larger: categories reported per category but left out of the overall ROC-AUC and budget choice
EXTRA = [c for c in os.environ.get("MOOD3D_EXTRA", "").split(",") if c]
OWN = ("cddpm", "reconae", "selfsupad", "manytasks")
# MOOD3D_SCALED=1: the feature-scale-affected methods' Primus/ResEnc-L entries use their --match-scale runs (layers rescaled
# to pretrained SPECTRE's feature std; <variant>_scaled...), decided before their results; default: the unscaled runs
SCALED = os.environ.get("MOOD3D_SCALED") == "1"
SCALE_AFFECTED = {"padim3d", "supersimplenet3d", "cflow3d", "cfa3d", "ganomaly3d", "dsr3d", "uninet3d", "csflow3d"}
# MOOD3D_ES=1: no budget is chosen on the test set. Entries trained with early stopping on the synthetic validation
# set (<variant>_es...) use those runs instead of their fixed budgets; entries with several fixed budgets take the one
# with the best mean validation ROC-AUC (val.json from `run_mood3d.py valscore`). Without validation scores the
# test-set choice remains ("selected_by": "test").
ES = os.environ.get("MOOD3D_ES") == "1"
B = 2000
KEY = sys.argv[3] if len(sys.argv) > 3 else "scores_fg"
OBJECT, VOXEL, TASK2 = KEY == "scores_loc", KEY == "voxel", KEY == "scores_t2"


def load(root: Path) -> dict:
    """{entry: {budget: [run, ...]}}, run = (scores, cats, ...) restricted to normal + CATS, in one volume order."""
    runs = defaultdict(lambda: defaultdict(list))
    for f in sorted(root.glob("*/*/scores.json")):
        variant, method = f.parent.parent.name, f.parent.name
        v = re.fullmatch(r"(spectre|primus|resencl)128_smooth0\.7(_scaled)?(_es(?:64)?)?(?:_budget(\d+)x)?(?:_rep\d+)?", variant)
        if v and bool(v[2]) != (SCALED and method in SCALE_AFFECTED and v[1] != "spectre"):
            continue  # scaled runs only where MOOD3D_SCALED selects them, and then instead of the unscaled ones
        if "_fold" in method or not v or (v[3] and not ES) or not f.with_name("metrics.json").exists():
            continue  # ensemble parts; other variants (256^3, train-only smoothing, batch 8); crashed runs
        if v[3] == "_es" and (root / variant.replace("_es", "_es64", 1) / method / "scores.json").exists():
            continue  # a run that reached the 16x cap, replaced by its rerun with the 64x cap
        d = json.loads(f.read_text())
        cats = np.array([c.split("/")[-1] for c in d["cats"]])
        keep = np.isin(cats, ["normal", *CATS, *EXTRA])
        names = np.array(d.get("files", [f"{c}{i}" for i, c in enumerate(cats)]))[keep]
        encoder = "own" if method.startswith(OWN) or method.endswith("_scratch") else variant.split("128")[0]
        vap = json.loads(f.with_name("metrics.json").read_text()).get("voxel_ap") if f.with_name("metrics.json").exists() else None
        vals = np.load(f.with_name("voxhist.npz"))["h"][keep] if VOXEL else np.array(d[KEY])[keep]
        m = json.loads(f.with_name("metrics.json").read_text())  # validation ROC-AUC: best check (ES) or valscore
        val = m["val_auroc"] if "val_auroc" in m else \
            json.loads(f.with_name("val.json").read_text())["auroc"] if f.with_name("val.json").exists() else None
        runs[f"{method}|{encoder}"][0 if v[3] else int(v[4] or 1)].append(  # budget 0 = early-stopped
            (vals, cats[keep], names, d.get("heldout"), None if VOXEL else vap, val, f.parent))
    order = next(iter(next(iter(runs.values())).values()))[0][2]
    for entry, budgets in runs.items():
        for r in (r for rs in budgets.values() for r in rs):
            assert (r[2] == order).all(), f"{entry}: volumes differ from the first entry's"
    return runs


def main(root: Path, out: Path) -> None:
    runs = load(root)
    entries = sorted(runs)
    cats = next(iter(next(iter(runs.values())).values()))[0][1]
    normal = np.flatnonzero(cats == "normal")
    groups = {c: np.flatnonzero(cats == c) for c in CATS + EXTRA}
    rng = np.random.default_rng(0)
    w_n = np.stack([np.bincount(rng.integers(0, len(normal), len(normal)), minlength=len(normal)) for _ in range(B)])
    w_c = {c: np.stack([np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g)) for _ in range(B)])
           for c, g in groups.items()}
    w_a = np.concatenate([w_c[c] for c in CATS], axis=1)
    anomalous = np.concatenate([groups[c] for c in CATS])

    def auc(s: np.ndarray, idx: np.ndarray, w: np.ndarray | None) -> np.ndarray:
        """Bootstrap AUROCs (or the point value if w is None) of normal vs the volumes idx."""
        if TASK2:  # F1 from the (weighted) sums of tp, fn, fp over the volumes idx
            tp, fn, fp = (s[idx].sum(0) if w is None else w @ s[idx]).T
            return 2 * tp / np.maximum(2 * tp + fn + fp, 1e-9)
        if VOXEL:  # voxel AP over the voxels of the normal volumes + the volumes idx; overall: mean over CATS
            if idx is anomalous:
                return np.mean([auc(s, groups[c], None if w is None else w_c[c]) for c in CATS], 0)
            p, n, nn = s[idx, :, 0].astype(float), s[idx, :, 1].astype(float), s[normal, :, 1].astype(float)
            p, n = (p.sum(0)[None], (n.sum(0) + nn.sum(0))[None]) if w is None else (w @ p, w @ n + w_n @ nn)
            p, n = p[:, ::-1], n[:, ::-1]  # bins ascending in score -> from the top
            cp, cn = np.cumsum(p, 1), np.cumsum(n, 1)
            ap = (p * cp / np.maximum(cp + cn, 1e-9)).sum(1) / p.sum(1)
            return ap[0] if w is None else ap
        if OBJECT:  # mean object-level value over the volumes idx (objects without a sampled voxel left out)
            v = s[idx]
            ok = ~np.isnan(v)
            return v[ok].mean() if w is None else (w @ np.nan_to_num(v)) / (w @ ok)
        p = (s[idx][None] > s[normal][:, None]) + 0.5 * (s[idx][None] == s[normal][:, None])
        if w is None:
            return p.mean()
        return np.einsum("bi,ij,bj->b", w_n, p, w) / (len(normal) * len(idx))

    res, boot = {}, {}
    for e in entries:
        rb = {0: runs[e][0]} if 0 in runs[e] else runs[e]  # early-stopped runs replace the fixed budgets
        n_full = max(len(rs) for rs in rb.values())
        cand, per_runs, picks, points = {}, {}, {}, {}
        for b, rs in sorted(rb.items()):
            points[b] = [auc(r[0], anomalous, None) for r in rs]
            if len(rs) == n_full:  # only fully repeated budgets compete
                per_runs[b] = np.stack([auc(r[0], anomalous, w_a) for r in rs])  # runs x B
                picks[b] = rng.integers(0, len(rs), (B, len(rs)))  # resample runs
                cand[b] = per_runs[b][picks[b], np.arange(B)[:, None]].mean(1)
        vsc = {b: [r[5] for r in rb[b] if r[5] is not None] for b in rb}  # runs without a checkpoint lack one
        if ES and len(cand) > 1 and all(vsc[b] for b in cand):
            best, by = max(cand, key=lambda b: np.mean(vsc[b])), "validation"
        else:
            best = max(cand, key=lambda b: np.mean(points[b]))
            by = "early stopping" if best == 0 else "test" if len(cand) > 1 else "single budget"
        # Clean selected-budget bootstrap distribution (used for CI, rank_ci, and p_beats so #1 never has p_beats < 0.5 vs #2)
        boot[e] = cand[best]
        sel_boot = np.max(np.stack(list(cand.values())), 0) if len(cand) > 1 else cand[best]
        rs, per_run, pick, point = rb[best], per_runs[best], picks[best], points[best]
        res[e] = {"runs": len(rs), "budget": best, "auroc": float(np.mean(point)), "auroc_runs": [float(x) for x in point],
                  "budgets": {b: {"runs": len(points[b]), "auroc": float(np.mean(points[b])),
                                  "val_auroc": float(np.mean(vsc[b])) if vsc[b] else None} for b in points},
                  "selected_by": by, "val_auroc": float(np.mean(vsc[best])) if vsc[best] else None,
                  "selection_bias": float(sel_boot.mean() - np.mean(point)) if len(cand) > 1 else 0.0,
                  "selection_ci": [float(x) for x in np.percentile(sel_boot, [2.5, 97.5])] if len(cand) > 1 else None,
                  "ci": [float(x) for x in np.percentile(boot[e], [2.5, 97.5])],
                  "test_sd": float(per_run.std(1).mean()), "run_sd": float(np.std(point, ddof=1)) if len(rs) > 1 else None}
        for c in CATS + EXTRA:
            pc = np.stack([auc(r[0], groups[c], w_c[c]) for r in rs])[pick, np.arange(B)[:, None]].mean(1)
            res[e][f"auroc_{c}"] = float(np.mean([auc(r[0], groups[c], None) for r in rs]))
            res[e][f"ci_{c}"] = [float(x) for x in np.percentile(pc, [2.5, 97.5])]
        vap = [r[4] for r in rs if r[4] is not None]
        res[e]["voxel_ap"] = float(np.mean(vap)) if vap else None  # mean over categories, then over runs
        held = [r[3] for r in rs if r[3]] if KEY == "scores" else []  # held-out scores exist for the own score only
        if held:  # do the held-out training volumes score like the official normal test volumes? (0.5 = yes)
            res[e]["heldout_vs_normal"] = float(np.mean([
                ((np.array(h)[:, None] > r[0][normal][None]) + 0.5 * (np.array(h)[:, None] == r[0][normal][None])).mean()
                for h, r in zip(held, rs)]))
    mat = np.stack([boot[e] for e in entries])  # entries x B
    ranks = (-mat).argsort(0).argsort(0) + 1
    for i, e in enumerate(entries):
        res[e]["rank_median"] = float(np.median(ranks[i]))
        res[e]["rank_ci"] = [int(x) for x in np.percentile(ranks[i], [2.5, 97.5])]
    order = sorted(entries, key=lambda e: -res[e]["auroc"])
    beats = {a: {b: float((boot[a] > boot[b]).mean()) for b in order} for a in order}
    json.dump({"entries": res, "order": order, "p_beats": beats, "n_normal": len(normal),
               "n_anomalous": len(anomalous), "replicates": B}, open(out, "w"), indent=1)
    for e in order:
        r = res[e]
        other = "  ".join(f"{b}x {v['auroc']:.3f}({v['runs']})" for b, v in r["budgets"].items() if b != r["budget"])
        print(f"{e:36s} {r['runs']} runs {r['budget'] or 'ES':>2}x  AUROC {r['auroc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]  "
              f"rank {r['rank_median']:.0f} [{r['rank_ci'][0]}-{r['rank_ci'][1]}]  test SD {r['test_sd']:.3f}  "
              f"run SD {r['run_sd'] if r['run_sd'] is None else round(r['run_sd'], 3)}  bias {r['selection_bias']:+.3f}  {other}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
