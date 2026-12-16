#!/usr/bin/env python3
"""Scan v3 run directories for ``metrics.json`` and emit ``summary_v3.{json,csv,html}`` + v2-vs-v3 deltas."""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
from collections import defaultdict
from pathlib import Path

CSV_FIELDS = [
    "dataset",
    "variant",
    "method",
    "encoder",
    "resolution",
    "seed",
    "input_channels",
    "sample_auroc",
    "sample_ap",
    "sample_sens_at_90spec",
    "sample_fpr_at_95sens",
    "sample_auroc_fg",
    "sample_ap_fg",
    "sample_sens_at_90spec_fg",
    "sample_fpr_at_95sens_fg",
    "sample_auroc_fg_top100",
    "sample_auroc_fg_p999",
    "sample_auroc_fg_smooth",
    "sample_auroc_fg_zcal",
    "sample_ap_fg_zcal",
    "bilateral_sample_auroc_fg",
    "bilateral_sample_ap_fg",
    "voxel_ap",
    "voxel_ap_pooled",
    "voxel_ap_cal_002",
    "max_dice",
    "mean_abn_dice",
    "mood_object_f1",
    "soft_instance_iou",
    "froc_mean",
    "froc_sens_at_1fp",
    "froc_sens_at_4fp",
    "lesion_recall_at_max_dice",
    "ms_per_vol",
    "train_s",
    "eval_s",
    "peak_gpu_gb",
    "v2_sample_auroc",
    "delta_sample_auroc_fg",
    "v2_voxel_ap",
    "delta_voxel_ap",
]


def _load_v2_baselines(v2_csv: Path | None, extra_dir: Path | None) -> dict[tuple[str, str, str], dict[str, float]]:
    """Load archived v2 baseline averages keyed by ``(dataset, encoder, method)``."""
    v2_raw: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    if v2_csv is not None and v2_csv.is_file():
        with open(v2_csv, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    au = float(row["sample_auroc"])
                    vap = float(row["voxel_ap"])
                except (KeyError, ValueError):
                    continue
                v2_raw[("mood_brain", row.get("encoder", "own"), row.get("method", ""))].append((au, vap))
    if extra_dir is not None and extra_dir.is_dir():
        for mf in extra_dir.glob("*/runs/*/*/metrics.json"):
            ds = mf.parents[3].name
            try:
                d = json.loads(mf.read_text())
                enc = d.get("encoder", "own")
                m = d.get("method", mf.parent.name)
                v2_raw[(ds, enc, m)].append((float(d.get("sample_auroc_fg", d["sample_auroc"])), float(d["voxel_ap"])))
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
    return {
        k: {
            "sample_auroc": sum(x[0] for x in vals) / len(vals),
            "voxel_ap": sum(x[1] for x in vals) / len(vals),
        }
        for k, vals in v2_raw.items()
    }


def collect_runs(runs_root: Path, v2_csv: Path | None = None, extra_dir: Path | None = None) -> list[dict]:
    """Collect every finished ``metrics.json`` under ``runs_root`` and compute v2 deltas."""
    v2_map = _load_v2_baselines(v2_csv, extra_dir)
    rows: list[dict] = []
    for mf in sorted(runs_root.rglob("metrics.json")):
        if mf.parent.parent.parent.name == "runs":
            dataset = "mood_brain" if mf.parents[3] == runs_root else mf.parents[3].name
            variant = mf.parents[1].name
        elif mf.parent.parent.parent.name == "smoke":
            continue
        else:
            dataset = mf.parents[2].name
            variant = mf.parents[1].name
        if variant == "_scale_cache":
            continue
        try:
            d = json.loads(mf.read_text())
        except json.JSONDecodeError:
            continue
        method = str(d.get("method", mf.parent.name))
        encoder = str(d.get("encoder", "own"))
        base_ds = "picai" if dataset == "picai_v3" else dataset
        v2 = v2_map.get((base_ds, encoder, method)) or v2_map.get((dataset, encoder, method))
        row = {k: d.get(k) for k in CSV_FIELDS}
        row["dataset"] = dataset
        row["variant"] = variant
        row["method"] = method
        row["encoder"] = encoder
        if d.get("resolution_str"):
            row["resolution"] = str(d["resolution_str"])
        elif isinstance(d.get("resolution"), list) and len(d["resolution"]) == 3:
            row["resolution"] = "x".join(str(int(x)) for x in d["resolution"])
        elif d.get("size") is not None:
            s = int(d["size"])
            row["resolution"] = f"{s}x{s}x{s}"
        if v2 is not None:
            row["v2_sample_auroc"] = round(v2["sample_auroc"], 6)
            row["v2_voxel_ap"] = round(v2["voxel_ap"], 6)
            fg_au = d.get("sample_auroc_fg", d.get("sample_auroc"))
            if fg_au is not None:
                row["delta_sample_auroc_fg"] = round(float(fg_au) - v2["sample_auroc"], 6)
            if d.get("voxel_ap") is not None:
                row["delta_voxel_ap"] = round(float(d["voxel_ap"]) - v2["voxel_ap"], 6)
        rows.append(row)
    rows.sort(key=lambda r: (str(r["dataset"]), -(r.get("sample_auroc_fg") or r.get("sample_auroc") or -1.0)))
    return rows


def _fmt(v: object, digits: int = 3) -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return html.escape(str(v))


def render_html(rows: list[dict], out_html: Path) -> None:
    """Write standalone HTML summary table with dataset sections and v2-vs-v3 deltas."""
    headers = [
        "dataset",
        "variant",
        "method",
        "encoder",
        "resolution",
        "seed",
        "sample_auroc_fg",
        "sample_ap_fg",
        "sample_sens_at_90spec_fg",
        "sample_fpr_at_95sens_fg",
        "sample_auroc_fg_zcal",
        "voxel_ap",
        "voxel_ap_pooled",
        "voxel_ap_cal_002",
        "max_dice",
        "mood_object_f1",
        "soft_instance_iou",
        "froc_mean",
        "delta_sample_auroc_fg",
        "delta_voxel_ap",
        "ms_per_vol",
        "peak_gpu_gb",
    ]
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(
            f"<td>{_fmt(r.get(h), 4 if any(t in h for t in ('voxel', 'dice', 'delta', 'mood_object', 'soft_instance')) else 3)}</td>"
            for h in headers
        )
        trs.append(f"<tr>{tds}</tr>")
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>3D AD Benchmark v3 Summary</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#111;background:#fafafa}}
table{{border-collapse:collapse;width:100%;font-size:13px;background:#fff}}
th,td{{border:1px solid #ddd;padding:6px 8px;text-align:right}}
th:nth-child(-n+5),td:nth-child(-n+5){{text-align:left}}
th{{background:#f0f2f5;position:sticky;top:0}}
tr:nth-child(even){{background:#f9fafb}}
</style></head><body>
<h1>3D Anomaly Detection Benchmark v3 Summary ({len(rows)} completed runs)</h1>
<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>
</body></html>"""
    out_html.write_text(body)


def main(argv: list[str] | None = None) -> None:
    default_out = Path(os.environ.get("OPENMOOD_OUT") or os.environ.get("MOOD3D_OUT") or (Path.cwd() / "results/openmood"))
    p = argparse.ArgumentParser(description="Scan OpenMOOD run directories and generate summary_v3.{json,csv,html}.")
    p.add_argument("--runs-dir", type=Path, default=default_out)
    p.add_argument("--out-dir", type=Path, default=default_out)
    p.add_argument("--v2-csv", type=Path, default=None)
    p.add_argument("--extra-dir", type=Path, default=None)
    a = p.parse_args(argv)

    rows = collect_runs(a.runs_dir, a.v2_csv, a.extra_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "summary_v3.json").write_text(json.dumps({"n_runs": len(rows), "runs": rows}, indent=2))
    with open(a.out_dir / "summary_v3.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    render_html(rows, a.out_dir / "summary_v3.html")
    print(f"Wrote {len(rows)} runs to {a.out_dir}/summary_v3.{{json,csv,html}}")


if __name__ == "__main__":
    main()
