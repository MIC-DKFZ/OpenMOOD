# Copyright (C) 2026 OpenMOOD Contributors
# SPDX-License-Identifier: Apache-2.0

"""Full benchmark sweep planner and executor (local multi-GPU, Slurm, and LSF)."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

from anomalib.benchmark3d.resolution import format_resolution_display, format_resolution_tag, parse_resolution

CORE8_DATASETS: tuple[str, ...] = (
    "mood_brain",
    "mood_abdom",
    "bhsd",
    "lidc",
    "autopet",
    "picai_v3",
    "pants",
    "ctrate_hemi_intact",
)

CLIN6_DATASETS: tuple[str, ...] = (
    "bhsd",
    "lidc",
    "autopet",
    "picai_v3",
    "pants",
    "ctrate_hemi_intact",
)

ENCODERS: tuple[str, ...] = ("spectre", "primus", "resencl")

ONEPASS_ENCODER_METHODS: tuple[str, ...] = ("patchcore3d", "padim3d", "dfm3d", "dfkde3d")
SCHEDULE_ENCODER_METHODS: tuple[str, ...] = ("supersimplenet3d", "efficientad3d", "uninet3d", "dsr3d")
ES_ENCODER_METHODS: tuple[str, ...] = (
    "fre3d",
    "cfa3d",
    "fastflow3d",
    "csflow3d",
    "cflow3d",
    "stfpm3d",
    "reverse_distillation3d",
    "ganomaly3d",
    "sadm3d",
    "draem3d",
)
ENCODER_METHODS: tuple[str, ...] = ONEPASS_ENCODER_METHODS + SCHEDULE_ENCODER_METHODS + ES_ENCODER_METHODS

STANDALONE_ES_METHODS: tuple[str, ...] = (
    "reconae_ae",
    "reconae_vae",
    "reconae_constrained",
    "reconae_memae",
    "reconae_dae",
    "reconae_cevae",
    "selfsupad_cutpaste",
    "selfsupad_fpi",
    "selfsupad_pii",
    "selfsupad_nsa",
    "draem3d_scratch",
    "sadm3d_scratch",
    "ganomaly3d_scratch",
    "cddpm3d",
    "cddpm3d_128",
)
STANDALONE_FIXED_METHODS: tuple[str, ...] = ("dsr3d_scratch",)
MANYTASKS_FOLDS: tuple[str, ...] = tuple(f"manytasks3d_fold{k}" for k in range(5))
DIAGNOSTIC_BASELINES: tuple[str, ...] = ("atlas_zscore3d", "slice_dinov2_patchcore")

MRI_DATASETS: frozenset[str] = frozenset({"mood_brain", "picai", "picai_v3", "picai_adc", "picai_hbv", "picai_mm"})

MULTISEED_DATASETS: tuple[str, ...] = ("mood_brain", "bhsd", "picai_v3", "pants")
MULTISEED_CONFIGS: tuple[tuple[str, str, str], ...] = (
    ("patchcore3d", "spectre", "onepass"),
    ("patchcore3d", "resencl", "onepass"),
    ("padim3d", "spectre", "onepass"),
    ("supersimplenet3d", "spectre", "schedule"),
    ("supersimplenet3d", "resencl", "schedule"),
    ("draem3d", "spectre", "es"),
    ("reverse_distillation3d", "spectre", "es"),
    ("stfpm3d", "spectre", "es"),
    ("cflow3d", "spectre", "es"),
    ("sadm3d", "spectre", "es"),
    ("manytasks3d_1fold_matched", "spectre", "standalone_fixed"),
    ("selfsupad_nsa", "spectre", "standalone_es"),
    ("slice_dinov2_patchcore", "spectre", "standalone_fixed"),
    ("atlas_zscore3d", "spectre", "standalone_fixed"),
)


@dataclass(frozen=True)
class SweepJob:
    """Single self-contained benchmark job specification."""

    job_id: str
    dataset: str
    method: str
    encoder: str
    resolution: tuple[int, int, int]
    smooth: float | None
    calibrate_scale: bool = False
    early_stop: bool = False
    epoch_factor: int = 1
    channel_fusion: str = "stem"
    seed: int = 0
    smoke: bool = False
    sliding_window: bool = False
    depends_on: tuple[str, ...] = ()
    extra_args: tuple[str, ...] = ()
    est_vram_gb: int = 18
    est_hours: int = 12
    tags: tuple[str, ...] = field(default_factory=tuple)

    def metrics_path(self, out_root: Path) -> Path:
        smooth_val = (0.7 if self.dataset == "mood_brain" else 0.0) if self.smooth is None else self.smooth
        harmonisation = f"_smooth{smooth_val or 0}"
        base = out_root if self.dataset == "mood_brain" else out_root / self.dataset
        scale_suf = "_calscale" if self.calibrate_scale else ""
        cf_suf = f"_cf{self.channel_fusion}" if self.channel_fusion != "stem" else ""
        sw_suf = "_sw" if self.sliding_window else ""
        seed_suf = f"_s{self.seed}" if self.seed != 0 else ""
        bud_suf = f"_budget{self.epoch_factor}x" if self.epoch_factor != 1 else ""
        es_cap = int(os.environ.get("OPENMOOD_ES_CAP") or os.environ.get("MOOD3D_ES_CAP") or "16")
        es_suf = f"_es{es_cap if es_cap != 16 else ''}" if self.early_stop else ""
        res_tag = format_resolution_tag(self.resolution)
        variant = f"{self.encoder}{res_tag}{harmonisation}{scale_suf}{cf_suf}{sw_suf}{seed_suf}{bud_suf}{es_suf}"
        return base / ("smoke" if self.smoke else "runs") / variant / self.method / "metrics.json"

    def cli_args(self) -> list[str]:
        args = [
            "run",
            self.method,
            "--dataset",
            self.dataset,
            "--resolution",
            format_resolution_display(self.resolution),
            "--encoder",
            self.encoder,
            "--seed",
            str(self.seed),
        ]
        if self.smooth is not None:
            args.extend(["--smooth", str(self.smooth)])
        if self.calibrate_scale:
            args.append("--calibrate-scale")
        if self.early_stop:
            args.append("--early-stop")
        if self.epoch_factor != 1:
            args.extend(["--epoch-factor", str(self.epoch_factor)])
        if self.channel_fusion != "stem":
            args.extend(["--channel-fusion", self.channel_fusion])
        if self.sliding_window:
            args.append("--sliding-window")
        if self.smoke:
            args.append("--smoke")
        args.extend(self.extra_args)
        return args

    def command_str(self, exe: str = "openmood") -> str:
        return " ".join([exe, *(shlex.quote(a) for a in self.cli_args())])


def _default_smooth(dataset: str) -> float:
    return 0.7 if dataset == "mood_brain" else 0.0


def _estimate_resources(method: str, encoder: str, res: tuple[int, int, int], dataset: str = "") -> tuple[int, int]:
    vox_scale = max(1, round((res[0] * res[1] * res[2]) / (128**3)))
    if method in ("patchcore3d", "padim3d", "dfm3d", "dfkde3d"):
        vram = 34 if ("ctrate" in dataset or encoder == "spectre") else 22
        return min(46, vram * vox_scale), 4
    if method in ("manytasks3d", "manytasks3d_1fold_matched") or method.startswith("manytasks3d_fold"):
        return 26, 24
    if method in ("efficientad3d", "uninet3d", "dsr3d", "daps_uad"):
        return 24 * min(2, vox_scale), 36
    if encoder == "primus":
        return 22 * min(2, vox_scale), 48
    if method in ("cddpm3d_128", "sadm3d", "draem3d", "cflow3d", "reverse_distillation3d"):
        return 18 * min(2, vox_scale), 48
    return 18, 24


def _make_encoder_job(
    dataset: str,
    method: str,
    encoder: str,
    res: tuple[int, int, int],
    *,
    seed: int = 0,
    channel_fusion: str = "stem",
    include_4x_budget: bool = False,
    smoke: bool = False,
    tag: str = "",
) -> SweepJob:
    # Appendix F: UniNet3D + ResEnc-L omits --calibrate-scale to avoid unit-std collapse.
    cal = not (method == "uninet3d" and encoder == "resencl")
    early_stop = method in ES_ENCODER_METHODS
    epoch_factor = 4 if (include_4x_budget and method in SCHEDULE_ENCODER_METHODS) else 1
    vram, hours = _estimate_resources(method, encoder, res, dataset=dataset)
    jid = f"{dataset}__{method}__{encoder}__{format_resolution_tag(res)}__cf{channel_fusion}__s{seed}__b{epoch_factor}"
    return SweepJob(
        job_id=jid,
        dataset=dataset,
        method=method,
        encoder=encoder,
        resolution=res,
        smooth=_default_smooth(dataset),
        calibrate_scale=cal,
        early_stop=early_stop,
        epoch_factor=epoch_factor,
        channel_fusion=channel_fusion,
        seed=seed,
        smoke=smoke,
        est_vram_gb=vram,
        est_hours=hours,
        tags=(tag,) if tag else (),
    )


def _make_standalone_job(
    dataset: str,
    method: str,
    res: tuple[int, int, int],
    *,
    seed: int = 0,
    early_stop: bool = True,
    epoch_factor: int = 1,
    depends_on: tuple[str, ...] = (),
    smoke: bool = False,
    tag: str = "",
) -> SweepJob:
    vram, hours = _estimate_resources(method, "spectre", res, dataset=dataset)
    jid = f"{dataset}__{method}__own__{format_resolution_tag(res)}__s{seed}__b{epoch_factor}"
    return SweepJob(
        job_id=jid,
        dataset=dataset,
        method=method,
        encoder="spectre",
        resolution=res,
        smooth=_default_smooth(dataset),
        calibrate_scale=False,
        early_stop=early_stop,
        epoch_factor=epoch_factor,
        seed=seed,
        smoke=smoke,
        depends_on=depends_on,
        est_vram_gb=vram,
        est_hours=hours,
        tags=(tag,) if tag else (),
    )


def _add_manytasks_jobs(
    jobs: list[SweepJob],
    dataset: str,
    res: tuple[int, int, int],
    *,
    include_1fold_matched: bool = True,
    smoke: bool = False,
    tag: str = "",
) -> None:
    fold_ids: list[str] = []
    for fk in MANYTASKS_FOLDS:
        fj = _make_standalone_job(dataset, fk, res, early_stop=False, smoke=smoke, tag=tag)
        jobs.append(fj)
        fold_ids.append(fj.job_id)
    jobs.append(
        _make_standalone_job(
            dataset,
            "manytasks3d",
            res,
            early_stop=False,
            depends_on=tuple(fold_ids),
            smoke=smoke,
            tag=tag,
        )
    )
    if include_1fold_matched:
        jobs.append(_make_standalone_job(dataset, "manytasks3d_1fold_matched", res, early_stop=False, smoke=smoke, tag=tag))


def build_sweep_jobs(
    suite: str = "core8",
    resolution: tuple[int, int, int] = (128, 128, 128),
    datasets: list[str] | None = None,
    methods: list[str] | None = None,
    encoders: list[str] | None = None,
    seeds: list[int] | None = None,
    skip_ctrate: bool = False,
    include_4x_budget: bool = False,
    smoke: bool = False,
) -> list[SweepJob]:
    """Build the ordered, deduplicated list of benchmark jobs for a named suite."""
    jobs: list[SweepJob] = []
    core_ds = [d for d in CORE8_DATASETS if not (skip_ctrate and d.startswith("ctrate"))]

    if suite in ("core8", "all"):
        for ds in core_ds:
            for enc in ENCODERS:
                for m in ENCODER_METHODS:
                    jobs.append(
                        _make_encoder_job(
                            ds,
                            m,
                            enc,
                            resolution,
                            include_4x_budget=include_4x_budget,
                            smoke=smoke,
                            tag="core8",
                        )
                    )
            for m in STANDALONE_ES_METHODS:
                jobs.append(_make_standalone_job(ds, m, resolution, early_stop=True, smoke=smoke, tag="core8"))
            for m in STANDALONE_FIXED_METHODS:
                ef = 4 if include_4x_budget else 1
                jobs.append(_make_standalone_job(ds, m, resolution, early_stop=False, epoch_factor=ef, smoke=smoke, tag="core8"))
            _add_manytasks_jobs(jobs, ds, resolution, include_1fold_matched=True, smoke=smoke, tag="core8")
            for m in DIAGNOSTIC_BASELINES:
                jobs.append(_make_standalone_job(ds, m, resolution, early_stop=False, smoke=smoke, tag="core8"))

    elif suite == "fixed30":
        for ds in core_ds:
            for m in ENCODER_METHODS:
                jobs.append(
                    _make_encoder_job(
                        ds,
                        m,
                        "spectre",
                        resolution,
                        include_4x_budget=include_4x_budget,
                        smoke=smoke,
                        tag="fixed30",
                    )
                )
            for m in (
                "reconae_ae",
                "reconae_vae",
                "reconae_constrained",
                "reconae_memae",
                "reconae_dae",
                "reconae_cevae",
                "selfsupad_cutpaste",
                "selfsupad_fpi",
                "selfsupad_pii",
                "selfsupad_nsa",
                "cddpm3d",
            ):
                jobs.append(_make_standalone_job(ds, m, resolution, early_stop=True, smoke=smoke, tag="fixed30"))
            _add_manytasks_jobs(jobs, ds, resolution, include_1fold_matched=False, smoke=smoke, tag="fixed30")

    if suite in ("ablations", "all"):
        # Multi-modal autoPET and PI-CAI (stem and concat channel fusion)
        for enc in ENCODERS:
            for m in ("patchcore3d", "padim3d", "dfm3d", "supersimplenet3d"):
                jobs.append(_make_encoder_job("autopet_mm", m, enc, resolution, smoke=smoke, tag="ablations"))
                jobs.append(_make_encoder_job("picai_mm", m, enc, resolution, channel_fusion="stem", smoke=smoke, tag="ablations"))
                jobs.append(_make_encoder_job("picai_mm", m, enc, resolution, channel_fusion="concat", smoke=smoke, tag="ablations"))
        for m in DIAGNOSTIC_BASELINES:
            jobs.append(_make_standalone_job("autopet_mm", m, resolution, early_stop=False, smoke=smoke, tag="ablations"))
            jobs.append(_make_standalone_job("picai_mm", m, resolution, early_stop=False, smoke=smoke, tag="ablations"))

        # Tight pancreas crop
        for enc in ENCODERS:
            for m in ("patchcore3d", "padim3d", "dfm3d", "supersimplenet3d", "reverse_distillation3d", "stfpm3d"):
                jobs.append(_make_encoder_job("pants_crop", m, enc, resolution, smoke=smoke, tag="ablations"))
        for m in DIAGNOSTIC_BASELINES:
            jobs.append(_make_standalone_job("pants_crop", m, resolution, early_stop=False, smoke=smoke, tag="ablations"))

        # Bilateral label-blind CT-RATE
        if not skip_ctrate:
            for m in ("patchcore3d", "padim3d", "dfm3d", "supersimplenet3d", "cflow3d", "stfpm3d", "reverse_distillation3d", "draem3d", "sadm3d"):
                jobs.append(_make_encoder_job("ctrate_hemi_bilateral", m, "spectre", resolution, smoke=smoke, tag="ablations"))
            for m in ("patchcore3d", "padim3d", "dfm3d", "supersimplenet3d"):
                jobs.append(_make_encoder_job("ctrate_hemi_bilateral", m, "primus", resolution, smoke=smoke, tag="ablations"))
                jobs.append(_make_encoder_job("ctrate_hemi_bilateral", m, "resencl", resolution, smoke=smoke, tag="ablations"))
            _add_manytasks_jobs(jobs, "ctrate_hemi_bilateral", resolution, include_1fold_matched=False, smoke=smoke, tag="ablations")
            jobs.append(_make_standalone_job("ctrate_hemi_bilateral", "atlas_zscore3d", resolution, early_stop=False, smoke=smoke, tag="ablations"))
            jobs.append(_make_standalone_job("ctrate_hemi_bilateral", "slice_dinov2_patchcore", resolution, early_stop=False, smoke=smoke, tag="ablations"))

        # High-resolution 192^3 ablation (LIDC & autoPET)
        for ds in ("lidc", "autopet"):
            for enc in ("spectre", "primus"):
                jobs.append(_make_encoder_job(ds, "patchcore3d", enc, (192, 192, 192), smoke=smoke, tag="ablations"))

        # 2.5D Tri-planar DINOv2 baseline across core cohorts
        for ds in core_ds:
            if ds != "mood_abdom":
                jobs.append(_make_standalone_job(ds, "slice_dinov2_triplanar", resolution, early_stop=False, smoke=smoke, tag="ablations"))

    if suite in ("plugins", "all"):
        for ds in core_ds:
            rflow = "latent_rflow3d_mr" if ds in MRI_DATASETS else "latent_rflow3d_ct"
            jobs.append(_make_standalone_job(ds, rflow, resolution, early_stop=True, smoke=smoke, tag="plugins"))
            jobs.append(_make_standalone_job(ds, "daps_uad", resolution, early_stop=True, smoke=smoke, tag="plugins"))

    if suite in ("multiseed", "all"):
        seed_list = seeds if seeds is not None else [0, 1, 2]
        for ds in MULTISEED_DATASETS:
            for sd in seed_list:
                for m, enc, kind in MULTISEED_CONFIGS:
                    if kind in ("onepass", "schedule", "es"):
                        jobs.append(_make_encoder_job(ds, m, enc, resolution, seed=sd, smoke=smoke, tag="multiseed"))
                    elif kind == "standalone_es":
                        jobs.append(_make_standalone_job(ds, m, resolution, seed=sd, early_stop=True, smoke=smoke, tag="multiseed"))
                    else:
                        jobs.append(_make_standalone_job(ds, m, resolution, seed=sd, early_stop=False, smoke=smoke, tag="multiseed"))

    if suite == "smoke":
        for ds in ("bhsd", "mood_brain"):
            if datasets and ds not in datasets:
                continue
            jobs.append(_make_standalone_job(ds, "atlas_zscore3d", resolution, early_stop=False, smoke=True, tag="smoke"))
            jobs.append(_make_encoder_job(ds, "patchcore3d", "spectre", resolution, smoke=True, tag="smoke"))
            jobs.append(_make_encoder_job(ds, "reverse_distillation3d", "spectre", resolution, smoke=True, tag="smoke"))

    # Deduplicate while preserving order
    seen: set[tuple] = set()
    deduped: list[SweepJob] = []
    for j in jobs:
        key = (
            j.dataset,
            j.method,
            j.encoder,
            j.resolution,
            j.calibrate_scale,
            j.early_stop,
            j.epoch_factor,
            j.channel_fusion,
            j.seed,
            j.smoke,
        )
        if key not in seen:
            seen.add(key)
            deduped.append(j)

    # Apply CLI filters
    if datasets:
        ds_set = set(datasets)
        deduped = [j for j in deduped if j.dataset in ds_set]
    if methods:
        m_set = set(methods)
        # Keep fold jobs if user explicitly requested manytasks3d
        if "manytasks3d" in m_set:
            m_set.update(MANYTASKS_FOLDS)
        deduped = [j for j in deduped if j.method in m_set]
    if encoders:
        enc_set = set(encoders)
        deduped = [j for j in deduped if (j.method not in ENCODER_METHODS) or (j.encoder in enc_set)]
    if seeds is not None and suite not in ("multiseed",):
        s_set = set(seeds)
        deduped = [j for j in deduped if j.seed in s_set]
    if skip_ctrate:
        deduped = [j for j in deduped if not j.dataset.startswith("ctrate")]

    return deduped


def _prepare_required_datasets(jobs: list[SweepJob], workers: int) -> None:
    """Prepare dataset caches and independent synthetic validation sets for all datasets in ``jobs``."""
    seen_prep: set[tuple[str, tuple[int, int, int]]] = set()
    seen_val: set[tuple[str, tuple[int, int, int], bool]] = set()
    for j in jobs:
        res_s = format_resolution_display(j.resolution)
        prep_key = (j.dataset, j.resolution)
        if prep_key not in seen_prep:
            seen_prep.add(prep_key)
            subprocess.run(
                [sys.executable, "-m", "anomalib.benchmark3d.runner", "prepare", "--dataset", j.dataset, "--resolution", res_s, "--workers", str(workers)],
                check=True,
            )
        val_key = (j.dataset, j.resolution, j.smoke)
        if j.early_stop and val_key not in seen_val:
            seen_val.add(val_key)
            cmd = [
                sys.executable,
                "-m",
                "anomalib.benchmark3d.runner",
                "prepare-val",
                "--dataset",
                j.dataset,
                "--resolution",
                res_s,
                "--workers",
                str(workers),
            ]
            if j.smoke:
                cmd.append("--smoke")
            subprocess.run(cmd, check=True)


def _run_local(jobs: list[SweepJob], out_root: Path, gpus: list[str], dry_run: bool = False) -> int:
    """Execute pending jobs locally across one or more GPUs respecting dependency ordering."""
    completed_ids: set[str] = set()
    pending: list[SweepJob] = []
    for j in jobs:
        if j.metrics_path(out_root).is_file():
            completed_ids.add(j.job_id)
        else:
            pending.append(j)

    print(f"[openmood sweep] total={len(jobs)} already_done={len(completed_ids)} remaining={len(pending)}", flush=True)
    if dry_run:
        try:
            for j in pending:
                print(j.command_str())
            sys.stdout.flush()
        except BrokenPipeError:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        return 0
    if not pending:
        return 0

    gpu_pool = gpus or [os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]]
    lock = threading.Lock()
    free_gpus = list(gpu_pool)
    failed: list[str] = []

    def _run_one(job: SweepJob, gpu: str) -> tuple[SweepJob, str, int]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        cmd = [sys.executable, "-m", "anomalib.benchmark3d.runner", *job.cli_args()]
        print(f"[GPU {gpu}] START {job.job_id}", flush=True)
        rc = subprocess.run(cmd, env=env, check=False).returncode
        return job, gpu, rc

    remaining = list(pending)
    running = {}
    with ThreadPoolExecutor(max_workers=len(gpu_pool)) as pool:
        while remaining or running:
            launched = False
            with lock:
                for idx, j in enumerate(remaining):
                    if not free_gpus:
                        break
                    if all(dep in completed_ids for dep in j.depends_on):
                        gpu = free_gpus.pop(0)
                        remaining.pop(idx)
                        fut = pool.submit(_run_one, j, gpu)
                        running[fut] = (j, gpu)
                        launched = True
                        break
            if launched:
                continue
            if not running:
                # Remaining jobs have unmet failed dependencies
                for j in remaining:
                    print(f"[SKIP] {j.job_id} blocked by failed dependency", file=sys.stderr)
                    failed.append(j.job_id)
                break
            done, _ = wait(running.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                job, gpu, rc = fut.result()
                running.pop(fut)
                with lock:
                    free_gpus.append(gpu)
                if rc == 0 and job.metrics_path(out_root).is_file():
                    completed_ids.add(job.job_id)
                    print(f"[GPU {gpu}] DONE  {job.job_id}", flush=True)
                else:
                    failed.append(job.job_id)
                    print(f"[GPU {gpu}] FAIL({rc}) {job.job_id}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def _emit_cluster_script(
    jobs: list[SweepJob],
    executor: str,
    out_root: Path,
    script_path: Path,
    submit: bool,
    *,
    partition: str = "gpu",
    account: str = "",
    queue_name: str = "gpu",
) -> int:
    """Write a portable Slurm or IBM LSF job submission script with dependency tracking."""
    pending = [j for j in jobs if not j.metrics_path(out_root).is_file()]
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    lines.append(f"# Generated by openmood sweep ({executor}); {len(pending)}/{len(jobs)} pending jobs.")
    lines.append("declare -A JIDS=()")
    lines.append("")

    for j in pending:
        safe_id = j.job_id.replace("/", "_")
        log_dir = out_root / "logs"
        cmd_s = j.command_str("openmood")
        dep_expr = ""
        if executor == "slurm":
            deps = [f"${{JIDS[{d}]}}" for d in j.depends_on if d]
            if deps:
                dep_expr = f'--dependency=afterok:{":".join(deps)} '
            acct_flag = f"--account={shlex.quote(account)} " if account else ""
            lines.append(f'mkdir -p {shlex.quote(str(log_dir))}')
            lines.append(
                f'JIDS[{safe_id}]=$(sbatch --parsable {acct_flag}--partition={shlex.quote(partition)} '
                f'--gres=gpu:1 --cpus-per-task=6 --mem=48G --time={j.est_hours:02d}:00:00 '
                f'{dep_expr}--job-name={shlex.quote(safe_id[:60])} '
                f'--output={shlex.quote(str(log_dir / f"{safe_id}_%j.out"))} '
                f'--wrap={shlex.quote(cmd_s)})'
            )
        else:  # lsf
            deps = [f'done("${{JIDS[{d}]}}")' for d in j.depends_on if d]
            if deps:
                dep_expr = f'-w {shlex.quote(" && ".join(deps))} '
            wall_min = j.est_hours * 60
            lines.append(f'mkdir -p {shlex.quote(str(log_dir))}')
            lines.append(
                f'OUT_LINE=$(bsub -q {shlex.quote(queue_name)} '
                f'-gpu {shlex.quote(f"num=1:j_exclusive=yes:gmem={j.est_vram_gb}G")} '
                f'-n 6 -R "rusage[mem=48GB]" -W {wall_min} {dep_expr}'
                f'-J {shlex.quote(safe_id[:60])} -o {shlex.quote(str(log_dir / f"{safe_id}_%J.out"))} '
                f'{shlex.quote(cmd_s)})'
            )
            lines.append(f'JIDS[{safe_id}]=$(echo "$OUT_LINE" | sed -n "s/.*<\\([0-9]*\\)>.*/\\1/p")')

    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text("\n".join(lines) + "\n")
    script_path.chmod(0o755)
    print(f"Wrote {executor} submission script ({len(pending)} pending jobs) to {script_path}", flush=True)
    if submit and pending:
        return subprocess.run(["bash", str(script_path)], check=False).returncode
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Orchestrate full OpenMOOD benchmark sweeps across datasets and methods.")
    p.add_argument(
        "--suite",
        choices=["core8", "fixed30", "ablations", "plugins", "multiseed", "all", "smoke"],
        default="core8",
        help="Benchmark suite to run (default: core8).",
    )
    p.add_argument("--resolution", default="128", help="Target 3D resolution (default: 128).")
    p.add_argument("--datasets", nargs="*", default=None, help="Optional subset of datasets.")
    p.add_argument("--methods", nargs="*", default=None, help="Optional subset of methods.")
    p.add_argument("--encoders", nargs="*", choices=list(ENCODERS), default=None, help="Optional subset of encoders.")
    p.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional seed list.")
    p.add_argument("--skip-ctrate", action="store_true", help="Exclude gated CT-RATE tracks.")
    p.add_argument("--include-4x-budget", action="store_true", help="Also multiply schedule-dependent epoch budgets by 4x.")
    p.add_argument("--prepare", action="store_true", help="Prepare required datasets and validation caches before running.")
    p.add_argument("--workers", type=int, default=8, help="Workers for dataset preparation.")
    p.add_argument("--executor", choices=["plan", "local", "slurm", "lsf"], default="plan")
    p.add_argument("--dry-run", action="store_true", help="Print plan without executing.")
    p.add_argument("--gpus", default="0", help="Comma-separated GPU IDs for --executor local (e.g. 0,1).")
    p.add_argument("--out-dir", type=Path, default=None, help="Override OPENMOOD_OUT.")
    p.add_argument("--script-out", type=Path, default=None, help="Output path for generated Slurm/LSF script.")
    p.add_argument("--submit", action="store_true", help="Immediately submit generated Slurm/LSF script.")
    p.add_argument("--partition", default="gpu", help="Slurm partition (for --executor slurm).")
    p.add_argument("--account", default="", help="Slurm account (for --executor slurm).")
    p.add_argument("--queue", default="gpu", help="LSF queue (for --executor lsf).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = parse_resolution(args.resolution)
    out_root = args.out_dir or Path(
        os.environ.get("OPENMOOD_OUT") or os.environ.get("MOOD3D_OUT") or (Path.cwd() / "results/openmood")
    )
    if args.out_dir is not None:
        os.environ["OPENMOOD_OUT"] = str(args.out_dir)

    jobs = build_sweep_jobs(
        suite=args.suite,
        resolution=res,
        datasets=args.datasets,
        methods=args.methods,
        encoders=args.encoders,
        seeds=args.seeds,
        skip_ctrate=args.skip_ctrate,
        include_4x_budget=args.include_4x_budget,
        smoke=(args.suite == "smoke"),
    )

    if args.prepare and args.executor != "plan" and not args.dry_run:
        _prepare_required_datasets(jobs, workers=args.workers)

    if args.executor == "plan" or args.dry_run:
        return _run_local(jobs, out_root=out_root, gpus=[], dry_run=True)
    if args.executor == "local":
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
        return _run_local(jobs, out_root=out_root, gpus=gpu_list, dry_run=False)

    script_path = args.script_out or (out_root / f"submit_{args.suite}_{args.executor}.sh")
    return _emit_cluster_script(
        jobs,
        executor=args.executor,
        out_root=out_root,
        script_path=script_path,
        submit=args.submit,
        partition=args.partition,
        account=args.account,
        queue_name=args.queue,
    )


if __name__ == "__main__":
    raise SystemExit(main())
