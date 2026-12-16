# Copyright (C) 2026 OpenMOOD Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the OpenMOOD sweep orchestrator and MIDL 2027 paper reproduction pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from anomalib.benchmark3d import paper_repro, sweep


class TestSweepOrchestrator(unittest.TestCase):
    """Validate sweep job construction, dependency ordering, and cluster script generation."""

    def test_suites_uninet_rule_manytasks_deps_and_skip_ctrate(self) -> None:
        core_jobs = sweep.build_sweep_jobs(suite="core8")
        self.assertGreater(len(core_jobs), 200)

        # UniNet3D + ResEnc-L omits --calibrate-scale; UniNet3D + SPECTRE enables it
        uni_re = [j for j in core_jobs if j.method == "uninet3d" and j.encoder == "resencl"]
        uni_sp = [j for j in core_jobs if j.method == "uninet3d" and j.encoder == "spectre"]
        self.assertTrue(uni_re and all(not j.calibrate_scale for j in uni_re))
        self.assertTrue(uni_sp and all(j.calibrate_scale for j in uni_sp))

        # ManyTasks3D ensemble depends on all 5 fold IDs per dataset
        bhsd_mt = [j for j in core_jobs if j.dataset == "bhsd" and j.method == "manytasks3d"]
        self.assertEqual(len(bhsd_mt), 1)
        self.assertEqual(len(bhsd_mt[0].depends_on), 5)
        for k in range(5):
            self.assertIn(f"bhsd__manytasks3d_fold{k}", bhsd_mt[0].depends_on[k])

        # --skip-ctrate excludes CT-RATE across all suites
        all_no_ct = sweep.build_sweep_jobs(suite="all", skip_ctrate=True)
        self.assertFalse(any(j.dataset.startswith("ctrate") for j in all_no_ct))

        for name in ("fixed30", "ablations", "plugins", "multiseed", "smoke"):
            sub = sweep.build_sweep_jobs(suite=name)
            self.assertGreater(len(sub), 0, f"Suite {name} should produce jobs")

    def test_prepare_required_datasets_runs_val_even_if_first_job_not_es(self) -> None:
        jobs = [
            sweep.SweepJob(
                job_id="j1",
                dataset="bhsd",
                method="patchcore3d",
                encoder="spectre",
                resolution=(128, 128, 128),
                smooth=0.0,
                early_stop=False,
            ),
            sweep.SweepJob(
                job_id="j2",
                dataset="bhsd",
                method="reverse_distillation3d",
                encoder="spectre",
                resolution=(128, 128, 128),
                smooth=0.0,
                early_stop=True,
            ),
        ]
        calls: list[list[str]] = []
        with mock.patch("anomalib.benchmark3d.sweep.subprocess.run", side_effect=lambda cmd, **_kw: calls.append(cmd)) as _:
            sweep._prepare_required_datasets(jobs, workers=2)
        cmds = [c[3] for c in calls]
        self.assertEqual(cmds, ["prepare", "prepare-val"])

    def test_emit_cluster_scripts_slurm_and_lsf(self) -> None:
        jobs = sweep.build_sweep_jobs(suite="core8", datasets=["bhsd"], methods=["manytasks3d"])
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            slurm_sh = tmp / "slurm.sh"
            lsf_sh = tmp / "lsf.sh"
            fake_out = Path("/var/tmp/openmood_sweep_test_out")
            rc_s = sweep._emit_cluster_script(jobs, "slurm", fake_out, slurm_sh, submit=False, partition="gpu", account="proj")
            rc_l = sweep._emit_cluster_script(jobs, "lsf", fake_out, lsf_sh, submit=False, queue_name="gpu-pro")
            self.assertEqual(rc_s, 0)
            self.assertEqual(rc_l, 0)

            s_txt = slurm_sh.read_text()
            l_txt = lsf_sh.read_text()
            self.assertIn("sbatch --parsable", s_txt)
            self.assertIn("--dependency=afterok:", s_txt)
            self.assertIn("bsub -q gpu-pro", l_txt)
            self.assertIn("-w 'done(", l_txt)
            for txt in (s_txt, l_txt):
                for bad in ("/omics", "/dkfz", "/home/zimmerer", "odcf-worker"):
                    self.assertNotIn(bad, txt)


class TestPaperReproduction(unittest.TestCase):
    """Validate reference reproduction and live --runs-dir aggregation + stats."""

    def test_from_reference_reproduces_tables_figures_and_headline_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            out_dir = Path(tmp_s) / "repro"
            payload = paper_repro.reproduce_paper(from_reference=True, out_dir=out_dir)

            self.assertEqual(payload["mode"], "reference")
            self.assertEqual(len(payload["present_all8"]), 8)
            self.assertTrue((out_dir / "benchmark_results.json").is_file())
            self.assertTrue((out_dir / "report.html").is_file())
            self.assertTrue((out_dir / "tables/task1_leaderboard.tex").is_file())
            self.assertTrue((out_dir / "tables/task1_leaderboard.csv").is_file())
            self.assertTrue((out_dir / "tables/task2_leaderboard.tex").is_file())
            self.assertTrue((out_dir / "figures/fig1_task1_podium.png").is_file())

            by_id = {r["id"]: r for r in payload["task1_top10"]}
            self.assertIn("manytasks3d|own", by_id)
            self.assertAlmostEqual(by_id["manytasks3d|own"]["all8_fg"], 0.651, places=2)
            self.assertAlmostEqual(by_id["reverse_distillation3d|spectre"]["all8_fg"], 0.621, places=2)
            self.assertAlmostEqual(by_id["patchcore3d|spectre"]["all8_fg"], 0.614, places=2)

    def test_runs_dir_custom_resolution_and_compare_reference(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp_s:
            root = Path(tmp_s)
            runs_dir = root / "runs_root"
            out_dir = root / "repro_live"
            y = np.array([0] * 10 + [1] * 10, dtype=int)

            for ds_dir, is_brain in [("runs", True), ("bhsd/runs", False)]:
                for idx, (m, enc, base_au) in enumerate([
                    ("patchcore3d", "spectre", 0.78),
                    ("reverse_distillation3d", "spectre", 0.74),
                    ("manytasks3d", "own", 0.81),
                ]):
                    variant = f"{'spectre' if enc == 'spectre' else 'spectre'}32_smooth{'0.7' if is_brain else '0'}_calscale"
                    mdir = runs_dir / ds_dir / variant / m
                    mdir.mkdir(parents=True, exist_ok=True)
                    scores = np.concatenate([rng.normal(0.0, 1.0, 10), rng.normal(1.2 - 0.1 * idx, 1.0, 10)])
                    (mdir / "scores.json").write_text(json.dumps({
                        "labels": y.tolist(),
                        "scores": scores.tolist(),
                        "scores_fg": scores.tolist(),
                    }))
                    (mdir / "metrics.json").write_text(json.dumps({
                        "method": m,
                        "encoder": enc,
                        "resolution": [32, 32, 32],
                        "seed": 0,
                        "sample_auroc": base_au - 0.02,
                        "sample_auroc_fg": base_au,
                        "sample_ap_fg": base_au + 0.03,
                        "voxel_ap": 0.15,
                        "voxel_ap_pooled": 0.14,
                        "voxel_ap_cal_002": 0.12,
                        "max_dice": 0.22,
                        "train_s": 12.0,
                        "peak_gpu_gb": 2.4,
                    }))

            payload = paper_repro.reproduce_paper(
                runs_dir=runs_dir,
                out_dir=out_dir,
                compare_reference=True,
                n_boot=30,
                seed=42,
            )
            self.assertEqual(payload["mode"], "runs_dir")
            self.assertEqual(payload["n_configs"], 3)
            self.assertTrue((out_dir / "benchmark_results.json").is_file())
            self.assertTrue((out_dir / "reference_comparison.md").is_file())
            self.assertTrue((out_dir / "report.html").is_file())
            self.assertIn("chi2", payload["friedman_t1_all8"])
            self.assertGreater(len(payload["bootstrap_rows"]), 0)
            self.assertIn("bhsd", payload["delong_top10"])


if __name__ == "__main__":
    unittest.main()
