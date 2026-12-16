# Copyright (C) 2026 OpenMOOD Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for new OpenMOOD metrics, triplanar DINOv2, plugins, checkpoint resolution, and manifests."""

from __future__ import annotations

import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from anomalib.benchmark3d import get_registered_models, load_custom_model
from anomalib.benchmark3d import prepare as P
from anomalib.benchmark3d import runner as R
from anomalib.benchmark3d.plugins.daps_uad import DAPSUADModel
from anomalib.metrics.volumetric_clinical import ExactVoxelEvaluator, compute_prevalence_calibrated_ap
from anomalib.models.image.slice_dinov2 import SliceDINOv2PatchCore


class TestMetricsAndTriplanarDINO(unittest.TestCase):
    """Test prevalence-calibrated vAP, subset pooled AP, and tri-planar SliceDINOv2."""

    def test_prevalence_calibrated_ap_and_subset_pooled_ap(self) -> None:
        ev = ExactVoxelEvaluator(["normal", "abnormal/a", "abnormal/b"])
        # Normal volume with low scores
        m_norm = np.zeros((4, 4, 4), dtype=bool)
        a_norm = np.full((4, 4, 4), 0.1, dtype=np.float32)
        ev.add(a_norm, m_norm, "normal")

        # Category a: clean separation -> subset AP = 1.0
        m_a = np.zeros((4, 4, 4), dtype=bool)
        m_a[1:3, 1:3, 1:3] = True
        a_a = np.where(m_a, 0.95, 0.05).astype(np.float32)
        ev.add(a_a, m_a, "abnormal/a")

        # Category b: partially overlapping negatives at 0.6 vs positives at 0.5
        m_b = np.zeros((4, 4, 4), dtype=bool)
        m_b[0, 0, :4] = True
        a_b = np.full((4, 4, 4), 0.05, dtype=np.float32)
        a_b[0, 0, :4] = 0.5
        a_b[1, 0, :4] = 0.6
        ev.add(a_b, m_b, "abnormal/b")

        metrics = ev.compute()
        self.assertAlmostEqual(metrics["voxel_ap_a"], 1.0, places=6)
        self.assertLess(metrics["voxel_ap_cal_002"], metrics["voxel_ap_pooled"])
        self.assertAlmostEqual(ev.compute_subset_pooled_ap(["abnormal/a"], include_normal=True), 1.0, places=6)

        # Direct helper check at pi0 = empirical prevalence reproduces pooled AP on same discrete points
        pos = [np.array([0.9, 0.8], dtype=np.float32)]
        neg = [np.array([0.95, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)]
        emp_pi = 2.0 / 10.0
        ap_emp = compute_prevalence_calibrated_ap(pos, [], exact_neg_arrays=neg, pi0=emp_pi)
        ap_low = compute_prevalence_calibrated_ap(pos, [], exact_neg_arrays=neg, pi0=0.002)
        # TP at 0.9 -> prec=1/(1+1)=0.5 (weighted more negatively when pi0=0.002); recall step = 0.5
        self.assertAlmostEqual(ap_emp, 0.5 * (1.0 / 2.0) + 0.5 * (2.0 / 3.0), places=3)
        self.assertLess(ap_low, ap_emp)

    def test_slice_dinov2_triplanar_cpu(self) -> None:
        model = SliceDINOv2PatchCore(
            input_channels=1,
            pretrained=False,
            slice_stride=4,
            max_bank_tokens=64,
            num_neighbors=3,
            triplanar=True,
        )
        x = torch.rand(1, 1, 16, 16, 16)
        model.model.train()
        model.model(x)
        model.fit()
        model.model.eval()
        out = model.model(x)
        self.assertEqual(tuple(out.anomaly_map.shape), (1, 1, 16, 16, 16))
        self.assertTrue(torch.isfinite(out.pred_score).all())


class TestPluginsAndCheckpoints(unittest.TestCase):
    """Test diffusion-prior plugins, checkpoint resolution order, and bundled manifests."""

    def test_daps_uad_tiny_forward_and_registry(self) -> None:
        importlib.import_module("anomalib.benchmark3d.plugins.daps_uad")
        self.assertIn("daps_uad", get_registered_models())

        model = DAPSUADModel(input_channels=1, slice_stride=4, train_slices_per_vol=2, n_outer=2, n_inner=1, ode_steps=1)
        x = torch.rand(1, 1, 32, 32, 8)
        model.train()
        loss = model(x)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        model.update_ema()

        model.eval()
        with torch.no_grad():
            pred = model(x)
        self.assertEqual(tuple(pred.anomaly_map.shape), (1, 1, 32, 32, 8))
        self.assertTrue(torch.isfinite(pred.pred_score).all())

    def test_latent_rflow3d_import_specs_without_download(self) -> None:
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("must not download at import")):
            lr3d = importlib.import_module("anomalib.benchmark3d.plugins.latent_rflow3d")
            importlib.import_module("anomalib.benchmark3d.plugins.daps_uad")
        self.assertEqual(set(lr3d._MAISI_SPECS), {"ct", "mr"})
        reg = get_registered_models()
        self.assertIn("latent_rflow3d_ct", reg)
        self.assertIn("latent_rflow3d_mr", reg)
        self.assertIn("latent_rflow3d_ct", R.BUILTIN_PLUGINS)
        self.assertIn("latent_rflow3d_mr", R.BUILTIN_PLUGINS)
        self.assertIn("daps_uad", R.BUILTIN_PLUGINS)
        inst = load_custom_model(R.BUILTIN_PLUGINS["daps_uad"][0])
        self.assertIsInstance(inst, reg["daps_uad"].builder)

    def test_resolve_encoder_checkpoint_precedence(self) -> None:
        self.assertIsNone(R._resolve_encoder_checkpoint("spectre"))

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            (tmp / "small_primus.pth").write_bytes(b"dir-primus")
            (tmp / "small_resencL.pth").write_bytes(b"dir-resenc")
            explicit = str(tmp / "explicit.pth")

            # Explicit override beats OPENMOOD_PRETRAINED_DIR and HF Hub
            with (
                mock.patch.dict(os.environ, {"OPENMOOD_PRIMUS": explicit, "OPENMOOD_PRETRAINED_DIR": str(tmp)}, clear=False),
                mock.patch.object(R, "PRIMUS", None),
                mock.patch.object(R, "RESENC", None),
                mock.patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("unexpected hf")),
            ):
                self.assertEqual(R._resolve_encoder_checkpoint("primus"), explicit)

            # OPENMOOD_PRETRAINED_DIR beats HF Hub when explicit override is unset
            env_clean = {k: v for k, v in os.environ.items() if k not in {"OPENMOOD_PRIMUS", "MOOD3D_PRIMUS", "OPENMOOD_RESENC", "MOOD3D_RESENC"}}
            env_clean["OPENMOOD_PRETRAINED_DIR"] = str(tmp)
            with (
                mock.patch.dict(os.environ, env_clean, clear=True),
                mock.patch.object(R, "PRIMUS", None),
                mock.patch.object(R, "RESENC", None),
                mock.patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("unexpected hf")),
            ):
                self.assertEqual(R._resolve_encoder_checkpoint("primus"), str(tmp / "small_primus.pth"))
                self.assertEqual(R._resolve_encoder_checkpoint("resencl"), str(tmp / "small_resencL.pth"))

            # Falls back lazily to hf_hub_download when neither explicit nor local dir file exists
            env_hf = {k: v for k, v in os.environ.items() if k not in {"OPENMOOD_PRIMUS", "MOOD3D_PRIMUS", "OPENMOOD_RESENC", "MOOD3D_RESENC", "OPENMOOD_PRETRAINED_DIR"}}
            with (
                mock.patch.dict(os.environ, env_hf, clear=True),
                mock.patch.object(R, "PRIMUS", None),
                mock.patch.object(R, "RESENC", None),
                mock.patch("huggingface_hub.hf_hub_download", return_value="/hf/checkpoint_final.pth") as mock_dl,
            ):
                self.assertEqual(R._resolve_encoder_checkpoint("primus"), "/hf/checkpoint_final.pth")
                mock_dl.assert_called_once_with(repo_id="MIC-DKFZ/PrimusM-MAE", filename="checkpoint_final.pth")

    def test_bundled_ctrate_manifest_loads(self) -> None:
        mf = P._load_ctrate_manifest()
        self.assertEqual(len(mf["splits"]["train_all"]), 1263)
        self.assertEqual(len(mf["splits"]["test_normal"]), 421)
        self.assertEqual(len(mf["splits"]["test_abnormal"]), 421)


if __name__ == "__main__":
    unittest.main()
