# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive unit tests for 3D AD Benchmark v3 fixes and extensions."""

from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from anomalib.benchmark3d import (
    Base3DAnomalyModel,
    format_resolution_display,
    format_resolution_tag,
    get_registered_models,
    load_custom_model,
    parse_resolution,
    register_3d_model,
)
from anomalib.data.dataclasses.numpy.volumetric import NumpyVolumetricBatch
from anomalib.data.datasets.volumetric.numpy3d import Numpy3dVolumetricDataset
from anomalib.data.utils.generators.perlin import PerlinAnomalyGenerator
from anomalib.data.utils.generators.val_anomalies_3d import (
    INDEPENDENT_VAL_TASKS,
    generate_independent_val_anomaly,
)
from anomalib.data.validators.numpy.volumetric import NumpyVolumetricValidator
from anomalib.data.validators.torch.volumetric import TorchVolumetricValidator
from anomalib.metrics.volumetric_clinical import (
    ExactVoxelEvaluator,
    FROCEvaluator,
    MoodObjectEvaluator,
    NormalTemplateCalibrator,
    aggregate_bilateral_scores,
    compute_multiscale_scores,
    compute_sample_operating_points,
    scaled_min_component_voxels,
)
from anomalib.models.components.medical_encoders.base import calibrate_encoder_feature_scale
from anomalib.models.components.medical_encoders.primus_adapter import PrimusAdapter
from anomalib.models.components.medical_encoders.resenc_adapter import ResEncLAdapter, ResidualEncoderUNetAdapter
from anomalib.models.components.sliding_window3d import SlidingWindowInferer3D
from anomalib.models.components.stats.multi_variate_gaussian import MultiVariateGaussian
from anomalib.models.image import (
    AtlasZScore3D,
    Cddpm,
    Cfa,
    Cflow,
    Dfm,
    Draem,
    Dsr,
    EfficientAd,
    Fre,
    Ganomaly,
    ReconAE,
    Sadm,
    SelfSupAD,
    SliceDINOv2PatchCore,
    UniNet,
)
from anomalib.models.image.many_tasks.tasks import ManyTasksDataset
from anomalib.models.image.sadm.loss import SadmLoss
from anomalib.models.image.supersimplenet.anomaly_generator import AnomalyGenerator as SsnAnomalyGenerator

QUIET = {"pre_processor": False, "post_processor": False, "evaluator": False, "visualizer": False}


class TestClinicalMetricsAndValidation(unittest.TestCase):
    """Test ExactVoxelEvaluator, FROCEvaluator, calibrator, bilateral pairing, and val_anomalies_3d."""

    def test_exact_voxel_evaluator_tiny_lesion_exact_and_sketch(self) -> None:
        rng = np.random.default_rng(7)
        for keep_exact in (True, False):
            ev = ExactVoxelEvaluator(["normal", "abnormal/lesion"])
            if not keep_exact:
                ev._can_keep_exact = False
            amap_abn = rng.random((64, 64, 64), dtype=np.float32) * 0.2
            amap_abn[:45] = 0.0
            mask = np.zeros_like(amap_abn, dtype=bool)
            mask[50, 20, 20] = True
            mask[50, 20, 21] = True
            amap_abn[50, 20, 20] = 0.25
            amap_abn[50, 20, 21] = 0.28

            amap_norm = rng.random((64, 64, 64), dtype=np.float32) * 0.2
            ev.add(amap_abn, mask, "abnormal/lesion")
            ev.add(amap_norm, np.zeros_like(mask), "normal")

            # Also add a zero-hit abnormal scan to ensure mean_abn_dice includes zeros
            mask2 = np.zeros_like(mask)
            mask2[10, 10, 10] = True
            ev.add(np.zeros_like(amap_abn), mask2, "abnormal/lesion")

            res = ev.compute()
            y = np.concatenate([mask.ravel(), np.zeros(amap_norm.size, dtype=bool), mask2.ravel()])
            s = np.concatenate([amap_abn.ravel(), amap_norm.ravel(), np.zeros(amap_abn.size, dtype=np.float32)])
            ap_ref = float(average_precision_score(y, s))
            self.assertLess(abs(res["voxel_ap_pooled"] - ap_ref), 1e-3, f"keep_exact={keep_exact}")
            self.assertGreater(res["max_dice"], 0.0)
            self.assertLess(res["mean_abn_dice"], res["max_dice"] + 1e-6)

    def test_froc_calibrator_multiscale_and_bilateral(self) -> None:
        roi = np.ones((16, 16, 16), dtype=bool)
        cal = NormalTemplateCalibrator((16, 16, 16))
        for _ in range(4):
            base = np.zeros((16, 16, 16), dtype=np.float32)
            base[2, 2, 2] = 5.0  # static anatomical hotspot on normals
            cal.update(base, roi)
        cal.finalize()

        abn = np.zeros((16, 16, 16), dtype=np.float32)
        abn[2, 2, 2] = 5.0  # hotspot suppressed after z-cal
        abn[8, 8, 8] = 1.0  # true novel anomaly
        z_abn = cal.transform(abn)
        self.assertGreater(z_abn[8, 8, 8], z_abn[2, 2, 2])

        ms = compute_multiscale_scores(abn, roi)
        self.assertGreaterEqual(ms["fg_max"], ms["fg_top100"])
        self.assertGreaterEqual(ms["fg_max"], ms["fg_p999"])
        self.assertIn("fg_smooth_max", ms)

        froc = FROCEvaluator(fp_rates=(0.5, 1.0), nms_radius=2)
        mask = np.zeros((16, 16, 16), dtype=bool)
        mask[8, 8, 8] = True
        froc.add(abn, mask, roi)
        froc.add(np.zeros((16, 16, 16), dtype=np.float32), np.zeros_like(mask), roi)
        fr = froc.compute(max_dice_thr=0.5)
        self.assertEqual(fr["n_gt_lesions"], 1.0)
        self.assertAlmostEqual(fr["lesion_recall_at_max_dice"], 1.0)

        bilat = aggregate_bilateral_scores(
            ["p0__L.npy", "p0__R.npy", "p1__L.npy", "p1__R.npy"],
            np.array([0, 0, 1, 1]),
            np.array(["normal", "normal", "abnormal/nodule", "abnormal/nodule"]),
            {"scores_fg": [0.1, 0.2, 0.15, 0.9]},
        )
        self.assertEqual(bilat["n_patients"], 2)
        self.assertAlmostEqual(bilat["scores"]["scores_fg"]["sample_auroc"], 1.0)

    def test_independent_val_anomalies_3d_and_multich(self) -> None:
        roi = np.ones((24, 24, 24), dtype=bool)
        roi[:2] = False
        vol1 = np.where(roi, 0.5, 0.0).astype(np.float32)
        vol3 = np.stack([vol1, vol1 * 0.8, vol1 * 0.6], axis=0)
        for task in INDEPENDENT_VAL_TASKS:
            out1, gt1 = generate_independent_val_anomaly(vol1, roi, task, seed=42)
            self.assertEqual(out1.shape, vol1.shape)
            self.assertTrue(gt1.any())
            np.testing.assert_array_equal(out1[~roi], vol1[~roi])
            out3, gt3 = generate_independent_val_anomaly(vol3, roi, task, seed=42)
            self.assertEqual(out3.shape, vol3.shape)
            self.assertTrue(gt3.any())
            np.testing.assert_array_equal(out3[:, ~roi], vol3[:, ~roi])

    def test_sample_operating_points(self) -> None:
        y_perf = np.array([0] * 10 + [1] * 10)
        s_perf = np.concatenate([np.linspace(0.0, 0.4, 10), np.linspace(0.6, 1.0, 10)])
        ops_perf = compute_sample_operating_points(y_perf, s_perf)
        self.assertAlmostEqual(ops_perf["sens_at_90spec"], 1.0)
        self.assertAlmostEqual(ops_perf["fpr_at_95sens"], 0.0)

        # Partial overlap: 10 normals [0..9], 10 abnormals [7.5..16.5] -> at FPR<=0.1 (thr>8), 8/10 abnormals >= 8.5 -> 0.9
        y_part = np.array([0] * 10 + [1] * 10)
        s_part = np.concatenate([np.arange(10, dtype=float), np.arange(10, dtype=float) + 7.5])
        ops_part = compute_sample_operating_points(y_part, s_part)
        self.assertAlmostEqual(ops_part["sens_at_90spec"], 0.9)
        self.assertAlmostEqual(ops_part["fpr_at_95sens"], 0.2)

        ops_single = compute_sample_operating_points(np.zeros(5), np.arange(5, dtype=float))
        self.assertTrue(np.isnan(ops_single["sens_at_90spec"]))
        self.assertTrue(np.isnan(ops_single["fpr_at_95sens"]))

    def test_mood_object_evaluator_and_scaled_thresholds(self) -> None:
        self.assertEqual(scaled_min_component_voxels((256, 256, 256)), 100)
        self.assertEqual(scaled_min_component_voxels((128, 128, 128)), 12)
        self.assertEqual(scaled_min_component_voxels((64, 128, 128)), 6)
        self.assertEqual(scaled_min_component_voxels((16, 16, 16)), 1)

        # Hand-verified 3-scan test at fixed threshold 0.5 with min_component_voxels=8
        ev = MoodObjectEvaluator(thresholds=(0.5,), min_component_voxels=8)

        # Scan 1 (abnormal): 1 GT lesion (4x4x4=64 vox), 1 overlapping pred (4x4x4=64 vox, inter=32, union=96 -> IoU=1/3,
        # weighted CoM strictly inside GT), 1 disjoint FP (8 vox), 1 tiny noise component (3 vox -> filtered out)
        gt1 = np.zeros((20, 20, 20), dtype=bool)
        gt1[2:6, 2:6, 2:6] = True
        amap1 = np.zeros((20, 20, 20), dtype=np.float32)
        amap1[2:6, 2:6, 4:8] = 0.7
        amap1[2:6, 2:6, 4:6] = 2.0  # pulls weighted CoM into z in [2..5], y in [2..5], x in [4..5] (inside GT)
        amap1[14:16, 14:16, 14:16] = 0.8  # 8-voxel disjoint FP
        amap1[18, 18, 15:18] = 0.95  # 3-voxel noise (< 8, must be ignored)
        ev.add(amap1, gt1)

        # Scan 2 (normal): 1 FP component (8 vox) -> +1 FP, +1 zero entry in Soft Instance IoU
        gt2 = np.zeros((20, 20, 20), dtype=bool)
        amap2 = np.zeros((20, 20, 20), dtype=np.float32)
        amap2[10:12, 10:12, 10:12] = 0.8
        ev.add(amap2, gt2)

        # Scan 3 (abnormal missed): 1 GT lesion, zero predictions -> +1 FN, +1 zero entry in Soft Instance IoU
        gt3 = np.zeros((20, 20, 20), dtype=bool)
        gt3[4:6, 4:6, 4:6] = True
        ev.add(np.zeros((20, 20, 20), dtype=np.float32), gt3)

        r = ev.compute()
        self.assertEqual(r["mood_object_tp"], 1.0)
        self.assertEqual(r["mood_object_fp"], 2.0)
        self.assertEqual(r["mood_object_fn"], 1.0)
        self.assertAlmostEqual(r["mood_object_f1"], 2.0 / 5.0, places=6)
        # Instance IoUs: [1/3 (gt1), 0.0 (fp1), 0.0 (fp2), 0.0 (gt3)] -> mean = 1/12
        self.assertAlmostEqual(r["soft_instance_iou"], (1.0 / 3.0) / 4.0, places=6)

        # Two separate predicted components both overlapping one GT lesion + negative threshold
        ev_neg = MoodObjectEvaluator(thresholds=(-2.0,), min_component_voxels=4)
        gt_big = np.zeros((16, 16, 16), dtype=bool)
        gt_big[4:10, 4:10, 4:6] = True  # 72 vox
        amap_neg = np.full((16, 16, 16), -5.0, dtype=np.float32)
        amap_neg[4:6, 4:6, 4:6] = -0.5  # 8 vox inside GT (IoU = 8/72 = 1/9)
        amap_neg[8:10, 8:10, 4:6] = -1.0  # 8 vox inside GT (IoU = 8/72 = 1/9), disconnected from first pred
        ev_neg.add(amap_neg, gt_big)
        r_neg = ev_neg.compute()
        self.assertEqual(r_neg["mood_object_tp"], 1.0)
        self.assertEqual(r_neg["mood_object_fp"], 0.0)
        self.assertAlmostEqual(r_neg["mood_object_f1"], 1.0, places=6)
        self.assertAlmostEqual(r_neg["soft_instance_iou"], 8.0 / 72.0, places=6)

        # Scale-agnostic normal-calibrated threshold sweep on large scores [1000..5000]
        rng = np.random.default_rng(123)
        cal = NormalTemplateCalibrator((16, 16, 16))
        for _ in range(4):
            cal.update(1000.0 + rng.normal(0.0, 5.0, size=(16, 16, 16)).astype(np.float32))
        thrs = cal.suggest_thresholds()
        self.assertIsNotNone(thrs)
        assert thrs is not None
        ev_cal = MoodObjectEvaluator(thresholds=thrs, min_component_voxels=8)
        gt_c = np.zeros((16, 16, 16), dtype=bool)
        gt_c[6:9, 6:9, 6:9] = True
        abn_c = (1000.0 + rng.normal(0.0, 5.0, size=(16, 16, 16))).astype(np.float32)
        abn_c[gt_c] = 4000.0
        ev_cal.add(abn_c, gt_c)
        ev_cal.add((1000.0 + rng.normal(0.0, 5.0, size=(16, 16, 16))).astype(np.float32), np.zeros_like(gt_c))
        r_cal = ev_cal.compute()
        self.assertAlmostEqual(r_cal["mood_object_f1"], 1.0, places=6)
        self.assertAlmostEqual(r_cal["soft_instance_iou"], 1.0, places=6)

    def test_explicit_resolution_and_report_plumbing(self) -> None:
        self.assertEqual(parse_resolution(128), (128, 128, 128))
        self.assertEqual(parse_resolution("256"), (256, 256, 256))
        self.assertEqual(parse_resolution("64x128x128"), (64, 128, 128))
        self.assertEqual(parse_resolution("64,128,128"), (64, 128, 128))
        self.assertEqual(format_resolution_tag((128, 128, 128)), "128")
        self.assertEqual(format_resolution_tag((64, 128, 128)), "64x128x128")
        self.assertEqual(format_resolution_display((128, 128, 128)), "128x128x128")
        for bad in (0, -16, "128x128", "abc", True):
            with self.assertRaises(ValueError):
                parse_resolution(bad)  # type: ignore[arg-type]

        from anomalib.benchmark3d import runner as R

        parser = R.build_arg_parser()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENMOOD_RESOLUTION", None)
            os.environ.pop("MOOD3D_RESOLUTION", None)
            # 'list' works without --resolution
            self.assertEqual(R.resolve_cli_resolution(parser, parser.parse_args(["list"])), (128, 128, 128))
            # 'run' and 'prepare' require an explicit resolution choice
            with self.assertRaises(SystemExit):
                R.resolve_cli_resolution(parser, parser.parse_args(["run", "patchcore3d", "--dataset", "bhsd"]))
            with self.assertRaises(SystemExit):
                R.resolve_cli_resolution(parser, parser.parse_args(["prepare", "--dataset", "bhsd"]))
            # Explicit --resolution, anisotropic DxHxW, and legacy --size alias all resolve cleanly
            self.assertEqual(R.resolve_cli_resolution(parser, parser.parse_args(["run", "patchcore3d", "--resolution", "256"])), (256, 256, 256))
            self.assertEqual(
                R.resolve_cli_resolution(parser, parser.parse_args(["run", "patchcore3d", "--resolution", "64x128x128"])),
                (64, 128, 128),
            )
            self.assertEqual(R.resolve_cli_resolution(parser, parser.parse_args(["run", "patchcore3d", "--size", "192"])), (192, 192, 192))

        with mock.patch.dict(os.environ, {"MOOD3D_RESOLUTION": "192x192x192"}):
            self.assertEqual(R.resolve_cli_resolution(parser, parser.parse_args(["run", "patchcore3d"])), (192, 192, 192))

        # Distinct isotropic and anisotropic paths never collide
        saved_ds, saved_sz = R.DATASET, R.SIZE
        try:
            R.DATASET = "bhsd"
            R.SIZE = (128, 128, 128)
            p128 = (R.cache_dir(), R.val_root(), R.run_dir(False, 0.0), R._calibrated_scale_path())
            R.SIZE = (256, 256, 256)
            p256 = (R.cache_dir(), R.val_root(), R.run_dir(False, 0.0), R._calibrated_scale_path())
            R.SIZE = (64, 128, 128)
            paniso = (R.cache_dir(), R.val_root(), R.run_dir(False, 0.0), R._calibrated_scale_path())
            self.assertTrue(str(p128[0]).endswith("bhsd_128"))
            self.assertTrue(str(p256[0]).endswith("bhsd_256"))
            self.assertTrue(str(paniso[0]).endswith("bhsd_64x128x128"))
            self.assertEqual(len({p128, p256, paniso}), 3)
        finally:
            R.DATASET, R.SIZE = saved_ds, saved_sz

        # Verify report module collects resolution and new Task 1 + Task 2 metrics
        from anomalib.benchmark3d import report as v3_report

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mf = root / "bhsd/runs/spectre256_smooth0/patchcore3d/metrics.json"
            mf.parent.mkdir(parents=True, exist_ok=True)
            mf.write_text(
                json.dumps({
                    "method": "patchcore3d",
                    "encoder": "spectre",
                    "resolution": [256, 256, 256],
                    "resolution_str": "256x256x256",
                    "sample_auroc": 0.85,
                    "sample_auroc_fg": 0.88,
                    "sample_ap_fg": 0.86,
                    "sample_sens_at_90spec_fg": 0.72,
                    "sample_fpr_at_95sens_fg": 0.31,
                    "voxel_ap": 0.25,
                    "voxel_ap_pooled": 0.27,
                    "mood_object_f1": 0.44,
                    "soft_instance_iou": 0.21,
                })
            )
            rows = v3_report.collect_runs(root, root / "missing.csv", None)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["resolution"], "256x256x256")
            self.assertAlmostEqual(rows[0]["sample_ap_fg"], 0.86)
            self.assertAlmostEqual(rows[0]["sample_sens_at_90spec_fg"], 0.72)
            self.assertAlmostEqual(rows[0]["sample_fpr_at_95sens_fg"], 0.31)
            self.assertAlmostEqual(rows[0]["mood_object_f1"], 0.44)
            self.assertAlmostEqual(rows[0]["soft_instance_iou"], 0.21)


class TestVolumetricDataAndPrep(unittest.TestCase):
    """Test volumetric batch/validators, dataset splitting, multi-ch, and PI-CAI center balance."""

    def test_validators_and_batch(self) -> None:
        arr = np.random.rand(1, 2, 16, 16, 16).astype(np.float32)
        msk = np.zeros((1, 16, 16, 16), dtype=bool)
        msk[0, 4:6, 4:6, 4:6] = True
        b = NumpyVolumetricBatch(image=arr, gt_mask=msk, gt_label=np.array([True]))
        self.assertEqual(b.image.shape, (1, 2, 16, 16, 16))
        nv = NumpyVolumetricValidator()
        self.assertEqual(nv.validate_image(arr[0]).shape, (2, 16, 16, 16))

        tv = TorchVolumetricValidator()
        t_img = torch.rand(1, 16, 16, 16) * 2.5
        self.assertTrue(torch.allclose(tv.validate_image(t_img), t_img))
        self.assertEqual(tv.validate_gt_mask(torch.ones(1, 16, 16, 16)).dtype, torch.bool)
        self.assertEqual(tv.validate_gt_label(torch.tensor(1.0)).dtype, torch.bool)

    def test_dataset_split_multich_and_cache_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(10):
                np.save(root / f"vol_{i:02d}.npy", np.random.rand(3, 8, 8, 8).astype(np.float16))
            np.save(root / "cache_volumetric_train_0.lst.npy", np.array(["dummy"]))
            ds_tr = Numpy3dVolumetricDataset(root, split="train", val_split_ratio=0.2, caching=False)
            ds_va = Numpy3dVolumetricDataset(root, split="val", val_split_ratio=0.2, caching=False)
            self.assertEqual(len(ds_tr), 8)
            self.assertEqual(len(ds_va), 2)
            self.assertEqual(tuple(ds_tr[0].image.shape), (3, 8, 8, 8))

    def test_picai_center_balanced_order(self) -> None:
        from anomalib.benchmark3d import prepare as P

        pools = {f"center_{c}": [(f"case_{c}_{i}", f"center_{c}") for i in range(10)] for c in range(3)}
        ordered = P.build_center_balanced_train_order(pools, seed=0)
        self.assertEqual(len(ordered), 30)
        tr_centers = [x[1] for x in ordered[:27]]
        val_centers = [x[1] for x in ordered[27:]]
        self.assertEqual(set(tr_centers), {"center_0", "center_1", "center_2"})
        self.assertEqual(set(val_centers), {"center_0", "center_1", "center_2"})


class TestEncodersStatsAndGenerators(unittest.TestCase):
    """Test encoders, feature_scale pickling, MultiVariateGaussian shrinkage, and generators."""

    def test_resenc_32_and_forward_2d(self) -> None:
        enc = ResEncLAdapter(input_channels=1, pretrained_path=None)
        out = enc(torch.randn(1, 1, 32, 32, 32))
        self.assertEqual(tuple(out["layer4"].shape), (1, 320, 2, 2, 2))

        u = ResidualEncoderUNetAdapter(
            input_channels=1,
            n_stages=4,
            features_per_stage=[16, 32, 64, 128],
            kernel_sizes=[3] * 4,
            strides=[1, 2, 2, 2],
            n_blocks_per_stage=[1] * 4,
            n_conv_per_stage_decoder=[1] * 4,
        )
        self.assertEqual(tuple(u.forward_2d(torch.randn(1, 1, 16, 16)).shape), (1, 8, 8, 8, 512))

    def test_feature_scale_pickling_and_calibration(self) -> None:
        from dynamic_network_architectures.architectures.primus import Primus

        arch = {
            "input_channels": 1,
            "embed_dim": 48,
            "patch_embed_size": (8, 8, 8),
            "input_shape": (32, 32, 32),
            "encoder_eva_depth": 2,
            "encoder_eva_numheads": 2,
            "init_values": None,
            "scale_attn_inner": False,
        }
        net = Primus(input_channels=1, embed_dim=48, patch_embed_size=(8, 8, 8), num_classes=1, eva_depth=2,
                     eva_numheads=2, input_shape=(32, 32, 32), use_rot_pos_emb=True)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "primus.pth"
            torch.save({"network_weights": net.state_dict(), "nnssl_adaptation_plan": {"architecture_plans": {"arch_kwargs": arch}}}, ckpt)
            enc = PrimusAdapter(input_channels=3, input_shape=(32, 32, 32), pretrained_path=str(ckpt), transpose_zyx=True).eval()
        scales = calibrate_encoder_feature_scale(enc, [torch.rand(3, 32, 32, 32)])
        enc.set_feature_scale(scales)
        blob = pickle.dumps(enc)
        enc2 = pickle.loads(blob)
        out = enc2(torch.rand(1, 3, 32, 32, 32))
        self.assertGreater(len(out), 0)

    def test_mvg_shrinkage_perlin_ssn_manytasks(self) -> None:
        mvg = MultiVariateGaussian()
        tiny_feats = torch.randn(32, 16, 10) * 1e-3
        mean, inv_cov = mvg.fit(tiny_feats)
        self.assertTrue(torch.isfinite(inv_cov).all())
        self.assertGreater(float(inv_cov.abs().max()), 10.0)

        pgen = PerlinAnomalyGenerator(anomaly_source_path=None, probability=1.0)
        aug, msk = pgen(torch.rand(1, 1, 16, 16, 16) + 0.2)
        self.assertEqual(aug.shape, (1, 1, 16, 16, 16))
        self.assertGreater(float(msk.sum()), 0.0)

        # Statistical check over several draws that 3D Perlin anomaly is non-empty when sampled positive
        found_pos = False
        for _ in range(15):
            s_msk = SsnAnomalyGenerator.generate_perlin_3d(1, 16, 16, 16)
            if s_msk.sum() > 0:
                found_pos = True
                self.assertEqual(int(s_msk.max()), 1)
                break
        self.assertTrue(found_pos)

        vol = np.zeros((1, 8, 8, 8), dtype=np.float32)
        vol[0, 1, 2, 3] = 1.0  # asymmetric marker at (x=1, y=2, z=3)
        mask = np.ones((8, 8, 8), dtype=bool)
        vols = [(vol.copy(), mask.copy())]
        saw_x_flip = False
        ds_mt = ManyTasksDataset(vols, [lambda s, m: (s, np.zeros(m.shape, dtype=np.float32))])
        for s_seed in range(20):
            np.random.seed(s_seed)
            out_n, _, _ = ds_mt[0]
            if out_n[0, 6, 2, 3] == 1.0:
                saw_x_flip = True
                break
        self.assertTrue(saw_x_flip, "ManyTasksDataset should flip left-right axis (X = dim 1)")


class TestAllMethodsAndNewBaselines(unittest.TestCase):
    """Test every fixed 3D method + AtlasZScore3D, SliceDINOv2PatchCore, SlidingWindow3D, and Registry."""

    def test_fixed_methods_smoke(self) -> None:
        x = torch.rand(1, 1, 32, 32, 32)
        x64 = torch.rand(1, 1, 64, 64, 64)
        x3 = torch.rand(1, 3, 32, 32, 32)
        cfg = {"pretrained_path": None}

        # ReconAE param reduction & cevae combi
        rae = ReconAE(model_type="vae", input_size=(128, 128, 128), **QUIET)
        self.assertLess(sum(p.numel() for p in rae.parameters()), 35_000_000)
        ce = ReconAE(model_type="cevae", input_size=(64, 64, 64), in_channels=3, **QUIET).eval()
        self.assertEqual(ce.model.ce_score_mode, "combi")
        self.assertEqual(tuple(ce(torch.rand(1, 3, 64, 64, 64)).anomaly_map.shape), (1, 1, 64, 64, 64))

        # DSR3D separate general reconstruction network
        dsr = Dsr(encoder_name="resencl", input_channels=1, encoder_config=cfg, **QUIET)
        self.assertTrue(hasattr(dsr.model, "general_reconstruction_network"))
        dsr.model.eval()
        self.assertEqual(tuple(dsr.model(x64).anomaly_map.shape), (1, 64, 64, 64))

        # EfficientAd3D PDN3D student + no ImageNette in 3D (6-stage Encoder3D requires >=128^3)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x128 = torch.rand(1, 1, 128, 128, 128, device=dev)
        ead = EfficientAd(encoder_name="resencl", input_channels=1, encoder_config=cfg, **QUIET).to(dev)
        self.assertEqual(type(ead.model.student).__name__, "PDN3D")
        ead.model.train()
        l_st, l_ae, l_stae = ead.model(x128, batch_imagenet=None)
        self.assertTrue(torch.isfinite(l_st + l_ae + l_stae))
        ead.model.eval()
        self.assertEqual(tuple(ead.model(x128).anomaly_map.shape), (1, 1, 128, 128, 128))
        del ead, x128
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # GANomaly3D trainable feature_head & Sigmoid
        gan = Ganomaly(batch_size=1, encoder_name="resencl", input_channels=1, encoder_config=cfg, **QUIET)
        self.assertTrue(hasattr(gan.model.discriminator, "feature_head"))
        gan.model.eval()
        self.assertEqual(tuple(gan.model(x).anomaly_map.shape), (1, 1, 32, 32, 32))

        # SelfSupAD multi-channel + BCE logits
        ss = SelfSupAD(aug_type="pii", in_channels=3, **QUIET)
        ss.model.train()
        self.assertTrue(torch.isfinite(ss.model(x3)))
        ss.model.eval()
        self.assertEqual(tuple(ss.model(x3).anomaly_map.shape), (1, 1, 32, 32, 32))

        # cDDPM3D EMA + deterministic eval
        ddpm = Cddpm(base_width=16, timesteps=16, sampling_timesteps=2, test_timestep=4, n_ensemble=2, in_channels=3, **QUIET)
        ddpm.model.train()
        self.assertTrue(torch.isfinite(ddpm.model(x3)))
        ddpm.model.update_ema()
        ddpm.model.eval()
        o1, o2 = ddpm.model(x3), ddpm.model(x3)
        self.assertEqual(float((o1.anomaly_map - o2.anomaly_map).abs().max()), 0.0)

        # SADM Dice empty normal + GroupNorm + multi-ch
        self.assertEqual(float(SadmLoss._dice_loss(torch.zeros(1, 1, 8, 8, 8), torch.zeros(1, 1, 8, 8, 8))), 0.0)
        sadm = Sadm(input_channels=3, encoder_name="resencl", encoder_config=cfg, **QUIET).eval()
        self.assertEqual(tuple(sadm.model(x3).anomaly_map.shape), (1, 1, 32, 32, 32))

        # CFlow3D stays eval, CFA radius Parameter, DFM/FRE, UniNet normal-only
        cf = Cflow(layers=("layer2", "layer3", "layer4"), encoder_name="resencl", input_channels=1, encoder_config=cfg, **QUIET)
        cf.model.eval()
        _ = cf.model(x64)
        self.assertFalse(cf.model.decoders.training)

        cfa = Cfa(encoder_name="resencl", input_channels=1, encoder_config=cfg, **QUIET)
        self.assertIsInstance(cfa.model.radius, nn.Parameter)

        fre = Fre(layer="layer3", encoder_name="resencl", input_channels=3, encoder_config=cfg, **QUIET).eval()
        self.assertEqual(tuple(fre.model(x3).anomaly_map.shape), (1, 1, 32, 32, 32))

        uni = UniNet(encoder_name="resencl", input_channels=1, encoder_config=cfg, **QUIET)
        uni.model.train()
        self.assertTrue(torch.isfinite(uni.model(x64, labels=torch.zeros(1))))

    def test_new_baselines_sliding_window_and_registry(self) -> None:
        x3 = torch.rand(1, 3, 16, 32, 32)
        az = AtlasZScore3D(input_channels=3)
        az.model.train()
        az.model(x3)
        az.model(torch.rand(1, 3, 16, 32, 32))
        az.fit()
        az.model.eval()
        o_az = az.model(x3)
        self.assertEqual(tuple(o_az.anomaly_map.shape), (1, 1, 16, 32, 32))

        sd = SliceDINOv2PatchCore(input_channels=2, pretrained=False, max_bank_tokens=128)
        x2 = torch.rand(1, 2, 16, 32, 32)
        sd.model.train()
        sd.model(x2)
        sd.fit()
        sd.model.eval()
        self.assertEqual(tuple(sd.model(x2).anomaly_map.shape), (1, 1, 16, 32, 32))

        # Regression test: SliceDINOv2PatchCore must sample interior foreground columns (no stride-aliasing onto col=0)
        torch.manual_seed(0)
        n_sl, gh, gw = 64, 16, 16
        cols = torch.arange(gw).view(1, 1, gw).expand(n_sl, gh, gw).reshape(-1, 1).float()
        fg = torch.zeros((n_sl, gh, gw), dtype=torch.bool)
        fg[:, 4:12, 4:12] = True
        sampled = sd.model._sample_volume_tokens(cols, fg.reshape(-1), cap=512)
        unique_cols = set(sampled.squeeze(1).long().tolist())
        self.assertGreaterEqual(len(unique_cols & set(range(4, 12))), 6, f"Expected interior cols, got {unique_cols}")
        self.assertGreater(float((sampled.squeeze(1) >= 4).float().mean()), 0.8)

        sw = SlidingWindowInferer3D(az.model, roi_size=(12, 24, 24), overlap=0.25)
        o_sw = sw(torch.rand(1, 3, 20, 36, 36))
        self.assertEqual(tuple(o_sw.anomaly_map.shape), (1, 1, 20, 36, 36))

        @register_3d_model("unit_test_dummy_3d", default_epochs=1)
        class Dummy(nn.Module):
            def forward(self, b: torch.Tensor):
                from anomalib.data import InferenceBatch

                return InferenceBatch(pred_score=b.new_zeros((b.shape[0],)), anomaly_map=b[:, :1])

        self.assertIn("unit_test_dummy_3d", get_registered_models())
        self.assertIsInstance(Dummy(), Base3DAnomalyModel)


if __name__ == "__main__":
    unittest.main()
