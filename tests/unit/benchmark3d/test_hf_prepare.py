# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for HF native-resolution dataset preparation, variants, MOOD Abdomen, and CT-RATE manifest."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]

from anomalib.benchmark3d import prepare as P
from anomalib.benchmark3d import variants as PV


def _write_nii(path: Path, data: np.ndarray, voxel_mm: float = 2.0) -> None:
    """Save an isotropic RAS NIfTI volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    aff = np.diag([voxel_mm, voxel_mm, voxel_mm, 1.0])
    aff[:3, 3] = -np.array(data.shape, dtype=np.float64) * voxel_mm / 2.0
    nib.save(nib.Nifti1Image(data, aff), str(path))


def _sphere_mask(shape: tuple[int, int, int], center: tuple[float, float, float], radius: float) -> np.ndarray:
    """Create a spherical binary mask."""
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return (((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) <= radius**2).astype(np.uint8)


class TestHfNativePrep(unittest.TestCase):
    """Test native-resolution HF preparation, multimodal variants, MOOD Abdomen, and CT-RATE privacy."""

    def test_lidc_cropped_prep_and_flip_x_multi_res(self) -> None:
        shape = (40, 40, 40)
        body = _sphere_mask(shape, (20, 20, 20), 15)
        img = np.where(body > 0, 100.0, -1000.0).astype(np.int16)
        # Put bright unilateral landmark + lesion on +x side (axis 0 >= 25) to verify flip_x moves it to -x.
        img[25:30, 18:23, 18:23] = 400
        les = _sphere_mask(shape, (27, 20, 20), 3)

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            hf_dir = tmp / "hf_lidc"
            _write_nii(hf_dir / "train/imgs/c0.nii.gz", img, voxel_mm=4.0)
            _write_nii(hf_dir / "train/body_masks/c0.nii.gz", body, voxel_mm=4.0)
            _write_nii(hf_dir / "test/imgs/normal/n0.nii.gz", img, voxel_mm=4.0)
            _write_nii(hf_dir / "test/body_masks/normal/n0.nii.gz", body, voxel_mm=4.0)
            _write_nii(hf_dir / "test/imgs/abnormal/small/a0.nii.gz", img, voxel_mm=4.0)
            _write_nii(hf_dir / "test/body_masks/abnormal/small/a0.nii.gz", body, voxel_mm=4.0)
            _write_nii(hf_dir / "test/labels/abnormal/small/a0.nii.gz", les, voxel_mm=4.0)

            manifest = {
                "dataset": "lidc",
                "box_mm": [160.0, 160.0, 160.0],
                "window_hu": [-1000.0, 400.0],
                "splits": {
                    "train_all": [
                        {
                            "id": "c0",
                            "stem": "c0",
                            "file": "train/imgs/c0.nii.gz",
                            "body_mask": "train/body_masks/c0.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                            "flip_x": True,
                        },
                    ],
                    "test_normal": [
                        {
                            "id": "n0",
                            "stem": "n0",
                            "file": "test/imgs/normal/n0.nii.gz",
                            "body_mask": "test/body_masks/normal/n0.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                            "flip_x": False,
                        },
                    ],
                    "test_abnormal": [
                        {
                            "id": "a0",
                            "stem": "a0",
                            "cat": "small",
                            "file": "test/imgs/abnormal/small/a0.nii.gz",
                            "body_mask": "test/body_masks/abnormal/small/a0.nii.gz",
                            "label": "test/labels/abnormal/small/a0.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                            "flip_x": True,
                        },
                    ],
                },
            }
            (hf_dir / "split_manifest.json").write_text(json.dumps(manifest))

            for size in ((32, 32, 32), (16, 24, 24)):
                cache = tmp / f"cache_{size[0]}x{size[1]}x{size[2]}"
                P._prepare_from_hf_cropped("lidc", hf_dir, cache, size=size, workers=1)

                tr = np.load(cache / "train/0000_c0.npy")
                te_n = np.load(cache / "test/imgs/normal/n0.npy")
                te_a = np.load(cache / "test/imgs/abnormal/small/a0.npy")
                lb_n = np.load(cache / "test/labels/normal/n0.npy")
                lb_a = np.load(cache / "test/labels/abnormal/small/a0.npy")

                self.assertEqual(tr.shape, size)
                self.assertEqual(te_n.shape, size)
                self.assertEqual(te_a.shape, size)
                self.assertEqual(tr.dtype, np.float16)
                self.assertEqual(lb_a.dtype, np.uint8)
                self.assertEqual(int(lb_n.sum()), 0)
                self.assertGreater(int(lb_a.sum()), 0)

                # flip_x=True mirrored the bright feature and lesion along axis 0 into the lower half.
                mid_x = size[0] // 2
                self.assertGreater(float(te_a[:mid_x].max()), float(te_n[:mid_x].max()))
                self.assertGreater(int(lb_a[:mid_x].sum()), int(lb_a[mid_x:].sum()))

                out_mf = json.loads((cache / "split_manifest.json").read_text())
                self.assertEqual(out_mf["counts"]["train_all"], 1)
                self.assertEqual(out_mf["counts"]["test_abnormal"], 1)
                self.assertEqual(out_mf["counts"]["subtypes"], {"small": 1})

    def test_picai_and_variants_multi_res(self) -> None:
        shape = (36, 36, 36)
        rng = np.random.default_rng(1)
        t2 = rng.uniform(50.0, 500.0, size=shape).astype(np.float32)
        adc = rng.uniform(200.0, 2200.0, size=shape).astype(np.uint16)
        hbv = rng.uniform(10.0, 900.0, size=shape).astype(np.float32)
        les = _sphere_mask(shape, (18, 18, 18), 3)

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            raw = tmp / "raw"
            hf_dir = raw / "hf_picai"
            for sp_rel in ("train/imgs/p0", "test/imgs/normal/n0", "test/imgs/abnormal/isup2/a0"):
                _write_nii(hf_dir / f"{sp_rel}_t2w.nii.gz", t2, voxel_mm=3.0)
                _write_nii(hf_dir / f"{sp_rel}_adc.nii.gz", adc, voxel_mm=3.0)
                _write_nii(hf_dir / f"{sp_rel}_hbv.nii.gz", hbv, voxel_mm=3.0)
            _write_nii(hf_dir / "test/labels/abnormal/isup2/a0.nii.gz", les, voxel_mm=3.0)

            manifest = {
                "dataset": "picai",
                "box_mm": [108.0, 108.0, 108.0],
                "window_hu": None,
                "splits": {
                    "train_all": [
                        {
                            "id": "p0",
                            "stem": "p0",
                            "file": "train/imgs/p0_t2w.nii.gz",
                            "t2w": "train/imgs/p0_t2w.nii.gz",
                            "adc": "train/imgs/p0_adc.nii.gz",
                            "hbv": "train/imgs/p0_hbv.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                        },
                    ],
                    "test_normal": [
                        {
                            "id": "n0",
                            "stem": "n0",
                            "file": "test/imgs/normal/n0_t2w.nii.gz",
                            "t2w": "test/imgs/normal/n0_t2w.nii.gz",
                            "adc": "test/imgs/normal/n0_adc.nii.gz",
                            "hbv": "test/imgs/normal/n0_hbv.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                        },
                    ],
                    "test_abnormal": [
                        {
                            "id": "a0",
                            "stem": "a0",
                            "cat": "isup2",
                            "file": "test/imgs/abnormal/isup2/a0_t2w.nii.gz",
                            "t2w": "test/imgs/abnormal/isup2/a0_t2w.nii.gz",
                            "adc": "test/imgs/abnormal/isup2/a0_adc.nii.gz",
                            "hbv": "test/imgs/abnormal/isup2/a0_hbv.nii.gz",
                            "label": "test/labels/abnormal/isup2/a0.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                        },
                    ],
                },
            }
            (hf_dir / "split_manifest.json").write_text(json.dumps(manifest))

            with mock.patch.dict(os.environ, {"OPENMOOD_SOURCE": "hf", "MOOD3D_SOURCE": "hf"}):
                for size in ((32, 32, 32), (16, 24, 24)):
                    tag = f"{size[0]}" if len(set(size)) == 1 else f"{size[0]}x{size[1]}x{size[2]}"
                    c_t2 = tmp / f"picai_{tag}"
                    P._prepare_from_hf_cropped("picai", hf_dir, c_t2, size=size, workers=1)
                    self.assertEqual(np.load(c_t2 / "train/0000_p0.npy").shape, size)

                    for var in ("picai_adc", "picai_hbv"):
                        c_var = tmp / f"{var}_{tag}"
                        summ = PV.prepare_variant(var, c_t2, c_var, raw, workers=1, size=size)
                        self.assertEqual(summ["n_failed"], 0)
                        self.assertEqual(np.load(c_var / "test/imgs/abnormal/isup2/a0.npy").shape, size)

                    c_mm = tmp / f"picai_mm_{tag}"
                    summ_mm = PV.prepare_variant("picai_mm", c_t2, c_mm, raw, workers=1, size=size)
                    self.assertEqual(summ_mm["n_failed"], 0)
                    mm = np.load(c_mm / "test/imgs/abnormal/isup2/a0.npy")
                    self.assertEqual(mm.shape, (3, *size))
                    self.assertEqual(mm.dtype, np.float16)

    def test_autopet_and_variants_multi_res(self) -> None:
        shape = (36, 36, 36)
        body = _sphere_mask(shape, (18, 18, 18), 12)
        ct = np.where(body > 0, 50.0, -1000.0).astype(np.float32)
        pet = np.where(body > 0, 2.5, 0.0).astype(np.float32)
        # Simulate black-boxed neck-up cut (upper z slices zeroed/air).
        ct[:, :, -4:] = -1000.0
        pet[:, :, -4:] = 0.0
        body[:, :, -4:] = 0
        les = _sphere_mask(shape, (18, 18, 16), 3)

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            raw = tmp / "raw"
            hf_dir = raw / "hf_autopet"
            _write_nii(hf_dir / "train/imgs/p0_ct.nii.gz", ct, voxel_mm=4.0)
            _write_nii(hf_dir / "train/imgs/p0_pet.nii.gz", pet, voxel_mm=4.0)
            _write_nii(hf_dir / "train/body_masks/p0.nii.gz", body, voxel_mm=4.0)
            _write_nii(hf_dir / "test/imgs/normal/n0_ct.nii.gz", ct, voxel_mm=4.0)
            _write_nii(hf_dir / "test/imgs/normal/n0_pet.nii.gz", pet, voxel_mm=4.0)
            _write_nii(hf_dir / "test/body_masks/normal/n0.nii.gz", body, voxel_mm=4.0)
            _write_nii(hf_dir / "test/imgs/abnormal/small_burden/a0_ct.nii.gz", ct, voxel_mm=4.0)
            _write_nii(hf_dir / "test/imgs/abnormal/small_burden/a0_pet.nii.gz", pet, voxel_mm=4.0)
            _write_nii(hf_dir / "test/body_masks/abnormal/small_burden/a0.nii.gz", body, voxel_mm=4.0)
            _write_nii(hf_dir / "test/labels/abnormal/small_burden/a0.nii.gz", les, voxel_mm=4.0)

            manifest = {
                "dataset": "autopet",
                "box_mm": [144.0, 144.0, 144.0],
                "window_hu": [-160.0, 240.0],
                "splits": {
                    "train_all": [
                        {
                            "id": "p0",
                            "stem": "p0",
                            "file": "train/imgs/p0_ct.nii.gz",
                            "pet": "train/imgs/p0_pet.nii.gz",
                            "body_mask": "train/body_masks/p0.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                        },
                    ],
                    "test_normal": [
                        {
                            "id": "n0",
                            "stem": "n0",
                            "file": "test/imgs/normal/n0_ct.nii.gz",
                            "pet": "test/imgs/normal/n0_pet.nii.gz",
                            "body_mask": "test/body_masks/normal/n0.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                        },
                    ],
                    "test_abnormal": [
                        {
                            "id": "a0",
                            "stem": "a0",
                            "cat": "small_burden",
                            "file": "test/imgs/abnormal/small_burden/a0_ct.nii.gz",
                            "pet": "test/imgs/abnormal/small_burden/a0_pet.nii.gz",
                            "body_mask": "test/body_masks/abnormal/small_burden/a0.nii.gz",
                            "label": "test/labels/abnormal/small_burden/a0.nii.gz",
                            "center_ras": [0.0, 0.0, 0.0],
                        },
                    ],
                },
            }
            (hf_dir / "split_manifest.json").write_text(json.dumps(manifest))

            with mock.patch.dict(os.environ, {"OPENMOOD_SOURCE": "hf", "MOOD3D_SOURCE": "hf"}):
                c_ct = tmp / "autopet_16x24x24"
                P._prepare_from_hf_cropped("autopet", hf_dir, c_ct, size=(16, 24, 24), workers=1)
                self.assertEqual(np.load(c_ct / "train/0000_p0.npy").shape, (16, 24, 24))

                c_pet = tmp / "autopet_pet_16x24x24"
                summ_pet = PV.prepare_variant("autopet_pet", c_ct, c_pet, raw, workers=1, size=(16, 24, 24))
                self.assertEqual(summ_pet["n_failed"], 0)
                self.assertEqual(np.load(c_pet / "train/0000_p0.npy").shape, (16, 24, 24))

                c_mm = tmp / "autopet_mm_16x24x24"
                summ_mm = PV.prepare_variant("autopet_mm", c_ct, c_mm, raw, workers=1, size=(16, 24, 24))
                self.assertEqual(summ_mm["n_failed"], 0)
                self.assertEqual(np.load(c_mm / "test/imgs/abnormal/small_burden/a0.npy").shape, (2, 16, 24, 24))

    def test_mood_abdom_prep_with_unlabelled_med_multi_res(self) -> None:
        shape = (64, 64, 64)
        fg = _sphere_mask(shape, (32, 32, 32), 20)
        img = (fg.astype(np.float32) * 0.6).astype(np.float32)
        les = _sphere_mask(shape, (32, 32, 32), 6)

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            raw = tmp / "raw"
            _write_nii(raw / "mood_abdom_train/tr0.nii.gz", img, voxel_mm=1.0)
            _write_nii(raw / "mood_abdom_test/imgs/normal/n0.nii.gz", img, voxel_mm=1.0)
            _write_nii(raw / "mood_abdom_test/imgs/abnormal/toy/t0.nii.gz", img, voxel_mm=1.0)
            _write_nii(raw / "mood_abdom_test/labels/abnormal/toy/t0.nii.gz", les, voxel_mm=1.0)
            _write_nii(raw / "mood_abdom_test/imgs/abnormal/bq/b0.nii.gz", img, voxel_mm=1.0)  # unannotated medical

            with mock.patch("anomalib.benchmark3d.prepare.download_mood_abdom"):
                for size in ((32, 32, 32), (16, 24, 24)):
                    dst = tmp / f"cache_{size[0]}x{size[1]}x{size[2]}"
                    P.prepare_mood_abdom(raw, dst, size=size, workers=1)

                    tr = np.load(dst / "train/tr0.npy")
                    n_lbl = np.load(dst / "test/labels/normal/n0.npy")
                    t_lbl = np.load(dst / "test/labels/abnormal/toy/t0.npy")
                    bq_img = np.load(dst / "test/imgs/abnormal/bq/b0.npy")
                    self.assertEqual(tr.shape, size)
                    self.assertEqual(tr.dtype, np.float16)
                    self.assertEqual(bq_img.shape, size)
                    self.assertEqual(int(n_lbl.sum()), 0)
                    self.assertGreater(int(t_lbl.sum()), 0)
                    self.assertFalse((dst / "test/labels/abnormal/bq/b0.npy").exists())

                    cats = json.loads((dst / "categories.json").read_text())
                    self.assertEqual(cats["abnormal"], ["bq", "toy"])
                    self.assertEqual(cats["pixel_labelled"], ["abnormal/toy/t0.npy"])

    def test_ctrate_manifest_privacy_and_counts(self) -> None:
        mf_path = _REPO_ROOT / "src/anomalib/benchmark3d/manifests/ctrate_cases.json"
        self.assertTrue(mf_path.exists())
        data = json.loads(mf_path.read_text())
        self.assertEqual(len(data["splits"]["train_all"]), 1263)
        self.assertEqual(len(data["splits"]["test_normal"]), 421)
        self.assertEqual(len(data["splits"]["test_abnormal"]), 421)
        forbidden = {"age", "sex_m", "findings"}
        for sp in ("train_all", "test_normal", "test_abnormal"):
            for rec in data["splits"][sp]:
                self.assertTrue(forbidden.isdisjoint(rec.keys()), f"Forbidden key leaked in {sp}: {rec}")

    def test_atomic_save_npy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            dst = Path(tmp_s) / "sub/vol.npy"
            orig = np.arange(8, dtype=np.float16).reshape(2, 2, 2)
            P._atomic_save_npy(dst, orig)
            self.assertTrue(np.array_equal(np.load(dst), orig))
            self.assertEqual([p.name for p in dst.parent.iterdir()], ["vol.npy"])

            def _fail_save(fobj, _arr) -> None:
                fobj.write(b"partial")
                raise RuntimeError("simulated crash")

            with mock.patch("anomalib.benchmark3d.prepare.np.save", side_effect=_fail_save):
                with self.assertRaises(RuntimeError):
                    P._atomic_save_npy(dst, np.zeros((2, 2, 2), dtype=np.float16))

            self.assertTrue(np.array_equal(np.load(dst), orig))
            self.assertEqual([p.name for p in dst.parent.iterdir()], ["vol.npy"])

    def test_download_hf_cropped_resumes_incomplete_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            raw = Path(tmp_s) / "Dataset237_LIDC"
            hf_dir = raw.parent / "hf_lidc"
            hf_dir.mkdir(parents=True, exist_ok=True)
            manifest = {
                "splits": {
                    "train_all": [{"file": "train/imgs/c0.nii.gz", "body_mask": "train/body_masks/c0.nii.gz"}],
                    "test_normal": [{"file": "test/imgs/normal/n0.nii.gz", "body_mask": "test/body_masks/normal/n0.nii.gz"}],
                    "test_abnormal": [
                        {
                            "file": "test/imgs/abnormal/small/a0.nii.gz",
                            "body_mask": "test/body_masks/abnormal/small/a0.nii.gz",
                            "label": "test/labels/abnormal/small/a0.nii.gz",
                        }
                    ],
                }
            }
            rels = [
                "train/imgs/c0.nii.gz",
                "train/body_masks/c0.nii.gz",
                "test/imgs/normal/n0.nii.gz",
                "test/body_masks/normal/n0.nii.gz",
                "test/imgs/abnormal/small/a0.nii.gz",
                "test/body_masks/abnormal/small/a0.nii.gz",
                "test/labels/abnormal/small/a0.nii.gz",
            ]
            # Corrupt manifest triggers snapshot
            (hf_dir / "split_manifest.json").write_text("{corrupt")
            with mock.patch("anomalib.benchmark3d.prepare._hf_snapshot", return_value=hf_dir) as snap:
                P._download_hf_cropped("lidc", raw, required_keys=("file", "body_mask", "label"))
                self.assertEqual(snap.call_count, 1)

            # Valid manifest with one missing file still resumes snapshot
            (hf_dir / "split_manifest.json").write_text(json.dumps(manifest))
            for rel in rels[:-1]:
                fp = hf_dir / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(b"ok")
            with mock.patch("anomalib.benchmark3d.prepare._hf_snapshot", return_value=hf_dir) as snap:
                P._download_hf_cropped("lidc", raw, required_keys=("file", "body_mask", "label"))
                self.assertEqual(snap.call_count, 1)

            # All referenced files present skips snapshot
            fp = hf_dir / rels[-1]
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"ok")
            with mock.patch("anomalib.benchmark3d.prepare._hf_snapshot", return_value=hf_dir) as snap:
                P._download_hf_cropped("lidc", raw, required_keys=("file", "body_mask", "label"))
                self.assertEqual(snap.call_count, 0)

    def test_download_ctrate_fetches_volumes_and_ts_total(self) -> None:
        fake_mf = {
            "splits": {
                "train_all": [{"volume_name": "train_1_a_1.nii.gz"}],
                "test_normal": [],
                "test_abnormal": [{"volume_name": "valid_1_a_1.nii.gz"}],
            }
        }

        class _Resp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *_args) -> None:
                return None

            def read(self) -> bytes:
                return self._payload

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            raw_dir = tmp / "ctrate_rex"
            fake_v2 = tmp / "no_local_v2"
            hf_calls: list[str] = []

            def _fake_hf_dl(**kwargs) -> str:
                rel = kwargs["filename"]
                hf_calls.append(rel)
                out = Path(kwargs["local_dir"]) / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"stub")
                return str(out)

            with (
                mock.patch.dict(os.environ, {"HF_TOKEN": "hf_dummy", "OPENMOOD_SOURCE": "hf", "MOOD3D_SOURCE": "hf"}),
                mock.patch("anomalib.benchmark3d.prepare._load_ctrate_manifest", return_value=fake_mf),
                mock.patch("urllib.request.urlopen", side_effect=lambda *_a, **_k: _Resp(b"ok")),
                mock.patch("huggingface_hub.hf_hub_download", side_effect=_fake_hf_dl),
            ):
                P.download_ctrate(raw_dir, v2_root=fake_v2)
                self.assertIn("dataset/train_fixed/train_1/train_1_a/train_1_a_1.nii.gz", hf_calls)
                self.assertIn("dataset/valid_fixed/valid_1/valid_1_a/valid_1_a_1.nii.gz", hf_calls)
                self.assertIn("dataset/ts_seg/ts_total/train_fixed/train_1/train_1_a/train_1_a_1.nii.gz", hf_calls)
                self.assertIn("dataset/ts_seg/ts_total/valid_fixed/valid_1/valid_1_a/valid_1_a_1.nii.gz", hf_calls)
                self.assertTrue((raw_dir / "segmentations/valid_1_a_1.nii.gz").exists())

                hf_calls.clear()
                P.download_ctrate(raw_dir, v2_root=fake_v2)
                self.assertEqual(hf_calls, [])

                ts_one = P._ctrate_ts_path(raw_dir / "ctrate_v2_repo/dataset", "train_1_a_1.nii.gz")
                ts_one.unlink()
                P._ensure_ctrate_ts(raw_dir / "ctrate_v2_repo/dataset", ["train_1_a_1.nii.gz"])
                self.assertEqual(hf_calls, ["dataset/ts_seg/ts_total/train_fixed/train_1/train_1_a/train_1_a_1.nii.gz"])
                self.assertTrue(ts_one.exists())


if __name__ == "__main__":
    unittest.main()
