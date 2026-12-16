"""Prepare and download all 8 3D medical anomaly benchmarks for run_mood3d.py.

Datasets supported (all mapped consistently to [0.02, 1.0] inside foreground, 0.0 outside):
  - mood_brain : 3D T1/T2 brain MRI (HF dzimmerdkfz/mood_brain + mood_brain_test)
  - mood_abdom : 3D abdominal CT (HF dzimmerdkfz/mood_abdomen + mood_abdomen_test)
  - bhsd       : 3D non-contrast head CT, brain/subdural window [-15, 100] HU (HF Wendy-Fly/BHSD)
  - autopet    : 3D whole-body contrast CT (defaced), soft-tissue window [-150, 250] HU (HF dzimmerdkfz/mood3d-autopet)
  - lidc       : 3D single-lung thoracic CT, lung/nodule window [-1000, 400] HU (HF dzimmerdkfz/mood3d-lidc)
  - picai      : 3D prostate Axial T2w MRI, csPCa ISUP 2-5 incl. Pooch25 (HF dzimmerdkfz/mood3d-picai)
  - pants      : 3D abdominal CT, soft-tissue window [-150, 250] HU, tumor-blind bed landmarks (HF BodyMaps/PanTSMini)
  - ctrate     : 3D full-thorax CT, [-1000, 400] HU, CT-RATE-AD + ReXGroundingCT (gated HF + HF_TOKEN)
"""

from __future__ import annotations

import ast
import csv
import gzip
import importlib.resources
import io
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import tarfile
import threading
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

def _env_path(name: str) -> Path | None:
    val = os.environ.get(name, "").strip()
    return Path(val) if val else None


BHSD_DEFAULT_RAW: Path | None = _env_path("OPENMOOD_BHSD_RAW")
AUTOPET_DEFAULT_RAW: Path | None = _env_path("OPENMOOD_AUTOPET_RAW")
LIDC_DEFAULT_RAW: Path | None = _env_path("OPENMOOD_LIDC_RAW")
CTRATE_V2_DEFAULT_RAW: Path | None = _env_path("OPENMOOD_CTRATE_RAW")

HF_REPOS: dict[str, str] = {
    "mood_brain_train": "dzimmerdkfz/mood_brain",
    "mood_brain_test": "dzimmerdkfz/mood_brain_test",
    "mood_abdom_train": "dzimmerdkfz/mood_abdomen",
    "mood_abdom_test": "dzimmerdkfz/mood_abdomen_test",
    "lidc": "dzimmerdkfz/mood3d-lidc",
    "picai": "dzimmerdkfz/mood3d-picai",
    "autopet": "dzimmerdkfz/mood3d-autopet",
    "bhsd": "Wendy-Fly/BHSD",
    "pants": "BodyMaps/PanTSMini",
    "ctrate": "ibrahimhamamci/CT-RATE",
    "ctrate_rex": "rajpurkarlab/ReXGroundingCT",
}

BHSD_SUBTYPES = {1: "epidural", 2: "intraparenchymal", 3: "intraventricular", 4: "subarachnoid", 5: "subdural"}
BHSD_BOX_MM = (220.0, 220.0, 175.0)
BHSD_WINDOW_HU = (-15.0, 100.0)

AUTOPET_BOX_MM = (480.0, 360.0, 760.0)
AUTOPET_WINDOW_HU = (-150.0, 250.0)

LIDC_BOX_MM = (200.0, 260.0, 300.0)
LIDC_WINDOW_HU = (-1000.0, 400.0)

PICAI_BOX_MM = (120.0, 120.0, 84.0)

PANTS_BOX_MM = (340.0, 230.0, 210.0)
PANTS_WINDOW_HU = (-150.0, 250.0)
# Retroperitoneal pancreatic-bed organs strictly disjoint from pancreas (17..21) and lesion (28):
# adrenals (1, 2), celiac artery (5), duodenum (8), SMA (26), portal/splenic veins (27)
PANTS_BED_PRIMARY = [1, 2, 5, 8, 26, 27]
PANTS_BED_FALLBACK = [3, 8, 12, 13, 22, 24, 25]

CTRATE_BOX_MM = (360.0, 260.0, 360.0)
CTRATE_WINDOW_HU = (-1000.0, 400.0)
CTRATE_SUBTYPES = ("nodule_mass", "linear_fibrosis", "ggo", "consolidation", "emphysema_airway", "pleural")
# TotalSegmentator v2.7.0 bony thoracic cage (T1..T12: 32..43, ribs L/R 1..12: 92..115, sternum: 116)
CTRATE_CAGE_IDS = np.array(list(range(32, 44)) + list(range(92, 117)), dtype=np.uint8)
CTRATE_SOFT_KERNELS = {"A", "B", "EA", "['Br36d', '3']", "['Br40f', '3']"}
CTRATE_EXTRAPULM_18 = (
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
)

_ZIP_CACHE: dict[str, zipfile.ZipFile] = {}


def _get_zip(zip_path: str) -> zipfile.ZipFile:
    zf = _ZIP_CACHE.get(zip_path)
    if zf is None:
        zf = zipfile.ZipFile(zip_path, "r")
        _ZIP_CACHE[zip_path] = zf
    return zf


def _load_nii_spec(spec: str) -> nib.Nifti1Image:
    """Load NIfTI either from a filesystem path or 'zip_path::member_name'."""
    if "::" in spec:
        zp, member = spec.split("::", 1)
        data = gzip.decompress(_get_zip(zp).read(member))
        return nib.Nifti1Image.from_bytes(data)
    return nib.load(spec)


def _load_nii_header_spec(spec: str) -> tuple[tuple[int, ...], np.ndarray, tuple[float, float, float]]:
    if "::" in spec:
        zp, member = spec.split("::", 1)
        with _get_zip(zp).open(member) as raw_f, gzip.GzipFile(fileobj=raw_f) as gz_f:
            hdr_bytes = gz_f.read(352)
        hdr = nib.Nifti1Header.from_fileobj(io.BytesIO(hdr_bytes))
        return tuple(int(x) for x in hdr.get_data_shape()), hdr.get_best_affine(), tuple(float(z) for z in hdr.get_zooms()[:3])
    img = nib.load(spec)
    return tuple(int(x) for x in img.shape), img.affine, tuple(float(z) for z in img.header.get_zooms()[:3])


def _hf_token(required: bool = False, repo_desc: str = "gated Hugging Face datasets") -> str | None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    for cand in (Path("~/.cache/huggingface/token").expanduser(), Path("~/.huggingface/token").expanduser()):
        if cand.exists():
            t = cand.read_text().strip()
            if t:
                return t
    try:
        from huggingface_hub import get_token

        t = get_token()
        if t:
            return t.strip()
    except Exception:
        pass
    if required:
        msg = (
            f"HuggingFace token not found (set HF_TOKEN or run `hf auth login`) for {repo_desc}. "
            "Accept dataset terms on https://huggingface.co/datasets/ibrahimhamamci/CT-RATE and "
            "https://huggingface.co/datasets/rajpurkarlab/ReXGroundingCT first."
        )
        raise RuntimeError(msg)
    return None


def _hf_snapshot(
    repo_id: str,
    local_dir: Path,
    allow_patterns: list[str] | str | None = None,
    token: str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(local_dir),
            allow_patterns=allow_patterns,
            token=token,
        )
    except Exception as exc:
        msg = (
            f"Failed downloading Hugging Face dataset {repo_id!r} into {local_dir}. "
            f"If the repository is gated, accept its terms at https://huggingface.co/datasets/{repo_id} "
            "and authenticate via HF_TOKEN or `hf auth login`."
        )
        raise RuntimeError(msg) from exc
    return local_dir


def _hf_cropped_dir(raw_dir: Path, dataset: str) -> Path:
    if (raw_dir / "split_manifest.json").exists():
        return raw_dir
    return raw_dir.parent / f"hf_{dataset}"


def _use_hf_source() -> bool:
    src = os.environ.get("OPENMOOD_SOURCE") or os.environ.get("MOOD3D_SOURCE", "")
    return src.strip().lower() == "hf"


def _atomic_write_bytes(dst: str | Path, data: bytes) -> None:
    p = Path(dst)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
        tmp.replace(p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_text(dst: str | Path, text: str) -> None:
    _atomic_write_bytes(dst, text.encode("utf-8"))


def _atomic_save_npy(dst: str | Path, arr: np.ndarray) -> None:
    p = Path(dst)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.save(f, arr)
        tmp.replace(p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _zero_background_np(
    x: np.ndarray,
    threshold: float = 0.1,
    noise_level: float = 0.15,
    shell_level: float = 0.05,
) -> np.ndarray:
    """Zero background noise outside foreground (matches ``anomalib...ZeroBackground``)."""
    fg = ndimage.binary_fill_holes(ndimage.gaussian_filter(x, 1) > threshold)
    noise = ~fg & (np.abs(x) < noise_level)
    low, _ = ndimage.label((np.abs(x) < shell_level) | noise)
    border = np.unique(np.concatenate([low[[0, -1]].ravel(), low[:, [0, -1]].ravel(), low[:, :, [0, -1]].ravel()]))
    noise |= np.isin(low, border[border > 0])
    return x * ~noise


def _prep_hf_cropped_one(job: tuple) -> tuple[bool, bool]:
    im_p, bm_p, lbl_p, center_ras, box_mm, window_hu, cval, flip_x, dst_img, dst_lbl, size = job
    im_c = nib.as_closest_canonical(nib.load(im_p))
    arr = np.asarray(im_c.dataobj, dtype=np.float32)
    arr_box = resample_ras_box(arr, im_c.affine, center_ras, box_mm, size, order=1, cval=cval)

    if bm_p is not None:
        bm_c = nib.as_closest_canonical(nib.load(bm_p))
        bm = np.asarray(bm_c.dataobj, dtype=np.float32)
        fg_box = resample_ras_box(bm, bm_c.affine, center_ras, box_mm, size, order=1, cval=0.0) > 0.5
        fg_box = ndimage.binary_fill_holes(fg_box)
    else:
        fg_box, _ = _ellipsoid_aperture(size)

    if window_hu is not None:
        lo, hi = float(window_hu[0]), float(window_hu[1])
    else:
        lo, hi = (float(v) for v in np.percentile(arr_box[fg_box], [0.5, 99.5]))

    x = _window_unit(arr_box, lo, hi, fg_box)

    gt_box, fb = None, False
    if dst_lbl is not None and lbl_p is not None:
        lb_c = nib.as_closest_canonical(nib.load(lbl_p))
        lb = (np.asarray(lb_c.dataobj) > 0).astype(np.float32)
        p_gt = resample_ras_box(lb, lb_c.affine, center_ras, box_mm, size, order=1, cval=0.0)
        gt_box, fb = _threshold_mask(p_gt)
        if not gt_box.any():
            return False, False

    if flip_x:
        x = x[::-1, :, :].copy()
        if gt_box is not None:
            gt_box = gt_box[::-1, :, :].copy()

    _atomic_save_npy(dst_img, x)
    if dst_lbl is not None:
        _atomic_save_npy(dst_lbl, (gt_box if gt_box is not None else np.zeros(size, dtype=bool)).astype(np.uint8))
    return True, fb


def _prepare_from_hf_cropped(
    dataset: str,
    hf_dir: Path,
    dst_cache: Path,
    size: tuple[int, int, int],
    workers: int,
) -> None:
    """Resample pre-cropped native-resolution HF NIfTI benchmark dataset to ``size``."""
    mf_src = json.loads((hf_dir / "split_manifest.json").read_text())
    box_mm = tuple(float(v) for v in mf_src["box_mm"])
    window_hu = mf_src.get("window_hu")
    cval = -1000.0 if window_hu is not None else 0.0

    jobs, pos_jobs, pos_recs = [], [], []
    for sp in ("train_all", "test_normal", "test_abnormal"):
        for idx, rec in enumerate(mf_src["splits"][sp]):
            im_p = str(hf_dir / rec["file"])
            bm_p = str(hf_dir / rec["body_mask"]) if rec.get("body_mask") else None
            lbl_p = str(hf_dir / rec["label"]) if rec.get("label") else None
            c_ras = np.asarray(rec["center_ras"], dtype=np.float64)
            flip_x = bool(rec.get("flip_x", False))
            stem = rec["stem"]
            if sp == "train_all":
                dst_i = dst_cache / "train" / f"{idx:04d}_{stem}.npy"
                if not dst_i.exists():
                    jobs.append((im_p, bm_p, None, c_ras, box_mm, window_hu, cval, flip_x, str(dst_i), None, size))
            elif sp == "test_normal":
                dst_i = dst_cache / "test/imgs/normal" / f"{stem}.npy"
                dst_l = dst_cache / "test/labels/normal" / f"{stem}.npy"
                if not (dst_i.exists() and dst_l.exists()):
                    jobs.append((im_p, bm_p, None, c_ras, box_mm, window_hu, cval, flip_x, str(dst_i), str(dst_l), size))
            else:
                cat = rec["cat"]
                dst_i = dst_cache / f"test/imgs/abnormal/{cat}" / f"{stem}.npy"
                dst_l = dst_cache / f"test/labels/abnormal/{cat}" / f"{stem}.npy"
                pos_jobs.append((im_p, bm_p, lbl_p, c_ras, box_mm, window_hu, cval, flip_x, str(dst_i), str(dst_l), size))
                pos_recs.append(rec)

    dst_cache.mkdir(parents=True, exist_ok=True)
    print(
        f"Preparing {dataset} from HF ({hf_dir}) into {dst_cache} at {size}: "
        f"{len(mf_src['splits']['train_all'])} train, {len(mf_src['splits']['test_normal'])} test_norm, "
        f"{len(pos_jobs)} pos...",
        flush=True,
    )
    ctx = mp.get_context("fork")
    fallbacks = 0
    kept_pos = []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for _, fb in pool.map(_prep_hf_cropped_one, jobs, chunksize=4):
            fallbacks += int(fb)
        for rec, (ok, fb) in zip(pos_recs, pool.map(_prep_hf_cropped_one, pos_jobs, chunksize=4), strict=True):
            fallbacks += int(fb)
            if ok:
                kept_pos.append(rec)

    cat_key = "isup" if dataset in ("picai", "picai_v3") else "subtypes"
    cat_counts = dict(Counter(r["cat"] for r in kept_pos))
    manifest = {
        **mf_src,
        "dataset": dataset,
        "size": list(size),
        "counts": {
            **mf_src.get("counts", {}),
            "train_all": len(mf_src["splits"]["train_all"]),
            "test_normal": len(mf_src["splits"]["test_normal"]),
            "test_abnormal": len(kept_pos),
            cat_key: cat_counts,
        },
        "splits": {
            **mf_src["splits"],
            "test_abnormal": kept_pos,
        },
    }
    _atomic_write_text(dst_cache / "split_manifest.json", json.dumps(manifest, indent=2))
    print(f"{dataset} complete from HF (mask fallbacks: {fallbacks}): {manifest['counts']}", flush=True)


def _download_hf_cropped(
    dataset: str,
    raw_dir: Path,
    allow_patterns: list[str] | None = None,
    required_glob: str | None = None,
    required_keys: tuple[str, ...] = ("file", "body_mask", "label"),
) -> Path:
    hf_dir = _hf_cropped_dir(raw_dir, dataset)
    mf_path = hf_dir / "split_manifest.json"
    need = not mf_path.exists()
    if not need:
        try:
            splits = json.loads(mf_path.read_text())["splits"]
            for sp in ("train_all", "test_normal", "test_abnormal"):
                for rec in splits[sp]:
                    for k in required_keys:
                        rel = rec.get(k)
                        if rel and not (hf_dir / rel).exists():
                            need = True
                            break
                    if need:
                        break
                if need:
                    break
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            need = True
    if not need and required_glob is not None:
        need = not any(hf_dir.rglob(required_glob))
    if need:
        _hf_snapshot(HF_REPOS[dataset], hf_dir, allow_patterns=allow_patterns, token=_hf_token(required=False))
    return hf_dir


def download_bhsd(raw_dir: Path) -> None:
    """Download official BHSD zip archives from ungated Hugging Face ``Wendy-Fly/BHSD``."""
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("label_192.zip", "unlabel_1980.zip"):
        if not (raw_dir / fname).exists():
            print(f"Downloading BHSD {fname} from Hugging Face ({HF_REPOS['bhsd']})...", flush=True)
            hf_hub_download(repo_id=HF_REPOS["bhsd"], repo_type="dataset", filename=fname, local_dir=str(raw_dir))
    _atomic_write_text(raw_dir / ".download.done", "bhsd\n")


def download_mood_brain(raw_root: Path) -> None:
    """Download MOOD Brain train and test NIfTI volumes from Hugging Face."""
    tr_dir = raw_root / "mood_brain_train"
    te_dir = raw_root / "mood_brain_test"
    if not ((tr_dir / ".download.done").exists() and len(list(tr_dir.glob("*.nii.gz"))) >= 800):
        _hf_snapshot(HF_REPOS["mood_brain_train"], tr_dir, allow_patterns=["*.nii.gz", "LICENSE", "README.md"])
        _atomic_write_text(tr_dir / ".download.done", "mood_brain_train\n")
    if not (
        (te_dir / ".download.done").exists()
        and len(list((te_dir / "imgs").rglob("*.nii.gz"))) >= 310
        and len(list((te_dir / "labels").rglob("*.nii.gz"))) >= 310
    ):
        _hf_snapshot(HF_REPOS["mood_brain_test"], te_dir, allow_patterns=["imgs/**", "labels/**", "LICENSE", "README.md"])
        _atomic_write_text(te_dir / ".download.done", "mood_brain_test\n")


def download_mood_abdom(raw_root: Path) -> None:
    """Download MOOD Abdomen 512^3 train and test NIfTI volumes from Hugging Face."""
    tr_dir = raw_root / "mood_abdom_train"
    te_dir = raw_root / "mood_abdom_test"
    if not ((tr_dir / ".download.done").exists() and len(list(tr_dir.glob("*.nii.gz"))) >= 550):
        _hf_snapshot(HF_REPOS["mood_abdom_train"], tr_dir, allow_patterns=["*.nii.gz", "LICENSE", "README.md"])
        _atomic_write_text(tr_dir / ".download.done", "mood_abdom_train\n")
    if not (
        (te_dir / ".download.done").exists()
        and len(list((te_dir / "imgs").rglob("*.nii.gz"))) >= 509
        and len(list((te_dir / "labels").rglob("*.nii.gz"))) >= 445
    ):
        _hf_snapshot(HF_REPOS["mood_abdom_test"], te_dir, allow_patterns=["imgs/**", "labels/**", "*.json", "LICENSE", "README.md"])
        _atomic_write_text(te_dir / ".download.done", "mood_abdom_test\n")


def _downsample_abdom_512(a: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    """Anti-aliased block mean when 512 divides evenly by ``size``, Gaussian-prefiltered zoom otherwise."""
    if all(s == sz and s == 512 for s, sz in zip(a.shape, size, strict=True)):
        return a.astype(np.float32)
    if all(s % sz == 0 for s, sz in zip(a.shape, size, strict=True)):
        f0, f1, f2 = (s // sz for s, sz in zip(a.shape, size, strict=True))
        return a.reshape(size[0], f0, size[1], f1, size[2], f2).mean(axis=(1, 3, 5), dtype=np.float64).astype(np.float32)
    factors = [sz / s for s, sz in zip(a.shape, size, strict=True)]
    sigmas = [max(0.0, 0.5 * (s / sz - 1.0)) for s, sz in zip(a.shape, size, strict=True)]
    sm = ndimage.gaussian_filter(a.astype(np.float32), sigma=sigmas)
    return ndimage.zoom(sm, zoom=factors, order=1, mode="nearest").astype(np.float32)


def _prep_mood_abdom_one(job: tuple[str, str, str, tuple[int, int, int]]) -> tuple[str, str, dict | None]:
    src, dst_s, kind, size = job
    dst = Path(dst_s)
    if dst.exists():
        return dst.name, "skip", None
    a = np.asarray(nib.load(src).dataobj)
    if kind == "img":
        out = _zero_background_np(_downsample_abdom_512(a.astype(np.float32), size)).astype(np.float16)
        info = None
    else:
        p = _downsample_abdom_512((a > 0).astype(np.float32), size)
        m = p > 0.5
        fb = False
        if not m.any() and p.max() > 0.05:
            m, fb = p >= 0.5 * p.max(), True
        out = m.astype(np.uint8)
        info = {"vox_src": int((a > 0).sum()), "vox_out": int(m.sum()), "fallback": fb}
    _atomic_save_npy(dst, out)
    return dst.name, kind, info


def prepare_mood_abdom(
    raw_root: Path,
    dst_cache: Path,
    size: tuple[int, int, int] = (128, 128, 128),
    workers: int = 12,
) -> None:
    """Prepare MOOD Abdomen 3D cache from 512^3 NIfTIs (anti-aliased block mean + ZeroBackground)."""
    download_mood_abdom(raw_root)
    tr_dir = raw_root / "mood_abdom_train"
    te_dir = raw_root / "mood_abdom_test"

    jobs: list[tuple[str, str, str, tuple[int, int, int]]] = []
    for p in sorted(tr_dir.glob("*.nii.gz")):
        jobs.append((str(p), str(dst_cache / "train" / p.name.replace(".nii.gz", ".npy")), "img", size))

    norm_files = sorted((te_dir / "imgs/normal").glob("*.nii.gz"))
    for p in norm_files:
        jobs.append((str(p), str(dst_cache / "test/imgs/normal" / p.name.replace(".nii.gz", ".npy")), "img", size))

    abn_root = te_dir / "imgs/abnormal"
    cats = sorted(d.name for d in abn_root.iterdir() if d.is_dir())
    labelled: list[str] = []
    for c in cats:
        for p in sorted((abn_root / c).glob("*.nii.gz")):
            name = p.name.replace(".nii.gz", ".npy")
            jobs.append((str(p), str(dst_cache / "test/imgs/abnormal" / c / name), "img", size))
            lab = te_dir / "labels/abnormal" / c / p.name
            if lab.exists():
                jobs.append((str(lab), str(dst_cache / "test/labels/abnormal" / c / name), "lab", size))
                labelled.append(f"abnormal/{c}/{name}")

    zeros = np.zeros(size, dtype=np.uint8)
    (dst_cache / "test/labels/normal").mkdir(parents=True, exist_ok=True)
    for p in norm_files:
        lbl_p = dst_cache / "test/labels/normal" / p.name.replace(".nii.gz", ".npy")
        if not lbl_p.exists():
            _atomic_save_npy(lbl_p, zeros)

    dst_cache.mkdir(parents=True, exist_ok=True)
    print(f"Preparing MOOD Abdomen into {dst_cache} at {size}: {len(jobs)} jobs across {len(cats)} abnormal cats...", flush=True)
    infos: dict[str, dict] = {}
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for job, (_, _, info) in zip(jobs, pool.map(_prep_mood_abdom_one, jobs, chunksize=1), strict=True):
            if info is not None:
                infos[job[1]] = info
    _atomic_write_text(dst_cache / "label_info.json", json.dumps(infos, indent=1))
    _atomic_write_text(dst_cache / "categories.json", json.dumps({"abnormal": cats, "pixel_labelled": sorted(labelled)}, indent=1))
    print(f"MOOD Abdomen complete: {len(cats)} cats, {len(labelled)} pixel-labelled abnormal scans", flush=True)


def resample_ras_box(
    arr_ras: np.ndarray,
    aff_ras: np.ndarray,
    center_ras: np.ndarray,
    box_mm: tuple[float, float, float],
    size: tuple[int, int, int],
    order: int = 1,
    cval: float = 0.0,
) -> np.ndarray:
    """Resample a canonical RAS array into a physical box (mm) centered at ``center_ras``."""
    sz = np.asarray(size, dtype=np.float64)
    vox_mm = np.asarray(box_mm, dtype=np.float64) / sz
    t_out2ras = np.eye(4, dtype=np.float64)
    t_out2ras[:3, :3] = np.diag(vox_mm)
    t_out2ras[:3, 3] = np.asarray(center_ras, dtype=np.float64) - vox_mm * (sz - 1.0) / 2.0
    mat = np.linalg.inv(np.asarray(aff_ras, dtype=np.float64)) @ t_out2ras
    return ndimage.affine_transform(
        arr_ras,
        mat[:3, :3],
        offset=mat[:3, 3],
        output_shape=size,
        order=order,
        mode="constant",
        cval=cval,
    )


def _window_unit(arr: np.ndarray, lo: float, hi: float, fg_mask: np.ndarray) -> np.ndarray:
    """Map clinical window [lo, hi] linearly into [0.02, 1.0] inside fg_mask, exact 0.0 outside."""
    x = np.clip(0.02 + 0.98 * (arr - lo) / max(float(hi - lo), 1e-6), 0.02, 1.0)
    x[~fg_mask] = 0.0
    return x.astype(np.float16)


def _threshold_mask(p_gt: np.ndarray) -> tuple[np.ndarray, bool]:
    gt_bin = p_gt > 0.5
    used_fallback = False
    if not gt_bin.any() and p_gt.max() > 0.05:
        gt_bin = p_gt >= 0.5 * p_gt.max()
        used_fallback = True
    return gt_bin, used_fallback


def _ellipsoid_aperture(size: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    sx, sy, sz = size
    cx, cy, cz = (sx - 1) / 2.0, (sy - 1) / 2.0, (sz - 1) / 2.0
    rx, ry, rz = 0.46 * sx, 0.46 * sy, 0.46 * sz
    xx, yy, zz = np.ogrid[:sx, :sy, :sz]
    aperture = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((zz - cz) / rz) ** 2 <= 1.0
    eval_hd = ndimage.binary_erosion(aperture, iterations=max(1, round(4 * sx / 128)))
    return aperture, eval_hd


def _body_mask_ct(hu: np.ndarray, thresh: float = -500.0) -> np.ndarray:
    """Fast 2x-XY body/head mask in CT, stripping scanner bed/headrest via 3D opening + largest CC."""
    nx, ny, nz = hu.shape
    sub = hu[::2, ::2, :] > thresh
    core = ndimage.binary_opening(sub, iterations=1)
    lbl, n_comp = ndimage.label(core)
    if n_comp > 0:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        body = ndimage.binary_dilation(lbl == sizes.argmax(), iterations=1)
    else:
        lbl, n_comp = ndimage.label(sub)
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        body = lbl == sizes.argmax() if n_comp > 0 else sub
    for k in range(nz):
        body[:, :, k] = ndimage.binary_fill_holes(body[:, :, k])
    body = ndimage.binary_fill_holes(body)
    full = np.repeat(np.repeat(body, 2, axis=0), 2, axis=1)[:nx, :ny, :]
    return full


def _raw_inplane_lap_mad(arr_2x: np.ndarray, mask_2x: np.ndarray) -> float:
    """Median |in-plane Laplacian| on a 2x-XY grid inside eroded normal-attenuation mask."""
    valid = ndimage.binary_erosion(mask_2x, iterations=1)
    inner = valid[1:-1, 1:-1, :]
    if int(inner.sum()) < 80:
        inner = mask_2x[1:-1, 1:-1, :]
    if int(inner.sum()) < 20:
        return 0.0
    lap = arr_2x[1:-1, 1:-1, :] - 0.25 * (
        arr_2x[:-2, 1:-1, :] + arr_2x[2:, 1:-1, :] + arr_2x[1:-1, :-2, :] + arr_2x[1:-1, 2:, :]
    )
    return float(np.median(np.abs(lap[inner])))


def _mahalanobis_tuples(
    pool: list[dict],
    refs: list[dict],
    keys: tuple[str, ...],
    k_per_ref: int,
    rng: np.random.Generator,
    weights: tuple[float, ...] | None = None,
) -> list[list[dict]]:
    """Match k_per_ref distinct pool items per ref item round-robin in standardized covariate space."""
    order = rng.permutation(len(pool))
    shuf = [pool[i] for i in order]
    x_pool = np.array([[float(r[k]) for k in keys] for r in shuf], dtype=np.float64)
    x_ref = np.array([[float(r[k]) for k in keys] for r in refs], dtype=np.float64)

    med = np.median(x_ref, axis=0)
    iqr = np.percentile(x_ref, 75, axis=0) - np.percentile(x_ref, 25, axis=0)
    std = np.std(x_ref, axis=0)
    scale = np.maximum(np.where(iqr > 1e-6, iqr / 1.349, std), 1e-6)
    w = np.asarray(weights if weights is not None else [1.0] * len(keys), dtype=np.float64)

    z_pool = ((x_pool - med) / scale) * np.sqrt(w)
    z_ref = ((x_ref - med) / scale) * np.sqrt(w)

    avail = np.ones(len(shuf), dtype=bool)
    groups: list[list[dict]] = [[] for _ in range(len(refs))]
    for _ in range(k_per_ref):
        for r_idx in rng.permutation(len(refs)):
            cand = np.flatnonzero(avail)
            if len(cand) == 0:
                break
            d2 = np.sum((z_pool[cand] - z_ref[r_idx]) ** 2, axis=1)
            best = cand[int(np.argmin(d2))]
            avail[best] = False
            groups[r_idx].append(shuf[best])
    return groups


def _tertile_labels(recs: list[dict], names: tuple[str, str, str]) -> list[str]:
    vols = np.array([r["lesion_ml"] for r in recs], dtype=np.float64)
    q1, q2 = np.quantile(vols, [1.0 / 3.0, 2.0 / 3.0])
    return [names[0] if v <= q1 else (names[1] if v <= q2 else names[2]) for v in vols]


# ---------------------------------------------------------------------------
# 1. BHSD (2024_MBH_SEG) - 3D Non-Contrast Head CT, window [-15, 100] HU
# ---------------------------------------------------------------------------


def _bhsd_head_and_center(hu: np.ndarray, aff_ras: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute label-blind head mask and cranial-vault RAS center strictly from HU."""
    head = _body_mask_ct(hu, thresh=-150.0)
    skull = head & (hu > 200.0)
    pts = np.argwhere(skull if int(skull.sum()) > 500 else head)
    center_ras = pts.mean(0) @ aff_ras[:3, :3].T + aff_ras[:3, 3]
    # Shift +8 mm superiorly from skull centroid so box covers posterior fossa through vertex without lower neck
    center_ras = center_ras + np.array([0.0, 0.0, 8.0], dtype=np.float64)
    return head, center_ras


def _scan_bhsd_covariates(args: tuple[str, str | None, str]) -> dict | None:
    im_spec, gt_spec, fname = args
    try:
        shape, aff, zooms = _load_nii_header_spec(im_spec)
        if nib.aff2axcodes(aff) != ("L", "A", "S") or shape[:2] != (512, 512) or not (24 <= shape[2] <= 48):
            return None
        if any(z <= 0 or not np.isfinite(z) for z in zooms):
            return None
        if not (0.35 <= zooms[0] <= 0.60 and 0.35 <= zooms[1] <= 0.60 and 4.0 <= zooms[2] <= 6.6):
            return None
        z_span = float(shape[2]) * zooms[2]
        if z_span < 130.0 or not np.isfinite(aff).all() or abs(float(np.linalg.det(aff[:3, :3]))) < 1e-6:
            return None

        subtype = None
        if gt_spec is not None:
            gt_arr = np.asarray(_load_nii_spec(gt_spec).dataobj).astype(np.int32)
            vals, cnts = np.unique(gt_arr[(gt_arr >= 1) & (gt_arr <= 5)], return_counts=True)
            if len(vals) == 0:
                return None
            subtype = BHSD_SUBTYPES[int(vals[cnts.argmax()])]

        # Measure label-blind scanner, 3D head-shape, outer-shell, and normal-parenchyma texture covariates
        im_raw = _load_nii_spec(im_spec)
        raw_arr = np.asarray(im_raw.dataobj)
        raw_min = float(raw_arr.min())
        im_c = nib.as_closest_canonical(im_raw)
        hu = np.asarray(im_c.dataobj, dtype=np.float32)
        head, center_ras = _bhsd_head_and_center(hu, im_c.affine)

        hu_64 = resample_ras_box(hu, im_c.affine, center_ras, BHSD_BOX_MM, (64, 64, 64), order=1, cval=-1000.0)
        head_64 = resample_ras_box(head.astype(np.float32), im_c.affine, center_ras, BHSD_BOX_MM, (64, 64, 64), order=1, cval=0.0) > 0.5
        head_64 = ndimage.binary_fill_holes(head_64)
        fg_est = float(head_64.mean())
        if fg_est < 0.15:
            return None

        coords = np.argwhere(head_64)
        c_mean = (coords.mean(0) / 64.0).tolist()
        c_std = (coords.std(0) / 64.0).tolist()
        z_prof = head_64.reshape(64, 64, 8, 8).mean((0, 1, 3)).tolist()
        y_prof = head_64.reshape(64, 8, 8, 64).mean((0, 2, 3)).tolist()

        x_64 = _window_unit(hu_64, BHSD_WINDOW_HU[0], BHSD_WINDOW_HU[1], head_64).astype(np.float32)
        inner_64 = ndimage.binary_erosion(head_64, iterations=2)
        shell_64 = head_64 & (~inner_64)
        sh_v = x_64[shell_64] if shell_64.any() else x_64[head_64]
        shell_vec = [
            float((x_64 >= 0.99).mean()),
            float(sh_v.mean()),
            float(sh_v.std()),
            float(np.percentile(sh_v, 50)),
            float(np.percentile(sh_v, 90)),
        ]

        sk_v = hu[(hu > 250.0) & (hu < 2000.0)]
        skull_med = float(np.median(sk_v)) if len(sk_v) > 100 else 700.0
        hdr_vec = [
            float(raw_min <= -1900.0),
            float(-1100.0 <= raw_min <= -950.0),
            float(shape[2]),
            float(zooms[2]),
            float(zooms[0]),
            skull_med,
        ]

        hu_2x = hu[::2, ::2, :]
        head_2x = head[::2, ::2, :]
        norm_par_2x = head_2x & (hu_2x > 20.0) & (hu_2x < 42.0)
        lap_xy = _raw_inplane_lap_mad(hu_2x, norm_par_2x)
        med_par = float(np.median(hu_2x[norm_par_2x])) if int(norm_par_2x.sum()) > 100 else 32.0
        shape_vec = [fg_est, *c_mean, *c_std, *z_prof, *y_prof]
        tex_vec = [lap_xy, med_par]

        return {
            "im_spec": im_spec,
            "gt_spec": gt_spec,
            "patient_id": fname.split("_")[1],
            "filename": fname,
            "zoom_z": zooms[2],
            "zoom_xy": zooms[0],
            "z_span": z_span,
            "fg_est": fg_est,
            "lap_xy": lap_xy,
            "med_par": med_par,
            "hdr_vec": hdr_vec,
            "shape_vec": shape_vec,
            "shell_vec": shell_vec,
            "tex_vec": tex_vec,
            "subtype": subtype,
        }
    except Exception:
        return None


def _prep_bhsd_one(job: tuple[str, str | None, str, str | None, tuple[int, int, int]]) -> tuple[bool, bool]:
    im_spec, gt_spec, dst_img, dst_lbl, size = job
    im = _load_nii_spec(im_spec)
    im_c = nib.as_closest_canonical(im)
    hu = np.asarray(im_c.dataobj, dtype=np.float32)

    # Strictly label-blind head mask and centering
    head, center_ras = _bhsd_head_and_center(hu, im_c.affine)

    hu_box = resample_ras_box(hu, im_c.affine, center_ras, BHSD_BOX_MM, size, order=1, cval=-1000.0)
    head_box = resample_ras_box(head.astype(np.float32), im_c.affine, center_ras, BHSD_BOX_MM, size, order=1, cval=0.0) > 0.5
    head_box = ndimage.binary_fill_holes(head_box)

    used_fallback = False
    gt_box = None
    if dst_lbl is not None and gt_spec is not None:
        gt_raw = (np.asarray(_load_nii_spec(gt_spec).dataobj) > 0).astype(np.float32)
        gt_c = nib.as_closest_canonical(nib.Nifti1Image(gt_raw, im.affine))
        gt_ras = np.asarray(gt_c.dataobj, dtype=np.float32)
        p_gt = resample_ras_box(gt_ras, gt_c.affine, center_ras, BHSD_BOX_MM, size, order=1, cval=0.0)
        gt_box, used_fallback = _threshold_mask(p_gt)
        if not gt_box.any():
            return False, False

    x = _window_unit(hu_box, BHSD_WINDOW_HU[0], BHSD_WINDOW_HU[1], head_box)
    _atomic_save_npy(dst_img, x)

    if dst_lbl is not None:
        _atomic_save_npy(dst_lbl, (gt_box if gt_box is not None else np.zeros(size, dtype=bool)).astype(np.uint8))
    return True, used_fallback


def prepare_bhsd(raw_dir: Path, dst_cache: Path, size: tuple[int, int, int] = (128, 128, 128), workers: int = 16) -> None:
    """Prepare covariate-matched, RAS-aligned 3D BHSD CT cache in [-15, 100] HU brain window."""
    if not _use_hf_source() and not raw_dir.exists() and BHSD_DEFAULT_RAW is not None and BHSD_DEFAULT_RAW.exists():
        raw_dir = BHSD_DEFAULT_RAW

    has_zips = (raw_dir / "label_192.zip").exists() and (raw_dir / "unlabel_1980.zip").exists()
    has_dirs = any(raw_dir.rglob("nobleed")) and any(raw_dir.rglob("label_192"))
    if not (has_zips or has_dirs):
        download_bhsd(raw_dir)

    lbl_zip = raw_dir / "label_192.zip"
    unlbl_zip = raw_dir / "unlabel_1980.zip"
    if lbl_zip.exists() and unlbl_zip.exists():
        with zipfile.ZipFile(lbl_zip) as zl:
            names_l = zl.namelist()
            gts = {Path(n).name: f"{lbl_zip}::{n}" for n in names_l if "ground truths/" in n and n.endswith(".nii.gz")}
            pos_pairs = [(f"{lbl_zip}::{n}", gts[Path(n).name], Path(n).name)
                         for n in sorted(names_l) if "images/" in n and Path(n).name in gts]
        with zipfile.ZipFile(unlbl_zip) as zu:
            norm_pairs = [(f"{unlbl_zip}::{n}", None, Path(n).name)
                          for n in sorted(zu.namelist()) if "nobleed/" in n and n.endswith(".nii.gz")]
    else:
        nobleed_dir = next(p for p in raw_dir.rglob("nobleed") if p.is_dir())
        lbl_root = next((p for p in raw_dir.rglob("label_192") if p.is_dir()), raw_dir / "label_192")
        gt_dir = lbl_root / "ground truths"
        pos_pairs = [(str(p), str(gt_dir / p.name), p.name)
                     for p in sorted((lbl_root / "images").glob("*.nii*")) if (gt_dir / p.name).exists()]
        norm_pairs = [(str(p), None, p.name) for p in sorted(nobleed_dir.glob("*.nii*"))]

    print(f"Scanning BHSD covariates: {len(norm_pairs)} nobleed, {len(pos_pairs)} labeled...", flush=True)
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        pos_meta = [r for r in pool.map(_scan_bhsd_covariates, pos_pairs, chunksize=4) if r is not None]
        norm_meta = [r for r in pool.map(_scan_bhsd_covariates, norm_pairs, chunksize=8) if r is not None]

    def dedup(items: list[dict]) -> list[dict]:
        seen, out = set(), []
        for r in items:
            if r["patient_id"] not in seen:
                seen.add(r["patient_id"])
                out.append(r)
        return out

    pos_recs = dedup(pos_meta)
    norm_recs = dedup(norm_meta)
    pos_pids = {r["patient_id"] for r in pos_recs}
    norm_recs = [r for r in norm_recs if r["patient_id"] not in pos_pids]

    # Hungarian 3-pass common-support caliper matching across balanced feature blocks:
    # header/scanner (6), 3D head shape + profiles (23), scalp/skull shell (5), normal-parenchyma texture (2)
    rng = np.random.default_rng(0)

    def _build_block_matrix(recs: list[dict], ref_recs: list[dict]) -> np.ndarray:
        blocks = []
        for key, blk_w in (("hdr_vec", 1.5), ("shape_vec", 2.5), ("shell_vec", 2.0), ("tex_vec", 2.0)):
            x = np.array([r[key] for r in recs], dtype=np.float64)
            xr = np.array([r[key] for r in ref_recs], dtype=np.float64)
            med = np.median(xr, axis=0)
            iqr = np.percentile(xr, 75, axis=0) - np.percentile(xr, 25, axis=0)
            sd = np.std(xr, axis=0)
            sc = np.maximum(np.where(iqr > 1e-5, iqr / 1.349, sd), 1e-4)
            z = ((x - med) / sc) * np.sqrt(blk_w / x.shape[1])
            blocks.append(z)
        return np.hstack(blocks)

    z_pos = _build_block_matrix(pos_recs, pos_recs)
    z_norm = _build_block_matrix(norm_recs, pos_recs)
    dist = np.sqrt(((z_pos[:, None, :] - z_norm[None, :, :]) ** 2).sum(axis=2))

    work = dist.copy()
    matched_cols = []
    matched_dists = []
    for _ in range(3):
        r_ind, c_ind = linear_sum_assignment(work)
        assert np.array_equal(r_ind, np.arange(len(pos_recs)))
        matched_cols.append(c_ind)
        matched_dists.append(dist[r_ind, c_ind])
        work[:, c_ind] = 1e9

    max_d = np.maximum(np.maximum(matched_dists[0], matched_dists[1]), matched_dists[2])
    # Trim out-of-support hospital tail (~20%) where nobleed has no matching scanner/geometry twin
    caliper = float(np.quantile(max_d, 0.78))
    keep_idx = [j for j in range(len(pos_recs)) if max_d[j] <= caliper]
    # Ensure every ICH subtype keeps at least 8 cases
    for sub in BHSD_SUBTYPES.values():
        sub_all = [j for j in range(len(pos_recs)) if pos_recs[j]["subtype"] == sub]
        sub_kept = [j for j in keep_idx if pos_recs[j]["subtype"] == sub]
        if len(sub_kept) < min(8, len(sub_all)):
            need = sorted(set(sub_all) - set(sub_kept), key=lambda j: max_d[j])[: min(8, len(sub_all)) - len(sub_kept)]
            keep_idx.extend(need)
    keep_idx = sorted(set(keep_idx))

    pos_recs = [pos_recs[j] for j in keep_idx]
    test_norm, train_norm = [], []
    for j in keep_idx:
        trip = [norm_recs[int(matched_cols[p][j])] for p in range(3)]
        perm = rng.permutation(3)
        test_norm.append(trip[int(perm[0])])
        train_norm.append(trip[int(perm[1])])
        train_norm.append(trip[int(perm[2])])
    train_norm = [train_norm[i] for i in rng.permutation(len(train_norm))]

    jobs, pos_jobs = [], []
    for idx, r in enumerate(train_norm):
        stem = r["filename"].removesuffix(".gz").removesuffix(".nii")
        dst = dst_cache / "train" / f"{idx:04d}_{stem}.npy"
        if not dst.exists():
            jobs.append((r["im_spec"], None, str(dst), None, size))
    for r in test_norm:
        stem = r["filename"].removesuffix(".gz").removesuffix(".nii")
        dst_img, dst_lbl = dst_cache / "test/imgs/normal" / f"{stem}.npy", dst_cache / "test/labels/normal" / f"{stem}.npy"
        if not (dst_img.exists() and dst_lbl.exists()):
            jobs.append((r["im_spec"], None, str(dst_img), str(dst_lbl), size))
    for r in pos_recs:
        stem = r["filename"].removesuffix(".gz").removesuffix(".nii")
        sub = r["subtype"]
        dst_img = dst_cache / f"test/imgs/abnormal/{sub}" / f"{stem}.npy"
        dst_lbl = dst_cache / f"test/labels/abnormal/{sub}" / f"{stem}.npy"
        pos_jobs.append((r["im_spec"], r["gt_spec"], str(dst_img), str(dst_lbl), size))

    dst_cache.mkdir(parents=True, exist_ok=True)
    print(f"Preparing BHSD into {dst_cache}: {len(train_norm)} train, {len(test_norm)} test_norm, {len(pos_recs)} pos...", flush=True)
    fallbacks = 0
    kept_pos = []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for _, fb in pool.map(_prep_bhsd_one, jobs, chunksize=4):
            fallbacks += int(fb)
        for r, (ok, fb) in zip(pos_recs, pool.map(_prep_bhsd_one, pos_jobs, chunksize=4), strict=True):
            fallbacks += int(fb)
            if ok:
                kept_pos.append(r)

    manifest = {
        "dataset": "bhsd",
        "size": list(size),
        "box_mm": list(BHSD_BOX_MM),
        "window_hu": list(BHSD_WINDOW_HU),
        "counts": {"train_all": len(train_norm), "test_normal": len(test_norm), "test_abnormal": len(kept_pos),
                   "subtypes": dict(Counter(r["subtype"] for r in kept_pos))},
        "splits": {
            "train_all": [{"patient_id": r["patient_id"], "zoom_z": r["zoom_z"]} for r in train_norm],
            "test_normal": [{"patient_id": r["patient_id"], "zoom_z": r["zoom_z"]} for r in test_norm],
            "test_abnormal": [{"patient_id": r["patient_id"], "subtype": r["subtype"], "zoom_z": r["zoom_z"]} for r in kept_pos],
        },
    }
    _atomic_write_text(dst_cache / "split_manifest.json", json.dumps(manifest, indent=2))
    print(f"BHSD complete (mask fallbacks: {fallbacks}): {manifest['counts']}", flush=True)


# ---------------------------------------------------------------------------
# 2. AutoPET II (Dataset221_AutoPETII_2023) - 3D Contrast CT, [-150, 250] HU
# ---------------------------------------------------------------------------


def _scan_autopet_covariates(args: tuple[str, str | None, str, int]) -> dict | None:
    im_path, gt_path, case, n_fg = args
    try:
        im = nib.load(im_path)
        zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
        if any(z <= 0 or not np.isfinite(z) for z in zooms):
            return None
        z_span = float(im.shape[2]) * zooms[2]
        if z_span < 500.0:
            return None
        hu_2x = np.asarray(im.dataobj, dtype=np.float32)[::2, ::2, ::2]
        soft = (hu_2x > -100.0) & (hu_2x < 150.0)
        lap_xy = _raw_inplane_lap_mad(hu_2x, soft)
        lap_z = float(np.median(np.abs(hu_2x[:, :, 1:-1] - 0.5 * (hu_2x[:, :, :-2] + hu_2x[:, :, 2:]))[soft[:, :, 1:-1]])) if int(soft[:, :, 1:-1].sum()) > 100 else 0.0
        return {
            "im_path": im_path,
            "gt_path": gt_path,
            "case": case,
            "patient_id": case.split("_")[1],
            "zoom_z": zooms[2],
            "zoom_xy": zooms[0],
            "lap_xy": lap_xy,
            "lap_z": lap_z,
            "n_fg": n_fg,
            "lesion_ml": float(n_fg * zooms[0] * zooms[1] * zooms[2] / 1000.0),
        }
    except Exception:
        return None


def _prep_autopet_one(job: tuple[str, str | None, str, str | None, tuple[int, int, int]]) -> tuple[bool, bool]:
    im_path, gt_path, dst_img, dst_lbl, size = job
    im = nib.load(im_path)
    im_c = nib.as_closest_canonical(im)
    hu = np.asarray(im_c.dataobj, dtype=np.float32)

    # Strictly label-blind body mask and torso centering
    body = _body_mask_ct(hu, thresh=-500.0)
    pts_vox = np.argwhere(body)
    pts_ras = pts_vox @ im_c.affine[:3, :3].T + im_c.affine[:3, 3]
    z_max = float(pts_ras[:, 2].max())
    torso_pts = pts_ras[pts_ras[:, 2] >= z_max - AUTOPET_BOX_MM[2]]
    center_ras = torso_pts.mean(0) if len(torso_pts) > 0 else pts_ras.mean(0)

    hu_box = resample_ras_box(hu, im_c.affine, center_ras, AUTOPET_BOX_MM, size, order=1, cval=-1000.0)
    body_box = resample_ras_box(body.astype(np.float32), im_c.affine, center_ras, AUTOPET_BOX_MM, size, order=1, cval=0.0) > 0.5
    body_box = ndimage.binary_fill_holes(body_box)

    if gt_path is not None:
        gt_raw = (np.asarray(nib.load(gt_path).dataobj) > 0).astype(np.float32)
        gt_c = nib.as_closest_canonical(nib.Nifti1Image(gt_raw, im.affine))
        gt_ras = np.asarray(gt_c.dataobj, dtype=np.float32)
        p_gt = resample_ras_box(gt_ras, gt_c.affine, center_ras, AUTOPET_BOX_MM, size, order=1, cval=0.0)
        gt_box, fb = _threshold_mask(p_gt)
        if not gt_box.any():
            return False, False
    else:
        gt_box, fb = None, False

    x = _window_unit(hu_box, AUTOPET_WINDOW_HU[0], AUTOPET_WINDOW_HU[1], body_box)
    _atomic_save_npy(dst_img, x)
    if dst_lbl is not None:
        _atomic_save_npy(dst_lbl, (gt_box if gt_box is not None else np.zeros(size, dtype=bool)).astype(np.uint8))
    return True, fb


def _resolve_autopet_raw(raw_dir: Path) -> Path | None:
    if _use_hf_source():
        return None
    cands = [raw_dir, raw_dir / "Dataset221_AutoPETII_2023"]
    if AUTOPET_DEFAULT_RAW is not None:
        cands.append(AUTOPET_DEFAULT_RAW)
    for cand in cands:
        if (cand / "labelsTr/labelsTr_corrected_report.json").exists():
            return cand
    return None


def select_autopet_cases(raw_dir: Path, workers: int = 16) -> tuple[list[dict], list[dict], list[dict]]:
    """Select matched patient-disjoint Ganzkoerper+KM train_norm, test_norm, and pos_matched records."""
    rep = json.loads((raw_dir / "labelsTr/labelsTr_corrected_report.json").read_text())
    scan_args = []
    for item in rep:
        case = item["case"]
        if "Ganzkoerper" not in case or "mit KM" not in case:
            continue
        im_p = raw_dir / "imagesTr" / f"{case}_0000.nii.gz"
        gt_p = raw_dir / "labelsTr" / f"{case}.nii.gz"
        if im_p.exists() and gt_p.exists():
            n_fg = int(item["n_foreground_voxels"])
            scan_args.append((str(im_p), str(gt_p) if n_fg > 0 else None, case, n_fg))

    print(f"Scanning {len(scan_args)} AutoPET Ganzkoerper+KM studies...", flush=True)
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        meta = [r for r in pool.map(_scan_autopet_covariates, scan_args, chunksize=8) if r is not None]

    pos_pids = {r["patient_id"] for r in meta if r["n_fg"] > 0}
    neg_raw = [r for r in meta if r["n_fg"] == 0 and r["patient_id"] not in pos_pids]
    pos_raw = [r for r in meta if r["n_fg"] > 0]

    def dedup(items: list[dict]) -> list[dict]:
        seen, out = set(), []
        for r in sorted(items, key=lambda d: d["case"]):
            if r["patient_id"] not in seen:
                seen.add(r["patient_id"])
                out.append(r)
        return out

    neg_recs = dedup(neg_raw)
    pos_recs = dedup(pos_raw)
    assert not ({r["patient_id"] for r in neg_recs} & {r["patient_id"] for r in pos_recs})

    rng = np.random.default_rng(0)
    neg_shuf = [neg_recs[i] for i in rng.permutation(len(neg_recs))]
    n_test_norm = min(100, len(neg_shuf) // 3)
    test_norm = neg_shuf[:n_test_norm]
    train_norm = neg_shuf[n_test_norm:]

    # Match 3 positive candidates per test_normal scan on (lap_xy, lap_z, zoom_z, zoom_xy) to remove texture drift
    pos_groups = _mahalanobis_tuples(
        pos_recs,
        test_norm,
        keys=("lap_xy", "lap_z", "zoom_z", "zoom_xy"),
        k_per_ref=min(3, max(1, len(pos_recs) // max(1, len(test_norm)))),
        rng=rng,
        weights=(2.5, 2.5, 1.0, 1.0),
    )
    pos_matched = [r for grp in pos_groups for r in grp]
    return train_norm, test_norm, pos_matched


def prepare_autopet(raw_dir: Path, dst_cache: Path, size: tuple[int, int, int] = (128, 128, 128), workers: int = 16) -> None:
    """Prepare patient-disjoint Ganzkoerper+KM 3D AutoPET II CT cache in [-150, 250] HU soft-tissue window."""
    local_raw = _resolve_autopet_raw(raw_dir)
    if local_raw is None:
        hf_dir = _download_hf_cropped(
            "autopet",
            raw_dir,
            allow_patterns=["*_ct.nii.gz", "*body_masks/**", "test/labels/**", "split_manifest.json", "README.md", "LICENSE"],
            required_keys=("file", "body_mask", "label"),
        )
        _prepare_from_hf_cropped("autopet", hf_dir, dst_cache, size, workers)
        return
    raw_dir = local_raw
    train_norm, test_norm, pos_matched = select_autopet_cases(raw_dir, workers=workers)
    ctx = mp.get_context("fork")

    stage_img = dst_cache / "_pos_stage_img"
    stage_lbl = dst_cache / "_pos_stage_lbl"
    jobs = []
    for idx, r in enumerate(train_norm):
        dst = dst_cache / "train" / f"{idx:04d}_{r['patient_id']}.npy"
        if not dst.exists():
            jobs.append((r["im_path"], None, str(dst), None, size))
    for r in test_norm:
        dst_img = dst_cache / "test/imgs/normal" / f"{r['patient_id']}.npy"
        dst_lbl = dst_cache / "test/labels/normal" / f"{r['patient_id']}.npy"
        if not (dst_img.exists() and dst_lbl.exists()):
            jobs.append((r["im_path"], None, str(dst_img), str(dst_lbl), size))

    pos_jobs = [(r["im_path"], r["gt_path"], str(stage_img / f"{r['patient_id']}.npy"), str(stage_lbl / f"{r['patient_id']}.npy"), size)
                for r in pos_matched]

    dst_cache.mkdir(parents=True, exist_ok=True)
    print(f"Preparing AutoPET: {len(train_norm)} train, {len(test_norm)} test_norm, {len(pos_jobs)} matched pos...", flush=True)
    fallbacks = 0
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for _, fb in pool.map(_prep_autopet_one, jobs, chunksize=4):
            fallbacks += int(fb)
        kept_pos = []
        for r, (ok, fb) in zip(pos_matched, pool.map(_prep_autopet_one, pos_jobs, chunksize=4), strict=True):
            fallbacks += int(fb)
            if ok:
                kept_pos.append(r)

    cats = _tertile_labels(kept_pos, ("small_burden", "medium_burden", "large_burden"))
    for r, cat in zip(kept_pos, cats, strict=True):
        pid = r["patient_id"]
        dst_i = dst_cache / f"test/imgs/abnormal/{cat}" / f"{pid}.npy"
        dst_l = dst_cache / f"test/labels/abnormal/{cat}" / f"{pid}.npy"
        dst_i.parent.mkdir(parents=True, exist_ok=True)
        dst_l.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage_img / f"{pid}.npy"), str(dst_i))
        shutil.move(str(stage_lbl / f"{pid}.npy"), str(dst_l))
    shutil.rmtree(stage_img, ignore_errors=True)
    shutil.rmtree(stage_lbl, ignore_errors=True)

    manifest = {
        "dataset": "autopet",
        "size": list(size),
        "box_mm": list(AUTOPET_BOX_MM),
        "window_hu": list(AUTOPET_WINDOW_HU),
        "counts": {"train_all": len(train_norm), "test_normal": len(test_norm), "test_abnormal": len(kept_pos),
                   "subtypes": dict(Counter(cats))},
        "splits": {
            "train_all": [{"patient_id": r["patient_id"], "zoom_z": r["zoom_z"]} for r in train_norm],
            "test_normal": [{"patient_id": r["patient_id"], "zoom_z": r["zoom_z"]} for r in test_norm],
            "test_abnormal": [{"patient_id": r["patient_id"], "cat": c, "zoom_z": r["zoom_z"], "lesion_ml": r["lesion_ml"]}
                              for r, c in zip(kept_pos, cats, strict=True)],
        },
    }
    _atomic_write_text(dst_cache / "split_manifest.json", json.dumps(manifest, indent=2))
    print(f"AutoPET complete (mask fallbacks: {fallbacks}): {manifest['counts']}", flush=True)


# ---------------------------------------------------------------------------
# 3. LIDC-IDRI (Dataset237_LIDC) - 3D Single-Lung CT, [-1000, 400] HU
# ---------------------------------------------------------------------------


def _scan_lidc_case(args: tuple[str, str, str, str]) -> list[dict]:
    cid, pid, im_path, lbl_path = args
    try:
        im = nib.load(im_path)
        lbl = nib.load(lbl_path)
        if im.shape != lbl.shape:
            return []
        zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
        if any(z <= 0 or not np.isfinite(z) for z in zooms) or zooms[2] > 3.0:
            return []

        im_c = nib.as_closest_canonical(im)
        lbl_c = nib.as_closest_canonical(lbl)
        hu = np.asarray(im_c.dataobj, dtype=np.float32)
        lb = np.asarray(lbl_c.dataobj, dtype=np.uint8)
        body = _body_mask_ct(hu, thresh=-500.0)
        if not body.any():
            return []
        x_mid = int(round(float(np.argwhere(body[::2, ::2, ::2])[:, 0].mean()) * 2.0))
        if x_mid <= 16 or x_mid >= hu.shape[0] - 16:
            return []

        vox_ml = abs(float(np.linalg.det(im_c.affine[:3, :3]))) / 1000.0
        out = []
        for side, sl in (("L", slice(0, x_mid)), ("R", slice(x_mid, hu.shape[0]))):
            lb_h = lb[sl]
            n1 = int((lb_h == 1).sum())
            n2 = int((lb_h == 2).sum())
            if n1 == 0 and n2 == 0:
                status = "clean"
            elif n1 > 0:
                status = "pos"
            else:
                status = "ignore"
            hu_h2 = hu[sl][::2, ::2, ::2]
            aer = (hu_h2 > -920.0) & (hu_h2 < -650.0)
            lap_xy = _raw_inplane_lap_mad(hu_h2, aer)
            out.append({
                "cid": cid,
                "patient_id": pid,
                "side": side,
                "im_path": im_path,
                "lbl_path": lbl_path,
                "zoom_z": zooms[2],
                "zoom_xy": zooms[0],
                "lap_xy": lap_xy,
                "status": status,
                "lesion_ml": float(n1 * vox_ml),
            })
        return out
    except Exception:
        return []


def _prep_lidc_one(job: tuple[str, str | None, str, str, str | None, tuple[int, int, int]]) -> tuple[bool, bool]:
    im_path, lbl_path, side, dst_img, dst_lbl, size = job
    im = nib.load(im_path)
    im_c = nib.as_closest_canonical(im)
    hu = np.asarray(im_c.dataobj, dtype=np.float32)
    body = _body_mask_ct(hu, thresh=-500.0)
    x_mid = int(round(float(np.argwhere(body[::2, ::2, ::2])[:, 0].mean()) * 2.0))

    keep_mask = np.zeros_like(body)
    if side == "L":
        keep_mask[:x_mid] = True
    else:
        keep_mask[x_mid:] = True

    body_h = body & keep_mask
    hu_h = np.where(keep_mask, hu, -1000.0)
    lung_ds = (hu_h[::2, ::2, :] < -320.0) & body_h[::2, ::2, :]
    lbl_l, n_l = ndimage.label(lung_ds)
    if n_l > 0:
        szs = np.bincount(lbl_l.ravel())
        szs[0] = 0
        lung_ds = lbl_l == szs.argmax()
    if int(lung_ds.sum()) > 150:
        pts_vox = np.argwhere(lung_ds).astype(np.float64) * np.array([2.0, 2.0, 1.0])
    else:
        pts_vox = np.argwhere(body_h[::2, ::2, :]).astype(np.float64) * np.array([2.0, 2.0, 1.0])
    center_ras = pts_vox.mean(0) @ im_c.affine[:3, :3].T + im_c.affine[:3, 3]

    hu_box = resample_ras_box(hu_h, im_c.affine, center_ras, LIDC_BOX_MM, size, order=1, cval=-1000.0)
    body_box = resample_ras_box(body_h.astype(np.float32), im_c.affine, center_ras, LIDC_BOX_MM, size, order=1, cval=0.0) > 0.5
    body_box = ndimage.binary_fill_holes(body_box)

    gt_box, fb = None, False
    if lbl_path is not None:
        lbl_c = nib.as_closest_canonical(nib.load(lbl_path))
        lb = np.asarray(lbl_c.dataobj)
        lb_h = np.where(keep_mask, lb == 1, False).astype(np.float32)
        p_gt = resample_ras_box(lb_h, lbl_c.affine, center_ras, LIDC_BOX_MM, size, order=1, cval=0.0)
        gt_box, fb = _threshold_mask(p_gt)
        if not gt_box.any():
            return False, False

    if side == "R":
        hu_box = hu_box[::-1, :, :].copy()
        if gt_box is not None:
            gt_box = gt_box[::-1, :, :].copy()
        body_box = body_box[::-1, :, :].copy()

    x = _window_unit(hu_box, LIDC_WINDOW_HU[0], LIDC_WINDOW_HU[1], body_box)
    _atomic_save_npy(dst_img, x)
    if dst_lbl is not None:
        _atomic_save_npy(dst_lbl, (gt_box if gt_box is not None else np.zeros(size, dtype=bool)).astype(np.uint8))
    return True, fb


def _resolve_lidc_raw(raw_dir: Path) -> Path | None:
    if _use_hf_source():
        return None
    cands = [raw_dir, raw_dir / "Dataset237_LIDC"]
    if LIDC_DEFAULT_RAW is not None:
        cands.append(LIDC_DEFAULT_RAW)
    for cand in cands:
        if (cand / "dataset.json").exists():
            return cand
    return None


def select_lidc_cases(raw_dir: Path, workers: int = 16) -> tuple[list[dict], list[dict], list[dict], list[str]]:
    """Select patient-disjoint, texture-matched single-lung LIDC records."""
    dj = json.loads((raw_dir / "dataset.json").read_text())["dataset"]
    nod = json.loads((raw_dir / "nodules.json").read_text())
    nnunet_raw = raw_dir.parent

    scan_args = []
    for cid, entry in sorted(dj.items()):
        if nod.get(cid, {}).get("issues"):
            continue
        im_p = entry["images"][0].replace("$nnUNet_raw", str(nnunet_raw))
        if im_p.startswith("./"):
            im_p = str(raw_dir / im_p[2:])
        elif not Path(im_p).exists():
            im_p = str(raw_dir / "imagesTr" / Path(im_p).name)
        lb_p = entry["label"]
        if lb_p.startswith("./"):
            lb_p = str(raw_dir / lb_p[2:])
        elif not Path(lb_p).exists():
            lb_p = str(raw_dir / "labelsTr" / Path(lb_p).name)
        if Path(im_p).exists() and Path(lb_p).exists():
            pid = nod[cid]["patient_id"]
            scan_args.append((cid, pid, im_p, lb_p))

    print(f"Scanning {len(scan_args)} LIDC cases for single-lung status...", flush=True)
    ctx = mp.get_context("fork")
    all_halves: list[dict] = []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for res in pool.map(_scan_lidc_case, scan_args, chunksize=8):
            all_halves.extend(res)

    by_pat: dict[str, list[dict]] = defaultdict(list)
    for h in all_halves:
        by_pat[h["patient_id"]].append(h)

    clean_only_pats, clean_mixed_pats, pos_only_pats = [], [], []
    rng = np.random.default_rng(0)
    for _, hs in sorted(by_pat.items()):
        cleans = [h for h in hs if h["status"] == "clean"]
        poss = [h for h in hs if h["status"] == "pos"]
        if cleans and not poss:
            clean_only_pats.append(cleans[int(rng.integers(len(cleans)))])
        elif cleans and poss:
            clean_mixed_pats.append(cleans[int(rng.integers(len(cleans)))])
        elif poss:
            pos_only_pats.append(poss[int(rng.integers(len(poss)))])

    clean_pool = clean_only_pats + clean_mixed_pats
    perm = rng.permutation(len(clean_pool))
    clean_pool = [clean_pool[i] for i in perm]
    n_test_norm = min(80, max(50, len(clean_pool) // 3))
    test_norm = clean_pool[:n_test_norm]
    train_norm = clean_pool[n_test_norm:]

    used_pids = {r["patient_id"] for r in test_norm + train_norm}
    pos_avail = [r for r in pos_only_pats if r["patient_id"] not in used_pids]
    pos_groups = _mahalanobis_tuples(
        pos_avail,
        test_norm,
        keys=("zoom_z", "zoom_xy", "lap_xy"),
        k_per_ref=min(3, max(1, len(pos_avail) // max(1, len(test_norm)))),
        rng=rng,
        weights=(2.0, 1.5, 2.0),
    )
    pos_sel = [r for grp in pos_groups for r in grp]
    cats = _tertile_labels(pos_sel, ("small_nodule", "medium_nodule", "large_nodule"))
    return train_norm, test_norm, pos_sel, cats


def prepare_lidc(raw_dir: Path, dst_cache: Path, size: tuple[int, int, int] = (128, 128, 128), workers: int = 16) -> None:
    """Prepare patient-disjoint single-lung 3D LIDC thoracic CT cache in [-1000, 400] HU window."""
    local_raw = _resolve_lidc_raw(raw_dir)
    if local_raw is None:
        hf_dir = _download_hf_cropped("lidc", raw_dir, required_keys=("file", "body_mask", "label"))
        _prepare_from_hf_cropped("lidc", hf_dir, dst_cache, size, workers)
        return
    raw_dir = local_raw
    train_norm, test_norm, pos_sel, cats = select_lidc_cases(raw_dir, workers=workers)
    ctx = mp.get_context("fork")

    jobs = []
    for idx, r in enumerate(train_norm):
        dst = dst_cache / "train" / f"{idx:04d}_{r['cid']}_{r['side']}.npy"
        if not dst.exists():
            jobs.append((r["im_path"], None, r["side"], str(dst), None, size))
    for r in test_norm:
        dst_i = dst_cache / "test/imgs/normal" / f"{r['cid']}_{r['side']}.npy"
        dst_l = dst_cache / "test/labels/normal" / f"{r['cid']}_{r['side']}.npy"
        if not (dst_i.exists() and dst_l.exists()):
            jobs.append((r["im_path"], None, r["side"], str(dst_i), str(dst_l), size))
    pos_jobs = []
    for r, cat in zip(pos_sel, cats, strict=True):
        dst_i = dst_cache / f"test/imgs/abnormal/{cat}" / f"{r['cid']}_{r['side']}.npy"
        dst_l = dst_cache / f"test/labels/abnormal/{cat}" / f"{r['cid']}_{r['side']}.npy"
        pos_jobs.append((r["im_path"], r["lbl_path"], r["side"], str(dst_i), str(dst_l), size))

    dst_cache.mkdir(parents=True, exist_ok=True)
    print(f"Preparing LIDC: {len(train_norm)} train, {len(test_norm)} test_norm, {len(pos_jobs)} pos...", flush=True)
    fallbacks = 0
    kept_pos = []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for _, fb in pool.map(_prep_lidc_one, jobs, chunksize=4):
            fallbacks += int(fb)
        for (r, cat), (ok, fb) in zip(zip(pos_sel, cats, strict=True), pool.map(_prep_lidc_one, pos_jobs, chunksize=4), strict=True):
            fallbacks += int(fb)
            if ok:
                kept_pos.append((r, cat))

    manifest = {
        "dataset": "lidc",
        "size": list(size),
        "box_mm": list(LIDC_BOX_MM),
        "window_hu": list(LIDC_WINDOW_HU),
        "counts": {"train_all": len(train_norm), "test_normal": len(test_norm), "test_abnormal": len(kept_pos),
                   "subtypes": dict(Counter(c for _, c in kept_pos))},
        "splits": {
            "train_all": [{"patient_id": r["patient_id"], "side": r["side"], "zoom_z": r["zoom_z"]} for r in train_norm],
            "test_normal": [{"patient_id": r["patient_id"], "side": r["side"], "zoom_z": r["zoom_z"]} for r in test_norm],
            "test_abnormal": [{"patient_id": r["patient_id"], "side": r["side"], "cat": c, "zoom_z": r["zoom_z"]}
                              for r, c in kept_pos],
        },
    }
    _atomic_write_text(dst_cache / "split_manifest.json", json.dumps(manifest, indent=2))
    print(f"LIDC complete (mask fallbacks: {fallbacks}): {manifest['counts']}", flush=True)


# ---------------------------------------------------------------------------
# 4. PI-CAI - 3D Prostate Axial T2w MRI (graded + Pooch25 binary csPCa masks)
# ---------------------------------------------------------------------------

_MHA_DTYPES = {
    "MET_CHAR": "i1",
    "MET_UCHAR": "u1",
    "MET_SHORT": "i2",
    "MET_USHORT": "u2",
    "MET_INT": "i4",
    "MET_UINT": "u4",
    "MET_FLOAT": "f4",
    "MET_DOUBLE": "f8",
}


def download_picai(raw_dir: Path, include_dwi: bool = True) -> None:
    """Download picai_labels and T2w (+ optional ADC/HBV DWI) images from Zenodo 6624726."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir = raw_dir / "picai_labels"
    if not (lbl_dir / "clinical_information/marksheet.csv").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/DIAGNijmegen/picai_labels.git", str(lbl_dir)], check=True)

    img_dir = raw_dir / "images"
    dwi_dir = raw_dir / "images_dwi"
    img_dir.mkdir(parents=True, exist_ok=True)
    if include_dwi:
        dwi_dir.mkdir(parents=True, exist_ok=True)
    has_t2w = len(list(img_dir.glob("*_t2w.mha"))) + len(list(img_dir.glob("*_0000.mha"))) >= 1450
    has_dwi = (not include_dwi) or len(list(dwi_dir.glob("*_adc.mha"))) >= 1450
    if has_t2w and has_dwi:
        return

    for fold in range(5):
        marker = img_dir / f".fold{fold}_{'all' if include_dwi else 't2w'}.done"
        if marker.exists():
            continue
        zp = raw_dir / f"picai_public_images_fold{fold}.zip"
        url = f"https://zenodo.org/api/records/6624726/files/picai_public_images_fold{fold}.zip/content"
        print(f"Downloading PI-CAI fold {fold} from Zenodo...", flush=True)
        subprocess.run(["curl", "-sS", "-L", "-C", "-", "-o", str(zp), url], check=True)
        with zipfile.ZipFile(zp, "r") as zf:
            t2w_members = [m for m in zf.namelist() if m.endswith(("_t2w.mha", "_0000.mha"))]
            for m in t2w_members:
                out_f = img_dir / Path(m).name
                if not out_f.exists():
                    _atomic_write_bytes(out_f, zf.read(m))
            if include_dwi:
                dwi_members = [m for m in zf.namelist() if m.endswith(("_adc.mha", "_hbv.mha"))]
                for m in dwi_members:
                    out_f = dwi_dir / Path(m).name
                    if not out_f.exists():
                        _atomic_write_bytes(out_f, zf.read(m))
        zp.unlink()
        marker.touch()
        print(f"  extracted {len(t2w_members)} T2w volumes from fold {fold}", flush=True)


def read_mha_ras(path: Path, ref_nii: nib.Nifti1Image | None = None) -> nib.Nifti1Image:
    """Read a MetaImage (.mha) file with pure Python + zlib and return a canonical RAS NIfTI."""
    header: dict[str, str] = {}
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                msg = f"Unexpected EOF reading header of {path}"
                raise ValueError(msg)
            decoded = line.decode("ascii", errors="ignore").strip()
            if "=" in decoded:
                k, v = [p.strip() for p in decoded.split("=", 1)]
                header[k.lower()] = v
                if k.lower() == "elementdatafile":
                    break
        raw = f.read()

    if header.get("compresseddata", "false").lower() == "true":
        raw = zlib.decompress(raw)

    dims = [int(x) for x in header["dimsize"].split()]
    nx, ny, nz = dims[:3]
    spacing = np.array([float(x) for x in header["elementspacing"].split()[:3]], dtype=np.float64)
    origin_str = header.get("offset") or header.get("origin") or header.get("position")
    origin = np.array([float(x) for x in origin_str.split()[:3]], dtype=np.float64)

    tmat = header.get("transformmatrix") or header.get("orientation") or "1 0 0 0 1 0 0 0 1"
    r_vals = np.array([float(x) for x in tmat.split()[:9]], dtype=np.float64)

    endian = ">" if header.get("elementbyteordermsb", "false").lower() == "true" else "<"
    dtype = np.dtype(endian + _MHA_DTYPES[header["elementtype"].upper()])
    arr = np.frombuffer(raw, dtype=dtype, count=nx * ny * nz).reshape((nz, ny, nx)).transpose(2, 1, 0).astype(np.float32)

    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])

    def _make_ras_aff(rot: np.ndarray) -> np.ndarray:
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot @ np.diag(spacing)
        aff[:3, 3] = origin
        return lps_to_ras @ aff

    aff_row = _make_ras_aff(r_vals.reshape(3, 3))
    aff_col = _make_ras_aff(r_vals.reshape(3, 3).T)
    if ref_nii is not None and ref_nii.shape[:3] == (nx, ny, nz):
        err_row = float(np.abs(aff_row - ref_nii.affine).max())
        err_col = float(np.abs(aff_col - ref_nii.affine).max())
        aff_ras = aff_col if err_col < err_row else aff_row
        if min(err_row, err_col) > 0.5:
            msg = f"MHA affine mismatch on {path.name}: err_row={err_row:.4f}, err_col={err_col:.4f}"
            raise ValueError(msg)
    else:
        aff_ras = aff_col

    return nib.as_closest_canonical(nib.Nifti1Image(arr, aff_ras))


def _picai_lesion_binary(les_p: str, arr: np.ndarray) -> np.ndarray:
    """Pooch25 uses binary 1 for csPCa; Bosma resampled/original uses ISUP grade 2..5 (1 = indolent ISUP 1)."""
    return (arr > 0) if "Pooch25" in Path(les_p).parts else (arr >= 2)


def _check_picai_positive(args: tuple[str, str, list[str], dict]) -> dict | None:
    mha_p, wg_p, les_cands, row = args
    for les_p in les_cands:
        les = nib.load(les_p)
        arr = np.asarray(les.dataobj)
        if _picai_lesion_binary(les_p, arr).any():
            return {**row, "mha_path": mha_p, "wg_path": wg_p, "les_path": les_p}
    return None


def _prep_picai_one(job: tuple[str, str, str | None, str, str | None, tuple[int, int, int]]) -> tuple[bool, bool]:
    mha_p, wg_p, les_p, dst_img, dst_lbl, size = job
    wg_nii = nib.load(wg_p)
    t2_c = read_mha_ras(Path(mha_p), ref_nii=wg_nii)
    wg_c = nib.as_closest_canonical(wg_nii)
    wg_arr = np.asarray(wg_c.dataobj) > 0
    if not wg_arr.any():
        msg = f"Empty whole_gland mask: {wg_p}"
        raise ValueError(msg)
    pts = np.argwhere(wg_arr)
    center_ras = pts.mean(0) @ wg_c.affine[:3, :3].T + wg_c.affine[:3, 3]

    t2_box = resample_ras_box(
        np.asarray(t2_c.dataobj, dtype=np.float32),
        t2_c.affine,
        center_ras,
        PICAI_BOX_MM,
        size,
        order=1,
        cval=0.0,
    )
    aperture, _ = _ellipsoid_aperture(size)
    lo, hi = np.percentile(t2_box[aperture], [0.5, 99.5])
    x = _window_unit(t2_box, float(lo), float(hi), aperture)

    used_fallback = False
    gt_box = None
    if dst_lbl is not None and les_p is not None:
        les_nii = nib.load(les_p)
        les_c = nib.as_closest_canonical(les_nii)
        les_bin = _picai_lesion_binary(les_p, np.asarray(les_c.dataobj)).astype(np.float32)
        p_gt = resample_ras_box(les_bin, les_c.affine, center_ras, PICAI_BOX_MM, size, order=1, cval=0.0)
        gt_box, used_fallback = _threshold_mask(p_gt)
        if not gt_box.any():
            return False, False

    _atomic_save_npy(dst_img, x)
    if dst_lbl is not None:
        _atomic_save_npy(dst_lbl, (gt_box if gt_box is not None else np.zeros(size, dtype=bool)).astype(np.uint8))
    return True, used_fallback


def _max_pirads(val: str) -> int:
    nums = [int(x) for x in val.replace(" ", "").split(",") if x.isdigit()]
    return max(nums) if nums else 0


def build_center_balanced_train_order(pools_tr: dict[str, list], seed: int = 0) -> list:
    """Order training records so both train_tr (first 90%) and train_val (last 10%),
    plus all 5 sequential ManyTasks3D folds within train_tr, preserve center proportions."""
    rng = np.random.default_rng(seed)
    total = sum(len(v) for v in pools_tr.values())
    n_tr_target = int(0.9 * total)
    raw_shares = {c: 0.9 * len(v) for c, v in pools_tr.items()}
    tr_counts = {c: min(len(pools_tr[c]), int(raw_shares[c])) for c in sorted(pools_tr)}
    rem = n_tr_target - sum(tr_counts.values())
    for c in sorted(pools_tr, key=lambda k: (raw_shares[k] - tr_counts[k]), reverse=True):
        if rem <= 0:
            break
        if tr_counts[c] < len(pools_tr[c]):
            tr_counts[c] += 1
            rem -= 1
    train_tr, train_val = [], []
    for c in sorted(pools_tr):
        items = list(pools_tr[c])
        k = tr_counts[c]
        train_tr.extend(items[:k])
        train_val.extend(items[k:])
    if len(train_tr) > 1:
        train_tr = [train_tr[i] for i in rng.permutation(len(train_tr))]
    if len(train_val) > 1:
        train_val = [train_val[i] for i in rng.permutation(len(train_val))]
    return train_tr + train_val


def select_picai_cases(raw_dir: Path, workers: int = 16) -> tuple[list[dict], list[dict], list[dict]]:
    """Select center-balanced PI-CAI v3 train_norm, test_norm, and test_abn records from raw .mha + picai_labels."""
    labels_dir = raw_dir / "picai_labels"
    marksheet = labels_dir / "clinical_information/marksheet.csv"
    mha_map = {
        p.name.removesuffix("_t2w.mha").removesuffix("_0000.mha"): str(p)
        for p in (raw_dir / "images").rglob("*.mha")
        if p.name.endswith(("_t2w.mha", "_0000.mha"))
    }
    wg_dirs = [
        labels_dir / "anatomical_delineations/whole_gland/AI/Bosma22b",
        labels_dir / "anatomical_delineations/whole_gland/AI/Guerbet23",
        labels_dir / "anatomical_delineations/whole_gland/AI",
    ]
    res_dir = labels_dir / "csPCa_lesion_delineations/human_expert/resampled"
    pooch_dir = labels_dir / "csPCa_lesion_delineations/human_expert/Pooch25"
    orig_dir = labels_dir / "csPCa_lesion_delineations/human_expert/original"

    with open(marksheet) as f:
        rows = list(csv.DictReader(f))

    pos_cands, norm_raw = [], []
    for r in rows:
        sid = f"{r['patient_id']}_{r['study_id']}"
        mha_p = mha_map.get(sid)
        wg_p = next((d / f"{sid}.nii.gz" for d in wg_dirs if (d / f"{sid}.nii.gz").exists()), None)
        if not mha_p or wg_p is None:
            continue
        if r["case_csPCa"] == "YES" and r["case_ISUP"] in {"2", "3", "4", "5"}:
            les_cands = [str(p) for p in (res_dir / f"{sid}.nii.gz", pooch_dir / f"{sid}.nii.gz", orig_dir / f"{sid}.nii.gz") if p.exists()]
            if les_cands:
                pos_cands.append((mha_p, str(wg_p), les_cands, r))
        elif r["case_csPCa"] == "NO" and r["case_ISUP"] in {"0", ""} and _max_pirads(r["lesion_PIRADS"]) <= 2:
            norm_raw.append({**r, "mha_path": mha_p, "wg_path": str(wg_p), "les_path": None})

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        pos_valid = [r for r in pool.map(_check_picai_positive, pos_cands, chunksize=8) if r is not None]

    seen_pos, pos_recs = set(), []
    for r in pos_valid:
        if r["patient_id"] not in seen_pos:
            seen_pos.add(r["patient_id"])
            pos_recs.append(r)

    seen_norm, norm_recs = set(), []
    for r in norm_raw:
        pid = r["patient_id"]
        if pid not in seen_pos and pid not in seen_norm:
            seen_norm.add(pid)
            norm_recs.append(r)

    print(f"PI-CAI verified candidates: {len(pos_recs)} unique csPCa patients, {len(norm_recs)} clean controls", flush=True)
    _ = read_mha_ras(Path(pos_recs[0]["mha_path"]), ref_nii=nib.load(pos_recs[0]["wg_path"]))

    rng = np.random.default_rng(0)
    pos_by_c: dict[str, list[dict]] = defaultdict(list)
    norm_by_c: dict[str, list[dict]] = defaultdict(list)
    for r in pos_recs:
        pos_by_c[r["center"]].append(r)
    for r in norm_recs:
        norm_by_c[r["center"]].append(r)

    targets = {"RUMC": 120, "ZGT": 45, "PCNN": 35}
    test_norm, test_abn, rem_by_c = [], [], {}
    for c, tgt_n in targets.items():
        p_list = [pos_by_c[c][i] for i in rng.permutation(len(pos_by_c[c]))]
        n_list = [norm_by_c[c][i] for i in rng.permutation(len(norm_by_c[c]))]
        n_tn = min(tgt_n, len(n_list) // 3, len(p_list) // 2)
        test_norm.extend(n_list[:n_tn])
        test_abn.extend(p_list[: 2 * n_tn])
        rem_by_c[c] = n_list[n_tn:]

    # Keep exact same center proportions in train_norm via uniform multiplier k_mult
    k_mult = min(len(rem_by_c[c]) / max(1, sum(1 for r in test_norm if r["center"] == c)) for c in rem_by_c)
    pools_tr = {}
    for c in sorted(rem_by_c):
        n_c = sum(1 for r in test_norm if r["center"] == c)
        pools_tr[c] = rem_by_c[c][: max(1, int(round(k_mult * n_c)))]
    train_norm = build_center_balanced_train_order(pools_tr, seed=0)
    return train_norm, test_norm, test_abn


def prepare_picai(raw_dir: Path, dst_cache: Path, size: tuple[int, int, int] = (128, 128, 128), workers: int = 16) -> None:
    """Prepare center-balanced, RAS-aligned 3D PI-CAI Axial T2w cache (all 425 csPCa candidates)."""
    src_mode = os.environ.get("MOOD3D_SOURCE", "").strip().lower()
    labels_dir = raw_dir / "picai_labels"
    marksheet = labels_dir / "clinical_information/marksheet.csv"
    n_imgs = len(list((raw_dir / "images").glob("*_t2w.mha"))) + len(list((raw_dir / "images").glob("*_0000.mha")))
    has_raw = marksheet.exists() and n_imgs >= 1400
    if src_mode == "raw" and not has_raw:
        download_picai(raw_dir)
        has_raw = True
    if not has_raw or src_mode == "hf":
        hf_dir = _download_hf_cropped(
            "picai",
            raw_dir,
            allow_patterns=["*_t2w.nii.gz", "test/labels/**", "split_manifest.json", "README.md", "LICENSE"],
            required_keys=("file", "label"),
        )
        _prepare_from_hf_cropped("picai", hf_dir, dst_cache, size, workers)
        return

    train_norm, test_norm, test_abn = select_picai_cases(raw_dir, workers=workers)
    ctx = mp.get_context("fork")

    jobs, pos_jobs = [], []
    for idx, r in enumerate(train_norm):
        sid = f"{r['patient_id']}_{r['study_id']}"
        dst = dst_cache / "train" / f"{idx:04d}_{sid}.npy"
        if not dst.exists():
            jobs.append((r["mha_path"], r["wg_path"], None, str(dst), None, size))
    for r in test_norm:
        sid = f"{r['patient_id']}_{r['study_id']}"
        dst_i, dst_l = dst_cache / "test/imgs/normal" / f"{sid}.npy", dst_cache / "test/labels/normal" / f"{sid}.npy"
        if not (dst_i.exists() and dst_l.exists()):
            jobs.append((r["mha_path"], r["wg_path"], None, str(dst_i), str(dst_l), size))
    for r in test_abn:
        sid = f"{r['patient_id']}_{r['study_id']}"
        cat = f"isup{r['case_ISUP']}"
        dst_i, dst_l = dst_cache / f"test/imgs/abnormal/{cat}" / f"{sid}.npy", dst_cache / f"test/labels/abnormal/{cat}" / f"{sid}.npy"
        pos_jobs.append((r["mha_path"], r["wg_path"], r["les_path"], str(dst_i), str(dst_l), size))

    dst_cache.mkdir(parents=True, exist_ok=True)
    print(f"Preparing PI-CAI into {dst_cache}: {len(train_norm)} train, {len(test_norm)} test_norm, {len(pos_jobs)} pos...", flush=True)
    fallbacks = 0
    kept_pos = []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for _, fb in pool.map(_prep_picai_one, jobs, chunksize=4):
            fallbacks += int(fb)
        for r, (ok, fb) in zip(test_abn, pool.map(_prep_picai_one, pos_jobs, chunksize=4), strict=True):
            fallbacks += int(fb)
            if ok:
                kept_pos.append(r)

    manifest = {
        "dataset": "picai",
        "size": list(size),
        "box_mm": list(PICAI_BOX_MM),
        "counts": {"train_all": len(train_norm), "test_normal": len(test_norm), "test_abnormal": len(kept_pos),
                   "isup": dict(Counter(f"isup{r['case_ISUP']}" for r in kept_pos)),
                   "centers_train": dict(Counter(r["center"] for r in train_norm)),
                   "centers_test_normal": dict(Counter(r["center"] for r in test_norm)),
                   "centers_test_abnormal": dict(Counter(r["center"] for r in kept_pos))},
        "splits": {
            "train_all": [{"patient_id": r["patient_id"], "center": r["center"]} for r in train_norm],
            "test_normal": [{"patient_id": r["patient_id"], "center": r["center"]} for r in test_norm],
            "test_abnormal": [{"patient_id": r["patient_id"], "center": r["center"], "isup": r["case_ISUP"]} for r in kept_pos],
        },
    }
    _atomic_write_text(dst_cache / "split_manifest.json", json.dumps(manifest, indent=2))
    print(f"PI-CAI complete (mask fallbacks: {fallbacks}): {manifest['counts']}", flush=True)


# ---------------------------------------------------------------------------
# 5. PanTS (BodyMaps/PanTSMini) - 3D Abdominal CT, [-150, 250] HU
# ---------------------------------------------------------------------------


def _parse_pants_xlsx(xlsx_path: Path) -> list[dict]:
    zf = zipfile.ZipFile(xlsx_path)
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    shared = ["".join(si.itertext()) for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("a:si", ns)]

    def col_idx(ref: str) -> int:
        s = re.match(r"[A-Z]+", ref).group(0)
        n = 0
        for ch in s:
            n = n * 26 + (ord(ch) - 64)
        return n - 1

    sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
    all_rows = []
    for row in sheet.findall(".//a:row", ns):
        d = {}
        for c in row.findall("a:c", ns):
            v = c.find("a:v", ns)
            if v is not None and v.text is not None:
                d[col_idx(c.attrib["r"])] = shared[int(v.text)] if c.attrib.get("t") == "s" else v.text
        all_rows.append(d)
    hdr = [all_rows[0].get(i, f"col{i}") for i in range(max(all_rows[0]) + 1)]
    out = []
    for d in all_rows[1:]:
        rec = {hdr[i]: d.get(i, "") for i in range(len(hdr))}
        if rec.get("PanTS ID"):
            out.append(rec)
    return out


def _plan_pants_split(meta_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Select matched contrast-enhanced (site detail, Venous/Arterial) split across all PanTSMini shards (~800 train)."""
    strata: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(lambda: {"0": [], "1": []})
    for r in meta_rows:
        site = r.get("site detail", "").strip()
        phase = r.get("ct phase", "").strip()
        tum = r.get("tumor?", "").strip()
        # Strictly contrast-enhanced Arterial / Venous CT only (exclude Non-contrast where tumors are isodense)
        if not site or phase not in ("Venous", "Arterial") or tum not in ("0", "1"):
            continue
        try:
            sp = [float(x.strip("() ")) for x in r["spacing"].split(",")]
            if len(sp) < 3 or any(z <= 0 for z in sp[:3]) or sp[2] > 5.0:
                continue
        except Exception:
            continue
        strata[(site, phase)][tum].append({**r, "zoom_z": sp[2], "site": site, "phase": phase})

    rng = np.random.default_rng(0)
    raw_counts = {}
    for key in sorted(strata):
        n_take = min(len(strata[key]["1"]), len(strata[key]["0"]) // 4)
        if n_take >= 5:
            raw_counts[key] = n_take

    # Scale proportionally so 3 * test_norm ~= 800 training normals (matching MOOD Brain's 800!)
    total_raw = sum(raw_counts.values())
    scale = min(1.0, 267.0 / max(1, total_raw))
    test_norm, test_abn, strata_pools = [], [], {}
    for key, n_raw in sorted(raw_counts.items()):
        n_tn = max(4, int(round(scale * n_raw)))
        n_tr = 3 * n_tn
        n_list = [strata[key]["0"][i] for i in rng.permutation(len(strata[key]["0"]))]
        p_list = [strata[key]["1"][i] for i in rng.permutation(len(strata[key]["1"]))]
        n_tn = min(n_tn, len(p_list), len(n_list) // 4)
        n_tr = 3 * n_tn
        test_norm.extend(n_list[:n_tn])
        test_abn.extend(p_list[:n_tn])
        strata_pools[key] = n_list[n_tn : n_tn + n_tr]

    train_norm = []
    max_len = max(len(v) for v in strata_pools.values())
    for idx in range(max_len):
        for key in sorted(strata_pools):
            if idx < len(strata_pools[key]):
                train_norm.append(strata_pools[key][idx])
    train_norm = [train_norm[i] for i in rng.permutation(len(train_norm))]
    return train_norm, test_norm, test_abn


def _stream_extract_tar_url(url: str, wanted_ids: set[str], dst_dir: Path, suffix: str, tag: str) -> None:
    """Stream tar.gz directly off curl stdout in memory and write only missing wanted_ids."""
    missing = {pid for pid in wanted_ids if not (dst_dir / f"{pid}_{suffix}").exists()}
    if not missing:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"Streaming PanTS {tag}: extracting {len(missing)} needed files...", flush=True)
    proc = subprocess.Popen(["curl", "-sS", "-L", "--retry", "3", url], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    extracted = 0
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                parts = Path(m.name).parts
                pid = next((p for p in parts if p.startswith("PanTS_")), None)
                if pid not in missing:
                    continue
                if m.name.endswith("ct.nii.gz") or m.name.endswith("combined_labels.nii.gz"):
                    out = dst_dir / f"{pid}_{suffix}"
                    src_f = tf.extractfile(m)
                    if src_f is not None:
                        _atomic_write_bytes(out, src_f.read())
                        extracted += 1
                        missing.discard(pid)
                        if not missing:
                            break
    finally:
        proc.terminate()
        proc.wait()
    print(f"  finished PanTS {tag} (+{extracted} files, {len(missing)} remaining)", flush=True)


def download_pants(raw_dir: Path) -> None:
    """Download metadata.xlsx and stream-extract contrast-enhanced PanTS split (~800 train, ~267 test_norm, ~267 test_abn)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(raw_dir / "_tmp_dl", ignore_errors=True)
    meta_xlsx = raw_dir / "metadata.xlsx"
    if not meta_xlsx.exists():
        meta_tmp = raw_dir / f".metadata.xlsx.{os.getpid()}.tmp"
        try:
            subprocess.run(["curl", "-sS", "-L", "-o", str(meta_tmp), "https://huggingface.co/datasets/BodyMaps/PanTSMini/resolve/main/metadata.xlsx?download=true"], check=True)
            meta_tmp.replace(meta_xlsx)
        except BaseException:
            meta_tmp.unlink(missing_ok=True)
            raise

    train_norm, test_norm, test_abn = _plan_pants_split(_parse_pants_xlsx(meta_xlsx))
    wanted = {r["PanTS ID"] for r in train_norm + test_norm + test_abn}
    img_dir, lbl_dir = raw_dir / "images", raw_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    miss_img = {pid for pid in wanted if not (img_dir / f"{pid}_ct.nii.gz").exists()}
    miss_lbl = {pid for pid in wanted if not (lbl_dir / f"{pid}_label.nii.gz").exists()}
    if not miss_img and not miss_lbl:
        (raw_dir / ".download_v2.done").touch()
        return

    tasks: list[tuple[str, set[str], Path, str, str]] = []
    if miss_lbl:
        tasks.append(("https://www.cs.jhu.edu/~zongwei/dataset/PanTSMini_Label.tar.gz", wanted, lbl_dir, "label.nii.gz", "Labels"))

    shards = [("Te", "PanTSMini_ImageTe_00009001_00009901.tar.gz", {w for w in wanted if int(w.split("_")[1]) >= 9001})]
    for k in range(9):
        lo, hi = k * 1000 + 1, (k + 1) * 1000
        fname = f"PanTSMini_ImageTr_{lo:08d}_{hi:08d}.tar.gz"
        sub = {w for w in wanted if lo <= int(w.split("_")[1]) <= hi}
        shards.append((f"Tr{k}", fname, sub))

    for tag, fname, sub_ids in shards:
        need = {pid for pid in sub_ids if not (img_dir / f"{pid}_ct.nii.gz").exists()}
        if need:
            url = f"https://huggingface.co/datasets/BodyMaps/PanTSMini/resolve/main/{fname}?download=true"
            tasks.append((url, sub_ids, img_dir, "ct.nii.gz", tag))

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_stream_extract_tar_url, *t) for t in tasks]
        for fut in futs:
            fut.result()

    (raw_dir / ".download_v2.done").touch()


def _scan_pants_lesion(args: tuple[dict, str, str]) -> dict | None:
    r, im_p, lb_p = args
    if not (Path(im_p).exists() and Path(lb_p).exists()):
        return None
    lb = nib.load(lb_p)
    arr = np.asarray(lb.dataobj)
    n28 = int((arr == 28).sum())
    if r["tumor?"] == "1" and n28 == 0:
        return None
    if r["tumor?"] == "0" and n28 > 0:
        return None
    vox_ml = abs(float(np.linalg.det(lb.affine[:3, :3]))) / 1000.0
    return {**r, "im_path": im_p, "lb_path": lb_p, "lesion_ml": float(n28 * vox_ml)}


def _prep_pants_one(job: tuple[str, str, bool, str, str | None, tuple[int, int, int]]) -> tuple[bool, bool]:
    im_p, lb_p, is_pos, dst_img, dst_lbl, size = job
    im_c = nib.as_closest_canonical(nib.load(im_p))
    lb_c = nib.as_closest_canonical(nib.load(lb_p))
    hu = np.asarray(im_c.dataobj, dtype=np.float32)
    lb = np.asarray(lb_c.dataobj, dtype=np.int16)

    # Center strictly on tumor-free retroperitoneal pancreatic-bed landmarks (disjoint from 17..21 and 28)
    bed = np.isin(lb, PANTS_BED_PRIMARY)
    if int(bed.sum()) < 100:
        bed = np.isin(lb, PANTS_BED_FALLBACK)
    if int(bed.sum()) < 50:
        return False, False
    pts_bed = np.argwhere(bed) @ lb_c.affine[:3, :3].T + lb_c.affine[:3, 3]
    center_ras = 0.5 * (np.percentile(pts_bed, 5, axis=0) + np.percentile(pts_bed, 95, axis=0))

    body = _body_mask_ct(hu, thresh=-500.0)
    hu_box = resample_ras_box(hu, im_c.affine, center_ras, PANTS_BOX_MM, size, order=1, cval=-1000.0)
    body_box = resample_ras_box(body.astype(np.float32), im_c.affine, center_ras, PANTS_BOX_MM, size, order=1, cval=0.0) > 0.5
    body_box = ndimage.binary_fill_holes(body_box)
    aperture, _ = _ellipsoid_aperture(size)
    fg_mask = aperture & body_box
    if not fg_mask.any():
        fg_mask = aperture

    gt_box, fb = None, False
    if is_pos:
        tum = (lb == 28).astype(np.float32)
        p_gt = resample_ras_box(tum, lb_c.affine, center_ras, PANTS_BOX_MM, size, order=1, cval=0.0)
        gt_box, fb = _threshold_mask(p_gt)
        if not gt_box.any():
            return False, False

    x = _window_unit(hu_box, PANTS_WINDOW_HU[0], PANTS_WINDOW_HU[1], fg_mask)
    _atomic_save_npy(dst_img, x)
    if dst_lbl is not None:
        _atomic_save_npy(dst_lbl, (gt_box if gt_box is not None else np.zeros(size, dtype=bool)).astype(np.uint8))
    return True, fb


def prepare_pants(raw_dir: Path, dst_cache: Path, size: tuple[int, int, int] = (128, 128, 128), workers: int = 16) -> None:
    """Prepare site/phase-matched, tumor-blind-centered 3D PanTS CT cache in [-150, 250] HU window."""
    if not (raw_dir / ".download_v2.done").exists():
        download_pants(raw_dir)
    train_norm, test_norm, test_abn = _plan_pants_split(_parse_pants_xlsx(raw_dir / "metadata.xlsx"))
    img_dir, lbl_dir = raw_dir / "images", raw_dir / "labels"

    def to_scan_args(lst: list[dict]) -> list[tuple[dict, str, str]]:
        return [(r, str(img_dir / f"{r['PanTS ID']}_ct.nii.gz"), str(lbl_dir / f"{r['PanTS ID']}_label.nii.gz")) for r in lst]

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        tr_ok = [r for r in pool.map(_scan_pants_lesion, to_scan_args(train_norm), chunksize=8) if r is not None]
        tn_ok = [r for r in pool.map(_scan_pants_lesion, to_scan_args(test_norm), chunksize=8) if r is not None]
        ta_ok = [r for r in pool.map(_scan_pants_lesion, to_scan_args(test_abn), chunksize=8) if r is not None]

    cats = _tertile_labels(ta_ok, ("small_tumor", "medium_tumor", "large_tumor"))
    jobs, pos_jobs = [], []
    for idx, r in enumerate(tr_ok):
        dst = dst_cache / "train" / f"{idx:04d}_{r['PanTS ID']}.npy"
        if not dst.exists():
            jobs.append((r["im_path"], r["lb_path"], False, str(dst), None, size))
    for r in tn_ok:
        dst_i = dst_cache / "test/imgs/normal" / f"{r['PanTS ID']}.npy"
        dst_l = dst_cache / "test/labels/normal" / f"{r['PanTS ID']}.npy"
        if not (dst_i.exists() and dst_l.exists()):
            jobs.append((r["im_path"], r["lb_path"], False, str(dst_i), str(dst_l), size))
    for r, cat in zip(ta_ok, cats, strict=True):
        dst_i = dst_cache / f"test/imgs/abnormal/{cat}" / f"{r['PanTS ID']}.npy"
        dst_l = dst_cache / f"test/labels/abnormal/{cat}" / f"{r['PanTS ID']}.npy"
        pos_jobs.append((r["im_path"], r["lb_path"], True, str(dst_i), str(dst_l), size))

    dst_cache.mkdir(parents=True, exist_ok=True)
    print(f"Preparing PanTS into {dst_cache}: {len(tr_ok)} train, {len(tn_ok)} test_norm, {len(pos_jobs)} pos...", flush=True)
    fallbacks = 0
    kept_pos = []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for _, fb in pool.map(_prep_pants_one, jobs, chunksize=4):
            fallbacks += int(fb)
        for (r, cat), (ok, fb) in zip(zip(ta_ok, cats, strict=True), pool.map(_prep_pants_one, pos_jobs, chunksize=4), strict=True):
            fallbacks += int(fb)
            if ok:
                kept_pos.append((r, cat))

    # Scrub upstream PanTSMini cross-ID duplicate CT volumes (2x-pooled corr > 0.992),
    # prioritizing test_abn > test_norm > train_norm so 0 duplicates or train-test leaks remain.
    def _vec2x(p: Path) -> np.ndarray:
        a = np.load(p).astype(np.float32)
        s = a.shape[0]
        v = a.reshape(s // 2, 2, s // 2, 2, s // 2, 2).mean((1, 3, 5)).ravel()
        return (v - v.mean()) / max(float(v.std()), 1e-8)

    kept_vecs: list[np.ndarray] = []
    dedup_pos = []
    for r, cat in kept_pos:
        p_i = dst_cache / f"test/imgs/abnormal/{cat}" / f"{r['PanTS ID']}.npy"
        p_l = dst_cache / f"test/labels/abnormal/{cat}" / f"{r['PanTS ID']}.npy"
        if not p_i.exists():
            continue
        v = _vec2x(p_i)
        if kept_vecs and float((np.stack(kept_vecs) @ v).max() / len(v)) > 0.992:
            p_i.unlink(missing_ok=True)
            p_l.unlink(missing_ok=True)
            continue
        kept_vecs.append(v)
        dedup_pos.append((r, cat))
    kept_pos = dedup_pos

    dedup_tn = []
    for r in tn_ok:
        p_i = dst_cache / "test/imgs/normal" / f"{r['PanTS ID']}.npy"
        p_l = dst_cache / "test/labels/normal" / f"{r['PanTS ID']}.npy"
        if not p_i.exists():
            continue
        v = _vec2x(p_i)
        if kept_vecs and float((np.stack(kept_vecs) @ v).max() / len(v)) > 0.992:
            p_i.unlink(missing_ok=True)
            p_l.unlink(missing_ok=True)
            continue
        kept_vecs.append(v)
        dedup_tn.append(r)
    tn_ok = dedup_tn

    dedup_tr = []
    for idx, r in enumerate(tr_ok):
        p_i = dst_cache / "train" / f"{idx:04d}_{r['PanTS ID']}.npy"
        if not p_i.exists():
            continue
        v = _vec2x(p_i)
        if kept_vecs and float((np.stack(kept_vecs) @ v).max() / len(v)) > 0.992:
            p_i.unlink(missing_ok=True)
            continue
        kept_vecs.append(v)
        dedup_tr.append((p_i, r))
    for new_idx, (old_p, r) in enumerate(dedup_tr):
        new_p = dst_cache / "train" / f"{new_idx:04d}_{r['PanTS ID']}.npy"
        if old_p != new_p:
            old_p.rename(new_p)
    tr_ok = [r for _, r in dedup_tr]

    manifest = {
        "dataset": "pants",
        "size": list(size),
        "box_mm": list(PANTS_BOX_MM),
        "window_hu": list(PANTS_WINDOW_HU),
        "counts": {"train_all": len(tr_ok), "test_normal": len(tn_ok), "test_abnormal": len(kept_pos),
                   "subtypes": dict(Counter(c for _, c in kept_pos))},
        "splits": {
            "train_all": [{"patient_id": r["PanTS ID"], "center": f"{r['site']}|{r['phase']}"} for r in tr_ok],
            "test_normal": [{"patient_id": r["PanTS ID"], "center": f"{r['site']}|{r['phase']}"} for r in tn_ok],
            "test_abnormal": [{"patient_id": r["PanTS ID"], "center": f"{r['site']}|{r['phase']}", "cat": c}
                              for r, c in kept_pos],
        },
    }
    _atomic_write_text(dst_cache / "split_manifest.json", json.dumps(manifest, indent=2))
    print(f"PanTS complete (mask fallbacks: {fallbacks}): {manifest['counts']}", flush=True)


# ---------------------------------------------------------------------------
# 6. CT-RATE (CT-RATE-AD healthy + ReXGroundingCT v2 & MICCAI val abnormal)
#    3D Full-Thorax CT, [-1000, 400] HU, bony thoracic-cage centering
# ---------------------------------------------------------------------------


def _ctrate_hf_vol_rel(name: str) -> str:
    pre = "train" if name.startswith("train_") else "valid"
    parts = name.split("_")
    return f"dataset/{pre}_fixed/{parts[0]}_{parts[1]}/{parts[0]}_{parts[1]}_{parts[2]}/{name}"


def _ctrate_hf_ts_rel(name: str) -> str:
    pre = "train" if name.startswith("train_") else "valid"
    parts = name.split("_")
    return f"dataset/ts_seg/ts_total/{pre}_fixed/{parts[0]}_{parts[1]}/{parts[0]}_{parts[1]}_{parts[2]}/{name}"


def _ctrate_vol_path(v2_root: Path, name: str) -> Path:
    pre = "train" if name.startswith("train_") else "valid"
    parts = name.split("_")
    return v2_root / f"{pre}_fixed" / f"{parts[0]}_{parts[1]}" / f"{parts[0]}_{parts[1]}_{parts[2]}" / name


def _ctrate_ts_path(v2_root: Path, name: str) -> Path:
    pre = "train" if name.startswith("train_") else "valid"
    parts = name.split("_")
    return v2_root / "ts_seg" / "ts_total" / f"{pre}_fixed" / f"{parts[0]}_{parts[1]}" / f"{parts[0]}_{parts[1]}_{parts[2]}" / name


def _ctrate_coarse_cat(code: str) -> str:
    if code == "2d":
        return "nodule_mass"
    if code == "2c":
        return "ggo"
    if code == "2b":
        return "consolidation"
    if code == "2a":
        return "linear_fibrosis"
    if code == "2e":
        return "pleural"
    if code.startswith("1"):
        return "emphysema_airway"
    return "other"


def _ctrate_hf_token() -> str:
    return _hf_token(required=True, repo_desc="ibrahimhamamci/CT-RATE and rajpurkarlab/ReXGroundingCT") or ""


def _resolve_ctrate_v2_root(raw_dir: Path, v2_root: Path | None = CTRATE_V2_DEFAULT_RAW) -> Path:
    if (
        v2_root is not None
        and not _use_hf_source()
        and (v2_root / "metadata/train_metadata.csv").exists()
        and (v2_root / "train_fixed").exists()
    ):
        return v2_root
    return raw_dir / "ctrate_v2_repo/dataset"


def _has_full_ctrate_v2(v2_eff: Path) -> bool:
    if _use_hf_source() or not (v2_eff / "train_fixed").exists():
        return False
    return sum(1 for _, _ in zip(range(3000), (v2_eff / "train_fixed").iterdir(), strict=False)) == 3000


def _load_ctrate_manifest() -> dict:
    local = Path(__file__).resolve().parent / "manifests/ctrate_cases.json"
    if local.exists():
        return json.loads(local.read_text())
    res = importlib.resources.files("anomalib.benchmark3d").joinpath("manifests/ctrate_cases.json")
    return json.loads(res.read_text())


def _ensure_ctrate_ts(v2_root: Path, volume_names: list[str]) -> None:
    """Ensure TotalSegmentator ``ts_total`` masks exist locally, downloading from HF before local TotalSegmentator."""
    missing = [vn for vn in volume_names if not _ctrate_ts_path(v2_root, vn).exists()]
    if not missing:
        return
    tok = _hf_token(required=False)
    if tok and v2_root.name == "dataset":
        from huggingface_hub import hf_hub_download

        repo_root = v2_root.parent
        print(f"Downloading {len(missing)} CT-RATE TotalSegmentator ts_total masks from {HF_REPOS['ctrate']}...", flush=True)
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(
                    pool.map(
                        lambda vn: hf_hub_download(
                            repo_id=HF_REPOS["ctrate"],
                            repo_type="dataset",
                            filename=_ctrate_hf_ts_rel(vn),
                            local_dir=str(repo_root),
                            token=tok,
                        ),
                        missing,
                    )
                )
        except Exception as exc:
            print(f"Warning: HF ts_total fetch failed ({exc}); checking local TotalSegmentator fallback...", flush=True)
        missing = [vn for vn in volume_names if not _ctrate_ts_path(v2_root, vn).exists()]
        if not missing:
            return
    try:
        from totalsegmentator.python_api import totalsegmentator
    except ImportError as exc:
        msg = (
            f"Missing {len(missing)} TotalSegmentator masks under {v2_root / 'ts_seg/ts_total'}. "
            "Either set HF_TOKEN after accepting terms on https://huggingface.co/datasets/ibrahimhamamci/CT-RATE "
            "to download the official ts_total masks automatically, or install `TotalSegmentator`."
        )
        raise RuntimeError(msg) from exc

    print(f"Running TotalSegmentator locally for {len(missing)} CT-RATE volumes...", flush=True)
    for i, vn in enumerate(missing, 1):
        im_p = _ctrate_vol_path(v2_root, vn)
        ts_p = _ctrate_ts_path(v2_root, vn)
        ts_p.parent.mkdir(parents=True, exist_ok=True)
        totalsegmentator(input=str(im_p), output=str(ts_p), task="total", ml=True, quiet=True)
        if i % 50 == 0 or i == len(missing):
            print(f"  TotalSegmentator {i}/{len(missing)}", flush=True)


def _ctrate_parse_meta(row: dict) -> dict:
    def _f(key: str, default: float) -> float:
        try:
            v = float(row.get(key, ""))
            return v if np.isfinite(v) else default
        except Exception:
            return default

    try:
        xy_val = float(ast.literal_eval(row["XYSpacing"])[0])
    except Exception:
        xy_val = 0.68
    dz = _f("ZSpacing", 1.0)
    nsl = _f("NumberofSlices", 340.0)
    rows = _f("Rows", 512.0)
    age_s = str(row.get("PatientAge", "")).strip().rstrip("Y")
    age = float(age_s) if age_s.isdigit() else 35.0
    sex_m = 1.0 if str(row.get("PatientSex", "")).strip().upper() == "M" else 0.0
    ctdi = _f("CTDIvol", 6.8)
    model = str(row.get("ManufacturerModelName", "")).strip()
    kernel = str(row.get("ConvolutionKernel", "")).strip()
    manuf = str(row.get("Manufacturer", "")).strip()
    return {
        "zoom_z": dz,
        "zoom_xy": xy_val,
        "fov_xy": xy_val * rows,
        "z_len": dz * nsl,
        "age": age,
        "sex_m": sex_m,
        "ctdi_vol": ctdi,
        "manufacturer": manuf,
        "model": model,
        "kernel": kernel,
        "center": f"{model}|{kernel}",
    }


def _ctrate_load_tables(raw_dir: Path, v2_root: Path) -> tuple[dict, set[str], dict, dict]:
    meta: dict[str, dict] = {}
    for fn in ("train_metadata.csv", "validation_metadata.csv"):
        with open(v2_root / "metadata" / fn) as f:
            for r in csv.DictReader(f):
                meta[r["VolumeName"]] = r

    no_chest: set[str] = set()
    for fn in ("no_chest_train.txt", "no_chest_valid.txt"):
        p = v2_root / "metadata" / fn
        if p.exists():
            no_chest.update(ln.strip() for ln in p.read_text().splitlines() if ln.strip())

    lbl18: dict[str, dict[str, int]] = {}
    for fn in ("train_predicted_labels.csv", "valid_predicted_labels.csv"):
        with open(v2_root / "multi_abnormality_labels" / fn) as f:
            for r in csv.DictReader(f):
                lbl18[r["VolumeName"]] = {k: int(v) for k, v in r.items() if k != "VolumeName"}

    rex = {
        "v2": json.loads((raw_dir / "rex_dataset_v2.json").read_text())["train"],
        "mval": json.loads((raw_dir / "rex_MICCAI_challenge_dataset.json").read_text())["val"],
        "mtest": json.loads((raw_dir / "rex_MICCAI_challenge_dataset.json").read_text())["test"],
        "v1": json.loads((raw_dir / "rex_dataset_v1_corrected.json").read_text())["train"],
    }
    return meta, no_chest, lbl18, rex


def _ctrate_collect_candidates(raw_dir: Path, v2_root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Build strictly patient-disjoint, soft-kernel, pure-pulmonary CT-RATE candidate lists."""
    meta, no_chest, lbl18, rex = _ctrate_load_tables(raw_dir, v2_root)
    all_rex_pids = {
        "_".join(x["name"].split("_")[:2])
        for grp in (rex["v2"], rex["mval"], rex["mtest"], rex["v1"])
        for x in grp
    }
    study_to_vols: dict[str, list[str]] = defaultdict(list)
    for vn in sorted(meta):
        study_to_vols["_".join(vn.split("_")[:3])].append(vn)

    def _healthy_from_csv(csv_name: str, source_split: str) -> list[dict]:
        rows = [r["VolumeName"] for r in csv.DictReader(open(raw_dir / csv_name))]
        raw_vol_set = set(rows)
        seen_pids: set[str] = set()
        out: list[dict] = []
        # Check direct soft-kernel entries from the CSV first so we only swap to a study sibling when necessary
        ordered = [v for v in rows if v in meta and meta[v]["ConvolutionKernel"] in CTRATE_SOFT_KERNELS] + [
            v for v in rows if v in meta and meta[v]["ConvolutionKernel"] not in CTRATE_SOFT_KERNELS
        ]
        for vn in ordered:
            pid = "_".join(vn.split("_")[:2])
            if pid in all_rex_pids or pid in seen_pids:
                continue
            sid = "_".join(vn.split("_")[:3])
            cands = [vn] if meta[vn]["ConvolutionKernel"] in CTRATE_SOFT_KERNELS else [
                v for v in study_to_vols.get(sid, []) if meta[v]["ConvolutionKernel"] in CTRATE_SOFT_KERNELS
            ]
            chosen = None
            for v in cands:
                if (
                    v not in no_chest
                    and meta[v].get("PatientPosition") == "HFS"
                    and sum(lbl18.get(v, {}).values()) == 0
                    and _ctrate_vol_path(v2_root, v).exists()
                    and _ctrate_ts_path(v2_root, v).exists()
                ):
                    chosen = v
                    break
            if chosen is None:
                continue
            seen_pids.add(pid)
            pm = _ctrate_parse_meta(meta[chosen])
            out.append({
                **pm,
                "patient_id": pid,
                "volume_name": chosen,
                "ad_orig_volume": vn,
                "swapped_to_soft_sibling": chosen not in raw_vol_set,
                "source_split": source_split,
                "im_path": str(_ctrate_vol_path(v2_root, chosen)),
                "ts_path": str(_ctrate_ts_path(v2_root, chosen)),
            })
        return out

    train_cands = _healthy_from_csv("ad_train_healthy.csv", "CT-RATE-AD/train_healthy")
    tn_cands = _healthy_from_csv("ad_test_healthy.csv", "CT-RATE-AD/test_healthy")

    # Abnormal candidates: exclusively ReXGroundingCT v2 + MICCAI val (every visible instance segmented)
    # with zero extrapulmonary 18-label abnormalities and soft-tissue kernel.
    seen_abn: set[str] = set()
    ta_cands: list[dict] = []
    for src, grp in (("v2", rex["v2"]), ("mval", rex["mval"])):
        for x in grp:
            vn = x["name"]
            pid = "_".join(vn.split("_")[:2])
            if pid in seen_abn or vn not in meta or vn in no_chest:
                continue
            if meta[vn]["ConvolutionKernel"] not in CTRATE_SOFT_KERNELS or meta[vn].get("PatientPosition") != "HFS":
                continue
            cats = set(x.get("categories", {}).values())
            if not cats or any(c.startswith("11") for c in cats):
                continue
            if not all(lbl18.get(vn, {}).get(c, 0) == 0 for c in CTRATE_EXTRAPULM_18):
                continue
            if not (_ctrate_vol_path(v2_root, vn).exists() and _ctrate_ts_path(v2_root, vn).exists()):
                continue
            seen_abn.add(pid)
            pm = _ctrate_parse_meta(meta[vn])
            ta_cands.append({
                **pm,
                "patient_id": pid,
                "volume_name": vn,
                "source_split": f"ReXGroundingCT/{src}",
                "rex_source": src,
                "rex_findings": x["findings"],
                "rex_categories": x.get("categories", {}),
                "im_path": str(_ctrate_vol_path(v2_root, vn)),
                "ts_path": str(_ctrate_ts_path(v2_root, vn)),
                "seg_path": str(raw_dir / "segmentations" / vn),
            })

    return train_cands, tn_cands, ta_cands


def download_ctrate(raw_dir: Path, v2_root: Path | None = CTRATE_V2_DEFAULT_RAW) -> None:
    """Download CT-RATE-AD CSVs, ReXGroundingCT metadata/masks, and (when not local) selected CT-RATE v2 NIfTIs."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = raw_dir / "segmentations"
    seg_dir.mkdir(parents=True, exist_ok=True)

    ad_base = "https://raw.githubusercontent.com/franziskaweber/CT-RATE-AD/main/data/data_csv"
    for fn in ("train_healthy.csv", "valid_healthy.csv", "test_healthy.csv", "test_unhealthy.csv"):
        dst = raw_dir / f"ad_{fn}"
        if not dst.exists():
            _atomic_write_bytes(dst, urllib.request.urlopen(f"{ad_base}/{fn}", timeout=60).read())

    tok = None
    rex_base = "https://huggingface.co/datasets/rajpurkarlab/ReXGroundingCT/resolve/main"
    for fn in ("dataset_v2.json", "dataset_v1_corrected.json", "MICCAI_challenge_dataset.json"):
        dst = raw_dir / f"rex_{fn}"
        if not dst.exists():
            tok = tok or _ctrate_hf_token()
            req = urllib.request.Request(f"{rex_base}/{fn}", headers={"Authorization": f"Bearer {tok}"})
            try:
                _atomic_write_bytes(dst, urllib.request.urlopen(req, timeout=120).read())
            except Exception as exc:
                msg = (
                    f"Failed fetching {fn} from gated {HF_REPOS['ctrate_rex']}. "
                    f"Accept terms at https://huggingface.co/datasets/{HF_REPOS['ctrate_rex']} and verify HF_TOKEN."
                )
                raise RuntimeError(msg) from exc

    v2_eff = _resolve_ctrate_v2_root(raw_dir, v2_root)
    if _has_full_ctrate_v2(v2_eff):
        _, _, ta_cands = _ctrate_collect_candidates(raw_dir, v2_eff)
        missing_masks = [r["volume_name"] for r in ta_cands if not (seg_dir / r["volume_name"]).exists()]
        vol_names_to_dl: list[str] = []
        ts_names_to_dl: list[str] = []
    else:
        mf = _load_ctrate_manifest()
        abn_vns = [r["volume_name"] for r in mf["splits"]["test_abnormal"]]
        missing_masks = [vn for vn in abn_vns if not (seg_dir / vn).exists()]
        all_vns = [r["volume_name"] for sp in ("train_all", "test_normal", "test_abnormal") for r in mf["splits"][sp]]
        vol_names_to_dl = [vn for vn in all_vns if not _ctrate_vol_path(v2_eff, vn).exists()]
        ts_names_to_dl = [vn for vn in all_vns if not _ctrate_ts_path(v2_eff, vn).exists()]

    if missing_masks:
        tok = tok or _ctrate_hf_token()
        print(f"Downloading {len(missing_masks)} ReXGroundingCT masks to {seg_dir}...", flush=True)

        def _dl_one_mask(name: str) -> int:
            dst = seg_dir / name
            req = urllib.request.Request(f"{rex_base}/segmentations/{name}", headers={"Authorization": f"Bearer {tok}"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                _atomic_write_bytes(dst, resp.read())
            return dst.stat().st_size

        with ThreadPoolExecutor(max_workers=12) as pool:
            for i, _ in enumerate(pool.map(_dl_one_mask, missing_masks), 1):
                if i % 100 == 0 or i == len(missing_masks):
                    print(f"  downloaded {i}/{len(missing_masks)} masks", flush=True)

    if not _has_full_ctrate_v2(v2_eff):
        from huggingface_hub import hf_hub_download

        repo_root = v2_eff.parent
        repo_root.mkdir(parents=True, exist_ok=True)
        meta_need = [
            "dataset/metadata/train_metadata.csv",
            "dataset/metadata/validation_metadata.csv",
            "dataset/multi_abnormality_labels/train_predicted_labels.csv",
            "dataset/multi_abnormality_labels/valid_predicted_labels.csv",
        ]
        meta_missing = [f for f in meta_need if not (repo_root / f).exists()]
        if meta_missing or vol_names_to_dl or ts_names_to_dl:
            tok = tok or _ctrate_hf_token()
        for f in meta_missing:
            hf_hub_download(repo_id=HF_REPOS["ctrate"], repo_type="dataset", filename=f, local_dir=str(repo_root), token=tok)

        def _dl_ctrate_files(rel_paths: list[str], label: str) -> None:
            if not rel_paths:
                return
            print(f"Downloading {len(rel_paths)} selected {label} from {HF_REPOS['ctrate']}...", flush=True)
            try:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    futs = pool.map(
                        lambda rel: hf_hub_download(
                            repo_id=HF_REPOS["ctrate"],
                            repo_type="dataset",
                            filename=rel,
                            local_dir=str(repo_root),
                            token=tok,
                        ),
                        rel_paths,
                    )
                    for i, _ in enumerate(futs, 1):
                        if i % 100 == 0 or i == len(rel_paths):
                            print(f"  downloaded {i}/{len(rel_paths)} {label}", flush=True)
            except Exception as exc:
                msg = (
                    f"Failed downloading {label} from gated {HF_REPOS['ctrate']}. "
                    f"Ensure you accepted the terms at https://huggingface.co/datasets/{HF_REPOS['ctrate']}."
                )
                raise RuntimeError(msg) from exc

        _dl_ctrate_files([_ctrate_hf_vol_rel(vn) for vn in vol_names_to_dl], "CT-RATE volumes")
        _dl_ctrate_files([_ctrate_hf_ts_rel(vn) for vn in ts_names_to_dl], "CT-RATE ts_total masks")


def _ctrate_volume_covariates(x: np.ndarray) -> dict:
    """Strictly label-blind 128^3 shape, outer-shell, and normal-tissue texture covariates."""
    xf = x.astype(np.float32)
    fg = xf > 0
    s = xf.shape[0]
    coords = np.argwhere(fg)
    if len(coords) > 0:
        c_mean = (coords.mean(0) / float(s)).tolist()
        c_std = (coords.std(0) / float(s)).tolist()
    else:
        c_mean, c_std = [0.5, 0.5, 0.5], [0.2, 0.2, 0.2]
    z_prof = fg.reshape(s, s, 8, s // 8).mean((0, 1, 3)).tolist()
    y_prof = fg.reshape(s, 8, s // 8, s).mean((0, 2, 3)).tolist()
    shape_vec = [float(fg.mean()), *c_mean, *c_std, *z_prof, *y_prof]

    inner4 = ndimage.binary_erosion(fg, iterations=4)
    shell = fg & (~inner4)
    sh_v = xf[shell] if shell.any() else xf[fg]
    shell_vec = [
        float((xf >= 0.99).mean()),
        float(sh_v.mean()),
        float(sh_v.std()),
        float(np.percentile(sh_v, 25)),
        float(np.percentile(sh_v, 50)),
        float(np.percentile(sh_v, 90)),
    ]

    lap_xy = (
        xf[2:, 1:-1, 1:-1] + xf[:-2, 1:-1, 1:-1] + xf[1:-1, 2:, 1:-1] + xf[1:-1, :-2, 1:-1] - 4.0 * xf[1:-1, 1:-1, 1:-1]
    )
    lap_z = xf[1:-1, 1:-1, 2:] + xf[1:-1, 1:-1, :-2] - 2.0 * xf[1:-1, 1:-1, 1:-1]
    in_c = inner4[1:-1, 1:-1, 1:-1]
    xc = xf[1:-1, 1:-1, 1:-1]
    # Normal aerated lung [-920, -680] HU -> [0.076, 0.244]; normal soft tissue [0, 80] HU -> [0.720, 0.776]
    m_lung = in_c & (xc >= 0.076) & (xc <= 0.244)
    m_soft = in_c & (xc >= 0.720) & (xc <= 0.776)

    def _band_stats(msk: np.ndarray, def_med: float) -> list[float]:
        if int(msk.sum()) < 80:
            msk = in_c & (xc < 0.98)
        if int(msk.sum()) < 20:
            return [0.02, 0.02, def_med]
        lxy = lap_xy[msk]
        lz = lap_z[msk]
        return [
            float(np.median(np.abs(lxy - np.median(lxy)))),
            float(np.median(np.abs(lz - np.median(lz)))),
            float(np.median(xc[msk])),
        ]

    tex_vec = _band_stats(m_lung, 0.14) + _band_stats(m_soft, 0.75)
    return {"fg_est": float(fg.mean()), "shape_vec": shape_vec, "shell_vec": shell_vec, "tex_vec": tex_vec}


def _prep_ctrate_one(job: tuple) -> dict:
    """Resample one CT-RATE scan (and optional ReXGroundingCT 4D mask) into bony-cage-centered 128^3 box."""
    im_p, ts_p, seg_p, findings, categories, dst_img, dst_lbl, size, need_cov = job
    try:
        im = nib.load(im_p)
        im_c = nib.as_closest_canonical(im)
        hu = np.asarray(im_c.dataobj, dtype=np.float32)

        ts_c = nib.as_closest_canonical(nib.load(ts_p))
        ts_sub = np.asarray(ts_c.dataobj, dtype=np.uint8)[::2, ::2, ::2]
        aff2 = ts_c.affine.copy()
        aff2[:3, :3] *= 2.0
        cage = np.isin(ts_sub, CTRATE_CAGE_IDS)

        body = _body_mask_ct(hu, thresh=-500.0)
        if int(cage.sum()) >= 100:
            pts = np.argwhere(cage) @ aff2[:3, :3].T + aff2[:3, 3]
            center_ras = 0.5 * (np.percentile(pts, 2, axis=0) + np.percentile(pts, 98, axis=0))
        elif body.any():
            pts = np.argwhere(body[::2, ::2, ::2]) @ aff2[:3, :3].T + aff2[:3, 3]
            center_ras = 0.5 * (np.percentile(pts, 5, axis=0) + np.percentile(pts, 95, axis=0))
        else:
            return {"ok": False, "reason": "empty_body"}

        hu_box = resample_ras_box(hu, im_c.affine, center_ras, CTRATE_BOX_MM, size, order=1, cval=-1000.0)
        body_box = resample_ras_box(body.astype(np.float32), im_c.affine, center_ras, CTRATE_BOX_MM, size, order=1, cval=0.0) > 0.5
        body_box = ndimage.binary_fill_holes(body_box)
        if float(body_box.mean()) < 0.15:
            return {"ok": False, "reason": "small_body"}

        gt_box, fb, dom_cat, lesion_ml, clipped_vox = None, False, None, 0.0, 0
        if seg_p is not None:
            mm = nib.load(seg_p)
            if len(mm.shape) != 4 or tuple(mm.shape[1:]) != tuple(im.shape):
                return {"ok": False, "reason": "shape_mismatch"}
            f_keys = sorted(findings.keys(), key=lambda k: int(k))
            if len(f_keys) != mm.shape[0]:
                return {"ok": False, "reason": "n_findings_mismatch"}
            arr = np.asarray(mm.dataobj)
            per_cat_vox: Counter[str] = Counter()
            union = np.zeros(im.shape, dtype=bool)
            for fi, fk in enumerate(f_keys):
                b = arr[fi] > 0
                nv = int(b.sum())
                if nv > 0:
                    union |= b
                    per_cat_vox[_ctrate_coarse_cat(categories.get(fk, "other"))] += nv
            tot_vox = int(union.sum())
            if tot_vox == 0 or not per_cat_vox:
                return {"ok": False, "reason": "empty_mask"}
            dom_cat = per_cat_vox.most_common(1)[0][0]
            if dom_cat not in CTRATE_SUBTYPES:
                return {"ok": False, "reason": f"excluded_cat_{dom_cat}"}
            vox_ml = abs(float(np.linalg.det(im.affine[:3, :3]))) / 1000.0
            lesion_ml = float(tot_vox * vox_ml)
            if lesion_ml < 0.03:
                return {"ok": False, "reason": "too_small"}

            # ReXGroundingCT masks store identity affine in the raw CT-RATE voxel grid: attach im.affine first!
            u_c = nib.as_closest_canonical(nib.Nifti1Image(union.astype(np.float32), im.affine))
            p_gt = resample_ras_box(np.asarray(u_c.dataobj, dtype=np.float32), u_c.affine, center_ras, CTRATE_BOX_MM, size, order=1, cval=0.0)
            gt_box, fb = _threshold_mask(p_gt)
            eval_head = ndimage.binary_fill_holes(ndimage.binary_dilation(body_box, iterations=max(1, round(2 * size[0] / 128))))
            clipped_vox = int((gt_box & ~eval_head).sum())
            if clipped_vox > 0:
                gt_box = gt_box & eval_head
            if not gt_box.any():
                return {"ok": False, "reason": "mask_outside_box"}

        x = _window_unit(hu_box, CTRATE_WINDOW_HU[0], CTRATE_WINDOW_HU[1], body_box)
        _atomic_save_npy(dst_img, x)
        if dst_lbl is not None:
            _atomic_save_npy(dst_lbl, (gt_box if gt_box is not None else np.zeros(size, dtype=bool)).astype(np.uint8))

        out = {
            "ok": True,
            "fb": fb,
            "dom_cat": dom_cat,
            "lesion_ml": lesion_ml,
            "gt_vox_128": int(gt_box.sum()) if gt_box is not None else 0,
            "clipped_vox": clipped_vox,
        }
        if need_cov:
            out.update(_ctrate_volume_covariates(x))
        return out
    except Exception as exc:
        return {"ok": False, "reason": f"exc:{exc}"}


def _prepare_ctrate_from_manifest(
    raw_dir: Path,
    v2_eff: Path,
    dst_cache: Path,
    size: tuple[int, int, int],
    workers: int,
) -> None:
    """Prepare CT-RATE directly from the committed matched manifest + downloaded HF volumes."""
    mf = _load_ctrate_manifest()
    rex_v2 = json.loads((raw_dir / "rex_dataset_v2.json").read_text())["train"]
    rex_mval = json.loads((raw_dir / "rex_MICCAI_challenge_dataset.json").read_text())["val"]
    rex_by_vn = {x["name"]: x for x in rex_v2 + rex_mval}

    all_vns = [r["volume_name"] for sp in ("train_all", "test_normal", "test_abnormal") for r in mf["splits"][sp]]
    _ensure_ctrate_ts(v2_eff, all_vns)

    seg_dir = raw_dir / "segmentations"
    jobs: list[tuple[str, dict, tuple]] = []
    for idx, r in enumerate(mf["splits"]["train_all"]):
        vn = r["volume_name"]
        stem = vn.removesuffix(".nii.gz")
        dst = dst_cache / "train" / f"{idx:04d}_{stem}.npy"
        if not dst.exists():
            jobs.append(("train_all", r, (str(_ctrate_vol_path(v2_eff, vn)), str(_ctrate_ts_path(v2_eff, vn)), None, None, None, str(dst), None, size, False)))
    for r in mf["splits"]["test_normal"]:
        vn = r["volume_name"]
        stem = vn.removesuffix(".nii.gz")
        dst_i = dst_cache / "test/imgs/normal" / f"{stem}.npy"
        dst_l = dst_cache / "test/labels/normal" / f"{stem}.npy"
        if not (dst_i.exists() and dst_l.exists()):
            jobs.append(("test_normal", r, (str(_ctrate_vol_path(v2_eff, vn)), str(_ctrate_ts_path(v2_eff, vn)), None, None, None, str(dst_i), str(dst_l), size, False)))
    for r in mf["splits"]["test_abnormal"]:
        vn = r["volume_name"]
        stem = vn.removesuffix(".nii.gz")
        rx = rex_by_vn[vn]
        dst_i = dst_cache / f"test/imgs/abnormal/{r['cat']}" / f"{stem}.npy"
        dst_l = dst_cache / f"test/labels/abnormal/{r['cat']}" / f"{stem}.npy"
        if not (dst_i.exists() and dst_l.exists()):
            jobs.append(("test_abnormal", r, (str(_ctrate_vol_path(v2_eff, vn)), str(_ctrate_ts_path(v2_eff, vn)), str(seg_dir / vn), rx["findings"], rx.get("categories", {}), str(dst_i), str(dst_l), size, False)))

    dst_cache.mkdir(parents=True, exist_ok=True)
    print(f"Preparing CT-RATE from manifest into {dst_cache} at {size}: {len(jobs)} volumes...", flush=True)
    ctx = mp.get_context("fork")
    if jobs:
        with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
            for (_, r, _), res in zip(jobs, pool.map(_prep_ctrate_one, [j[2] for j in jobs], chunksize=4), strict=True):
                if not res["ok"]:
                    msg = f"Failed preparing CT-RATE case {r['volume_name']}: {res['reason']}"
                    raise RuntimeError(msg)

    out_splits = {
        "train_all": list(mf["splits"]["train_all"]),
        "test_normal": list(mf["splits"]["test_normal"]),
        "test_abnormal": [
            {**r, "findings": rex_by_vn[r["volume_name"]]["findings"]}
            for r in mf["splits"]["test_abnormal"]
        ],
    }
    manifest = {**mf, "size": list(size), "splits": out_splits}
    _atomic_write_text(dst_cache / "split_manifest.json", json.dumps(manifest, indent=2))
    print(f"CT-RATE manifest prep complete: {manifest['counts']}", flush=True)


def prepare_ctrate(
    raw_dir: Path,
    dst_cache: Path,
    size: tuple[int, int, int] = (128, 128, 128),
    workers: int = 16,
    v2_root: Path | None = CTRATE_V2_DEFAULT_RAW,
) -> None:
    """Prepare scanner/kernel-stratified, bony-cage-centered 3D CT-RATE-AD + ReXGroundingCT cache."""
    download_ctrate(raw_dir, v2_root)
    v2_eff = _resolve_ctrate_v2_root(raw_dir, v2_root)
    if not _has_full_ctrate_v2(v2_eff):
        _prepare_ctrate_from_manifest(raw_dir, v2_eff, dst_cache, size, workers)
        return
    train_cands, tn_cands, ta_cands = _ctrate_collect_candidates(raw_dir, v2_eff)

    stage_tn_i, stage_tn_l = dst_cache / "_stage_tn_img", dst_cache / "_stage_tn_lbl"
    stage_ta_i, stage_ta_l = dst_cache / "_stage_ta_img", dst_cache / "_stage_ta_lbl"
    dst_cache.mkdir(parents=True, exist_ok=True)

    tn_jobs = [
        (r["im_path"], r["ts_path"], None, None, None, str(stage_tn_i / f"{r['volume_name']}.npy"),
         str(stage_tn_l / f"{r['volume_name']}.npy"), size, True)
        for r in tn_cands
    ]
    ta_jobs = [
        (r["im_path"], r["ts_path"], r["seg_path"], r["rex_findings"], r["rex_categories"],
         str(stage_ta_i / f"{r['volume_name']}.npy"), str(stage_ta_l / f"{r['volume_name']}.npy"), size, True)
        for r in ta_cands
    ]

    print(f"Preparing CT-RATE test candidates: {len(tn_jobs)} healthy, {len(ta_jobs)} ReX abnormal...", flush=True)
    ctx = mp.get_context("fork")
    tn_ok, ta_ok = [], []
    fallbacks, clipped_cases = 0, 0
    drop_reasons: Counter[str] = Counter()
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for r, res in zip(tn_cands, pool.map(_prep_ctrate_one, tn_jobs, chunksize=4), strict=True):
            if res["ok"]:
                tn_ok.append({**r, **res})
            else:
                drop_reasons[f"tn:{res['reason']}"] += 1
        for r, res in zip(ta_cands, pool.map(_prep_ctrate_one, ta_jobs, chunksize=4), strict=True):
            if res["ok"]:
                fallbacks += int(res["fb"])
                clipped_cases += int(res["clipped_vox"] > 0)
                ta_ok.append({**r, **res})
            else:
                drop_reasons[f"ta:{res['reason']}"] += 1

    print(f"  staged test candidates: tn={len(tn_ok)}, ta={len(ta_ok)} (clipped={clipped_cases}, drops={dict(drop_reasons)})", flush=True)

    # Balanced label-blind covariate blocks for within-(scanner model, kernel) 1:1 Hungarian matching
    for r in tn_ok + ta_ok:
        r["hdr_vec"] = [r["zoom_z"], r["zoom_xy"], r["age"], r["sex_m"], r["ctdi_vol"]]

    def _block_z(recs: list[dict], ref_recs: list[dict]) -> np.ndarray:
        blocks = []
        for key, blk_w in (("hdr_vec", 1.5), ("shape_vec", 2.5), ("shell_vec", 2.0), ("tex_vec", 2.0)):
            x = np.array([r[key] for r in recs], dtype=np.float64)
            xr = np.array([r[key] for r in ref_recs], dtype=np.float64)
            med = np.median(xr, axis=0)
            iqr = np.percentile(xr, 75, axis=0) - np.percentile(xr, 25, axis=0)
            sd = np.std(xr, axis=0)
            sc = np.maximum(np.where(iqr > 1e-5, iqr / 1.349, sd), 1e-4)
            blocks.append(((x - med) / sc) * np.sqrt(blk_w / x.shape[1]))
        return np.hstack(blocks)

    z_ref_all = tn_ok + ta_ok
    z_tn_all = _block_z(tn_ok, z_ref_all)
    z_ta_all = _block_z(ta_ok, z_ref_all)
    for r, zv in zip(tn_ok, z_tn_all, strict=True):
        r["_z"] = zv
    for r, zv in zip(ta_ok, z_ta_all, strict=True):
        r["_z"] = zv

    tr_by_c: dict[str, list[dict]] = defaultdict(list)
    tn_by_c: dict[str, list[dict]] = defaultdict(list)
    ta_by_c: dict[str, list[dict]] = defaultdict(list)
    for r in train_cands:
        tr_by_c[r["center"]].append(r)
    for r in tn_ok:
        tn_by_c[r["center"]].append(r)
    for r in ta_ok:
        ta_by_c[r["center"]].append(r)

    # Match strictly within each (model|kernel) stratum; reserve rare pleural cases first so all 6 subtypes stay populated
    matched_pairs: list[tuple[dict, dict, float]] = []
    for c in sorted(set(tn_by_c) & set(ta_by_c) & set(tr_by_c)):
        tn_c = list(tn_by_c[c])
        ta_c = list(ta_by_c[c])
        n_cap = min(len(tn_c), len(ta_c), len(tr_by_c[c]) // 3)
        if n_cap < 1:
            continue
        D = np.sqrt(((np.stack([r["_z"] for r in tn_c])[:, None, :] - np.stack([r["_z"] for r in ta_c])[None, :, :]) ** 2).sum(axis=2))

        used_tn, used_ta = set(), set()
        # First match rare pleural cases inside this exact stratum to their closest normal twin
        pl_idx = [j for j, r in enumerate(ta_c) if r["dom_cat"] == "pleural"]
        if pl_idx:
            ri, ci = linear_sum_assignment(D[:, pl_idx].T)
            for a_loc, t_loc in zip(ri, ci, strict=True):
                j = pl_idx[int(a_loc)]
                i = int(t_loc)
                matched_pairs.append((tn_c[i], ta_c[j], float(D[i, j])))
                used_tn.add(i)
                used_ta.add(j)

        rem_tn = [i for i in range(len(tn_c)) if i not in used_tn]
        rem_ta = [j for j in range(len(ta_c)) if j not in used_ta]
        if rem_tn and rem_ta:
            subD = D[np.ix_(rem_tn, rem_ta)]
            ri, ci = linear_sum_assignment(subD)
            c_pairs = [(tn_c[rem_tn[int(r_i)]], ta_c[rem_ta[int(c_i)]], float(subD[int(r_i), int(c_i)]))
                       for r_i, c_i in zip(ri, ci, strict=True)]
            # Respect 3:1 train-support cap for this stratum by keeping closest pairs
            rem_cap = max(0, n_cap - len(used_tn))
            c_pairs.sort(key=lambda t: t[2])
            matched_pairs.extend(c_pairs[:rem_cap])

    # Gentle caliper trim (keep best 88% matched pairs globally, while protecting rare pleural cases)
    caliper = float(np.quantile([d for _, _, d in matched_pairs], 0.88))
    kept_pairs = [(tn, ta, d) for tn, ta, d in matched_pairs if d <= caliper or ta["dom_cat"] == "pleural"]
    # Re-verify every stratum still has >= 3x train support
    by_c_kept: dict[str, list[tuple[dict, dict, float]]] = defaultdict(list)
    for pair in kept_pairs:
        by_c_kept[pair[0]["center"]].append(pair)
    final_pairs: list[tuple[dict, dict, float]] = []
    for c, plist in sorted(by_c_kept.items()):
        cap = len(tr_by_c[c]) // 3
        plist.sort(key=lambda t: (0 if t[1]["dom_cat"] == "pleural" else 1, t[2]))
        final_pairs.extend(plist[:cap])

    test_norm = [p[0] for p in final_pairs]
    test_abn = [p[1] for p in final_pairs]

    # Match k=3 healthy train scans per kept test_normal strictly within each (model|kernel) stratum
    meta_keys = ("zoom_z", "zoom_xy", "fov_xy", "z_len", "ctdi_vol", "age", "sex_m")
    all_m = np.array([[float(r[k]) for k in meta_keys] for r in test_norm], dtype=np.float64)
    m_med = np.median(all_m, axis=0)
    m_iqr = np.percentile(all_m, 75, axis=0) - np.percentile(all_m, 25, axis=0)
    m_sc = np.maximum(np.where(m_iqr > 1e-5, m_iqr / 1.349, np.std(all_m, axis=0)), 1e-4)

    train_sel: list[dict] = []
    for c, plist in sorted(by_c_kept.items()):
        tn_c = [p[0] for p in plist[: len(tr_by_c[c]) // 3]]
        tr_c = tr_by_c[c]
        z_tn_m = (np.array([[float(r[k]) for k in meta_keys] for r in tn_c]) - m_med) / m_sc
        z_tr_m = (np.array([[float(r[k]) for k in meta_keys] for r in tr_c]) - m_med) / m_sc
        Dm = np.sqrt(((z_tn_m[:, None, :] - z_tr_m[None, :, :]) ** 2).sum(axis=2))
        work = Dm.copy()
        for _ in range(3):
            ri, ci = linear_sum_assignment(work)
            for j in ci:
                train_sel.append(tr_c[int(j)])
            work[:, ci] = 1e9

    rng = np.random.default_rng(0)
    train_sel = [train_sel[i] for i in rng.permutation(len(train_sel))]

    # Prepare chosen train scans ONCE in parallel
    tr_jobs = []
    for idx, r in enumerate(train_sel):
        dst = dst_cache / "train" / f"{idx:04d}_{r['volume_name'].removesuffix('.nii.gz')}.npy"
        tr_jobs.append((r["im_path"], r["ts_path"], None, None, None, str(dst), None, size, False))
    print(f"Preparing CT-RATE train: {len(tr_jobs)} matched healthy volumes...", flush=True)
    tr_ok = []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for idx, (r, res) in enumerate(zip(train_sel, pool.map(_prep_ctrate_one, tr_jobs, chunksize=4), strict=True)):
            if res["ok"]:
                tr_ok.append((idx, r))

    # Move matched test_normal and test_abnormal into final cache folders and delete staging dirs
    for r in test_norm:
        stem = r["volume_name"].removesuffix(".nii.gz")
        dst_i = dst_cache / "test/imgs/normal" / f"{stem}.npy"
        dst_l = dst_cache / "test/labels/normal" / f"{stem}.npy"
        dst_i.parent.mkdir(parents=True, exist_ok=True)
        dst_l.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage_tn_i / f"{r['volume_name']}.npy"), str(dst_i))
        shutil.move(str(stage_tn_l / f"{r['volume_name']}.npy"), str(dst_l))
    for r in test_abn:
        stem = r["volume_name"].removesuffix(".nii.gz")
        cat = r["dom_cat"]
        dst_i = dst_cache / f"test/imgs/abnormal/{cat}" / f"{stem}.npy"
        dst_l = dst_cache / f"test/labels/abnormal/{cat}" / f"{stem}.npy"
        dst_i.parent.mkdir(parents=True, exist_ok=True)
        dst_l.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage_ta_i / f"{r['volume_name']}.npy"), str(dst_i))
        shutil.move(str(stage_ta_l / f"{r['volume_name']}.npy"), str(dst_l))
    for sd in (stage_tn_i, stage_tn_l, stage_ta_i, stage_ta_l):
        shutil.rmtree(sd, ignore_errors=True)

    # Scrub any cross-ID near-duplicate CT volumes (2x-pooled corr > 0.992), prioritizing test_abn > test_norm > train
    def _vec2x(p: Path) -> np.ndarray:
        a = np.load(p).astype(np.float32)
        s = a.shape[0]
        v = a.reshape(s // 2, 2, s // 2, 2, s // 2, 2).mean((1, 3, 5)).ravel()
        return (v - v.mean()) / max(float(v.std()), 1e-8)

    n_max_vecs = len(test_abn) + len(test_norm) + len(tr_ok)
    vec_dim = (size[0] // 2) * (size[1] // 2) * (size[2] // 2)
    kept_mat = np.empty((n_max_vecs, vec_dim), dtype=np.float32)
    n_kept = 0

    def _is_dup(v: np.ndarray) -> bool:
        nonlocal n_kept
        if n_kept > 0 and float((kept_mat[:n_kept] @ v).max() / len(v)) > 0.992:
            return True
        kept_mat[n_kept] = v
        n_kept += 1
        return False

    dedup_abn = []
    for r in test_abn:
        stem = r["volume_name"].removesuffix(".nii.gz")
        p_i = dst_cache / f"test/imgs/abnormal/{r['dom_cat']}" / f"{stem}.npy"
        p_l = dst_cache / f"test/labels/abnormal/{r['dom_cat']}" / f"{stem}.npy"
        if _is_dup(_vec2x(p_i)):
            p_i.unlink(missing_ok=True)
            p_l.unlink(missing_ok=True)
            continue
        dedup_abn.append(r)
    test_abn = dedup_abn

    dedup_tn = []
    for r in test_norm:
        stem = r["volume_name"].removesuffix(".nii.gz")
        p_i = dst_cache / "test/imgs/normal" / f"{stem}.npy"
        p_l = dst_cache / "test/labels/normal" / f"{stem}.npy"
        if _is_dup(_vec2x(p_i)):
            p_i.unlink(missing_ok=True)
            p_l.unlink(missing_ok=True)
            continue
        dedup_tn.append(r)
    test_norm = dedup_tn

    dedup_tr = []
    for orig_idx, r in tr_ok:
        stem = r["volume_name"].removesuffix(".nii.gz")
        p_i = dst_cache / "train" / f"{orig_idx:04d}_{stem}.npy"
        if not p_i.exists():
            continue
        if _is_dup(_vec2x(p_i)):
            p_i.unlink(missing_ok=True)
            continue
        dedup_tr.append((p_i, r))
    for new_idx, (old_p, r) in enumerate(dedup_tr):
        stem = r["volume_name"].removesuffix(".nii.gz")
        new_p = dst_cache / "train" / f"{new_idx:04d}_{stem}.npy"
        if old_p != new_p:
            old_p.rename(new_p)
    train_final = [r for _, r in dedup_tr]

    manifest = {
        "dataset": "ctrate",
        "source": "CT-RATE v2 + franziskaweber/CT-RATE-AD (healthy) + rajpurkarlab/ReXGroundingCT v2 & MICCAI val (abnormal)",
        "size": list(size),
        "box_mm": list(CTRATE_BOX_MM),
        "window_hu": list(CTRATE_WINDOW_HU),
        "counts": {
            "train_all": len(train_final),
            "test_normal": len(test_norm),
            "test_abnormal": len(test_abn),
            "subtypes": dict(Counter(r["dom_cat"] for r in test_abn)),
            "centers_test_normal": dict(Counter(r["center"] for r in test_norm)),
            "centers_test_abnormal": dict(Counter(r["center"] for r in test_abn)),
        },
        "splits": {
            "train_all": [
                {
                    "patient_id": r["patient_id"],
                    "volume_name": r["volume_name"],
                    "ad_orig_volume": r["ad_orig_volume"],
                    "swapped_to_soft_sibling": r["swapped_to_soft_sibling"],
                    "source_split": r["source_split"],
                    "center": r["center"],
                    "zoom_z": r["zoom_z"],
                    "zoom_xy": r["zoom_xy"],
                    "age": r["age"],
                    "sex_m": r["sex_m"],
                }
                for r in train_final
            ],
            "test_normal": [
                {
                    "patient_id": r["patient_id"],
                    "volume_name": r["volume_name"],
                    "ad_orig_volume": r["ad_orig_volume"],
                    "swapped_to_soft_sibling": r["swapped_to_soft_sibling"],
                    "source_split": r["source_split"],
                    "center": r["center"],
                    "zoom_z": r["zoom_z"],
                    "zoom_xy": r["zoom_xy"],
                    "age": r["age"],
                    "sex_m": r["sex_m"],
                }
                for r in test_norm
            ],
            "test_abnormal": [
                {
                    "patient_id": r["patient_id"],
                    "volume_name": r["volume_name"],
                    "source_split": r["source_split"],
                    "center": r["center"],
                    "cat": r["dom_cat"],
                    "rex_categories": sorted(set(r["rex_categories"].values())),
                    "lesion_ml": round(r["lesion_ml"], 4),
                    "gt_vox_128": r["gt_vox_128"],
                    "n_findings": len(r["rex_findings"]),
                    "findings": r["rex_findings"],
                    "zoom_z": r["zoom_z"],
                    "zoom_xy": r["zoom_xy"],
                    "age": r["age"],
                    "sex_m": r["sex_m"],
                }
                for r in test_abn
            ],
        },
    }
    _atomic_write_text(dst_cache / "split_manifest.json", json.dumps(manifest, indent=2))
    print(f"CT-RATE complete (mask fallbacks: {fallbacks}, clipped: {clipped_cases}): {manifest['counts']}", flush=True)


def _bake_smooth_one(job: tuple[str, float]) -> None:
    path_str, sigma = job
    arr = np.load(path_str).astype(np.float32)
    if arr.ndim == 4:
        sm = np.stack([ndimage.gaussian_filter(arr[c], sigma) for c in range(arr.shape[0])], axis=0)
    else:
        sm = ndimage.gaussian_filter(arr, sigma)
    _atomic_save_npy(path_str, sm.astype(np.float16))


def prepare_dataset(
    dataset: str,
    raw_root: Path,
    dst_cache: Path,
    size: tuple[int, int, int],
    workers: int,
    overwrite: bool = False,
    smooth: float | None = None,
    train_smooth: float | None = None,
) -> None:
    if overwrite and dst_cache.exists():
        shutil.rmtree(dst_cache)
    (dst_cache / ".prepare.done").unlink(missing_ok=True)
    if dataset == "mood_brain":
        download_mood_brain(raw_root)
        _prepare_mood_brain_cache(raw_root, dst_cache, size, workers)
    elif dataset == "mood_abdom":
        prepare_mood_abdom(raw_root, dst_cache, size, workers)
    elif dataset == "bhsd":
        prepare_bhsd(raw_root / "2024_MBH_SEG", dst_cache, size, workers)
    elif dataset == "autopet":
        prepare_autopet(raw_root / "Dataset221_AutoPETII_2023", dst_cache, size, workers)
    elif dataset == "lidc":
        prepare_lidc(raw_root / "Dataset237_LIDC", dst_cache, size, workers)
    elif dataset in ("picai", "picai_v3"):
        prepare_picai(raw_root / "picai", dst_cache, size, workers)
    elif dataset == "pants":
        prepare_pants(raw_root / "pants", dst_cache, size, workers)
    elif dataset == "ctrate":
        prepare_ctrate(raw_root / "ctrate_rex", dst_cache, size, workers)
    else:
        msg = f"Unsupported dataset: {dataset}"
        raise ValueError(msg)

    smooth_jobs: list[tuple[str, float]] = []
    if train_smooth or smooth:
        tr_sig = float(train_smooth or smooth)
        smooth_jobs.extend((str(p), tr_sig) for p in sorted((dst_cache / "train").glob("*.npy")))
    if smooth:
        te_sig = float(smooth)
        smooth_jobs.extend((str(p), te_sig) for p in sorted((dst_cache / "test/imgs").rglob("*.npy")))
    if smooth_jobs:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
            list(pool.map(_bake_smooth_one, smooth_jobs, chunksize=4))
    _atomic_write_text(dst_cache / ".prepare.done", json.dumps({"dataset": dataset, "size": list(size)}))


def _prep_mood_brain_one(job: tuple[str, str, bool, tuple[int, int, int]]) -> None:
    src, dst, is_mask, size = job
    a = np.asarray(nib.load(src).dataobj, dtype=np.float32)
    if tuple(a.shape) != size:
        factors = [sz / s for s, sz in zip(a.shape, size, strict=True)]
        a = ndimage.zoom(a, zoom=factors, order=1, mode="nearest")
    out = (a > 0.5).astype(np.uint8) if is_mask else _zero_background_np(a).astype(np.float16)
    _atomic_save_npy(dst, out)


def _prepare_mood_brain_cache(raw_root: Path, dst_cache: Path, size: tuple[int, int, int], workers: int) -> None:
    jobs = [
        (str(p), str(dst_cache / "train" / p.name.replace(".nii.gz", ".npy")), False, size)
        for p in sorted((raw_root / "mood_brain_train").glob("*.nii.gz"))
    ]
    for kind in ("imgs", "labels"):
        for p in sorted((raw_root / "mood_brain_test" / kind).rglob("*.nii.gz")):
            rel = p.relative_to(raw_root / "mood_brain_test").with_suffix("").with_suffix(".npy")
            jobs.append((str(p), str(dst_cache / "test" / rel), kind == "labels", size))
    jobs = [j for j in jobs if not Path(j[1]).exists()]
    if jobs:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            list(pool.map(_prep_mood_brain_one, jobs, chunksize=4))


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1]
    if cmd == "download":
        ds, raw_p = sys.argv[2], Path(sys.argv[3])
        if ds == "mood_brain":
            download_mood_brain(raw_p)
        elif ds == "mood_abdom":
            download_mood_abdom(raw_p)
        elif ds == "bhsd":
            download_bhsd(raw_p)
        elif ds == "lidc":
            _download_hf_cropped("lidc", raw_p)
        elif ds == "autopet":
            _download_hf_cropped("autopet", raw_p)
        elif ds in ("picai", "picai_v3"):
            if os.environ.get("MOOD3D_SOURCE", "").strip().lower() == "raw":
                download_picai(raw_p)
            else:
                _download_hf_cropped("picai", raw_p)
        elif ds == "pants":
            download_pants(raw_p)
        elif ds == "ctrate":
            download_ctrate(raw_p)
        else:
            raise ValueError(f"Nothing to download for {ds}")
    elif cmd == "clean_smoke_out":
        ds, out_p = sys.argv[2], Path(sys.argv[3])
        shutil.rmtree(out_p / ds, ignore_errors=True)
