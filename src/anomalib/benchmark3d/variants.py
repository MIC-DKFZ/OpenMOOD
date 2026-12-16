#!/usr/bin/env python3
"""Input variants of three clinical 128^3 caches: the same cases, file names, splits and (except pants_crop) labels as
the original cache; only the input image changes.

  picai_adc   ADC map instead of T2w, fixed window 0-3000 (1e-6 mm^2/s), same gland-centred box
  picai_hbv   high-b-value DWI instead of T2w, per-volume 0.5-99.5 percentile window (as T2w), same box
              (both: voxels outside the DWI field of view are background, like outside the aperture)
  autopet_pet PET (SUV) instead of CT, fixed window 0-10 SUV, same CT-derived centre, box and body mask
  pants_crop  the same CT and window in a 220x140x150 mm box (was 340x230x210) around the same tumour-blind bed centre
              shifted by the training normals' mean pancreas offset (-30.6, -3.2, +5.1) mm; body mask without the
              ellipsoid aperture (the box was chosen on training pancreas coverage, see pants_box.py)

Checks per file: picai/autopet regenerate the original image and label with the original code and require them to
equal the cached ones (this also identifies the autoPET study of each patient); pants_crop requires a non-empty
tumour label for every abnormal case. Usage: prepare_variants.py VARIANT SRC_CACHE DST_CACHE RAW_ROOT [WORKERS]
"""
import json
import multiprocessing as mp
import shutil
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from anomalib.benchmark3d import prepare as P  # noqa: E402
from anomalib.benchmark3d.resolution import format_resolution_tag, parse_resolution  # noqa: E402

VARIANT, SRC, DST, RAW = "", Path("."), Path("."), Path(".")
WORKERS = 16
S = (128, 128, 128)
ADC_WINDOW, SUV_WINDOW = (0.0, 3000.0), (0.0, 10.0)
CROP_BOX_MM, CROP_OFFSET_MM = (220.0, 140.0, 150.0), np.array([-30.6, -3.2, 5.1])
AUTOPET_RAW: Path | None = P.AUTOPET_DEFAULT_RAW
_HF_MF_CACHE: dict[str, dict] = {}


def _get_hf_manifest(dataset: str) -> tuple[Path, dict[str, dict]]:
    hf_dir = RAW / f"hf_{dataset}"
    cache_key = f"{dataset}::{hf_dir}"
    if cache_key not in _HF_MF_CACHE:
        mf = json.loads((hf_dir / "split_manifest.json").read_text())
        by_id: dict[str, dict] = {}
        for sp in ("train_all", "test_normal", "test_abnormal"):
            for rec in mf["splits"][sp]:
                by_id[str(rec["id"])] = rec
        _HF_MF_CACHE[cache_key] = {"dir": hf_dir, "by_id": by_id}
    return _HF_MF_CACHE[cache_key]["dir"], _HF_MF_CACHE[cache_key]["by_id"]


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a, b)


def _find_by_sid(root_dir: Path, split: str, sub: str, f: str) -> Path | None:
    exact = root_dir / sub / f
    if exact.exists():
        return exact
    if split == "train" and "_" in f:
        sid = f.split("_", 1)[1]
        matches = list((root_dir / "train").glob(f"*_{sid}"))
        if len(matches) == 1:
            return matches[0]
    return None


def _picai_mm(job: tuple[str, str, str | None]) -> dict:
    """3-channel [T2w, ADC, HBV] sharing SRC's exact cases and labels."""
    global VARIANT  # noqa: PLW0603
    split, f, cat = job
    sub = "train" if split == "train" else f"test/imgs/{cat}"
    t2 = np.load(SRC / sub / f)
    res_tag = format_resolution_tag(S)
    adc_p = _find_by_sid(SRC.parent / f"picai_adc_{res_tag}", split, sub, f)
    hbv_p = _find_by_sid(SRC.parent / f"picai_hbv_{res_tag}", split, sub, f)
    if adc_p is not None and hbv_p is not None:
        adc, hbv = np.load(adc_p), np.load(hbv_p)
        mm = np.stack([t2, adc, hbv], axis=0).astype(np.float16)
        return {"split": split, "cat": cat, "file": f, "x": mm, "ok_img": True, "ok_lbl": True}
    saved = VARIANT
    VARIANT = "picai_adc"
    r_adc = picai(job)
    VARIANT = "picai_hbv"
    r_hbv = picai(job)
    VARIANT = saved
    ok = bool(r_adc["ok_img"] and r_adc["ok_lbl"] and r_hbv["ok_img"] and r_hbv["ok_lbl"])
    mm = np.stack([t2, r_adc["x"], r_hbv["x"]], axis=0).astype(np.float16) if ok else None
    return {"split": split, "cat": cat, "file": f, "x": mm, "ok_img": ok, "ok_lbl": ok}


def _autopet_mm(job: tuple[str, str, str | None]) -> dict:
    """2-channel [CT, PET] sharing SRC's exact cases and labels."""
    split, f, cat = job
    sub = "train" if split == "train" else f"test/imgs/{cat}"
    ct = np.load(SRC / sub / f)
    pet_p = SRC.parent / f"autopet_pet_{format_resolution_tag(S)}" / sub / f
    if pet_p.exists():
        pet = np.load(pet_p)
        mm = np.stack([ct, pet], axis=0).astype(np.float16)
        return {"split": split, "cat": cat, "file": f, "x": mm, "ok_img": True, "ok_lbl": True}
    r_pet = autopet(job)
    ok = bool(r_pet["ok_img"] and r_pet["ok_lbl"])
    mm = np.stack([ct, r_pet["x"]], axis=0).astype(np.float16) if ok else None
    return {"split": split, "cat": cat, "file": f, "x": mm, "ok_img": ok, "ok_lbl": ok}


# ---------------------------------------------------------------------------------------------- PI-CAI (ADC / HBV)
def picai(job: tuple[str, str, str | None]) -> dict:
    split, f, cat = job  # split: train | test; cat: test category or None
    sid = f.removesuffix(".npy").split("_", 1)[1] if split == "train" else f.removesuffix(".npy")
    seq = "adc" if VARIANT == "picai_adc" else "hbv"
    if (RAW / "hf_picai/split_manifest.json").exists() and (P._use_hf_source() or not (RAW / "picai/images_dwi").exists()):
        hf_dir, by_id = _get_hf_manifest("picai")
        rec = by_id[sid]
        center = np.asarray(rec["center_ras"], dtype=np.float64)
        dwi = nib.as_closest_canonical(nib.load(hf_dir / rec[seq]))
        arr = np.asarray(dwi.dataobj, dtype=np.float32)
        box = P.resample_ras_box(arr, dwi.affine, center, P.PICAI_BOX_MM, S, order=1, cval=0.0)
        fov = P.resample_ras_box(np.ones_like(arr), dwi.affine, center, P.PICAI_BOX_MM, S, order=1, cval=0.0) > 0.999
        aperture, _ = P._ellipsoid_aperture(S)
        fg = aperture & fov
        lo, hi = ADC_WINDOW if seq == "adc" else np.percentile(box[fg], [0.5, 99.5])
        x = P._window_unit(box, float(lo), float(hi), fg)
        return {"split": split, "cat": cat, "file": f, "x": x, "ok_img": True, "ok_lbl": True,
                "fov_in_aperture": float(fov[aperture].mean()),
                "dwi_zooms": [float(z) for z in dwi.header.get_zooms()[:3]]}
    pr = RAW / "picai"
    mha = next(p for p in (pr / "images" / f"{sid}_t2w.mha", pr / "images" / f"{sid}_0000.mha") if p.exists())
    wgd = pr / "picai_labels/anatomical_delineations/whole_gland/AI"
    wg_p = next(p for p in (wgd / "Bosma22b" / f"{sid}.nii.gz", wgd / "Guerbet23" / f"{sid}.nii.gz", wgd / f"{sid}.nii.gz") if p.exists())
    les_p = None
    if cat and cat != "normal":
        ld = pr / "picai_labels/csPCa_lesion_delineations/human_expert"
        for p in (ld / "resampled" / f"{sid}.nii.gz", ld / "Pooch25" / f"{sid}.nii.gz", ld / "original" / f"{sid}.nii.gz"):
            if p.exists() and P._picai_lesion_binary(str(p), np.asarray(nib.load(p).dataobj)).any():
                les_p = p
                break
    src_img = SRC / ("train" if split == "train" else f"test/imgs/{cat}") / f
    src_lbl = None if split == "train" else SRC / f"test/labels/{cat}" / f
    tmp = DST / "_verify" / f"{split}_{cat or ''}_{f}".replace("/", "_")
    tmp.mkdir(parents=True, exist_ok=True)
    P._prep_picai_one((str(mha), str(wg_p), str(les_p) if les_p else None, str(tmp / "img.npy"),
                       str(tmp / "lbl.npy") if src_lbl else None, S))
    ok_img = _same(np.load(tmp / "img.npy"), np.load(src_img))
    ok_lbl = src_lbl is None or _same(np.load(tmp / "lbl.npy"), np.load(src_lbl))
    shutil.rmtree(tmp)
    # the T2w reader picks the row- or column-major direction matrix by the gland mask; the DWI reader has no reference
    wg_nii = nib.load(wg_p)
    t2_col = np.allclose(P.read_mha_ras(mha).affine, P.read_mha_ras(mha, ref_nii=wg_nii).affine)
    wg_c = nib.as_closest_canonical(wg_nii)
    wg = np.asarray(wg_c.dataobj) > 0
    center = np.argwhere(wg).mean(0) @ wg_c.affine[:3, :3].T + wg_c.affine[:3, 3]
    seq = "adc" if VARIANT == "picai_adc" else "hbv"
    dwi = P.read_mha_ras(pr / "images_dwi" / f"{sid}_{seq}.mha")
    arr = np.asarray(dwi.dataobj, dtype=np.float32)
    box = P.resample_ras_box(arr, dwi.affine, center, P.PICAI_BOX_MM, S, order=1, cval=0.0)
    fov = P.resample_ras_box(np.ones_like(arr), dwi.affine, center, P.PICAI_BOX_MM, S, order=1, cval=0.0) > 0.999
    aperture, _ = P._ellipsoid_aperture(S)
    fg = aperture & fov
    lo, hi = ADC_WINDOW if seq == "adc" else np.percentile(box[fg], [0.5, 99.5])
    x = P._window_unit(box, float(lo), float(hi), fg)
    wg_box = P.resample_ras_box(wg.astype(np.float32), wg_c.affine, center, P.PICAI_BOX_MM, S, order=1) > 0.5
    return {"split": split, "cat": cat, "file": f, "x": x, "ok_img": ok_img, "ok_lbl": ok_lbl, "t2_col": bool(t2_col),
            "fov_in_aperture": float(fov[aperture].mean()), "gland_in_fov": float(fov[wg_box].mean()) if wg_box.any() else float("nan"),
            "raw_median_in_gland": float(np.median(box[wg_box & fov])) if (wg_box & fov).any() else float("nan"),
            "dwi_zooms": [float(z) for z in dwi.header.get_zooms()[:3]]}


# ---------------------------------------------------------------------------------------------- autoPET (PET)
_REPORT = None


def _autopet_candidates(pid: str, positive: bool) -> list[str]:
    global _REPORT  # noqa: PLW0603
    if _REPORT is None:
        _REPORT = json.loads((AUTOPET_RAW / "labelsTr/labelsTr_corrected_report.json").read_text())
    c = [it["case"] for it in _REPORT if "Ganzkoerper" in it["case"] and "mit KM" in it["case"]
         and it["case"].split("_")[1] == pid and (int(it["n_foreground_voxels"]) > 0) == positive]
    return sorted(c)


def _autopet_ct(im_path: str) -> tuple:
    """prepare_datasets._prep_autopet_one up to the CT image (same code), plus what the PET needs."""
    im = nib.load(im_path)
    im_c = nib.as_closest_canonical(im)
    hu = np.asarray(im_c.dataobj, dtype=np.float32)
    body = P._body_mask_ct(hu, thresh=-500.0)
    pts_vox = np.argwhere(body)
    pts_ras = pts_vox @ im_c.affine[:3, :3].T + im_c.affine[:3, 3]
    z_max = float(pts_ras[:, 2].max())
    torso_pts = pts_ras[pts_ras[:, 2] >= z_max - P.AUTOPET_BOX_MM[2]]
    center_ras = torso_pts.mean(0) if len(torso_pts) > 0 else pts_ras.mean(0)
    hu_box = P.resample_ras_box(hu, im_c.affine, center_ras, P.AUTOPET_BOX_MM, S, order=1, cval=-1000.0)
    body_box = P.resample_ras_box(body.astype(np.float32), im_c.affine, center_ras, P.AUTOPET_BOX_MM, S, order=1, cval=0.0) > 0.5
    body_box = ndimage.binary_fill_holes(body_box)
    return P._window_unit(hu_box, P.AUTOPET_WINDOW_HU[0], P.AUTOPET_WINDOW_HU[1], body_box), center_ras, body_box, im


def autopet(job: tuple[str, str, str | None]) -> dict:
    split, f, cat = job
    pid = f.removesuffix(".npy").split("_", 1)[1] if split == "train" else f.removesuffix(".npy")
    if (RAW / "hf_autopet/split_manifest.json").exists() and (P._use_hf_source() or P._resolve_autopet_raw(RAW / "Dataset221_AutoPETII_2023") is None):
        hf_dir, by_id = _get_hf_manifest("autopet")
        rec = by_id[pid]
        center = np.asarray(rec["center_ras"], dtype=np.float64)
        bm_c = nib.as_closest_canonical(nib.load(hf_dir / rec["body_mask"]))
        body_box = P.resample_ras_box(np.asarray(bm_c.dataobj, dtype=np.float32), bm_c.affine, center, P.AUTOPET_BOX_MM, S, order=1, cval=0.0) > 0.5
        body_box = ndimage.binary_fill_holes(body_box)
        pet_c = nib.as_closest_canonical(nib.load(hf_dir / rec["pet"]))
        suv_box = P.resample_ras_box(np.asarray(pet_c.dataobj, dtype=np.float32), pet_c.affine, center, P.AUTOPET_BOX_MM, S, order=1, cval=0.0)
        x = P._window_unit(suv_box, *SUV_WINDOW, body_box)
        return {"split": split, "cat": cat, "file": f, "x": x, "ok_img": True, "ok_lbl": True,
                "suv_p99_body": float(np.percentile(suv_box[body_box], 99)) if body_box.any() else 0.0,
                "frac_body_saturated": float((suv_box[body_box] >= SUV_WINDOW[1]).mean()) if body_box.any() else 0.0}
    positive = bool(cat) and cat != "normal"
    src_img = np.load(SRC / ("train" if split == "train" else f"test/imgs/{cat}") / f)
    tried = []
    for case in _autopet_candidates(pid, positive):
        im_path = AUTOPET_RAW / "imagesTr" / f"{case}_0000.nii.gz"
        ct, center, body_box, im = _autopet_ct(str(im_path))
        tried.append(case)
        if not _same(ct, src_img):
            continue
        ok_lbl = True
        if split != "train":
            src_lbl = np.load(SRC / f"test/labels/{cat}" / f)
            if positive:
                gt_raw = (np.asarray(nib.load(AUTOPET_RAW / "labelsTr" / f"{case}.nii.gz").dataobj) > 0).astype(np.float32)
                gt_c = nib.as_closest_canonical(nib.Nifti1Image(gt_raw, im.affine))
                p_gt = P.resample_ras_box(np.asarray(gt_c.dataobj, dtype=np.float32), gt_c.affine, center, P.AUTOPET_BOX_MM, S, order=1, cval=0.0)
                ok_lbl = _same(P._threshold_mask(p_gt)[0].astype(np.uint8), src_lbl)
            else:
                ok_lbl = not src_lbl.any()
        pet_c = nib.as_closest_canonical(nib.load(str(im_path).replace("_0000.nii.gz", "_0001.nii.gz")))
        suv = np.asarray(pet_c.dataobj, dtype=np.float32)
        suv_box = P.resample_ras_box(suv, pet_c.affine, center, P.AUTOPET_BOX_MM, S, order=1, cval=0.0)
        x = P._window_unit(suv_box, *SUV_WINDOW, body_box)
        same_grid = bool(np.allclose(pet_c.affine, nib.as_closest_canonical(im).affine, atol=1e-3))
        return {"split": split, "cat": cat, "file": f, "x": x, "ok_img": True, "ok_lbl": ok_lbl, "case": case, "tried": tried,
                "same_grid": same_grid, "suv_p99_body": float(np.percentile(suv_box[body_box], 99)),
                "frac_body_saturated": float((suv_box[body_box] >= SUV_WINDOW[1]).mean())}
    return {"split": split, "cat": cat, "file": f, "x": None, "ok_img": False, "ok_lbl": False, "tried": tried}


# ---------------------------------------------------------------------------------------------- PanTS (smaller box)
def pants(job: tuple[str, str, str | None]) -> dict:
    split, f, cat = job
    pid = f.removesuffix(".npy").split("_", 1)[1] if split == "train" else f.removesuffix(".npy")
    im_c = nib.as_closest_canonical(nib.load(RAW / "pants/images" / f"{pid}_ct.nii.gz"))
    lb_c = nib.as_closest_canonical(nib.load(RAW / "pants/labels" / f"{pid}_label.nii.gz"))
    hu = np.asarray(im_c.dataobj, dtype=np.float32)
    lb = np.asarray(lb_c.dataobj, dtype=np.int16)
    bed = np.isin(lb, P.PANTS_BED_PRIMARY)
    if int(bed.sum()) < 100:
        bed = np.isin(lb, P.PANTS_BED_FALLBACK)
    pts_bed = np.argwhere(bed) @ lb_c.affine[:3, :3].T + lb_c.affine[:3, 3]
    center = 0.5 * (np.percentile(pts_bed, 5, axis=0) + np.percentile(pts_bed, 95, axis=0)) + CROP_OFFSET_MM
    body = P._body_mask_ct(hu, thresh=-500.0)
    hu_box = P.resample_ras_box(hu, im_c.affine, center, CROP_BOX_MM, S, order=1, cval=-1000.0)
    body_box = ndimage.binary_fill_holes(
        P.resample_ras_box(body.astype(np.float32), im_c.affine, center, CROP_BOX_MM, S, order=1, cval=0.0) > 0.5)
    fg = body_box if body_box.any() else np.ones(S, dtype=bool)
    x = P._window_unit(hu_box, P.PANTS_WINDOW_HU[0], P.PANTS_WINDOW_HU[1], fg)
    r = {"split": split, "cat": cat, "file": f, "x": x, "ok_img": True, "ok_lbl": True, "fg_frac": float(fg.mean())}
    if split != "train":
        if cat != "normal":
            p_gt = P.resample_ras_box((lb == 28).astype(np.float32), lb_c.affine, center, CROP_BOX_MM, S, order=1, cval=0.0)
            y, r["label_fallback"] = P._threshold_mask(p_gt)
            r["ok_lbl"] = bool(y.any())
            r["lesion_vox_new"], r["lesion_vox_old"] = int(y.sum()), int(np.load(SRC / f"test/labels/{cat}" / f).sum())
        else:
            y = np.zeros(S, dtype=bool)
        r["y"] = y.astype(np.uint8)
        panc = P.resample_ras_box(np.isin(lb, [17, 18, 19, 20, 21, 28]).astype(np.float32), lb_c.affine, center, CROP_BOX_MM, S, order=1) > 0.5
        r["pancreas_frac_of_box"] = float(panc.mean())
    return r


def prepare_variant(
    variant: str,
    src_cache: Path,
    dst_cache: Path,
    raw_root: Path,
    workers: int = 16,
    size: tuple[int, int, int] | str | int = (128, 128, 128),
) -> dict:
    """Build an input variant cache from an existing base cache and raw files at the chosen 3D resolution."""
    global VARIANT, SRC, DST, RAW, WORKERS, S, AUTOPET_RAW  # noqa: PLW0603
    S = parse_resolution(size)
    VARIANT, SRC, DST, RAW, WORKERS = variant, Path(src_cache), Path(dst_cache), Path(raw_root), int(workers)
    AUTOPET_RAW = P._resolve_autopet_raw(RAW / "Dataset221_AutoPETII_2023") or P.AUTOPET_DEFAULT_RAW
    builders = {
        "picai_adc": picai,
        "picai_hbv": picai,
        "picai_mm": _picai_mm,
        "autopet_pet": autopet,
        "autopet_mm": _autopet_mm,
        "pants_crop": pants,
    }
    if VARIANT not in builders:
        msg = f"Unsupported variant: {VARIANT} (expected one of {sorted(builders)})"
        raise ValueError(msg)
    if VARIANT in ("picai_adc", "picai_hbv", "picai_mm") and (P._use_hf_source() or not (RAW / "picai/images_dwi").exists()):
        P._download_hf_cropped(
            "picai",
            RAW / "picai",
            allow_patterns=["*_adc.nii.gz", "*_hbv.nii.gz", "*_t2w.nii.gz", "test/labels/**", "split_manifest.json", "README.md", "LICENSE"],
            required_glob="*_adc.nii.gz",
            required_keys=("file", "adc", "hbv", "label"),
        )
    if VARIANT in ("autopet_pet", "autopet_mm") and (
        P._use_hf_source() or P._resolve_autopet_raw(RAW / "Dataset221_AutoPETII_2023") is None
    ):
        P._download_hf_cropped(
            "autopet",
            RAW / "Dataset221_AutoPETII_2023",
            allow_patterns=["*_pet.nii.gz", "*_ct.nii.gz", "*body_masks/**", "test/labels/**", "split_manifest.json", "README.md", "LICENSE"],
            required_glob="*_pet.nii.gz",
            required_keys=("file", "pet", "body_mask", "label"),
        )
    if VARIANT == "pants_crop" and not (RAW / "pants/.download_v2.done").exists():
        P.download_pants(RAW / "pants")
    fn = builders[VARIANT]
    jobs = [("train", p.name, None) for p in sorted((SRC / "train").glob("*.npy")) if not p.name.startswith("cache_")]
    jobs += [("test", p.name, str(p.parent.relative_to(SRC / "test/imgs"))) for p in sorted((SRC / "test/imgs").rglob("*.npy"))]
    DST.mkdir(parents=True, exist_ok=True)
    (DST / ".prepare.done").unlink(missing_ok=True)
    if (SRC / "split_manifest.json").exists():
        shutil.copy2(SRC / "split_manifest.json", DST / "split_manifest.json")
    log = []
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1)):
            x, y = r.pop("x"), r.pop("y", None)
            if x is not None and r["ok_img"] and r["ok_lbl"]:
                sub = "train" if r["split"] == "train" else f"test/imgs/{r['cat']}"
                P._atomic_save_npy(DST / sub / r["file"], x)
                if r["split"] != "train":
                    lbl = y if y is not None else np.load(SRC / f"test/labels/{r['cat']}" / r["file"])
                    P._atomic_save_npy(DST / f"test/labels/{r['cat']}" / r["file"], lbl)
            log.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    shutil.rmtree(DST / "_verify", ignore_errors=True)
    bad = [r for r in log if not (r["ok_img"] and r["ok_lbl"])]
    summary = {"variant": VARIANT, "resolution": list(S), "src": str(SRC), "n_jobs": len(jobs), "n_written": len(log) - len(bad), "n_failed": len(bad),
               "failed": bad[:50], "counts": dict(Counter(r["cat"] or "train" for r in log if r not in bad))}
    for k in ("t2_col", "same_grid"):
        if log and k in log[0]:
            summary[k] = dict(Counter(r.get(k) for r in log))
    for k in ("fov_in_aperture", "gland_in_fov", "raw_median_in_gland", "suv_p99_body", "frac_body_saturated", "fg_frac",
              "pancreas_frac_of_box"):
        v = [r[k] for r in log if k in r and np.isfinite(r[k])]
        if v:
            summary[k] = {"min": float(np.min(v)), "p5": float(np.percentile(v, 5)), "median": float(np.median(v)), "max": float(np.max(v))}
    if VARIANT == "pants_crop":
        ratio = [r["lesion_vox_new"] / r["lesion_vox_old"] for r in log if "lesion_vox_new" in r and r["lesion_vox_old"]]
        summary["lesion_vox_ratio_new_old"] = {"median": float(np.median(ratio)), "min": float(np.min(ratio)), "max": float(np.max(ratio))}
    P._atomic_write_text(DST / "variant_manifest.json", json.dumps({"summary": summary, "per_file": log}, indent=1, default=str))
    P._atomic_write_text(DST / ".prepare.done", json.dumps({"variant": VARIANT, "size": list(S)}))
    print(json.dumps(summary, indent=1, default=str)[:4000], flush=True)
    return summary


if __name__ == "__main__":
    w = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    res = parse_resolution(sys.argv[6]) if len(sys.argv) > 6 else (128, 128, 128)
    prepare_variant(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), w, size=res)
