"""Build 4 matched CT-RATE data-setup variants in a single pass from ctrate_128/split_manifest.json.

All variants share the exact same patient-disjoint, scanner/kernel-stratified cohort as ctrate_128:
  1. ctrate_cavity    : Bony ribcage cavity (strips chest wall/breasts/arms/abdomen; keeps smooth mediastinum),
                        box (330, 245, 330) mm, window [-1000, 150] HU.
  2. ctrate_cavity_w0 : Same bony ribcage cavity, tight lung window [-1000, 0] HU.
  3. ctrate_lung      : Pure bilateral lung + pleural margin (TS 5 lung lobes dilate-2 + fill, clipped to cavity;
                        strips heart, great vessels, spine, ribs, chest wall, abdomen),
                        box (320, 225, 315) mm, window [-1000, 150] HU.
  4. ctrate_hemi      : Single-lung hemithorax (mirrored to canonical side, 2.8x finer voxel volume than ctrate),
                        box (175, 225, 315) mm, window [-1000, 150] HU.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

from anomalib.benchmark3d import prepare as P  # noqa: E402
from anomalib.benchmark3d.resolution import format_resolution_tag, parse_resolution  # noqa: E402

CAGE_CENTER_IDS = P.CTRATE_CAGE_IDS
CAGE_HULL_IDS = np.array(list(range(32, 44)) + [73, 74] + list(range(92, 118)), dtype=np.uint8)
ABDOM_IDS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 18, 19, 20, 21, 22, 23, 24], dtype=np.uint8)
LUNG_L = np.array([10, 11], dtype=np.uint8)
LUNG_R = np.array([12, 13, 14], dtype=np.uint8)

BOX_CAV = (330.0, 245.0, 330.0)
BOX_LUNG = (320.0, 225.0, 315.0)
BOX_HEMI = (175.0, 225.0, 315.0)
BOX_HEMI_INTACT = (195.0, 245.0, 320.0)
SIZE = (128, 128, 128)
RES_TAG = "128"


def _hull_3d_from_64(mask64: np.ndarray, ext_top: int = 2) -> np.ndarray:
    nx, ny, nz = mask64.shape
    out = np.zeros((nx, ny, nz), dtype=bool)
    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx))
    z_valid = []
    for k in range(nz):
        pts = np.argwhere(mask64[:, :, k])
        if len(pts) < 6:
            continue
        try:
            hull = ConvexHull(pts)
            inside = np.ones((nx, ny), dtype=bool)
            for a, b, c in hull.equations:
                inside &= (a * xx + b * yy + c <= 1e-5)
            out[:, :, k] = inside
            z_valid.append(k)
        except Exception:
            pass
    if z_valid:
        z_top = max(z_valid)
        for dz in range(1, ext_top + 1):
            if z_top + dz < nz:
                out[:, :, z_top + dz] = out[:, :, z_top]
    return out


def _cavity_mask(ts_vol: np.ndarray, body_vol: np.ndarray) -> np.ndarray:
    cage = np.isin(ts_vol, CAGE_HULL_IDS)
    if all(s % 2 == 0 for s in ts_vol.shape):
        h0, h1, h2 = (s // 2 for s in ts_vol.shape)
        cage_half = cage.reshape(h0, 2, h1, 2, h2, 2).any((1, 3, 5))
        hull = np.repeat(np.repeat(np.repeat(_hull_3d_from_64(cage_half), 2, 0), 2, 1), 2, 2)
    else:
        hull = _hull_3d_from_64(cage)
    hull = ndi.binary_fill_holes(ndi.binary_dilation(hull, iterations=1)) & body_vol
    abdom = ndi.binary_erosion(np.isin(ts_vol, ABDOM_IDS), iterations=1)
    cav = hull & (~abdom)
    lbl, n = ndi.label(cav)
    if n > 0:
        sz = np.bincount(lbl.ravel())
        sz[0] = 0
        cav = ndi.binary_fill_holes(lbl == sz.argmax())
    return cav


def _save_pair(dst_img: Path, dst_lbl: Path | None, x: np.ndarray, gt: np.ndarray | None) -> None:
    P._atomic_save_npy(dst_img, x)
    if dst_lbl is not None:
        P._atomic_save_npy(dst_lbl, (gt if gt is not None else np.zeros(SIZE, dtype=bool)).astype(np.uint8))


def _prep_one(job: tuple) -> dict:
    split, idx, r, data_root_s, v2_root_s, seg_dir_s = job
    data_root, v2_root, seg_dir = Path(data_root_s), Path(v2_root_s), Path(seg_dir_s)
    vn = r["volume_name"]
    stem = vn.removesuffix(".nii.gz")
    is_abn = split == "test_abnormal"

    im = nib.load(str(P._ctrate_vol_path(v2_root, vn)))
    im_c = nib.as_closest_canonical(im)
    hu_full = np.asarray(im_c.dataobj, dtype=np.float32)
    body_full = P._body_mask_ct(hu_full, thresh=-500.0)

    ts_c = nib.as_closest_canonical(nib.load(str(P._ctrate_ts_path(v2_root, vn))))
    ts_sub = np.asarray(ts_c.dataobj, dtype=np.uint8)[::2, ::2, ::2]
    aff2 = ts_c.affine.copy()
    aff2[:3, :3] *= 2.0
    cage_pts = np.argwhere(np.isin(ts_sub, CAGE_CENTER_IDS)) @ aff2[:3, :3].T + aff2[:3, 3]
    center = 0.5 * (np.percentile(cage_pts, 2, axis=0) + np.percentile(cage_pts, 98, axis=0))

    u_c = u_arr = None
    if is_abn:
        mm = nib.load(str(seg_dir / vn))
        union = (np.asarray(mm.dataobj) > 0).any(axis=0).astype(np.float32)
        u_c = nib.as_closest_canonical(nib.Nifti1Image(union, im.affine))
        u_arr = np.asarray(u_c.dataobj, dtype=np.float32)

    def _dsts(ds_name: str) -> tuple[Path, Path | None]:
        root = data_root / f"{ds_name}_{RES_TAG}"
        if split == "train_all":
            return root / "train" / f"{idx:04d}_{stem}.npy", None
        if split == "test_normal":
            return root / "test/imgs/normal" / f"{stem}.npy", root / "test/labels/normal" / f"{stem}.npy"
        cat = r["cat"]
        return root / f"test/imgs/abnormal/{cat}" / f"{stem}.npy", root / f"test/labels/abnormal/{cat}" / f"{stem}.npy"

    kept = {"ctrate_cavity": False, "ctrate_cavity_w0": False, "ctrate_lung": False, "ctrate_lung_w0": False, "ctrate_hemi": False}

    # --- Variants 1 & 2: ctrate_cavity [-1000, 150] & ctrate_cavity_w0 [-1000, 0] ---
    hu_cav = P.resample_ras_box(hu_full, im_c.affine, center, BOX_CAV, SIZE, order=1, cval=-1000.0)
    body_cav = P.resample_ras_box(body_full.astype(np.float32), im_c.affine, center, BOX_CAV, SIZE, order=1, cval=0.0) > 0.5
    ts_cav = P.resample_ras_box(ts_sub, aff2, center, BOX_CAV, SIZE, order=0, cval=0)
    cav128 = _cavity_mask(ts_cav, body_cav)

    gt_cav = None
    if is_abn:
        p_gt = P.resample_ras_box(u_arr, u_c.affine, center, BOX_CAV, SIZE, order=1, cval=0.0)
        gt_cav, _ = P._threshold_mask(p_gt)
        gt_cav &= cav128
    if (not is_abn) or gt_cav.any():
        _save_pair(*_dsts("ctrate_cavity"), P._window_unit(hu_cav, -1000.0, 150.0, cav128), gt_cav)
        _save_pair(*_dsts("ctrate_cavity_w0"), P._window_unit(hu_cav, -1000.0, 0.0, cav128), gt_cav)
        kept["ctrate_cavity"] = True
        kept["ctrate_cavity_w0"] = True

    # --- Variant 3: ctrate_lung (pure bilateral lung + 2-vox pleural margin, clipped to cavity) ---
    hu_l = P.resample_ras_box(hu_full, im_c.affine, center, BOX_LUNG, SIZE, order=1, cval=-1000.0)
    body_l = P.resample_ras_box(body_full.astype(np.float32), im_c.affine, center, BOX_LUNG, SIZE, order=1, cval=0.0) > 0.5
    ts_l = P.resample_ras_box(ts_sub, aff2, center, BOX_LUNG, SIZE, order=0, cval=0)
    cav_l = _cavity_mask(ts_l, body_l)
    lm = ndi.binary_fill_holes(ndi.binary_dilation(np.isin(ts_l, LUNG_L), iterations=2)) & cav_l
    rm = ndi.binary_fill_holes(ndi.binary_dilation(np.isin(ts_l, LUNG_R), iterations=2)) & cav_l
    lung128 = lm | rm

    gt_l = None
    if is_abn:
        p_gl = P.resample_ras_box(u_arr, u_c.affine, center, BOX_LUNG, SIZE, order=1, cval=0.0)
        gt_l, _ = P._threshold_mask(p_gl)
        gt_l_in = gt_l & lung128
        side = "L" if int((gt_l & lm).sum()) >= int((gt_l & rm).sum()) else "R"
        gt_l = gt_l_in
    else:
        side = "L" if (int(hashlib.md5(r["patient_id"].encode()).hexdigest(), 16) % 2 == 0) else "R"

    if ((not is_abn) or gt_l.any()) and lung128.any():
        _save_pair(*_dsts("ctrate_lung"), P._window_unit(hu_l, -1000.0, 150.0, lung128), gt_l)
        _save_pair(*_dsts("ctrate_lung_w0"), P._window_unit(hu_l, -1000.0, 0.0, lung128), gt_l)
        kept["ctrate_lung"] = True
        kept["ctrate_lung_w0"] = True

    # --- Variant 4: ctrate_hemi (single-lung hemithorax mirrored to canonical side, 175mm X) ---
    c_hemi = center.copy()
    c_hemi[0] += -68.0 if side == "L" else +68.0
    hu_h = P.resample_ras_box(hu_full, im_c.affine, c_hemi, BOX_HEMI, SIZE, order=1, cval=-1000.0)
    lung_aff = np.eye(4, dtype=np.float64)
    lv = np.asarray(BOX_LUNG, dtype=np.float64) / np.asarray(SIZE, dtype=np.float64)
    lung_aff[:3, :3] = np.diag(lv)
    lung_aff[:3, 3] = center - lv * ((np.asarray(SIZE, dtype=np.float64) - 1.0) * 0.5)
    hemi_m = P.resample_ras_box((lm if side == "L" else rm).astype(np.float32), lung_aff, c_hemi, BOX_HEMI, SIZE, order=1, cval=0.0) > 0.5
    gt_h = None
    if is_abn:
        p_gh = P.resample_ras_box(u_arr, u_c.affine, c_hemi, BOX_HEMI, SIZE, order=1, cval=0.0)
        gt_h, _ = P._threshold_mask(p_gh)
        gt_h &= hemi_m
    if side == "R":
        hu_h = hu_h[::-1].copy()
        hemi_m = hemi_m[::-1].copy()
        if gt_h is not None:
            gt_h = gt_h[::-1].copy()
    if ((not is_abn) or gt_h.any()) and hemi_m.any():
        _save_pair(*_dsts("ctrate_hemi"), P._window_unit(hu_h, -1000.0, 150.0, hemi_m), gt_h)
        kept["ctrate_hemi"] = True

    return {"split": split, "r": r, "side": side, "kept": kept}


def _prep_hemi_intact_one(job: tuple) -> dict:
    """Single-hemithorax intact body CT (no artificial lung cutout edge), mirrored to canonical side."""
    split, idx, r, data_root_s, v2_root_s, seg_dir_s = job
    data_root, v2_root, seg_dir = Path(data_root_s), Path(v2_root_s), Path(seg_dir_s)
    vn = r["volume_name"]
    stem = vn.removesuffix(".nii.gz")
    is_abn = split == "test_abnormal"

    im = nib.load(str(P._ctrate_vol_path(v2_root, vn)))
    im_c = nib.as_closest_canonical(im)
    hu_full = np.asarray(im_c.dataobj, dtype=np.float32)
    body_full = P._body_mask_ct(hu_full, thresh=-500.0)

    ts_c = nib.as_closest_canonical(nib.load(str(P._ctrate_ts_path(v2_root, vn))))
    ts_sub = np.asarray(ts_c.dataobj, dtype=np.uint8)[::2, ::2, ::2]
    aff2 = ts_c.affine.copy()
    aff2[:3, :3] *= 2.0
    cage_pts = np.argwhere(np.isin(ts_sub, CAGE_CENTER_IDS)) @ aff2[:3, :3].T + aff2[:3, 3]
    center = 0.5 * (np.percentile(cage_pts, 2, axis=0) + np.percentile(cage_pts, 98, axis=0))

    # Midline X in voxel coordinates of im_c (strictly from bony thoracic cage center -> 100% lesion-blind!)
    x_mid_vox = int(round(float((np.linalg.inv(im_c.affine) @ np.append(center, 1.0))[0])))
    x_mid_vox = max(16, min(hu_full.shape[0] - 16, x_mid_vox))

    u_c = u_arr = None
    if is_abn:
        mm = nib.load(str(seg_dir / vn))
        union = (np.asarray(mm.dataobj) > 0).any(axis=0).astype(np.float32)
        u_c = nib.as_closest_canonical(nib.Nifti1Image(union, im.affine))
        u_arr = np.asarray(u_c.dataobj, dtype=np.float32)
        side = "L" if int((u_arr[:x_mid_vox] > 0).sum()) >= int((u_arr[x_mid_vox:] > 0).sum()) else "R"
    else:
        side = "L" if (int(hashlib.md5(r["patient_id"].encode()).hexdigest(), 16) % 2 == 0) else "R"

    # Keep strictly the chosen hemithorax body (identical to LIDC single-lung framing, zero internal cutout!)
    keep_half = np.zeros_like(body_full)
    if side == "L":
        keep_half[:x_mid_vox] = True
    else:
        keep_half[x_mid_vox:] = True
    body_h = body_full & keep_half
    hu_h = np.where(keep_half, hu_full, -1000.0)

    c_hemi = center.copy()
    c_hemi[0] += -72.0 if side == "L" else +72.0
    hu_box = P.resample_ras_box(hu_h, im_c.affine, c_hemi, BOX_HEMI_INTACT, SIZE, order=1, cval=-1000.0)
    body_box = P.resample_ras_box(body_h.astype(np.float32), im_c.affine, c_hemi, BOX_HEMI_INTACT, SIZE, order=1, cval=0.0) > 0.5
    body_box = ndi.binary_fill_holes(body_box)

    gt_box = None
    if is_abn:
        u_h = np.where(keep_half, u_arr, 0.0).astype(np.float32)
        p_gt = P.resample_ras_box(u_h, u_c.affine, c_hemi, BOX_HEMI_INTACT, SIZE, order=1, cval=0.0)
        gt_box, _ = P._threshold_mask(p_gt)
        eval_head = ndi.binary_fill_holes(ndi.binary_dilation(body_box, iterations=2))
        gt_box &= eval_head
        if not gt_box.any():
            return {"split": split, "r": r, "side": side, "ok": False}

    if side == "R":
        hu_box = hu_box[::-1].copy()
        body_box = body_box[::-1].copy()
        if gt_box is not None:
            gt_box = gt_box[::-1].copy()

    def _dsts(ds_name: str) -> tuple[Path, Path | None]:
        root = data_root / f"{ds_name}_{RES_TAG}"
        if split == "train_all":
            return root / "train" / f"{idx:04d}_{stem}.npy", None
        if split == "test_normal":
            return root / "test/imgs/normal" / f"{stem}.npy", root / "test/labels/normal" / f"{stem}.npy"
        cat = r["cat"]
        return root / f"test/imgs/abnormal/{cat}" / f"{stem}.npy", root / f"test/labels/abnormal/{cat}" / f"{stem}.npy"

    _save_pair(*_dsts("ctrate_hemi_intact"), P._window_unit(hu_box, -1000.0, 400.0, body_box), gt_box)
    _save_pair(*_dsts("ctrate_hemi_intact_w150"), P._window_unit(hu_box, -1000.0, 150.0, body_box), gt_box)
    return {"split": split, "r": r, "side": side, "ok": True}


def _prep_hemi_bilateral_one(job: tuple) -> dict:
    """Label-blind bilateral intact hemithorax crops: BOTH L and R (mirrored) saved for every volume."""
    split, idx, r, data_root_s, v2_root_s, seg_dir_s = job
    data_root, v2_root, seg_dir = Path(data_root_s), Path(v2_root_s), Path(seg_dir_s)
    vn = r["volume_name"]
    stem = vn.removesuffix(".nii.gz")
    is_abn = split == "test_abnormal"

    im = nib.load(str(P._ctrate_vol_path(v2_root, vn)))
    im_c = nib.as_closest_canonical(im)
    hu_full = np.asarray(im_c.dataobj, dtype=np.float32)
    body_full = P._body_mask_ct(hu_full, thresh=-500.0)

    ts_c = nib.as_closest_canonical(nib.load(str(P._ctrate_ts_path(v2_root, vn))))
    ts_sub = np.asarray(ts_c.dataobj, dtype=np.uint8)[::2, ::2, ::2]
    aff2 = ts_c.affine.copy()
    aff2[:3, :3] *= 2.0
    cage_pts = np.argwhere(np.isin(ts_sub, CAGE_CENTER_IDS)) @ aff2[:3, :3].T + aff2[:3, 3]
    center = 0.5 * (np.percentile(cage_pts, 2, axis=0) + np.percentile(cage_pts, 98, axis=0))

    x_mid_vox = int(round(float((np.linalg.inv(im_c.affine) @ np.append(center, 1.0))[0])))
    x_mid_vox = max(16, min(hu_full.shape[0] - 16, x_mid_vox))

    u_c = u_arr = None
    if is_abn:
        mm = nib.load(str(seg_dir / vn))
        union = (np.asarray(mm.dataobj) > 0).any(axis=0).astype(np.float32)
        u_c = nib.as_closest_canonical(nib.Nifti1Image(union, im.affine))
        u_arr = np.asarray(u_c.dataobj, dtype=np.float32)

    root = data_root / f"ctrate_hemi_bilateral_{RES_TAG}"
    side_outs = {}
    any_abn_gt = False
    for side in ("L", "R"):
        keep_half = np.zeros_like(body_full)
        if side == "L":
            keep_half[:x_mid_vox] = True
        else:
            keep_half[x_mid_vox:] = True
        body_h = body_full & keep_half
        hu_h = np.where(keep_half, hu_full, -1000.0)

        c_hemi = center.copy()
        c_hemi[0] += -72.0 if side == "L" else +72.0
        hu_box = P.resample_ras_box(hu_h, im_c.affine, c_hemi, BOX_HEMI_INTACT, SIZE, order=1, cval=-1000.0)
        body_box = P.resample_ras_box(body_h.astype(np.float32), im_c.affine, c_hemi, BOX_HEMI_INTACT, SIZE, order=1, cval=0.0) > 0.5
        body_box = ndi.binary_fill_holes(body_box)

        gt_box = None
        if is_abn:
            u_h = np.where(keep_half, u_arr, 0.0).astype(np.float32)
            p_gt = P.resample_ras_box(u_h, u_c.affine, c_hemi, BOX_HEMI_INTACT, SIZE, order=1, cval=0.0)
            gt_box, _ = P._threshold_mask(p_gt)
            eval_head = ndi.binary_fill_holes(ndi.binary_dilation(body_box, iterations=2))
            gt_box &= eval_head
            any_abn_gt = any_abn_gt or bool(gt_box.any())

        if side == "R":
            hu_box = hu_box[::-1].copy()
            body_box = body_box[::-1].copy()
            if gt_box is not None:
                gt_box = gt_box[::-1].copy()

        side_outs[side] = (P._window_unit(hu_box, -1000.0, 400.0, body_box), gt_box)

    if is_abn and not any_abn_gt:
        return {"split": split, "r": r, "ok": False}

    for side, (img_s, gt_s) in side_outs.items():
        if split == "train_all":
            p_i = root / "train" / f"{idx:04d}_{stem}__{side}.npy"
            p_l = None
        elif split == "test_normal":
            p_i = root / "test/imgs/normal" / f"{stem}__{side}.npy"
            p_l = root / "test/labels/normal" / f"{stem}__{side}.npy"
        else:
            cat = r["cat"]
            p_i = root / f"test/imgs/abnormal/{cat}" / f"{stem}__{side}.npy"
            p_l = root / f"test/labels/abnormal/{cat}" / f"{stem}__{side}.npy"
        _save_pair(p_i, p_l, img_s, gt_s)
    return {"split": split, "r": r, "ok": True}


def prepare_ctrate_variants(
    data_root: Path,
    raw_root: Path,
    workers: int = 24,
    mode: str = "all",
    size: tuple[int, int, int] | str | int = (128, 128, 128),
) -> None:
    """Build CT-RATE variants (`hemi_intact`, `hemi_bilateral`, or `all`) from a prepared `ctrate` cache."""
    global SIZE, RES_TAG  # noqa: PLW0603
    SIZE = parse_resolution(size)
    RES_TAG = format_resolution_tag(SIZE)
    data_root = Path(data_root)
    raw_root = Path(raw_root)
    workers = int(workers)

    base_mf = json.loads((data_root / f"ctrate_{RES_TAG}/split_manifest.json").read_text())
    seg_dir = raw_root / "ctrate_rex/segmentations"
    v2_root = P._resolve_ctrate_v2_root(raw_root / "ctrate_rex")

    if mode == "hemi_intact":
        variants = {
            "ctrate_hemi_intact": (BOX_HEMI_INTACT, (-1000.0, 400.0)),
            "ctrate_hemi_intact_w150": (BOX_HEMI_INTACT, (-1000.0, 150.0)),
        }
        for vn in variants:
            p = data_root / f"{vn}_{RES_TAG}"
            if p.exists():
                shutil.rmtree(p)
            p.mkdir(parents=True, exist_ok=True)
        jobs = [(split, idx, r, str(data_root), str(v2_root), str(seg_dir))
                for split in ("train_all", "test_normal", "test_abnormal")
                for idx, r in enumerate(base_mf["splits"][split])]
        print(f"Building 2 intact single-hemithorax variants at {SIZE} from {len(jobs)} matched volumes ({workers} workers)...", flush=True)
        ctx = mp.get_context("fork")
        results = []
        with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
            for i, res in enumerate(pool.map(_prep_hemi_intact_one, jobs, chunksize=4), 1):
                results.append(res)
                if i % 300 == 0 or i == len(jobs):
                    print(f"  processed {i}/{len(jobs)}", flush=True)
        for ds_name, (box, win) in variants.items():
            splits = {"train_all": [], "test_normal": [], "test_abnormal": []}
            for res in results:
                if res["ok"]:
                    splits[res["split"]].append({**res["r"], "hemi_side": res["side"]})
            mf = {
                "dataset": ds_name,
                "source": base_mf["source"],
                "size": list(SIZE),
                "box_mm": list(box),
                "window_hu": list(win),
                "counts": {
                    "train_all": len(splits["train_all"]),
                    "test_normal": len(splits["test_normal"]),
                    "test_abnormal": len(splits["test_abnormal"]),
                    "subtypes": dict(Counter(r["cat"] for r in splits["test_abnormal"])),
                },
                "splits": splits,
            }
            out_dir = data_root / f"{ds_name}_{RES_TAG}"
            P._atomic_write_text(out_dir / "split_manifest.json", json.dumps(mf, indent=2))
            P._atomic_write_text(out_dir / ".prepare.done", json.dumps({"dataset": ds_name, "size": list(SIZE)}))
            print(f"Variant {ds_name}: {mf['counts']}", flush=True)
        return

    if mode == "hemi_bilateral":
        p = data_root / f"ctrate_hemi_bilateral_{RES_TAG}"
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)
        jobs = [(split, idx, r, str(data_root), str(v2_root), str(seg_dir))
                for split in ("train_all", "test_normal", "test_abnormal")
                for idx, r in enumerate(base_mf["splits"][split])]
        print(f"Building label-blind ctrate_hemi_bilateral at {SIZE} from {len(jobs)} matched volumes ({workers} workers)...", flush=True)
        ctx = mp.get_context("fork")
        results = []
        with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
            for i, res in enumerate(pool.map(_prep_hemi_bilateral_one, jobs, chunksize=4), 1):
                results.append(res)
                if i % 300 == 0 or i == len(jobs):
                    print(f"  processed {i}/{len(jobs)}", flush=True)
        splits = {"train_all": [], "test_normal": [], "test_abnormal": []}
        for res in results:
            if res["ok"]:
                splits[res["split"]].append(dict(res["r"]))
        mf = {
            "dataset": "ctrate_hemi_bilateral",
            "source": base_mf["source"],
            "size": list(SIZE),
            "box_mm": list(BOX_HEMI_INTACT),
            "window_hu": [-1000.0, 400.0],
            "bilateral_pairs": True,
            "counts": {
                "train_all_crops": 2 * len(splits["train_all"]),
                "test_normal_patients": len(splits["test_normal"]),
                "test_abnormal_patients": len(splits["test_abnormal"]),
                "subtypes": dict(Counter(r["cat"] for r in splits["test_abnormal"])),
            },
            "splits": splits,
        }
        P._atomic_write_text(p / "split_manifest.json", json.dumps(mf, indent=2))
        P._atomic_write_text(p / ".prepare.done", json.dumps({"dataset": "ctrate_hemi_bilateral", "size": list(SIZE)}))
        print(f"Variant ctrate_hemi_bilateral: {mf['counts']}", flush=True)
        return

    variants = {
        "ctrate_cavity": (BOX_CAV, (-1000.0, 150.0)),
        "ctrate_cavity_w0": (BOX_CAV, (-1000.0, 0.0)),
        "ctrate_lung": (BOX_LUNG, (-1000.0, 150.0)),
        "ctrate_lung_w0": (BOX_LUNG, (-1000.0, 0.0)),
        "ctrate_hemi": (BOX_HEMI, (-1000.0, 150.0)),
    }
    for vn in variants:
        p = data_root / f"{vn}_{RES_TAG}"
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    jobs = []
    for split in ("train_all", "test_normal", "test_abnormal"):
        for idx, r in enumerate(base_mf["splits"][split]):
            jobs.append((split, idx, r, str(data_root), str(v2_root), str(seg_dir)))

    print(f"Building 4 CT-RATE variants from {len(jobs)} matched volumes ({workers} workers)...", flush=True)
    ctx = mp.get_context("fork")
    results = []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for i, res in enumerate(pool.map(_prep_one, jobs, chunksize=4), 1):
            results.append(res)
            if i % 250 == 0 or i == len(jobs):
                print(f"  processed {i}/{len(jobs)}", flush=True)

    for ds_name, (box, win) in variants.items():
        splits = {"train_all": [], "test_normal": [], "test_abnormal": []}
        for res in results:
            if res["kept"][ds_name]:
                rec = dict(res["r"])
                if ds_name == "ctrate_hemi":
                    rec["hemi_side"] = res["side"]
                splits[res["split"]].append(rec)
        mf = {
            "dataset": ds_name,
            "source": base_mf["source"],
            "size": list(SIZE),
            "box_mm": list(box),
            "window_hu": list(win),
            "counts": {
                "train_all": len(splits["train_all"]),
                "test_normal": len(splits["test_normal"]),
                "test_abnormal": len(splits["test_abnormal"]),
                "subtypes": dict(Counter(r["cat"] for r in splits["test_abnormal"])),
            },
            "splits": splits,
        }
        out_dir = data_root / f"{ds_name}_{RES_TAG}"
        P._atomic_write_text(out_dir / "split_manifest.json", json.dumps(mf, indent=2))
        P._atomic_write_text(out_dir / ".prepare.done", json.dumps({"dataset": ds_name, "size": list(SIZE)}))
        print(f"Variant {ds_name}: {mf['counts']}", flush=True)


def main(argv: list[str] | None = None) -> None:
    mode = "all"
    res_spec: str | None = None
    pos_args: list[str] = []
    it = iter(sys.argv[1:] if argv is None else argv)
    for tok in it:
        if tok == "--hemi-intact":
            mode = "hemi_intact"
        elif tok == "--hemi-bilateral":
            mode = "hemi_bilateral"
        elif tok in ("--resolution", "--size"):
            res_spec = next(it)
        elif tok.startswith(("--resolution=", "--size=")):
            res_spec = tok.split("=", 1)[1]
        else:
            pos_args.append(tok)
    size = parse_resolution(res_spec) if res_spec is not None else (128, 128, 128)
    data_root = Path(pos_args[0])
    raw_root = Path(pos_args[1])
    workers = int(pos_args[2]) if len(pos_args) > 2 else 24
    prepare_ctrate_variants(data_root=data_root, raw_root=raw_root, workers=workers, mode=mode, size=size)


if __name__ == "__main__":
    main()
