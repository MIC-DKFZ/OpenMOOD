#!/usr/bin/env python3
"""Train and evaluate all 3D anomaly detection methods (v3 benchmark runner).

Supports explicit 3D image resolution selection (isotropic ``N`` or anisotropic ``DxHxW``),
single-channel and multi-channel volumetric caches, auto per-dataset feature-scale calibration,
method-independent synthetic validation, Task 1 AUROC/AP/operating points (Sens@90%Spec, FPR@95%Sens),
exact streaming full-volume voxel AP/Dice, lesion-level FROC, object-level MOOD F1 and Soft Instance
IoU, normal-template z-score calibration, and bilateral patient aggregation.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision.transforms import Compose

from anomalib import LearningType
from anomalib.benchmark3d.registry import get_registered_models, load_custom_model
from anomalib.benchmark3d.resolution import format_resolution_display, format_resolution_tag, parse_resolution
from anomalib.callbacks.checkpoint import ModelCheckpoint
from anomalib.data.datamodules.volumetric import Numpy3D, ZeroBackground
from anomalib.data.datamodules.volumetric.numpy3d import VolumetricResize3D
from anomalib.data.datasets.volumetric.numpy3d import Numpy3dVolumetricDataset
from anomalib.data.utils.generators.val_anomalies_3d import (
    INDEPENDENT_VAL_TASKS,
    generate_independent_val_anomaly,
)
from anomalib.engine import Engine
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
from anomalib.models import image as M  # noqa: N812
from anomalib.models.components import AnomalibModule, DynamicBufferMixin
from anomalib.models.components.medical_encoders.base import calibrate_encoder_feature_scale
from anomalib.models.components.medical_encoders.factory import build_medical_encoder
from anomalib.models.components.sliding_window3d import SlidingWindowInferer3D
from anomalib.models.image.many_tasks import ManyTasksModel, fold_datasets
from anomalib.models.image.many_tasks.tasks import seed_manytasks_worker

def _env(primary: str, legacy: str, default: str | Path) -> str:
    return os.environ.get(primary) or os.environ.get(legacy) or str(default)


RAW = Path(_env("OPENMOOD_RAW", "MOOD3D_RAW", Path.home() / ".cache/openmood/raw"))
DATA = Path(_env("OPENMOOD_DATA", "MOOD3D_DATA", Path.home() / ".cache/openmood/data"))
OUT = Path(_env("OPENMOOD_OUT", "MOOD3D_OUT", Path.cwd() / "results/openmood"))
PRIMUS = os.environ.get("OPENMOOD_PRIMUS") or os.environ.get("MOOD3D_PRIMUS", "")
RESENC = os.environ.get("OPENMOOD_RESENC") or os.environ.get("MOOD3D_RESENC", "")
REPO = Path(__file__).resolve().parents[3]

ENCODER_HF_SPECS: dict[str, tuple[str, str]] = {
    "primus": ("MIC-DKFZ/PrimusM-MAE", "checkpoint_final.pth"),
    "resencl": ("MIC-DKFZ/nnFoundationCNN", "checkpoint_final.pth"),
}

BUILTIN_PLUGINS: dict[str, tuple[str, int]] = {
    "latent_rflow3d_ct": ("anomalib.benchmark3d.plugins.latent_rflow3d:LatentRFlow3DCT", 6),
    "latent_rflow3d_mr": ("anomalib.benchmark3d.plugins.latent_rflow3d:LatentRFlow3DMR", 6),
    "daps_uad": ("anomalib.benchmark3d.plugins.daps_uad:DAPSUAD", 8),
}

# Global run configuration populated from CLI args in main()
DATASET = "mood_brain"
SIZE = (128, 128, 128)
ENCODER = "spectre"
INPUT_CHANNELS = 1
BANK_TOKENS = None
TAG = ""
EPOCH_FACTOR = 1
RANDOM_INIT = False
MATCH_SCALE = False
CALIBRATE_SCALE = False
EARLY_STOP = False
ES_CAP = int(os.environ.get("OPENMOOD_ES_CAP") or os.environ.get("MOOD3D_ES_CAP") or "16")
SEED = 0
VAL_SUITE = "independent"
VAL_SCORE_MODE = "fg_max"
INPUT_ORIENTATION = "ras"
SPECTRE_OVERLAP = 0
CHANNEL_FUSION = "stem"
SLIDING_WINDOW = False
SLIDING_WINDOW_ROI: tuple[int, int, int] | None = None
MODEL_SPEC = ""
MT_BATCH, WORKERS = 8, 12

# Legacy hardcoded MOOD-only ratios retained only for --match-scale backward compatibility
SCALE = {
    ("primus", False): (6.585, 5.905, 4.032, 4.032),
    ("resencl", False): (29.93, 33.03, 86.04, 99.57),
    ("spectre", True): (1.383, 1.124, 0.756, 0.756),
    ("primus", True): (1.383, 1.124, 0.756, 0.756),
    ("resencl", True): (0.956, 0.667, 0.468, 0.385),
}

DATASET_CATS = {
    "mood_brain": ["normal"] + [f"abnormal/{c}" for c in ("animals", "pixelshuffle", "remove", "toy", "toy_harder")],
    "bhsd": ["normal"] + [f"abnormal/{c}" for c in ("epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural")],
    "autopet": ["normal"] + [f"abnormal/{c}" for c in ("small_burden", "medium_burden", "large_burden")],
    "lidc": ["normal"] + [f"abnormal/{c}" for c in ("small_nodule", "medium_nodule", "large_nodule")],
    "picai": ["normal"] + [f"abnormal/isup{g}" for g in (2, 3, 4, 5)],
    "pants": ["normal"] + [f"abnormal/{c}" for c in ("small_tumor", "medium_tumor", "large_tumor")],
    "ctrate": ["normal"] + [f"abnormal/{c}" for c in ("nodule_mass", "linear_fibrosis", "ggo", "consolidation", "emphysema_airway", "pleural")],
}
DATASET_CATS |= {
    v: DATASET_CATS[v.split("_")[0]]
    for v in (
        "picai_v3",
        "picai_adc",
        "picai_hbv",
        "picai_mm",
        "autopet_pet",
        "autopet_mm",
        "pants_crop",
        "ctrate_cavity",
        "ctrate_cavity_w0",
        "ctrate_lung",
        "ctrate_lung_w0",
        "ctrate_hemi",
        "ctrate_hemi_intact",
        "ctrate_hemi_intact_w150",
        "ctrate_hemi_bilateral",
    )
}
# MOOD Abdomen (CT): abnormal volumes without a pixel label have no label file and are scored at sample level only
DATASET_CATS["mood_abdom"] = ["normal"] + [
    f"abnormal/{c}"
    for c in (
        "toy", "toy_harder", "pixelshuffle", "remove", "animals", "animals_inflated", "animals_hull",
        "bq", "cze", "gs", "impl_ball", "impl_hearth", "impl_hip", "impl_other", "impl_ws", "med_other",
    )
]
MEDICAL_CATS = ("bq", "cze", "gs", "impl_ball", "impl_hearth", "impl_hip", "impl_other", "impl_ws", "med_other")
CATS = DATASET_CATS["mood_brain"]

BASE_CLINICAL_DATASETS = ("mood_abdom", "bhsd", "autopet", "lidc", "picai", "picai_v3", "pants", "ctrate")
VARIANT_DATASETS = ("picai_adc", "picai_hbv", "picai_mm", "autopet_pet", "autopet_mm", "pants_crop")
CTRATE_VARIANT_DATASETS = (
    "ctrate_cavity",
    "ctrate_cavity_w0",
    "ctrate_lung",
    "ctrate_lung_w0",
    "ctrate_hemi",
    "ctrate_hemi_intact",
    "ctrate_hemi_intact_w150",
    "ctrate_hemi_bilateral",
)

QUIET = {"pre_processor": False, "post_processor": False, "evaluator": False, "visualizer": False}
SCRATCH = {
    "encoder_name": "residual_unet",
    "encoder_config": {
        "n_stages": 4,
        "features_per_stage": [32, 64, 128, 256],
        "kernel_sizes": [3, 3, 3, 3],
        "strides": [1, 2, 2, 2],
        "n_blocks_per_stage": [1, 1, 1, 1],
        "n_conv_per_stage_decoder": [1, 1, 1, 1],
    },
}

VAL_TASKS = ("blend", "sink", "source", "intensity")


def _detect_input_channels(cache: Path) -> int:
    """Detect input channel count from the first cached training volume (3D -> 1, 4D -> C)."""
    train_dir = cache / "train"
    if not train_dir.is_dir():
        return 1
    for p in sorted(train_dir.glob("*.npy")):
        if p.name.startswith(("cache_volumetric_", "cache_2d_volumetric_")):
            continue
        arr = np.load(p, mmap_mode="r")
        if arr.ndim == 4 and arr.shape[0] <= 8:
            return int(arr.shape[0])
        return 1
    return 1


def _calibrated_scale_path() -> Path:
    cf_suf = f"_cf{CHANNEL_FUSION}" if CHANNEL_FUSION != "stem" else ""
    res_tag = format_resolution_tag(SIZE)
    name = (
        f"{DATASET}_{res_tag}_{ENCODER}{'_randinit' * RANDOM_INIT}"
        f"_ori{INPUT_ORIENTATION}_ov{SPECTRE_OVERLAP}_ch{INPUT_CHANNELS}{cf_suf}.json"
    )
    return OUT / "_scale_cache" / name


def _resolve_encoder_checkpoint(encoder: str) -> str | None:
    """Lazily resolve local override, OPENMOOD_PRETRAINED_DIR, or Hugging Face checkpoint."""
    if encoder == "primus":
        explicit = PRIMUS or os.environ.get("OPENMOOD_PRIMUS") or os.environ.get("MOOD3D_PRIMUS")
        local_name = "small_primus.pth"
    elif encoder == "resencl":
        explicit = RESENC or os.environ.get("OPENMOOD_RESENC") or os.environ.get("MOOD3D_RESENC")
        local_name = "small_resencL.pth"
    else:
        return None
    if explicit:
        return str(explicit)
    pretrained_dir = os.environ.get("OPENMOOD_PRETRAINED_DIR")
    if pretrained_dir:
        candidate = Path(pretrained_dir) / local_name
        if candidate.is_file():
            return str(candidate)
    repo_id, filename = ENCODER_HF_SPECS[encoder]
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename)


def _get_or_compute_calibrated_scale(cache: Path) -> dict[str, float]:
    """Compute or load per-layer feature_scale factors so every layer has unit empirical std."""
    cache_json = _calibrated_scale_path()
    if cache_json.exists():
        return {k: float(v) for k, v in json.loads(cache_json.read_text()).items()}

    cfg: dict[str, Any] = {}
    if RANDOM_INIT:
        cfg |= {"pretrained_path": None, "freeze": True}
        if ENCODER == "primus":
            cfg["input_shape"] = SIZE
    elif ENCODER == "primus":
        cfg |= {"pretrained_path": _resolve_encoder_checkpoint("primus"), "input_shape": SIZE}
    elif ENCODER == "resencl":
        cfg |= {"pretrained_path": _resolve_encoder_checkpoint("resencl")}
    if INPUT_ORIENTATION == "zyx":
        cfg["transpose_zyx"] = True
    if ENCODER == "spectre" and SPECTRE_OVERLAP > 0:
        cfg["z_overlap"] = SPECTRE_OVERLAP
    if CHANNEL_FUSION != "stem":
        cfg["channel_fusion"] = CHANNEL_FUSION
    cfg |= {"name": ENCODER, "input_channels": INPUT_CHANNELS, "output_channels": 512, "aggregation": "3d"}
    if ENCODER == "primus":
        cfg["aggregation"] = "none"

    encoder = build_medical_encoder(type("Config", (), cfg)())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = encoder.to(device).eval()

    ds = Numpy3dVolumetricDataset(cache / "train", split="train", file_pattern="*.npy", caching=False)
    n_probe = min(len(ds), 32)
    vols = [ds[i].image for i in range(n_probe)]
    scales = calibrate_encoder_feature_scale(encoder, vols)

    cache_json.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=cache_json.parent, delete=False, suffix=".tmp") as tmp:
        json.dump(scales, tmp, indent=2)
        tmp_path = Path(tmp.name)
    tmp_path.replace(cache_json)
    return scales


_CALIBRATED_SCALE: dict[str, float] | None = None


def enc() -> dict[str, Any]:
    """Encoder-slot kwargs for the selected pretrained/calibrated encoder."""
    cfg: dict[str, Any] = {}
    if RANDOM_INIT:
        cfg = {"pretrained_path": None, "freeze": True}
        if ENCODER == "primus":
            cfg["input_shape"] = SIZE
    elif ENCODER == "primus":
        cfg = {"pretrained_path": _resolve_encoder_checkpoint("primus"), "input_shape": SIZE}
    elif ENCODER == "resencl":
        cfg = {"pretrained_path": _resolve_encoder_checkpoint("resencl")}
    if INPUT_ORIENTATION == "zyx":
        cfg = {**cfg, "transpose_zyx": True}
    if ENCODER == "spectre" and SPECTRE_OVERLAP > 0:
        cfg = {**cfg, "z_overlap": SPECTRE_OVERLAP}
    if CHANNEL_FUSION != "stem":
        cfg = {**cfg, "channel_fusion": CHANNEL_FUSION}
    if CALIBRATE_SCALE and _CALIBRATED_SCALE:
        cfg = {**cfg, "feature_scale": dict(_CALIBRATED_SCALE)}
    elif MATCH_SCALE and (ENCODER, RANDOM_INIT) in SCALE:
        f = SCALE[ENCODER, RANDOM_INIT]
        cfg = {**cfg, "feature_scale": {"layer1": f[0], "layer2": f[1], "layer3": f[2], "layer4": f[3], "layer0": f[2]}}
    return {"encoder_name": ENCODER, "input_channels": INPUT_CHANNELS, "encoder_config": cfg}


METHODS = {
    "atlas_zscore3d": (lambda: M.AtlasZScore3D(input_channels=INPUT_CHANNELS, **QUIET), 1),
    "slice_dinov2_patchcore": (lambda: M.SliceDINOv2PatchCore(input_channels=INPUT_CHANNELS, pretrained=True, **QUIET), 1),
    "slice_dinov2_triplanar": (
        lambda: M.SliceDINOv2PatchCore(input_channels=INPUT_CHANNELS, pretrained=True, triplanar=True, **QUIET),
        1,
    ),
    "patchcore3d": (lambda: M.Patchcore3D(output_channels=0, max_tokens_per_volume=BANK_TOKENS, **enc(), **QUIET), 1),
    "padim3d": (
        lambda: M.Padim(layers=["layer1", "layer2", "layer3"], n_features=216 if ENCODER == "resencl" else 550, **enc(), **QUIET),
        1,
    ),
    "dfm3d": (lambda: M.Dfm(layer="layer3", **enc(), **QUIET), 1),
    "dfkde3d": (lambda: M.Dfkde(layers=("layer4",) if ENCODER == "resencl" else ("layer3",), **enc(), **QUIET), 1),
    "fre3d": (lambda: M.Fre(layer="layer3", **enc(), **QUIET), 5),
    "cfa3d": (lambda: M.Cfa(**enc(), **QUIET), 10),
    "fastflow3d": (lambda: M.Fastflow(input_size=SIZE, lr=2e-4, **enc(), **QUIET), 20),
    "supersimplenet3d": (
        lambda: M.Supersimplenet(
            layers=["layer2", "layer3"],
            noise_std=0.3
            if (MATCH_SCALE or CALIBRATE_SCALE)
            else {"resencl": 0.13 if RANDOM_INIT else 0.002, "primus": 1.8 if RANDOM_INIT else 0.3}.get(ENCODER, 0.3),
            **enc(),
            **QUIET,
        ),
        20,
    ),
    "csflow3d": (lambda: M.Csflow(cross_conv_hidden_channels=256, **enc(), **QUIET), 40),
    "cflow3d": (
        lambda: M.Cflow(layers=("layer2", "layer3", "layer4") if ENCODER == "resencl" else ("layer1", "layer2", "layer3"), **enc(), **QUIET),
        5,
    ),
    "stfpm3d": (lambda: M.Stfpm(layers=("layer1", "layer2", "layer3"), **enc(), **QUIET), 20),
    "reverse_distillation3d": (lambda: M.ReverseDistillation(layers=("layer1", "layer2", "layer3"), **enc(), **QUIET), 20),
    "efficientad3d": (lambda: M.EfficientAd(imagenet_dir=RAW / "imagenette", **enc(), **QUIET), 5),
    "uninet3d": (lambda: M.UniNet(**enc(), **QUIET), 10),
    "ganomaly3d": (lambda: M.Ganomaly(batch_size=1, **enc(), **QUIET), 10),
    "sadm3d": (lambda: M.Sadm(**enc(), **QUIET), 6),
    "draem3d": (lambda: M.Draem(dtd_dir=RAW / "dtd", **enc(), **QUIET), 6),
    "dsr3d": (lambda: M.Dsr(**enc(), **QUIET), 12),
    "cddpm3d": (lambda: M.Cddpm(in_channels=INPUT_CHANNELS, **QUIET), 30),
    "cddpm3d_128": (lambda: M.Cddpm(test_timestep=617, in_channels=INPUT_CHANNELS, **QUIET), 30),
    **{
        f"reconae_{t}": ((lambda t=t: M.ReconAE(model_type=t, input_size=SIZE, in_channels=INPUT_CHANNELS, **QUIET)), 5)
        for t in ("ae", "vae", "constrained", "memae", "dae", "cevae")
    },
    **{
        f"selfsupad_{t}": ((lambda t=t: M.SelfSupAD(aug_type=t, in_channels=INPUT_CHANNELS, **QUIET)), 5)
        for t in ("cutpaste", "fpi", "pii", "nsa")
    },
    **{f"manytasks3d_fold{k}": (lambda: M.ManyTasks(**QUIET), 2000) for k in range(5)},
    "manytasks3d_1fold_matched": (lambda: M.ManyTasks(**QUIET), 20),
    "manytasks3d": (lambda: ManyTasksModel(num_networks=5), 0),
    "draem3d_scratch": (lambda: M.Draem(dtd_dir=RAW / "dtd", input_channels=INPUT_CHANNELS, **SCRATCH, **QUIET), 20),
    "sadm3d_scratch": (lambda: M.Sadm(input_channels=INPUT_CHANNELS, **SCRATCH, **QUIET), 20),
    "ganomaly3d_scratch": (lambda: M.Ganomaly(batch_size=1, input_size=SIZE, input_channels=INPUT_CHANNELS, **QUIET), 20),
    "dsr3d_scratch": (lambda: M.Dsr(input_channels=INPUT_CHANNELS, spatial_dims=3, **QUIET), 20),
}
OWN_NETWORK = ("cddpm", "reconae", "selfsupad", "manytasks", "atlas_zscore3d", "slice_dinov2")
ENCODER_METHODS = [m for m in METHODS if not m.startswith(OWN_NETWORK) and not m.endswith("_scratch")]
INPUT_SIZE = {"cddpm3d": (64, 64, 64)}


class _ExternalModuleWrapper(AnomalibModule):
    """Wrap an external nn.Module custom 3D AD model cleanly inside Lightning's Engine loop."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__(pre_processor=False, post_processor=False, evaluator=False, visualizer=False)
        self.model = inner
        self._has_fit = hasattr(inner, "fit") and callable(inner.fit)
        self._fitted = False
        self._trainable = [p for p in inner.parameters() if p.requires_grad]

    def configure_optimizers(self):
        if self._trainable and not self._has_fit:
            return [torch.optim.Adam(self._trainable, lr=1e-4)], []
        return None

    def training_step(self, batch, *args, **kwargs):
        del args, kwargs
        out = self.model(batch.image)
        if isinstance(out, torch.Tensor) and out.ndim == 0 and out.requires_grad:
            return {"loss": out}
        return torch.tensor(0.0, requires_grad=bool(self._trainable), device=self.device)

    def validation_step(self, batch, *args, **kwargs):
        del args, kwargs
        pred = self.model(batch.image)
        return batch.update(**pred._asdict())

    def fit(self) -> None:
        if self._has_fit and not self._fitted:
            self.model.fit()
            self._fitted = True

    def on_validation_start(self) -> None:
        self.fit()

    def on_fit_end(self) -> None:
        self.fit()

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        return {"gradient_clip_val": 0, "num_sanity_val_steps": 0, "max_epochs": 1 if self._has_fit else 5}

    @property
    def learning_type(self) -> LearningType:
        return LearningType.ONE_CLASS


def _build_method(name: str) -> tuple[AnomalibModule | torch.nn.Module, int]:
    if MODEL_SPEC:
        custom = load_custom_model(MODEL_SPEC, input_channels=INPUT_CHANNELS, input_size=SIZE)
        mod = custom if isinstance(custom, AnomalibModule) else _ExternalModuleWrapper(custom)
        return mod, mod.trainer_arguments.get("max_epochs", 5) if hasattr(mod, "trainer_arguments") else 5
    reg = get_registered_models()
    if name in reg:
        spec = reg[name]
        try:
            custom = spec.builder(input_channels=INPUT_CHANNELS, input_size=SIZE)
        except TypeError:
            custom = spec.builder()
        mod = custom if isinstance(custom, AnomalibModule) else _ExternalModuleWrapper(custom)
        return mod, spec.default_epochs
    if name in BUILTIN_PLUGINS:
        plugin_spec, default_epochs = BUILTIN_PLUGINS[name]
        custom = load_custom_model(plugin_spec, input_channels=INPUT_CHANNELS, input_size=SIZE)
        mod = custom if isinstance(custom, AnomalibModule) else _ExternalModuleWrapper(custom)
        epochs = mod.trainer_arguments.get("max_epochs", default_epochs) if hasattr(mod, "trainer_arguments") else default_epochs
        return mod, epochs
    if name not in METHODS:
        msg = f"Unknown method {name!r}; expected one of {sorted(list(METHODS) + list(BUILTIN_PLUGINS))} or registered plugin."
        raise ValueError(msg)
    builder, epochs = METHODS[name]
    return builder(), epochs


def cache_dir(smooth: float | None = None, train_smooth: float | None = None) -> Path:
    suffix = (f"_smooth{smooth}" if smooth else "") + (f"_trainsmooth{train_smooth}" if train_smooth else "")
    res_tag = format_resolution_tag(SIZE)
    if DATASET == "mood_brain":
        return DATA / f"mood_brain_{res_tag}{suffix}_v2"
    return DATA / f"{DATASET}_{res_tag}{suffix}"


def _prepare_one(job: tuple[str, str, bool, float | None, tuple[int, int, int]]) -> None:
    src, dst, is_mask, smooth, size = job
    a = torch.from_numpy(np.asarray(nib.load(src).dataobj).astype(np.float32))
    if is_mask:
        out = F.interpolate((a > 0)[None, None].float(), size=size, mode="trilinear", align_corners=True)[0, 0]
        out = (out > 0.5).numpy().astype(np.uint8)
    else:
        steps = ([VolumetricResize3D(size)] if tuple(a.shape) != size else []) + [ZeroBackground()]
        steps += [partial(_smooth, sigma=smooth)] if smooth else []
        out = Compose(steps)(a[None])[0].numpy().astype(np.float16)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(f".{dst_p.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.save(f, out)
        tmp.replace(dst_p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def prepare(
    smooth: float | None = None,
    workers: int = 12,
    train_smooth: float | None = None,
    overwrite: bool = False,
) -> None:
    """Explicit dataset preparation dispatch; never silently falls back to MOOD Brain."""
    if DATASET in BASE_CLINICAL_DATASETS:
        from anomalib.benchmark3d import prepare as prepare_datasets

        prepare_datasets.prepare_dataset(
            DATASET,
            RAW,
            cache_dir(smooth, train_smooth),
            SIZE,
            workers,
            overwrite=overwrite,
            smooth=smooth,
            train_smooth=train_smooth,
        )
        return

    if DATASET in VARIANT_DATASETS:
        from anomalib.benchmark3d import prepare as prepare_datasets
        from anomalib.benchmark3d import variants as prepare_variants

        res_tag = format_resolution_tag(SIZE)
        src_base = {
            "picai_adc": "picai",
            "picai_hbv": "picai",
            "picai_mm": "picai_v3" if (DATA / f"picai_v3_{res_tag}").exists() else "picai",
            "autopet_pet": "autopet",
            "autopet_mm": "autopet",
            "pants_crop": "pants",
        }[DATASET]
        base_cache = DATA / f"{src_base}_{res_tag}"
        if not (base_cache / ".prepare.done").exists() and not (base_cache / "train").is_dir():
            prepare_datasets.prepare_dataset(src_base, RAW, base_cache, SIZE, workers, overwrite=overwrite)
        prepare_variants.prepare_variant(DATASET, base_cache, cache_dir(None), RAW, workers, size=SIZE)
        return

    if DATASET in CTRATE_VARIANT_DATASETS:
        from anomalib.benchmark3d import ctrate_variants
        from anomalib.benchmark3d import prepare as prepare_datasets

        res_tag = format_resolution_tag(SIZE)
        base_cache = DATA / f"ctrate_{res_tag}"
        if not (base_cache / "split_manifest.json").exists():
            prepare_datasets.prepare_dataset("ctrate", RAW, base_cache, SIZE, workers, overwrite=overwrite)
        if DATASET == "ctrate_hemi_bilateral":
            mode = "hemi_bilateral"
        elif DATASET in ("ctrate_hemi_intact", "ctrate_hemi_intact_w150"):
            mode = "hemi_intact"
        else:
            mode = "all"
        ctrate_variants.prepare_ctrate_variants(DATA, RAW, workers=workers, mode=mode, size=SIZE)
        return

    if DATASET != "mood_brain":
        msg = f"Unsupported dataset {DATASET!r}"
        raise ValueError(msg)

    from anomalib.benchmark3d import prepare as prepare_datasets

    prepare_datasets.download_mood_brain(RAW)
    cache = cache_dir(smooth, train_smooth)
    (cache / ".prepare.done").unlink(missing_ok=True)
    jobs = [
        (str(p), str(cache / "train" / p.name.replace(".nii.gz", ".npy")), False, train_smooth or smooth, SIZE)
        for p in sorted((RAW / "mood_brain_train").glob("*.nii.gz"))
    ]
    for kind in ("imgs", "labels"):
        for p in sorted((RAW / "mood_brain_test" / kind).rglob("*.nii.gz")):
            rel = p.relative_to(RAW / "mood_brain_test").with_suffix("").with_suffix(".npy")
            jobs.append((str(p), str(cache / "test" / rel), kind == "labels", smooth, SIZE))
    if not overwrite:
        jobs = [j for j in jobs if not Path(j[1]).exists()]
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_prepare_one, jobs, chunksize=4)):
            if i % 100 == 0:
                print(f"  prepared {i}/{len(jobs)} into {cache}", flush=True)
    prepare_datasets._atomic_write_text(cache / ".prepare.done", json.dumps({"dataset": "mood_brain", "size": list(SIZE)}))


def _fg_roi(img_np: np.ndarray) -> np.ndarray:
    """Dataset-specific foreground tissue ROI mask supporting both ``(D, H, W)`` and ``(C, D, H, W)``."""
    fg = (img_np > 0).any(axis=0) if img_np.ndim == 4 else (img_np > 0)
    base = DATASET.split("_")[0]
    scale = min(fg.shape) / 128.0
    if DATASET in ("ctrate_cavity", "ctrate_cavity_w0", "ctrate_lung", "ctrate_lung_w0", "ctrate_hemi"):
        return fg
    if base == "pants":
        return ndimage.binary_erosion(fg, iterations=max(1, round(1 * scale)))
    if base == "picai":
        return ndimage.binary_erosion(fg, iterations=max(1, round(2 * scale)))
    iters = 2 if base in ("bhsd", "autopet", "lidc", "ctrate") else 8
    return ndimage.binary_fill_holes(ndimage.binary_dilation(fg, iterations=max(1, round(iters * scale))))


def _auroc_dict(labels: np.ndarray, cats: np.ndarray, values: np.ndarray, prefix: str = "") -> dict[str, float]:
    ops = compute_sample_operating_points(labels, values)
    res = {
        f"sample_auroc{prefix}": float(roc_auc_score(labels, values)),
        f"sample_ap{prefix}": float(average_precision_score(labels, values)),
        f"sample_sens_at_90spec{prefix}": ops["sens_at_90spec"],
        f"sample_fpr_at_95sens{prefix}": ops["fpr_at_95sens"],
    }
    for cat in CATS[1:]:
        sel = (cats == "normal") | (cats == cat)
        if sel.any() and len(np.unique(labels[sel])) == 2:
            res[f"auroc{prefix}_{cat.split('/')[1]}"] = float(roc_auc_score(labels[sel], values[sel]))
    return res


def _to_image_tensor(arr: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(arr.astype(np.float32))
    return t if t.ndim == 4 else t[None]


def _predict_amap_and_score(model: torch.nn.Module, x_cuda: torch.Tensor) -> tuple[np.ndarray, float]:
    pred = model(x_cuda)
    amap = pred.anomaly_map
    if amap.ndim == 4:
        amap = amap[:, None]
    if amap.ndim != 5:
        msg = f"anomaly map is not 3D: {tuple(pred.anomaly_map.shape)}"
        raise ValueError(msg)
    if amap.shape[-3:] != SIZE:
        amap = F.interpolate(amap.float(), size=SIZE, mode="trilinear", align_corners=False)
    amap_np = amap[0, 0].float().cpu().numpy()
    if pred.pred_score.numel() != 1:
        msg = f"pred_score has shape {tuple(pred.pred_score.shape)}, expected one value per volume"
        raise ValueError(msg)
    return amap_np, float(pred.pred_score.item())


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    out: Path,
    cache: Path,
    per_cat: int | None = None,
    size: tuple[int, int, int] | None = None,
    smooth: float | None = None,
    keep_background: bool = False,
) -> dict[str, Any]:
    """Evaluate held-out validation normals first (for z-calibration), then stream full test set."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    sw_roi = SLIDING_WINDOW_ROI or tuple(min(s, 128) for s in SIZE)
    infer_model: torch.nn.Module = SlidingWindowInferer3D(model, roi_size=sw_roi) if SLIDING_WINDOW else model

    # 1. Held-out training validation volumes FIRST -> fit NormalTemplateCalibrator
    calibrator = NormalTemplateCalibrator(SIZE)
    heldout, heldout_fg, heldout_files = [], [], []
    try:
        ds_val = Numpy3dVolumetricDataset(
            cache / "train",
            split="val",
            file_pattern="*.npy",
            caching=False,
            augmentations=_transforms(size, smooth, keep_background),
        )
        for i in range(min(len(ds_val), per_cat or len(ds_val))):
            item = ds_val[i]
            amap_np, score_native = _predict_amap_and_score(infer_model, item.image[None].to(device))
            head = _fg_roi(item.image.numpy())
            if head.shape != SIZE:
                head = F.interpolate(torch.from_numpy(head)[None, None].float(), size=SIZE)[0, 0].numpy() > 0.5
            calibrator.update(amap_np, head)
            heldout.append(score_native)
            heldout_fg.append(float(amap_np[head].max() if head.any() else amap_np.max()))
            heldout_files.append(Path(item.image_path).name)
    except FileNotFoundError:
        pass
    calibrator.finalize()

    # 2. Stream test set once through ExactVoxelEvaluator, FROCEvaluator, MoodObjectEvaluator, multiscale & zcal scorers
    n_vox = SIZE[0] * SIZE[1] * SIZE[2]
    voxels = torch.randperm(n_vox, generator=torch.Generator().manual_seed(0))[: n_vox // 100]
    exact_vox = ExactVoxelEvaluator(CATS)
    froc_eval = FROCEvaluator()
    mood_obj_eval = MoodObjectEvaluator(
        thresholds=calibrator.suggest_thresholds(),
        min_component_voxels=scaled_min_component_voxels(SIZE),
    )

    scores: list[float] = []
    scores_fg: list[float] = []
    scores_fg_top100: list[float] = []
    scores_fg_p999: list[float] = []
    scores_fg_smooth: list[float] = []
    scores_fg_zcal: list[float] = []
    labels: list[int] = []
    cats: list[str] = []
    files: list[str] = []
    maps_1pct: list[torch.Tensor] = []
    masks_1pct: list[torch.Tensor] = []
    examples: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    latencies_ms: list[float] = []
    labelled: list[bool] = []
    unl: dict[str, np.ndarray] = {}  # maps of unannotated medical cases (MOOD Abdomen)

    for cat in CATS:
        ds = Numpy3dVolumetricDataset(
            cache / "test/imgs" / cat,
            split="full",
            file_pattern="*.npy",
            caching=False,
            augmentations=_transforms(size, smooth, keep_background),
        )
        for i in range(min(len(ds), per_cat or len(ds))):
            item = ds[i]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            amap_np, score_native = _predict_amap_and_score(infer_model, item.image[None].to(device))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

            if (os.environ.get("OPENMOOD_SAVE_MAPS") or os.environ.get("MOOD3D_SAVE_MAPS")) == "1":
                (out / "maps" / cat).mkdir(parents=True, exist_ok=True)
                np.save(out / "maps" / cat / Path(item.image_path).name, amap_np.astype(np.float32))

            lab_path = Path(item.image_path.replace("/imgs/", "/labels/"))
            # only MOOD Abdomen has abnormal volumes without a pixel label; anywhere else a missing label is an error
            has_lab = lab_path.exists() or not (DATASET == "mood_abdom" and cat != "normal")
            mask_np = np.load(lab_path).astype(bool) if has_lab else np.zeros(SIZE, bool)
            labelled.append(has_lab)
            if DATASET == "mood_abdom" and cat.split("/")[-1] in MEDICAL_CATS and not has_lab:
                # sign*log1p is monotone (voxel AP unchanged up to float16 ties) and keeps CS-Flow maps in float16 range
                a = amap_np.astype(np.float64)
                unl[f"{cat}/{Path(item.image_path).name}"] = (np.sign(a) * np.log1p(np.abs(a))).astype(np.float16)
            head = _fg_roi(item.image.numpy())
            if head.shape != SIZE:
                head = F.interpolate(torch.from_numpy(head)[None, None].float(), size=SIZE)[0, 0].numpy() > 0.5

            ms = compute_multiscale_scores(amap_np, head)
            amap_z = calibrator.transform(amap_np)
            z_max = float(amap_z[head].max() if head.any() else amap_z.max())

            scores.append(score_native)
            scores_fg.append(ms["fg_max"])
            scores_fg_top100.append(ms["fg_top100"])
            scores_fg_p999.append(ms["fg_p999"])
            scores_fg_smooth.append(ms["fg_smooth_max"])
            scores_fg_zcal.append(z_max)
            labels.append(int(cat != "normal"))
            cats.append(cat)
            files.append(Path(item.image_path).name)

            if has_lab:  # voxel-level metrics only on volumes with a pixel label
                exact_vox.add(amap_np, mask_np, cat)
                froc_eval.add(amap_np, mask_np, head)
                mood_obj_eval.add(amap_np, mask_np)

            amap_t = torch.from_numpy(amap_np)
            mask_t = torch.from_numpy(mask_np)
            maps_1pct.append(amap_t.flatten()[voxels])
            masks_1pct.append(mask_t.flatten()[voxels])
            if i == 0:
                ex = [item.image[0], amap_t, mask_t.float()]
                if max(SIZE) > 128:
                    ex = [F.interpolate(t[None, None].float(), size=(128,) * 3, mode="trilinear")[0, 0] for t in ex]
                examples[cat] = (ex[0].half().numpy(), ex[1].numpy(), ex[2].numpy() > 0.5)
        print(f"  evaluated {cat}", flush=True)

    np.savez_compressed(
        out / "examples.npz",
        **{f"{k}__{c.replace('/', '_')}": t for c, ex in examples.items() for k, t in zip(("img", "map", "mask"), ex, strict=True)},
    )
    np.savez_compressed(
        out / "voxels.npz",
        maps=torch.stack(maps_1pct).numpy(),
        masks=torch.stack(masks_1pct).numpy(),
        labelled=np.array(labelled),
    )
    if unl:  # for scoring them once they are annotated
        np.savez_compressed(out / "maps_medical_unlabelled.npz", **unl)

    scores_payload = {
        "scores": scores,
        "scores_fg": scores_fg,
        "scores_fg_top100": scores_fg_top100,
        "scores_fg_p999": scores_fg_p999,
        "scores_fg_smooth": scores_fg_smooth,
        "scores_fg_zcal": scores_fg_zcal,
        "labels": labels,
        "cats": cats,
        "files": files,
        "heldout": heldout,
        "heldout_fg": heldout_fg,
        "heldout_files": heldout_files,
        "pixel_labelled": labelled,
    }

    labels_arr = np.array(labels)
    cats_arr = np.array(cats)
    res: dict[str, Any] = {}
    res |= _auroc_dict(labels_arr, cats_arr, np.array(scores), prefix="")
    res |= _auroc_dict(labels_arr, cats_arr, np.array(scores_fg), prefix="_fg")
    res["sample_auroc_fg_top100"] = float(roc_auc_score(labels_arr, np.array(scores_fg_top100)))
    res["sample_auroc_fg_p999"] = float(roc_auc_score(labels_arr, np.array(scores_fg_p999)))
    res["sample_auroc_fg_smooth"] = float(roc_auc_score(labels_arr, np.array(scores_fg_smooth)))
    zcal_arr = np.array(scores_fg_zcal)
    zcal_ops = compute_sample_operating_points(labels_arr, zcal_arr)
    res["sample_auroc_fg_zcal"] = float(roc_auc_score(labels_arr, zcal_arr))
    res["sample_ap_fg_zcal"] = float(average_precision_score(labels_arr, zcal_arr))
    res["sample_sens_at_90spec_fg_zcal"] = zcal_ops["sens_at_90spec"]
    res["sample_fpr_at_95sens_fg_zcal"] = zcal_ops["fpr_at_95sens"]

    vox_metrics = exact_vox.compute()
    froc_metrics = froc_eval.compute(max_dice_thr=vox_metrics.get("max_dice_thr"))
    mood_obj_metrics = mood_obj_eval.compute()
    res |= vox_metrics
    res |= froc_metrics
    res |= mood_obj_metrics
    res["ms_per_vol"] = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    if DATASET == "mood_abdom":
        synth7_cats = ("toy", "toy_harder", "pixelshuffle", "remove", "animals", "animals_inflated", "animals_hull")
        mood5_cats = ("toy", "toy_harder", "pixelshuffle", "remove", "animals")
        s7_aps = [
            res[f"voxel_ap_{c}"]
            for c in synth7_cats
            if f"voxel_ap_{c}" in res and np.isfinite(res[f"voxel_ap_{c}"])
        ]
        m5_aps = [
            res[f"voxel_ap_{c}"]
            for c in mood5_cats
            if f"voxel_ap_{c}" in res and np.isfinite(res[f"voxel_ap_{c}"])
        ]
        res["mood_abdom_synth_map"] = float(np.mean(s7_aps)) if s7_aps else float("nan")
        res["mood_abdom_mood5_map"] = float(np.mean(m5_aps)) if m5_aps else float("nan")
        res["mood_abdom_med_vap"] = exact_vox.compute_subset_pooled_ap(
            [f"abnormal/{c}" for c in MEDICAL_CATS],
            include_normal=True,
        )
        fg_arr = np.array(scores_fg)
        for g_key, g_cats in (
            ("synth7", [f"abnormal/{c}" for c in synth7_cats]),
            ("mood5", [f"abnormal/{c}" for c in mood5_cats]),
            ("med", [f"abnormal/{c}" for c in MEDICAL_CATS]),
        ):
            sel = (cats_arr == "normal") | np.isin(cats_arr, g_cats)
            if sel.any() and len(np.unique(labels_arr[sel])) == 2:
                res[f"mood_abdom_{g_key}_auroc_fg"] = float(roc_auc_score(labels_arr[sel], fg_arr[sel]))

    if any(f.endswith(("__L.npy", "__R.npy")) for f in files):
        bilat = aggregate_bilateral_scores(
            files,
            labels_arr,
            cats_arr,
            {"scores": scores, "scores_fg": scores_fg, "scores_fg_zcal": scores_fg_zcal},
        )
        scores_payload["bilateral_patient"] = bilat
        b_scores = bilat.get("scores", {})
        if "scores" in b_scores:
            res["bilateral_sample_auroc"] = b_scores["scores"]["sample_auroc"]
            res["bilateral_sample_ap"] = b_scores["scores"]["sample_ap"]
        if "scores_fg" in b_scores:
            res["bilateral_sample_auroc_fg"] = b_scores["scores_fg"]["sample_auroc"]
            res["bilateral_sample_ap_fg"] = b_scores["scores_fg"]["sample_ap"]
            res["bilateral_sample_sens_at_90spec_fg"] = b_scores["scores_fg"]["sample_sens_at_90spec"]
            res["bilateral_sample_fpr_at_95sens_fg"] = b_scores["scores_fg"]["sample_fpr_at_95sens"]
        if "scores_fg_zcal" in b_scores:
            res["bilateral_sample_auroc_fg_zcal"] = b_scores["scores_fg_zcal"]["sample_auroc"]
            res["bilateral_sample_ap_fg_zcal"] = b_scores["scores_fg_zcal"]["sample_ap"]

    (out / "scores.json").write_text(json.dumps(scores_payload))
    return res


def _smooth(x: torch.Tensor, sigma: float, keep_background: bool = False) -> torch.Tensor:
    out = ndimage.gaussian_filter(x.numpy(), (0, sigma, sigma, sigma))
    if keep_background:
        fg = ndimage.binary_fill_holes((x.numpy() > 0).any(axis=0))
        out *= fg[None]
    return torch.from_numpy(out)


def _transforms(size: tuple | None, smooth: float | None, keep_background: bool = False) -> Compose | None:
    steps = [VolumetricResize3D(size)] if size else []
    steps += [partial(_smooth, sigma=smooth, keep_background=keep_background)] if smooth else []
    return Compose(steps) if steps else None


def val_tasks() -> tuple[str, ...]:
    return INDEPENDENT_VAL_TASKS if VAL_SUITE == "independent" else VAL_TASKS


def val_root(n: int | None = None) -> Path:
    suf = f"_n{n}" if n else ""
    res_tag = format_resolution_tag(SIZE)
    base = f"mood_brain_{res_tag}_v2" if DATASET == "mood_brain" else f"{DATASET}_{res_tag}"
    tag = "_valsynth_v3" if VAL_SUITE == "independent" else "_valsynth"
    return DATA / f"{base}{tag}{suf}"


def _val_one(job: tuple) -> None:
    i, task, paths, root, suite, dataset_name = job
    global DATASET  # noqa: PLW0603
    DATASET = dataset_name
    arr = np.load(paths[i]).astype(np.float32)
    roi = _fg_roi(arr)

    if suite == "independent":
        if task == "normal":
            out_arr = arr
            label = np.zeros(roi.shape, dtype=bool)
        else:
            seed = 1000 * INDEPENDENT_VAL_TASKS.index(task) + i
            out_arr, label = generate_independent_val_anomaly(arr, roi, task, seed=seed)
    else:
        from anomalib.models.image.many_tasks import tasks as T  # noqa: N812

        x = arr if arr.ndim == 4 else arr[None]
        if x.shape[0] > 1:
            x = x[:1]
        mask = ndimage.binary_fill_holes(x[0] > 0)
        std = max(float(x[0][mask].std()) if mask.any() else float(x[0].std()), 1e-4)
        label = np.zeros(x.shape[1:], dtype=bool)
        if task != "normal":
            seed = 1000 * VAL_TASKS.index(task) + i
            np.random.seed(seed)

            def source() -> tuple:
                y = np.load(paths[(i + 1 + np.random.randint(len(paths) - 1)) % len(paths)]).astype(np.float32)
                y = y if y.ndim == 4 else y[None]
                if y.shape[0] > 1:
                    y = y[:1]
                m = ndimage.binary_fill_holes(y[0] > 0)
                return y / max(float(y[0][m].std()) if m.any() else float(y[0].std()), 1e-4), m

            kw = T.BRAIN_TASK_KWARGS
            t = {
                "blend": lambda: T.BasePatchBlendingTask(None, source, partial(T.poisson_image_editing, mix_gradients=True), **kw),
                "sink": lambda: T.BendSinkDeformationTask(None, **kw),
                "source": lambda: T.BendSourceDeformationTask(None, **kw),
                "intensity": lambda: T.SmoothIntensityChangeTask(None, **kw),
            }[task]()
            t.rng = np.random.default_rng(seed)
            t.anomaly_shape_maker.rect_maker.rng = np.random.default_rng(seed + 1)
            t.anomaly_shape_maker.ellip_maker.rng = np.random.default_rng(seed + 2)
            aug, lab = t(x / std, mask)
            keep = (aug == x / std) | ~mask[None]
            x, label = np.where(keep, x, aug * std).astype(np.float32), lab[0].astype(bool) & mask
        out_arr = x[0] if arr.ndim == 3 else x

    for kind, data_arr in (("imgs", out_arr.astype(np.float16)), ("labels", label.astype(np.uint8))):
        (root / kind / task).mkdir(parents=True, exist_ok=True)
        np.save(root / kind / task / Path(paths[i]).name, data_arr)


def prepare_val(workers: int, n: int | None = None) -> None:
    """Build synthetic validation set (method-independent v3 suite or legacy ManyTasks suite)."""
    ds = Numpy3dVolumetricDataset(cache_dir(None) / "train", split="val", file_pattern="*.npy", caching=False)
    paths = [str(p) for p in ds.samples.image_path][:n]
    tasks = ("normal", *val_tasks())
    root = val_root(n)
    jobs = [(i, t, paths, root, VAL_SUITE, DATASET) for i in range(len(paths)) for t in tasks]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_val_one, jobs))
    print(f"  {len(jobs)} validation volumes ({VAL_SUITE}) in {root}")


def load_val(smooth: float | None, size: tuple | None, smoke: bool, keep_background: bool = False) -> list:
    """Load validation volumes cleanly as float32 ``(C, D, H, W)`` without fp16 truncation."""
    vols, transform = [], _transforms(size, smooth, keep_background=keep_background)
    tasks = ("normal", *val_tasks())
    for t in tasks:
        for f in sorted((val_root(2 if smoke else None) / "imgs" / t).glob("*.npy")):
            img = _to_image_tensor(np.load(f))
            if transform:
                img = transform(img)
            head = _fg_roi(img.numpy())
            if head.shape != SIZE:
                head = F.interpolate(torch.from_numpy(head)[None, None].float(), size=SIZE)[0, 0].numpy() > 0.5
            vols.append((t, img.float(), torch.from_numpy(head)))
    return vols


@torch.no_grad()
def val_auroc(model: torch.nn.Module, vols: list) -> dict:
    """Compute ROC-AUC on the synthetic validation suite under ``VAL_SCORE_MODE``."""
    tasks = val_tasks()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s: dict[str, list[float]] = {t: [] for t in ("normal", *tasks)}
    for t, img, head in vols:
        amap_np, native_score = _predict_amap_and_score(model, img[None].float().to(device))
        if VAL_SCORE_MODE == "native":
            sc = native_score
        elif VAL_SCORE_MODE == "fg_top100":
            sc = compute_multiscale_scores(amap_np, head.numpy())["fg_top100"]
        else:
            sc = float(amap_np[head.numpy()].max() if head.any() else amap_np.max())
        s[t].append(sc)
    if not s["normal"] or not np.isfinite(sum(sum(v) for v in s.values())):
        return {"auroc": float("nan"), "scores": s}
    per = {t: float(roc_auc_score([0] * len(s["normal"]) + [1] * len(s[t]), s["normal"] + s[t])) for t in tasks if s[t]}
    return {"auroc": float(np.mean(list(per.values()))) if per else float("nan"), **{f"auroc_{t}": v for t, v in per.items()}, "scores": s}


class ValStop(Callback):
    """Early stopping on the synthetic validation set."""

    def __init__(self, vols: list, budget: int) -> None:
        self.vols, self.budget = vols, budget
        self.checks = sorted({max(1, round(budget * 2 ** (k / 2))) for k in range(-4, round(2 * np.log2(ES_CAP)) + 1)})
        self.history, self.best, self.best_state = [], (-1.0, 0), None

    def on_train_epoch_end(self, trainer, pl_module) -> None:  # noqa: ANN001
        epoch = trainer.current_epoch + 1
        if epoch not in self.checks:
            return
        modes = {m: m.training for m in pl_module.modules()}
        r = val_auroc(pl_module.model.eval(), self.vols)
        for m, mode in modes.items():
            m.train(mode)
        self.history.append({"epoch": epoch, **r})
        print(f"  validation after epoch {epoch}: auroc {r['auroc']:.4f}", flush=True)
        if r["auroc"] > self.best[0]:
            self.best = (r["auroc"], epoch)
            self.best_state = {k: v.detach().cpu().clone() for k, v in pl_module.state_dict().items()}
        if epoch >= self.budget and epoch >= 2 * self.best[1]:
            trainer.should_stop = True

    def on_train_end(self, trainer, pl_module) -> None:  # noqa: ANN001
        if self.best_state is not None:
            pl_module.load_state_dict(self.best_state)


def _resize_dynamic_buffers(module: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Pre-size DynamicBufferMixin registered empty buffers so checkpoint loads succeed."""
    mods = dict(module.named_modules())
    for full_key, tensor in state_dict.items():
        if "." in full_key:
            mod_name, attr = full_key.rsplit(".", 1)
            target = mods.get(mod_name)
        else:
            target, attr = module, full_key
        if target is not None and isinstance(target, DynamicBufferMixin) and attr in target._buffers:
            buf = target._buffers[attr]
            if buf is None or buf.shape != tensor.shape:
                target.register_buffer(attr, torch.empty_like(tensor))


def valscore(name: str, smooth: float | None) -> None:
    """Validation ROC-AUC of a saved checkpoint."""
    global INPUT_CHANNELS  # noqa: PLW0603
    cache = cache_dir(smooth)
    INPUT_CHANNELS = _detect_input_channels(cache if cache.exists() else cache_dir(None))
    strict = ENCODER == "primus" and name in ENCODER_METHODS
    torch.set_float32_matmul_precision("highest" if strict else "high")
    torch.backends.cudnn.allow_tf32 = not strict
    out = run_dir(False, smooth) / name
    model, _ = _build_method(name)
    ckpt = torch.load(next(out.rglob("*.ckpt")), map_location="cpu", weights_only=False)["state_dict"]
    _resize_dynamic_buffers(model, ckpt)
    model.load_state_dict(ckpt)
    many_tasks = name.startswith("manytasks3d")
    vols = load_val(smooth, INPUT_SIZE.get(name), False, keep_background=many_tasks)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = val_auroc(model.model.eval().to(device), vols)
    (out / "val.json").write_text(json.dumps(r))
    print(f"{out}: validation auroc {r['auroc']:.4f}", flush=True)


def run_dir(smoke: bool, smooth: float | None, train_smooth: float | None = None) -> Path:
    harmonisation = f"_trainsmooth{train_smooth}" if train_smooth else f"_smooth{smooth or 0}"
    base = OUT if DATASET == "mood_brain" else OUT / DATASET
    scale_suf = "_calscale" if CALIBRATE_SCALE else ("_scaled" if MATCH_SCALE else "")
    ori_suf = f"_ori{INPUT_ORIENTATION}" if INPUT_ORIENTATION != "ras" else ""
    ov_suf = f"_ov{SPECTRE_OVERLAP}" if SPECTRE_OVERLAP else ""
    cf_suf = f"_cf{CHANNEL_FUSION}" if CHANNEL_FUSION != "stem" else ""
    sw_suf = "_sw" if SLIDING_WINDOW else ""
    seed_suf = f"_s{SEED}" if SEED != 0 else ""
    bud_suf = f"_budget{EPOCH_FACTOR}x" if EPOCH_FACTOR != 1 else ""
    es_suf = f"_es{ES_CAP if ES_CAP != 16 else ''}" if EARLY_STOP else ""
    res_tag = format_resolution_tag(SIZE)
    name = f"{ENCODER}{res_tag}{harmonisation}{'_randinit' * RANDOM_INIT}{scale_suf}{ori_suf}{ov_suf}{cf_suf}{sw_suf}{seed_suf}{bud_suf}{es_suf}{TAG}"
    return base / ("smoke" if smoke else "runs") / name


def run(
    name: str,
    smoke: bool,
    smooth: float | None = None,
    precision: str = "32-true",
    train_smooth: float | None = None,
) -> None:
    global INPUT_CHANNELS, _CALIBRATED_SCALE  # noqa: PLW0603
    seed_everything(SEED, workers=True)

    strict = ENCODER == "primus" and name in ENCODER_METHODS
    torch.set_float32_matmul_precision("highest" if strict else "high")
    torch.backends.cudnn.allow_tf32 = not strict
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
        torch.backends.cuda.preferred_linalg_library("cusolver")

    many_tasks = name.startswith("manytasks3d")
    if train_smooth:
        cache, smooth_now = cache_dir(None, train_smooth), None
    elif cache_dir(smooth).exists() and not many_tasks:
        cache, smooth_now = cache_dir(smooth), None
    else:
        cache, smooth_now = cache_dir(None), smooth

    INPUT_CHANNELS = _detect_input_channels(cache)
    _CALIBRATED_SCALE = _get_or_compute_calibrated_scale(cache) if (CALIBRATE_SCALE and name in ENCODER_METHODS) else None

    out = run_dir(smoke, smooth, train_smooth) / name
    out.mkdir(parents=True, exist_ok=True)

    model, epochs = _build_method(name)
    epochs *= EPOCH_FACTOR
    budget, epochs = epochs, epochs * (ES_CAP if EARLY_STOP else 1)

    res: dict[str, Any] = {
        "method": MODEL_SPEC or name,
        "encoder": ENCODER if name in ENCODER_METHODS else "own",
        "resolution": list(SIZE),
        "resolution_str": format_resolution_display(SIZE),
        "size": SIZE[0],
        "input_channels": INPUT_CHANNELS,
        "smooth": None if train_smooth else smooth,
        "train_smooth": train_smooth,
        "precision": precision,
        "bank_tokens": BANK_TOKENS,
        "random_init": RANDOM_INIT,
        "match_scale": MATCH_SCALE,
        "calibrate_scale": CALIBRATE_SCALE,
        "input_orientation": INPUT_ORIENTATION,
        "spectre_overlap": SPECTRE_OVERLAP,
        "channel_fusion": CHANNEL_FUSION,
        "sliding_window": SLIDING_WINDOW,
        "sliding_window_roi": list(SLIDING_WINDOW_ROI) if SLIDING_WINDOW_ROI else None,
        "seed": SEED,
        "val_suite": VAL_SUITE,
        "val_score_mode": VAL_SCORE_MODE,
    }
    t0 = time.time()
    if name == "manytasks3d":
        folds = [out.parent / f"manytasks3d_fold{k}" for k in range(len(model.networks))]
        for network, fold in zip(model.networks, folds, strict=True):
            network.load_state_dict(torch.load(fold / "network.pt"))
        res |= {"epochs": 0, "train_s": sum(json.loads((f / "metrics.json").read_text())["train_s"] for f in folds)}
    else:
        n = min(epochs, 10) if smoke else epochs
        orig_ta = dict(getattr(model, "trainer_arguments", {}))
        args = {**orig_ta, "max_epochs": n, "check_val_every_n_epoch": orig_ta.get("check_val_every_n_epoch", n)}
        model.__class__ = type(type(model).__name__, (type(model),), {"trainer_arguments": property(lambda _: args)})
        if many_tasks:
            volumes = Numpy3dVolumetricDataset(
                cache / "train",
                split="train",
                file_pattern="*.npy",
                caching=False,
                augmentations=_transforms(None, smooth_now, keep_background=True),
            )
            fold_id = 0 if name == "manytasks3d_1fold_matched" else int(name.removeprefix("manytasks3d_fold"))
            train_ds, val_ds = fold_datasets(volumes, fold=fold_id)
            loader = partial(
                DataLoader,
                batch_size=MT_BATCH,
                num_workers=WORKERS,
                multiprocessing_context="fork",
                worker_init_fn=seed_manytasks_worker,
            )
            data = {"train_dataloaders": loader(train_ds, shuffle=True), "val_dataloaders": loader(val_ds)}
        else:
            data = {
                "datamodule": Numpy3D(
                    root=cache / "train",
                    train_file_pattern="*.npy",
                    eval_file_pattern="*.npy",
                    train_batch_size=1,
                    eval_batch_size=1,
                    num_workers=6,
                    mode="3d",
                    caching=False,
                    target_size=INPUT_SIZE.get(name),
                    train_augmentations=_transforms(None, smooth_now),
                    test_augmentations=_transforms(None, smooth_now),
                )
            }
        limits = {"limit_train_batches": 3, "limit_val_batches": 2} if smoke else {}
        logger = CSVLogger(out, name="log", version="")
        if EARLY_STOP and not val_root(2 if smoke else None).exists():
            prepare_val(WORKERS, 2 if smoke else None)
        stop = ValStop(load_val(smooth, INPUT_SIZE.get(name), smoke, keep_background=many_tasks), budget) if EARLY_STOP else None
        engine = Engine(
            default_root_dir=out,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            logger=logger,
            precision=precision,
            callbacks=([stop] if stop else [])
            + ([ModelCheckpoint(dirpath=out / "weights", save_top_k=0)] if DATASET == "mood_abdom" else [])
            or None,
            **limits,
        )
        engine.fit(model=model, **data)
        res |= {"epochs": args["max_epochs"], "train_s": round(time.time() - t0)}
        if stop:
            if ckpt := engine.trainer.checkpoint_callback.best_model_path:
                engine.trainer.save_checkpoint(ckpt)
            (out / "val.json").write_text(json.dumps(stop.history))
            res |= {
                "budget_epochs": budget,
                "best_epoch": stop.best[1],
                "val_auroc": stop.best[0],
                "stopped_epoch": stop.history[-1]["epoch"] if stop.history else None,
            }
        if many_tasks:
            torch.save(model.model.networks[0].state_dict(), out / "network.pt")
            res |= {
                "batch_size": MT_BATCH,
                "epochs": model.current_epoch,
                "best_step": model.best_step,
                "best_val_loss": model.best_val_loss,
            }
        model = model.model

    res["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else 0.0
    t0 = time.time()
    res |= evaluate(
        model,
        out,
        cache,
        per_cat=2 if smoke else None,
        size=INPUT_SIZE.get(name),
        smooth=smooth_now,
        keep_background=many_tasks,
    )
    res["eval_s"] = round(time.time() - t0)
    valscore_on = (os.environ.get("OPENMOOD_VALSCORE") or os.environ.get("MOOD3D_VALSCORE")) == "1"
    if not EARLY_STOP and not smoke and valscore_on and val_root().exists():
        vr = val_auroc(model.eval(), load_val(smooth, INPUT_SIZE.get(name), False, keep_background=many_tasks))
        (out / "val.json").write_text(json.dumps(vr))
        res["val_auroc"] = vr["auroc"]

    print(json.dumps(res, indent=2))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    drop_ckpt = (os.environ.get("OPENMOOD_DROP_CKPT") or os.environ.get("MOOD3D_DROP_CKPT")) == "1"
    if smoke or drop_ckpt:
        for ckpt in out.rglob("*.ckpt"):
            ckpt.unlink()


def queue(
    methods: list[str],
    smoke: bool,
    smooth: float | None,
    forward: list[str],
    train_smooth: float | None = None,
    timeout_s: int = 0,
) -> None:
    """Run methods one after another in subprocesses (GPU isolation); skips finished ones."""
    root = run_dir(smoke, smooth, train_smooth)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = Path(os.environ.get("OPENMOOD_LOCK") or os.environ.get("MOOD3D_LOCK") or str(OUT / "gpu.lock"))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for m in methods:
        if (root / m / "metrics.json").exists():
            continue
        with open(root / f"{m}.log", "w") as log, open(lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                code = subprocess.run(
                    [sys.executable, "-m", "anomalib.benchmark3d.runner", "run", m, *forward],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_s or None,
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        for ckpt in (root / m).rglob("*.ckpt"):
            ckpt.unlink()
        if (root / m / "metrics.json").exists():
            d = json.loads((root / m / "metrics.json").read_text())
            line = (
                f"{m} DONE res {d.get('resolution_str', d.get('size'))} "
                f"auroc_fg {d.get('sample_auroc_fg', d['sample_auroc']):.3f} "
                f"ap_fg {d.get('sample_ap_fg', float('nan')):.3f} "
                f"voxel_ap {d['voxel_ap']:.3f} "
                f"mood_f1 {d.get('mood_object_f1', float('nan')):.3f} "
                f"soft_iou {d.get('soft_instance_iou', float('nan')):.3f} "
                f"froc {d.get('froc_mean', float('nan')):.3f} "
                f"train_s {d['train_s']} eval_s {d['eval_s']} peak_gb {d.get('peak_gpu_gb')}"
            )
        else:
            err = [
                ln
                for ln in (root / f"{m}.log").read_text().replace("\r", "\n").splitlines()
                if ln.split(":")[0].endswith(("Error", "Exception"))
            ]
            line = f"{m} FAIL({code}) {err[-1][:200] if err else ''}"
        print(line, flush=True)
        with open(root / "summary.txt", "a") as f:
            f.write(line + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "3D Volumetric Anomaly Detection Benchmark Runner. "
            "Target 3D image resolution must be selected explicitly via --resolution (or MOOD3D_RESOLUTION)."
        )
    )
    p.add_argument("command", choices=["prepare", "prepare-val", "list", "run", "queue", "valscore"])
    p.add_argument("methods", nargs="*", help="method(s); for queue: default all (or all encoder methods)")
    p.add_argument("--dataset", choices=list(DATASET_CATS), default="mood_brain")
    p.add_argument(
        "--resolution",
        "--size",
        dest="resolution",
        type=str,
        default=None,
        help=(
            "EXPLICIT target 3D volume resolution as isotropic N (e.g. 128, 192, 256) or anisotropic DxHxW "
            "(e.g. 64x128x128). Required for prepare/prepare-val/run/queue/valscore unless MOOD3D_RESOLUTION is set. "
            "(--size is accepted as a backward-compatible alias.)"
        ),
    )
    p.add_argument("--encoder", choices=["spectre", "primus", "resencl"], default="spectre")
    p.add_argument("--smoke", action="store_true", help="<=10 epochs of 3 train steps, 2 test volumes per category")
    p.add_argument("--smooth", type=float, default=None, help="Gaussian sigma for all volumes (default: 0.7 for mood_brain, 0 for others)")
    p.add_argument("--bake-smooth", type=float, default=None, help="prepare: store smoothing in cache")
    p.add_argument("--train-smooth", type=float, default=None, help="smooth only training volumes")
    p.add_argument("--precision", default="32-true", help="Lightning precision")
    p.add_argument("--bank-tokens", type=int, default=None, help="Patchcore3D: max tokens per volume")
    p.add_argument("--encoder-only", action="store_true", help="list/queue: only methods with an encoder slot")
    p.add_argument("--workers", type=int, default=12, help="worker processes")
    p.add_argument("--mt-batch", type=int, default=8, help="ManyTasks batch size")
    p.add_argument("--tag", default="", help="suffix for run directory")
    p.add_argument("--epoch-factor", type=int, default=1, help="budget multiplier")
    p.add_argument("--random-init", action="store_true", help="untrained encoder weights control")
    p.add_argument("--match-scale", action="store_true", help="legacy MOOD-only hardcoded feature scaling")
    p.add_argument("--calibrate-scale", action="store_true", help="auto per-dataset unit-std feature scale calibration")
    p.add_argument("--early-stop", action="store_true", help="early stopping on synthetic validation set")
    p.add_argument("--val-suite", choices=["independent", "manytasks"], default="independent")
    p.add_argument("--val-score-mode", choices=["fg_max", "native", "fg_top100"], default="fg_max")
    p.add_argument("--input-orientation", choices=["ras", "zyx"], default="ras")
    p.add_argument("--spectre-overlap", type=int, choices=[0, 32], default=0)
    p.add_argument("--channel-fusion", choices=["stem", "concat"], default="stem")
    p.add_argument("--sliding-window", action="store_true", help="tile evaluation with Gaussian-blended 3D windows")
    p.add_argument(
        "--sliding-window-roi",
        type=str,
        default=None,
        help="3D patch resolution for --sliding-window as N or DxHxW (default: min(resolution, 128) per axis)",
    )
    p.add_argument("--model-spec", default="", help="custom plugin model as pkg.module:ClassName")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="prepare: rebuild dataset cache")
    p.add_argument("--timeout", type=int, default=0, help="queue: per-method subprocess timeout in seconds (0 = unlimited)")
    return p


def resolve_cli_resolution(parser: argparse.ArgumentParser, a: argparse.Namespace) -> tuple[int, int, int]:
    """Enforce an explicit 3D resolution choice on all data/training/eval commands."""
    raw = a.resolution or os.environ.get("OPENMOOD_RESOLUTION") or os.environ.get("MOOD3D_RESOLUTION")
    if not raw:
        if a.command == "list":
            return (128, 128, 128)
        parser.error(
            f"--resolution is required for '{a.command}' so the 3D image resolution is always an explicit choice "
            "(or set OPENMOOD_RESOLUTION / MOOD3D_RESOLUTION). Examples:\n"
            "  --resolution 128         (128x128x128; standard benchmark resolution)\n"
            "  --resolution 192         (192x192x192; finer spatial detail, ~3.4x voxels)\n"
            "  --resolution 256         (256x256x256; high resolution, 8x voxels; consider --sliding-window)\n"
            "  --resolution 64x128x128  (custom anisotropic DxHxW)"
        )
    try:
        return parse_resolution(raw)
    except ValueError as err:
        parser.error(str(err))
        raise AssertionError("unreachable") from err


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for dataset preparation, training, evaluation, and queueing."""
    global DATASET, CATS, SIZE, ENCODER, BANK_TOKENS, TAG, EPOCH_FACTOR  # noqa: PLW0603
    global RANDOM_INIT, MATCH_SCALE, CALIBRATE_SCALE, EARLY_STOP, MT_BATCH, WORKERS  # noqa: PLW0603
    global SEED, VAL_SUITE, VAL_SCORE_MODE, INPUT_ORIENTATION, SPECTRE_OVERLAP  # noqa: PLW0603
    global CHANNEL_FUSION, SLIDING_WINDOW, SLIDING_WINDOW_ROI, MODEL_SPEC  # noqa: PLW0603

    p = build_arg_parser()
    a = p.parse_args(argv)
    resolved_size = resolve_cli_resolution(p, a)
    resolved_sw_roi = None
    if a.sliding_window_roi:
        try:
            resolved_sw_roi = parse_resolution(a.sliding_window_roi)
        except ValueError as err:
            p.error(f"--sliding-window-roi: {err}")

    DATASET = a.dataset
    CATS = DATASET_CATS[DATASET]
    if a.smooth is None:
        a.smooth = 0.7 if DATASET == "mood_brain" else 0.0
    SIZE, ENCODER, BANK_TOKENS, TAG, EPOCH_FACTOR = resolved_size, a.encoder, a.bank_tokens, a.tag, a.epoch_factor
    RANDOM_INIT, MATCH_SCALE, CALIBRATE_SCALE = a.random_init, a.match_scale, a.calibrate_scale
    EARLY_STOP, MT_BATCH, WORKERS = a.early_stop, a.mt_batch, a.workers
    SEED, VAL_SUITE, VAL_SCORE_MODE = a.seed, a.val_suite, a.val_score_mode
    INPUT_ORIENTATION, SPECTRE_OVERLAP, CHANNEL_FUSION = a.input_orientation, a.spectre_overlap, a.channel_fusion
    SLIDING_WINDOW, SLIDING_WINDOW_ROI, MODEL_SPEC = a.sliding_window, resolved_sw_roi, a.model_spec
    smooth = a.smooth or None

    if a.command != "list":
        print(
            f"[openmood] command={a.command} dataset={DATASET} "
            f"resolution={format_resolution_display(SIZE)} "
            f"({SIZE[0] * SIZE[1] * SIZE[2]:,} voxels, mood_min_vox={scaled_min_component_voxels(SIZE)})",
            flush=True,
        )

    if a.command == "prepare":
        prepare(a.bake_smooth, a.workers, a.train_smooth, a.overwrite)
    elif a.command == "prepare-val":
        prepare_val(a.workers, 2 if a.smoke else None)
    elif a.command == "valscore":
        for m in a.methods:
            valscore(m, smooth)
    elif a.command == "list":
        all_methods = list(METHODS) + [k for k in BUILTIN_PLUGINS if k not in METHODS]
        print("\n".join(ENCODER_METHODS if a.encoder_only else all_methods))
    elif a.command == "run":
        targets = a.methods or (["custom"] if MODEL_SPEC else [])
        for m in targets:
            run(m, a.smoke, smooth, a.precision, a.train_smooth)
    else:
        forward = [
            f"--dataset={a.dataset}",
            f"--encoder={a.encoder}",
            f"--resolution={format_resolution_display(SIZE)}",
            f"--smooth={a.smooth}",
            f"--precision={a.precision}",
            f"--workers={a.workers}",
            f"--mt-batch={a.mt_batch}",
            f"--epoch-factor={a.epoch_factor}",
            f"--seed={a.seed}",
            f"--val-suite={a.val_suite}",
            f"--val-score-mode={a.val_score_mode}",
            f"--input-orientation={a.input_orientation}",
            f"--spectre-overlap={a.spectre_overlap}",
            f"--channel-fusion={a.channel_fusion}",
        ]
        forward += ["--smoke"] * a.smoke
        forward += [f"--bank-tokens={a.bank_tokens}"] if a.bank_tokens else []
        forward += [f"--tag={a.tag}"] if a.tag else []
        forward += ["--random-init"] * a.random_init
        forward += ["--match-scale"] * a.match_scale
        forward += ["--calibrate-scale"] * a.calibrate_scale
        forward += ["--early-stop"] * a.early_stop
        forward += ["--sliding-window"] * a.sliding_window
        forward += [f"--sliding-window-roi={format_resolution_display(SLIDING_WINDOW_ROI)}"] if SLIDING_WINDOW_ROI else []
        forward += [f"--model-spec={a.model_spec}"] if a.model_spec else []
        forward += [f"--train-smooth={a.train_smooth}"] if a.train_smooth else []
        queue(
            a.methods or (ENCODER_METHODS if a.encoder_only else list(METHODS)),
            a.smoke,
            smooth,
            forward,
            a.train_smooth,
            timeout_s=a.timeout,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
