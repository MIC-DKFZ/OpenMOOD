# OpenMOOD: 3D Medical Unsupervised Anomaly Detection Benchmark

OpenMOOD is a standalone, extensible 3D medical unsupervised anomaly detection (UAD) benchmark built on Anomalib, accompanying the MIDL 2027 paper *"OpenMOOD: From Synthetic Benchmarks to Clinical Reality in 3D Medical Anomaly Detection"* (Zimmerer, Full, Isensee, Maier-Hein).

It unifies:
- **8 core CT/MRI cohorts** (`mood_brain`, `mood_abdom`, `bhsd`, `lidc`, `autopet`, `picai_v3`, `pants`, `ctrate_hemi_intact`) plus multi-modal and anatomical variants (`autopet_mm`, `picai_mm`, `pants_crop`, `ctrate_hemi_bilateral`).
- **30+ native 3D detectors across 6 families**: memory/statistical (`patchcore3d`, `padim3d`, `dfm3d`, `dfkde3d`), knowledge distillation (`stfpm3d`, `reverse_distillation3d`, `efficientad3d`, `uninet3d`), normalizing flows (`cflow3d`, `fastflow3d`, `csflow3d`), feature adaptation (`cfa3d`, `fre3d`, `supersimplenet3d`), reconstruction/generative (`reconae_{ae,vae,constrained,memae,dae,cevae}`, `ganomaly3d`, `cddpm3d`, `cddpm3d_128`), and synthetic/self-supervised (`manytasks3d`, `sadm3d`, `draem3d`, `dsr3d`, `selfsupad_{cutpaste,fpi,pii,nsa}`), alongside diagnostic baselines (`atlas_zscore3d`, `slice_dinov2_patchcore`, `slice_dinov2_triplanar`) and diffusion-prior plugins (`latent_rflow3d_ct`, `latent_rflow3d_mr`, `daps_uad`).
- **3 pretrained 3D medical encoders** downloaded lazily from Hugging Face (`cclaess/SPECTRE`, `MIC-DKFZ/PrimusM-MAE`, `MIC-DKFZ/nnFoundationCNN`), plus custom PyTorch/Anomalib plugin registration via `Base3DAnomalyModel` / `--model-spec`.
- **Automated sweeps and full paper reproduction** (`openmood sweep` and `openmood reproduce-paper`).

## Installation

Using `uv` (recommended):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[medical3d,test]"
```

Or with `pip`:

```bash
pip install -e ".[medical3d,test]"
```

Verify installation:

```bash
openmood --help
openmood list
```

## Directory & Environment Configuration

All workspace paths are configurable via environment variables (no hardcoded cluster paths):

| Variable | Purpose | Default |
| --- | --- | --- |
| `OPENMOOD_RAW` | Downloaded raw datasets (NIfTI / HF snapshots) | `~/.cache/openmood/raw` |
| `OPENMOOD_DATA` | Preprocessed 3D NumPy caches (`<ds>_128`, etc.) | `~/.cache/openmood/data` |
| `OPENMOOD_OUT` | Benchmark run outputs (`runs/`, `smoke/`, `_scale_cache/`) | `./results/openmood` |
| `OPENMOOD_SOURCE` | Dataset download backend (`hf`, `auto`) | `hf` |
| `OPENMOOD_PRETRAINED_DIR` | Optional local folder for `small_primus.pth` / `small_resencL.pth` | unset (uses HF Hub) |
| `HF_TOKEN` | Hugging Face token (required only for gated CT-RATE tracks) | unset |

Legacy `MOOD3D_*` environment variable names are also respected as fallbacks.

## Hugging Face Auto-Downloads & Pretrained Weights

- **Datasets**: `openmood prepare --dataset <name> --resolution 128` automatically downloads preprocessed/cropped clinical cohorts from Hugging Face (`OPENMOOD_SOURCE=hf`) and official Synapse/HF MOOD tracks.
  - **CT-RATE access**: `ibrahimhamamci/CT-RATE` on Hugging Face is gated. Accept the license on Hugging Face and export `HF_TOKEN`, or pass `--skip-ctrate` to `openmood sweep`.
- **Encoders** (downloaded lazily only when instantiated without `--random-init`):
  - `spectre`: `cclaess/SPECTRE` (via `spectre-fm`)
  - `primus`: `MIC-DKFZ/PrimusM-MAE` (`checkpoint_final.pth`)
  - `resencl`: `MIC-DKFZ/nnFoundationCNN` (`checkpoint_final.pth`)

## Quickstart CLI

List available datasets, presets, and registered 3D models:

```bash
openmood list
```

Prepare a dataset cache, synthetic early-stopping validation set, and run the leakage/shortcut audit:

```bash
openmood prepare --dataset bhsd --resolution 128
openmood prepare-val --dataset bhsd --resolution 128
openmood audit "$OPENMOOD_DATA/bhsd_128" bhsd
```

Run a single detector (note: `mood_brain` defaults to `--smooth 0.7`, all other cohorts default to `--smooth 0`):

```bash
openmood run patchcore3d --dataset bhsd --resolution 128 --encoder spectre
openmood run reverse_distillation3d --dataset mood_brain --resolution 128 --encoder spectre --early-stop --calibrate-scale
# Note: UniNet3D + ResEnc-L omits --calibrate-scale (per Appendix F of the paper):
openmood run uninet3d --dataset bhsd --resolution 128 --encoder resencl
```

Evaluate a registered or custom diffusion-prior plugin:

```bash
openmood run latent_rflow3d_ct --dataset bhsd --resolution 128 --early-stop
openmood run daps_uad --dataset lidc --resolution 128 --early-stop
```

## Full Benchmark Sweep (`openmood sweep`)

Plan or execute the full suite (`core8`, `fixed30`, `ablations`, `plugins`, `multiseed`, `all`, or `smoke`):

```bash
# Preview the execution plan (dependency-ordered)
openmood sweep --suite core8 --executor plan

# Prepare all datasets + validation splits and run across 4 local GPUs
openmood sweep --suite all --prepare --executor local --gpus 0,1,2,3

# Exclude gated CT-RATE if you do not have CT-RATE access
openmood sweep --suite all --skip-ctrate --prepare --executor local --gpus 0,1

# Emit Slurm or IBM LSF cluster submission scripts (and optionally --submit)
openmood sweep --suite core8 --executor slurm --partition gpu --account my_proj
openmood sweep --suite core8 --executor lsf --queue gpu
```

## Paper Reproduction (`openmood reproduce-paper`)

Regenerate all MIDL 2027 statistical analyses (Friedman + Nemenyi CD, patient-stratified bootstrap CIs and `P(top5)`, Holm-corrected paired DeLong & Wilcoxon tests), LaTeX/CSV/Markdown tables, figures, `benchmark_results.json`, and `report.html` directly from bundled paper reference statistics:

```bash
openmood reproduce-paper --from-reference --out-dir results/paper_repro
```

Or compute everything directly from your own sweep outputs in `$OPENMOOD_OUT` and diff against the bundled paper reference:

```bash
openmood reproduce-paper --runs-dir "$OPENMOOD_OUT" --out-dir results/paper_repro --compare-reference
```

Additional paper forensic and multi-run scripts live under `paper/scripts/`:
- `paper/scripts/reliable_ranking.py`: MOOD Brain multi-budget/bootstrap ranking (`reliable_ranking.py RUNS_ROOT OUT.json`).
- `paper/scripts/lesion_analysis.py`: Lesion-level REML mixed-effects modeling and prevalence-calibrated vAP (`\pi_0 = 0.002`).
- `paper/scripts/shortcut_probes.py`: Lesion-masked deep shortcut probes and 2.5D tri-planar DINOv2 comparison.

## Custom 3D Model Plugin API

Implement `anomalib.benchmark3d.Base3DAnomalyModel` (`forward(batch) -> InferenceBatch` at eval time), register it or pass `--model-spec pkg.module:ClassName`:

```python
import torch.nn as nn
from anomalib.benchmark3d import register_3d_model
from anomalib.data import InferenceBatch

@register_3d_model("my_3d_detector", default_epochs=10)
class My3DDetector(nn.Module):
    def forward(self, batch):
        if self.training:
            return (batch - batch.mean()).pow(2).mean()
        amap = (batch - batch.mean(dim=0, keepdim=True)).abs().mean(dim=1, keepdim=True)
        return InferenceBatch(pred_score=amap.amax(dim=(1, 2, 3, 4)), anomaly_map=amap)
```

```bash
openmood run my_3d_detector --dataset bhsd --resolution 128 --model-spec my_pkg.detector:My3DDetector
```

## Repository Structure

```text
open_mood/
├── pyproject.toml
├── src/
│   ├── openmood/                  # Public package namespace & version
│   └── anomalib/benchmark3d/      # CLI, runner, prepare, variants, audit, report, sweep, paper_repro, plugins
├── paper/
│   ├── reference_stats/           # Bundled MIDL 2027 JSON statistics archive
│   └── scripts/                   # reliable_ranking.py, lesion_analysis.py, shortcut_probes.py
└── tests/unit/                    # Unit & regression test suite
```
