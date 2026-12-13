# When Does Underwater Image Enhancement Help? (`PI-ColorUNetV2`)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sivamaniPITTALA/03_underwater_exploration_aricmse2024/blob/main/colab_gpu_experiments.ipynb)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--8431--8183-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-8431-8183)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

**Official PyTorch implementation for the study:**  
*When Does Underwater Image Enhancement Help? Radiative Transfer Physics, Psychometric Metric Invalidation, and Wavelength-Decoupled Task-Gated Restoration*  
**Author:** Sivamani Pittala — M.Tech Computer Science, University of Hyderabad

This repository provides the **PI-ColorUNet v2** physics-informed restoration architecture, optical proxy & radiative-transfer analyses, psychometric IQA audits (UID2021), SUIM downstream semantic segmentation benchmarks, ONNX/TensorRT profiling scripts, Colab GPU experiment notebooks, and publication figures (`results/`).

---

## Model Architecture (`PI_ColorUNetV2`)

```mermaid
flowchart LR
    IN["Raw Underwater Image"] --> EOTF["LinearRadianceEOTF<br/>(IEC sRGB / Gamma 2.2)"]
    EOTF --> PHY["Wavelength-Decoupled Physics<br/>(gamma_R, gamma_B, spectral_kappa)"]
    EOTF --> ATT["DarkChannelCrossAttention<br/>(Adaptive Backscatter B_c)"]
    PHY --> FUSE
    ATT --> PHY
    EOTF --> WAV["WaveletBottleneck<br/>(2D Haar DWT/IDWT + SE + Shrinkage)"]
    WAV --> FUSE["Task-Gated Residual Fusion<br/>(Convex Alpha Gate)"]
    FUSE --> OUT["Restored Output"]
    OUT -. "Training Feedback" .-> SEG["SegFormerTaskFeedbackLoss<br/>(Frozen nvidia/mit-b0)"]
```

---

## Key Components

- **Physics-Informed Restoration (`src/pi_colorunet_v2.py`):**
  - `LinearRadianceEOTF`: Differentiable IEC 61966-2-1 sRGB / gamma-2.2 linearization and re-encoding.
  - Wavelength-decoupled dispersion exponents (`gamma_R`, `gamma_B`) with optional `spectral_kappa` soft gating for Jerlov Types 7–9 spectral inversion.
  - `DarkChannelCrossAttention` for spatially adaptive backscatter veiling radiance estimation.
  - Orthonormal 2D Haar `WaveletBottleneck` (ONNX opset-14 compatible) + convex task-gated residual fusion with frozen `nvidia/mit-b0` (`SegFormerTaskFeedbackLoss`).
- **Baselines & Evaluators (`src/underwater_suite.py`):** Classical baselines (Identity, Contrast Stretch, Gray World, CLAHE-LAB) plus `PI_ColorUNet` (v1), `ResidualUNet`, and `WaterGatedFusionNet`.
- **IEEE JOE Phase 1–3 & Rev2 Benchmark Suite (`src/`):** Confidence intervals, $\lambda$-sweep, de-gamma ablation, SeaThru RGB-D transects, spectral inversion partitioning, ROV transects (`data/oceanic_rov/`), UID2021 psychometric audit, and SUIM segmentation evaluation.
- **Deployment & Figure Generation:** ONNX opset-14 / TensorRT FP16 profiling (`src/export_onnx_trt.py`) and vector/raster figure generation (`src/generate_paper_figures.py`).

---

## Repository Structure

```text
03_underwater_exploration_aricmse2024/
├── data/
│   └── oceanic_rov/               # 4 public-domain NOAA OER ROV test frames
├── results/
│   ├── colab_gpu/                 # 200-epoch GPU validation, CI95, CUDA & ONNX profiles
│   ├── README.md                  # Benchmark tables & figure index
│   └── fig1_* ... fig8_*          # Vector (.eps/.pdf/.svg) and raster (.png) figures
├── src/
│   ├── external_funie/            # FUnIE-GAN generator definition
│   ├── pi_colorunet_v2.py         # PI-ColorUNetV2 architecture
│   ├── underwater_suite.py        # Baselines, losses & optical evaluators
│   ├── colab_gpu_200ep.py         # 200-epoch GPU training & 5-dataset validation
│   ├── export_onnx_trt.py         # ONNX opset-14 & TensorRT FP16 export/profiling
│   ├── run_pi_colorunet_v2_suite.py
│   ├── run_joe_*.py               # Confidence intervals, lambda sweep, ablations, SeaThru
│   ├── run_rev2_*.py              # SOTA, physical regime, UID2021 IQA & SUIM audits
│   └── generate_paper_figures.py
├── colab_gpu_experiments.ipynb    # Clean Google Colab GPU execution notebook
├── requirements.txt
└── LICENSE                        # MIT License
```

---

## Getting Started

### 1. Clone & install dependencies

```bash
git clone https://github.com/sivamaniPITTALA/03_underwater_exploration_aricmse2024.git
cd 03_underwater_exploration_aricmse2024
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note:** Python 3.12+ and a CUDA GPU are recommended for training and TensorRT profiling.

### 2. Datasets

`data/oceanic_rov/` contains 4 public-domain NOAA OER ROV frames for quick testing. Full benchmark datasets (`UIEB/`, `EUVP_Dark/`, `UID2021/`, `SUIM/`, and optional `SeaThru_RGBD/`) are hosted on [Google Drive](https://drive.google.com/drive/folders/1IpOG4SfqtOoancOY_PWjapqhFKL4Wy01?usp=sharing) and should be placed under `data/`.

---

## Running Experiments & Evaluation

### Option A: Google Colab (Recommended for GPU Runs)
Open [`colab_gpu_experiments.ipynb`](https://colab.research.google.com/github/sivamaniPITTALA/03_underwater_exploration_aricmse2024/blob/main/colab_gpu_experiments.ipynb) to clone the repo, mount Google Drive datasets, run 200-epoch training, export ONNX/TensorRT profiles, and bundle outputs. *(See also `colab_gpu_experiments_ruuned.ipynb` for a pre-executed Tesla T4 reference log.)*

### Option B: Local CLI Scripts

```bash
# 1. Local 128x128 ablations (V1_Scalar, V2_SpecPhys, V2_SpecWavelet, V2_Full_TaskGated) + SUIM
python src/run_pi_colorunet_v2_suite.py --stage all

# 2. 200-epoch 256x256 training & 5-dataset validation
PYTHONPATH=src python src/colab_gpu_200ep.py --dataset UIEB --epochs 200 --batch-size 16 --width 24 --lambda-task 0.08
PYTHONPATH=src python src/colab_gpu_200ep.py --eval-only --validate-all5

# 3. Physics, psychometric & deployment ablations
python src/run_joe_degamma_ablation.py
python src/run_joe_spectral_inversion_partition.py
python src/run_joe_seathru_rgbd.py --self-test
python src/run_joe_confidence_intervals.py
python src/run_joe_lambda_sweep.py
python src/export_onnx_trt.py --ckpt <path_to_checkpoint.pt> --width 24

# 4. Regenerate paper figures from results/
python src/generate_paper_figures.py
```

### Important Notes on Optional / External Dependencies
- **External SOTA baseline weights & modules:** Scripts calling third-party baselines (`run_rev2_sota_benchmark.py`, `run_rev2_suim_complete.py`, `run_joe_rov_transects.py`) reference gitignored external directories (`src/external_ust/`, `src/external_puienet/`, `src/external_dm_water/`) and `src/external_funie/funie_generator.pth`, which must be supplied externally if benchmarking those baselines.
- **Colab Drive paths & PDF build:** `src/run_joe_degamma_ablation.py` defaults to Colab Google Drive checkpoint paths (`/content/drive/MyDrive/underwater_data/checkpoints_gpu`), and `src/build_paper_pdf.py` expects an external `PAPER_MANUSCRIPT.md` plus a Windows Chrome/Edge executable.

---

## Citation

If you find this repository helpful in your underwater imaging or physics-informed vision research, please consider starring the repo and citing:

```bibtex
@misc{pittala2026underwater,
  author = {Pittala, Sivamani},
  title  = {When Does Underwater Image Enhancement Help? Radiative Transfer Physics, Psychometric Metric Invalidation, and Wavelength-Decoupled Task-Gated Restoration},
  year   = {2026},
  url    = {https://github.com/sivamaniPITTALA/03_underwater_exploration_aricmse2024}
}
```

---

## License

Licensed under the [MIT License](./LICENSE).
