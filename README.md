# When Does Underwater Image Enhancement Help? Radiative Transfer Physics, Psychometric Metric Invalidation, and Wavelength-Decoupled Task-Gated Restoration

**Author:** Sivamani Pittala  
**Affiliation:** M.Tech Student in Computer Science, University of Hyderabad, Hyderabad, India  
**Email:** sivamanipittala@gmail.com | **ORCID:** [0009-0005-8431-8183](https://orcid.org/0009-0005-8431-8183)  
**Repository:** [github.com/sivamaniPITTALA/03_underwater_exploration_aricmse2024](https://github.com/sivamaniPITTALA/03_underwater_exploration_aricmse2024)

---

## Overview

Reproducible PyTorch implementation, optical proxy evaluators, psychometric audit scripts, segmentation benchmarks, vector figures, Colab GPU results (`results/colab_gpu/`), and Google Colab GPU notebook accompanying our underwater image enhancement study. *(Per repository configuration, manuscript drafts are maintained locally outside Git tracking to prevent submission overlap.)*

---

## Repository Layout

```text
.
├── colab_gpu_experiments.ipynb        # Self-contained Google Colab GPU scaling, 5-dataset validation, & ONNX notebook
├── results/                           # Verified benchmark CSVs, JSON summaries (incl. colab_gpu/), and vector figures
│   ├── fig1_sota_restoration_regimes.*
│   ├── fig2_physical_classifier_and_iqa.*
│   ├── fig3_suim_cnn_vit_2x2.*
│   ├── fig4_piv2_ablation_physics.*
│   ├── fig5_piv2_architecture_diagram.*
│   ├── fig6_lambda_sensitivity.*
│   ├── fig7_noaa_rov_transects.*
│   └── fig8_robotics_payload_pipeline.*
└── src/
    ├── pi_colorunet_v2.py             # PI-ColorUNet v2, LinearRadianceEOTF, Haar DWT/IDWT, DarkChannelCrossAttention, SegFormer loss
    ├── underwater_suite.py            # Shared deterministic protocol, paired loaders, metrics (L=1.0)
    ├── run_pi_colorunet_v2_suite.py   # Training & ablation runner for UIEB, EUVP_Dark, and SUIM
    ├── run_rev2_sota_benchmark.py     # External UIE baseline benchmark (Water-Net, FUnIE-GAN, PUIE-Net, UST, DM_Underwater)
    ├── run_rev2_physical_regime_classifier.py # 10-feature Sea-Thru proxy & 5-fold ROC-AUC classifier
    ├── run_rev2_deep_iqa_uid2021.py   # UID2021 ITU-T P.1401 5PL audit + Steiger Z-tests
    ├── run_rev2_suim_complete.py      # Full 2x2 DeepLabV3 & SegFormer-B0 SUIM + Boundary IoU suite
    ├── run_joe_confidence_intervals.py # Bootstrap 95% CIs (B=5,000, SEED=17) for Table II and Table VII
    ├── run_joe_lambda_sweep.py        # Stratified lambda_task sensitivity sweep {0.00, 0.02, 0.04, 0.08, 0.16}
    ├── run_joe_degamma_ablation.py    # [A.1] Direct sRGB vs power-law/IEC EOTF de-gamma ablation
    ├── run_joe_seathru_rgbd.py        # [A.2] Sea-Thru RGBD depth-transmission least-squares validator
    ├── run_joe_spectral_inversion_partition.py # [A.3] Jerlov Types 7-9 (kappa < 1.0) partition & soft gating
    ├── run_joe_rov_transects.py       # Public-domain NOAA OER ROV qualitative evaluation
    ├── export_onnx_trt.py             # [B.2] ONNX opset-14 export, TensorRT FP16 profiling, & Orin Nano scaling
    ├── generate_paper_figures.py      # Vector PDF/EPS/SVG + PNG plot generation
    ├── build_paper_pdf.py             # WeasyPrint two-column IEEE manuscript builder
    └── colab_gpu_200ep.py             # [B.1] Full 200-epoch CUDA GPU scaling + B=5,000 CI runner
```

---

## Reproducing Benchmarks & Paper Figures

### 1. Environment & Dataset Locations (Google Drive & Local)
- **Python 3.12+** with `torch`, `torchvision`, `transformers`, `timm`, `lpips`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `mistune`, `weasyprint`.
- **Full Datasets Stored Outside Git (Google Drive / Local):** To keep the GitHub repository lightweight (`~20 MB` without multi-gigabyte binary archives), only the 4 small public-domain NOAA OER ROV frames (`data/oceanic_rov/`, `1.1 MB`) are tracked in Git. The full training and evaluation datasets are hosted in **Google Drive** (and kept locally under `data/`):
  - **MyDrive link for the data:** https://drive.google.com/drive/folders/1IpOG4SfqtOoancOY_PWjapqhFKL4Wy01?usp=sharing
  - `MyDrive/underwater_data/UIEB/` -> `data/UIEB/` (Li *et al.*, IEEE TIP 2020)
  - `MyDrive/underwater_data/EUVP_Dark/` -> `data/EUVP_Dark/` (Islam *et al.*, IEEE RAL 2020)
  - `MyDrive/underwater_data/UID2021/` -> `data/UID2021/` (Hou *et al.*, IEEE TMM 2024)
  - `MyDrive/underwater_data/SUIM/` -> `data/SUIM/` (Islam *et al.*, IROS 2020)
  - `MyDrive/underwater_data/SeaThru_RGBD/` -> `data/SeaThru_RGBD/` (optional D3/D5/T_N1 depth transects for `run_joe_seathru_rgbd.py`)
- Running Cell 2B in [colab_gpu_experiments.ipynb](colab_gpu_experiments.ipynb) mounts Google Drive automatically and symlinks whichever dataset root exists (`MyDrive/underwater_data/`, `MyDrive/03_underwater_exploration_aricmse2024/data/`, `MyDrive/data/`, or `MyDrive/`) into `repo/data/` while saving converged weights to `MyDrive/underwater_data/checkpoints_gpu/pi_colorunet_v2_256_converged.pth`.

### 2. Run Core Evaluation & Compile Manuscript
```bash
# Train / evaluate PI-ColorUNet v2 ablations & SUIM transfer
python src/run_pi_colorunet_v2_suite.py --stage all

# Phase 1 physics audits ([A.1] de-gamma, [A.3] spectral inversion kappa<1.0, [A.2] RGBD self-test)
python src/run_joe_degamma_ablation.py
python src/run_joe_spectral_inversion_partition.py
python src/run_joe_seathru_rgbd.py --self-test

# Compute 95% bootstrap confidence intervals & sensitivity sweep
python src/run_joe_confidence_intervals.py
python src/run_joe_lambda_sweep.py

# Regenerate native vector figures (including Fig. 8 ROS 2 / MOOS-IvP schematic) and compile PAPER_MANUSCRIPT.pdf
python src/generate_paper_figures.py
python src/build_paper_pdf.py
```

### 3. Hardware & Deployment Note (Host System vs. Colab GPU / Edge TensorRT)
All local benchmarks and Table IX timings (`91.38 ms/frame` at `256×256`, `30.93 ms/frame` at `128×128`) were executed on a workstation **Intel Core i5-14400** 10-core host CPU (`7.7 GB` RAM). Full 200-epoch `256×256` GPU convergence, ONNX opset-14 export (`export_onnx_trt.py`), and `trtexec --fp16` edge scaling projections are automated in [colab_gpu_experiments.ipynb](colab_gpu_experiments.ipynb).
