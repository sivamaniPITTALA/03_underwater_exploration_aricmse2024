# Benchmark Results & Figures Index

This directory contains all quantitative outputs, JSON/CSV benchmark tables, Colab GPU profiling bundles, and vector/raster paper figures for `03_underwater_exploration_aricmse2024`.

---

## Directory Contents

### 1. Colab GPU Validation & Profiling (`results/colab_gpu/`)
- `COLAB_RESULTS_BUNDLE.json` — Aggregated 200-epoch GPU training & multi-dataset evaluation bundle
- `UIEB_PI_ColorUNetV2_w24_test_ci95.json` & `EUVP_Dark_PI_ColorUNetV2_w24_test_ci95.json` — 95% confidence intervals on test splits
- `all5_datasets_validation.json` — Cross-dataset validation summary (`UIEB`, `EUVP_Dark`, `UID2021`, `SUIM`, `SeaThru_RGBD`)
- `cuda_profile.json` & `export_profile.json` — CUDA FP32/FP16 latency/VRAM and ONNX/TensorRT export metrics
- `joe_degamma_ablation.json` — Linear-radiance de-gamma ablation outputs
- `joe_seathru_rgbd_validation.csv` & `.json` — SeaThru RGB-D transect evaluations

### 2. Benchmark CSVs & JSON Summaries (`results/`)
- **Restoration & Ablation:** `uieb_*`, `euvp_dark_*`, `underwater_benchmark_results.csv`, `colab_gpu200_aux_stats.json`
- **Psychometric & Optical Audits:** `uid2021_*`, `optical_descriptors_test.csv`, `physical_*`
- **Downstream Segmentation:** `suim_*`
- **JOE Phase Audits & Complexity:** `joe_*`, `model_complexity.json`, `rev2_model_complexity.json`

### 3. Paper Figures (`results/fig1_*` – `results/fig8_*`)
Each figure (`fig1_sota_restoration_regimes` through `fig8_robotics_payload_pipeline`) is stored in vector (`.eps`, `.pdf`, `.svg`) and raster (`.png`) formats and can be regenerated with:

```bash
python src/generate_paper_figures.py
```
