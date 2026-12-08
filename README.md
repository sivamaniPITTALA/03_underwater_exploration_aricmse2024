# When Does Underwater Image Enhancement Help? Radiative Transfer Physics, Psychometric Metric Invalidation, and Wavelength-Decoupled Task-Gated Restoration

**Author:** Sivamani Pittala  
**Affiliation:** M.Tech Student in Computer Science, University of Hyderabad, Hyderabad, India  
**Email:** sivamanipittala@gmail.com | **ORCID:** [0009-0005-8431-8183](https://orcid.org/0009-0005-8431-8183)  
**Repository:** [github.com/sivamaniPITTALA/03_underwater_exploration_aricmse2024](https://github.com/sivamaniPITTALA/03_underwater_exploration_aricmse2024)

---

## Overview

This repository provides the full reproducible codebase, physical proxy evaluators, psychometric audit scripts, segmentation evaluation harnesses, vector figures, Google Colab GPU notebook, and camera-ready manuscript ([PAPER_MANUSCRIPT.md](PAPER_MANUSCRIPT.md) / [PAPER_MANUSCRIPT.pdf](PAPER_MANUSCRIPT.pdf)) for our IEEE *Journal of Oceanic Engineering*-formatted investigation into physics-informed underwater image enhancement and downstream marine autonomy.

### Key Scientific & Engineering Contributions

1. **Broadband Radiative Transfer & Variance Analysis:** Grounds compact subsea restoration in Beer–Lambert attenuation, Jaffe–McGlamery backscatter separation, and Akkaynak–Treibitz Sea-Thru wideband dispersion, explaining scalar bound collapse and $1/T_R^2$ red-channel noise explosion.
2. **PI-ColorUNet v2 (`341,484` params, `1.303 MB` FP32 weights, `4.473 GMACs` @ `256×256`):**
   - **Beer–Lambert Spectral Dispersion Coupling:** $T_R = T_G^{\gamma_R}$ and $T_B = T_G^{\gamma_B}$ (converging autonomously to $\gamma_R \in [1.68, 1.81] > 1.6$).
   - **Dark-Channel Spatial Cross-Attention:** Unconstrained localized veiling backscatter $B_c(x) \in [0, 1]^3$ over 5-channel `7×7` optical cues.
   - **Orthonormal 2D Haar DWT Bottleneck:** Separates low-frequency color casts (`LL`) from high-frequency marine snow (`{LH, HL, HH}`) using $C^\infty$ empirical Bayes Wiener–Stein shrinkage (reconstruction error $4.768 \times 10^{-7}$).
   - **Task-Gated Confidence Blending:** Frozen ImageNet `nvidia/mit-b0` SegFormer-B0 multi-stage consistency feedback combined with learned blending mask $\alpha(x) \in [0.05, 1.0]^3$.
3. **A Priori Physical Regime Gating:** 10 Sea-Thru linear radiative proxies predict $\Delta\text{PSNR} > 0$ up to **0.8913** 5-fold cross-validated ROC-AUC, outperforming naive single-channel color heuristics (`0.446–0.788`).
4. **UID2021 Psychometric Invalidation Audit ($n=960$):** ITU-T P.1401 5PL regression with Steiger $Z$-tests and Holm–Bonferroni correction demonstrates that UIQM (`0.435`), UCIQE (`0.367`), MUSIQ (`0.403`), CLIPIQA (`0.190`), and MANIQA (`0.150`) all fall below $\rho = 0.70$.
5. **Dual-Backbone `SUIM` $2\times 2$ Adaptation & Boundary Audit ($n=110$):** Evaluates `DeepLabV3-MobileNetV3` and `SegFormer-B0` across matched (`192×256`) and native scales with 2%-diagonal Boundary IoU and $95\%$ bootstrap confidence intervals ($B = 5{,}000$).
6. **Public-Domain Oceanic ROV Verification:** Qualitative inspection across unseen NOAA Ocean Exploration *Deep Discoverer* ROV survey transects.

---

## Repository Layout

```text
.
├── PAPER_MANUSCRIPT.md                # Full IEEE JOE-style manuscript source
├── PAPER_MANUSCRIPT.pdf               # Vector-embedded compiled camera-ready PDF
├── colab_gpu_experiments.ipynb        # Self-contained Google Colab GPU scaling & latency notebook
├── results/                           # Verified benchmark CSVs, JSON summaries, and vector figures (.pdf/.eps/.png/.svg)
│   ├── fig1_sota_restoration_regimes.*
│   ├── fig2_physical_classifier_and_iqa.*
│   ├── fig3_suim_cnn_vit_2x2.*
│   ├── fig4_piv2_ablation_physics.*
│   ├── fig5_piv2_architecture_diagram.*
│   ├── fig6_lambda_sensitivity.*
│   └── fig7_noaa_rov_transects.*
└── src/
    ├── pi_colorunet_v2.py             # PI-ColorUNet v2 architecture, Haar DWT/IDWT, DarkChannelCrossAttention, SegFormer loss
    ├── underwater_suite.py            # Shared deterministic protocol, paired loaders, metrics (L=1.0)
    ├── run_pi_colorunet_v2_suite.py   # Training & ablation runner for UIEB, EUVP_Dark, and SUIM
    ├── run_rev2_sota_benchmark.py     # External UIE baseline benchmark (Water-Net, FUnIE-GAN, PUIE-Net, UST, DM_Underwater)
    ├── run_rev2_physical_regime_classifier.py # 10-feature Sea-Thru proxy & 5-fold ROC-AUC classifier
    ├── run_rev2_deep_iqa_uid2021.py   # UID2021 ITU-T P.1401 5PL audit + Steiger Z-tests
    ├── run_rev2_suim_complete.py      # Full 2x2 DeepLabV3 & SegFormer-B0 SUIM + Boundary IoU suite
    ├── run_joe_confidence_intervals.py # Bootstrap 95% CIs (B=5,000, SEED=17) for Table II and Table VII
    ├── run_joe_lambda_sweep.py        # Stratified lambda_task sensitivity sweep {0.00, 0.02, 0.04, 0.08, 0.16}
    ├── run_joe_rov_transects.py       # Public-domain NOAA OER ROV qualitative evaluation
    ├── generate_paper_figures.py      # Vector PDF/EPS/SVG + PNG plot generation
    ├── build_paper_pdf.py             # WeasyPrint two-column IEEE manuscript builder
    └── colab_gpu_200ep.py             # Full 200-epoch CUDA GPU scaling script
```

---

## Reproducing Benchmarks & Paper Figures

### 1. Environment & Datasets
- **Python 3.12+** with `torch`, `torchvision`, `transformers`, `timm`, `lpips`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `mistune`, `weasyprint`.
- Due to third-party dataset redistribution licenses, place benchmarks locally under `data/`:
  - `data/UIEB/` (Li *et al.*, IEEE TIP 2020)
  - `data/EUVP_Dark/` (Islam *et al.*, IEEE RAL 2020)
  - `data/UID2021/` (Hou *et al.*, IEEE TMM 2024)
  - `data/SUIM/` (Islam *et al.*, IROS 2020)

### 2. Run Core Evaluation & Compile Manuscript
```bash
# Train / evaluate PI-ColorUNet v2 ablations & SUIM transfer
python src/run_pi_colorunet_v2_suite.py --stage all

# Compute 95% bootstrap confidence intervals for Table II & Table VII
python src/run_joe_confidence_intervals.py

# Run lambda_task Pareto sensitivity sweep
python src/run_joe_lambda_sweep.py

# Regenerate native vector figures and compile PAPER_MANUSCRIPT.pdf
python src/generate_paper_figures.py
python src/build_paper_pdf.py
```

### 3. Hardware & Deployment Note (Host System vs. Edge GPU)
All local experiments and Table IX timings (`91.38 ms/frame` at `256×256`, `30.93 ms/frame` at `128×128`) were benchmarked on a workstation **Intel Core i5-14400** 10-core host CPU (`7.7 GB` RAM). Operational framerates exceeding `15 fps` at native $256\times 256+$ resolutions require embedded edge-GPU/NPU acceleration (e.g., NVIDIA Jetson Orin-class platforms) or CUDA cloud GPUs via [colab_gpu_experiments.ipynb](colab_gpu_experiments.ipynb).
