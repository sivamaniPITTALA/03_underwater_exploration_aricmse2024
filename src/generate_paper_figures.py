"""Generate publication figures for the Reviewer #2 overhauled IEEE manuscript from measured results."""

from __future__ import annotations

import json
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["axes.labelsize"] = 11.0
plt.rcParams["ytick.labelsize"] = 10.0
plt.rcParams["xtick.labelsize"] = 9.8


def _save_multi_format(fig: plt.Figure, out_path: Path) -> None:
    """Export native vector .pdf, .eps, and .svg outputs (plus 300-DPI PNG preview)."""
    for ext in (".pdf", ".eps", ".svg"):
        fig.savefig(out_path.with_suffix(ext), bbox_inches="tight")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")


def make_fig1(uieb: dict, euvp: dict, uieb_pi: dict, euvp_pi: dict, out_path: Path) -> None:
    bundle_p = Path("results/colab_gpu/COLAB_RESULTS_BUNDLE.json")
    aux_p = Path("results/colab_gpu200_aux_stats.json")
    pi_u_psnr = uieb_pi["V2_Full_TaskGated"]["psnr_db"]
    pi_e_psnr = euvp_pi["V2_Full_TaskGated"]["psnr_db"]
    pi_u_grad = uieb_pi["V2_Full_TaskGated"]["grad_corr"]
    pi_e_grad = euvp_pi["V2_Full_TaskGated"]["grad_corr"]
    pi_lbl = "PI-UNet v2 (Ours)"
    if bundle_p.is_file() and aux_p.is_file():
        bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
        aux = json.loads(aux_p.read_text(encoding="utf-8"))
        g = bundle.get("gpu_200ep_ci95", {})
        if "UIEB_PI_ColorUNetV2_w24_test_ci95" in g and "EUVP_Dark_PI_ColorUNetV2_w24_test_ci95" in g:
            pi_u_psnr = g["UIEB_PI_ColorUNetV2_w24_test_ci95"]["psnr_mean"]
            pi_e_psnr = g["EUVP_Dark_PI_ColorUNetV2_w24_test_ci95"]["psnr_mean"]
            pi_u_grad = aux["UIEB"]["grad_corr_mean"]
            pi_e_grad = aux["EUVP_Dark"]["grad_corr_mean"]
            pi_lbl = "PI-UNet v2 (200ep GPU)"

    methods = [
        ("raw_identity", "Raw Identity", False),
        ("contrast_stretch", "Contrast Stretch", False),
        ("gray_world", "Gray World", False),
        ("clahe_lab", "CLAHE (Lab)", False),
        ("WaterNet_Pretrained", "Water-Net (TIP 20)", False),
        ("FUnIEGAN_Pretrained", "FUnIE-GAN (RAL 20)", False),
        ("PUIENet_ECCV22", "PUIE-Net (ECCV 22)", False),
        ("UShapeTransformer_TIP23", "U-Shape Trans.", False),
        ("V2_Full_TaskGated", pi_lbl, True),
        ("DM_Underwater_Diff", "DM_Water (*)", False),
    ]
    labels = [l for _, l, _ in methods]
    u_psnr = [pi_u_psnr if is_pi else uieb[k]["psnr_db"] for k, _, is_pi in methods]
    e_psnr = [
        pi_e_psnr if is_pi else (euvp[k]["psnr_db"] if k in euvp else 0.0)
        for k, _, is_pi in methods
    ]
    u_grad = [pi_u_grad if is_pi else uieb[k]["grad_corr"] for k, _, is_pi in methods]
    e_grad = [
        pi_e_grad if is_pi else (euvp[k]["grad_corr"] if k in euvp else 0.0)
        for k, _, is_pi in methods
    ]

    x = np.arange(len(labels))
    w = 0.37
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    b1 = axes[0].bar(x - w / 2, u_psnr, w, label="UIEB (n=90, native)", color="#1d4ed8")
    b2 = axes[0].bar(x[:-1] + w / 2, e_psnr[:-1], w, label="EUVP_Dark (n=551, 256×256)", color="#0f172a")
    b1[8].set_color("#dc2626")
    b2[8].set_color("#991b1b")
    axes[0].set_title("Held-Out PSNR (dB, L = 1.0, higher = better)", fontweight="bold", fontsize=11.6)
    axes[0].set_ylabel("PSNR (dB)", fontsize=11.0, fontweight="bold")
    axes[0].set_ylim(0, 29.0)
    axes[0].set_xticks(x, labels, fontsize=9.4, fontweight="bold", rotation=32, ha="right")
    axes[0].tick_params(axis="y", labelsize=10.0)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    for bar in list(b1) + list(b2):
        axes[0].annotate(
            f"{bar.get_height():.1f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=7.6,
        )

    b3 = axes[1].bar(x - w / 2, u_grad, w, label="UIEB (n=90, native)", color="#1d4ed8")
    b4 = axes[1].bar(x[:-1] + w / 2, e_grad[:-1], w, label="EUVP_Dark (n=551, 256×256)", color="#0f172a")
    b3[8].set_color("#dc2626")
    b4[8].set_color("#991b1b")
    axes[1].set_title("Structural Edge-Gradient Correlation vs. GT", fontweight="bold", fontsize=11.6)
    axes[1].set_ylabel("Gradient Magnitude Pearson r∇", fontsize=11.0, fontweight="bold")
    axes[1].set_ylim(0.0, 1.20)
    axes[1].set_xticks(x, labels, fontsize=9.4, fontweight="bold", rotation=32, ha="right")
    axes[1].tick_params(axis="y", labelsize=10.0)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1", fontsize=9.2, ncol=2, loc="upper right")
    for bar in list(b3) + list(b4):
        axes[1].annotate(
            f"{bar.get_height():.2f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=7.6,
        )

    fig.suptitle(
        "Converged Restoration Baselines & PI-ColorUNet v2 Across Coastal UIEB & Low-Light EUVP_Dark (*UIEB only)",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_multi_format(fig, out_path)
    plt.close(fig)


def make_fig2(p1401: dict, phys: dict, out_path: Path) -> None:
    cats = ["B", "BG", "G", "H", "LL", "T"]
    cat_labels = ["Bluish\n(B)", "Blue-Green\n(BG)", "Greenish\n(G)", "Hazy\n(H)", "Low-Light\n(LL)", "Turbid\n(T)"]
    metrics = [
        ("uiqm", "UIQM", "#0f766e"),
        ("uciqe", "UCIQE", "#d97706"),
        ("musiq", "MUSIQ", "#2563eb"),
        ("clipiqa", "CLIPIQA", "#7c3aed"),
        ("maniqa", "MANIQA (1-crop)", "#dc2626"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    x = np.arange(len(cats))
    w = 0.16
    for idx, (m_key, m_lbl, col) in enumerate(metrics):
        vals = [p1401["by_category"][c][m_key]["srocc"] for c in cats]
        offset = (idx - 2.0) * w
        axes[0].bar(x + offset, vals, w, label=m_lbl, color=col)
    axes[0].axhline(0.70, color="#111827", linestyle="--", linewidth=1.2, label="0.70 reliability bar")
    axes[0].set_xticks(x, cat_labels, fontsize=10.2, fontweight="bold")
    axes[0].tick_params(axis="y", labelsize=10.0)
    axes[0].set_ylim(-0.02, 0.85)
    axes[0].set_ylabel("Spearman Rank Correlation (ρ)", fontsize=11.0, fontweight="bold")
    axes[0].set_title("UID2021 NR-IQA Audit vs. 77-Observer MOS (n=960)", fontweight="bold", fontsize=11.5)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9.0, ncol=3, loc="upper left")

    # Right panel: 5-fold CV ROC-AUC comparison (Legacy delta_R vs Sea-Thru Multivariate)
    cls_items = [
        ("UIEB\nFUnIE-GAN", phys["UIEB"]["FUnIEGAN_Pretrained"]),
        ("UIEB\nU-Shape Trans.", phys["UIEB"]["UShapeTransformer_TIP23"]),
        ("UIEB\nGray World", phys["UIEB"]["gray_world"]),
        ("UIEB\nCLAHE-Lab", phys["UIEB"]["clahe_lab"]),
        ("EUVP\nContrast Str.", phys["EUVP_Dark"]["contrast_stretch"]),
        ("EUVP\nU-Shape Trans.", phys["EUVP_Dark"]["UShapeTransformer_TIP23"]),
        ("EUVP\nWater-Net", phys["EUVP_Dark"]["WaterNet_Pretrained"]),
        ("EUVP\nPUIE-Net", phys["EUVP_Dark"]["PUIENet_ECCV22"]),
    ]
    c_labels = [c[0] for c in cls_items]
    leg_auc = [c[1]["legacy_deltaR_logreg"]["roc_auc"] for c in cls_items]
    lr_auc = [c[1]["phys_logreg"]["roc_auc"] for c in cls_items]
    rf_auc = [c[1]["phys_rf"]["roc_auc"] for c in cls_items]

    x2 = np.arange(len(c_labels))
    w2 = 0.26
    b1 = axes[1].bar(x2 - w2, leg_auc, w2, label="Univariate ΔR Heuristic", color="#94a3b8")
    b2 = axes[1].bar(x2, lr_auc, w2, label="Sea-Thru LogReg (10 feat.)", color="#0284c7")
    b3 = axes[1].bar(x2 + w2, rf_auc, w2, label="Sea-Thru RF (10 feat.)", color="#15803d")
    axes[1].axhline(0.50, color="#991b1b", linestyle="--", linewidth=1.1, label="Chance (0.50)")
    axes[1].set_xticks(x2, c_labels, fontsize=10.0, fontweight="bold", rotation=28, ha="right")
    axes[1].tick_params(axis="y", labelsize=10.0)
    axes[1].set_ylim(0.35, 1.08)
    axes[1].set_ylabel("5-Fold Cross-Validated ROC-AUC", fontsize=11.0, fontweight="bold")
    axes[1].set_title("A Priori Regime Prediction (y = I[ΔPSNR > 0])", fontweight="bold", fontsize=11.5)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1", fontsize=9.2, loc="upper right", ncol=2)
    for bar in list(b2) + list(b3):
        axes[1].annotate(
            f"{bar.get_height():.2f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
        )

    fig.suptitle(
        "Retrospective Deep vs. Classical IQA Audit (UID2021) & Cross-Validated Physical Regime Classifier",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_multi_format(fig, out_path)
    plt.close(fig)


def make_fig3(suim: dict, suim_pi: dict, out_path: Path) -> None:
    conds = [
        ("Raw->Raw", "Raw_to_raw_identity", False),
        ("CS->CS (Ad.)", "ContrastStretch_to_ContrastStretch", False),
        ("PIv2->PIv2 (Ours)", "PIv2_Full_to_PIv2_Full", True),
        ("Raw->CS (ZS)", "Raw_to_contrast_stretch", False),
        ("Raw->PIv2 (Ours, ZS)", "Raw_to_UIEB_V2_Full_TaskGated", True),
        ("WN->WN (Ad.)", "WaterNet_to_WaterNet", False),
        ("Raw->WN (ZS)", "Raw_to_WaterNet", False),
        ("FUnIE->FUnIE (Ad.)", "FUnIEGAN_to_FUnIEGAN", False),
        ("Raw->FUnIE (ZS)", "Raw_to_FUnIEGAN", False),
        ("Raw->UST (ZS)", "Raw_to_UShapeTransformer", False),
        ("Raw->CLAHE (ZS)", "Raw_to_clahe_lab", False),
    ]
    labels = [c[0] for c in conds]
    dl_miou = [
        (suim_pi[f"deeplab__{c[1]}"] if c[2] else suim[f"deeplab_matched_192x256__{c[1]}"])["macro_miou"]
        for c in conds
    ]
    sf_miou = [
        (suim_pi[f"segformer__{c[1]}"] if c[2] else suim[f"segformer_matched_192x256__{c[1]}"])["macro_miou"]
        for c in conds
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))
    x = np.arange(len(labels))
    w = 0.37
    b1 = axes[0].bar(x - w / 2, dl_miou, w, label="DeepLabV3-MobileNetV3 (CNN)", color="#1d4ed8")
    b2 = axes[0].bar(x + w / 2, sf_miou, w, label="SegFormer-B0 (ViT)", color="#0f766e")
    for idx in (2, 4):
        b1[idx].set_edgecolor("#dc2626")
        b1[idx].set_linewidth(1.5)
        b2[idx].set_edgecolor("#dc2626")
        b2[idx].set_linewidth(1.5)
    axes[0].axhline(dl_miou[0], color="#1d4ed8", linestyle=":", linewidth=1.1)
    axes[0].axhline(sf_miou[0], color="#0f766e", linestyle="--", linewidth=1.1)
    axes[0].set_xticks(x, labels, fontsize=10.0, fontweight="bold", rotation=34, ha="right")
    axes[0].tick_params(axis="y", labelsize=10.0)
    axes[0].set_ylim(0.40, 0.748)
    axes[0].set_ylabel("8-Class Macro mIoU (192×256)", fontsize=11.0, fontweight="bold")
    axes[0].set_title("2×2 Domain Adaptation & PI-ColorUNet v2 (CNN vs. ViT)", fontweight="bold", fontsize=11.4)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1", fontsize=9.4, loc="upper right")
    for bar in list(b1) + list(b2):
        axes[0].annotate(
            f"{bar.get_height():.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=7.0,
        )

    # Right panel: Macro Boundary mIoU across adapted vs raw vs zero-shot
    bnd_conds = [
        ("Raw->Raw", "Raw_to_raw_identity", False),
        ("CS->CS (Ad.)", "ContrastStretch_to_ContrastStretch", False),
        ("PIv2->PIv2 (Ours)", "PIv2_Full_to_PIv2_Full", True),
        ("Raw->CS", "Raw_to_contrast_stretch", False),
        ("Raw->PIv2 (Ours, ZS)", "Raw_to_UIEB_V2_Full_TaskGated", True),
        ("WN->WN", "WaterNet_to_WaterNet", False),
        ("Raw->WN", "Raw_to_WaterNet", False),
        ("FUnIE->FUnIE", "FUnIEGAN_to_FUnIEGAN", False),
        ("Raw->FUnIE", "Raw_to_FUnIEGAN", False),
        ("Raw->CLAHE", "Raw_to_clahe_lab", False),
    ]
    blabels = [c[0] for c in bnd_conds]
    dl_bnd = [
        (suim_pi[f"deeplab__{c[1]}"] if c[2] else suim[f"deeplab_matched_192x256__{c[1]}"])["boundary_miou"]
        for c in bnd_conds
    ]
    sf_bnd = [
        (suim_pi[f"segformer__{c[1]}"] if c[2] else suim[f"segformer_matched_192x256__{c[1]}"])["boundary_miou"]
        for c in bnd_conds
    ]

    xb = np.arange(len(blabels))
    b3 = axes[1].bar(xb - w / 2, dl_bnd, w, label="DeepLabV3 Boundary mIoU", color="#2563eb")
    b4 = axes[1].bar(xb + w / 2, sf_bnd, w, label="SegFormer-B0 Boundary mIoU", color="#14b8a6")
    for idx in (2, 4):
        b3[idx].set_edgecolor("#dc2626")
        b3[idx].set_linewidth(1.5)
        b4[idx].set_edgecolor("#dc2626")
        b4[idx].set_linewidth(1.5)
    axes[1].axhline(dl_bnd[0], color="#2563eb", linestyle=":", linewidth=1.1)
    axes[1].axhline(sf_bnd[0], color="#14b8a6", linestyle="--", linewidth=1.1)
    axes[1].set_xticks(xb, blabels, fontsize=10.0, fontweight="bold", rotation=32, ha="right")
    axes[1].tick_params(axis="y", labelsize=10.0)
    axes[1].set_ylim(0.20, 0.452)
    axes[1].set_ylabel("Macro Boundary mIoU (2% diag band)", fontsize=11.0, fontweight="bold")
    axes[1].set_title("Boundary Localization Preservation Across Domains", fontweight="bold", fontsize=11.4)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1", fontsize=9.4, loc="upper right")
    for bar in list(b3) + list(b4):
        axes[1].annotate(
            f"{bar.get_height():.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=7.2,
        )

    fig.suptitle(
        "SUIM TEST (n=110): Covariate Shift, Boundary Preservation & PI-ColorUNet v2 Recovery (Red Outlines = Ours)",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_multi_format(fig, out_path)
    plt.close(fig)


def make_fig4(uieb_pi: dict, euvp_pi: dict, suim: dict, suim_pi: dict, out_path: Path) -> None:
    """Ablation of PI-ColorUNet v2 spectral physics, DWT bottleneck, and SegFormer task gating."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Left: UIEB progressive ablation (PSNR + LPIPS dual-axis)
    vars_u = [
        ("V1_Scalar", "v1 Scalar\n[0,0.5]"),
        ("V2_SpecPhys", "+Spectral\n& Cross-Attn"),
        ("V2_SpecWavelet", "+Haar DWT\nShrinkage"),
        ("V2_Full_TaskGated", "+SegFormer\nTask Gate"),
    ]
    x = np.arange(len(vars_u))
    psnrs = [uieb_pi[k]["psnr_db"] for k, _ in vars_u]
    lpips_v = [uieb_pi[k]["lpips_alex"] for k, _ in vars_u]
    bars = axes[0].bar(x, psnrs, width=0.48, color=["#64748b", "#0284c7", "#0f766e", "#dc2626"], label="UIEB Test PSNR (dB)")
    axes[0].set_ylim(19.5, 22.4)
    axes[0].set_xticks(x, [lbl for _, lbl in vars_u], fontsize=10.2, fontweight="bold")
    axes[0].tick_params(axis="y", labelsize=10.0)
    axes[0].set_ylabel("UIEB Test PSNR (dB, higher = better)", color="#0f172a", fontsize=11.0, fontweight="bold")
    axes[0].set_title("UIEB Architectural Ablation (n=90): Fidelity vs. LPIPS", fontweight="bold", fontsize=11.4)
    axes[0].grid(axis="y", alpha=0.25)
    for b in bars:
        axes[0].annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold")

    ax_r = axes[0].twinx()
    ax_r.plot(x, lpips_v, color="#7c3aed", marker="o", linewidth=2.3, markersize=7.5, markeredgecolor="white", markeredgewidth=1.0, label="AlexNet LPIPS (lower = better)")
    ax_r.set_ylabel("LPIPS (AlexNet, lower = better)", color="#7c3aed", fontsize=11.0, fontweight="bold")
    ax_r.tick_params(axis="y", labelsize=10.0)
    ax_r.set_ylim(0.172, 0.218)
    for xi, lv in zip(x, lpips_v):
        ax_r.annotate(
            f"{lv:.4f}",
            (xi, lv),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.4,
            color="#4c1d95",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#7c3aed", linewidth=0.7, alpha=0.94),
        )
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1", fontsize=9.0, loc="lower left")

    # Right: SegFormer-B0 SUIM downstream progressive trajectory + learned gamma_R/gamma_B callout
    sf_items = [
        ("Raw->FUnIE", suim["segformer_matched_192x256__Raw_to_FUnIEGAN"]["macro_miou"], "#94a3b8"),
        ("Raw->WN", suim["segformer_matched_192x256__Raw_to_WaterNet"]["macro_miou"], "#94a3b8"),
        ("Raw->v1 Scalar", suim_pi["segformer__Raw_to_UIEB_V1_Scalar"]["macro_miou"], "#64748b"),
        ("Raw->v2 Phys", suim_pi["segformer__Raw_to_UIEB_V2_SpecPhys"]["macro_miou"], "#0284c7"),
        ("Raw->v2 DWT", suim_pi["segformer__Raw_to_UIEB_V2_SpecWavelet"]["macro_miou"], "#0f766e"),
        ("Raw->v2 Full", suim_pi["segformer__Raw_to_UIEB_V2_Full_TaskGated"]["macro_miou"], "#dc2626"),
        ("Raw->Raw", suim["segformer_matched_192x256__Raw_to_raw_identity"]["macro_miou"], "#1e293b"),
        ("CS->CS", suim["segformer_matched_192x256__ContrastStretch_to_ContrastStretch"]["macro_miou"], "#475569"),
        ("PIv2->PIv2 (Ours)", suim_pi["segformer__PIv2_Full_to_PIv2_Full"]["macro_miou"], "#b91c1c"),
    ]
    x2 = np.arange(len(sf_items))
    b_sf = axes[1].bar(x2, [v for _, v, _ in sf_items], width=0.58, color=[c for _, _, c in sf_items])
    axes[1].axhline(suim["segformer_matched_192x256__Raw_to_raw_identity"]["macro_miou"], color="#1e293b", linestyle="--", linewidth=1.1)
    axes[1].set_xticks(x2, [k for k, _, _ in sf_items], fontsize=10.0, fontweight="bold", rotation=24, ha="right")
    axes[1].tick_params(axis="y", labelsize=10.0)
    axes[1].set_ylim(0.58, 0.692)
    axes[1].set_ylabel("SUIM SegFormer-B0 Macro mIoU (n=110)", fontsize=11.0, fontweight="bold")
    axes[1].set_title(
        f"SUIM ViT Transfer & Dispersion (UIEB γR={uieb_pi['V2_Full_TaskGated']['gamma_r']:.2f}, EUVP γR={euvp_pi['V2_Full_TaskGated']['gamma_r']:.2f})",
        fontweight="bold",
        fontsize=11.2,
    )
    axes[1].grid(axis="y", alpha=0.25)
    for b in b_sf:
        axes[1].annotate(f"{b.get_height():.4f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.6)

    fig.suptitle(
        "PI-ColorUNet v2 Component Ablation: Wavelength Dispersion, Haar Wavelet Shrinkage & Task-Gated Downstream Alignment",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_multi_format(fig, out_path)
    plt.close(fig)


def _draw_box(ax, x, y, w, h, title, sub="", fc="#eff6ff", ec="#1d4ed8", title_color="#0f172a", fs=9.0):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.014", facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2)
    ax.add_patch(box)
    if sub:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 0.85, color="#1e293b", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color, zorder=4)


def _draw_arrow(ax, x1, y1, x2, y2, color="#334155", ls="-", lw=1.45, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        linestyle=ls,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)


def make_fig5_architecture(out_path: Path) -> None:
    """Publication-grade block diagram of PI-ColorUNet v2, WaveletBottleneck, and DarkChannelCrossAttention."""
    fig, axes = plt.subplots(2, 1, figsize=(15.4, 9.0), gridspec_kw={"height_ratios": [1.22, 1.0]})

    # --- Top Panel: (a) End-to-End Physics-Decoupled & Task-Gated Architecture ---
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) End-to-End PI-ColorUNet v2 Architecture (341,484 params, 4.473 GMACs @ 256×256)", fontweight="bold", fontsize=11.4, pad=7)

    _draw_box(ax, 0.008, 0.48, 0.088, 0.22, "Raw Input x", r"$[0,1]^{3\times H\times W}$", fc="#f1f5f9", ec="#475569", fs=9.1)
    _draw_box(ax, 0.120, 0.48, 0.116, 0.22, "Encoder\nEnc1→Enc2", r"$w=24 \rightarrow 2w=48$", fc="#dbeafe", ec="#2563eb", fs=8.9)
    _draw_box(ax, 0.256, 0.48, 0.156, 0.22, "2D Haar DWT\nBottleneck (4w = 96)", "LL Conv+SE &\nHF Wiener–Stein", fc="#dcfce7", ec="#15803d", fs=8.8)
    _draw_box(ax, 0.432, 0.48, 0.118, 0.22, "Decoder\nDec2→Dec1", "U-Net Skips\n" + r"$F_{\mathrm{dec}}\in\mathbb{R}^{w\times H\times W}$", fc="#dbeafe", ec="#2563eb", fs=8.8)

    # Dual physical heads + Dark cue extractor (routed cleanly)
    _draw_box(ax, 0.580, 0.72, 0.168, 0.21, "Spectral Dispersion", r"$T_G\in[0.15,1],\;\gamma_R>1$" + "\n" + r"$T_R=T_G^{\gamma_R},\; T_B=T_G^{\gamma_B}$", fc="#fef3c7", ec="#d97706", fs=8.8)
    _draw_box(ax, 0.580, 0.45, 0.168, 0.21, "Dark-Channel\nCross-Attn", r"$F_{\mathrm{dec}}(Q)\times D(x)(K,V)$" + "\n" + r"$\rightarrow B_c(x)\in[0,1]^3$", fc="#fee2e2", ec="#dc2626", fs=8.8)
    _draw_box(ax, 0.580, 0.16, 0.168, 0.22, "Dark Cue Extractor", r"$\mathrm{Min}_7(\mathrm{min}_c),\;\mathrm{Min}_7(\mathrm{RGB})$" + "\nMax−Min Span (5 ch)", fc="#f8fafc", ec="#64748b", fs=8.6)

    # Inverse physics & alpha blending
    _draw_box(ax, 0.775, 0.57, 0.104, 0.24, "Physical\nInverse", r"$J_{\mathrm{phys}} =$" + "\n" + r"$(x-B_c)/T + \Delta$", fc="#ffedd5", ec="#ea580c", fs=8.8)
    _draw_box(ax, 0.775, 0.22, 0.104, 0.24, r"Confidence" + "\n" + r"Gate $\alpha(x)$", r"$[0.05, 1.0]^3$" + "\n" + r"$y=\alpha J_{\mathrm{phys}}+(1-\alpha)x$", fc="#f3e8ff", ec="#7c3aed", fs=8.6)
    _draw_box(ax, 0.905, 0.40, 0.086, 0.24, "Output\ny(x)", "Task-Safe\n" + r"$[0,1]^3$", fc="#ecfdf5", ec="#059669", fs=9.0)

    # Frozen training-only SegFormer feedback row (clear to left of Dark Cue)
    _draw_box(ax, 0.195, 0.06, 0.340, 0.21, "Frozen ImageNet SegFormer-B0 (Training Only)", r"Stages 0–2 $\psi_l(y)$ vs. $\psi_l(y_{\mathrm{gt}}),\;\lambda=(0.5, 0.3, 0.2)$, zero SUIM labels", fc="#faf5ff", ec="#9333ea", fs=8.7)

    _draw_arrow(ax, 0.098, 0.59, 0.118, 0.59)
    _draw_arrow(ax, 0.238, 0.59, 0.258, 0.59)
    _draw_arrow(ax, 0.413, 0.59, 0.431, 0.59)
    _draw_arrow(ax, 0.178, 0.705, 0.488, 0.705, color="#64748b", ls="--", rad=-0.19)
    _draw_arrow(ax, 0.550, 0.64, 0.578, 0.82)
    _draw_arrow(ax, 0.550, 0.58, 0.578, 0.55)
    _draw_arrow(ax, 0.550, 0.50, 0.772, 0.37, color="#7c3aed", ls=":", rad=0.14)
    _draw_arrow(ax, 0.052, 0.475, 0.578, 0.30, color="#475569", ls="-", rad=0.10)
    _draw_arrow(ax, 0.662, 0.382, 0.662, 0.448, color="#dc2626")
    _draw_arrow(ax, 0.747, 0.82, 0.773, 0.72, color="#ea580c")
    _draw_arrow(ax, 0.747, 0.55, 0.773, 0.65, color="#ea580c")
    _draw_arrow(ax, 0.826, 0.568, 0.826, 0.462, color="#7c3aed")
    _draw_arrow(ax, 0.879, 0.34, 0.903, 0.49, color="#059669")
    _draw_arrow(ax, 0.948, 0.398, 0.538, 0.14, color="#9333ea", ls="--", rad=-0.12)
    _draw_arrow(ax, 0.192, 0.16, 0.150, 0.475, color="#9333ea", ls="--", rad=0.12)

    # --- Bottom Panel: (b) Wavelet Wiener-Stein & Dark-Channel Cross-Attention Internals ---
    ax2 = axes[1]
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("(b) Internal Module Algebra: Orthonormal Wavelet Shrinkage (Left) & Dark-Channel Spatial Cross-Attention (Right)", fontweight="bold", fontsize=11.2, pad=7)

    ax2.add_patch(FancyBboxPatch((0.008, 0.05), 0.475, 0.89, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor="#f0fdf4", edgecolor="#16a34a", linewidth=1.25, linestyle="--", zorder=1))
    ax2.text(0.245, 0.89, "WaveletBottleneck (Exact Haar DWT/IDWT, err = 4.77e-7, 4w=96)", ha="center", fontsize=9.8, fontweight="bold", color="#166534")

    _draw_box(ax2, 0.018, 0.36, 0.090, 0.30, "Haar DWT\n2D", "Orthonormal\n2×2 Filter", fc="#dcfce7", ec="#15803d", fs=8.8)
    _draw_box(ax2, 0.138, 0.54, 0.205, 0.26, "Low-Freq LL Branch", "Depthwise-Sep Conv + SE\nOpponent Color Casts", fc="#ffffff", ec="#15803d", fs=8.7)
    _draw_box(ax2, 0.138, 0.13, 0.205, 0.30, "Wiener–Stein Shrinkage", "HF={LH,HL,HH}, τ(HF)>0\nHF⊙HF²/(HF²+τ²+ε)", fc="#ffffff", ec="#0d9488", fs=8.6)
    _draw_box(ax2, 0.372, 0.36, 0.100, 0.30, "Haar IDWT\n+ Fuse", "Skip Residual\nF_b + IDWT", fc="#dcfce7", ec="#15803d", fs=8.8)
    _draw_arrow(ax2, 0.110, 0.56, 0.135, 0.67, color="#15803d")
    _draw_arrow(ax2, 0.110, 0.46, 0.135, 0.28, color="#0d9488")
    _draw_arrow(ax2, 0.345, 0.67, 0.370, 0.56, color="#15803d")
    _draw_arrow(ax2, 0.345, 0.28, 0.370, 0.46, color="#0d9488")

    ax2.add_patch(FancyBboxPatch((0.515, 0.05), 0.477, 0.89, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor="#fef2f2", edgecolor="#dc2626", linewidth=1.25, linestyle="--", zorder=1))
    ax2.text(0.753, 0.89, r"DarkChannelCrossAttention (Unconstrained $B_c\in[0,1]^3,\;d_a=24$)", ha="center", fontsize=9.8, fontweight="bold", color="#991b1b")

    _draw_box(ax2, 0.528, 0.54, 0.145, 0.25, r"Query Proj $W_Q$", r"$F_{\mathrm{dec}}\rightarrow\mathrm{Pool}\leq 32\times 32$" + "\n" + r"$Q\in\mathbb{R}^{B\times N\times d_a}$", fc="#ffffff", ec="#2563eb", fs=8.7)
    _draw_box(ax2, 0.528, 0.14, 0.145, 0.27, r"$\mathrm{Pool}\leq 32\times 32 + K,V$", r"$D(x)\in\mathbb{R}^{5\times H\times W}$" + "\n" + r"$K,V\in\mathbb{R}^{B\times N\times d_a}$", fc="#ffffff", ec="#dc2626", fs=8.6)
    _draw_box(ax2, 0.708, 0.34, 0.142, 0.30, "Cross-Attention\nMap", r"$\mathrm{softmax}(Q K^\top/\sqrt{d_a})V$" + "\n→ Bilinear Upsample", fc="#fee2e2", ec="#b91c1c", fs=8.6)
    _draw_box(ax2, 0.880, 0.34, 0.102, 0.30, r"Backscatter" + "\n" + r"$B_c(x)$", r"$\sigma(\mathrm{Conv}(F_{\mathrm{dec}}$" + "\n" + r"$+ \mathrm{Ctx}))\in[0,1]^3$", fc="#ffedd5", ec="#ea580c", fs=8.6)
    _draw_arrow(ax2, 0.675, 0.66, 0.706, 0.54, color="#2563eb")
    _draw_arrow(ax2, 0.675, 0.28, 0.706, 0.44, color="#dc2626")
    _draw_arrow(ax2, 0.852, 0.49, 0.878, 0.49, color="#b91c1c")

    fig.tight_layout()
    _save_multi_format(fig, out_path)
    plt.close(fig)


def make_fig6_lambda_sweep(sweep_path: Path, out_path: Path) -> None:
    """Plot sensitivity Pareto curve over SegFormer task feedback weight lambda_task."""
    rows = json.loads(sweep_path.read_text(encoding="utf-8"))
    lams = [f"{r['lambda_task']:.2f}" for r in rows]
    x = np.arange(len(rows))
    psnr = [r["test_psnr_db"] for r in rows]
    lpips_v = [r["test_lpips"] for r in rows]
    sf_miou = [r["suim_segformer_miou"] for r in rows]
    dl_miou = [r["suim_deeplab_miou"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    ax1_r = axes[0].twinx()
    l1 = axes[0].plot(x, psnr, color="#1d4ed8", marker="s", linewidth=2.3, markersize=7.5, label="UIEB Test PSNR (dB)")
    l2 = ax1_r.plot(x, lpips_v, color="#7c3aed", marker="o", linewidth=2.3, markersize=7.5, label="UIEB Test LPIPS (lower=better)")
    axes[0].set_xticks(x, lams, fontsize=10.2, fontweight="bold")
    axes[0].tick_params(axis="y", labelsize=10.0)
    ax1_r.tick_params(axis="y", labelsize=10.0)
    axes[0].set_xlabel("Task Feedback Weight λ_task", fontsize=11.0, fontweight="bold")
    axes[0].set_ylabel("UIEB Test PSNR (dB)", color="#1d4ed8", fontsize=11.0, fontweight="bold")
    ax1_r.set_ylabel("UIEB Test LPIPS (AlexNet)", color="#7c3aed", fontsize=11.0, fontweight="bold")
    axes[0].set_title("Low-Level Fidelity vs. Perceptual LPIPS Trade-Off", fontweight="bold", fontsize=11.5)
    axes[0].set_ylim(17.656, 17.734)
    ax1_r.set_ylim(0.2725, 0.2815)
    axes[0].grid(True, alpha=0.25)
    for xi, pv, lv in zip(x, psnr, lpips_v):
        p_off = (-10, 10) if xi == 3 else (0, 8)
        l_off = (12, -15) if xi == 3 else ((0, -13) if xi == 4 else (0, 8))
        axes[0].annotate(f"{pv:.2f}", (xi, pv), xytext=p_off, textcoords="offset points", ha="center", fontsize=8.8, color="#1d4ed8", fontweight="bold")
        ax1_r.annotate(f"{lv:.4f}", (xi, lv), xytext=l_off, textcoords="offset points", ha="center", fontsize=8.8, color="#6d28d9", fontweight="bold")
    lines_0 = l1 + l2
    axes[0].legend(lines_0, [ln.get_label() for ln in lines_0], loc="lower center", bbox_to_anchor=(0.38, 0.04), fontsize=9.2, frameon=True, facecolor="white", framealpha=0.95)

    l3 = axes[1].plot(x, sf_miou, color="#0f766e", marker="^", linewidth=2.4, markersize=8.0, label="Zero-Shot SegFormer-B0 mIoU (ViT)")
    l4 = axes[1].plot(x, dl_miou, color="#dc2626", marker="D", linewidth=2.2, markersize=7.0, label="Zero-Shot DeepLabV3 mIoU (CNN)")
    axes[1].set_xticks(x, lams, fontsize=10.2, fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=10.0)
    axes[1].set_xlabel("Task Feedback Weight λ_task", fontsize=11.0, fontweight="bold")
    axes[1].set_ylabel("SUIM Zero-Shot Macro mIoU (n=110)", fontsize=11.0, fontweight="bold")
    axes[1].set_title("Downstream Semantic Alignment Sensitivity", fontweight="bold", fontsize=11.5)
    axes[1].set_ylim(0.573, 0.657)
    axes[1].grid(True, alpha=0.25)
    for xi, sv, dv in zip(x, sf_miou, dl_miou):
        axes[1].annotate(f"{sv:.4f}", (xi, sv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.8, color="#0f766e", fontweight="bold")
        axes[1].annotate(f"{dv:.4f}", (xi, dv), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.8, color="#dc2626", fontweight="bold")
    axes[1].legend(loc="center right", fontsize=9.4, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle(
        "Sensitivity Sweep Over SegFormer Task Feedback Weight λ_task (Stratified UIEB Train Subset → UIEB Test & SUIM Zero-Shot)",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_multi_format(fig, out_path)
    plt.close(fig)


def make_fig8_robotics_pipeline(out_path: Path) -> None:
    """Clean system block schematic of ROS 2 / MOOS-IvP embedded subsea perception payload."""
    fig, ax = plt.subplots(figsize=(14.5, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "Embedded Marine Robotics Payload Pipeline (ROS 2 / MOOS-IvP Front-End Integration)",
        fontweight="bold",
        fontsize=12.0,
        pad=8,
    )

    _draw_box(ax, 0.012, 0.37, 0.145, 0.28, "Subsea Camera Driver", "ROS 2 sensor_msgs/Image\nNormalized sRGB " + r"$x\in[0,1]^3$", fc="#f1f5f9", ec="#475569", fs=9.2)
    _draw_box(ax, 0.185, 0.37, 0.175, 0.28, "10-Feature Sea-Thru\nPhysical Pre-Gate", r"$\kappa=\beta_R/\beta_G,\; B_\infty,\; \bar{T}_{7\times 7}$" + "\n" + r"$\mathrm{ROC\text{-}AUC}\leq 0.8913$ ($\mathrm{CPU} < 2\,\mathrm{ms}$)", fc="#fef3c7", ec="#d97706", fs=9.2)
    _draw_box(ax, 0.388, 0.67, 0.185, 0.22, "Bypass Branch (ΔPSNR < 0)", "Near-field / High-clarity\nZero compute & telemetry waste", fc="#e2e8f0", ec="#64748b", fs=9.0)
    _draw_box(ax, 0.388, 0.14, 0.215, 0.38, "PI-ColorUNet v2 Engine\n(CUDA FP16 / Edge Co-Proc.)", "341k params · 4.473 GMACs\n• T4: 180 fps @ " + r"$256^2$ (40.8 MB)" + "\n• " + r"$\kappa < 1.0$" + " gate · Haar Wiener–Stein", fc="#dbeafe", ec="#2563eb", fs=8.8)
    _draw_box(ax, 0.635, 0.37, 0.135, 0.28, "Task-Safe Mux", r"Confidence $\alpha(x)$" + "\n" + r"$y_{\mathrm{out}}\in[0,1]^3$", fc="#dcfce7", ec="#15803d", fs=9.2)
    _draw_box(ax, 0.794, 0.57, 0.194, 0.28, "Semantic Scene Parser", "SegFormer-B0 / DeepLabV3\n8-class SUIM + Boundary IoU", fc="#ede9fe", ec="#6d28d9", fs=9.0)
    _draw_box(ax, 0.794, 0.13, 0.194, 0.30, "AUV / ROV Autonomy Bus", "MOOS-IvP  |  VIO-SLAM\nTether Telemetry Compression", fc="#fee2e2", ec="#b91c1c", fs=9.3)

    _draw_arrow(ax, 0.157, 0.51, 0.185, 0.51)
    _draw_arrow(ax, 0.360, 0.58, 0.388, 0.78, color="#64748b")
    _draw_arrow(ax, 0.360, 0.44, 0.388, 0.34, color="#2563eb")
    _draw_arrow(ax, 0.573, 0.78, 0.635, 0.56, color="#64748b")
    _draw_arrow(ax, 0.603, 0.34, 0.635, 0.45, color="#2563eb")
    _draw_arrow(ax, 0.770, 0.56, 0.800, 0.71, color="#6d28d9")
    _draw_arrow(ax, 0.770, 0.46, 0.800, 0.28, color="#b91c1c")

    ax.text(0.352, 0.75, "ΔPSNR < 0", fontsize=8.4, fontweight="bold", color="#475569", ha="center", bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88))
    ax.text(0.352, 0.25, "Enhance", fontsize=8.4, fontweight="bold", color="#1d4ed8", ha="center", bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88))

    fig.tight_layout()
    _save_multi_format(fig, out_path)
    plt.close(fig)


def main() -> None:
    res = Path("results")
    uieb = json.loads((res / "uieb_rev2_summary.json").read_text(encoding="utf-8"))
    euvp = json.loads((res / "euvp_dark_rev2_summary.json").read_text(encoding="utf-8"))
    uieb_pi = json.loads((res / "uieb_piv2_summary.json").read_text(encoding="utf-8"))
    euvp_pi = json.loads((res / "euvp_dark_piv2_summary.json").read_text(encoding="utf-8"))
    p1401 = json.loads((res / "uid2021_rev2_p1401_summary.json").read_text(encoding="utf-8"))
    phys = json.loads((res / "physical_regime_classifier.json").read_text(encoding="utf-8"))
    suim = json.loads((res / "suim_rev2_complete_summary.json").read_text(encoding="utf-8"))
    suim_pi = json.loads((res / "suim_piv2_summary.json").read_text(encoding="utf-8"))

    make_fig1(uieb, euvp, uieb_pi, euvp_pi, res / "fig1_sota_restoration_regimes.png")
    make_fig2(p1401, phys, res / "fig2_physical_classifier_and_iqa.png")
    make_fig3(suim, suim_pi, res / "fig3_suim_cnn_vit_2x2.png")
    make_fig4(uieb_pi, euvp_pi, suim, suim_pi, res / "fig4_piv2_ablation_physics.png")
    make_fig5_architecture(res / "fig5_piv2_architecture_diagram.png")
    sweep_p = res / "joe_lambda_sweep.json"
    if sweep_p.is_file():
        make_fig6_lambda_sweep(sweep_p, res / "fig6_lambda_sensitivity.png")
    make_fig8_robotics_pipeline(res / "fig8_robotics_payload_pipeline.png")
    print("Generated figures successfully.")


if __name__ == "__main__":
    main()
