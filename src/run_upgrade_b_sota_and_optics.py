"""Upgrade B: Pretrained Water-Net & FUnIE-GAN SOTA inference, LPIPS, and optical decision boundaries."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import cv2
import lpips
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn.functional as F

from underwater_suite import (
    PI_ColorUNet,
    ResidualUNet,
    WaterGatedFusionNet,
    compute_full_ref_metrics,
    compute_uciqe,
    compute_uiqm,
    discover_pairs,
    enhance_clahe_lab,
    enhance_contrast_stretch,
    enhance_gray_world,
    enhance_raw_identity,
    float01_to_pil,
    make_torch_predictor,
    pil_to_float01,
)

sys.path.insert(0, str(Path(__file__).resolve().parent / "external_funie"))
from funiegan import GeneratorFunieGAN  # noqa: E402


def compute_optical_descriptors(img01: np.ndarray) -> Dict[str, float]:
    """Compute physical underwater optical descriptors on an RGB image in [0, 1]."""
    r, g, b = img01[..., 0], img01[..., 1], img01[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mean_r, mean_g, mean_b = float(r.mean()), float(g.mean()), float(b.mean())
    red_deficit = 0.5 * (mean_g + mean_b) - mean_r
    rms_contrast = float(lum.std())
    lap = cv2.Laplacian((lum * 255.0).astype(np.float32), cv2.CV_32F)
    log_lap = float(math.log1p(float(np.var(lap))))
    return {
        "mean_luminance": float(lum.mean()),
        "red_deficit": float(red_deficit),
        "rms_contrast": rms_contrast,
        "log_laplacian": log_lap,
    }


def make_waternet_predictor() -> Tuple[Callable[[Image.Image], Image.Image], int]:
    preprocess, postprocess, wn = torch.hub.load("tnwei/waternet", "waternet", pretrained=True, trust_repo=True)
    wn.eval()
    params = sum(p.numel() for p in wn.parameters())

    def _predict(image: Image.Image) -> Image.Image:
        rgb_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w = rgb_u8.shape[:2]
        # WaterNet uses no strided downsampling, but guard large images smoothly
        rgb_t, wb_t, he_t, gc_t = preprocess(rgb_u8)
        with torch.inference_mode():
            out_t = wn(rgb_t, wb_t, he_t, gc_t)
        out_u8 = postprocess(out_t)[0][:h, :w]
        return Image.fromarray(out_u8, mode="RGB")

    return _predict, params


def make_funie_predictor() -> Tuple[Callable[[Image.Image], Image.Image], int]:
    gen = GeneratorFunieGAN()
    gen.load_state_dict(
        torch.load(Path(__file__).resolve().parent / "external_funie" / "funie_generator.pth", map_location="cpu", weights_only=True)
    )
    gen.eval()
    params = sum(p.numel() for p in gen.parameters())

    def _predict(image: Image.Image) -> Image.Image:
        arr = pil_to_float01(image)
        h, w = arr.shape[:2]
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        ph, pw = (-h) % 32, (-w) % 32
        if ph or pw:
            t = F.pad(t, (0, pw, 0, ph), mode="replicate")
        with torch.inference_mode():
            out = gen(t)[0, :, :h, :w]
        out01 = ((out + 1.0) * 0.5).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        return float01_to_pil(out01)

    return _predict, params


def evaluate_dataset(
    dataset: str,
    methods: Dict[str, Callable[[Image.Image], Image.Image]],
    loss_alex: torch.nn.Module,
) -> pd.DataFrame:
    root = Path("data") / dataset
    test_pairs = discover_pairs(root / "test" / "inputs", root / "test" / "references")
    rows = []
    for idx, (x_path, y_path) in enumerate(test_pairs):
        with Image.open(x_path) as xi, Image.open(y_path) as yi:
            x_rgb = xi.convert("RGB")
            y_rgb = yi.convert("RGB")
            x01 = pil_to_float01(x_rgb)
            ref01 = pil_to_float01(y_rgb)
            optics = compute_optical_descriptors(x01)
            ref_lp = torch.from_numpy(ref01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            for m_name, fn in methods.items():
                t0 = time.perf_counter()
                pred_img = fn(x_rgb.copy()).convert("RGB")
                dt = time.perf_counter() - t0
                pred01 = pil_to_float01(pred_img)
                fr = compute_full_ref_metrics(pred01, ref01, data_range=1.0)
                pred_lp = torch.from_numpy(pred01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
                with torch.inference_mode():
                    lp_val = float(loss_alex(pred_lp, ref_lp))
                uiqm_v = compute_uiqm(pred01)["uiqm"]
                uciqe_v = compute_uciqe(pred01)
                rows.append(
                    {
                        "dataset": dataset,
                        "image": x_path.name,
                        "method": m_name,
                        "runtime_seconds": dt,
                        "mse": fr["mse"],
                        "mae": fr["mae"],
                        "psnr_db": fr["psnr_db"],
                        "ssim": fr["ssim"],
                        "lpips_alex": lp_val,
                        "uiqm": uiqm_v,
                        "uciqe": uciqe_v,
                        **optics,
                    }
                )
        if (idx + 1) % 100 == 0 or (idx + 1) == len(test_pairs):
            print(f"  [{dataset}] {idx + 1}/{len(test_pairs)} test images evaluated", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path("results") / f"{dataset.lower()}_upgraded_results.csv", index=False)
    return df


def main() -> None:
    loss_alex = lpips.LPIPS(net="alex").eval()
    wn_fn, wn_params = make_waternet_predictor()
    fg_fn, fg_params = make_funie_predictor()
    print(f"Loaded Water-Net ({wn_params:,} params) & FUnIE-GAN ({fg_params:,} params)")

    ckpt_dir = Path("results/checkpoints")
    all_summaries = {}

    for ds in ["UIEB", "EUVP_Dark"]:
        methods: Dict[str, Callable[[Image.Image], Image.Image]] = {
            "raw_identity": enhance_raw_identity,
            "contrast_stretch": enhance_contrast_stretch,
            "gray_world": enhance_gray_world,
            "clahe_lab": enhance_clahe_lab,
            "WaterNet_pretrained": wn_fn,
            "FUnIE_GAN_pretrained": fg_fn,
        }
        for name, cls, w_arg in [
            ("WaterGatedFusionNet", WaterGatedFusionNet, 16),
            ("ResidualUNet_L1", ResidualUNet, 24),
            ("PI_ColorUNet_MultiLoss", PI_ColorUNet, 24),
        ]:
            p = ckpt_dir / f"{ds}_{name}_best.pt"
            mdl = cls(width=w_arg)
            mdl.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"])
            methods[name] = make_torch_predictor(mdl)

        other_ds = "EUVP_Dark" if ds == "UIEB" else "UIEB"
        p_cross = ckpt_dir / f"{other_ds}_PI_ColorUNet_MultiLoss_best.pt"
        if p_cross.is_file():
            m_cross = PI_ColorUNet(width=24)
            m_cross.load_state_dict(torch.load(p_cross, map_location="cpu", weights_only=True)["model_state_dict"])
            methods[f"PI_ColorUNet_from_{other_ds}"] = make_torch_predictor(m_cross)

        df = evaluate_dataset(ds, methods, loss_alex)
        agg = {}
        for m_name, sub in df.groupby("method", sort=False):
            agg[m_name] = {
                "n": int(len(sub)),
                "psnr_mean": float(sub["psnr_db"].mean()),
                "psnr_std": float(sub["psnr_db"].std(ddof=1)),
                "ssim_mean": float(sub["ssim"].mean()),
                "lpips_mean": float(sub["lpips_alex"].mean()),
                "uiqm_mean": float(sub["uiqm"].mean()),
                "uciqe_mean": float(sub["uciqe"].mean()),
                "runtime_ms": float(sub["runtime_seconds"].mean() * 1000.0),
            }
        all_summaries[ds] = agg
        print(f"\n=== {ds} UPGRADED SUMMARY ===")
        for m, s in agg.items():
            print(
                f"  {m:28s} | PSNR={s['psnr_mean']:.3f} | SSIM={s['ssim_mean']:.4f} | "
                f"LPIPS={s['lpips_mean']:.4f} | UIQM={s['uiqm_mean']:.3f} | {s['runtime_ms']:.1f}ms"
            )

    # Quantified optical decision boundary analysis across N = 641 (EUVP_Dark + UIEB)
    df_all = pd.concat(
        [pd.read_csv("results/uieb_upgraded_results.csv"), pd.read_csv("results/euvp_dark_upgraded_results.csv")],
        ignore_index=True,
    )
    piv_psnr = df_all.pivot(index=["dataset", "image"], columns="method", values="psnr_db")
    piv_lp = df_all.pivot(index=["dataset", "image"], columns="method", values="lpips_alex")
    opt_df = df_all[df_all["method"] == "raw_identity"].set_index(["dataset", "image"])[
        ["mean_luminance", "red_deficit", "rms_contrast", "log_laplacian"]
    ]
    joined = opt_df.join(piv_psnr)
    joined["delta_funie_vs_stretch"] = joined["FUnIE_GAN_pretrained"] - joined["contrast_stretch"]
    joined["delta_waternet_vs_raw"] = joined["WaterNet_pretrained"] - joined["raw_identity"]
    joined["delta_funie_vs_raw"] = joined["FUnIE_GAN_pretrained"] - joined["raw_identity"]
    joined["delta_stretch_vs_raw"] = joined["contrast_stretch"] - joined["raw_identity"]

    # Correlations between optical descriptors and improvement deltas
    boundary_analysis = {"n_total": int(len(joined)), "correlations": {}, "luminance_bins": {}}
    for target_col in ["delta_funie_vs_stretch", "delta_waternet_vs_raw", "delta_funie_vs_raw", "delta_stretch_vs_raw"]:
        boundary_analysis["correlations"][target_col] = {
            feat: float(spearmanr(joined[feat], joined[target_col]).statistic)
            for feat in ["mean_luminance", "red_deficit", "rms_contrast", "log_laplacian"]
        }

    # Quantile bins of mean_luminance to expose the regime crossover quantitatively
    joined["lum_bin"] = pd.qcut(joined["mean_luminance"], q=4, labels=["Q1_VeryDark", "Q2_Low", "Q3_Mid", "Q4_Bright"])
    for b_name, sub in joined.groupby("lum_bin", observed=False):
        boundary_analysis["luminance_bins"][str(b_name)] = {
            "n": int(len(sub)),
            "lum_range": [float(sub["mean_luminance"].min()), float(sub["mean_luminance"].max())],
            "red_deficit_mean": float(sub["red_deficit"].mean()),
            "raw_psnr": float(sub["raw_identity"].mean()),
            "stretch_psnr": float(sub["contrast_stretch"].mean()),
            "waternet_psnr": float(sub["WaterNet_pretrained"].mean()),
            "funie_psnr": float(sub["FUnIE_GAN_pretrained"].mean()),
            "funie_win_rate_vs_stretch": float((sub["delta_funie_vs_stretch"] > 0).mean()),
        }

    all_summaries["optical_decision_boundary"] = boundary_analysis
    all_summaries["pretrained_params"] = {"WaterNet": wn_params, "FUnIE_GAN": fg_params}
    Path("results/upgraded_enhancement_summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print("\n=== QUANTIFIED OPTICAL LUMINANCE BINS (N=641) ===")
    print(json.dumps(boundary_analysis["luminance_bins"], indent=2))


if __name__ == "__main__":
    main()
