"""Step 3: Evaluate pretrained Water-Net & FUnIE-GAN + LPIPS (AlexNet) on UIEB & EUVP_Dark, and fit optical decision boundaries."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict

import lpips
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "external_funie"))

from funiegan import GeneratorFunieGAN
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


def make_waternet_predictor() -> Callable[[Image.Image], Image.Image]:
    preprocess, postprocess, wn = torch.hub.load("tnwei/waternet", "waternet", pretrained=True, trust_repo=True)
    wn.eval()

    def _predict(image: Image.Image) -> Image.Image:
        arr_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        rgb_ten, wb_ten, he_ten, gc_ten = preprocess(arr_u8)
        with torch.inference_mode():
            out_ten = wn(rgb_ten, wb_ten, he_ten, gc_ten)
        out_u8 = postprocess(out_ten)[0]
        return Image.fromarray(out_u8, mode="RGB")

    return _predict


def make_funiegan_predictor() -> Callable[[Image.Image], Image.Image]:
    gen = GeneratorFunieGAN()
    gen.load_state_dict(torch.load("src/external_funie/funie_generator.pth", map_location="cpu", weights_only=True))
    gen.eval()

    def _predict(image: Image.Image) -> Image.Image:
        arr01 = pil_to_float01(image)
        t = torch.from_numpy(arr01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        h, w = t.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        tp = F.pad(t, (0, pw, 0, ph), mode="replicate") if (ph or pw) else t
        with torch.inference_mode():
            out = gen(tp)[..., :h, :w]
        out01 = torch.clamp((out[0] + 1.0) * 0.5, 0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        return float01_to_pil(out01)

    return _predict


def eval_dataset(dataset: str, lpips_fn) -> dict:
    root = Path("data") / dataset
    test_pairs = discover_pairs(root / "test" / "inputs", root / "test" / "references")
    ckpt_dir = Path("results/checkpoints")
    other_ds = "EUVP_Dark" if dataset == "UIEB" else "UIEB"

    methods: Dict[str, Callable[[Image.Image], Image.Image]] = {
        "raw_identity": enhance_raw_identity,
        "contrast_stretch": enhance_contrast_stretch,
        "gray_world": enhance_gray_world,
        "clahe_lab": enhance_clahe_lab,
        "WaterNet_Pretrained": make_waternet_predictor(),
        "FUnIEGAN_Pretrained": make_funiegan_predictor(),
    }

    for name, arch, ckpt_name in [
        ("WaterGatedFusionNet", WaterGatedFusionNet(16), f"{dataset}_WaterGatedFusionNet_best.pt"),
        ("ResidualUNet_L1", ResidualUNet(24), f"{dataset}_ResidualUNet_L1_best.pt"),
        ("PI_ColorUNet_MultiLoss", PI_ColorUNet(24), f"{dataset}_PI_ColorUNet_MultiLoss_best.pt"),
        (f"PI_ColorUNet_from_{other_ds}", PI_ColorUNet(24), f"{other_ds}_PI_ColorUNet_MultiLoss_best.pt"),
    ]:
        p = ckpt_dir / ckpt_name
        if p.is_file():
            arch.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"])
            methods[name] = make_torch_predictor(arch)

    rows = []
    for idx, (x_path, y_path) in enumerate(test_pairs):
        with Image.open(x_path) as xi, Image.open(y_path) as yi:
            x_rgb = xi.convert("RGB")
            y_rgb = yi.convert("RGB")
            ref01 = pil_to_float01(y_rgb)
            ref_t = torch.from_numpy(ref01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            for m_name, fn in methods.items():
                t0 = time.perf_counter()
                pred_img = fn(x_rgb.copy()).convert("RGB")
                elapsed = time.perf_counter() - t0
                pred01 = pil_to_float01(pred_img)
                fr = compute_full_ref_metrics(pred01, ref01, data_range=1.0)
                pred_t = torch.from_numpy(pred01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
                with torch.inference_mode():
                    lp = float(lpips_fn(pred_t, ref_t))
                uiqm_v = compute_uiqm(pred01)["uiqm"]
                uciqe_v = compute_uciqe(pred01)
                rows.append(
                    {
                        "image": x_path.name,
                        "method": m_name,
                        "runtime_ms": elapsed * 1000.0,
                        "psnr_db": fr["psnr_db"],
                        "ssim": fr["ssim"],
                        "lpips": lp,
                        "mse": fr["mse"],
                        "mae": fr["mae"],
                        "uiqm": uiqm_v,
                        "uciqe": uciqe_v,
                    }
                )
        if (idx + 1) % 100 == 0 or (idx + 1) == len(test_pairs):
            print(f"[{dataset}] {idx + 1}/{len(test_pairs)} test images evaluated", flush=True)

    df = pd.DataFrame(rows)
    csv_out = Path("results") / f"{dataset.lower()}_upgraded_results.csv"
    df.to_csv(csv_out, index=False)

    agg = {}
    for m_name, sub in df.groupby("method", sort=False):
        agg[m_name] = {
            "n": int(len(sub)),
            "psnr_mean": float(sub["psnr_db"].mean()),
            "psnr_std": float(sub["psnr_db"].std(ddof=1)),
            "ssim_mean": float(sub["ssim"].mean()),
            "ssim_std": float(sub["ssim"].std(ddof=1)),
            "lpips_mean": float(sub["lpips"].mean()),
            "lpips_std": float(sub["lpips"].std(ddof=1)),
            "uiqm_mean": float(sub["uiqm"].mean()),
            "uciqe_mean": float(sub["uciqe"].mean()),
            "runtime_ms_mean": float(sub["runtime_ms"].mean()),
        }

    # Optical boundary correlation: correlate optical descriptors of raw input with Delta-PSNR vs raw
    opt_df = pd.read_csv("results/optical_descriptors_test.csv")
    opt_ds = opt_df[opt_df["dataset"] == dataset]
    raw_df = df[df["method"] == "raw_identity"][["image", "psnr_db", "lpips"]].rename(
        columns={"psnr_db": "raw_psnr", "lpips": "raw_lpips"}
    )
    boundary_stats = {}
    for m_name in ["contrast_stretch", "WaterNet_Pretrained", "FUnIEGAN_Pretrained", "PI_ColorUNet_MultiLoss"]:
        if m_name not in set(df["method"]):
            continue
        m_df = df[df["method"] == m_name].merge(raw_df, on="image").merge(opt_ds, on="image")
        m_df["delta_psnr"] = m_df["psnr_db"] - m_df["raw_psnr"]
        corrs = {}
        for feat in ["mean_luminance", "red_deficit", "rms_contrast", "dark_channel_proxy", "laplacian_var"]:
            r, p = spearmanr(m_df[feat], m_df["delta_psnr"])
            corrs[feat] = {"spearman_rho": float(r), "p": float(p)}
        boundary_stats[m_name] = {
            "win_rate_vs_raw": float((m_df["delta_psnr"] > 0).mean()),
            "mean_delta_psnr": float(m_df["delta_psnr"].mean()),
            "descriptor_correlations": corrs,
        }

    summary = {"dataset": dataset, "metrics_by_method": agg, "optical_boundary": boundary_stats}
    Path("results", f"{dataset.lower()}_upgraded_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    # Quick non-multiple-of-32 sanity check
    dummy = Image.fromarray(np.random.randint(0, 255, (113, 179, 3), dtype=np.uint8))
    for name, fn in [("WaterNet", make_waternet_predictor()), ("FUnIEGAN", make_funiegan_predictor())]:
        out = fn(dummy)
        assert out.size == dummy.size, f"{name} size mismatch: {out.size}"
    print("Pretrained Water-Net and FUnIEGAN arbitrary-size sanity check passed.")

    lpips_fn = lpips.LPIPS(net="alex").eval()
    for ds in ["UIEB", "EUVP_Dark"]:
        s = eval_dataset(ds, lpips_fn)
        print(f"\n=== {ds} UPGRADED SUMMARY ===")
        for m, v in s["metrics_by_method"].items():
            print(
                f"  {m:28s} | PSNR={v['psnr_mean']:.3f} | SSIM={v['ssim_mean']:.4f} | "
                f"LPIPS={v['lpips_mean']:.4f} | UIQM={v['uiqm_mean']:.3f} | {v['runtime_ms_mean']:.1f}ms"
            )


if __name__ == "__main__":
    main()
