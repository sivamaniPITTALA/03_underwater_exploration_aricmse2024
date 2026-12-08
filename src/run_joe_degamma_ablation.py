"""IEEE JOE [A.1] Radiometric Linearization Bound & De-Gamma Ablation.

Compares:
  - Path 1 (sRGB Direct):      x -> PI-ColorUNet v2 -> J_hat_srgb
  - Path 2a (Power-Law 2.2):   x^2.2 -> PI-ColorUNet v2 -> (J_hat_lin)^(1/2.2)
  - Path 2b (IEC 61966-2-1):   EOTF^{-1}(x) -> PI-ColorUNet v2 -> EOTF(J_hat_lin)

Also verifies exact analytical linearization bounds max_{x in [0,1]} |x - EOTF^{-1}(x)|.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image
import torch

from pi_colorunet_v2 import LinearRadianceEOTF, PI_ColorUNetV2
from underwater_suite import compute_full_ref_metrics, discover_pairs, pil_to_float01, set_global_seed


def compute_analytical_bounds() -> Dict[str, float]:
    grid = torch.linspace(0.0, 1.0, 100001)
    eotf_g22 = LinearRadianceEOTF(mode="gamma22", eps=1e-7)
    eotf_iec = LinearRadianceEOTF(mode="iec_srgb", eps=1e-7)
    diff_g22 = torch.abs(grid - eotf_g22.to_linear(grid))
    diff_iec = torch.abs(grid - eotf_iec.to_linear(grid))
    idx_g22 = int(torch.argmax(diff_g22).item())
    idx_iec = int(torch.argmax(diff_iec).item())
    return {
        "max_diff_gamma22": float(diff_g22[idx_g22].item()),
        "argmax_x_gamma22": float(grid[idx_g22].item()),
        "max_diff_iec_srgb": float(diff_iec[idx_iec].item()),
        "argmax_x_iec_srgb": float(grid[idx_iec].item()),
        "residual_tanh_bound": 0.20,
        "min_transmission_clamp": 0.12,
    }


def evaluate_dataset(
    dataset: str,
    ckpt_path: Path,
    device: torch.device,
    max_images: int = 0,
) -> List[Dict[str, float | str]]:
    root = Path("data") / dataset
    pairs = discover_pairs(root / "test" / "inputs", root / "test" / "references")
    if max_images > 0:
        pairs = pairs[:max_images]

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = PI_ColorUNetV2(width=24, use_spectral_physics=True, use_wavelet=True, use_residual_gate=True).to(device).eval()
    model.load_state_dict(state)

    eotf_g22 = LinearRadianceEOTF(mode="gamma22").to(device).eval()
    eotf_iec = LinearRadianceEOTF(mode="iec_srgb").to(device).eval()

    rows: List[Dict[str, float | str]] = []
    with torch.inference_mode():
        for x_path, y_path in pairs:
            with Image.open(x_path) as xi, Image.open(y_path) as yi:
                x_np = pil_to_float01(xi)
                y_np = pil_to_float01(yi)
            x_t = torch.from_numpy(x_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

            out_p1 = model(x_t).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            out_g22 = eotf_g22.to_srgb(model(eotf_g22.to_linear(x_t))).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            out_iec = eotf_iec.to_srgb(model(eotf_iec.to_linear(x_t))).squeeze(0).cpu().numpy().transpose(1, 2, 0)

            gt_p1 = compute_full_ref_metrics(out_p1, y_np, data_range=1.0)
            gt_g22 = compute_full_ref_metrics(out_g22, y_np, data_range=1.0)
            gt_iec = compute_full_ref_metrics(out_iec, y_np, data_range=1.0)
            div_g22 = compute_full_ref_metrics(out_g22, out_p1, data_range=1.0)
            div_iec = compute_full_ref_metrics(out_iec, out_p1, data_range=1.0)

            rows.append(
                {
                    "dataset": dataset,
                    "image": x_path.name,
                    "p1_srgb_psnr": gt_p1["psnr_db"],
                    "p1_srgb_ssim": gt_p1["ssim"],
                    "p2a_g22_psnr": gt_g22["psnr_db"],
                    "p2a_g22_ssim": gt_g22["ssim"],
                    "p2b_iec_psnr": gt_iec["psnr_db"],
                    "p2b_iec_ssim": gt_iec["ssim"],
                    "div_p1_vs_g22_l1": div_g22["mae"],
                    "div_p1_vs_g22_ssim": div_g22["ssim"],
                    "div_p1_vs_iec_l1": div_iec["mae"],
                    "div_p1_vs_iec_ssim": div_iec["ssim"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=0, help="Optional cap per dataset for fast smoke checks")
    args = parser.parse_args()

    set_global_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bounds = compute_analytical_bounds()

    all_rows: List[Dict[str, float | str]] = []
    for ds, ckpt_name in [
        ("UIEB", "UIEB_PIv2_V2_Full_TaskGated_best.pt"),
        ("EUVP_Dark", "EUVP_Dark_PIv2_V2_Full_TaskGated_best.pt"),
    ]:
        candidates = [
            Path("results/checkpoints") / ckpt_name,
            Path("results/checkpoints_gpu") / f"pi_colorunet_v2_256_converged_{ds}.pth",
            Path("/content/drive/MyDrive/underwater_data/checkpoints_gpu") / f"pi_colorunet_v2_256_converged_{ds}.pth",
            Path("/content/drive/MyDrive/underwater_data/checkpoints_gpu") / f"{ds}_PI_ColorUNetV2_w24_200ep_best.pt",
        ]
        ckpt_p = next((p for p in candidates if p.is_file()), None)
        if ckpt_p is None or not (Path("data") / ds).is_dir():
            print(f"Skipping {ds}: missing checkpoint or dataset folder")
            continue
        print(f"Running de-gamma ablation on {ds} ({device}, ckpt={ckpt_p})...")
        all_rows.extend(evaluate_dataset(ds, ckpt_p, device, max_images=args.max_images))

    if not all_rows:
        print("No datasets evaluated (missing checkpoints or data/); analytical bounds only.")
        print(json.dumps({"analytical_bounds": bounds, "datasets": {}}, indent=2))
        return

    df = pd.DataFrame(all_rows)
    out_csv = Path("results/joe_degamma_ablation.csv")
    df.to_csv(out_csv, index=False)

    summary = {"analytical_bounds": bounds, "datasets": {}}
    for ds, grp in df.groupby("dataset"):
        summary["datasets"][str(ds)] = {
            "n": int(len(grp)),
            "p1_srgb_psnr": float(grp["p1_srgb_psnr"].mean()),
            "p1_srgb_ssim": float(grp["p1_srgb_ssim"].mean()),
            "p2a_g22_psnr": float(grp["p2a_g22_psnr"].mean()),
            "p2a_g22_ssim": float(grp["p2a_g22_ssim"].mean()),
            "p2b_iec_psnr": float(grp["p2b_iec_psnr"].mean()),
            "p2b_iec_ssim": float(grp["p2b_iec_ssim"].mean()),
            "div_p1_vs_g22_l1": float(grp["div_p1_vs_g22_l1"].mean()),
            "div_p1_vs_g22_ssim": float(grp["div_p1_vs_g22_ssim"].mean()),
            "div_p1_vs_iec_l1": float(grp["div_p1_vs_iec_l1"].mean()),
            "div_p1_vs_iec_ssim": float(grp["div_p1_vs_iec_ssim"].mean()),
        }

    out_json = Path("results/joe_degamma_ablation.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
