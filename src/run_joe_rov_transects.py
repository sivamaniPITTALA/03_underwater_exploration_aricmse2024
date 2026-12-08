"""Run qualitative enhancement & Sea-Thru proxy audit on real public-domain NOAA OER ROV transects."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pi_colorunet_v2 import PI_ColorUNetV2
from run_rev2_physical_regime_classifier import compute_physical_sea_thru_features
from run_rev2_suim_complete import make_funie_fn, make_ust_fn
from underwater_suite import pil_to_float01

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "path"


def main() -> None:
    torch.set_num_threads(10)
    rov_dir = ROOT / "data/oceanic_rov"
    scenes = [
        ("noaa_daisy_bank_rov.jpg", "Daisy Bank Benthic Sponge Transect (NOAA OER)", "UIEB"),
        ("noaa_pockmark_rov.jpg", "Seafloor Push-Corer & Sediment Plume (NOAA OER)", "UIEB"),
        ("noaa_dike_coral_rov.jpg", "Deep Discoverer ROV on Volcanic Coral Dike (NOAA OER)", "EUVP_Dark"),
        ("noaa_yorktown_wreck_rov.jpg", "USS Yorktown Abyssal Wreck Floodlight (NOAA OER)", "EUVP_Dark"),
    ]

    funie_fn = make_funie_fn()
    ust_fn = make_ust_fn()

    piv2_models = {}
    for ds in ("UIEB", "EUVP_Dark"):
        m = PI_ColorUNetV2(width=24, use_spectral_physics=True, use_wavelet=True, use_residual_gate=True)
        m.load_state_dict(torch.load(ROOT / f"results/checkpoints/{ds}_PIv2_V2_Full_TaskGated_best.pt", map_location="cpu", weights_only=True))
        m.eval()
        piv2_models[ds] = m

    records = []
    fig, axes = plt.subplots(len(scenes), 5, figsize=(15.8, 10.6))
    col_titles = [
        "Raw ROV Capture",
        "FUnIE-GAN (RAL 20)",
        "U-Shape Trans. (TIP 23)",
        "PI-ColorUNet v2 (Ours)",
        "Learned Veiling B_c(x)",
    ]

    for r_idx, (fname, label, model_tag) in enumerate(scenes):
        p = rov_dir / fname
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            # Evaluate at tractable 512-width preserving 16:9 / 4:3 ROV aspect ratio
            tw = 512
            th = max(256, int(round(rgb.height * (tw / rgb.width) / 16) * 16))
            im_eval = rgb.resize((tw, th), Image.Resampling.BILINEAR)

        arr01 = pil_to_float01(im_eval)
        phys = compute_physical_sea_thru_features(arr01)
        out_funie = np.asarray(funie_fn(im_eval), dtype=np.float32) / 255.0
        out_ust = np.asarray(ust_fn(im_eval), dtype=np.float32) / 255.0

        mod = piv2_models[model_tag]
        xt = torch.from_numpy(arr01.copy()).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            out_t, aux = mod.forward_with_aux(xt)
        out_pi = out_t[0].permute(1, 2, 0).cpu().numpy()
        b_map = np.clip(aux["backscatter"][0].permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)
        tr_mean = float(aux["transmission"][0, 0].mean().item())
        b_mean = float(b_map.mean())
        a_mean = float(aux["alpha"].mean().item())

        records.append(
            {
                "scene": fname,
                "label": label,
                "ckpt_domain": model_tag,
                "eval_wh": [tw, th],
                "sea_thru": phys,
                "piv2_tr_mean": tr_mean,
                "piv2_b_mean": b_mean,
                "piv2_alpha_mean": a_mean,
            }
        )

        imgs_row = [arr01, out_funie, out_ust, out_pi, b_map]
        for c_idx, img_disp in enumerate(imgs_row):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(img_disp, 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight="bold", fontsize=11.0, pad=6)
            if c_idx == 0:
                ax.set_ylabel(
                    f"({chr(97+r_idx)}) {fname.replace('noaa_', '').replace('_rov.jpg', '').replace('_', ' ').title()}\n"
                    f"B_R/B_G={phys['veiling_r_over_g']:.2f}, β_R/β_G={phys['beta_rg_ratio']:.2f}",
                    fontsize=9.2,
                    fontweight="bold",
                    labelpad=6,
                )
            if c_idx == 3:
                ax.set_xlabel(f"[{model_tag}] T̄_R={tr_mean:.2f}, ᾱ={a_mean:.2f}", fontsize=8.8)
            elif c_idx == 4:
                ax.set_xlabel(f"Mean Veiling B̄={b_mean:.3f}", fontsize=8.8)

    fig.suptitle(
        "Qualitative Verification on Public-Domain NOAA Ocean Exploration ROV Survey Transects (Unseen Field Imagery)",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout()
    out_png = ROOT / "results/fig7_noaa_rov_transects.png"
    for ext in (".pdf", ".eps", ".svg"):
        fig.savefig(out_png.with_suffix(ext), bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    (ROOT / "results/joe_rov_transects.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Saved results/fig7_noaa_rov_transects.{pdf,eps,png} and results/joe_rov_transects.json")


if __name__ == "__main__":
    main()
