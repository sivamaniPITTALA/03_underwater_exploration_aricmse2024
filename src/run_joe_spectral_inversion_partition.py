"""IEEE JOE [A.3] Formal Failure-Bound Analysis for Jerlov Types 7-9 (kappa = beta_R / beta_G < 1.0).

Partitions held-out UIEB (n=90) and EUVP_Dark (n=551) test sets into:
  - Standard Oceanic/Coastal Regime (kappa >= 1.0)
  - Spectral Inversion / High-CDOM Regime (kappa < 1.0)

Evaluates V1_Scalar, V2_Full (ungated), and V2_Full + soft inversion gate (kappa < 1.0),
quantifying PSNR, SSIM, UIQM, high-frequency red gradient noise energy, and effective alpha_R / T_R.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image
import torch

from pi_colorunet_v2 import PI_ColorUNetV2
from run_rev2_physical_regime_classifier import compute_physical_sea_thru_features
from underwater_suite import compute_full_ref_metrics, compute_uiqm, discover_pairs, pil_to_float01, set_global_seed


def _red_hf_energy(rgb01: np.ndarray) -> float:
    r = rgb01[..., 0].astype(np.float64)
    gx = np.abs(np.diff(r, axis=1, prepend=r[:, :1]))
    gy = np.abs(np.diff(r, axis=0, prepend=r[:1, :]))
    return float(np.mean(gx + gy))


def _load_model(ckpt_path: Path, use_spectral_physics: bool, device: torch.device) -> PI_ColorUNetV2:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    mdl = PI_ColorUNetV2(
        width=24,
        use_spectral_physics=use_spectral_physics,
        use_wavelet=use_spectral_physics,
        use_residual_gate=use_spectral_physics,
    ).to(device).eval()
    mdl.load_state_dict(state)
    return mdl


def run_partition_audit(device: torch.device) -> None:
    desc_path = Path("results/physical_optical_descriptors.csv")
    desc_map: Dict[tuple, float] = {}
    if desc_path.is_file():
        df_desc = pd.read_csv(desc_path)
        for _, r in df_desc.iterrows():
            desc_map[(str(r["dataset"]), str(r["image"]))] = float(r["beta_rg_ratio"])

    rows: List[Dict[str, float | str]] = []
    for ds, v1_ckpt, v2_ckpt in [
        ("UIEB", "UIEB_PIv2_V1_Scalar_best.pt", "UIEB_PIv2_V2_Full_TaskGated_best.pt"),
        ("EUVP_Dark", "EUVP_Dark_PIv2_V1_Scalar_best.pt", "EUVP_Dark_PIv2_V2_Full_TaskGated_best.pt"),
    ]:
        root = Path("data") / ds
        p1, p2 = Path("results/checkpoints") / v1_ckpt, Path("results/checkpoints") / v2_ckpt
        if not root.is_dir() or not p1.is_file() or not p2.is_file():
            continue
        pairs = discover_pairs(root / "test" / "inputs", root / "test" / "references")
        m_v1 = _load_model(p1, use_spectral_physics=False, device=device)
        m_v2 = _load_model(p2, use_spectral_physics=True, device=device)

        with torch.inference_mode():
            for x_path, y_path in pairs:
                with Image.open(x_path) as xi, Image.open(y_path) as yi:
                    x_np = pil_to_float01(xi)
                    y_np = pil_to_float01(yi)
                kappa = desc_map.get((ds, x_path.name))
                if kappa is None:
                    kappa = float(compute_physical_sea_thru_features(x_np)["beta_rg_ratio"])
                regime = "Spectral_Inversion_kappa_lt_1" if kappa < 1.0 else "Standard_Oceanic_kappa_ge_1"

                x_t = torch.from_numpy(x_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
                o_v1, aux_v1 = m_v1.forward_with_aux(x_t)
                o_v2_raw, aux_v2_raw = m_v2.forward_with_aux(x_t, spectral_kappa=None)
                o_v2_gate, aux_v2_gate = m_v2.forward_with_aux(x_t, spectral_kappa=kappa)

                for tag, out_t, aux in [
                    ("V1_Scalar", o_v1, aux_v1),
                    ("V2_Full_Ungated", o_v2_raw, aux_v2_raw),
                    ("V2_Full_KappaGated", o_v2_gate, aux_v2_gate),
                ]:
                    out_np = out_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                    fr = compute_full_ref_metrics(out_np, y_np, data_range=1.0)
                    ui = compute_uiqm(out_np)
                    rows.append(
                        {
                            "dataset": ds,
                            "image": x_path.name,
                            "kappa_beta_rg": kappa,
                            "regime": regime,
                            "variant": tag,
                            "psnr_db": fr["psnr_db"],
                            "ssim": fr["ssim"],
                            "uiqm": ui["uiqm"],
                            "red_hf_energy": _red_hf_energy(out_np),
                            "mean_alpha_r": float(aux["alpha"][:, 0].mean().item()),
                            "mean_tr": float(aux["transmission"][:, 0].mean().item()),
                        }
                    )

    if not rows:
        print("Skipping spectral inversion partition: missing V1_Scalar / V2_Full checkpoints or datasets.")
        return

    df = pd.DataFrame(rows)
    df.to_csv("results/joe_spectral_inversion_partition.csv", index=False)

    summary: Dict[str, dict] = {}
    for (ds, regime, var), grp in df.groupby(["dataset", "regime", "variant"]):
        key = f"{ds}__{regime}__{var}"
        summary[key] = {
            "dataset": str(ds),
            "regime": str(regime),
            "variant": str(var),
            "n": int(len(grp)),
            "mean_kappa": float(grp["kappa_beta_rg"].mean()),
            "psnr_db": float(grp["psnr_db"].mean()),
            "ssim": float(grp["ssim"].mean()),
            "uiqm": float(grp["uiqm"].mean()),
            "red_hf_energy": float(grp["red_hf_energy"].mean()),
            "mean_alpha_r": float(grp["mean_alpha_r"].mean()),
            "mean_tr": float(grp["mean_tr"].mean()),
        }

    Path("results/joe_spectral_inversion_partition.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    set_global_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_partition_audit(device)


if __name__ == "__main__":
    main()
