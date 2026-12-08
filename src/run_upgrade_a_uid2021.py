"""Upgrade A: ITU-R BT.500 5-Parameter Logistic Fitting, Bootstrap CIs, Steiger's Z, and LPIPS on UID2021."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import curve_fit
from scipy.stats import norm, pearsonr, spearmanr
import torch

from underwater_suite import pil_to_float01


def logistic_5pl(x: np.ndarray, b1: float, b2: float, b3: float, b4: float, b5: float) -> np.ndarray:
    """ITU-R BT.500 / ITU-T P.1401 5-parameter monotonic logistic mapping."""
    arg = np.clip(b2 * (x - b3), -50.0, 50.0)
    return b1 * (0.5 - 1.0 / (1.0 + np.exp(arg))) + b4 * x + b5


def fit_5pl_plcc_rmse(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit 5PL mapping from raw score x to MOS y; return (PLCC, p_val, RMSE)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    p0 = [np.ptp(y), 1.0 / max(np.std(x), 1e-6), np.mean(x), 0.1, np.mean(y)]
    try:
        popt, _ = curve_fit(logistic_5pl, x, y, p0=p0, maxfev=15000)
        y_hat = logistic_5pl(x, *popt)
    except Exception:
        slope, intercept = np.polyfit(x, y, 1)
        y_hat = slope * x + intercept
    r, p = pearsonr(y_hat, y)
    rmse = float(np.sqrt(np.mean((y_hat - y) ** 2)))
    return float(r), float(p), rmse


def bootstrap_srocc_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 17) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    rho_obs = float(spearmanr(x, y).statistic)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = spearmanr(x[idx], y[idx]).statistic
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return rho_obs, float(lo), float(hi)


def steiger_z_dependent_corr(r12: float, r13: float, r23: float, n: int) -> tuple[float, float]:
    """Steiger (1980) Z-test comparing two overlapping dependent correlations r(1,2) vs r(1,3)."""
    z12 = np.arctanh(np.clip(r12, -0.9999, 0.9999))
    z13 = np.arctanh(np.clip(r13, -0.9999, 0.9999))
    rm2 = 0.5 * (r12 ** 2 + r13 ** 2)
    denom_1m = max(1e-8, 1.0 - rm2)
    f = min((1.0 - r23) / (2.0 * denom_1m), 1.0 / denom_1m)
    cov = f * (1.0 - r23)
    # Meng, Rosenthal, & Rubin (1992) asymptotic variance for dependent Z difference
    se = math.sqrt(max(1e-12, 2.0 * (1.0 - r23) / ((n - 3) * (1.0 - rm2)) * (1.0 - f * rm2) if (1.0 - f * rm2) > 0 else 2.0 / (n - 3)))
    z_stat = (z12 - z13) / se
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))
    return float(z_stat), p_val


def main() -> None:
    df = pd.read_csv("results/uid2021_metric_mos_audit.csv")
    uid_root = Path("data/UID2021")
    file_map = {p.name: p for p in uid_root.rglob("*.png")}

    # Compute LPIPS distance between each enhanced image and its Original scene image
    loss_alex = lpips.LPIPS(net="alex").eval()
    orig_rows = df[df["method"] == "Original"].set_index("scene")["name"].to_dict()
    orig_tensors = {}
    for sc, fname in orig_rows.items():
        with Image.open(file_map[fname]) as im:
            arr = pil_to_float01(im) * 2.0 - 1.0
        orig_tensors[sc] = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)

    lpips_vals = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _, rec in df.iterrows():
            if rec["method"] == "Original":
                lpips_vals.append(0.0)
                continue
            sc = rec["scene"]
            with Image.open(file_map[rec["name"]]) as im:
                arr = pil_to_float01(im) * 2.0 - 1.0
            t_enh = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
            if t_enh.shape != orig_tensors[sc].shape:
                t_enh = torch.nn.functional.interpolate(t_enh, size=orig_tensors[sc].shape[-2:], mode="bilinear", align_corners=False)
            d = float(loss_alex(t_enh, orig_tensors[sc]))
            lpips_vals.append(d)
    df["lpips_from_orig"] = lpips_vals
    df.to_csv("results/uid2021_metric_mos_audit.csv", index=False)
    print(f"Computed LPIPS for {len(df)} UID2021 rows in {time.perf_counter() - t0:.1f}s")

    def _analyze_subset(sub: pd.DataFrame) -> dict:
        mos = sub["mos"].values
        uiqm = sub["uiqm"].values
        uciqe = sub["uciqe"].values
        lp = sub["lpips_from_orig"].values

        rho_u, lo_u, hi_u = bootstrap_srocc_ci(uiqm, mos)
        plcc_u, p_u, rmse_u = fit_5pl_plcc_rmse(uiqm, mos)

        rho_c, lo_c, hi_c = bootstrap_srocc_ci(uciqe, mos)
        plcc_c, p_c, rmse_c = fit_5pl_plcc_rmse(uciqe, mos)

        # Steiger Z comparing UIQM vs UCIQE (using Spearman/Pearson on MOS)
        r_uc = float(pearsonr(uiqm, uciqe).statistic)
        z_stat, z_p = steiger_z_dependent_corr(plcc_u, plcc_c, r_uc, len(sub))

        # LPIPS vs MOS on enhanced images (excluding Original=0.0)
        enh = sub[sub["method"] != "Original"]
        rho_l, lo_l, hi_l = bootstrap_srocc_ci(enh["lpips_from_orig"].values, enh["mos"].values)
        plcc_l, p_l, rmse_l = fit_5pl_plcc_rmse(enh["lpips_from_orig"].values, enh["mos"].values)

        return {
            "n": int(len(sub)),
            "uiqm": {"srocc": rho_u, "srocc_ci95": [lo_u, hi_u], "plcc_5pl": plcc_u, "rmse_5pl": rmse_u},
            "uciqe": {"srocc": rho_c, "srocc_ci95": [lo_c, hi_c], "plcc_5pl": plcc_c, "rmse_5pl": rmse_c},
            "uiqm_vs_uciqe_steiger": {"z": z_stat, "p": z_p},
            "lpips_from_orig_enh_only": {"n": int(len(enh)), "srocc": rho_l, "srocc_ci95": [lo_l, hi_l], "plcc_5pl": plcc_l, "rmse_5pl": rmse_l},
        }

    out = {
        "dataset": "UID2021",
        "overall": _analyze_subset(df),
        "by_category": {cat: _analyze_subset(sub) for cat, sub in df.groupby("category", sort=True)},
    }
    Path("results/uid2021_itur_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Overall ITU-R 5PL + Bootstrap + LPIPS:", json.dumps(out["overall"], indent=2))
    for cat, stats in out["by_category"].items():
        print(
            f"  {cat:3s}: UIQM SROCC={stats['uiqm']['srocc']:.3f} [{stats['uiqm']['srocc_ci95'][0]:.3f},{stats['uiqm']['srocc_ci95'][1]:.3f}] PLCC_5PL={stats['uiqm']['plcc_5pl']:.3f} | "
            f"UCIQE SROCC={stats['uciqe']['srocc']:.3f} PLCC_5PL={stats['uciqe']['plcc_5pl']:.3f} | "
            f"Steiger p={stats['uiqm_vs_uciqe_steiger']['p']:.3g} | LPIPS_from_orig SROCC={stats['lpips_from_orig_enh_only']['srocc']:+.3f}"
        )


if __name__ == "__main__":
    main()
