"""Upgrade Stage A: ITU-R BT.500 5-parameter logistic regression, bootstrap CIs, Steiger Z-test, and optical descriptors."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import curve_fit
from scipy.stats import norm, pearsonr, spearmanr

from underwater_suite import pil_to_float01


def logistic_5pl(x: np.ndarray, b1: float, b2: float, b3: float, b4: float, b5: float) -> np.ndarray:
    """ITU-R BT.500 / VQEG 5-parameter monotonic logistic mapping."""
    z = np.clip(b2 * (x - b3), -50.0, 50.0)
    return b1 * (0.5 - 1.0 / (1.0 + np.exp(z))) + b4 * x + b5


def fit_5pl_plcc(metric: np.ndarray, mos: np.ndarray) -> Tuple[float, float]:
    """Fit 5PL nonlinear mapping and return (PLCC, RMSE)."""
    x_min, x_max = float(metric.min()), float(metric.max())
    span = max(x_max - x_min, 1e-6)
    x_norm = (metric - x_min) / span
    p0 = [float(mos.max() - mos.min()), 2.0, 0.5, 0.1, float(mos.mean())]
    try:
        popt, _ = curve_fit(logistic_5pl, x_norm, mos, p0=p0, maxfev=15000)
        pred = logistic_5pl(x_norm, *popt)
    except Exception:
        slope, intercept = np.polyfit(x_norm, mos, 1)
        pred = slope * x_norm + intercept
    r, _ = pearsonr(pred, mos)
    rmse = float(np.sqrt(np.mean((pred - mos) ** 2)))
    return float(r), rmse


def steiger_z_dependent(r12: float, r13: float, r23: float, n: int) -> Tuple[float, float]:
    """Steiger's (1980) two-tailed Z-test comparing two dependent correlations sharing MOS."""
    r12 = np.clip(r12, -0.9999, 0.9999)
    r13 = np.clip(r13, -0.9999, 0.9999)
    r23 = np.clip(r23, -0.9999, 0.9999)
    det = 1.0 - r12**2 - r13**2 - r23**2 + 2.0 * r12 * r13 * r23
    r_bar = 0.5 * (r12 + r13)
    f = (1.0 - r23) / max(2.0 * (1.0 - r_bar**2), 1e-8)
    h = (1.0 - f * r_bar**2) / max(1.0 - r_bar**2, 1e-8)
    z12 = np.arctanh(r12)
    z13 = np.arctanh(r13)
    denom = math.sqrt(max(2.0 * (1.0 - r23) * h / max(n - 3, 1), 1e-12))
    z_stat = float((z12 - z13) / denom)
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))
    return z_stat, p_val


def bootstrap_ci(x: np.ndarray, y: np.ndarray, stat_fn, n_boot: int = 1000, seed: int = 17) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(stat_fn(x[idx], y[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def compute_optical_descriptors(img01: np.ndarray) -> Dict[str, float]:
    """Compute physical underwater optical descriptors on [0, 1] RGB image."""
    r, g, b = img01[..., 0], img01[..., 1], img01[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mean_lum = float(np.mean(lum))
    rms_contrast = float(np.std(lum))
    red_deficit = float(np.mean(0.5 * (g + b) - r))
    # Dark channel proxy (mean of channelwise minimum at pixel level, indicative of backscatter veil)
    dark_proxy = float(np.mean(np.min(img01, axis=-1)))
    # Laplacian sharpness energy
    p = np.pad(lum, 1, mode="edge")
    lap = p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - 4.0 * p[1:-1, 1:-1]
    lap_var = float(np.var(lap))
    return {
        "mean_luminance": mean_lum,
        "rms_contrast": rms_contrast,
        "red_deficit": red_deficit,
        "dark_channel_proxy": dark_proxy,
        "laplacian_var": lap_var,
    }


def main() -> None:
    df = pd.read_csv("results/uid2021_metric_mos_audit.csv")

    def _analyze(sub: pd.DataFrame) -> dict:
        mos = sub["mos"].to_numpy()
        uiqm = sub["uiqm"].to_numpy()
        uciqe = sub["uciqe"].to_numpy()
        plcc_uiqm, rmse_uiqm = fit_5pl_plcc(uiqm, mos)
        plcc_uciqe, rmse_uciqe = fit_5pl_plcc(uciqe, mos)
        srocc_uiqm = float(spearmanr(uiqm, mos)[0])
        srocc_uciqe = float(spearmanr(uciqe, mos)[0])
        ci_uiqm = bootstrap_ci(uiqm, mos, lambda a, b: float(spearmanr(a, b)[0]), n_boot=1000, seed=17)
        ci_uciqe = bootstrap_ci(uciqe, mos, lambda a, b: float(spearmanr(a, b)[0]), n_boot=1000, seed=17)
        r_between = float(spearmanr(uiqm, uciqe)[0])
        z_stat, z_p = steiger_z_dependent(srocc_uiqm, srocc_uciqe, r_between, len(sub))
        return {
            "n": int(len(sub)),
            "uiqm_5pl_plcc": plcc_uiqm,
            "uiqm_5pl_rmse": rmse_uiqm,
            "uiqm_srocc": srocc_uiqm,
            "uiqm_srocc_ci95": list(ci_uiqm),
            "uciqe_5pl_plcc": plcc_uciqe,
            "uciqe_5pl_rmse": rmse_uciqe,
            "uciqe_srocc": srocc_uciqe,
            "uciqe_srocc_ci95": list(ci_uciqe),
            "steiger_z_uiqm_vs_uciqe": z_stat,
            "steiger_p": z_p,
        }

    uid_out = {
        "overall": _analyze(df),
        "by_category": {cat: _analyze(sub) for cat, sub in df.groupby("category", sort=True)},
    }
    Path("results/uid2021_itur_psychometric.json").write_text(json.dumps(uid_out, indent=2), encoding="utf-8")
    print("UID2021 ITU-R 5PL Overall:", json.dumps(uid_out["overall"], indent=2))

    # Compute optical descriptors across EUVP_Dark/test, UIEB/test, SUIM/TEST
    opt_rows = []
    for ds_name, folder in [
        ("EUVP_Dark", Path("data/EUVP_Dark/test/inputs")),
        ("UIEB", Path("data/UIEB/test/inputs")),
        ("SUIM", Path("data/SUIM/TEST/images")),
    ]:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                with Image.open(p) as im:
                    arr01 = pil_to_float01(im)
                opt_rows.append({"dataset": ds_name, "image": p.name, **compute_optical_descriptors(arr01)})
    df_opt = pd.DataFrame(opt_rows)
    df_opt.to_csv("results/optical_descriptors_test.csv", index=False)
    print("\nOptical profile summary across held-out test sets:")
    print(df_opt.groupby("dataset")[["mean_luminance", "red_deficit", "rms_contrast", "dark_channel_proxy"]].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
