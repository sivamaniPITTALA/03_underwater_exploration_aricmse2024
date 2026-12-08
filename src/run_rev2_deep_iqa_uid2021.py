"""Reviewer #2 Overhaul Step 4: Modern Deep NR-IQA (CLIPIQA, MUSIQ, MANIQA) vs UIQM/UCIQE
on UID2021 (n=960) with ITU-T P.1401 (5PL PLCC, SROCC, KROCC, RMSE, MAE) + Holm-Bonferroni."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyiqa
from scipy.optimize import curve_fit
from scipy.stats import kendalltau, norm, pearsonr, spearmanr
import torch


def logistic_5pl(x: np.ndarray, b1: float, b2: float, b3: float, b4: float, b5: float) -> np.ndarray:
    z = np.clip(b2 * (x - b3), -50.0, 50.0)
    return b1 * (0.5 - 1.0 / (1.0 + np.exp(z))) + b4 * x + b5


def fit_5pl_p1401(metric: np.ndarray, mos: np.ndarray) -> Dict[str, float]:
    """ITU-T P.1401 / BT.500 5PL nonlinear regression metrics: PLCC, RMSE, MAE."""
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
    diff = pred - mos
    return {
        "plcc_5pl": float(r),
        "rmse_5pl": float(np.sqrt(np.mean(diff**2))),
        "mae_5pl": float(np.mean(np.abs(diff))),
    }


def steiger_z_dependent(r12: float, r13: float, r23: float, n: int) -> Tuple[float, float]:
    r12 = float(np.clip(r12, -0.9999, 0.9999))
    r13 = float(np.clip(r13, -0.9999, 0.9999))
    r23 = float(np.clip(r23, -0.9999, 0.9999))
    r_bar = 0.5 * (r12 + r13)
    f = (1.0 - r23) / max(2.0 * (1.0 - r_bar**2), 1e-8)
    h = (1.0 - f * r_bar**2) / max(1.0 - r_bar**2, 1e-8)
    denom = math.sqrt(max(2.0 * (1.0 - r23) * h / max(n - 3, 1), 1e-12))
    z_stat = float((np.arctanh(r12) - np.arctanh(r13)) / denom)
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))
    return z_stat, p_val


def bootstrap_ci_srocc(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 17) -> List[float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(spearmanr(x[idx], y[idx])[0]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Adjust p-values for multiple hypothesis testing via Holm-Bonferroni step-down."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    prev_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        prev_max = max(prev_max, val)
        adj[idx] = prev_max
    return [float(x) for x in adj]


def resolve_uid2021_path(root: Path, row: pd.Series) -> Path:
    img_root = root / "data/UID2021"
    fname = str(row["name"])
    cat = str(row["category"])
    for candidate in [img_root / cat / fname, img_root / cat / str(row.get("scene", "")) / fname]:
        if candidate.is_file():
            return candidate
    matches = list(img_root.rglob(fname))
    if not matches:
        raise FileNotFoundError(f"Could not resolve UID2021 image {row.to_dict()}")
    return matches[0]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    torch.set_num_threads(10)

    in_csv = root / "results/uid2021_metric_mos_audit.csv"
    out_csv = root / "results/uid2021_deep_iqa_audit.csv"
    df = pd.read_csv(out_csv) if out_csv.is_file() else pd.read_csv(in_csv)

    paths = [str(resolve_uid2021_path(root, row)) for _, row in df.iterrows()]
    deep_metrics = ["clipiqa", "musiq", "maniqa"]

    for m_name in deep_metrics:
        if m_name in df.columns and df[m_name].notna().all():
            print(f"[UID2021] Skipping {m_name} (already cached)")
            continue
        print(f"[UID2021] Scoring 960 images with {m_name} ...", flush=True)
        t0 = time.perf_counter()
        metric = pyiqa.create_metric(m_name, device="cpu")
        if m_name == "maniqa" and hasattr(metric, "net") and hasattr(metric.net, "test_sample"):
            metric.net.test_sample = 1
            print("  [maniqa] Set test_sample=1 uniform 224x224 crop for deterministic CPU tractability", flush=True)
        scores = []
        with torch.inference_mode():
            for i, p in enumerate(paths):
                val = float(metric(p).item())
                scores.append(val)
                if (i + 1) % 120 == 0:
                    print(f"  [{m_name}] {i+1}/960 ({time.perf_counter()-t0:.1f}s)", flush=True)
        df[m_name] = scores
        df.to_csv(out_csv, index=False)
        print(f"[UID2021] Completed {m_name} in {time.perf_counter()-t0:.1f}s", flush=True)

    all_metrics = ["uiqm", "uciqe", "clipiqa", "musiq", "maniqa"]

    def _eval_subset(sub: pd.DataFrame) -> dict:
        mos = sub["mos"].to_numpy()
        res = {"n": int(len(sub))}
        for col in all_metrics:
            x = sub[col].to_numpy()
            p1401 = fit_5pl_p1401(x, mos)
            srocc = float(spearmanr(x, mos)[0])
            krocc = float(kendalltau(x, mos)[0])
            ci95 = bootstrap_ci_srocc(x, mos, n_boot=1000, seed=17)
            res[col] = {**p1401, "srocc": srocc, "srocc_ci95": ci95, "krocc": krocc}
        # Steiger's Z comparisons
        n = len(sub)
        z_uiqm_uciqe, p_uiqm_uciqe = steiger_z_dependent(res["uiqm"]["srocc"], res["uciqe"]["srocc"], float(spearmanr(sub["uiqm"], sub["uciqe"])[0]), n)
        best_deep = max(["clipiqa", "musiq", "maniqa"], key=lambda c: res[c]["srocc"])
        z_deep_uiqm, p_deep_uiqm = steiger_z_dependent(res[best_deep]["srocc"], res["uiqm"]["srocc"], float(spearmanr(sub[best_deep], sub["uiqm"])[0]), n)
        res["steiger_uiqm_vs_uciqe"] = {"z": z_uiqm_uciqe, "p_raw": p_uiqm_uciqe}
        res["steiger_best_deep_vs_uiqm"] = {"best_deep": best_deep, "z": z_deep_uiqm, "p_raw": p_deep_uiqm}
        return res

    by_cat = {cat: _eval_subset(sub) for cat, sub in df.groupby("category", sort=True)}
    cats = sorted(by_cat.keys())
    adj_u_c = holm_bonferroni([by_cat[c]["steiger_uiqm_vs_uciqe"]["p_raw"] for c in cats])
    adj_d_u = holm_bonferroni([by_cat[c]["steiger_best_deep_vs_uiqm"]["p_raw"] for c in cats])
    for c, pu, pd_val in zip(cats, adj_u_c, adj_d_u):
        by_cat[c]["steiger_uiqm_vs_uciqe"]["p_holm"] = pu
        by_cat[c]["steiger_best_deep_vs_uiqm"]["p_holm"] = pd_val

    summary = {"overall": _eval_subset(df), "by_category": by_cat}
    (root / "results/uid2021_rev2_p1401_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== UID2021 ITU-T P.1401 OVERALL ===")
    for col in all_metrics:
        r = summary["overall"][col]
        print(f"{col:8s} | 5PL PLCC={r['plcc_5pl']:.4f} | SROCC={r['srocc']:.4f} {r['srocc_ci95']} | KROCC={r['krocc']:.4f} | RMSE={r['rmse_5pl']:.4f} | MAE={r['mae_5pl']:.4f}")


if __name__ == "__main__":
    main()
