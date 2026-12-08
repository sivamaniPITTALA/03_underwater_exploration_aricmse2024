"""Stage A: Audit UIQM and UCIQE against 77-observer Human MOS on UID2021 (960 images)."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, spearmanr

from underwater_suite import compute_uciqe, compute_uiqm, pil_to_float01


def main() -> None:
    uid_root = Path("data/UID2021")
    df_mos = pd.read_excel(uid_root / "mos.xlsx")
    # Build lookup from filename -> path
    file_map = {p.name: p for p in uid_root.rglob("*.png")}
    print(f"Found {len(file_map)} PNG files in {uid_root}; MOS rows = {len(df_mos)}")

    rows = []
    t0 = time.perf_counter()
    for _, rec in df_mos.iterrows():
        fname = str(rec["Name"]).strip()
        if fname not in file_map:
            raise FileNotFoundError(f"Missing UID2021 image: {fname}")
        with Image.open(file_map[fname]) as img:
            arr01 = pil_to_float01(img)
        uiqm_res = compute_uiqm(arr01)
        uciqe_val = compute_uciqe(arr01)
        rows.append(
            {
                "name": fname,
                "method": str(rec["Method"]).strip(),
                "scene": str(rec["Scene"]).strip(),
                "category": str(rec["Category"]).strip(),
                "mos": float(rec["MOS"]),
                "uciqe": uciqe_val,
                **uiqm_res,
            }
        )
    elapsed = time.perf_counter() - t0
    out_df = pd.DataFrame(rows)
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "uid2021_metric_mos_audit.csv"
    out_df.to_csv(csv_path, index=False)

    def _corr_block(sub: pd.DataFrame) -> dict:
        pr_uiqm, pp_uiqm = pearsonr(sub["uiqm"], sub["mos"])
        sr_uiqm, sp_uiqm = spearmanr(sub["uiqm"], sub["mos"])
        pr_uciqe, pp_uciqe = pearsonr(sub["uciqe"], sub["mos"])
        sr_uciqe, sp_uciqe = spearmanr(sub["uciqe"], sub["mos"])
        return {
            "n": int(len(sub)),
            "mos_mean": float(sub["mos"].mean()),
            "uiqm_mean": float(sub["uiqm"].mean()),
            "uciqe_mean": float(sub["uciqe"].mean()),
            "uiqm_pearson_r": float(pr_uiqm),
            "uiqm_pearson_p": float(pp_uiqm),
            "uiqm_spearman_rho": float(sr_uiqm),
            "uiqm_spearman_p": float(sp_uiqm),
            "uciqe_pearson_r": float(pr_uciqe),
            "uciqe_pearson_p": float(pp_uciqe),
            "uciqe_spearman_rho": float(sr_uciqe),
            "uciqe_spearman_p": float(sp_uciqe),
        }

    summary = {
        "dataset": "UID2021",
        "elapsed_seconds": float(elapsed),
        "overall": _corr_block(out_df),
        "by_category": {
            cat: _corr_block(sub) for cat, sub in out_df.groupby("category", sort=True)
        },
        "method_means": (
            out_df.groupby("method")[["mos", "uiqm", "uciqe"]]
            .mean()
            .sort_values("mos", ascending=False)
            .round(4)
            .to_dict(orient="index")
        ),
    }
    json_path = results_dir / "uid2021_correlations.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {csv_path} and {json_path} in {elapsed:.1f}s")
    print("Overall:", json.dumps(summary["overall"], indent=2))
    print("By category (LL=Low-Light, T=Turbid, H=Haze):")
    for cat, stats in summary["by_category"].items():
        print(
            f"  {cat:3s} (n={stats['n']}): UIQM rho={stats['uiqm_spearman_rho']:+.3f} (r={stats['uiqm_pearson_r']:+.3f}) | "
            f"UCIQE rho={stats['uciqe_spearman_rho']:+.3f} (r={stats['uciqe_pearson_r']:+.3f})"
        )


if __name__ == "__main__":
    main()
