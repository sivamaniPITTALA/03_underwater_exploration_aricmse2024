"""Reviewer #2 Overhaul Step 3: Physical Beer-Lambert / Sea-Thru Attenuation Modeling
and 5-Fold Cross-Validated Regime Classifier (ROC-AUC, PR-AUC, Balanced Accuracy)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import grey_erosion
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def compute_physical_sea_thru_features(img01: np.ndarray) -> Dict[str, float]:
    """Estimate Beer-Lambert / Sea-Thru physical appearance & attenuation descriptors on linear sRGB."""
    # Inverse sRGB gamma transfer -> approximate linear radiometric irradiance
    lin = np.power(np.clip(img01, 1e-4, 1.0), 2.2)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    # 1. Localized minimum channel (eroded 9x9 dark channel) to locate pure water-column veiling light B_inf
    min_c = np.min(lin, axis=-1)
    eroded_min = grey_erosion(min_c, size=(9, 9))
    flat_idx = np.argsort(eroded_min.ravel())
    # Veiling background B_inf from top-0.5% haziest pixels (lowest direct reflectance contrast / highest dark channel)
    top_k = max(16, int(0.005 * flat_idx.size))
    veil_idx = flat_idx[-top_k:]
    b_inf = np.array([float(np.mean(lin[..., c].ravel()[veil_idx])) for c in range(3)], dtype=np.float64)
    b_inf = np.clip(b_inf, 0.02, 0.99)

    # 2. Estimated transmittance T(x) via normalized dark channel prior over water background light B_inf
    norm_min = np.min(lin / b_inf.reshape(1, 1, 3), axis=-1)
    t_map = np.clip(1.0 - 0.85 * grey_erosion(norm_min, size=(7, 7)), 0.10, 1.0)
    mean_trans = float(np.mean(t_map))
    veil_mean = float(np.mean(b_inf))

    # 3. Direct-signal irradiance estimation J_dir ~ (I - B_inf*(1 - T)) / T clipped strictly positive
    backscatter = b_inf.reshape(1, 1, 3) * (1.0 - t_map[..., None])
    direct = np.clip((lin - backscatter) / t_map[..., None], 1e-4, 1.0)

    # 4. Wideband attenuation proxy ratios relative to green channel (beta_R / beta_G, beta_B / beta_G)
    # Using global water-column direct mean vs gray-scene Beer-Lambert log-ratio
    dir_means = np.mean(direct, axis=(0, 1))
    obs_means = np.maximum(np.mean(lin, axis=(0, 1)), 1e-4)
    # Log-attenuation deficit of R & B relative to G on direct-signal pixels
    att_r_vs_g = float(np.log(max(obs_means[1], 1e-4) / max(obs_means[0], 1e-4)))
    att_b_vs_g = float(np.log(max(obs_means[1], 1e-4) / max(obs_means[2], 1e-4)))
    # Apparent wideband beta ratio via log transmittance relative to B_inf reference (Clamped finite)
    beta_r_est = float(-np.log(np.clip(dir_means[0] / max(b_inf[0], 0.05), 0.02, 0.99)))
    beta_g_est = float(-np.log(np.clip(dir_means[1] / max(b_inf[1], 0.05), 0.02, 0.99)))
    beta_b_est = float(-np.log(np.clip(dir_means[2] / max(b_inf[2], 0.05), 0.02, 0.99)))
    beta_rg_ratio = float(np.clip(beta_r_est / max(beta_g_est, 0.05), 0.1, 10.0))
    beta_bg_ratio = float(np.clip(beta_b_est / max(beta_g_est, 0.05), 0.1, 10.0))

    # 5. Linear luminance, scattering forward-blur / spatial MTF rolloff, RMS contrast
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    gx = np.diff(lum, axis=1, prepend=lum[:, :1])
    gy = np.diff(lum, axis=0, prepend=lum[:1, :])
    edge_energy = float(np.mean(np.sqrt(gx * gx + gy * gy)))

    # 6. Original sRGB red_deficit kept ONLY for explicit head-to-head ablation comparison
    red_deficit_srgb = float(np.mean(0.5 * (img01[..., 1] + img01[..., 2]) - img01[..., 0]))

    return {
        "att_log_r_g": att_r_vs_g,
        "att_log_b_g": att_b_vs_g,
        "beta_rg_ratio": beta_rg_ratio,
        "beta_bg_ratio": beta_bg_ratio,
        "veiling_b_inf": veil_mean,
        "veiling_r_over_g": float(b_inf[0] / max(b_inf[1], 1e-4)),
        "mean_transmittance": mean_trans,
        "lin_luminance": float(np.mean(lum)),
        "lin_rms_contrast": float(np.std(lum)),
        "forward_edge_energy": edge_energy,
        "legacy_red_deficit_srgb": red_deficit_srgb,
    }


PHYS_COLS = [
    "att_log_r_g",
    "att_log_b_g",
    "beta_rg_ratio",
    "beta_bg_ratio",
    "veiling_b_inf",
    "veiling_r_over_g",
    "mean_transmittance",
    "lin_luminance",
    "lin_rms_contrast",
    "forward_edge_energy",
]


def evaluate_regime_classifiers(df_phys: pd.DataFrame, df_res: pd.DataFrame, dataset: str) -> dict:
    raw = df_res[df_res["model"] == "raw_identity"][["image", "psnr_db", "lpips_alex"]].rename(
        columns={"psnr_db": "raw_psnr", "lpips_alex": "raw_lpips"}
    )
    out = {}
    for model_name in df_res["model"].unique():
        if model_name == "raw_identity":
            continue
        sub = df_res[df_res["model"] == model_name].merge(raw, on="image").merge(
            df_phys[df_phys["dataset"] == dataset], on="image"
        )
        sub["delta_psnr"] = sub["psnr_db"] - sub["raw_psnr"]
        sub["y_win_psnr"] = (sub["delta_psnr"] > 0.0).astype(int)
        n_pos = int(sub["y_win_psnr"].sum())
        n_tot = int(len(sub))
        win_rate = float(n_pos / max(n_tot, 1))
        entry = {
            "n": n_tot,
            "n_win_psnr": n_pos,
            "win_rate_psnr": win_rate,
            "mean_delta_psnr": float(sub["delta_psnr"].mean()),
        }
        # Only train 5-fold stratified classifiers where minority class has >= 10 samples
        min_cls = min(n_pos, n_tot - n_pos)
        if min_cls >= 10:
            X = sub[PHYS_COLS].to_numpy(dtype=np.float64)
            y = sub["y_win_psnr"].to_numpy(dtype=int)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)

            # Univariate legacy delta_R baseline
            x_leg = sub[["legacy_red_deficit_srgb"]].to_numpy(dtype=np.float64)
            p_leg = cross_val_predict(
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=17)),
                x_leg,
                y,
                cv=skf,
                method="predict_proba",
            )[:, 1]
            entry["legacy_deltaR_logreg"] = {
                "roc_auc": float(roc_auc_score(y, p_leg)),
                "pr_auc": float(average_precision_score(y, p_leg)),
                "balanced_acc": float(balanced_accuracy_score(y, (p_leg >= 0.5).astype(int))),
            }

            clfs = {
                "phys_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=17)),
                "phys_rbf_svm": make_pipeline(
                    StandardScaler(),
                    CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=17), cv=3, ensemble=False),
                ),
                "phys_rf": RandomForestClassifier(n_estimators=150, max_depth=4, class_weight="balanced", random_state=17),
            }
            for cname, clf in clfs.items():
                probs = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]
                preds = (probs >= 0.5).astype(int)
                entry[cname] = {
                    "roc_auc": float(roc_auc_score(y, probs)),
                    "pr_auc": float(average_precision_score(y, probs)),
                    "balanced_acc": float(balanced_accuracy_score(y, preds)),
                    "f1": float(f1_score(y, preds, zero_division=0)),
                }
        out[model_name] = entry
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    rows = []
    for ds_name, folder in [
        ("EUVP_Dark", root / "data/EUVP_Dark/test/inputs"),
        ("UIEB", root / "data/UIEB/test/inputs"),
        ("SUIM", root / "data/SUIM/TEST/images"),
    ]:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                rows.append({"dataset": ds_name, "image": p.name, **compute_physical_sea_thru_features(arr)})
    df_phys = pd.DataFrame(rows)
    df_phys.to_csv(root / "results/physical_optical_descriptors.csv", index=False)

    print("Physical Sea-Thru Descriptor Means (Std) Across Held-Out Splits:")
    print(
        df_phys.groupby("dataset")[["att_log_r_g", "beta_rg_ratio", "beta_bg_ratio", "veiling_b_inf", "mean_transmittance"]]
        .agg(["mean", "std"])
        .round(4)
        .to_string()
    )

    cls_summary = {"physical_profiles": {}}
    for ds_name, sub in df_phys.groupby("dataset"):
        cls_summary["physical_profiles"][ds_name] = {
            c: {"mean": float(sub[c].mean()), "std": float(sub[c].std())} for c in PHYS_COLS
        }

    for ds_name in ["UIEB", "EUVP_Dark"]:
        res_csv = root / "results" / f"{ds_name.lower()}_rev2_results.csv"
        if res_csv.is_file():
            df_res = pd.read_csv(res_csv)
            cls_summary[ds_name] = evaluate_regime_classifiers(df_phys, df_res, ds_name)

    (root / "results/physical_regime_classifier.json").write_text(json.dumps(cls_summary, indent=2), encoding="utf-8")
    print("\nSaved results/physical_regime_classifier.json")


if __name__ == "__main__":
    main()
