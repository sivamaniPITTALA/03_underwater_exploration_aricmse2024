"""Train & ablate PI-ColorUNet v2 across UIEB, EUVP_Dark, and downstream SUIM (CNN + ViT + Boundary IoU)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lpips
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pi_colorunet_v2 import PI_ColorUNetV2, SegFormerTaskFeedbackLoss
from run_rev2_sota_benchmark import compute_grad_corr
from run_rev2_suim_complete import (
    build_deeplab_suim,
    build_segformer_b0_suim,
    cache_suim_domain,
    compute_class_weights,
    discover_suim_pairs,
    evaluate_suim_condition,
    train_suim_model,
)
from underwater_suite import (
    PairedEnhancementDataset,
    composite_color_ssim_loss,
    compute_full_ref_metrics,
    compute_uciqe,
    compute_uiqm,
    discover_pairs,
    float01_to_pil,
    make_torch_predictor,
    pil_to_float01,
    set_global_seed,
)


VARIANTS = {
    "V1_Scalar": {"use_spectral_physics": False, "use_wavelet": False, "use_residual_gate": False, "task_weight": 0.0},
    "V2_SpecPhys": {"use_spectral_physics": True, "use_wavelet": False, "use_residual_gate": True, "task_weight": 0.0},
    "V2_SpecWavelet": {"use_spectral_physics": True, "use_wavelet": True, "use_residual_gate": True, "task_weight": 0.0},
    "V2_Full_TaskGated": {"use_spectral_physics": True, "use_wavelet": True, "use_residual_gate": True, "task_weight": 0.08},
}


def build_variant(name: str) -> PI_ColorUNetV2:
    cfg = VARIANTS[name]
    return PI_ColorUNetV2(
        width=24,
        use_spectral_physics=cfg["use_spectral_physics"],
        use_wavelet=cfg["use_wavelet"],
        use_residual_gate=cfg["use_residual_gate"],
    )


def _preload_tensor_dataset(pairs: List[Tuple[Path, Path]], size: Tuple[int, int] = (128, 128)) -> TensorDataset:
    xs, ys = [], []
    for x_p, y_p in pairs:
        with Image.open(x_p) as xi, Image.open(y_p) as yi:
            xr = np.asarray(xi.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            yr = np.asarray(yi.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        xs.append(torch.from_numpy(xr.copy()).permute(2, 0, 1))
        ys.append(torch.from_numpy(yr.copy()).permute(2, 0, 1))
    return TensorDataset(torch.stack(xs), torch.stack(ys))


def train_variant(
    dataset: str,
    variant_name: str,
    epochs: int,
    batch_size: int = 8,
    lr: float = 1e-3,
    task_feedback: SegFormerTaskFeedbackLoss | None = None,
    cached_loaders: Tuple[DataLoader, DataLoader] | None = None,
) -> Tuple[Path, dict]:
    ckpt_dir = ROOT / "results/checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{dataset}_PIv2_{variant_name}_best.pt"
    log_path = ckpt_dir / f"{dataset}_PIv2_{variant_name}_log.json"
    resume_path = ckpt_dir / f"{dataset}_PIv2_{variant_name}_resume.pt"
    if ckpt_path.is_file() and log_path.is_file():
        print(f"[{dataset}:{variant_name}] Reusing cached checkpoint {ckpt_path.name}", flush=True)
        return ckpt_path, json.loads(log_path.read_text(encoding="utf-8"))

    set_global_seed(17)
    if cached_loaders is not None:
        train_loader, val_loader = cached_loaders
    else:
        ds_root = ROOT / "data" / dataset
        train_pairs = discover_pairs(ds_root / "train" / "inputs", ds_root / "train" / "references")
        val_pairs = discover_pairs(ds_root / "val" / "inputs", ds_root / "val" / "references")
        train_ds = _preload_tensor_dataset(train_pairs, size=(128, 128))
        val_ds = _preload_tensor_dataset(val_pairs, size=(128, 128))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_variant(variant_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader), eta_min=1e-5)
    task_w = VARIANTS[variant_name]["task_weight"]

    best_psnr = -1.0
    best_ep = -1
    history = []
    start_ep = 1
    if resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state.get("target_epochs") == epochs:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            best_psnr = float(state["best_psnr"])
            best_ep = int(state["best_ep"])
            history = list(state["history"])
            start_ep = int(state["epoch"]) + 1
            print(f"[{dataset}:{variant_name}] Resuming from epoch {start_ep}/{epochs} (best={best_psnr:.3f}dB)", flush=True)

    t_start = time.perf_counter()

    for ep in range(start_ep, epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred, aux = model.forward_with_aux(x)
            loss = composite_color_ssim_loss(pred, y)
            if VARIANTS[variant_name]["use_residual_gate"]:
                loss = 0.75 * loss + 0.25 * composite_color_ssim_loss(aux["j_phys"], y)
            if task_w > 0.0 and task_feedback is not None:
                loss = loss + task_w * task_feedback(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())

        model.eval()
        val_psnrs = []
        with torch.inference_mode():
            for x, y in val_loader:
                pred = model(x)
                mse = torch.mean((pred - y) ** 2, dim=(1, 2, 3))
                psnr_b = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-10))
                val_psnrs.extend(psnr_b.cpu().tolist())
        mean_val_psnr = float(np.mean(val_psnrs))
        gr, gb = model.get_dispersion_exponents()
        history.append({"epoch": ep, "loss": ep_loss / max(1, len(train_loader)), "val_psnr": mean_val_psnr, "gamma_r": gr, "gamma_b": gb})
        print(
            f"  [{dataset}:{variant_name}] ep {ep:02d}/{epochs} loss={history[-1]['loss']:.4f} "
            f"val_psnr={mean_val_psnr:.3f}dB gamma=(R:{gr:.3f}, B:{gb:.3f}) ({time.perf_counter()-t_start:.1f}s)",
            flush=True,
        )
        if mean_val_psnr > best_psnr:
            best_psnr = mean_val_psnr
            best_ep = ep
            torch.save(model.state_dict(), ckpt_path)
        torch.save(
            {
                "epoch": ep,
                "target_epochs": epochs,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_psnr": best_psnr,
                "best_ep": best_ep,
                "history": history,
            },
            resume_path,
        )

    log_data = {
        "dataset": dataset,
        "variant": variant_name,
        "params": int(sum(p.numel() for p in model.parameters())),
        "best_ep": best_ep,
        "best_val_psnr": best_psnr,
        "final_gamma_r": history[-1]["gamma_r"],
        "final_gamma_b": history[-1]["gamma_b"],
        "train_seconds": time.perf_counter() - t_start,
        "history": history,
    }
    log_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
    if resume_path.is_file():
        resume_path.unlink()
    del model
    gc.collect()
    return ckpt_path, log_data


def evaluate_variants_on_test(dataset: str, variant_names: List[str], lpips_fn) -> dict:
    ds_root = ROOT / "data" / dataset
    test_pairs = discover_pairs(ds_root / "test" / "inputs", ds_root / "test" / "references")
    csv_path = ROOT / f"results/{dataset.lower()}_piv2_results.csv"
    sum_path = ROOT / f"results/{dataset.lower()}_piv2_summary.json"

    existing = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()
    done = set(existing["model"].unique()) if not existing.empty else set()
    rows = existing.to_dict("records") if not existing.empty else []

    aux_stats = {}
    for v_name in variant_names:
        ckpt = ROOT / f"results/checkpoints/{dataset}_PIv2_{v_name}_best.pt"
        log_data = json.loads((ROOT / f"results/checkpoints/{dataset}_PIv2_{v_name}_log.json").read_text(encoding="utf-8"))
        model = build_variant(v_name)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()
        gr, gb = model.get_dispersion_exponents()
        aux_stats[v_name] = {
            "params": log_data["params"],
            "gamma_r": gr,
            "gamma_b": gb,
            "best_val_psnr": log_data["best_val_psnr"],
        }
        if v_name in done:
            print(f"[{dataset}] Skipping eval for {v_name} (already cached)", flush=True)
            continue

        alphas, b_means, t_means = [], [], []
        t0 = time.perf_counter()
        for p_in, p_ref in test_pairs:
            with Image.open(p_in) as im_i, Image.open(p_ref) as im_r:
                arr_in = pil_to_float01(im_i)
                arr_ref = pil_to_float01(im_r)
            xt = torch.from_numpy(arr_in.copy()).permute(2, 0, 1).unsqueeze(0)
            bt = time.perf_counter()
            with torch.inference_mode():
                out_t, aux = model.forward_with_aux(xt)
            dt = time.perf_counter() - bt
            pred01 = out_t[0].permute(1, 2, 0).cpu().numpy()
            alphas.append(float(aux["alpha"].mean().item()))
            b_means.append(float(aux["backscatter"].mean().item()))
            t_means.append(float(aux["transmission"].mean().item()))

            m = compute_full_ref_metrics(pred01, arr_ref)
            tp = torch.from_numpy(pred01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            tr = torch.from_numpy(arr_ref.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            with torch.inference_mode():
                lp = float(lpips_fn(tp, tr).item())
            rows.append(
                {
                    "dataset": dataset,
                    "model": v_name,
                    "image": p_in.name,
                    "psnr_db": m["psnr_db"],
                    "ssim": m["ssim"],
                    "lpips_alex": lp,
                    "grad_corr": compute_grad_corr(pred01, arr_ref),
                    "uiqm": compute_uiqm(pred01)["uiqm"],
                    "uciqe": compute_uciqe(pred01),
                    "alpha_mean": alphas[-1],
                    "backscatter_mean": b_means[-1],
                    "transmission_mean": t_means[-1],
                    "latency_sec": dt,
                }
            )
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"[{dataset}] Evaluated {v_name} in {time.perf_counter()-t0:.1f}s", flush=True)

    df = pd.read_csv(csv_path)
    summary = {}
    for m_name, grp in df.groupby("model", sort=False):
        summary[m_name] = {
            **aux_stats.get(m_name, {}),
            "n": int(len(grp)),
            "psnr_db": float(grp["psnr_db"].mean()),
            "ssim": float(grp["ssim"].mean()),
            "lpips_alex": float(grp["lpips_alex"].mean()),
            "grad_corr": float(grp["grad_corr"].mean()),
            "uiqm": float(grp["uiqm"].mean()),
            "uciqe": float(grp["uciqe"].mean()),
            "alpha_mean": float(grp["alpha_mean"].mean()),
            "backscatter_mean": float(grp["backscatter_mean"].mean()),
            "transmission_mean": float(grp["transmission_mean"].mean()),
            "latency_sec": float(grp["latency_sec"].mean()),
        }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== {dataset} PI-ColorUNet v2 ABLATION SUMMARY ===")
    print(pd.DataFrame(summary).T.round(4).to_string())
    return summary


def run_suim_transfer(train_ds_tag: str = "UIEB") -> dict:
    """Evaluate PI-ColorUNet v1/v2 variants zero-shot on frozen DeepLabV3_Raw & SegFormer_Raw, plus matched V2_Full adaptation."""
    test_pairs = discover_suim_pairs(ROOT / "data/SUIM/TEST")
    train_val = discover_suim_pairs(ROOT / "data/SUIM/train_val")
    rng = np.random.default_rng(17)
    idx = np.arange(len(train_val))
    rng.shuffle(idx)
    val_pairs = [train_val[i] for i in sorted(idx[:150])]
    train_pairs = [train_val[i] for i in sorted(idx[150:])]
    class_weights = compute_class_weights(train_pairs, 8)

    dl_model = build_deeplab_suim(8)
    sf_model = build_segformer_b0_suim(8)
    dl_raw_ckpt = ROOT / "results/checkpoints/DeepLabV3_Raw_best.pt"
    sf_raw_ckpt = ROOT / "results/checkpoints/segformer_Raw_best.pt"

    out_summary = {}
    per_img = []

    eval_specs = [(train_ds_tag, v) for v in ["V1_Scalar", "V2_SpecPhys", "V2_SpecWavelet", "V2_Full_TaskGated"]]
    if (ROOT / "results/checkpoints/EUVP_Dark_PIv2_V2_Full_TaskGated_best.pt").is_file():
        eval_specs.append(("EUVP_Dark", "V2_Full_TaskGated"))

    for ds_src, v_name in eval_specs:
        ckpt = ROOT / f"results/checkpoints/{ds_src}_PIv2_{v_name}_best.pt"
        if not ckpt.is_file():
            continue
        mod = build_variant(v_name)
        mod.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        pred_fn = make_torch_predictor(mod)
        for arch, seg_mod, raw_ckpt in [("deeplab", dl_model, dl_raw_ckpt), ("segformer", sf_model, sf_raw_ckpt)]:
            key = f"{arch}__Raw_to_{ds_src}_{v_name}"
            print(f"[SUIM Zero-Shot] {key}", flush=True)
            s, df_i = evaluate_suim_condition(seg_mod, arch, raw_ckpt, test_pairs, pred_fn, "Raw", f"{ds_src}_{v_name}", "matched_192x256")
            out_summary[key] = s
            per_img.append(df_i)

    # Also matched retraining on UIEB V2_Full_TaskGated for both CNN & ViT
    v2_ckpt = ROOT / f"results/checkpoints/{train_ds_tag}_PIv2_V2_Full_TaskGated_best.pt"
    v2_mod = build_variant("V2_Full_TaskGated")
    v2_mod.load_state_dict(torch.load(v2_ckpt, map_location="cpu", weights_only=True))
    v2_pred_fn = make_torch_predictor(v2_mod)
    cache_dir = ROOT / "data/SUIM/cached_192x256/piv2_full"
    cache_suim_domain(train_val, cache_dir, v2_pred_fn, "piv2_full")

    dl_v2_ckpt = train_suim_model("deeplab", "PIv2_Full", cache_dir, train_pairs, val_pairs, class_weights, 4, 3e-4)
    sf_v2_ckpt = train_suim_model("segformer", "PIv2_Full", cache_dir, train_pairs, val_pairs, class_weights, 4, 2e-4)
    for arch, seg_mod, m_ckpt in [("deeplab", dl_model, dl_v2_ckpt), ("segformer", sf_model, sf_v2_ckpt)]:
        key = f"{arch}__PIv2_Full_to_PIv2_Full"
        print(f"[SUIM Adapted] {key}", flush=True)
        s, df_i = evaluate_suim_condition(seg_mod, arch, m_ckpt, test_pairs, v2_pred_fn, "PIv2_Full", "PIv2_Full", "matched_192x256")
        out_summary[key] = s
        per_img.append(df_i)

    (ROOT / "results/suim_piv2_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    pd.concat(per_img, ignore_index=True).to_csv(ROOT / "results/suim_piv2_per_image.csv", index=False)
    print("\n=== SUIM PI-ColorUNet v2 DOWNSTREAM SUMMARY ===")
    print(
        pd.DataFrame(
            [
                {
                    "cond": k,
                    "mIoU": round(v["macro_miou"], 4),
                    "Bnd": round(v["boundary_miou"], 4),
                    "RO": round(v["per_class_iou"]["RO"], 4),
                    "RO_bnd": round(v["per_class_boundary_iou"]["RO"], 4),
                    "WR": round(v["per_class_iou"]["WR"], 4),
                }
                for k, v in out_summary.items()
            ]
        ).to_string(index=False)
    )
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["uieb", "euvp", "suim", "all"], default="uieb")
    parser.add_argument("--uieb-epochs", type=int, default=25)
    parser.add_argument("--euvp-epochs", type=int, default=8)
    parser.add_argument("--variants", nargs="+", default=None)
    args = parser.parse_args()

    set_global_seed(17)
    torch.set_num_threads(10)

    lpips_fn = lpips.LPIPS(net="alex").eval()
    task_fb = SegFormerTaskFeedbackLoss(num_stages=3, weights=(0.5, 0.3, 0.2))

    if args.stage in ("uieb", "all"):
        u_vars = args.variants or ["V1_Scalar", "V2_SpecPhys", "V2_SpecWavelet", "V2_Full_TaskGated"]
        for v in u_vars:
            train_variant("UIEB", v, epochs=args.uieb_epochs, batch_size=8, lr=1e-3, task_feedback=task_fb)
        evaluate_variants_on_test("UIEB", u_vars, lpips_fn)

    if args.stage in ("euvp", "all"):
        e_vars = args.variants or ["V1_Scalar", "V2_SpecWavelet", "V2_Full_TaskGated"]
        need_train = any(
            not (
                (ROOT / f"results/checkpoints/EUVP_Dark_PIv2_{v}_best.pt").is_file()
                and (ROOT / f"results/checkpoints/EUVP_Dark_PIv2_{v}_log.json").is_file()
            )
            for v in e_vars
        )
        e_loaders = None
        if need_train:
            t0 = time.perf_counter()
            ds_root = ROOT / "data" / "EUVP_Dark"
            train_pairs = discover_pairs(ds_root / "train" / "inputs", ds_root / "train" / "references")
            val_pairs = discover_pairs(ds_root / "val" / "inputs", ds_root / "val" / "references")
            print(f"[EUVP_Dark] Preloading {len(train_pairs)} train / {len(val_pairs)} val tensors...", flush=True)
            e_loaders = (
                DataLoader(_preload_tensor_dataset(train_pairs, (128, 128)), batch_size=12, shuffle=True, num_workers=0),
                DataLoader(_preload_tensor_dataset(val_pairs, (128, 128)), batch_size=12, shuffle=False, num_workers=0),
            )
            print(f"[EUVP_Dark] Preloaded in {time.perf_counter()-t0:.1f}s", flush=True)
        for v in e_vars:
            train_variant("EUVP_Dark", v, epochs=args.euvp_epochs, batch_size=12, lr=1e-3, task_feedback=task_fb, cached_loaders=e_loaders)
        evaluate_variants_on_test("EUVP_Dark", e_vars, lpips_fn)

    if args.stage in ("suim", "all"):
        run_suim_transfer("UIEB")


if __name__ == "__main__":
    main()
