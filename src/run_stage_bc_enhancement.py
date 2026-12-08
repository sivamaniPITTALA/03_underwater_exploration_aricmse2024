"""Stage B & C: Controlled UIEB and EUVP_Dark training, ablation, and held-out test benchmarking."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon
import torch
from torch.utils.data import DataLoader

from underwater_suite import (
    PI_ColorUNet,
    PairedEnhancementDataset,
    ResidualUNet,
    WaterGatedFusionNet,
    composite_color_ssim_loss,
    compute_full_ref_metrics,
    compute_uciqe,
    compute_uiqm,
    count_parameters,
    discover_pairs,
    enhance_clahe_lab,
    enhance_contrast_stretch,
    enhance_gray_world,
    enhance_raw_identity,
    make_torch_predictor,
    pil_to_float01,
    set_global_seed,
)


def train_model(
    model: torch.nn.Module,
    model_name: str,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    train_pairs: List[Tuple[Path, Path]],
    val_pairs: List[Tuple[Path, Path]],
    epochs: int,
    batch_size: int,
    lr: float,
    ckpt_path: Path,
    seed: int = 17,
) -> dict:
    """Train on train_pairs and select checkpoint solely via val_pairs loss."""
    set_global_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_ds = PairedEnhancementDataset(train_pairs, size=(128, 128))
    val_ds = PairedEnhancementDataset(val_pairs, size=(128, 128))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    best_val = float("inf")
    best_epoch = -1
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_sum, tr_n = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            tr_sum += float(loss.detach()) * x.shape[0]
            tr_n += x.shape[0]
        scheduler.step()

        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.inference_mode():
            for x, y in val_loader:
                pred = model(x)
                vloss = loss_fn(pred, y)
                val_sum += float(vloss) * x.shape[0]
                val_n += x.shape[0]

        tr_avg = tr_sum / max(1, tr_n)
        val_avg = val_sum / max(1, val_n)
        ep_sec = time.perf_counter() - ep_t0
        history.append({"epoch": epoch, "train_loss": tr_avg, "val_loss": val_avg, "seconds": ep_sec})
        if val_avg < best_val:
            best_val = val_avg
            best_epoch = epoch
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "epoch": epoch,
                    "best_val_loss": best_val,
                    "seed": seed,
                    "params": count_parameters(model),
                },
                ckpt_path,
            )
        print(
            f"  [{model_name}] epoch {epoch:02d}/{epochs} | train={tr_avg:.5f} | val={val_avg:.5f} | {ep_sec:.1f}s",
            flush=True,
        )

    total_train_sec = time.perf_counter() - t_start
    return {
        "model": model_name,
        "params": count_parameters(model),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "train_seconds": total_train_sec,
        "history": history,
    }


def benchmark_methods_on_test(
    test_pairs: List[Tuple[Path, Path]],
    methods: Dict[str, Callable[[Image.Image], Image.Image]],
    csv_path: Path,
) -> pd.DataFrame:
    """Evaluate all methods on held-out test_pairs at full native resolution."""
    rows = []
    for idx, (x_path, y_path) in enumerate(test_pairs):
        with Image.open(x_path) as xi, Image.open(y_path) as yi:
            x_rgb = xi.convert("RGB")
            y_rgb = yi.convert("RGB")
            ref01 = pil_to_float01(y_rgb)
            for method_name, fn in methods.items():
                t0 = time.perf_counter()
                pred_img = fn(x_rgb.copy()).convert("RGB")
                elapsed = time.perf_counter() - t0
                if pred_img.size != y_rgb.size:
                    raise ValueError(f"{method_name} altered dimensions on {x_path.name}")
                pred01 = pil_to_float01(pred_img)
                fr = compute_full_ref_metrics(pred01, ref01, data_range=1.0)
                uiqm_d = compute_uiqm(pred01)
                uciqe_v = compute_uciqe(pred01)
                rows.append(
                    {
                        "image": x_path.name,
                        "method": method_name,
                        "width": y_rgb.size[0],
                        "height": y_rgb.size[1],
                        "runtime_seconds": elapsed,
                        "mse": fr["mse"],
                        "mae": fr["mae"],
                        "psnr_db": fr["psnr_db"],
                        "ssim": fr["ssim"],
                        "uiqm": uiqm_d["uiqm"],
                        "uciqe": uciqe_v,
                    }
                )
        if (idx + 1) % 100 == 0 or (idx + 1) == len(test_pairs):
            print(f"  Evaluated {idx + 1}/{len(test_pairs)} test images", flush=True)

    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def summarize_benchmark(df: pd.DataFrame, reference_method: str = "ResidualUNet_L1") -> dict:
    """Aggregate per-method metrics and run paired Wilcoxon significance tests."""
    agg = {}
    for method_name, sub in df.groupby("method", sort=False):
        agg[method_name] = {
            "n": int(len(sub)),
            "psnr_mean": float(sub["psnr_db"].mean()),
            "psnr_std": float(sub["psnr_db"].std(ddof=1)),
            "ssim_mean": float(sub["ssim"].mean()),
            "ssim_std": float(sub["ssim"].std(ddof=1)),
            "mse_mean": float(sub["mse"].mean()),
            "mae_mean": float(sub["mae"].mean()),
            "uiqm_mean": float(sub["uiqm"].mean()),
            "uciqe_mean": float(sub["uciqe"].mean()),
            "runtime_ms_mean": float(sub["runtime_seconds"].mean() * 1000.0),
        }

    tests = {}
    if reference_method in set(df["method"]):
        ref_sub = df[df["method"] == reference_method].sort_values("image")
        for method_name in df["method"].unique():
            if method_name == reference_method:
                continue
            cand_sub = df[df["method"] == method_name].sort_values("image")
            assert list(cand_sub["image"]) == list(ref_sub["image"])
            stat_p, p_psnr = wilcoxon(cand_sub["psnr_db"].values, ref_sub["psnr_db"].values)
            stat_s, p_ssim = wilcoxon(cand_sub["ssim"].values, ref_sub["ssim"].values)
            tests[f"{method_name}_vs_{reference_method}"] = {
                "delta_psnr_db": float(cand_sub["psnr_db"].mean() - ref_sub["psnr_db"].mean()),
                "wilcoxon_psnr_p": float(p_psnr),
                "delta_ssim": float(cand_sub["ssim"].mean() - ref_sub["ssim"].mean()),
                "wilcoxon_ssim_p": float(p_ssim),
            }
    return {"metrics_by_method": agg, "paired_wilcoxon": tests}


def build_model(arch: str) -> torch.nn.Module:
    if arch == "ResidualUNet":
        return ResidualUNet(width=24)
    if arch == "WaterGatedFusionNet":
        return WaterGatedFusionNet(width=16)
    if arch == "PI_ColorUNet":
        return PI_ColorUNet(width=24)
    raise ValueError(f"Unknown arch: {arch}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["UIEB", "EUVP_Dark"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of run names to train")
    args = parser.parse_args()

    set_global_seed(args.seed)
    root = Path("data") / args.dataset
    train_pairs = discover_pairs(root / "train" / "inputs", root / "train" / "references")
    val_pairs = discover_pairs(root / "val" / "inputs", root / "val" / "references")
    test_pairs = discover_pairs(root / "test" / "inputs", root / "test" / "references")
    print(f"{args.dataset}: train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}")

    ckpt_dir = Path("results/checkpoints")
    all_specs = [
        ("WaterGatedFusionNet", "WaterGatedFusionNet", torch.nn.functional.l1_loss),
        ("ResidualUNet_L1", "ResidualUNet", torch.nn.functional.l1_loss),
        ("PI_ColorUNet_L1Only", "PI_ColorUNet", torch.nn.functional.l1_loss),
        ("PI_ColorUNet_MultiLoss", "PI_ColorUNet", composite_color_ssim_loss),
    ]
    specs = [s for s in all_specs if args.models is None or s[0] in args.models]

    train_logs = []
    methods: Dict[str, Callable[[Image.Image], Image.Image]] = {
        "raw_identity": enhance_raw_identity,
        "contrast_stretch": enhance_contrast_stretch,
        "gray_world": enhance_gray_world,
        "clahe_lab": enhance_clahe_lab,
    }

    for run_name, arch, loss_fn in specs:
        ckpt_path = ckpt_dir / f"{args.dataset}_{run_name}_best.pt"
        log_path = ckpt_dir / f"{args.dataset}_{run_name}_log.json"
        if ckpt_path.is_file() and log_path.is_file():
            log = json.loads(log_path.read_text(encoding="utf-8"))
            print(f"  [{run_name}] loaded existing checkpoint & log (best_epoch={log['best_epoch']}, val={log['best_val_loss']:.5f})", flush=True)
        else:
            model = build_model(arch)
            log = train_model(
                model=model,
                model_name=run_name,
                loss_fn=loss_fn,
                train_pairs=train_pairs,
                val_pairs=val_pairs,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                ckpt_path=ckpt_path,
                seed=args.seed,
            )
            log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        train_logs.append(log)
        best_model = build_model(arch)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        best_model.load_state_dict(ckpt["model_state_dict"])
        methods[run_name] = make_torch_predictor(best_model)

    # Cross-domain checkpoint if the other dataset's PI_ColorUNet_MultiLoss exists
    other_ds = "EUVP_Dark" if args.dataset == "UIEB" else "UIEB"
    other_ckpt = ckpt_dir / f"{other_ds}_PI_ColorUNet_MultiLoss_best.pt"
    if other_ckpt.is_file():
        cross_model = PI_ColorUNet(width=24)
        cross_model.load_state_dict(torch.load(other_ckpt, map_location="cpu", weights_only=True)["model_state_dict"])
        methods[f"PI_ColorUNet_MultiLoss_from_{other_ds}"] = make_torch_predictor(cross_model)

    csv_path = Path("results") / f"{args.dataset.lower()}_test_results.csv"
    df_test = benchmark_methods_on_test(test_pairs, methods, csv_path)
    summary = summarize_benchmark(df_test, reference_method="ResidualUNet_L1")
    summary["dataset"] = args.dataset
    summary["environment"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "seed": args.seed,
        "train_size": len(train_pairs),
        "val_size": len(val_pairs),
        "test_size": len(test_pairs),
    }
    summary["training_logs"] = train_logs

    json_path = Path("results") / f"{args.dataset.lower()}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== {args.dataset} HELD-OUT TEST SUMMARY ===")
    for m, s in summary["metrics_by_method"].items():
        print(
            f"  {m:34s} | PSNR={s['psnr_mean']:.3f}±{s['psnr_std']:.3f} | "
            f"SSIM={s['ssim_mean']:.4f}±{s['ssim_std']:.4f} | UIQM={s['uiqm_mean']:.3f} | "
            f"UCIQE={s['uciqe_mean']:.3f} | {s['runtime_ms_mean']:.1f}ms"
        )


if __name__ == "__main__":
    main()
