"""Controlled sensitivity sweep over SegFormer task feedback weight lambda_task in {0.0, 0.02, 0.04, 0.08, 0.16}."""

from __future__ import annotations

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
    discover_suim_pairs,
    evaluate_suim_condition,
)
from underwater_suite import (
    composite_color_ssim_loss,
    compute_full_ref_metrics,
    compute_uiqm,
    discover_pairs,
    make_torch_predictor,
    pil_to_float01,
    set_global_seed,
)

LAMBDAS = [0.0, 0.02, 0.04, 0.08, 0.16]


def select_stratified_uieb_subset(train_pairs: List[Tuple[Path, Path]], n_sub: int = 240) -> List[Tuple[Path, Path]]:
    """Select n_sub UIEB training pairs stratified across red-to-green brightness/attenuation quartiles."""
    scores = []
    for p_in, _ in train_pairs:
        with Image.open(p_in) as im:
            arr = np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        r_g = float(arr[..., 0].mean() / max(arr[..., 1].mean(), 1e-4))
        scores.append(r_g)
    order = np.argsort(scores)
    strata = np.array_split(order, 4)
    rng = np.random.default_rng(17)
    per_stratum = n_sub // 4
    chosen = []
    for s in strata:
        pick = rng.choice(s, size=per_stratum, replace=False)
        chosen.extend(pick.tolist())
    return [train_pairs[i] for i in sorted(chosen)]


def preload_tensors(pairs: List[Tuple[Path, Path]], size: Tuple[int, int] = (128, 128)) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for x_p, y_p in pairs:
        with Image.open(x_p) as xi, Image.open(y_p) as yi:
            xr = np.asarray(xi.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            yr = np.asarray(yi.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        xs.append(torch.from_numpy(xr.copy()).permute(2, 0, 1))
        ys.append(torch.from_numpy(yr.copy()).permute(2, 0, 1))
    return torch.stack(xs), torch.stack(ys)


def main() -> None:
    torch.set_num_threads(10)
    set_global_seed(17)

    ds_root = ROOT / "data/UIEB"
    train_pairs = discover_pairs(ds_root / "train" / "inputs", ds_root / "train" / "references")
    val_pairs = discover_pairs(ds_root / "val" / "inputs", ds_root / "val" / "references")
    test_pairs = discover_pairs(ds_root / "test" / "inputs", ds_root / "test" / "references")
    sub_train_pairs = select_stratified_uieb_subset(train_pairs, n_sub=240)

    print(f"[LambdaSweep] UIEB sub_train={len(sub_train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}", flush=True)
    x_tr, y_tr = preload_tensors(sub_train_pairs, (128, 128))
    x_va, y_va = preload_tensors(val_pairs, (128, 128))

    task_fb = SegFormerTaskFeedbackLoss(num_stages=3, weights=(0.5, 0.3, 0.2))
    print("[LambdaSweep] Pre-caching frozen SegFormer-B0 target features for n=240...", flush=True)
    with torch.inference_mode():
        ref_feats = task_fb._extract(y_tr)
    f0, f1, f2 = ref_feats

    train_ds = TensorDataset(x_tr, y_tr, f0, f1, f2)
    val_ds = TensorDataset(x_va, y_va)

    epochs = 20
    batch_size = 16
    ckpt_dir = ROOT / "results/checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    lpips_fn = lpips.LPIPS(net="alex").eval()
    dl_model = build_deeplab_suim(8)
    sf_model = build_segformer_b0_suim(8)
    dl_raw_ckpt = ckpt_dir / "DeepLabV3_Raw_best.pt"
    sf_raw_ckpt = ckpt_dir / "segformer_Raw_best.pt"
    suim_test = discover_suim_pairs(ROOT / "data/SUIM/TEST")

    results = []
    for lam in LAMBDAS:
        tag = f"lam_{lam:.2f}".replace(".", "_")
        ckpt_path = ckpt_dir / f"UIEB_lambda_sweep_{tag}_best.pt"
        log_path = ckpt_dir / f"UIEB_lambda_sweep_{tag}_log.json"

        set_global_seed(17)
        model = PI_ColorUNetV2(width=24, use_spectral_physics=True, use_wavelet=True, use_residual_gate=True)

        if ckpt_path.is_file() and log_path.is_file():
            print(f"[LambdaSweep] Reusing cached {ckpt_path.name}", flush=True)
            log_data = json.loads(log_path.read_text(encoding="utf-8"))
        else:
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader), eta_min=1e-5)

            best_val = -1.0
            best_ep = -1
            t_start = time.perf_counter()
            for ep in range(1, epochs + 1):
                model.train()
                ep_loss = 0.0
                for xb, yb, r0, r1, r2 in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    pred, aux = model.forward_with_aux(xb)
                    loss = 0.75 * composite_color_ssim_loss(pred, yb) + 0.25 * composite_color_ssim_loss(aux["j_phys"], yb)
                    if lam > 0.0:
                        fp = task_fb._extract(pred)
                        ltask = (
                            task_fb.weights[0] * F.mse_loss(fp[0], r0)
                            + task_fb.weights[1] * F.mse_loss(fp[1], r1)
                            + task_fb.weights[2] * F.mse_loss(fp[2], r2)
                        )
                        loss = loss + lam * ltask
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    scheduler.step()
                    ep_loss += float(loss.item())

                model.eval()
                val_psnrs = []
                with torch.inference_mode():
                    for xb, yb in val_loader:
                        pred = model(xb)
                        mse = torch.mean((pred - yb) ** 2, dim=(1, 2, 3))
                        val_psnrs.extend((10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-10))).cpu().tolist())
                mv = float(np.mean(val_psnrs))
                if mv > best_val:
                    best_val = mv
                    best_ep = ep
                    torch.save(model.state_dict(), ckpt_path)
            elapsed = time.perf_counter() - t_start
            gr, gb = model.get_dispersion_exponents()
            log_data = {"lambda_task": lam, "best_ep": best_ep, "best_val_psnr": best_val, "train_seconds": elapsed, "gamma_r": gr, "gamma_b": gb}
            log_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
            print(f"[LambdaSweep] lambda={lam:.2f} done in {elapsed:.1f}s (best_val={best_val:.3f}dB @ ep {best_ep})", flush=True)

        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()
        gr, gb = model.get_dispersion_exponents()

        # Evaluate on UIEB Test (n=90 native)
        psnrs, ssims, lpipss, grads, uiqms, alphas = [], [], [], [], [], []
        for p_in, p_ref in test_pairs:
            with Image.open(p_in) as ii, Image.open(p_ref) as ir:
                ai, ar = pil_to_float01(ii), pil_to_float01(ir)
            xt = torch.from_numpy(ai.copy()).permute(2, 0, 1).unsqueeze(0)
            with torch.inference_mode():
                out_t, aux = model.forward_with_aux(xt)
            pred01 = out_t[0].permute(1, 2, 0).cpu().numpy()
            m = compute_full_ref_metrics(pred01, ar)
            tp = torch.from_numpy(pred01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            tr = torch.from_numpy(ar.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            with torch.inference_mode():
                lp = float(lpips_fn(tp, tr).item())
            psnrs.append(m["psnr_db"])
            ssims.append(m["ssim"])
            lpipss.append(lp)
            grads.append(compute_grad_corr(pred01, ar))
            uiqms.append(compute_uiqm(pred01)["uiqm"])
            alphas.append(float(aux["alpha"].mean().item()))

        # Zero-shot SUIM SegFormer & DeepLabV3
        pred_fn = make_torch_predictor(model)
        s_sf, _ = evaluate_suim_condition(sf_model, "segformer", sf_raw_ckpt, suim_test, pred_fn, "Raw", tag, "matched_192x256")
        s_dl, _ = evaluate_suim_condition(dl_model, "deeplab", dl_raw_ckpt, suim_test, pred_fn, "Raw", tag, "matched_192x256")

        row = {
            "lambda_task": lam,
            "val_psnr_db": float(log_data["best_val_psnr"]),
            "test_psnr_db": float(np.mean(psnrs)),
            "test_ssim": float(np.mean(ssims)),
            "test_lpips": float(np.mean(lpipss)),
            "test_grad_corr": float(np.mean(grads)),
            "test_uiqm": float(np.mean(uiqms)),
            "alpha_mean": float(np.mean(alphas)),
            "gamma_r": gr,
            "gamma_b": gb,
            "suim_segformer_miou": float(s_sf["macro_miou"]),
            "suim_segformer_bnd": float(s_sf["boundary_miou"]),
            "suim_deeplab_miou": float(s_dl["macro_miou"]),
            "suim_deeplab_bnd": float(s_dl["boundary_miou"]),
        }
        results.append(row)
        print(
            f"  [Eval lam={lam:.2f}] UIEB Test PSNR={row['test_psnr_db']:.3f} LPIPS={row['test_lpips']:.4f} | "
            f"SUIM ViT mIoU={row['suim_segformer_miou']:.4f} CNN mIoU={row['suim_deeplab_miou']:.4f}",
            flush=True,
        )
        del model
        gc.collect()

    (ROOT / "results/joe_lambda_sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(ROOT / "results/joe_lambda_sweep.csv", index=False)
    print("\n=== LAMBDA_TASK SENSITIVITY SWEEP SUMMARY ===")
    print(pd.DataFrame(results).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
