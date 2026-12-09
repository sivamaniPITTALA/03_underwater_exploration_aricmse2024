"""Self-contained 200-epoch CUDA GPU training script for Google Colab / Kaggle.

Scales the exact controlled protocol (SEED=17, disjoint train/val/test splits,
data_range=1.0, LPIPS, class-balanced 2x2 DeepLabV3-ResNet50 + joint end-to-end
fine-tuning) to full GPU convergence (200 epochs at 256x256).

Usage on Colab / Kaggle (after placing or syncing data/{EUVP_Dark,UIEB,SUIM}):
    python src/colab_gpu_200ep.py --dataset EUVP_Dark --epochs 200 --batch-size 16
    python src/colab_gpu_200ep.py --dataset UIEB --epochs 200 --batch-size 16
    python src/colab_gpu_200ep.py --suim-epochs 60 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

from underwater_suite import (
    PI_ColorUNet,
    PairedEnhancementDataset,
    ResidualUNet,
    WaterGatedFusionNet,
    composite_color_ssim_loss,
    compute_full_ref_metrics,
    count_parameters,
    discover_pairs,
    pil_to_float01,
    set_global_seed,
)
from pi_colorunet_v2 import PI_ColorUNetV2, SegFormerTaskFeedbackLoss
from run_upgrade_suim_2x2 import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUIMPreprocessedDataset,
    compute_class_weights,
    compute_miou_from_cm,
    discover_suim_pairs,
    soft_dice_loss,
)


def _bootstrap_ci95(values: np.ndarray, n_boot: int = 5000, seed: int = 17) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(0.5 * (hi - lo))


def evaluate_gpu_test_with_ci(
    model: nn.Module,
    dataset: str,
    save_dir: Path,
    tag: str,
    device: torch.device,
) -> dict:
    from underwater_suite import compute_uiqm

    root = Path("data") / dataset
    test_pairs = discover_pairs(root / "test" / "inputs", root / "test" / "references")
    model = model.to(device).eval()

    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    except Exception:
        lpips_fn = None

    psnrs, ssims, lpipss, uiqms = [], [], [], []
    with torch.inference_mode():
        for xp, yp in test_pairs:
            with Image.open(xp) as xi, Image.open(yp) as yi:
                x_np, y_np = pil_to_float01(xi), pil_to_float01(yi)
            x_t = torch.from_numpy(x_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            pred_t = model(x_t)
            pred_np = pred_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            m = compute_full_ref_metrics(pred_np, y_np, data_range=1.0)
            psnrs.append(m["psnr_db"])
            ssims.append(m["ssim"])
            uiqms.append(compute_uiqm(pred_np)["uiqm"])
            if lpips_fn is not None:
                y_t = torch.from_numpy(y_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
                lp_v = float(lpips_fn(pred_t * 2.0 - 1.0, y_t * 2.0 - 1.0).item())
                lpipss.append(lp_v)

    res = {
        "dataset": dataset,
        "tag": tag,
        "n": len(test_pairs),
        "psnr_mean": _bootstrap_ci95(np.array(psnrs))[0],
        "psnr_ci95": _bootstrap_ci95(np.array(psnrs))[1],
        "ssim_mean": _bootstrap_ci95(np.array(ssims))[0],
        "ssim_ci95": _bootstrap_ci95(np.array(ssims))[1],
        "uiqm_mean": _bootstrap_ci95(np.array(uiqms))[0],
        "uiqm_ci95": _bootstrap_ci95(np.array(uiqms))[1],
    }
    if lpipss:
        res["lpips_mean"], res["lpips_ci95"] = _bootstrap_ci95(np.array(lpipss))
    if hasattr(model, "get_dispersion_exponents"):
        res["gamma_r"], res["gamma_b"] = model.get_dispersion_exponents()

    out_json = save_dir / f"{dataset}_{tag}_test_ci95.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{dataset}:{tag} Test CI95] " + json.dumps(res))
    return res


def _find_latest_periodic_checkpoint(save_dir: Path, dataset: str, name: str) -> tuple[Path | None, int]:
    """Return the highest-epoch periodic checkpoint in save_dir matching this dataset/model."""
    pattern = f"{dataset}_epoch_*.pth" if name.startswith("PI_ColorUNetV2") else f"{dataset}_{name}_epoch_*.pth"
    best_ep, best_path = 0, None
    for cand in save_dir.glob(pattern):
        m = re.search(r"_epoch_(\d+)\.pth$", cand.name)
        if m and int(m.group(1)) > best_ep:
            best_ep = int(m.group(1))
            best_path = cand
    return best_path, best_ep


def train_gpu_enhancer(
    model: nn.Module,
    name: str,
    dataset: str,
    train_pairs,
    val_pairs,
    epochs: int,
    batch_size: int,
    lr: float = 2e-4,
    seed: int = 17,
    task_loss_fn: nn.Module | None = None,
    lambda_task: float = 0.0,
    save_dir: Path = Path("results/checkpoints_gpu"),
    save_freq: int = 10,
    resume_from: Path | None = None,
    auto_resume: bool = True,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_global_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        PairedEnhancementDataset(train_pairs, size=(256, 256)),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        PairedEnhancementDataset(val_pairs, size=(256, 256)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = model.to(device)
    if task_loss_fn is not None:
        task_loss_fn = task_loss_fn.to(device).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"{dataset}_{name}_{epochs}ep_best.pt"
    best_val = float("inf")
    start_epoch = 1

    resume_ckpt = resume_from if (resume_from is not None and resume_from.is_file()) else None
    if resume_ckpt is None and auto_resume:
        resume_ckpt, _ = _find_latest_periodic_checkpoint(save_dir, dataset, name)

    if resume_ckpt is not None and resume_ckpt.is_file():
        ck = torch.load(resume_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        resumed_epoch = int(ck.get("epoch", 0))
        if "scheduler_state_dict" in ck:
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        else:
            for _ in range(resumed_epoch):
                scheduler.step()
        if "scaler_state_dict" in ck and device.type == "cuda":
            scaler.load_state_dict(ck["scaler_state_dict"])
        if "best_val" in ck:
            best_val = float(ck["best_val"])
        elif ckpt_path.is_file():
            best_meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            best_val = float(best_meta.get("best_val", best_val))
        start_epoch = resumed_epoch + 1
        print(
            f"[{dataset}:{name}] Resumed from {resume_ckpt.name} "
            f"(epoch {resumed_epoch} -> {min(start_epoch, epochs)}/{epochs}, best_val={best_val:.5f})"
        )

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                if hasattr(model, "forward_with_aux") and getattr(model, "use_residual_gate", False):
                    pred, aux = model.forward_with_aux(x)
                    loss = composite_color_ssim_loss(pred, y) + 0.25 * composite_color_ssim_loss(aux["j_phys"], y)
                else:
                    pred = model(x)
                    loss = composite_color_ssim_loss(pred, y)
                if task_loss_fn is not None and lambda_task > 0.0:
                    loss = loss + lambda_task * task_loss_fn(pred, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.inference_mode():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                val_sum += float(composite_color_ssim_loss(model(x), y)) * x.shape[0]
                val_n += x.shape[0]
        val_avg = val_sum / max(1, val_n)
        if val_avg < best_val:
            best_val = val_avg
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "best_val": best_val}, ckpt_path)
        if save_freq > 0 and epoch % save_freq == 0:
            tag = f"{dataset}_epoch_{epoch}.pth" if name.startswith("PI_ColorUNetV2") else f"{dataset}_{name}_epoch_{epoch}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val": best_val,
                },
                save_dir / tag,
            )
        if epoch % 10 == 0 or epoch == epochs:
            print(f"[{dataset}:{name}] epoch {epoch:03d}/{epochs} | val={val_avg:.5f} | best={best_val:.5f}")
    if not ckpt_path.is_file() and resume_ckpt is not None and resume_ckpt.is_file():
        return resume_ckpt
    return ckpt_path


def train_joint_enhancer_segmenter(
    enhancer: nn.Module,
    train_pairs,
    val_pairs,
    class_weights: torch.Tensor,
    epochs: int = 60,
    batch_size: int = 8,
) -> Path:
    """Joint end-to-end fine-tuning of enhancer + DeepLabV3-ResNet50 on SUIM."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    seg.classifier[4] = nn.Conv2d(256, 8, kernel_size=1)
    seg.aux_classifier = None
    enhancer = enhancer.to(device)
    seg = seg.to(device)
    cw = class_weights.to(device)
    mean_t = IMAGENET_MEAN.to(device)
    std_t = IMAGENET_STD.to(device)

    train_loader = DataLoader(SUIMPreprocessedDataset(train_pairs, size=(256, 256)), batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(SUIMPreprocessedDataset(val_pairs, size=(256, 256)), batch_size=batch_size, shuffle=False, num_workers=2)

    opt = torch.optim.AdamW(
        [{"params": enhancer.parameters(), "lr": 5e-5}, {"params": seg.parameters(), "lr": 2e-4}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    ckpt_path = Path("results/checkpoints_gpu/SUIM_joint_enhancer_resnet50_best.pt")
    best_miou = -1.0

    for epoch in range(1, epochs + 1):
        enhancer.train()
        seg.train()
        for x_norm, y in train_loader:
            x_norm, y = x_norm.to(device), y.to(device)
            # Recover [0,1] RGB for enhancer, then normalize for DeepLabV3-ResNet50
            x_01 = torch.clamp(x_norm * std_t + mean_t, 0.0, 1.0)
            x_enh = enhancer(x_01)
            x_enh_norm = (x_enh - mean_t) / std_t
            opt.zero_grad(set_to_none=True)
            logits = seg(x_enh_norm)["out"]
            loss = 0.5 * F.cross_entropy(logits, y, weight=cw) + 0.5 * soft_dice_loss(logits, y)
            loss.backward()
            opt.step()
        sched.step()

        enhancer.eval()
        seg.eval()
        cm = np.zeros((8, 8), dtype=np.int64)
        with torch.inference_mode():
            for x_norm, y in val_loader:
                x_norm = x_norm.to(device)
                x_01 = torch.clamp(x_norm * std_t + mean_t, 0.0, 1.0)
                logits = seg((enhancer(x_01) - mean_t) / std_t)["out"]
                preds = logits.argmax(dim=1).cpu().numpy()
                targs = y.numpy()
                cm += np.bincount(targs.ravel() * 8 + preds.ravel(), minlength=64).reshape(8, 8)
        miou, _ = compute_miou_from_cm(cm)
        if miou > best_miou:
            best_miou = miou
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"enhancer": enhancer.state_dict(), "segmenter": seg.state_dict(), "val_miou": miou}, ckpt_path)
    return ckpt_path


def _load_piv2_from_ckpt(ckpt_path: Path, width: int, device: torch.device) -> PI_ColorUNetV2:
    mdl = PI_ColorUNetV2(width=width, use_spectral_physics=True, use_wavelet=True, use_residual_gate=True).to(device).eval()
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    sd = ck.get("model") or ck.get("model_state_dict") or ck
    mdl.load_state_dict(sd)
    return mdl


def _validate_uid2021_on_gpu(mdl: PI_ColorUNetV2, width: int, device: torch.device) -> dict:
    """Validate converged PI-ColorUNet v2 across all 6 UID2021 water categories (no clean GT refs needed)."""
    from underwater_suite import compute_uciqe, compute_uiqm

    uid_root = Path("data/UID2021")
    if not uid_root.is_dir():
        return {"status": "skipped_missing_data_UID2021"}

    cats = ["B", "BG", "G", "H", "LL", "T"]
    by_cat: dict = {}
    all_uiqm, all_uciqe, all_alpha, all_b, all_tr = [], [], [], [], []
    with torch.inference_mode():
        for cat in cats:
            cdir = uid_root / cat
            if not cdir.is_dir():
                continue
            imgs = sorted(
                p for p in cdir.rglob("*")
                if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
            )
            uiqms, uciqes, alphas, bs, trs = [], [], [], [], []
            for p in imgs:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    w0, h0 = rgb.size
                    nh, nw = max(16, (h0 // 8) * 8), max(16, (w0 // 8) * 8)
                    if (nw, nh) != (w0, h0):
                        rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
                    x_np = pil_to_float01(rgb)
                xt = torch.from_numpy(x_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
                pred, aux = mdl.forward_with_aux(xt)
                out_np = pred.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                uiqms.append(compute_uiqm(out_np)["uiqm"])
                uciqes.append(compute_uciqe(out_np))
                alphas.append(float(aux["alpha"].mean().item()))
                bs.append(float(aux["backscatter"].mean().item()))
                trs.append(float(aux["transmission"][:, 0].mean().item()))
            if uiqms:
                by_cat[cat] = {
                    "n": len(uiqms),
                    "uiqm_mean": float(np.mean(uiqms)),
                    "uciqe_mean": float(np.mean(uciqes)),
                    "alpha_mean": float(np.mean(alphas)),
                    "backscatter_mean": float(np.mean(bs)),
                    "tr_mean": float(np.mean(trs)),
                }
                all_uiqm.extend(uiqms)
                all_uciqe.extend(uciqes)
                all_alpha.extend(alphas)
                all_b.extend(bs)
                all_tr.extend(trs)
    res = {
        "status": "ok",
        "n_images": len(all_uiqm),
        "uiqm_mean": float(np.mean(all_uiqm)) if all_uiqm else 0.0,
        "uciqe_mean": float(np.mean(all_uciqe)) if all_uciqe else 0.0,
        "alpha_mean": float(np.mean(all_alpha)) if all_alpha else 0.0,
        "backscatter_mean": float(np.mean(all_b)) if all_b else 0.0,
        "tr_mean": float(np.mean(all_tr)) if all_tr else 0.0,
        "by_category": by_cat,
    }
    print(f"[UID2021 Validated] n={res['n_images']} | UIQM={res['uiqm_mean']:.4f} | UCIQE={res['uciqe_mean']:.4f} | alpha={res['alpha_mean']:.3f}")
    return res


def _eval_seg_gpu(
    seg: nn.Module,
    arch: str,
    pairs,
    cw: torch.Tensor,
    epochs: int,
    enhancer: PI_ColorUNetV2 | None,
    train_enhanced: bool,
    test_enhanced: bool,
    device: torch.device,
) -> dict:
    """Fast GPU SUIM train + test evaluator (8-class macro mIoU + 2%-diag Boundary IoU)."""
    from run_rev2_suim_complete import compute_boundary_cm_and_miou, forward_logits

    rng = np.random.default_rng(17)
    train_val = discover_suim_pairs(Path("data/SUIM/train_val"))
    idx = np.arange(len(train_val))
    rng.shuffle(idx)
    va_pairs = [train_val[i] for i in sorted(idx[:150])]
    tr_pairs = [train_val[i] for i in sorted(idx[150:])]

    mean_t = IMAGENET_MEAN.to(device)
    std_t = IMAGENET_STD.to(device)
    seg = seg.to(device)
    tr_loader = DataLoader(SUIMPreprocessedDataset(tr_pairs, size=(256, 192)), batch_size=8, shuffle=True, drop_last=True, num_workers=2)
    va_loader = DataLoader(SUIMPreprocessedDataset(va_pairs, size=(256, 192)), batch_size=8, shuffle=False, num_workers=2)
    te_loader = DataLoader(SUIMPreprocessedDataset(pairs, size=(256, 192)), batch_size=1, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(seg.parameters(), lr=6e-5 if arch == "segformer" else 2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-6)
    ce_fn = nn.CrossEntropyLoss(weight=cw.to(device))
    best_miou, best_sd = -1.0, None

    def _prep(x_norm: torch.Tensor, apply_enh: bool) -> torch.Tensor:
        if not apply_enh or enhancer is None:
            return x_norm
        with torch.no_grad():
            x01 = torch.clamp(x_norm * std_t + mean_t, 0.0, 1.0)
            return (enhancer(x01) - mean_t) / std_t

    for _ep in range(1, epochs + 1):
        seg.train()
        for x_norm, y in tr_loader:
            x_norm, y = x_norm.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = forward_logits(seg, arch, _prep(x_norm, train_enhanced), out_hw=(192, 256))
            loss = 0.5 * ce_fn(logits, y) + 0.5 * soft_dice_loss(logits, y)
            loss.backward()
            opt.step()
        sched.step()
        seg.eval()
        cm = np.zeros((8, 8), dtype=np.int64)
        with torch.inference_mode():
            for x_norm, y in va_loader:
                pred = forward_logits(seg, arch, _prep(x_norm.to(device), train_enhanced), out_hw=(192, 256)).argmax(dim=1).cpu().numpy()
                gt = y.numpy()
                cm += np.bincount(gt.ravel() * 8 + pred.ravel(), minlength=64).reshape(8, 8)
        miou, _ = compute_miou_from_cm(cm)
        if miou > best_miou:
            best_miou = miou
            best_sd = {k: v.detach().cpu() for k, v in seg.state_dict().items()}

    if best_sd is not None:
        seg.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    seg.eval()
    cm = np.zeros((8, 8), dtype=np.int64)
    bi_tot, bu_tot = np.zeros(8, dtype=np.float64), np.zeros(8, dtype=np.float64)
    with torch.inference_mode():
        for x_norm, y in te_loader:
            pred = forward_logits(seg, arch, _prep(x_norm.to(device), test_enhanced), out_hw=(192, 256)).argmax(dim=1)[0].cpu().numpy()
            gt = y[0].numpy()
            cm += np.bincount(gt.ravel() * 8 + pred.ravel(), minlength=64).reshape(8, 8)
            bi, bu = compute_boundary_cm_and_miou(pred, gt, 8, ratio=0.02)
            bi_tot += bi
            bu_tot += bu
    macro_miou, _ = compute_miou_from_cm(cm)
    bnd_ious = [bi_tot[c] / bu_tot[c] for c in range(8) if bu_tot[c] > 0]
    ro_bnd = float(bi_tot[4] / bu_tot[4]) if bu_tot[4] > 0 else 0.0
    return {
        "n_test": len(pairs),
        "macro_miou": float(macro_miou),
        "boundary_miou": float(np.mean(bnd_ious)) if bnd_ious else 0.0,
        "ro_boundary_iou": ro_bnd,
        "pix_acc": float(np.trace(cm) / max(1, cm.sum())),
    }


def _validate_suim_on_gpu(mdl: PI_ColorUNetV2, epochs: int, device: torch.device) -> dict:
    """Validate converged PI-ColorUNet v2 on SUIM TEST (n=110): Raw baseline, Zero-Shot, & Adapted ViT/CNN."""
    from run_rev2_suim_complete import build_deeplab_suim, build_segformer_b0_suim

    if not Path("data/SUIM/TEST").is_dir():
        return {"status": "skipped_missing_data_SUIM"}
    train_val = discover_suim_pairs(Path("data/SUIM/train_val"))
    test_pairs = discover_suim_pairs(Path("data/SUIM/TEST"))
    cw = compute_class_weights(train_val, 8)
    results: dict = {"status": "ok", "epochs": epochs, "n_test": len(test_pairs)}
    for arch, builder in [("segformer", build_segformer_b0_suim), ("deeplab", build_deeplab_suim)]:
        raw_seg = builder(8)
        results[f"{arch}_raw_to_raw"] = _eval_seg_gpu(raw_seg, arch, test_pairs, cw, epochs, mdl, False, False, device)
        # Zero-shot uses the Raw-trained segmenter on enhanced images directly
        results[f"{arch}_raw_to_piv2_zeroshot"] = _eval_seg_gpu(raw_seg, arch, test_pairs, cw, 0, mdl, False, True, device)
        results[f"{arch}_piv2_to_piv2_adapted"] = _eval_seg_gpu(builder(8), arch, test_pairs, cw, epochs, mdl, True, True, device)
        print(
            f"[SUIM:{arch}] Raw={results[f'{arch}_raw_to_raw']['macro_miou']:.4f} | "
            f"ZeroShot={results[f'{arch}_raw_to_piv2_zeroshot']['macro_miou']:.4f} | "
            f"Adapted={results[f'{arch}_piv2_to_piv2_adapted']['macro_miou']:.4f}"
        )
    return results


def validate_all_five_datasets(save_dir: Path, width: int, suim_epochs: int, device: torch.device) -> dict:
    """Run unified validation across all 5 Colab datasets using the converged 2-dataset GPU checkpoints."""
    summary: dict = {"device": str(device), "datasets": {}}

    # 1 & 2. Paired restoration datasets (UIEB + EUVP_Dark)
    uieb_ckpt = next(
        (p for p in [save_dir / "pi_colorunet_v2_256_converged_UIEB.pth", save_dir / f"UIEB_PI_ColorUNetV2_w{width}_200ep_best.pt", save_dir / "pi_colorunet_v2_256_converged.pth"] if p.is_file()),
        None,
    )
    euvp_ckpt = next(
        (p for p in [save_dir / "pi_colorunet_v2_256_converged_EUVP_Dark.pth", save_dir / f"EUVP_Dark_PI_ColorUNetV2_w{width}_200ep_best.pt", save_dir / "pi_colorunet_v2_256_converged.pth"] if p.is_file()),
        None,
    )
    uieb_mdl = _load_piv2_from_ckpt(uieb_ckpt, width, device) if uieb_ckpt else None
    euvp_mdl = _load_piv2_from_ckpt(euvp_ckpt, width, device) if euvp_ckpt else None

    if uieb_mdl is not None and Path("data/UIEB").is_dir():
        summary["datasets"]["UIEB"] = evaluate_gpu_test_with_ci(uieb_mdl, "UIEB", save_dir, f"PI_ColorUNetV2_w{width}", device)
    else:
        summary["datasets"]["UIEB"] = {"status": "skipped_missing_ckpt_or_data"}

    if euvp_mdl is not None and Path("data/EUVP_Dark").is_dir():
        summary["datasets"]["EUVP_Dark"] = evaluate_gpu_test_with_ci(euvp_mdl, "EUVP_Dark", save_dir, f"PI_ColorUNetV2_w{width}", device)
    else:
        summary["datasets"]["EUVP_Dark"] = {"status": "skipped_missing_ckpt_or_data"}

    # 3. Downstream 8-class semantic segmentation (SUIM)
    ref_mdl = uieb_mdl or euvp_mdl
    if ref_mdl is not None:
        summary["datasets"]["SUIM"] = _validate_suim_on_gpu(ref_mdl, max(1, suim_epochs), device)
    else:
        summary["datasets"]["SUIM"] = {"status": "skipped_no_converged_ckpt"}

    # 4. No-reference human MOS psychometric dataset (UID2021)
    if ref_mdl is not None:
        summary["datasets"]["UID2021"] = _validate_uid2021_on_gpu(ref_mdl, width, device)
    else:
        summary["datasets"]["UID2021"] = {"status": "skipped_no_converged_ckpt"}

    # 5. Calibrated hydrographic RGB+Depth validation (SeaThru_RGBD)
    if ref_mdl is not None and Path("data/SeaThru_RGBD").is_dir():
        from run_joe_seathru_rgbd import SeaThruRGBDDataset, evaluate_rgbd_samples
        ds_rgbd = SeaThruRGBDDataset(Path("data/SeaThru_RGBD"))
        if len(ds_rgbd) > 0:
            res_rgbd = evaluate_rgbd_samples(ref_mdl, [ds_rgbd[i] for i in range(len(ds_rgbd))], device)
            summary["datasets"]["SeaThru_RGBD"] = {"status": "ok", **res_rgbd["summary"]}
        else:
            summary["datasets"]["SeaThru_RGBD"] = {"status": "skipped_no_valid_pairs"}
    else:
        summary["datasets"]["SeaThru_RGBD"] = {"status": "skipped_missing_data_SeaThru_RGBD"}

    save_dir.mkdir(parents=True, exist_ok=True)
    out_file = save_dir / "all5_datasets_validation.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path("results").mkdir(exist_ok=True)
    Path("results/all5_datasets_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[All-5 Validation Complete] Saved -> {out_file}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["EUVP_Dark", "UIEB"], default="UIEB")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--suim-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--lambda-task", type=float, default=0.08)
    parser.add_argument("--piv2-only", action="store_true", help="Train and evaluate only PI-ColorUNet v2")
    parser.add_argument("--save-dir", type=Path, default=Path("results/checkpoints_gpu"))
    parser.add_argument("--save-freq", type=int, default=10, help="Save intermediate checkpoint every N epochs (0 disables)")
    parser.add_argument("--resume", type=Path, default=None, help="Explicit checkpoint path to resume from (default: auto-detect latest epoch in --save-dir)")
    parser.add_argument("--no-auto-resume", action="store_true", help="Disable automatic resumption from existing periodic checkpoints")
    parser.add_argument("--validate-all5", action="store_true", help="Run cross-dataset validation across UIEB, EUVP_Dark, SUIM, UID2021, and SeaThru_RGBD")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only run --validate-all5 on saved checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"CUDA available: {torch.cuda.is_available()} | device count: {torch.cuda.device_count()}")
    if args.eval_only:
        validate_all_five_datasets(args.save_dir, args.width, args.suim_epochs, device)
        return
    root = Path("data") / args.dataset
    tr_p = discover_pairs(root / "train" / "inputs", root / "train" / "references")
    va_p = discover_pairs(root / "val" / "inputs", root / "val" / "references")
    task_loss_fn = SegFormerTaskFeedbackLoss(num_stages=3, weights=(0.5, 0.3, 0.2)) if args.lambda_task > 0 else None

    candidates = [
        (f"PI_ColorUNetV2_w{args.width}", PI_ColorUNetV2(width=args.width, use_spectral_physics=True, use_wavelet=True, use_residual_gate=True), True),
    ]
    if not args.piv2_only:
        candidates.extend([
            ("ResidualUNet_w48", ResidualUNet(width=48), False),
            ("PI_ColorUNet_w48", PI_ColorUNet(width=48), False),
            ("WaterGatedFusionNet_w32", WaterGatedFusionNet(width=32), False),
        ])

    for name, mdl, use_task in candidates:
        print(f"Training {name} ({count_parameters(mdl):,} params) on {args.dataset} for {args.epochs} epochs")
        ckpt = train_gpu_enhancer(
            mdl,
            name,
            args.dataset,
            tr_p,
            va_p,
            epochs=args.epochs,
            batch_size=args.batch_size,
            task_loss_fn=task_loss_fn if use_task else None,
            lambda_task=args.lambda_task if use_task else 0.0,
            save_dir=args.save_dir,
            save_freq=args.save_freq,
            resume_from=args.resume,
            auto_resume=not args.no_auto_resume,
        )
        best_sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
        mdl.load_state_dict(best_sd)
        if name.startswith("PI_ColorUNetV2"):
            ds_conv_path = args.save_dir / f"pi_colorunet_v2_256_converged_{args.dataset}.pth"
            conv_path = args.save_dir / "pi_colorunet_v2_256_converged.pth"
            payload = {"model": best_sd, "dataset": args.dataset, "epochs": args.epochs, "width": args.width}
            torch.save(payload, ds_conv_path)
            torch.save(payload, conv_path)
            print(f"Saved canonical converged weights -> {ds_conv_path} & {conv_path}")
        evaluate_gpu_test_with_ci(mdl, args.dataset, args.save_dir, name, device)
    if args.validate_all5:
        validate_all_five_datasets(args.save_dir, args.width, args.suim_epochs, device)


if __name__ == "__main__":
    main()
