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

    ckpt_path = Path("results/checkpoints_gpu") / f"{dataset}_{name}_200ep_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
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
        if epoch % 10 == 0 or epoch == epochs:
            print(f"[{dataset}:{name}] epoch {epoch:03d}/{epochs} | val={val_avg:.5f} | best={best_val:.5f}")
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["EUVP_Dark", "UIEB"], default="EUVP_Dark")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--suim-epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lambda-task", type=float, default=0.15)
    args = parser.parse_args()

    print(f"CUDA available: {torch.cuda.is_available()} | device count: {torch.cuda.device_count()}")
    root = Path("data") / args.dataset
    tr_p = discover_pairs(root / "train" / "inputs", root / "train" / "references")
    va_p = discover_pairs(root / "val" / "inputs", root / "val" / "references")
    task_loss_fn = SegFormerTaskFeedbackLoss(num_stages=3, weights=(0.5, 0.3, 0.2)) if args.lambda_task > 0 else None
    for name, mdl, use_task in [
        ("ResidualUNet_w48", ResidualUNet(width=48), False),
        ("PI_ColorUNet_w48", PI_ColorUNet(width=48), False),
        ("PI_ColorUNetV2_Full", PI_ColorUNetV2(width=48, use_spectral_physics=True, use_wavelet=True, use_residual_gate=True), True),
        ("WaterGatedFusionNet_w32", WaterGatedFusionNet(width=32), False),
    ]:
        print(f"Training {name} ({count_parameters(mdl):,} params) on {args.dataset} for {args.epochs} epochs")
        train_gpu_enhancer(
            mdl,
            name,
            args.dataset,
            tr_p,
            va_p,
            epochs=args.epochs,
            batch_size=args.batch_size,
            task_loss_fn=task_loss_fn if use_task else None,
            lambda_task=args.lambda_task if use_task else 0.0,
        )


if __name__ == "__main__":
    main()
