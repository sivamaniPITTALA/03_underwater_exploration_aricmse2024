"""Upgrade C: Class-balanced DeepLabV3-MobileNetV3-Large 2x2 Factorial SUIM Benchmark."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large

from run_upgrade_b_sota_and_optics import (
    compute_optical_descriptors,
    make_funie_predictor,
    make_waternet_predictor,
)
from underwater_suite import (
    PI_ColorUNet,
    SUIM_CLASSES,
    enhance_clahe_lab,
    enhance_contrast_stretch,
    enhance_gray_world,
    enhance_raw_identity,
    make_torch_predictor,
    pil_to_float01,
    set_global_seed,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def discover_suim_pairs(folder: Path) -> List[Tuple[Path, Path]]:
    imgs = {p.stem: p for p in (folder / "images").iterdir() if p.is_file()}
    masks = {p.stem: p for p in (folder / "masks").iterdir() if p.is_file()}
    assert set(imgs) == set(masks)
    return [(imgs[k], masks[k]) for k in sorted(imgs)]


def compute_class_weights(pairs: List[Tuple[Path, Path]], num_classes: int = 8) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for _, mask_path in pairs:
        with Image.open(mask_path) as mk:
            arr = np.asarray(mk, dtype=np.int64)
        counts += np.bincount(arr.ravel(), minlength=num_classes)
    freqs = counts / counts.sum()
    weights = 1.0 / np.log(1.04 + freqs)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 8) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * one_hot).sum(dim=dims)
    denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
    present = one_hot.sum(dim=dims) > 0
    dice = (2.0 * inter + 1e-5) / (denom + 1e-5)
    return 1.0 - dice[present].mean()


class CachedSUIMDataset(Dataset):
    """Stores pre-processed RGB tensors and masks for fast multi-epoch CPU training."""

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        preprocessor: Callable[[Image.Image], Image.Image] | None = None,
        size: Tuple[int, int] = (256, 192),
    ):
        self.images: List[torch.Tensor] = []
        self.masks: List[torch.Tensor] = []
        for img_path, mask_path in pairs:
            with Image.open(img_path) as im, Image.open(mask_path) as mk:
                im_r = im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
                if preprocessor is not None:
                    im_r = preprocessor(im_r).convert("RGB")
                mk_r = mk.resize(size, Image.Resampling.NEAREST)
                arr = pil_to_float01(im_r)
                t_im = (torch.from_numpy(arr.copy()).permute(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD
                t_mk = torch.from_numpy(np.asarray(mk_r, dtype=np.int64).copy())
            self.images.append(t_im)
            self.masks.append(t_mk)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.masks[idx]


def build_deeplab(num_classes: int = 8) -> torch.nn.Module:
    m = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
    m.classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=1)
    m.aux_classifier = None
    return m


def compute_miou_from_cm(cm: np.ndarray) -> Tuple[float, Dict[str, float]]:
    ious = {}
    valid = []
    for c_idx, (sym, _) in enumerate(SUIM_CLASSES):
        tp = cm[c_idx, c_idx]
        denom = cm[c_idx, :].sum() + cm[:, c_idx].sum() - tp
        iou = float(tp / denom) if denom > 0 else float("nan")
        ious[sym] = iou
        if denom > 0:
            valid.append(iou)
    return float(np.mean(valid)), ious


def per_image_present_miou(pred: np.ndarray, target: np.ndarray, num_classes: int = 8) -> Tuple[float, float]:
    ious = []
    for c in range(num_classes):
        gt_c = target == c
        if gt_c.any():
            pr_c = pred == c
            union = np.logical_or(gt_c, pr_c).sum()
            if union > 0:
                ious.append(float(np.logical_and(gt_c, pr_c).sum() / union))
    return (float(np.mean(ious)) if ious else 0.0), float((pred == target).mean())


def train_deeplab(
    arm_name: str,
    train_ds: Dataset,
    val_ds: Dataset,
    class_weights: torch.Tensor,
    ckpt_path: Path,
    epochs: int = 8,
    batch_size: int = 8,
    seed: int = 17,
) -> dict:
    set_global_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=True, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_deeplab(num_classes=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_miou = -1.0
    best_epoch = -1
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss, tr_n = 0.0, 0
        for x, y in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)["out"]
            loss = 0.5 * F.cross_entropy(logits, y, weight=class_weights) + 0.5 * soft_dice_loss(logits, y, 8)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.detach()) * x.shape[0]
            tr_n += x.shape[0]
        scheduler.step()

        model.eval()
        cm = np.zeros((8, 8), dtype=np.int64)
        with torch.inference_mode():
            for x, y in va_loader:
                preds = model(x)["out"].argmax(dim=1).numpy()
                targs = y.numpy()
                cm += np.bincount(targs.ravel() * 8 + preds.ravel(), minlength=64).reshape(8, 8)
        val_miou, val_cls = compute_miou_from_cm(cm)
        ep_dt = time.perf_counter() - ep_t0
        history.append({"epoch": epoch, "train_loss": tr_loss / max(1, tr_n), "val_miou": val_miou, "seconds": ep_dt})
        if val_miou > best_val_miou:
            best_val_miou = val_miou
            best_epoch = epoch
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_miou": val_miou}, ckpt_path)
        print(f"  [{arm_name}] epoch {epoch:02d}/{epochs} | loss={tr_loss/max(1,tr_n):.4f} | val_mIoU={val_miou:.4f} | {ep_dt:.1f}s", flush=True)

    return {
        "arm": arm_name,
        "params": sum(p.numel() for p in model.parameters()),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_miou": best_val_miou,
        "train_seconds": time.perf_counter() - t0,
        "history": history,
    }


def eval_segmenter_on_test(
    seg_model: torch.nn.Module,
    arm_label: str,
    test_pairs: List[Tuple[Path, Path]],
    preprocessor: Callable[[Image.Image], Image.Image] | None,
    prep_label: str,
    raw_optics: Dict[str, Dict[str, float]],
) -> Tuple[dict, List[dict]]:
    seg_model.eval()
    cm = np.zeros((8, 8), dtype=np.int64)
    per_img_rows = []
    for img_path, mask_path in test_pairs:
        with Image.open(img_path) as im, Image.open(mask_path) as mk:
            im_r = im.convert("RGB").resize((256, 192), Image.Resampling.BILINEAR)
            if preprocessor is not None:
                im_r = preprocessor(im_r).convert("RGB")
            mk_r = mk.resize((256, 192), Image.Resampling.NEAREST)
            arr = pil_to_float01(im_r)
            x_t = ((torch.from_numpy(arr.copy()).permute(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0)
            with torch.inference_mode():
                pred = seg_model(x_t)["out"].argmax(dim=1)[0].numpy()
            targ = np.asarray(mk_r, dtype=np.int64)
            cm += np.bincount(targ.ravel() * 8 + pred.ravel(), minlength=64).reshape(8, 8)
            im_miou, pix_acc = per_image_present_miou(pred, targ, 8)
            per_img_rows.append(
                {
                    "arm": arm_label,
                    "preprocessor": prep_label,
                    "image": img_path.name,
                    "present_miou": im_miou,
                    "pixel_accuracy": pix_acc,
                    **raw_optics[img_path.name],
                }
            )
    macro_miou, cls_ious = compute_miou_from_cm(cm)
    pix_acc_global = float(np.trace(cm) / cm.sum())
    return {
        "arm": arm_label,
        "preprocessor": prep_label,
        "global_macro_miou": macro_miou,
        "global_pixel_accuracy": pix_acc_global,
        "per_class_iou": cls_ious,
    }, per_img_rows


def main() -> None:
    set_global_seed(17)
    suim_root = Path("data/SUIM")
    all_tv = discover_suim_pairs(suim_root / "train_val")
    test_pairs = discover_suim_pairs(suim_root / "TEST")

    rng = random.Random(17)
    idxs = list(range(len(all_tv)))
    rng.shuffle(idxs)
    val_pairs = [all_tv[i] for i in idxs[:150]]
    train_pairs = [all_tv[i] for i in idxs[150:]]

    class_weights = compute_class_weights(train_pairs, 8)
    print("SUIM ENet class weights:", [round(float(w), 3) for w in class_weights])

    wn_fn, _ = make_waternet_predictor()
    fg_fn, _ = make_funie_predictor()

    pi_uieb = PI_ColorUNet(24)
    pi_uieb.load_state_dict(torch.load("results/checkpoints/UIEB_PI_ColorUNet_MultiLoss_best.pt", map_location="cpu", weights_only=True)["model_state_dict"])
    pi_dark = PI_ColorUNet(24)
    pi_dark.load_state_dict(torch.load("results/checkpoints/EUVP_Dark_PI_ColorUNet_MultiLoss_best.pt", map_location="cpu", weights_only=True)["model_state_dict"])

    preprocessors: Dict[str, Callable[[Image.Image], Image.Image]] = {
        "raw_identity": enhance_raw_identity,
        "contrast_stretch": enhance_contrast_stretch,
        "gray_world": enhance_gray_world,
        "clahe_lab": enhance_clahe_lab,
        "WaterNet_pretrained": wn_fn,
        "FUnIE_GAN_pretrained": fg_fn,
        "PI_ColorUNet_UIEB": make_torch_predictor(pi_uieb),
        "PI_ColorUNet_EUVP_Dark": make_torch_predictor(pi_dark),
    }

    # Precompute raw optical descriptors for SUIM TEST
    raw_optics = {}
    for img_path, _ in test_pairs:
        with Image.open(img_path) as im:
            raw_optics[img_path.name] = compute_optical_descriptors(pil_to_float01(im))

    train_logs = []
    all_summaries = []
    all_per_image = []

    # 2x2 Protocol: Arm 1 (Raw Train), Arm 2a (WaterNet-Enhanced Train), Arm 2b (FUnIE-GAN-Enhanced Train)
    arms = [
        ("Arm1_RawTrain", None),
        ("Arm2a_WaterNetTrain", wn_fn),
        ("Arm2b_FUnIETrain", fg_fn),
    ]

    for arm_name, train_prep in arms:
        ckpt_path = Path("results/checkpoints") / f"DeepLabV3_{arm_name}_best.pt"
        log_path = Path("results/checkpoints") / f"DeepLabV3_{arm_name}_log.json"
        if ckpt_path.is_file() and log_path.is_file():
            log = json.loads(log_path.read_text(encoding="utf-8"))
            print(f"[{arm_name}] loaded cached checkpoint (best_val_mIoU={log['best_val_miou']:.4f})")
        else:
            print(f"Caching dataset for {arm_name}...", flush=True)
            t_cache = time.perf_counter()
            tr_ds = CachedSUIMDataset(train_pairs, preprocessor=train_prep)
            va_ds = CachedSUIMDataset(val_pairs, preprocessor=train_prep)
            print(f"  Cached in {time.perf_counter() - t_cache:.1f}s", flush=True)
            log = train_deeplab(arm_name, tr_ds, va_ds, class_weights, ckpt_path, epochs=8, batch_size=8, seed=17)
            log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        train_logs.append(log)

        seg_model = build_deeplab(8)
        seg_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True)["model_state_dict"])

        if arm_name == "Arm1_RawTrain":
            for prep_name, prep_fn in preprocessors.items():
                summ, rows = eval_segmenter_on_test(seg_model, arm_name, test_pairs, prep_fn, prep_name, raw_optics)
                all_summaries.append(summ)
                all_per_image.extend(rows)
                print(f"  [{arm_name} -> {prep_name:24s}] macro_mIoU={summ['global_macro_miou']:.4f} | pixAcc={summ['global_pixel_accuracy']:.4f}", flush=True)
        elif arm_name == "Arm2a_WaterNetTrain":
            summ, rows = eval_segmenter_on_test(seg_model, arm_name, test_pairs, wn_fn, "WaterNet_pretrained", raw_optics)
            all_summaries.append(summ)
            all_per_image.extend(rows)
            print(f"  [{arm_name} -> WaterNet_pretrained     ] macro_mIoU={summ['global_macro_miou']:.4f} | pixAcc={summ['global_pixel_accuracy']:.4f}", flush=True)
        elif arm_name == "Arm2b_FUnIETrain":
            summ, rows = eval_segmenter_on_test(seg_model, arm_name, test_pairs, fg_fn, "FUnIE_GAN_pretrained", raw_optics)
            all_summaries.append(summ)
            all_per_image.extend(rows)
            print(f"  [{arm_name} -> FUnIE_GAN_pretrained    ] macro_mIoU={summ['global_macro_miou']:.4f} | pixAcc={summ['global_pixel_accuracy']:.4f}", flush=True)

    df_img = pd.DataFrame(all_per_image)
    df_img.to_csv("results/suim_deeplab_2x2_per_image.csv", index=False)

    # Wilcoxon tests & optical correlations vs Arm1_RawTrain -> raw_identity
    base = df_img[(df_img["arm"] == "Arm1_RawTrain") & (df_img["preprocessor"] == "raw_identity")].sort_values("image")
    deltas = {}
    for (arm_l, prep_l), sub in df_img.groupby(["arm", "preprocessor"]):
        if arm_l == "Arm1_RawTrain" and prep_l == "raw_identity":
            continue
        sub_s = sub.sort_values("image")
        d = sub_s["present_miou"].values - base["present_miou"].values
        _, p_val = wilcoxon(sub_s["present_miou"].values, base["present_miou"].values)
        opt_corrs = {
            f: float(spearmanr(sub_s[f].values, d).statistic)
            for f in ["mean_luminance", "red_deficit", "rms_contrast", "log_laplacian"]
        }
        deltas[f"{arm_l}__{prep_l}"] = {
            "mean_delta_present_miou": float(d.mean()),
            "improved": int((d > 0).sum()),
            "degraded": int((d < 0).sum()),
            "wilcoxon_p_vs_raw": float(p_val),
            "optical_spearman_vs_delta_miou": opt_corrs,
        }

    out = {"train_logs": train_logs, "results": all_summaries, "deltas_vs_raw": deltas}
    Path("results/suim_deeplab_2x2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved results/suim_deeplab_2x2_per_image.csv and results/suim_deeplab_2x2_summary.json")


if __name__ == "__main__":
    main()
