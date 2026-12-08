"""Step 4: Class-balanced DeepLabV3-MobileNetV3-Large 2x2 factorial benchmark on SUIM."""

from __future__ import annotations

import argparse
import gc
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "external_funie"))

from funiegan import GeneratorFunieGAN
from underwater_suite import (
    PI_ColorUNet,
    SUIM_CLASSES,
    enhance_clahe_lab,
    enhance_contrast_stretch,
    enhance_gray_world,
    enhance_raw_identity,
    float01_to_pil,
    make_torch_predictor,
    pil_to_float01,
    set_global_seed,
)


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def discover_suim_pairs(folder: Path) -> List[Tuple[Path, Path]]:
    imgs = {p.stem: p for p in (folder / "images").iterdir() if p.is_file()}
    masks = {p.stem: p for p in (folder / "masks").iterdir() if p.is_file()}
    assert set(imgs) == set(masks)
    return [(imgs[k], masks[k]) for k in sorted(imgs)]


def build_deeplab_suim(num_classes: int = 8) -> nn.Module:
    model = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    model.aux_classifier = None
    return model


def compute_class_weights(train_pairs: List[Tuple[Path, Path]], num_classes: int = 8) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for _, mask_path in train_pairs:
        arr = np.asarray(Image.open(mask_path), dtype=np.int64)
        counts += np.bincount(arr.ravel(), minlength=num_classes)
    freqs = counts / counts.sum()
    inv_sqrt = 1.0 / np.sqrt(np.maximum(freqs, 1e-6))
    weights = inv_sqrt / inv_sqrt.mean()
    return torch.tensor(weights, dtype=torch.float32)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int = 8, eps: float = 1e-5) -> torch.Tensor:
    """Memory-lean multi-class soft Dice loss without int64 one_hot expansion."""
    probs = torch.softmax(logits, dim=1)
    losses = []
    for c in range(num_classes):
        gt_c = (target == c)
        if gt_c.any():
            p_c = probs[:, c]
            g_c = gt_c.float()
            inter = (p_c * g_c).sum()
            union = p_c.sum() + g_c.sum()
            losses.append(1.0 - (2.0 * inter + eps) / (union + eps))
    return torch.stack(losses).mean()


class SUIMPreprocessedDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], img_override_dir: Path | None = None, size: Tuple[int, int] = (256, 192)):
        self.pairs = list(pairs)
        self.img_override_dir = img_override_dir
        self.size = size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]
        src_img = (self.img_override_dir / f"{img_path.stem}.png") if self.img_override_dir else img_path
        with Image.open(src_img) as im, Image.open(mask_path) as mk:
            im_r = im.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
            mk_r = mk.resize(self.size, Image.Resampling.NEAREST)
            x = np.asarray(im_r, dtype=np.float32) / 255.0
            y = np.asarray(mk_r, dtype=np.int64)
        xt = torch.from_numpy(x.copy()).permute(2, 0, 1)
        xt = (xt - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        return xt, torch.from_numpy(y.copy())


def compute_miou_from_cm(cm: np.ndarray) -> Tuple[float, Dict[str, float]]:
    ious = {}
    vals = []
    for c_idx, (sym, _) in enumerate(SUIM_CLASSES):
        tp = cm[c_idx, c_idx]
        denom = cm[c_idx, :].sum() + cm[:, c_idx].sum() - tp
        iou = float(tp / denom) if denom > 0 else float("nan")
        ious[sym] = iou
        if denom > 0:
            vals.append(iou)
    return float(np.mean(vals)), ious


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


def make_waternet_predictor() -> Callable[[Image.Image], Image.Image]:
    preprocess, postprocess, wn = torch.hub.load("tnwei/waternet", "waternet", pretrained=True, trust_repo=True)
    wn.eval()

    def _safe_preprocess(arr_u8: np.ndarray):
        try:
            return preprocess(arr_u8)
        except ValueError:
            # Guard SimplestColorBalance when red channel is near-zero (maxpix / R > 200)
            import cv2
            from waternet.data import gamma_correction, histeq
            r_s, g_s, b_s = [max(float(arr_u8[:, :, c].sum()), 1.0) for c in range(3)]
            maxpix = max(r_s, g_s, b_s)
            ratio = np.array([maxpix / r_s, maxpix / g_s, maxpix / b_s])
            sat = np.clip(0.005 * ratio, 0.0, 0.45)
            wb = np.zeros_like(arr_u8, dtype=np.float64)
            for c in range(3):
                ch = arr_u8[:, :, c].astype(np.float64).ravel()
                lo, hi = np.quantile(ch, [sat[c], 1.0 - sat[c]])
                ch = np.clip(ch, lo, hi)
                bot, top = float(ch.min()), float(ch.max())
                wb[:, :, c] = ((ch - bot) * 255.0 / max(top - bot, 1.0)).reshape(arr_u8.shape[:2])
            wb_u8 = np.clip(wb, 0, 255).astype(np.uint8)
            gc_u8 = gamma_correction(arr_u8)
            he_u8 = histeq(arr_u8)
            to_ten = lambda a: torch.from_numpy(a.copy()).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            return to_ten(arr_u8), to_ten(wb_u8), to_ten(he_u8), to_ten(gc_u8)

    def _predict(image: Image.Image) -> Image.Image:
        arr_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        rgb_ten, wb_ten, he_ten, gc_ten = _safe_preprocess(arr_u8)
        with torch.inference_mode():
            out_ten = wn(rgb_ten, wb_ten, he_ten, gc_ten)
        return Image.fromarray(postprocess(out_ten)[0], mode="RGB")

    return _predict


def make_funiegan_predictor() -> Callable[[Image.Image], Image.Image]:
    gen = GeneratorFunieGAN()
    gen.load_state_dict(torch.load("src/external_funie/funie_generator.pth", map_location="cpu", weights_only=True))
    gen.eval()

    def _predict(image: Image.Image) -> Image.Image:
        arr01 = pil_to_float01(image)
        t = torch.from_numpy(arr01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        h, w = t.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        tp = F.pad(t, (0, pw, 0, ph), mode="replicate") if (ph or pw) else t
        with torch.inference_mode():
            out = gen(tp)[..., :h, :w]
        out01 = torch.clamp((out[0] + 1.0) * 0.5, 0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        return float01_to_pil(out01)

    return _predict


def cache_preprocessed_images(
    pairs: List[Tuple[Path, Path]], fn: Callable[[Image.Image], Image.Image], out_dir: Path, size: Tuple[int, int] = (256, 192)
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("*.png")))
    if existing >= len(pairs):
        print(f"  Using {existing} cached images in {out_dir}")
        return
    for idx, (img_path, _) in enumerate(pairs):
        dst = out_dir / f"{img_path.stem}.png"
        if not dst.is_file():
            with Image.open(img_path) as im:
                im_r = im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
                fn(im_r).convert("RGB").save(dst)
        if (idx + 1) % 300 == 0 or (idx + 1) == len(pairs):
            print(f"  Cached {idx + 1}/{len(pairs)} in {out_dir}", flush=True)


def train_deeplab(
    run_name: str,
    train_pairs: List[Tuple[Path, Path]],
    val_pairs: List[Tuple[Path, Path]],
    class_weights: torch.Tensor,
    img_override_dir: Path | None,
    ckpt_path: Path,
    log_path: Path,
    epochs: int = 8,
    batch_size: int = 8,
    seed: int = 17,
) -> dict:
    if ckpt_path.is_file() and log_path.is_file():
        log = json.loads(log_path.read_text(encoding="utf-8"))
        print(f"[{run_name}] Loaded cached checkpoint (best_epoch={log['best_epoch']}, val_mIoU={log['best_val_miou']:.4f})")
        return log

    set_global_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        SUIMPreprocessedDataset(train_pairs, img_override_dir=img_override_dir),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        drop_last=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        SUIMPreprocessedDataset(val_pairs, img_override_dir=img_override_dir),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_deeplab_suim(8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_miou = -1.0
    best_epoch = -1
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
        tr_loss, tr_n = 0.0, 0
        grad_accum = 2
        optimizer.zero_grad(set_to_none=True)
        for step_idx, (x, y) in enumerate(train_loader, start=1):
            logits = model(x)["out"]
            loss = (0.5 * F.cross_entropy(logits, y, weight=class_weights) + 0.5 * soft_dice_loss(logits, y)) / grad_accum
            loss.backward()
            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            tr_loss += float(loss.detach()) * grad_accum * x.shape[0]
            tr_n += x.shape[0]
        scheduler.step()

        model.eval()
        cm = np.zeros((8, 8), dtype=np.int64)
        with torch.inference_mode():
            for x, y in val_loader:
                preds = model(x)["out"].argmax(dim=1).numpy()
                targs = y.numpy()
                cm += np.bincount(targs.ravel() * 8 + preds.ravel(), minlength=64).reshape(8, 8)
        val_miou, val_ious = compute_miou_from_cm(cm)
        ep_sec = time.perf_counter() - ep_t0
        history.append({"epoch": epoch, "train_loss": tr_loss / max(1, tr_n), "val_miou": val_miou, "seconds": ep_sec})
        if val_miou > best_miou:
            best_miou = val_miou
            best_epoch = epoch
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_miou": val_miou}, ckpt_path)
        print(
            f"  [{run_name}] epoch {epoch:02d}/{epochs} | loss={tr_loss/max(1,tr_n):.4f} | val_mIoU={val_miou:.4f} | {ep_sec:.1f}s",
            flush=True,
        )
        gc.collect()

    log = {
        "run_name": run_name,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_miou": best_miou,
        "train_seconds": time.perf_counter() - t0,
        "history": history,
    }
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    del model, optimizer, scheduler, train_loader, val_loader
    gc.collect()
    return log


def evaluate_segmenter(
    seg_model: nn.Module,
    seg_label: str,
    test_pairs: List[Tuple[Path, Path]],
    preprocessors: Dict[str, Callable[[Image.Image], Image.Image]],
) -> Tuple[dict, pd.DataFrame]:
    seg_model.eval()
    summary = {}
    rows = []
    for prep_name, fn in preprocessors.items():
        cm = np.zeros((8, 8), dtype=np.int64)
        for img_path, mask_path in test_pairs:
            with Image.open(img_path) as im, Image.open(mask_path) as mk:
                im_r = im.convert("RGB").resize((256, 192), Image.Resampling.BILINEAR)
                mk_r = mk.resize((256, 192), Image.Resampling.NEAREST)
                enh = fn(im_r).convert("RGB")
                x01 = pil_to_float01(enh)
                xt = torch.from_numpy(x01.copy()).permute(2, 0, 1).unsqueeze(0)
                xt = (xt - IMAGENET_MEAN) / IMAGENET_STD
                with torch.inference_mode():
                    pred = seg_model(xt)["out"].argmax(dim=1)[0].numpy()
                targ = np.asarray(mk_r, dtype=np.int64)
                cm += np.bincount(targ.ravel() * 8 + pred.ravel(), minlength=64).reshape(8, 8)
                im_miou, pix_acc = per_image_present_miou(pred, targ, 8)
                rows.append(
                    {
                        "segmenter": seg_label,
                        "preprocessor": prep_name,
                        "image": img_path.name,
                        "present_miou": im_miou,
                        "pixel_accuracy": pix_acc,
                    }
                )
        macro_miou, class_ious = compute_miou_from_cm(cm)
        pix_global = float(np.trace(cm) / cm.sum())
        summary[prep_name] = {
            "global_macro_miou": macro_miou,
            "global_pixel_accuracy": pix_global,
            "per_class_iou": class_ious,
        }
        print(f"  [{seg_label}] x [{prep_name:22s}] -> macro_mIoU={macro_miou:.4f} | pixAcc={pix_global:.4f}", flush=True)
    return summary, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--train-only", nargs="*", default=None, help="Optional subset of regimes to train before exiting")
    args = parser.parse_args()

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
    print("SUIM inverse-sqrt class weights:", [round(float(w), 3) for w in class_weights])

    ckpt_dir = Path("results/checkpoints")
    cache_dir = Path("data/_suim_cache")
    cache_preprocessed_images(all_tv, enhance_contrast_stretch, cache_dir / "contrast_stretch")
    if not (cache_dir / "FUnIEGAN_Pretrained").is_dir() or len(list((cache_dir / "FUnIEGAN_Pretrained").glob("*.png"))) < len(all_tv):
        fg_tmp = make_funiegan_predictor()
        cache_preprocessed_images(all_tv, fg_tmp, cache_dir / "FUnIEGAN_Pretrained")
        del fg_tmp
        gc.collect()

    # Train 3 DeepLabV3 models sequentially with batch_size=4 (low RAM footprint)
    regimes = [
        ("DeepLabV3_Raw", None),
        ("DeepLabV3_ContrastStretch", cache_dir / "contrast_stretch"),
        ("DeepLabV3_FUnIEGAN", cache_dir / "FUnIEGAN_Pretrained"),
    ]
    train_logs = {}
    for seg_label, override_dir in regimes:
        if args.train_only is not None and seg_label not in args.train_only:
            continue
        ckpt_p = ckpt_dir / f"{seg_label}_best.pt"
        log_p = ckpt_dir / f"{seg_label}_log.json"
        train_logs[seg_label] = train_deeplab(
            run_name=seg_label,
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            class_weights=class_weights,
            img_override_dir=override_dir,
            ckpt_path=ckpt_p,
            log_path=log_p,
            epochs=args.epochs,
            batch_size=4,
            seed=17,
        )
        gc.collect()
    if args.train_only is not None:
        print("Finished requested --train-only regimes:", args.train_only)
        return

    # Load preprocessors only during inference phase to keep training RAM minimal
    wn_fn = make_waternet_predictor()
    fg_fn = make_funiegan_predictor()
    pi_uieb = PI_ColorUNet(24)
    pi_uieb.load_state_dict(torch.load("results/checkpoints/UIEB_PI_ColorUNet_MultiLoss_best.pt", map_location="cpu", weights_only=True)["model_state_dict"])
    pi_dark = PI_ColorUNet(24)
    pi_dark.load_state_dict(torch.load("results/checkpoints/EUVP_Dark_PI_ColorUNet_MultiLoss_best.pt", map_location="cpu", weights_only=True)["model_state_dict"])

    all_preps = {
        "raw_identity": enhance_raw_identity,
        "contrast_stretch": enhance_contrast_stretch,
        "gray_world": enhance_gray_world,
        "clahe_lab": enhance_clahe_lab,
        "WaterNet_Pretrained": wn_fn,
        "FUnIEGAN_Pretrained": fg_fn,
        "PI_ColorUNet_UIEB": make_torch_predictor(pi_uieb),
        "PI_ColorUNet_EUVP_Dark": make_torch_predictor(pi_dark),
    }

    eval_summaries = {}
    all_rows = []
    for seg_label, _ in regimes:
        ckpt_p = ckpt_dir / f"{seg_label}_best.pt"
        mdl = build_deeplab_suim(8)
        mdl.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True)["model_state_dict"])
        if seg_label == "DeepLabV3_Raw":
            eval_preps = all_preps
        elif seg_label == "DeepLabV3_ContrastStretch":
            eval_preps = {"raw_identity": enhance_raw_identity, "contrast_stretch": enhance_contrast_stretch}
        else:
            eval_preps = {"raw_identity": enhance_raw_identity, "FUnIEGAN_Pretrained": fg_fn}
        s_dict, df_r = evaluate_segmenter(mdl, seg_label, test_pairs, eval_preps)
        eval_summaries[seg_label] = s_dict
        all_rows.append(df_r)
        del mdl
        gc.collect()

    df_all = pd.concat(all_rows, ignore_index=True)
    df_all.to_csv("results/suim_deeplab_2x2_per_image.csv", index=False)

    # Per-image delta & optical correlations for DeepLabV3_Raw
    raw_base = df_all[(df_all["segmenter"] == "DeepLabV3_Raw") & (df_all["preprocessor"] == "raw_identity")].sort_values("image")
    opt_suim = pd.read_csv("results/optical_descriptors_test.csv")
    opt_suim = opt_suim[opt_suim["dataset"] == "SUIM"]

    delta_stats = {}
    for prep_name in all_preps:
        if prep_name == "raw_identity":
            continue
        sub = df_all[(df_all["segmenter"] == "DeepLabV3_Raw") & (df_all["preprocessor"] == prep_name)].sort_values("image")
        deltas = sub["present_miou"].values - raw_base["present_miou"].values
        _, p_val = wilcoxon(sub["present_miou"].values, raw_base["present_miou"].values)
        merged = sub.assign(delta_miou=deltas).merge(opt_suim, on="image")
        opt_corrs = {
            f: {"spearman_rho": float(spearmanr(merged[f], merged["delta_miou"])[0]),
                "p": float(spearmanr(merged[f], merged["delta_miou"])[1])}
            for f in ["mean_luminance", "red_deficit", "rms_contrast", "dark_channel_proxy"]
        }
        delta_stats[prep_name] = {
            "mean_delta_present_miou": float(deltas.mean()),
            "improved": int((deltas > 0).sum()),
            "degraded": int((deltas < 0).sum()),
            "wilcoxon_p_vs_raw": float(p_val),
            "optical_correlations": opt_corrs,
        }

    out = {
        "backbone": "DeepLabV3-MobileNetV3-Large",
        "class_weights": [float(w) for w in class_weights],
        "training_logs": train_logs,
        "factorial_results": eval_summaries,
        "raw_backbone_per_image_deltas": delta_stats,
    }
    Path("results/suim_deeplab_2x2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved results/suim_deeplab_2x2_summary.json and results/suim_deeplab_2x2_per_image.csv")


if __name__ == "__main__":
    main()
