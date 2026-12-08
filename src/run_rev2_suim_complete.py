"""Reviewer #2 Overhaul Steps 5-6: Complete 2x2 SUIM Matrix (DeepLabV3-MobileNetV3 + SegFormer-B0 ViT)
with Pre-Cached 192x256 Enhancement Domains, Matched-Resolution + Native Eval, and Boundary IoU (Cheng et al. CVPR 2021)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)
from transformers import SegformerForSemanticSegmentation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "external_funie"))

from funiegan import GeneratorFunieGAN
from underwater_suite import (
    SUIM_CLASSES,
    enhance_clahe_lab,
    enhance_contrast_stretch,
    enhance_gray_world,
    enhance_raw_identity,
    float01_to_pil,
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
    probs = torch.softmax(logits, dim=1)
    losses = []
    for c in range(num_classes):
        gt_c = target == c
        if gt_c.any():
            p_c = probs[:, c]
            g_c = gt_c.float()
            inter = (p_c * g_c).sum()
            union = p_c.sum() + g_c.sum()
            losses.append(1.0 - (2.0 * inter + eps) / (union + eps))
    return torch.stack(losses).mean()


def build_deeplab_suim(num_classes: int = 8) -> nn.Module:
    model = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    model.aux_classifier = None
    return model


def build_segformer_b0_suim(num_classes: int = 8) -> nn.Module:
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b0",
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    return model


def forward_logits(model: nn.Module, arch: str, x: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
    if arch == "deeplab":
        logits = model(x)["out"]
    elif arch == "segformer":
        logits = model(pixel_values=x).logits
    else:
        raise ValueError(arch)
    if logits.shape[-2:] != out_hw:
        logits = F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
    return logits


class SUIMDataset(Dataset):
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
            im_r = im.convert("RGB").resize(self.size, Image.Resampling.BILINEAR) if im.size != self.size else im.convert("RGB")
            mk_r = mk.resize(self.size, Image.Resampling.NEAREST) if mk.size != self.size else mk
            x = np.asarray(im_r, dtype=np.float32) / 255.0
            y = np.asarray(mk_r, dtype=np.int64)
        xt = torch.from_numpy(x.copy()).permute(2, 0, 1)
        xt = (xt - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        return xt, torch.from_numpy(y.copy())


def make_waternet_fn() -> Callable[[Image.Image], Image.Image]:
    preprocess, postprocess, wn = torch.hub.load("tnwei/waternet", "waternet", pretrained=True, trust_repo=True)
    wn.eval()

    def _safe_preprocess(arr_u8: np.ndarray):
        try:
            return preprocess(arr_u8)
        except ValueError:
            arr_safe = arr_u8.copy()
            arr_safe[..., 0] = np.maximum(arr_safe[..., 0], np.maximum(2, arr_safe.max(axis=-1) // 20))
            return preprocess(arr_safe)

    def _pred(image: Image.Image) -> Image.Image:
        arr_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        rgb_t, wb_t, he_t, gc_t = _safe_preprocess(arr_u8)
        with torch.inference_mode():
            out_t = wn(rgb_t, wb_t, he_t, gc_t)
        return Image.fromarray(postprocess(out_t)[0], mode="RGB")

    return _pred


def make_funie_fn() -> Callable[[Image.Image], Image.Image]:
    gen = GeneratorFunieGAN()
    gen.load_state_dict(torch.load(ROOT / "src/external_funie/funie_generator.pth", map_location="cpu", weights_only=True))
    gen.eval()

    def _pred(image: Image.Image) -> Image.Image:
        arr01 = pil_to_float01(image)
        t = torch.from_numpy(arr01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        h, w = t.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        tp = F.pad(t, (0, pw, 0, ph), mode="replicate") if (ph or pw) else t
        with torch.inference_mode():
            out = gen(tp)[..., :h, :w]
        return float01_to_pil(torch.clamp((out[0] + 1.0) * 0.5, 0.0, 1.0).permute(1, 2, 0).cpu().numpy())

    return _pred


def make_ust_fn() -> Callable[[Image.Image], Image.Image]:
    ust_dir = str(ROOT / "src/external_ust")
    if ust_dir not in sys.path:
        sys.path.insert(0, ust_dir)
    from net.Ushape_Trans import Generator as USTGen

    ust = USTGen()
    ust.load_state_dict(torch.load(ROOT / "src/external_ust/weights/saved_models/G/generator_795.pth", map_location="cpu", weights_only=True))
    ust.eval()

    def _pred(image: Image.Image) -> Image.Image:
        ow, oh = image.size
        t = torch.from_numpy(pil_to_float01(image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            out = torch.clamp(ust(t)[3][0], 0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        pil_out = float01_to_pil(out)
        if (ow, oh) != (256, 256):
            pil_out = pil_out.resize((ow, oh), Image.Resampling.BILINEAR)
        return pil_out

    return _pred


def cache_suim_domain(pairs: List[Tuple[Path, Path]], out_dir: Path, pred_fn: Callable[[Image.Image], Image.Image], label: str, size: Tuple[int, int] = (256, 192)) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(img_p, out_dir / f"{img_p.stem}.png") for img_p, _ in pairs if not (out_dir / f"{img_p.stem}.png").is_file()]
    if not todo:
        print(f"  [cache:{label}] Already cached ({len(pairs)} imgs)")
        return
    t0 = time.perf_counter()
    print(f"  [cache:{label}] Enhancing {len(todo)} images at {size} -> {out_dir} ...", flush=True)
    for i, (src_p, dst_p) in enumerate(todo):
        with Image.open(src_p) as im:
            im_r = im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        out_im = pred_fn(im_r)
        out_im.save(dst_p, format="PNG", compress_level=1)
        if (i + 1) % 300 == 0 or (i + 1) == len(todo):
            print(f"    {i+1}/{len(todo)} ({time.perf_counter()-t0:.1f}s)", flush=True)


def compute_boundary_cm_and_miou(pred: np.ndarray, gt: np.ndarray, num_classes: int = 8, ratio: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    """Compute standard mask intersection/union and Cheng et al. (CVPR 2021) Boundary IoU inter/union per class."""
    h, w = gt.shape
    d = max(1, int(round(ratio * math.sqrt(h * h + w * w))))
    struct = np.ones((3, 3), dtype=bool)
    b_inter = np.zeros(num_classes, dtype=np.float64)
    b_union = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        g_mask = gt == c
        p_mask = pred == c
        if not g_mask.any() and not p_mask.any():
            continue
        g_er = binary_erosion(g_mask, structure=struct, iterations=d, border_value=0)
        p_er = binary_erosion(p_mask, structure=struct, iterations=d, border_value=0)
        g_b = g_mask & (~g_er)
        p_b = p_mask & (~p_er)
        # Boundary region around GT/Pred contours
        g_b_dil = binary_dilation(g_b, structure=struct, iterations=1)
        p_b_dil = binary_dilation(p_b, structure=struct, iterations=1)
        inter = np.logical_and(g_b_dil, p_b_dil).sum()
        union = np.logical_or(g_b_dil, p_b_dil).sum()
        b_inter[c] += inter
        b_union[c] += union
    return b_inter, b_union


def train_suim_model(
    arch: str,
    domain_name: str,
    img_dir: Path | None,
    train_pairs: List[Tuple[Path, Path]],
    val_pairs: List[Tuple[Path, Path]],
    class_weights: torch.Tensor,
    epochs: int,
    lr: float,
) -> Path:
    ckpt_path = ROOT / f"results/checkpoints/{arch}_{domain_name}_best.pt"
    log_path = ROOT / f"results/checkpoints/{arch}_{domain_name}_log.json"
    if ckpt_path.is_file() and log_path.is_file():
        print(f"  [train] Reusing existing {ckpt_path.name}")
        return ckpt_path

    set_global_seed(17)
    train_ds = SUIMDataset(train_pairs, img_override_dir=img_dir, size=(256, 192))
    val_ds = SUIMDataset(val_pairs, img_override_dir=img_dir, size=(256, 192))
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

    model = build_deeplab_suim(8) if arch == "deeplab" else build_segformer_b0_suim(8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train_loader) // 2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-6)
    ce_fn = nn.CrossEntropyLoss(weight=class_weights)

    best_miou = -1.0
    best_ep = -1
    hist = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        if arch == "deeplab":
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, (x, y) in enumerate(train_loader, start=1):
            logits = forward_logits(model, arch, x, out_hw=(192, 256))
            loss = (0.5 * ce_fn(logits, y) + 0.5 * soft_dice_loss(logits, y)) / 2.0
            loss.backward()
            run_loss += float(loss.item()) * 2.0
            if step % 2 == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Validation mIoU @ 192x256
        model.eval()
        cm = np.zeros((8, 8), dtype=np.int64)
        with torch.inference_mode():
            for x, y in val_loader:
                pred = forward_logits(model, arch, x, out_hw=(192, 256)).argmax(dim=1).numpy()
                gt = y.numpy()
                valid = (gt >= 0) & (gt < 8)
                cm += np.bincount(8 * gt[valid] + pred[valid], minlength=64).reshape(8, 8)
        ious = [cm[c, c] / max(1, cm[c, :].sum() + cm[:, c].sum() - cm[c, c]) for c in range(8) if (cm[c, :].sum() + cm[:, c].sum() - cm[c, c]) > 0]
        val_miou = float(np.mean(ious))
        hist.append({"epoch": ep, "train_loss": run_loss / max(len(train_loader), 1), "val_miou": val_miou})
        print(f"  [{arch}:{domain_name}] ep {ep}/{epochs} loss={hist[-1]['train_loss']:.4f} val_mIoU={val_miou:.4f} ({time.perf_counter()-t0_ep if 't0_ep' in locals() else time.perf_counter()-t_start:.1f}s elapsed)", flush=True)
        if val_miou > best_miou:
            best_miou = val_miou
            best_ep = ep
            torch.save(model.state_dict(), ckpt_path)

    log_path.write_text(
        json.dumps({"arch": arch, "domain": domain_name, "best_ep": best_ep, "best_val_miou": best_miou, "history": hist}, indent=2),
        encoding="utf-8",
    )
    del model
    gc.collect()
    return ckpt_path


def evaluate_suim_condition(
    model: nn.Module,
    arch: str,
    ckpt_path: Path,
    test_pairs: List[Tuple[Path, Path]],
    enh_fn: Callable[[Image.Image], Image.Image],
    train_domain: str,
    test_domain: str,
    eval_resolution: str = "matched_192x256",
) -> Tuple[dict, pd.DataFrame]:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd)
    model.eval()
    cm = np.zeros((8, 8), dtype=np.int64)
    b_inter_tot = np.zeros(8, dtype=np.float64)
    b_union_tot = np.zeros(8, dtype=np.float64)
    per_img_rows = []

    for img_p, mask_p in test_pairs:
        with Image.open(img_p) as im, Image.open(mask_p) as mk:
            if eval_resolution == "matched_192x256":
                im_use = im.convert("RGB").resize((256, 192), Image.Resampling.BILINEAR)
                gt = np.asarray(mk.resize((256, 192), Image.Resampling.NEAREST), dtype=np.int64)
                out_hw = (192, 256)
            else:
                im_use = im.convert("RGB")
                gt = np.asarray(mk, dtype=np.int64)
                out_hw = gt.shape
            enh_im = enh_fn(im_use)
            in_r = enh_im.resize((256, 192), Image.Resampling.BILINEAR) if enh_im.size != (256, 192) else enh_im
            x = np.asarray(in_r, dtype=np.float32) / 255.0

        xt = (torch.from_numpy(x.copy()).permute(2, 0, 1).unsqueeze(0) - IMAGENET_MEAN) / IMAGENET_STD
        with torch.inference_mode():
            pred = forward_logits(model, arch, xt, out_hw=out_hw).argmax(dim=1)[0].numpy()

        cm_i = np.bincount(8 * gt.ravel() + pred.ravel(), minlength=64).reshape(8, 8)
        cm += cm_i
        bi, bu = compute_boundary_cm_and_miou(pred, gt, 8, ratio=0.02)
        b_inter_tot += bi
        b_union_tot += bu

        present_ious = []
        for c in range(8):
            if gt_present := (gt == c).any():
                tp = cm_i[c, c]
                den = cm_i[c, :].sum() + cm_i[:, c].sum() - tp
                if den > 0:
                    present_ious.append(tp / den)
        per_img_rows.append(
            {
                "arch": arch,
                "eval_resolution": eval_resolution,
                "train_domain": train_domain,
                "test_domain": test_domain,
                "image": img_p.name,
                "present_miou": float(np.mean(present_ious)),
                "ro_bnd_iou": float(bi[4] / bu[4]) if bu[4] > 0 else float("nan"),
            }
        )

    per_class = {}
    bnd_class = {}
    valid_cls = []
    valid_bnd = []
    for c_idx, (sym, _) in enumerate(SUIM_CLASSES):
        den = cm[c_idx, :].sum() + cm[:, c_idx].sum() - cm[c_idx, c_idx]
        iou = float(cm[c_idx, c_idx] / den) if den > 0 else float("nan")
        per_class[sym] = iou
        if den > 0:
            valid_cls.append(iou)
        biou = float(b_inter_tot[c_idx] / b_union_tot[c_idx]) if b_union_tot[c_idx] > 0 else float("nan")
        bnd_class[sym] = biou
        if b_union_tot[c_idx] > 0:
            valid_bnd.append(biou)

    summary = {
        "arch": arch,
        "eval_resolution": eval_resolution,
        "train_domain": train_domain,
        "test_domain": test_domain,
        "macro_miou": float(np.mean(valid_cls)),
        "boundary_miou": float(np.mean(valid_bnd)),
        "pix_acc": float(np.trace(cm) / cm.sum()),
        "per_class_iou": per_class,
        "per_class_boundary_iou": bnd_class,
    }
    return summary, pd.DataFrame(per_img_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segformer-epochs", type=int, default=4)
    parser.add_argument("--deeplab-epochs", type=int, default=4)
    args = parser.parse_args()

    set_global_seed(17)
    torch.set_num_threads(10)

    train_val = discover_suim_pairs(ROOT / "data/SUIM/train_val")
    rng = np.random.default_rng(17)
    idx = np.arange(len(train_val))
    rng.shuffle(idx)
    val_pairs = [train_val[i] for i in sorted(idx[:150])]
    train_pairs = [train_val[i] for i in sorted(idx[150:])]
    test_pairs = discover_suim_pairs(ROOT / "data/SUIM/TEST")
    class_weights = compute_class_weights(train_pairs, 8)
    print(f"SUIM splits: train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}")

    wn_fn = make_waternet_fn()
    funie_fn = make_funie_fn()
    ust_fn = make_ust_fn()

    enh_fns = {
        "raw_identity": enhance_raw_identity,
        "contrast_stretch": enhance_contrast_stretch,
        "gray_world": enhance_gray_world,
        "clahe_lab": enhance_clahe_lab,
        "FUnIEGAN": funie_fn,
        "WaterNet": wn_fn,
        "UShapeTransformer": ust_fn,
    }

    # 1. Cache 192x256 enhanced train/val images cleanly for matched retraining domains
    cache_root = ROOT / "data/SUIM/cached_192x256"
    domains_to_train = {
        "Raw": None,
        "ContrastStretch": cache_root / "contrast_stretch",
        "FUnIEGAN": cache_root / "funiegan",
        "WaterNet": cache_root / "waternet",
    }
    cache_suim_domain(train_val, cache_root / "contrast_stretch", enhance_contrast_stretch, "contrast_stretch")
    cache_suim_domain(train_val, cache_root / "funiegan", funie_fn, "funiegan")
    cache_suim_domain(train_val, cache_root / "waternet", wn_fn, "waternet")

    # 2. Reuse existing DeepLabV3_Raw/ContrastStretch/FUnIEGAN checkpoints + train WaterNet DeepLabV3
    dl_ckpts = {
        "Raw": ROOT / "results/checkpoints/DeepLabV3_Raw_best.pt",
        "ContrastStretch": ROOT / "results/checkpoints/DeepLabV3_ContrastStretch_best.pt",
        "FUnIEGAN": ROOT / "results/checkpoints/DeepLabV3_FUnIEGAN_best.pt",
    }
    dl_ckpts["WaterNet"] = train_suim_model("deeplab", "WaterNet", cache_root / "waternet", train_pairs, val_pairs, class_weights, args.deeplab_epochs, 3e-4)

    # 3. Train SegFormer-B0 (ViT) across all 4 domains
    sf_ckpts = {}
    for dom_name, dom_dir in domains_to_train.items():
        sf_ckpts[dom_name] = train_suim_model("segformer", dom_name, dom_dir, train_pairs, val_pairs, class_weights, args.segformer_epochs, 2e-4)

    # 4. Evaluate complete 2x2 factorial matrix (Zero-Shot + Adapted) for BOTH DeepLabV3 and SegFormer-B0
    out_summary = {}
    per_img_all = []

    dl_model = build_deeplab_suim(8)
    sf_model = build_segformer_b0_suim(8)

    configs = [
        # (arch, model_obj, ckpt_map, eval_res)
        ("deeplab", dl_model, dl_ckpts, "matched_192x256"),
        ("deeplab", dl_model, dl_ckpts, "native"),
        ("segformer", sf_model, sf_ckpts, "matched_192x256"),
        ("segformer", sf_model, sf_ckpts, "native"),
    ]
    summary_json_path = ROOT / "results/suim_rev2_complete_summary.json"
    per_img_path = ROOT / "results/suim_rev2_per_image.csv"

    for arch, mod, ckpts, eval_res in configs:
        # Zero-shot across all 7 test domains
        for t_dom, e_fn in enh_fns.items():
            key = f"{arch}_{eval_res}__Raw_to_{t_dom}"
            print(f"[EVAL] {key}", flush=True)
            s, df_i = evaluate_suim_condition(mod, arch, ckpts["Raw"], test_pairs, e_fn, "Raw", t_dom, eval_res)
            out_summary[key] = s
            per_img_all.append(df_i)
        # Domain-matched adapted models
        for a_dom, t_dom in [("ContrastStretch", "contrast_stretch"), ("FUnIEGAN", "FUnIEGAN"), ("WaterNet", "WaterNet")]:
            key = f"{arch}_{eval_res}__{a_dom}_to_{a_dom}"
            print(f"[EVAL] {key}", flush=True)
            s, df_i = evaluate_suim_condition(mod, arch, ckpts[a_dom], test_pairs, enh_fns[t_dom], a_dom, t_dom, eval_res)
            out_summary[key] = s
            per_img_all.append(df_i)
        summary_json_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
        pd.concat(per_img_all, ignore_index=True).to_csv(per_img_path, index=False)

    summary_json_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    pd.concat(per_img_all, ignore_index=True).to_csv(per_img_path, index=False)
    print("\n=== REV2 COMPLETE SUIM 2x2 SUMMARY ===")
    rows_print = []
    for k, v in out_summary.items():
        rows_print.append({"condition": k, "mIoU": round(v["macro_miou"], 4), "Bnd_mIoU": round(v["boundary_miou"], 4), "RO": round(v["per_class_iou"]["RO"], 4), "RO_bnd": round(v["per_class_boundary_iou"]["RO"], 4), "WR": round(v["per_class_iou"]["WR"], 4)})
    print(pd.DataFrame(rows_print).to_string(index=False))


if __name__ == "__main__":
    main()
