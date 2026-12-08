"""Stage D: Downstream SUIM semantic segmentation utility across enhancement methods."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from underwater_suite import (
    PI_ColorUNet,
    ResidualUNet,
    SUIMSegUNet,
    SUIM_CLASSES,
    WaterGatedFusionNet,
    count_parameters,
    enhance_clahe_lab,
    enhance_contrast_stretch,
    enhance_gray_world,
    enhance_raw_identity,
    make_torch_predictor,
    pil_to_float01,
    set_global_seed,
)


class SUIMDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], size: Tuple[int, int] = (256, 192)):
        self.pairs = list(pairs)
        self.size = size  # (width, height)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]
        with Image.open(img_path) as im, Image.open(mask_path) as mk:
            im_r = im.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
            mk_r = mk.resize(self.size, Image.Resampling.NEAREST)
            x = np.asarray(im_r, dtype=np.float32) / 255.0
            y = np.asarray(mk_r, dtype=np.int64)
        return torch.from_numpy(x.copy()).permute(2, 0, 1), torch.from_numpy(y.copy())


def discover_suim_pairs(folder: Path) -> List[Tuple[Path, Path]]:
    imgs = {p.stem: p for p in (folder / "images").iterdir() if p.is_file()}
    masks = {p.stem: p for p in (folder / "masks").iterdir() if p.is_file()}
    assert set(imgs) == set(masks), "SUIM image/mask stem mismatch"
    return [(imgs[k], masks[k]) for k in sorted(imgs)]


def compute_miou_from_cm(cm: np.ndarray) -> Tuple[float, Dict[str, float]]:
    ious = {}
    valid = []
    for c_idx, (sym, _) in enumerate(SUIM_CLASSES):
        tp = cm[c_idx, c_idx]
        denom = cm[c_idx, :].sum() + cm[:, c_idx].sum() - tp
        if denom > 0:
            iou = float(tp / denom)
            ious[sym] = iou
            valid.append(iou)
        else:
            ious[sym] = float("nan")
    return float(np.mean(valid)), ious


def per_image_present_miou(pred: np.ndarray, target: np.ndarray, num_classes: int = 8) -> Tuple[float, float]:
    ious = []
    for c in range(num_classes):
        gt_c = target == c
        pr_c = pred == c
        union = np.logical_or(gt_c, pr_c).sum()
        if gt_c.any() and union > 0:
            ious.append(float(np.logical_and(gt_c, pr_c).sum() / union))
    pixel_acc = float((pred == target).mean())
    return (float(np.mean(ious)) if ious else 0.0), pixel_acc


def train_suim_segmenter(
    train_pairs: List[Tuple[Path, Path]],
    val_pairs: List[Tuple[Path, Path]],
    ckpt_path: Path,
    epochs: int = 12,
    batch_size: int = 16,
    seed: int = 17,
) -> dict:
    set_global_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(SUIMDataset(train_pairs), batch_size=batch_size, shuffle=True, generator=gen, num_workers=0)
    val_loader = DataLoader(SUIMDataset(val_pairs), batch_size=batch_size, shuffle=False, num_workers=0)

    model = SUIMSegUNet(width=24, num_classes=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_miou = -1.0
    best_epoch = -1
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss, tr_n = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.detach()) * x.shape[0]
            tr_n += x.shape[0]
        scheduler.step()

        model.eval()
        cm = np.zeros((8, 8), dtype=np.int64)
        with torch.inference_mode():
            for x, y in val_loader:
                preds = model(x).argmax(dim=1).numpy()
                targs = y.numpy()
                idx_flat = targs.ravel() * 8 + preds.ravel()
                cm += np.bincount(idx_flat, minlength=64).reshape(8, 8)
        val_miou, _ = compute_miou_from_cm(cm)
        ep_sec = time.perf_counter() - ep_t0
        history.append({"epoch": epoch, "train_ce": tr_loss / max(1, tr_n), "val_miou": val_miou, "seconds": ep_sec})
        if val_miou > best_val_miou:
            best_val_miou = val_miou
            best_epoch = epoch
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "val_miou": val_miou, "params": count_parameters(model)},
                ckpt_path,
            )
        print(f"  [SUIMSegUNet] epoch {epoch:02d}/{epochs} | train_ce={tr_loss/max(1,tr_n):.4f} | val_mIoU={val_miou:.4f} | {ep_sec:.1f}s", flush=True)

    return {
        "params": count_parameters(model),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_miou": best_val_miou,
        "train_seconds": time.perf_counter() - t0,
        "history": history,
    }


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
    print(f"SUIM splits: train={len(train_pairs)}, val={len(val_pairs)}, heldout_TEST={len(test_pairs)}")

    ckpt_path = Path("results/checkpoints/SUIMSegUNet_raw_best.pt")
    seg_log = train_suim_segmenter(train_pairs, val_pairs, ckpt_path, epochs=10, batch_size=16, seed=17)

    seg_model = SUIMSegUNet(width=24, num_classes=8)
    seg_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True)["model_state_dict"])
    seg_model.eval()

    preprocessors: Dict[str, Callable[[Image.Image], Image.Image]] = {
        "raw_identity": enhance_raw_identity,
        "contrast_stretch": enhance_contrast_stretch,
        "gray_world": enhance_gray_world,
        "clahe_lab": enhance_clahe_lab,
    }
    ckpt_specs = [
        ("WaterGatedFusionNet_UIEB", WaterGatedFusionNet(16), Path("results/checkpoints/UIEB_WaterGatedFusionNet_best.pt")),
        ("ResidualUNet_UIEB", ResidualUNet(24), Path("results/checkpoints/UIEB_ResidualUNet_L1_best.pt")),
        ("PI_ColorUNet_UIEB", PI_ColorUNet(24), Path("results/checkpoints/UIEB_PI_ColorUNet_MultiLoss_best.pt")),
        ("WaterGatedFusionNet_EUVP_Dark", WaterGatedFusionNet(16), Path("results/checkpoints/EUVP_Dark_WaterGatedFusionNet_best.pt")),
        ("ResidualUNet_EUVP_Dark", ResidualUNet(24), Path("results/checkpoints/EUVP_Dark_ResidualUNet_L1_best.pt")),
        ("PI_ColorUNet_EUVP_Dark", PI_ColorUNet(24), Path("results/checkpoints/EUVP_Dark_PI_ColorUNet_MultiLoss_best.pt")),
    ]
    for name, mdl, p in ckpt_specs:
        if p.is_file():
            mdl.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"])
            preprocessors[name] = make_torch_predictor(mdl)

    per_image_rows = []
    summary_methods = {}

    for method_name, fn in preprocessors.items():
        cm = np.zeros((8, 8), dtype=np.int64)
        for img_path, mask_path in test_pairs:
            with Image.open(img_path) as im, Image.open(mask_path) as mk:
                im_resized = im.convert("RGB").resize((256, 192), Image.Resampling.BILINEAR)
                mk_resized = mk.resize((256, 192), Image.Resampling.NEAREST)
                enh_img = fn(im_resized).convert("RGB")
                x_arr = pil_to_float01(enh_img)
                x_t = torch.from_numpy(x_arr.copy()).permute(2, 0, 1).unsqueeze(0)
                with torch.inference_mode():
                    pred = seg_model(x_t).argmax(dim=1)[0].numpy()
                targ = np.asarray(mk_resized, dtype=np.int64)
                cm += np.bincount(targ.ravel() * 8 + pred.ravel(), minlength=64).reshape(8, 8)
                im_miou, pix_acc = per_image_present_miou(pred, targ, num_classes=8)
                per_image_rows.append(
                    {
                        "image": img_path.name,
                        "preprocessor": method_name,
                        "present_miou": im_miou,
                        "pixel_accuracy": pix_acc,
                    }
                )
        macro_miou, class_ious = compute_miou_from_cm(cm)
        pixel_acc_global = float(np.trace(cm) / cm.sum())
        summary_methods[method_name] = {
            "global_macro_miou": macro_miou,
            "global_pixel_accuracy": pixel_acc_global,
            "per_class_iou": class_ious,
        }
        print(f"  Downstream [{method_name:30s}] | macro_mIoU={macro_miou:.4f} | pixAcc={pixel_acc_global:.4f}", flush=True)

    df_img = pd.DataFrame(per_image_rows)
    df_img.to_csv("results/suim_downstream_per_image.csv", index=False)

    # Per-image delta vs raw_identity
    raw_sub = df_img[df_img["preprocessor"] == "raw_identity"].sort_values("image")
    delta_analysis = {}
    for method_name in preprocessors:
        if method_name == "raw_identity":
            continue
        cand_sub = df_img[df_img["preprocessor"] == method_name].sort_values("image")
        deltas = cand_sub["present_miou"].values - raw_sub["present_miou"].values
        _, p_val = wilcoxon(cand_sub["present_miou"].values, raw_sub["present_miou"].values)
        delta_analysis[method_name] = {
            "mean_delta_present_miou": float(deltas.mean()),
            "improved_count": int((deltas > 0).sum()),
            "degraded_count": int((deltas < 0).sum()),
            "unchanged_count": int((deltas == 0).sum()),
            "wilcoxon_p_vs_raw": float(p_val),
        }

    out = {
        "dataset": "SUIM",
        "segmenter_training": seg_log,
        "methods": summary_methods,
        "per_image_delta_vs_raw": delta_analysis,
    }
    Path("results/suim_downstream_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved results/suim_downstream_per_image.csv and results/suim_downstream_summary.json")


if __name__ == "__main__":
    main()
