"""Compute exact 95% bootstrap confidence intervals (B=5,000, SEED=17) for Table II and Table VII."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pi_colorunet_v2 import PI_ColorUNetV2
from run_pi_colorunet_v2_suite import build_variant
from run_rev2_suim_complete import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_deeplab_suim,
    build_segformer_b0_suim,
    compute_boundary_cm_and_miou,
    discover_suim_pairs,
    forward_logits,
    make_funie_fn,
    make_ust_fn,
    make_waternet_fn,
)
from underwater_suite import (
    enhance_clahe_lab,
    enhance_contrast_stretch,
    enhance_gray_world,
    enhance_raw_identity,
    make_torch_predictor,
)


def bootstrap_scalar_ci(vals: np.ndarray, B: int = 5000, seed: int = 17) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "half_ci": float(0.5 * (hi - lo)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se_196": float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr))),
    }


def compute_table2_cis() -> dict:
    out = {}
    for ds, rev_p, pi_p in [
        ("UIEB", ROOT / "results/uieb_rev2_results.csv", ROOT / "results/uieb_piv2_results.csv"),
        ("EUVP_Dark", ROOT / "results/euvp_dark_rev2_results.csv", ROOT / "results/euvp_dark_piv2_results.csv"),
    ]:
        df_rev = pd.read_csv(rev_p)
        df_pi = pd.read_csv(pi_p)
        df = pd.concat([df_rev, df_pi], ignore_index=True)
        out[ds] = {}
        for model_name, grp in df.groupby("model", sort=False):
            out[ds][model_name] = {
                col: bootstrap_scalar_ci(grp[col].to_numpy())
                for col in ["psnr_db", "ssim", "lpips_alex", "grad_corr", "uiqm", "uciqe"]
            }
    return out


def compute_table7_cis() -> dict:
    torch.set_num_threads(10)
    test_pairs = discover_suim_pairs(ROOT / "data/SUIM/TEST")
    gt_matched = []
    gt_native = []
    raw_matched_imgs = []
    raw_native_imgs = []
    for img_p, mask_p in test_pairs:
        with Image.open(img_p) as im, Image.open(mask_p) as mk:
            rgb = im.convert("RGB")
            raw_native_imgs.append(rgb.copy())
            raw_matched_imgs.append(rgb.resize((256, 192), Image.Resampling.BILINEAR))
            gt_native.append(np.asarray(mk, dtype=np.int64))
            gt_matched.append(np.asarray(mk.resize((256, 192), Image.Resampling.NEAREST), dtype=np.int64))

    wn_fn = make_waternet_fn()
    funie_fn = make_funie_fn()
    ust_fn = make_ust_fn()

    piv2_fns = {}
    for v in ["V1_Scalar", "V2_SpecPhys", "V2_SpecWavelet", "V2_Full_TaskGated"]:
        mod = build_variant(v)
        mod.load_state_dict(torch.load(ROOT / f"results/checkpoints/UIEB_PIv2_{v}_best.pt", map_location="cpu", weights_only=True))
        piv2_fns[v] = make_torch_predictor(mod)

    enh_fns = {
        "raw_identity": enhance_raw_identity,
        "contrast_stretch": enhance_contrast_stretch,
        "gray_world": enhance_gray_world,
        "clahe_lab": enhance_clahe_lab,
        "WaterNet": wn_fn,
        "FUnIEGAN": funie_fn,
        "UShapeTransformer": ust_fn,
        **piv2_fns,
    }

    # Pre-cache input tensors (1, 3, 192, 256) normalized for ImageNet backbones once per domain/resolution
    def _prep_domain_tensors(res_tag: str, dom_name: str) -> List[torch.Tensor]:
        src_imgs = raw_matched_imgs if res_tag == "matched_192x256" else raw_native_imgs
        fn = enh_fns[dom_name]
        tensors = []
        for im in src_imgs:
            enh = fn(im)
            in_r = enh.resize((256, 192), Image.Resampling.BILINEAR) if enh.size != (256, 192) else enh
            x = np.asarray(in_r, dtype=np.float32) / 255.0
            xt = (torch.from_numpy(x.copy()).permute(2, 0, 1).unsqueeze(0) - IMAGENET_MEAN) / IMAGENET_STD
            tensors.append(xt)
        return tensors

    matched_domains = [
        "raw_identity", "contrast_stretch", "gray_world", "clahe_lab",
        "WaterNet", "FUnIEGAN", "UShapeTransformer",
        "V1_Scalar", "V2_SpecPhys", "V2_SpecWavelet", "V2_Full_TaskGated",
    ]
    native_domains = ["raw_identity", "contrast_stretch", "WaterNet", "FUnIEGAN", "UShapeTransformer"]

    cached_x: Dict[Tuple[str, str], List[torch.Tensor]] = {}
    t0 = time.perf_counter()
    print("[SUIM-CI] Caching enhanced test tensors...", flush=True)
    for dom in matched_domains:
        cached_x[("matched_192x256", dom)] = _prep_domain_tensors("matched_192x256", dom)
    for dom in native_domains:
        cached_x[("native", dom)] = _prep_domain_tensors("native", dom)
    print(f"[SUIM-CI] Cached {len(cached_x)} test domain tensors in {time.perf_counter()-t0:.1f}s", flush=True)

    dl_model = build_deeplab_suim(8)
    sf_model = build_segformer_b0_suim(8)
    ckpts = {
        ("deeplab", "Raw"): ROOT / "results/checkpoints/DeepLabV3_Raw_best.pt",
        ("deeplab", "ContrastStretch"): ROOT / "results/checkpoints/DeepLabV3_ContrastStretch_best.pt",
        ("deeplab", "WaterNet"): ROOT / "results/checkpoints/deeplab_WaterNet_best.pt",
        ("deeplab", "FUnIEGAN"): ROOT / "results/checkpoints/DeepLabV3_FUnIEGAN_best.pt",
        ("deeplab", "PIv2_Full"): ROOT / "results/checkpoints/deeplab_PIv2_Full_best.pt",
        ("segformer", "Raw"): ROOT / "results/checkpoints/segformer_Raw_best.pt",
        ("segformer", "ContrastStretch"): ROOT / "results/checkpoints/segformer_ContrastStretch_best.pt",
        ("segformer", "WaterNet"): ROOT / "results/checkpoints/segformer_WaterNet_best.pt",
        ("segformer", "FUnIEGAN"): ROOT / "results/checkpoints/segformer_FUnIEGAN_best.pt",
        ("segformer", "PIv2_Full"): ROOT / "results/checkpoints/segformer_PIv2_Full_best.pt",
    }

    conditions = []
    for res_tag, doms in [("matched_192x256", matched_domains), ("native", native_domains)]:
        for dom in doms:
            conditions.append((res_tag, "Raw", dom))
    for res_tag in ["matched_192x256", "native"]:
        for tr_dom, te_dom in [("ContrastStretch", "contrast_stretch"), ("WaterNet", "WaterNet"), ("FUnIEGAN", "FUnIEGAN")]:
            conditions.append((res_tag, tr_dom, te_dom))
    conditions.append(("matched_192x256", "PIv2_Full", "V2_Full_TaskGated"))

    suim_rev2 = json.loads((ROOT / "results/suim_rev2_complete_summary.json").read_text(encoding="utf-8"))
    suim_piv2 = json.loads((ROOT / "results/suim_piv2_summary.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(17)
    boot_idx = rng.integers(0, len(test_pairs), size=(5000, len(test_pairs)))

    out = {}
    for arch, seg_mod in [("deeplab", dl_model), ("segformer", sf_model)]:
        loaded_tr = None
        for res_tag, tr_dom, te_dom in conditions:
            if loaded_tr != tr_dom:
                sd = torch.load(ckpts[(arch, tr_dom)], map_location="cpu", weights_only=True)
                if isinstance(sd, dict) and "model_state_dict" in sd:
                    sd = sd["model_state_dict"]
                seg_mod.load_state_dict(sd)
                seg_mod.eval()
                loaded_tr = tr_dom

            gts = gt_matched if res_tag == "matched_192x256" else gt_native
            xs = cached_x[(res_tag, te_dom)]
            tp_mat = np.zeros((len(xs), 8), dtype=np.float64)
            den_mat = np.zeros((len(xs), 8), dtype=np.float64)
            bi_mat = np.zeros((len(xs), 8), dtype=np.float64)
            bu_mat = np.zeros((len(xs), 8), dtype=np.float64)
            corr_vec = np.zeros(len(xs), dtype=np.float64)
            tot_vec = np.zeros(len(xs), dtype=np.float64)

            with torch.inference_mode():
                for i, (xt, gt) in enumerate(zip(xs, gts)):
                    out_hw = gt.shape
                    pred = forward_logits(seg_mod, arch, xt, out_hw=out_hw).argmax(dim=1)[0].numpy()
                    cm_i = np.bincount(8 * gt.ravel() + pred.ravel(), minlength=64).reshape(8, 8)
                    for c in range(8):
                        tp_c = cm_i[c, c]
                        tp_mat[i, c] = tp_c
                        den_mat[i, c] = cm_i[c, :].sum() + cm_i[:, c].sum() - tp_c
                    bi, bu = compute_boundary_cm_and_miou(pred, gt, 8, ratio=0.02)
                    bi_mat[i] = bi
                    bu_mat[i] = bu
                    corr_vec[i] = np.trace(cm_i)
                    tot_vec[i] = cm_i.sum()

            # Exact point estimates
            ious = tp_mat.sum(axis=0) / np.maximum(den_mat.sum(axis=0), 1.0)
            b_ious = bi_mat.sum(axis=0) / np.maximum(bu_mat.sum(axis=0), 1.0)
            pt_miou = float(ious.mean())
            pt_bnd = float(b_ious.mean())
            pt_ro_bnd = float(b_ious[4])
            pt_pix = float(corr_vec.sum() / tot_vec.sum())

            # Bootstrap 5,000 resamples across n=110 images
            tp_b = tp_mat[boot_idx].sum(axis=1)
            den_b = den_mat[boot_idx].sum(axis=1)
            bi_b = bi_mat[boot_idx].sum(axis=1)
            bu_b = bu_mat[boot_idx].sum(axis=1)
            miou_b = np.where(den_b > 0, tp_b / np.maximum(den_b, 1.0), 0.0).mean(axis=1)
            bnd_b = np.where(bu_b > 0, bi_b / np.maximum(bu_b, 1.0), 0.0).mean(axis=1)
            ro_bnd_b = bi_b[:, 4] / np.maximum(bu_b[:, 4], 1.0)
            pix_b = corr_vec[boot_idx].sum(axis=1) / tot_vec[boot_idx].sum(axis=1)

            def _pct(v, pt):
                lo, hi = np.percentile(v, [2.5, 97.5])
                return {"point": float(pt), "half_ci": float(0.5 * (hi - lo)), "ci_low": float(lo), "ci_high": float(hi)}

            key = f"{arch}__{res_tag}__{tr_dom}_to_{te_dom}"
            out[key] = {
                "macro_miou": _pct(miou_b, pt_miou),
                "boundary_miou": _pct(bnd_b, pt_bnd),
                "ro_bnd": _pct(ro_bnd_b, pt_ro_bnd),
                "pix_acc": _pct(pix_b, pt_pix),
            }
            print(
                f"  {key:48s} mIoU={pt_miou:.4f}±{out[key]['macro_miou']['half_ci']:.4f} "
                f"Bnd={pt_bnd:.4f}±{out[key]['boundary_miou']['half_ci']:.4f}",
                flush=True,
            )

    return out


def main() -> None:
    t0 = time.perf_counter()
    t2 = compute_table2_cis()
    (ROOT / "results/joe_table2_cis.json").write_text(json.dumps(t2, indent=2), encoding="utf-8")
    print("[SUIM-CI] Saved results/joe_table2_cis.json")

    t7 = compute_table7_cis()
    (ROOT / "results/joe_table7_cis.json").write_text(json.dumps(t7, indent=2), encoding="utf-8")
    print(f"[SUIM-CI] Saved results/joe_table7_cis.json in {time.perf_counter()-t0:.1f}s total.")


if __name__ == "__main__":
    main()
