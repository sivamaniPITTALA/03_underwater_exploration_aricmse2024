"""Reviewer #2 Overhaul Step 2: Converged SOTA Restoration Benchmark on UIEB & EUVP_Dark.

Evaluates deterministic operators and peer-reviewed pretrained SOTA models
(Water-Net, FUnIE-GAN, PUIE-Net, U-Shape Transformer, and DM_underwater 10-step DDIM)
at native resolution with fixed data_range=1.0, reporting PSNR, SSIM, LPIPS(alex),
gradient-magnitude correlation (edge preservation), UIQM, UCIQE, GMACs, and latency.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import lpips
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "external_funie"))

from funiegan import GeneratorFunieGAN
from underwater_suite import (
    compute_full_ref_metrics,
    compute_uciqe,
    compute_uiqm,
    discover_pairs,
    enhance_clahe_lab,
    enhance_contrast_stretch,
    enhance_gray_world,
    enhance_raw_identity,
    float01_to_pil,
    pil_to_float01,
    set_global_seed,
)


def compute_grad_corr(pred01: np.ndarray, ref01: np.ndarray) -> float:
    """Pearson correlation of luminance Sobel-like gradient magnitude vs reference."""
    def _grad(arr: np.ndarray) -> np.ndarray:
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
        gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
        return np.sqrt(gx * gx + gy * gy).ravel()

    gp = _grad(pred01)
    gr = _grad(ref01)
    if gp.std() < 1e-8 or gr.std() < 1e-8:
        return 0.0
    r, _ = pearsonr(gp, gr)
    return float(r)


def load_waternet():
    preprocess, postprocess, wn = torch.hub.load("tnwei/waternet", "waternet", pretrained=True, trust_repo=True)
    wn.eval()

    def _safe_preprocess(arr_u8: np.ndarray):
        try:
            return preprocess(arr_u8)
        except ValueError:
            arr_safe = arr_u8.copy()
            arr_safe[..., 0] = np.maximum(arr_safe[..., 0], np.maximum(2, arr_safe.max(axis=-1) // 20))
            return preprocess(arr_safe)

    def _pred_batch(imgs: List[Image.Image]) -> List[Image.Image]:
        outs = []
        for im in imgs:
            arr_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
            rgb_t, wb_t, he_t, gc_t = _safe_preprocess(arr_u8)
            with torch.inference_mode():
                out_t = wn(rgb_t, wb_t, he_t, gc_t)
            outs.append(Image.fromarray(postprocess(out_t)[0], mode="RGB"))
        return outs

    return wn, _pred_batch


def load_funiegan():
    gen = GeneratorFunieGAN()
    gen.load_state_dict(torch.load(ROOT / "src/external_funie/funie_generator.pth", map_location="cpu", weights_only=True))
    gen.eval()

    def _pred_batch(imgs: List[Image.Image]) -> List[Image.Image]:
        sizes = [im.size for im in imgs]
        if len(set(sizes)) == 1:
            batch = np.stack([pil_to_float01(im) for im in imgs], axis=0)
            t = torch.from_numpy(batch).permute(0, 3, 1, 2) * 2.0 - 1.0
            h, w = t.shape[-2:]
            ph, pw = (-h) % 32, (-w) % 32
            tp = F.pad(t, (0, pw, 0, ph), mode="replicate") if (ph or pw) else t
            with torch.inference_mode():
                out = gen(tp)[..., :h, :w]
            out01 = torch.clamp((out + 1.0) * 0.5, 0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
            return [float01_to_pil(arr) for arr in out01]
        outs = []
        for im in imgs:
            t = torch.from_numpy(pil_to_float01(im).copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            h, w = t.shape[-2:]
            ph, pw = (-h) % 32, (-w) % 32
            tp = F.pad(t, (0, pw, 0, ph), mode="replicate") if (ph or pw) else t
            with torch.inference_mode():
                out = gen(tp)[..., :h, :w]
            outs.append(float01_to_pil(torch.clamp((out[0] + 1.0) * 0.5, 0.0, 1.0).permute(1, 2, 0).cpu().numpy()))
        return outs

    return gen, _pred_batch


def load_ust():
    ust_dir = str(ROOT / "src/external_ust")
    if ust_dir not in sys.path:
        sys.path.insert(0, ust_dir)
    from net.Ushape_Trans import Generator as USTGen

    ust = USTGen()
    ust.load_state_dict(
        torch.load(ROOT / "src/external_ust/weights/saved_models/G/generator_795.pth", map_location="cpu", weights_only=True)
    )
    ust.eval()

    def _pred_batch(imgs: List[Image.Image]) -> List[Image.Image]:
        orig_sizes = [im.size for im in imgs]
        batch = np.stack([pil_to_float01(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)) for im in imgs], axis=0)
        t = torch.from_numpy(batch).permute(0, 3, 1, 2)
        with torch.inference_mode():
            out = ust(t)[3]
        out01 = torch.clamp(out, 0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
        outs = []
        for arr, (ow, oh) in zip(out01, orig_sizes):
            pil_out = float01_to_pil(arr)
            if (ow, oh) != (256, 256):
                pil_out = pil_out.resize((ow, oh), Image.Resampling.BILINEAR)
            outs.append(pil_out)
        return outs

    return ust, _pred_batch


def load_puienet(mc_samples: int = 5):
    for k in list(sys.modules):
        if k in ("utils", "data") or k.startswith("net"):
            sys.modules.pop(k, None)
    sys.path = [s for s in sys.path if "external_ust" not in s]
    p_dir = str(ROOT / "src/external_puienet")
    if p_dir not in sys.path:
        sys.path.insert(0, p_dir)
    from PUIENet_MC import mynet

    puie = mynet(types.SimpleNamespace(device="cpu"))
    puie.load_state_dict(torch.load(ROOT / "src/external_puienet/weights/puie.pth", map_location="cpu", weights_only=True))
    puie.eval()

    def _pred_one(im: Image.Image) -> Image.Image:
        arr = pil_to_float01(im)
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
        h, w = t.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        tp = F.pad(t, (0, pw, 0, ph), mode="replicate") if (ph or pw) else t
        torch.manual_seed(17)
        with torch.inference_mode():
            puie.forward(tp, tp, training=False)
            acc = None
            for _ in range(mc_samples):
                s = puie.sample(testing=True)[..., :h, :w]
                acc = s if acc is None else (acc + s)
            out = torch.clamp(acc / float(mc_samples), 0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()
        return float01_to_pil(out)

    def _pred_batch(imgs: List[Image.Image]) -> List[Image.Image]:
        sizes = [im.size for im in imgs]
        if len(set(sizes)) == 1:
            batch = np.stack([pil_to_float01(im) for im in imgs], axis=0)
            t = torch.from_numpy(batch).permute(0, 3, 1, 2)
            h, w = t.shape[-2:]
            ph, pw = (-h) % 8, (-w) % 8
            tp = F.pad(t, (0, pw, 0, ph), mode="replicate") if (ph or pw) else t
            torch.manual_seed(17)
            with torch.inference_mode():
                puie.forward(tp, tp, training=False)
                acc = None
                for _ in range(mc_samples):
                    s = puie.sample(testing=True)[..., :h, :w]
                    acc = s if acc is None else (acc + s)
                out01 = torch.clamp(acc / float(mc_samples), 0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
            return [float01_to_pil(arr) for arr in out01]
        return [_pred_one(im) for im in imgs]

    return puie.decoder, _pred_batch


def load_dm_water():
    for k in list(sys.modules):
        if k in ("utils", "data", "model") or k.startswith("model."):
            sys.modules.pop(k, None)
    sys.path = [s for s in sys.path if "external_puienet" not in s]
    dm_dir = str(ROOT / "src/external_dm_water")
    if dm_dir not in sys.path:
        sys.path.insert(0, dm_dir)
    import core.logger as dm_logger
    import model.networks as dm_nets

    opt_dm = dm_logger.parse(
        types.SimpleNamespace(
            config=str(ROOT / "src/external_dm_water/config/underwater.json"),
            phase="val",
            gpu_ids=None,
            debug=False,
            enable_wandb=False,
            log_infer=False,
        )
    )
    opt_dm = dm_logger.dict_to_nonedict(opt_dm)
    opt_dm["gpu_ids"] = None
    dm = dm_nets.define_G(opt_dm)
    dm.set_new_noise_schedule(opt_dm["model"]["beta_schedule"]["val"], device=torch.device("cpu"))
    sd = torch.load(ROOT / "src/external_dm_water/weights/I950000_E3369_gen.pth", map_location="cpu", weights_only=True)
    sd_clean = {k: v for k, v in sd.items() if not k.startswith("style_loss.")}
    dm.load_state_dict(sd_clean, strict=False)
    dm.eval()

    def _pred_batch(imgs: List[Image.Image]) -> List[Image.Image]:
        orig_sizes = [im.size for im in imgs]
        batch = np.stack(
            [pil_to_float01(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)) * 2.0 - 1.0 for im in imgs],
            axis=0,
        )
        t = torch.from_numpy(batch).permute(0, 3, 1, 2)
        b = t.shape[0]
        time_steps = np.array([1898, 1640, 1539, 1491, 1370, 1136, 972, 858, 680, 340])
        with torch.inference_mode():
            img = torch.randn(t.shape, generator=torch.Generator().manual_seed(44444))
            for j, step_i in enumerate(time_steps):
                ts = torch.full((b,), int(step_i), dtype=torch.long)
                ts_next = None if j == len(time_steps) - 1 else torch.full((b,), int(time_steps[j + 1]), dtype=torch.long)
                img = dm.p_sample_ddim2(img, ts, ts_next, condition_x=t)
        out01 = torch.clamp((img + 1.0) * 0.5, 0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
        outs = []
        for arr, (ow, oh) in zip(out01, orig_sizes):
            pil_out = float01_to_pil(arr)
            if (ow, oh) != (256, 256):
                pil_out = pil_out.resize((ow, oh), Image.Resampling.BILINEAR)
            outs.append(pil_out)
        return outs

    return dm, _pred_batch


def measure_complexity(wn, funie, ust, puie_dec, dm) -> dict:
    """Measure parameter counts and GMACs @ 256x256 for each SOTA model."""
    out = {}

    def _flops(fn, label, params):
        with FlopCounterMode(display=False) as fc:
            fn()
        gmacs = fc.get_total_flops() / 2e9
        out[label] = {"params": int(params), "gmacs_256": round(float(gmacs), 3)}

    x = torch.rand(1, 3, 256, 256)
    _flops(lambda: wn(x, x, x, x), "WaterNet_Pretrained", sum(p.numel() for p in wn.parameters()))
    _flops(lambda: funie(x), "FUnIEGAN_Pretrained", sum(p.numel() for p in funie.parameters()))
    _flops(lambda: ust(x), "UShapeTransformer", sum(p.numel() for p in ust.parameters()))
    _flops(lambda: puie_dec.forward(x, x, training=False), "PUIENet_MC1", sum(p.numel() for p in puie_dec.parameters()))
    x2 = torch.rand(1, 6, 256, 256)
    t0 = torch.tensor([1000], dtype=torch.long)
    with FlopCounterMode(display=False) as fc:
        dm.denoise_fn(x2, t0)
    one_step_gmacs = fc.get_total_flops() / 2e9
    out["DM_Underwater_10DDIM"] = {
        "params": int(sum(p.numel() for p in dm.denoise_fn.parameters())),
        "gmacs_256_per_step": round(float(one_step_gmacs), 3),
        "gmacs_256": round(float(one_step_gmacs * 10.0), 3),
    }
    return out


def wrap_single(fn: Callable[[Image.Image], Image.Image]) -> Callable[[List[Image.Image]], List[Image.Image]]:
    return lambda imgs: [fn(im) for im in imgs]


def evaluate_dataset(dataset: str, predictors: Dict[str, Callable[[List[Image.Image]], List[Image.Image]]], lpips_fn, batch_size: int = 8) -> dict:
    root = ROOT / "data" / dataset
    pairs = discover_pairs(root / "test" / "inputs", root / "test" / "references")
    csv_path = ROOT / "results" / f"{dataset.lower()}_rev2_results.csv"

    # Incremental resume if partial CSV exists (supports per-image resume within a model)
    existing = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()
    done_pairs = set(zip(existing["model"], existing["image"])) if not existing.empty else set()
    rows = existing.to_dict("records") if not existing.empty else []

    refs_cache = [(p_in, p_ref, pil_to_float01(Image.open(p_ref).convert("RGB"))) for p_in, p_ref in pairs]

    for model_name, pred_batch_fn in predictors.items():
        todo_items = [item for item in refs_cache if (model_name, item[0].name) not in done_pairs]
        if not todo_items:
            print(f"[{dataset}] Skipping {model_name} (already cached)")
            continue
        t_start = time.perf_counter()
        print(f"[{dataset}] Running {model_name} on {len(todo_items)} remaining images (batch_size={batch_size}) ...", flush=True)
        for idx0 in range(0, len(todo_items), batch_size):
            chunk = todo_items[idx0 : idx0 + batch_size]
            in_imgs = [Image.open(p_in).convert("RGB") for p_in, _, _ in chunk]
            bt0 = time.perf_counter()
            preds = pred_batch_fn(in_imgs)
            b_dt = (time.perf_counter() - bt0) / max(len(chunk), 1)
            for im in in_imgs:
                im.close()
            for (p_in, _, ref01), pred_img in zip(chunk, preds):
                pred01 = pil_to_float01(pred_img)
                m = compute_full_ref_metrics(pred01, ref01)
                tp = torch.from_numpy(pred01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
                tr = torch.from_numpy(ref01.copy()).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
                with torch.inference_mode():
                    lp = float(lpips_fn(tp, tr).item())
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model_name,
                        "image": p_in.name,
                        "psnr_db": m["psnr_db"],
                        "ssim": m["ssim"],
                        "lpips_alex": lp,
                        "grad_corr": compute_grad_corr(pred01, ref01),
                        "uiqm": compute_uiqm(pred01)["uiqm"],
                        "uciqe": compute_uciqe(pred01),
                        "latency_sec": b_dt,
                    }
                )
            done_n = min(idx0 + len(chunk), len(todo_items))
            if done_n % 160 < batch_size or done_n == len(todo_items):
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"  [{dataset}:{model_name}] {done_n}/{len(todo_items)} ({time.perf_counter()-t_start:.1f}s)", flush=True)
        print(f"[{dataset}] Finished {model_name} in {time.perf_counter() - t_start:.1f}s", flush=True)

    df = pd.read_csv(csv_path)
    summary = {}
    for model_name, grp in df.groupby("model", sort=False):
        summary[model_name] = {
            "n": int(len(grp)),
            "psnr_db": float(grp["psnr_db"].mean()),
            "ssim": float(grp["ssim"].mean()),
            "lpips_alex": float(grp["lpips_alex"].mean()),
            "grad_corr": float(grp["grad_corr"].mean()),
            "uiqm": float(grp["uiqm"].mean()),
            "uciqe": float(grp["uciqe"].mean()),
            "latency_sec_mean": float(grp["latency_sec"].mean()),
        }
    (ROOT / "results" / f"{dataset.lower()}_rev2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["UIEB", "EUVP_Dark"])
    parser.add_argument("--skip-dm", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    set_global_seed(17)
    torch.set_num_threads(10)

    lpips_fn = lpips.LPIPS(net="alex").eval()
    wn, wn_pred = load_waternet()
    funie, funie_pred = load_funiegan()
    ust, ust_pred = load_ust()
    puie_dec, puie_pred = load_puienet(mc_samples=5)

    predictors: Dict[str, Callable[[List[Image.Image]], List[Image.Image]]] = {
        "raw_identity": wrap_single(enhance_raw_identity),
        "contrast_stretch": wrap_single(enhance_contrast_stretch),
        "gray_world": wrap_single(enhance_gray_world),
        "clahe_lab": wrap_single(enhance_clahe_lab),
        "WaterNet_Pretrained": wn_pred,
        "FUnIEGAN_Pretrained": funie_pred,
        "PUIENet_ECCV22": puie_pred,
        "UShapeTransformer_TIP23": ust_pred,
    }
    if not args.skip_dm:
        dm, dm_pred = load_dm_water()
        predictors["DM_Underwater_Diff"] = dm_pred
        comp = measure_complexity(wn, funie, ust, puie_dec, dm)
        (ROOT / "results/rev2_model_complexity.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
        print("Model Complexity @ 256x256:", json.dumps(comp, indent=2))

    for ds in args.datasets:
        s = evaluate_dataset(ds, predictors, lpips_fn, batch_size=args.batch_size)
        print(f"\n=== {ds} REV2 SUMMARY ===")
        print(pd.DataFrame(s).T.round(4).to_string())
        gc.collect()


if __name__ == "__main__":
    main()
