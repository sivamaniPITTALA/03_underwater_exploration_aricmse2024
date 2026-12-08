"""IEEE JOE [B.2] ONNX Opset-14 Export, TensorRT FP16 Profiling & Orin Nano Analytical Scaling.

Usage (on Colab T4 GPU or local CPU for ONNX check):
    python src/export_onnx_trt.py --ckpt results/checkpoints_gpu/pi_colorunet_v2_256_converged.pth --width 24
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from pi_colorunet_v2 import PI_ColorUNetV2


def export_onnx(model: PI_ColorUNetV2, onnx_path: Path, h: int = 256, w: int = 256) -> None:
    dummy = torch.rand(1, 3, h, w, dtype=torch.float32)
    model_cpu = model.cpu().eval()
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        opset_version=14,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=True,
    )
    print(f"Exported ONNX opset-14 -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")


def verify_onnxruntime(model: PI_ColorUNetV2, onnx_path: Path, h: int = 256, w: int = 256) -> dict | None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed; skipping ORT numerical check.")
        return None
    x = np.random.default_rng(17).random((1, 3, h, w), dtype=np.float32)
    with torch.inference_mode():
        ref = model.cpu().eval()(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(["output"], {"input": x})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"ONNXRuntime max_abs_diff={max_diff:.3e}")
    return {"onnxruntime_max_abs_diff": max_diff}


def parse_trtexec_log(text: str) -> dict:
    def _m(pattern: str) -> float | None:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None

    return {
        "throughput_fps": _m(r"Throughput:\s*([0-9.]+)\s*qps"),
        "latency_mean_ms": _m(r"Latency:\s*min\s*=\s*[0-9.]+\s*ms.*?mean\s*=\s*([0-9.]+)\s*ms"),
        "latency_median_ms": _m(r"Latency:.*?median\s*=\s*([0-9.]+)\s*ms"),
        "latency_p99_ms": _m(r"Latency:.*?percentile\(99%\)\s*=\s*([0-9.]+)\s*ms"),
        "h2d_mean_ms": _m(r"H2D Latency:.*?mean\s*=\s*([0-9.]+)\s*ms"),
        "gpu_compute_mean_ms": _m(r"GPU Compute Time:.*?mean\s*=\s*([0-9.]+)\s*ms"),
    }


def compute_orin_nano_projection(t4_compute_ms: float) -> dict:
    """Analytical hardware-bandwidth / FP16-TFLOPS scaling projection from Colab T4 -> Jetson Orin Nano 8GB.

    T4 specs: 65 FP16 TFLOPS, 300 GB/s memory bandwidth (70W).
    Orin Nano 8GB specs: 10 dense FP16 TFLOPS (~20 sparse), 68 GB/s memory bandwidth (15W).
    Clearly marked as analytical projection, not direct board telemetry.
    """
    compute_ratio = 65.0 / 10.0  # 6.5x dense FP16 compute ratio
    bw_ratio = 300.0 / 68.0      # 4.41x memory bandwidth ratio
    proj_bw_ms = t4_compute_ms * bw_ratio
    proj_compute_ms = t4_compute_ms * compute_ratio
    proj_mid_ms = 0.5 * (proj_bw_ms + proj_compute_ms)
    return {
        "t4_measured_compute_ms": t4_compute_ms,
        "orin_nano_8gb_bw_scaled_ms": round(proj_bw_ms, 2),
        "orin_nano_8gb_bw_scaled_fps": round(1000.0 / max(proj_bw_ms, 1e-6), 1),
        "orin_nano_8gb_compute_scaled_ms": round(proj_compute_ms, 2),
        "orin_nano_8gb_compute_scaled_fps": round(1000.0 / max(proj_compute_ms, 1e-6), 1),
        "orin_nano_8gb_mid_proj_ms": round(proj_mid_ms, 2),
        "orin_nano_8gb_mid_proj_fps": round(1000.0 / max(proj_mid_ms, 1e-6), 1),
        "note": "Analytical TFLOPS/bandwidth scaling projection from Colab T4 FP16 TensorRT; not hardware-in-the-loop Orin board telemetry.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("results/checkpoints/UIEB_PIv2_V2_Full_TaskGated_best.pt"))
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--img-width", type=int, default=256)
    parser.add_argument("--out-dir", type=Path, default=Path("results/onnx_trt"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / f"pi_colorunet_v2_{args.height}.onnx"
    engine_path = args.out_dir / f"pi_colorunet_v2_fp16.engine"

    mdl = PI_ColorUNetV2(width=args.width, use_spectral_physics=True, use_wavelet=True, use_residual_gate=True)
    if args.ckpt.is_file():
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        mdl.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)

    export_onnx(mdl, onnx_path, h=args.height, w=args.img_width)
    report: dict = {"onnx_path": str(onnx_path), "width": args.width, "resolution": [args.height, args.img_width]}
    ort_res = verify_onnxruntime(mdl, onnx_path, h=args.height, w=args.img_width)
    if ort_res:
        report.update(ort_res)

    trtexec = shutil.which("trtexec")
    if trtexec:
        cmd = [
            trtexec,
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_path}",
            "--fp16",
            "--dumpProfile",
            "--iterations=200",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (args.out_dir / "trtexec.log").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
        trt_metrics = parse_trtexec_log(res.stdout + "\n" + res.stderr)
        report["trtexec"] = trt_metrics
        if trt_metrics.get("gpu_compute_mean_ms"):
            report["orin_nano_projection"] = compute_orin_nano_projection(trt_metrics["gpu_compute_mean_ms"])
    else:
        print("trtexec not found on this host (run in Colab GPU / TensorRT environment for FP16 engine profiling).")

    Path(args.out_dir / "export_profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
