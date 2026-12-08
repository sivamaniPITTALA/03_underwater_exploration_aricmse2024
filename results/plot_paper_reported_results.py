"""Recreate visual summaries from Table I of the supplied paper.

These are paper-reported values, not results independently reproduced by this
project. Run from this directory or pass an alternate output directory.
"""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np


MODELS = ["ESRGAN", "DnCNN", "RCAN", "DIP", "MIRNet"]
MSE = np.array([6.80e-6, 6.80e-6, 0.54, 0.0087, 0.0192], dtype=float)
PSNR_DB = np.array([99.81, 99.81, 50.82, 68.73, 65.30], dtype=float)
MAE = np.array([0.00252, 0.00252, 0.58, 0.0779, 0.1378], dtype=float)
ACCURACY = np.array([1.0, 1.0, 0.70, 1.0, 1.0], dtype=float)
DATA_RANGE = 255.0
DISCLAIMER = "Paper-reported values only — not independently reproduced"


def plot_reported_metrics(output_dir: Path) -> Path:
    colors = ["#1877a8", "#1877a8", "#df8d26", "#3b9b69", "#8057a5"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.86, hspace=0.38, wspace=0.22)
    fig.suptitle("Underwater enhancement: Table I metrics", fontsize=17, weight="bold")
    fig.text(0.5, 0.925, DISCLAIMER, ha="center", color="#a32828", fontsize=10)

    plots = [
        (axes[0, 0], MSE, "MSE (lower is better)", "MSE", True, "{:.2g}"),
        (axes[0, 1], PSNR_DB, "PSNR (dB; higher is better)", "PSNR (dB)", False, "{:.2f}"),
        (axes[1, 0], MAE, "MAE (lower is better)", "MAE", True, "{:.3g}"),
        (axes[1, 1], ACCURACY, "Accuracy (definition not reported)", "Reported accuracy", False, "{:.2f}"),
    ]
    for ax, values, title, ylabel, log_scale, label_format in plots:
        bars = ax.bar(MODELS, values, color=colors, edgecolor="white")
        ax.set_title(title, fontsize=11, weight="semibold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", rotation=18)
        if log_scale:
            ax.set_yscale("log")
        for bar, value in zip(bars, values):
            ax.annotate(
                label_format.format(value),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.text(
        0.5,
        0.025,
        "MSE/MAE use the paper's Table I values. The paper does not define the accuracy formula.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    output = output_dir / "paper_reported_metrics.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_psnr_range_check(output_dir: Path) -> Path:
    implied_unit_range = 10.0 * np.log10(1.0 / MSE)
    implied_255_range = 10.0 * np.log10(DATA_RANGE**2 / MSE)
    positions = np.arange(len(MODELS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.73)
    fig.suptitle("PSNR range check from reported MSE", fontsize=16, weight="bold")
    fig.text(0.5, 0.925, DISCLAIMER, ha="center", color="#a32828", fontsize=10)
    ax.bar(positions - width, implied_unit_range, width, label="Implied if range = 1", color="#6baed6")
    ax.bar(positions, implied_255_range, width, label="Implied if range = 255", color="#74c476")
    ax.bar(positions + width, PSNR_DB, width, label="PSNR printed in paper", color="#fd8d3c")
    ax.set_xticks(positions, MODELS)
    ax.set_ylabel("PSNR (dB)")
    ax.set_title(r"$PSNR = 10\log_{10}(L^2 / MSE)$")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.08))
    for i, value in enumerate(PSNR_DB):
        ax.annotate(f"{value:.2f}", (i + width, value), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    fig.text(
        0.5,
        0.025,
        "The printed PSNR values match the range=255 calculation to rounding; this checks arithmetic, not data provenance.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    output = output_dir / "psnr_range_check.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for image_path in (plot_reported_metrics(args.output_dir), plot_psnr_range_check(args.output_dir)):
        print(f"Saved {image_path}")


if __name__ == "__main__":
    main()
