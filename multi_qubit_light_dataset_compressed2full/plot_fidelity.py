"""
Standalone plotting script — Test Fidelity vs. Training Dataset Size.

Supports both single-run and multi-run results files:
  • Single run per (model, size)  → plain line + markers.
  • Multiple runs per (model, size) → mean line + shaded ±1 std band.

Usage
-----
Run directly to regenerate the plot from an existing results folder:

    python plot_fidelity.py  [path/to/fidelity_results.jsonl]
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator



def _load_and_aggregate(results_file: str):
    """
    Read ``results_file`` and return aggregated statistics.

    Returns
    -------
    grouped : dict
        ``{model_name: [(size, mean_fid, std_fid), ...]}``
        sorted by size.  std_fid is 0 for single-run entries.
    is_multi_run : bool
        True when at least one (model, size) has more than one run.
    """
    raw: dict = defaultdict(list)

    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (row["model_name"], int(row["dataset_size"]))
            raw[key].append(float(row["test_fidelity"]))

    grouped: dict = {}
    is_multi_run = False
    max_runs = 1
    for (model_name, size), fids in sorted(raw.items()):
        n = len(fids)
        if n > 1:
            is_multi_run = True
        if n > max_runs:
            max_runs = n
        mean_f = float(np.mean(fids))
        std_f  = float(np.std(fids)) if n > 1 else 0.0
        grouped.setdefault(model_name, []).append((size, mean_f, std_f))

    for pts in grouped.values():
        pts.sort()

    return grouped, is_multi_run, max_runs



def plot_fidelity_vs_dataset_size(results_file: str,
                                  output_dir: str | None = None) -> str:
    """
    Read ``results_file`` (jsonl) and save a publication-quality
    fidelity-vs-dataset-size plot.

    When multiple runs exist per (model, size) the plot shows the mean as a
    solid line and a shaded ±1 std band around it.

    Args:
        results_file: Path to fidelity_results.jsonl.
        output_dir:   Where to save the PNG.  Defaults to the directory
                      that contains ``results_file``.

    Returns:
        Absolute path to the saved PNG.
    """
    results_file = os.path.abspath(results_file)
    if not os.path.exists(results_file):
        raise FileNotFoundError(f"Results file not found: {results_file}")

    if output_dir is None:
        output_dir = os.path.dirname(results_file)
    os.makedirs(output_dir, exist_ok=True)

    grouped, is_multi_run, max_runs = _load_and_aggregate(results_file)

    if not grouped:
        print(f"No data found in {results_file}")
        return ""

    all_means  = [mean for pts in grouped.values() for _, mean, _ in pts]
    all_stds   = [std  for pts in grouped.values() for _, _, std  in pts]
    all_sizes  = [n    for pts in grouped.values() for n, _, _    in pts]

    fid_min = min(m - s for m, s in zip(all_means, all_stds))
    fid_max = max(m + s for m, s in zip(all_means, all_stds))
    fid_range = fid_max - fid_min if fid_max != fid_min else 0.05
    y_pad = max(0.02, fid_range * 0.15)
    y_lo  = max(0.0, fid_min - y_pad)
    y_hi  = min(1.0, fid_max + y_pad)
    x_pad = (max(all_sizes) - min(all_sizes)) * 0.08 if len(set(all_sizes)) > 1 else 50

    _style = {
        "font.family":      "serif",
        "font.serif":       ["Times New Roman", "DejaVu Serif", "Times"],
        "axes.labelsize":   13,
        "axes.titlesize":   14,
        "xtick.labelsize":  11,
        "ytick.labelsize":  11,
        "legend.fontsize":  10,
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
        "savefig.facecolor":"white",
    }

    colors = ["#2166ac", "#d6604d", "#4dac26", "#7b2d8b", "#e6ab02", "#1b9e77"]

    with plt.rc_context(_style):
        fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        for idx, (model_name, points) in enumerate(sorted(grouped.items())):
            xs    = [p[0] for p in points]
            means = [p[1] for p in points]
            stds  = [p[2] for p in points]
            color = colors[idx % len(colors)]

            ax.plot(
                xs, means,
                color=color, linestyle="-", linewidth=2.0,
                marker="o", markersize=5.5,
                markeredgecolor="black", markeredgewidth=0.6,
                markerfacecolor=color,
                label=model_name, zorder=5,
            )

            if is_multi_run:
                lo = [m - s for m, s in zip(means, stds)]
                hi = [m + s for m, s in zip(means, stds)]
                ax.fill_between(
                    xs, lo, hi,
                    color=color, alpha=0.18, linewidth=0, zorder=3,
                )

        if y_lo < 0.9 < y_hi:
            ax.axhline(y=0.9, color="#4d4d4d", linestyle="--",
                       linewidth=1.0, alpha=0.9)
            ax.text(max(all_sizes), 0.902, "F = 0.9",
                    fontsize=9, color="#4d4d4d", va="bottom", ha="right")

        title_suffix = f"  (mean \u00b1 std, n={max_runs} runs)" if is_multi_run else ""
        ax.set_xlabel("Training Dataset Size")
        ax.set_ylabel("Test Fidelity")
        ax.set_title(f"Test Fidelity vs. Training Dataset Size{title_suffix}", pad=10)
        ax.set_xlim(min(all_sizes) - x_pad, max(all_sizes) + x_pad)
        ax.set_ylim(y_lo, y_hi)

        ax.grid(True, which="major", linestyle="-", alpha=0.25,
                color="#9aa0a6", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(axis="both", which="major", direction="out",
                       length=4, width=0.8)
        ax.legend(loc="lower right", frameon=True, framealpha=1.0,
                  edgecolor="black", facecolor="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.0)
        ax.spines["bottom"].set_linewidth(1.0)

        plt.tight_layout()
        out_path = os.path.join(output_dir, "fidelity_vs_dataset_size.png")
        plt.savefig(out_path, dpi=300, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close()

    print(f"Plot saved to: {out_path}")
    print(f"\n{'=' * 54}")
    print("Summary Statistics")
    print(f"{'=' * 54}")
    for model_name, points in sorted(grouped.items()):
        print(f"  Model: {model_name}")
        for size, mean_f, std_f in points:
            if is_multi_run:
                print(f"    Dataset Size {size:>6}: "
                      f"mean={mean_f:.4f}  std={std_f:.4f}")
            else:
                print(f"    Dataset Size {size:>6}: Fidelity = {mean_f:.4f}")
    print(f"{'=' * 54}")

    return out_path



if __name__ == "__main__":
    if len(sys.argv) > 1:
        RESULTS_FILE = sys.argv[1]
    else:
        RESULTS_FILE = r"D:\ShareLaptop\phd\github\Quanutm-diffusion-model\diffusion_outputs\16-03-2026_12-40-23\fidelity_results.jsonl"

    plot_fidelity_vs_dataset_size(RESULTS_FILE)
