"""
Train multiple models across dataset sizes and plot all results together.

What this file does:
1. generates same datasets for all model. amount of datasets (and points on graph) defined by ``dataset_points_n``
    for example, for the following inputs:
        dataset_size_min=1000,
        dataset_size_max=3000,
        dataset_points_n=3,
    Three datasets would be created, with sizes of: 1000, 2000, 3000.

2. Runs training for every ``(<model name>, <dataset size>)`` pair.
3. Saves each run to:
   ``diffusion_outputs/<timestamp>/<model_name>/dataset N``.
4. Records per-run fidelity in:
   ``diffusion_outputs/<timestamp>/fidelity_results.jsonl``.
5. Builds one combined plot (one line per model):
   ``diffusion_outputs/<timestamp>/fidelity_vs_dataset_size.png``.

To regenerate the plot without retraining, edit and run
``plot_fidelity_vs_sample_size`` directly.

"""

import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from diffusion_main import main as run_diffusion
from diffusion_pipeline.general_configurations import Config, RunParams
from data_generation.process_generate_compressed2full import generate_data


def _slice_samples(arr, n):
    return arr[:, :n, ...]


def _slice_pair_data(pair_data, n):
    return _slice_samples(pair_data[0], n), _slice_samples(pair_data[1], n)


def _save_split(path, data, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"data": data, "meta": meta}, path, pickle_protocol=5)


def _build_nested_datasets(data_dir, dataset_sizes, params):
    """Create all dataset folders from one max-size dataset."""
    try:
        import cupy as cp
    except Exception:
        cp = None

    def to_numpy(arr):
        if cp is not None and isinstance(arr, cp.ndarray):
            return cp.asnumpy(arr)
        return np.asarray(arr)

    max_n = max(dataset_sizes)
    max_dir = os.path.join(data_dir, f"dataset {max_n}")
    max_paths = {
        "train": os.path.join(max_dir, "train", "data.pth"),
        "val": os.path.join(max_dir, "val", "data.pth"),
        "test": os.path.join(max_dir, "test", "data.pth"),
    }

    if not all(os.path.exists(p) for p in max_paths.values()):
        train_tuple, val_tuple, test_tuple = generate_data(
            params.epsilon, max_n, params.purity, params.d, params.m, (None, None)
        )
        max_meta = {
            "epsilon": params.epsilon,
            "data_set_size": max_n,
            "purity": params.purity,
            "d": params.d,
            "m": params.m,
        }
        _save_split(max_paths["train"], (to_numpy(train_tuple[0]), to_numpy(train_tuple[1])), max_meta)
        _save_split(max_paths["val"], (to_numpy(val_tuple[0]), to_numpy(val_tuple[1])), max_meta)
        _save_split(max_paths["test"], (to_numpy(test_tuple[0]), to_numpy(test_tuple[1])), max_meta)

    max_train = torch.load(max_paths["train"], weights_only=False)["data"]
    max_val = torch.load(max_paths["val"], weights_only=False)["data"]
    max_test = torch.load(max_paths["test"], weights_only=False)["data"]

    max_train_size = int(max_train[0].shape[1])
    for n in dataset_sizes:
        train_n = int(round(max_train_size * (n / max_n)))
        train_n = max(1, min(train_n, max_train_size))

        run_dir = os.path.join(data_dir, f"dataset {n}")
        run_paths = {
            "train": os.path.join(run_dir, "train", "data.pth"),
            "val": os.path.join(run_dir, "val", "data.pth"),
            "test": os.path.join(run_dir, "test", "data.pth"),
        }
        run_meta = {
            "epsilon": params.epsilon,
            "data_set_size": n,
            "purity": params.purity,
            "d": params.d,
            "m": params.m,
        }
        _save_split(run_paths["train"], _slice_pair_data(max_train, train_n), run_meta)
        _save_split(run_paths["val"], max_val, run_meta)
        _save_split(run_paths["test"], max_test, run_meta)


def _read_test_fidelity(summary_path):
    if not os.path.exists(summary_path):
        return None
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return summary.get("comprehensive_test_metrics", {}).get("fidelity", {}).get("mean")


def _append_result(results_file, model_name, dataset_size, test_fidelity, run_dir):
    record = {
        "model_name": model_name,
        "dataset_size": int(dataset_size),
        "test_fidelity": float(test_fidelity),
        "run_dir": run_dir,
    }
    with open(results_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _load_results(results_file):
    grouped = {}
    if not os.path.exists(results_file):
        return grouped

    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            model_name = row["model_name"]
            grouped.setdefault(model_name, []).append((int(row["dataset_size"]), float(row["test_fidelity"])))

    for model_name in grouped:
        grouped[model_name].sort(key=lambda x: x[0])

    return grouped


def plot_fidelity_vs_sample_size(output_path_base: str, results_file: str = "fidelity_results.jsonl"):
    if os.path.isabs(results_file):
        results_path = results_file
    elif os.path.dirname(results_file):
        results_path = results_file
    else:
        results_path = os.path.join(output_path_base, results_file)
    grouped = _load_results(results_path)

    if not grouped:
        print(f"No fidelity data found in: {results_path}")
        return

    all_fidelities = [f for points in grouped.values() for _, f in points]
    all_sizes = [n for points in grouped.values() for n, _ in points]

    fid_min, fid_max = min(all_fidelities), max(all_fidelities)
    fid_range = fid_max - fid_min if fid_max != fid_min else 0.05
    y_padding = max(0.02, fid_range * 0.15)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
    })

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    for idx, (model_name, points) in enumerate(sorted(grouped.items())):
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        color = colors[idx % len(colors)]
        ax.plot(
            xs,
            ys,
            color=color,
            linestyle="-",
            linewidth=2.0,
            alpha=1.0,
            marker="o",
            markersize=5.5,
            markeredgecolor="black",
            markeredgewidth=0.6,
            markerfacecolor=color,
            label=model_name,
            zorder=5,
        )

    ax.set_xlabel("Training Dataset Size")
    ax.set_ylabel("Test Fidelity")
    ax.set_title("Test Fidelity vs. Training Dataset Size", pad=10)

    x_padding = (max(all_sizes) - min(all_sizes)) * 0.08 if len(all_sizes) > 1 else 50
    ax.set_xlim(min(all_sizes) - x_padding, max(all_sizes) + x_padding)

    y_min_limit = max(0, fid_min - y_padding)
    y_max_limit = min(1.0, fid_max + y_padding)
    ax.set_ylim(y_min_limit, y_max_limit)

    ax.grid(True, which="major", linestyle="-", alpha=0.25, color="#9aa0a6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(axis="both", which="major", direction="out", length=4, width=0.8)
    ax.legend(loc="lower right", frameon=True, framealpha=1.0, edgecolor="black")

    if y_min_limit < 0.9 < y_max_limit:
        ax.axhline(y=0.9, color="#4d4d4d", linestyle="--", linewidth=1.0, alpha=0.9)
        ax.text(max(all_sizes), 0.902, "F = 0.9", fontsize=9, color="#4d4d4d", va="bottom", ha="right")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    plt.tight_layout()
    plot_path = os.path.join(output_path_base, "fidelity_vs_dataset_size.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close()

    print(f"Plot saved to: {plot_path}")
    print(f"Results file: {results_path}")
    print(f"\n{'=' * 50}")
    print("Summary Statistics")
    print(f"{'=' * 50}")
    for model_name, points in sorted(grouped.items()):
        print(f"  Model: {model_name}")
        for size, fid in points:
            print(f"    Dataset Size {size:>5}: Fidelity = {fid:.4f}")
    print(f"{'=' * 50}")


def run_multi_dataset(dataset_size_min, dataset_size_max, dataset_points_n, data_dir, model_names):
    configs = Config()
    params = RunParams()
    output_path_base = configs.ckpt_dir
    os.makedirs(output_path_base, exist_ok=True)

    if not model_names:
        raise ValueError("model_names must be a non-empty list of model names.")

    dataset_sizes = [int(N) for N in np.linspace(dataset_size_min, dataset_size_max, dataset_points_n)]
    _build_nested_datasets(data_dir=data_dir, dataset_sizes=dataset_sizes, params=params)

    results_file = os.path.join(output_path_base, "fidelity_results.jsonl")
    if os.path.exists(results_file):
        os.remove(results_file)

    for model_name in model_names:
        for n in dataset_sizes:
            configs = Config()
            params = RunParams()
            params.data_set_size = n
            configs.ckpt_dir = os.path.join(output_path_base, model_name, f"dataset {n}")
            configs.data_dir = os.path.join(data_dir, f"dataset {n}")
            run_diffusion(run_params=params, config=configs, model_name=model_name)

            summary_path = os.path.join(configs.ckpt_dir, "summary.json")
            test_fid = _read_test_fidelity(summary_path)
            if test_fid is None:
                print(f"Warning: Missing test_fidelity for {model_name}, dataset {n} at {summary_path}")
                continue
            _append_result(results_file, model_name, n, test_fid, configs.ckpt_dir)

    plot_fidelity_vs_sample_size(output_path_base, results_file=results_file)


if __name__ == "__main__":
    run_multi_dataset(
        dataset_size_min=1000,
        dataset_size_max=10000,
        dataset_points_n=10,
        data_dir="multi_dataset_saved",
        model_names=["UnetAttentionEnhanced", "VisionTransformer"],
    )

