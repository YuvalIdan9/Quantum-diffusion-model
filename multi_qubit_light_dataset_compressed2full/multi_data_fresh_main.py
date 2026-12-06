"""
Train multiple models across dataset sizes and plot all results together.
Repeated-runs variant: every (model, dataset-size) pair is trained num_runs
times on the SAME dataset. The final plot shows mean ± std across those runs.

How datasets are handled
------------------------
  multi_data_main       – generates ONE max-size dataset, slices it for every
                          smaller size (all sizes share the same samples).
  multi_data_fresh_main – generates a FRESH, independent dataset for every
                          size point the first time that size is trained, then
                          REUSES it for all subsequent runs at that size.
                          Only the model weights are re-initialised each run.

What this file does
-------------------
1. For each dataset size the dataset is generated once and cached.
2. Each (model, size) pair is trained ``num_runs`` times.
3. Saves each run to:
   ``diffusion_outputs/<timestamp>/<model_name>/dataset N/run_<k>``.
4. Records every run's fidelity in:
   ``diffusion_outputs/<timestamp>/fidelity_results.jsonl``.
5. Builds one combined plot (mean ± std band per model):
   ``diffusion_outputs/<timestamp>/fidelity_vs_dataset_size.png``.

To regenerate the plot without retraining, call:
    plot_fidelity_vs_dataset_size(r"diffusion_outputs/<timestamp>/fidelity_results.jsonl")
"""

import csv
import os
import json
import numpy as np
import torch
from datetime import datetime

from diffusion_main import main as run_diffusion
from diffusion_pipeline.general_configurations import Config, RunParams
from plot_fidelity import plot_fidelity_vs_dataset_size

ARCHIVE_FILE = os.path.join(os.path.dirname(__file__), "fidelity_archive.jsonl")



def _read_test_fidelity(summary_path):
    if not os.path.exists(summary_path):
        return None
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return summary.get("comprehensive_test_metrics", {}).get("fidelity", {}).get("mean")


def _read_seq_len(data_dir: str, dataset_size: int) -> int | None:
    """
    Return the sequence length (number of diffusion steps + 1) for a cached
    dataset, or None if the file does not exist or has no seq_len in its meta.

    The value is stored in dimension 2 of the compressed-data array, and is
    also written into the 'seq_len' field of the metadata dict saved by
    diffusion_main.
    """
    train_pth = os.path.join(data_dir, f"dataset_{dataset_size}", "train", "data.pth")
    if not os.path.exists(train_pth):
        return None
    try:
        blob = torch.load(train_pth, weights_only=False)
        seq_len = blob.get("meta", {}).get("seq_len")
        if seq_len is None:
            data = blob.get("data")
            if data is not None:
                seq_len = int(data[0].shape[2])
        return int(seq_len) if seq_len is not None else None
    except Exception as e:
        print(f"Warning: could not read seq_len from {train_pth}: {e}")
        return None


def _save_seq_lengths_csv(csv_path: str, seq_lengths: list[dict]) -> None:
    """
    Write (or overwrite) a CSV that records the sequence length for every
    dataset size.  Each row: dataset_size, seq_len, data_dir.
    """
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset_size", "seq_len", "data_dir"])
        writer.writeheader()
        writer.writerows(seq_lengths)
    print(f"Sequence-length table saved to: {csv_path}")


def _append_result(results_file, model_name, dataset_size, test_fidelity,
                   run_dir, run_timestamp, run_idx):
    record = {
        "model_name":    model_name,
        "dataset_size":  int(dataset_size),
        "test_fidelity": float(test_fidelity),
        "run_idx":       int(run_idx),
        "run_dir":       run_dir,
        "run_timestamp": run_timestamp,
    }
    for path in (results_file, ARCHIVE_FILE):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")



def run_multi_dataset(dataset_size_min, dataset_size_max, dataset_points_n,
                      data_dir, model_names, num_runs=3):
    """
    Train every model at every dataset size, repeated ``num_runs`` times.

    The dataset for each size is generated once (on the first run) and shared
    across all subsequent runs for that size — only the model weights differ.

    Args:
        dataset_size_min:  Smallest dataset size.
        dataset_size_max:  Largest dataset size.
        dataset_points_n:  Number of evenly-spaced size points.
        data_dir:          Root directory where per-size datasets are cached.
        model_names:       List of model name strings.
        num_runs:          Number of independent training runs per (model, size).
    """
    if not model_names:
        raise ValueError("model_names must be a non-empty list of model names.")

    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    configs = Config()
    output_path_base = configs.ckpt_dir
    os.makedirs(output_path_base, exist_ok=True)

    dataset_sizes = [
        int(N) for N in np.linspace(dataset_size_min, dataset_size_max, dataset_points_n)
    ]

    results_file = os.path.join(output_path_base, "fidelity_results.jsonl")
    if os.path.exists(results_file):
        os.remove(results_file)

    seq_length_records: list[dict] = []
    seen_sizes: set[int] = set()

    for model_name in model_names:
        for n in dataset_sizes:
            run_fidelities = []

            for run_idx in range(1, num_runs + 1):
                configs = Config()
                params  = RunParams()
                params.data_set_size = n

                configs.data_dir = os.path.join(data_dir, f"dataset_{n}")
                configs.ckpt_dir = os.path.join(
                    output_path_base, model_name, f"dataset_{n}", f"run_{run_idx:02d}"
                )

                print(f"\n{'=' * 62}")
                print(f"  {model_name}  |  dataset={n}  |  run {run_idx}/{num_runs}")
                print(f"{'=' * 62}")

                run_diffusion(run_params=params, config=configs, model_name=model_name)

                summary_path = os.path.join(configs.ckpt_dir, "summary.json")
                test_fid = _read_test_fidelity(summary_path)
                if test_fid is None:
                    print(
                        f"Warning: missing fidelity for {model_name}, "
                        f"size={n}, run {run_idx} at {summary_path}"
                    )
                    continue

                run_fidelities.append(test_fid)
                _append_result(
                    results_file, model_name, n, test_fid,
                    configs.ckpt_dir, run_timestamp, run_idx,
                )

            if n not in seen_sizes:
                seq_len = _read_seq_len(data_dir, n)
                if seq_len is not None:
                    seq_length_records.append({
                        "dataset_size": n,
                        "seq_len":      seq_len,
                        "data_dir":     os.path.abspath(
                            os.path.join(data_dir, f"dataset_{n}")
                        ),
                    })
                    print(f"  seq_len for dataset size {n}: {seq_len}")
                seen_sizes.add(n)

            if run_fidelities:
                mean_f = float(np.mean(run_fidelities))
                std_f  = float(np.std(run_fidelities))
                print(
                    f"\n  >> {model_name} | size={n:>6}: "
                    f"mean={mean_f:.4f}  std={std_f:.4f}  "
                    f"(n={len(run_fidelities)} runs)"
                )

    plot_fidelity_vs_dataset_size(results_file, output_dir=output_path_base)

    if seq_length_records:
        seq_csv = os.path.join(output_path_base, "dataset_seq_lengths.csv")
        _save_seq_lengths_csv(seq_csv, sorted(seq_length_records, key=lambda r: r["dataset_size"]))

    print(f"\nResults archived to: {os.path.abspath(ARCHIVE_FILE)}")


if __name__ == "__main__":
    run_multi_dataset(
        dataset_size_min=1000,
        dataset_size_max=12000,
        dataset_points_n=10,
        data_dir="multi_dataset_fresh_saved",
        model_names=["UnetAttentionEnhanced", "VisionTransformer"],
        num_runs=5,
    )

