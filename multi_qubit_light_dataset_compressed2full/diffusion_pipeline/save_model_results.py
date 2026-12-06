
import statistics
from dataclasses import asdict, is_dataclass
from datetime import datetime, timedelta
from typing import Dict, Any, List
import time

import csv
import json
import matplotlib.pyplot as plt
import numbers
import numpy as np
import os
import pathlib
import torch
import uuid
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from diffusion_pipeline.engine_denoise import compute_pure_state_fidelity, complex_psnr


def save_history_results(result, outdir):
    os.makedirs(outdir, exist_ok=True)
    history = result.get("history", [])
    if not history:
        print("No history found.")
        return
    keys = sorted(history[0].keys())
    csv_path = os.path.join(outdir, "history.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(history)
    print(f"Saved history.csv → {csv_path}")


def _dotpath(obj):
    return f"{obj.__module__}.{getattr(obj, '__qualname__', getattr(obj, '__name__', str(obj)))}"


def _to_serializable(x):
    if is_dataclass(x):
        return _to_serializable(asdict(x))
    if isinstance(x, dict):
        return {str(k): _to_serializable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_serializable(v) for v in x]
    if isinstance(x, torch.device):
        return str(x)
    if callable(x):
        return _dotpath(x)
    if isinstance(x, (pathlib.Path, uuid.UUID)):
        return str(x)
    if isinstance(x, (numbers.Number, str, bool)) or x is None:
        return x
    return str(x)


def save_run_metadata(engine, outdir):
    payload = {
        "Model Name": engine.model.__class__.__name__,
        "configuration": _to_serializable(engine.configuration),
        "run_parameters": _to_serializable(engine.run_parameters),
        "meta": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "engine_class": engine.__class__.__name__,
        },
    }
    with open(os.path.join(outdir, "run_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def load_run_metadata(path, ConfigCls, RunParamsCls, fallback_criterion=None):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cfg_kwargs = dict(data.get("configuration", {}))
    rp_kwargs = dict(data.get("run_parameters", {}))
    crit = rp_kwargs.get("criterion", None)
    if isinstance(crit, str):
        name = crit.split(".")[-1]
        rp_kwargs["criterion"] = globals().get(name, fallback_criterion)
    return ConfigCls(**cfg_kwargs), RunParamsCls(**rp_kwargs)


def compute_comprehensive_test_metrics(
    engine,
    test_loader: DataLoader,
    data_range: float = 1.0,
    use_ema: bool = True
) -> Dict[str, Any]:
    """
    Compute comprehensive test metrics including:
    - Fidelity statistics (mean, std, min, max, percentiles)
    - L1, L2, PSNR metrics
    - Inference time per sample
    - Per-sample fidelity distribution

    Args:
        engine: DenoiseEngine instance
        test_loader: Test data loader
        data_range: Data range for PSNR calculation
        use_ema: Whether to use EMA weights for evaluation

    Returns:
        Dictionary with comprehensive test metrics
    """
    engine.model.eval()

    if use_ema and engine.ema is not None:
        backup = {n: p.data.clone() for n, p in engine.model.named_parameters()}
        engine.ema.copy_to(engine.model)

    all_fidelities: List[float] = []
    all_inference_times: List[float] = []
    running_l1, running_l2, running_psnr = 0.0, 0.0, 0.0
    n_samples = 0

    print("\nComputing comprehensive test metrics...")
    pbar = tqdm(test_loader, desc="Evaluating test set", leave=True)

    with torch.no_grad():
        for batch in pbar:
            noisy = batch["noisy"].to(engine.cfg.device)
            clean = batch["clean"].to(engine.cfg.device)

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start_time = time.perf_counter()

            pred = engine.predict_batch(noisy)

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end_time = time.perf_counter()

            batch_inference_time = end_time - start_time
            batch_size = noisy.size(0)
            per_sample_time = batch_inference_time / batch_size

            fidelities = compute_pure_state_fidelity(pred, clean, get_avg=False)
            if isinstance(fidelities, torch.Tensor):
                fidelities = fidelities.cpu().numpy()
            else:
                fidelities = np.array([fidelities])

            all_fidelities.extend(fidelities.tolist())
            all_inference_times.extend([per_sample_time] * batch_size)

            l1 = torch.mean(torch.abs(pred - clean)).item()
            l2 = torch.mean((pred - clean) ** 2).item()
            psnr = complex_psnr(pred, clean, data_range)

            running_l1 += l1 * batch_size
            running_l2 += l2 * batch_size
            running_psnr += psnr * batch_size
            n_samples += batch_size

            pbar.set_postfix({
                "Fidelity": f"{np.mean(fidelities):.4f}",
                "L1": f"{l1:.4f}"
            })

    if use_ema and engine.ema is not None:
        for n, p in engine.model.named_parameters():
            p.data.copy_(backup[n])

    fidelities_array = np.array(all_fidelities)
    inference_times_array = np.array(all_inference_times)

    metrics = {
        "n_samples": n_samples,
        "fidelity": {
            "mean": float(np.mean(fidelities_array)),
            "std": float(np.std(fidelities_array)),
            "min": float(np.min(fidelities_array)),
            "max": float(np.max(fidelities_array)),
            "median": float(np.median(fidelities_array)),
            "percentile_25": float(np.percentile(fidelities_array, 25)),
            "percentile_75": float(np.percentile(fidelities_array, 75)),
            "percentile_90": float(np.percentile(fidelities_array, 90)),
            "percentile_95": float(np.percentile(fidelities_array, 95)),
            "percentile_99": float(np.percentile(fidelities_array, 99)),
            "samples_above_0.9": int(np.sum(fidelities_array > 0.9)),
            "samples_above_0.95": int(np.sum(fidelities_array > 0.95)),
            "samples_above_0.99": int(np.sum(fidelities_array > 0.99)),
        },
        "l1": running_l1 / max(n_samples, 1),
        "l2": running_l2 / max(n_samples, 1),
        "psnr": running_psnr / max(n_samples, 1),
        "inference_time": {
            "per_sample_mean_seconds": float(np.mean(inference_times_array)),
            "per_sample_std_seconds": float(np.std(inference_times_array)),
            "per_sample_median_seconds": float(np.median(inference_times_array)),
            "per_sample_min_seconds": float(np.min(inference_times_array)),
            "per_sample_max_seconds": float(np.max(inference_times_array)),
            "total_seconds": float(np.sum(inference_times_array)),
            "samples_per_second": float(n_samples / np.sum(inference_times_array)) if np.sum(inference_times_array) > 0 else 0.0,
        },
        "raw_fidelities": all_fidelities,
    }

    print(f"\n✓ Test Metrics Summary:")
    print(f"  Fidelity: {metrics['fidelity']['mean']:.4f} ± {metrics['fidelity']['std']:.4f}")
    print(f"  Median Fidelity: {metrics['fidelity']['median']:.4f}")
    print(f"  Min/Max Fidelity: {metrics['fidelity']['min']:.4f} / {metrics['fidelity']['max']:.4f}")
    print(f"  Samples > 0.95: {metrics['fidelity']['samples_above_0.95']}/{n_samples} ({100*metrics['fidelity']['samples_above_0.95']/n_samples:.1f}%)")
    print(f"  Inference time: {metrics['inference_time']['per_sample_mean_seconds']*1000:.2f} ms/sample")
    print(f"  Throughput: {metrics['inference_time']['samples_per_second']:.2f} samples/second")

    return metrics


def save_test_results(result: Dict[str, Any], outdir: str, comprehensive_test_metrics: Dict[str, Any] = None) -> None:
    os.makedirs(outdir, exist_ok=True)

    train_time = result.get("train_time")
    epoch_times = result.get("train_time_per_epoch") or []
    test_metrics = result.get("test_metrics_best") or None

    epoch_stats = None
    if epoch_times:
        mean = float(statistics.mean(epoch_times))
        std = float(statistics.pstdev(epoch_times))
        epoch_stats = {
            "num_epochs": len(epoch_times),
            "time_per_epoch_mean_seconds": mean,
            "time_per_epoch_std_seconds": std,
        }

    train_time_block = None
    if train_time is not None:
        train_time_block = {
            "seconds": float(train_time),
            "readable": str(timedelta(seconds=float(train_time))),
        }

    payload = {
        "best_epoch": result.get("best_epoch"),
        "best_val_fidelity": result.get("best_val_fidelity"),
        "total_train_time": train_time_block,
        "epoch_time_stats": epoch_stats,
        "test_metrics": test_metrics,
    }

    if comprehensive_test_metrics is not None:
        raw_fidelities = comprehensive_test_metrics.pop("raw_fidelities", [])

        payload["comprehensive_test_metrics"] = comprehensive_test_metrics

        if raw_fidelities:
            fidelities_csv_path = os.path.join(outdir, "test_fidelities_per_sample.csv")
            with open(fidelities_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["sample_index", "fidelity"])
                for idx, fid in enumerate(raw_fidelities):
                    writer.writerow([idx, fid])
            print(f"Saved test_fidelities_per_sample.csv → {fidelities_csv_path}")

            try:
                import matplotlib.patheffects as _pe
                from matplotlib.lines import Line2D as _Line2D

                fidelities_array = np.asarray(raw_fidelities, dtype=float)
                if fidelities_array.size > 1 and np.ptp(fidelities_array) > 0:
                    bin_edges = np.histogram_bin_edges(fidelities_array, bins="fd")
                    if len(bin_edges) < 12 or len(bin_edges) > 81:
                        bin_edges = np.linspace(fidelities_array.min(), fidelities_array.max(), 41)
                else:
                    center = float(fidelities_array[0])
                    bin_edges = np.linspace(center - 0.01, center + 0.01, 11)

                mean_fidelity = float(np.mean(fidelities_array))
                median_fidelity = float(np.median(fidelities_array))
                std_fidelity = float(np.std(fidelities_array))

                with plt.rc_context({
                    "figure.facecolor": "white",
                    "axes.facecolor": "white",
                    "axes.edgecolor": "#222222",
                    "axes.labelcolor": "#222222",
                    "xtick.color": "#222222",
                    "ytick.color": "#222222",
                    "font.family": "serif",
                    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
                    "mathtext.fontset": "dejavuserif",
                    "font.size": 11,
                    "axes.labelsize": 12,
                    "legend.fontsize": 10,
                    "xtick.labelsize": 10,
                    "ytick.labelsize": 10,
                    "axes.linewidth": 0.9,
                    "xtick.direction": "out",
                    "ytick.direction": "out",
                    "savefig.dpi": 600,
                    "pdf.fonttype": 42,
                    "ps.fonttype": 42,
                }):
                    fig, ax = plt.subplots(1, 1, figsize=(5.4, 3.6), constrained_layout=True)
                    fig.patch.set_facecolor("white")
                    ax.set_facecolor("white")

                    counts, _, patches = ax.hist(
                        fidelities_array,
                        bins=bin_edges,
                        edgecolor="white",
                        linewidth=0.5,
                        zorder=2,
                    )

                    cmap = plt.get_cmap("Greys")
                    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                    c_min, c_max = float(centers.min()), float(centers.max())
                    if c_max > c_min:
                        normed = (centers - c_min) / (c_max - c_min)
                    else:
                        normed = np.full_like(centers, 0.5)
                    bar_colors = cmap(0.3 + 0.6 * normed)
                    for patch, color in zip(patches, bar_colors):
                        patch.set_facecolor(color)

                    y_top = float(counts.max()) * 1.18 if counts.size and counts.max() > 0 else 1.0
                    ax.set_ylim(0, y_top)

                    halo = [_pe.Stroke(linewidth=3.6, foreground="white"), _pe.Normal()]
                    ax.axvline(
                        mean_fidelity, color="#1F4E79", linestyle="--",
                        linewidth=1.8, zorder=5, path_effects=halo,
                    )
                    ax.axvline(
                        median_fidelity, color="#B6202C", linestyle="-.",
                        linewidth=1.8, zorder=5, path_effects=halo,
                    )

                    ax.set_xlabel("Fidelity")
                    ax.set_ylabel("Count")
                    ax.grid(True, axis="y", alpha=0.25, linestyle="--", linewidth=0.7, zorder=0)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.set_axisbelow(True)
                    ax.margins(x=0.02)

                    legend = ax.legend(
                        handles=[
                            _Line2D([0], [0], color="#1F4E79", linestyle="--", linewidth=1.8,
                                    label=f"Mean $= {mean_fidelity:.4f}$"),
                            _Line2D([0], [0], color="#B6202C", linestyle="-.", linewidth=1.8,
                                    label=f"Median $= {median_fidelity:.4f}$"),
                            _Line2D([0], [0], color="none",
                                    label=f"$n = {fidelities_array.size}$"),
                            _Line2D([0], [0], color="none",
                                    label=f"$\\sigma = {std_fidelity:.4f}$"),
                        ],
                        loc="upper left",
                        frameon=True,
                        framealpha=0.95,
                        edgecolor="0.85",
                        handlelength=2.2,
                        handletextpad=0.7,
                        borderpad=0.6,
                        labelspacing=0.45,
                    )
                    legend.get_frame().set_linewidth(0.8)
                    legend.set_zorder(10)

                    histogram_path = os.path.join(outdir, "test_fidelity_histogram.png")
                    histogram_pdf_path = os.path.join(outdir, "test_fidelity_histogram.pdf")
                    fig.savefig(histogram_path, dpi=600, bbox_inches="tight", facecolor="white")
                    fig.savefig(histogram_pdf_path, bbox_inches="tight", facecolor="white")
                    plt.close(fig)
                print(f"Saved test_fidelity_histogram.png → {histogram_path}")
                print(f"Saved test_fidelity_histogram.pdf → {histogram_pdf_path}")
            except Exception as e:
                print(f"Warning: Could not create histogram: {e}")

    summary_path = os.path.join(outdir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved summary.json → {summary_path}")


def visualize_and_save(result, engine, train_loader, val_loader, test_loader, n=5, outdir="diffusion_outputs"):
    os.makedirs(outdir, exist_ok=True)
    save_run_metadata(engine, outdir)
    save_history_results(result, outdir)
    engine.save_checkpoint(epoch=-1, val_metrics=None, path_=outdir)

    comprehensive_test_metrics = compute_comprehensive_test_metrics(
        engine=engine,
        test_loader=test_loader,
        data_range=engine.cfg.data_range_for_psnr,
        use_ema=True
    )

    save_test_results(result, outdir, comprehensive_test_metrics=comprehensive_test_metrics)

    hist = result.get("history", [])
    if len(hist) > 0:
        epochs = [h["epoch"] for h in hist]
        train_l1 = [h["train_l1"] for h in hist]
        val_l1 = [h["val_l1"] for h in hist]
        train_psnr = [h["train_psnr"] for h in hist]
        val_psnr = [h["val_psnr"] for h in hist]
        train_fidelity = [h.get("train_fidelity", 0) for h in hist]
        val_fidelity = [h.get("val_fidelity", 0) for h in hist]

        fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)

        axs[0].plot(epochs, train_l1, label="Train", linewidth=2, color="#2E86AB")
        axs[0].plot(epochs, val_l1, label="Val", linewidth=2, color="#A23B72")
        axs[0].set_title("L1 Loss", fontsize=14, fontweight="bold")
        axs[0].set_xlabel("Epoch", fontsize=12)
        axs[0].set_ylabel("Loss", fontsize=12)
        axs[0].legend(frameon=True, shadow=True)
        axs[0].grid(True, alpha=0.3, linestyle="--")

        axs[1].plot(epochs, train_psnr, label="Train", linewidth=2, color="#2E86AB")
        axs[1].plot(epochs, val_psnr, label="Val", linewidth=2, color="#A23B72")
        axs[1].set_title("PSNR", fontsize=14, fontweight="bold")
        axs[1].set_xlabel("Epoch", fontsize=12)
        axs[1].set_ylabel("PSNR (dB)", fontsize=12)
        axs[1].legend(frameon=True, shadow=True)
        axs[1].grid(True, alpha=0.3, linestyle="--")

        axs[2].plot(epochs, train_fidelity, label="Train", linewidth=2, color="#2E86AB")
        axs[2].plot(epochs, val_fidelity, label="Val", linewidth=2, color="#A23B72")
        axs[2].set_title("Fidelity", fontsize=14, fontweight="bold")
        axs[2].set_xlabel("Epoch", fontsize=12)
        axs[2].set_ylabel("Fidelity", fontsize=12)
        axs[2].legend(frameon=True, shadow=True)
        axs[2].grid(True, alpha=0.3, linestyle="--")
        axs[2].set_ylim([0, 1])

        fig.savefig(os.path.join(outdir, "training_curves.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    def to_mag(img: torch.Tensor) -> torch.Tensor:
        """
        Compute magnitude from complex representation.
        Handles both [2, H, W] and [2*d, 2, 2] formats.
        """
        if img.shape[0] == 2:
            return torch.sqrt(torch.clamp(img[0] ** 2 + img[1] ** 2, min=1e-20))
        else:
            channels = img.shape[0]
            d = channels // 2
            real_parts = img[:d]
            imag_parts = img[d:]


            mags = []
            for i in range(d):
                mag = torch.sqrt(torch.clamp(real_parts[i] ** 2 + imag_parts[i] ** 2, min=1e-20))
                mags.append(mag)

            grid_size = int(np.ceil(np.sqrt(d)))
            grid = torch.zeros(grid_size * 2, grid_size * 2)

            for i in range(d):
                row = i // grid_size
                col = i % grid_size
                grid[row*2:(row+1)*2, col*2:(col+1)*2] = mags[i]

            return grid

    with torch.no_grad():
        for loader_name, loader in [("test", test_loader), ("val", val_loader), ("train", train_loader)]:
            try:
                batch = next(iter(loader))
            except StopIteration:
                continue

            noisy = batch["noisy"][:n].to(engine.cfg.device)
            clean = batch["clean"][:n].to(engine.cfg.device)
            pred = engine.predict_batch(noisy)

            fids = compute_pure_state_fidelity(pred, clean, get_avg=False).detach().cpu().numpy()

            b = noisy.size(0)
            for i in range(b):
                nm = to_mag(noisy[i].cpu()).numpy()
                pm = to_mag(pred[i].cpu()).numpy()
                cm = to_mag(clean[i].cpu()).numpy()

                fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)

                im0 = axs[0].imshow(nm, cmap="magma", interpolation="nearest")
                axs[0].set_title("Noisy Input (Compressed)", fontsize=12, fontweight="bold")
                axs[0].axis("off")
                plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

                im1 = axs[1].imshow(pm, cmap="magma", interpolation="nearest")
                axs[1].set_title(f"Prediction (Full)\nFidelity: {fids[i]:.4f}", fontsize=12, fontweight="bold")
                axs[1].axis("off")
                plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

                im2 = axs[2].imshow(cm, cmap="magma", interpolation="nearest")
                axs[2].set_title("Ground Truth (Full)", fontsize=12, fontweight="bold")
                axs[2].axis("off")
                plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

                fig.savefig(os.path.join(outdir, f"{loader_name}_sample_{i}.png"), dpi=200, bbox_inches="tight")
                plt.close(fig)

                if noisy.shape[1] > 2 and noisy.shape[-1] == 2:
                    channels = noisy.shape[1]
                    d = channels // 2

                    noisy_tensor = noisy[i].cpu()

                    real_parts = noisy_tensor[:d]
                    imag_parts = noisy_tensor[d:]

                    fig, axs = plt.subplots(1, d, figsize=(3*d, 3), constrained_layout=True)
                    if d == 1:
                        axs = [axs]

                    for j in range(d):
                        noisy_mag = torch.sqrt(torch.clamp(real_parts[j]**2 + imag_parts[j]**2, min=1e-20)).numpy()

                        im_noisy = axs[j].imshow(noisy_mag, cmap="magma", interpolation="nearest", vmin=0, vmax=1)
                        axs[j].set_title(f"Local Matrix {j+1}", fontsize=10, fontweight="bold")
                        axs[j].set_xticks([0, 1])
                        axs[j].set_yticks([0, 1])
                        plt.colorbar(im_noisy, ax=axs[j], fraction=0.046, pad=0.04)

                    fig.suptitle(f"Individual Local Density Matrices from Noisy Input (d={d})",
                                fontsize=14, fontweight="bold")
                    fig.savefig(os.path.join(outdir, f"{loader_name}_sample_{i}_input_local_matrices.png"),
                               dpi=200, bbox_inches="tight")
                    plt.close(fig)

                if i + 1 >= n:
                    break
