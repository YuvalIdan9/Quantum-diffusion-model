import uuid
import os

import torch
import matplotlib.pyplot as plt
from data_class import batch_vector_2_matrix
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sigma_x = torch.tensor([[0, 1], [1, 0]], dtype=torch.cfloat, device=device)
sigma_y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.cfloat, device=device)
sigma_z = torch.tensor([[1, 0], [0, -1]], dtype=torch.cfloat, device=device)

pauli_vec = torch.stack([sigma_x, sigma_y, sigma_z])


def matrix_to_bloch(U):
    proj = U @ torch.tensor([[1, 0], [0, 0]], dtype=torch.cfloat, device=device) @ U.conj().T
    return torch.real(torch.stack([torch.trace(proj @ p) for p in pauli_vec]))


def sequence_to_bloch_vectors(sequence):
    sequence_length, d, _, _ = sequence.shape
    bloch_sequence = torch.zeros(sequence_length, d, 3)
    for t in range(sequence_length):
        for i in range(d):
            bloch_sequence[t, i] = matrix_to_bloch(sequence[t, i])
    return bloch_sequence


def plot_qbit_graphs(prediction_matrices, target_matrices, save_path=None, config=None):
    """Plot Bloch vector trajectories of predicted and target quantum processes."""
    pred_bloch = sequence_to_bloch_vectors(prediction_matrices)
    targ_bloch = sequence_to_bloch_vectors(target_matrices)

    sequence_len, d, _ = pred_bloch.shape
    fig, axes = plt.subplots(d, 3, figsize=(12, 3 * d), squeeze=False)
    labels = ["x", "y", "z"]

    for i in range(d):
        for j in range(3):
            ax = axes[i, j]
            ax.plot(range(sequence_len), targ_bloch[:, i, j], label="Target", color="blue")
            ax.plot(range(sequence_len), pred_bloch[:, i, j], label="Prediction", color="orange")
            ax.set_ylim(-1.1, 1.1)
            ax.set_title(f"Qubit {i}, {labels[j]}-axis")
            ax.set_xlabel("Timestep")
            ax.set_ylabel(f"Bloch {labels[j]}")
            if i == 0 and j == 0:
                ax.legend()

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    else:
        plt.show()

    if config and config.wandb_init:
        config.wandb_init.log({f"Qbit differences (pred and target)/{uuid.uuid4().hex}": fig})

    plt.close()


def kron_product_sequence(seq_matrices):
    sequence_length, d, _, _ = seq_matrices.shape
    kron_magnitudes = []
    for t in range(sequence_length):
        kron_result = seq_matrices[t, 0]
        for i in range(1, d):
            kron_result = torch.kron(kron_result, seq_matrices[t, i])
        magnitude = torch.abs(kron_result).cpu().numpy()
        kron_magnitudes.append(magnitude)
    return kron_magnitudes


def compute_fidelity_sequence(pred, target):
    sequence_length, d, _, _ = pred.shape
    fidelities = []
    for t in range(sequence_length):
        F_t = 0
        for i in range(d):
            A = pred[t, i]
            B = target[t, i]
            inner_product = torch.trace(A.conj().T @ B)
            F_t += torch.abs(inner_product) ** 2
        F_t /= d
        fidelities.append(F_t.item())
    return fidelities


def compute_fidelity_sequence_2d(pred, target):
    sequence_length, H, W = pred.shape
    fidelities = []
    for t in range(sequence_length):
        A = pred[t]
        B = target[-1]
        numerator = torch.abs(torch.sum(torch.conj(A) * B)) ** 2
        denominator = torch.sum(torch.abs(A) ** 2) * torch.sum(torch.abs(B) ** 2)
        fidelity = numerator / denominator
        fidelities.append(fidelity.item())
    return fidelities


def plot_pred_target_matrix_seq(prediction_matrices, target_matrices, save_path=None, cmap="viridis",
                                config=None, params=None):
    pred_mats_c = batch_vector_2_matrix(prediction_matrices.unsqueeze(0), params.d, keep_sequence_dim=True)[0]
    target_mats_c = batch_vector_2_matrix(target_matrices.unsqueeze(0), params.d, keep_sequence_dim=True)[0]

    pred_mats_c, target_mats_c = pred_mats_c.to("cpu"), target_mats_c.to("cpu")
    fidelities = compute_fidelity_sequence(pred_mats_c, target_mats_c)

    pred_mats_c = kron_product_sequence(pred_mats_c)
    target_mats_c = kron_product_sequence(target_mats_c)

    sequence_len = len(target_mats_c)
    all_mags = np.concatenate([np.abs(target_mats_c), np.abs(pred_mats_c)])
    vmin, vmax = 0, np.max(all_mags)

    fig = plt.figure(figsize=(4 * sequence_len, 10))
    gs = fig.add_gridspec(3, sequence_len)

    for t in range(sequence_len):
        ax_target = fig.add_subplot(gs[0, t])
        ax_pred = fig.add_subplot(gs[1, t])

        ax_target.imshow(np.abs(target_mats_c[t]), cmap=cmap, vmin=vmin, vmax=vmax)
        ax_pred.imshow(np.abs(pred_mats_c[t]), cmap=cmap, vmin=vmin, vmax=vmax)

        mat_title_font_size = 24
        ax_target.set_title(f"Target t={t}", fontsize=mat_title_font_size)
        ax_pred.set_title(f"Prediction t={t}", fontsize=mat_title_font_size)
        ax_target.axis('off')
        ax_pred.axis('off')

    fid_graph_fontsize = 24
    ax_fidelity = fig.add_subplot(gs[2, :])
    ax_fidelity.plot(range(sequence_len), fidelities, marker='o', color='tab:blue', linestyle='-')
    ax_fidelity.set_title(f"Per-timestep Fidelity; Average Fidelity {np.mean(fidelities):.3}", fontsize=35)
    ax_fidelity.set_xlabel("Timestep", fontsize=fid_graph_fontsize)
    ax_fidelity.set_ylabel("Fidelity", fontsize=fid_graph_fontsize)
    ax_fidelity.set_ylim(0, 1)
    ax_fidelity.grid(True, linestyle='--', alpha=0.6)

    for i, fidelity in enumerate(fidelities):
        ax_fidelity.text(i, fidelity + 0.02, f"{fidelity:.2f}", ha='center', va='bottom', fontsize=22)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    else:
        plt.show()

    if config and config.wandb_init:
        config.wandb_init.log({f"Matrix Sequence (Pred vs Target)/{uuid.uuid4().hex}": fig})
        print("uploaded fig to Weight and Biases")

    plt.close()

