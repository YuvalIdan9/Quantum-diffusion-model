import torch

import numpy as np
from data_class import batch_vector_2_matrix
from visualization import compute_fidelity_sequence_2d




def compute_pure_state_fidelity(pred, target, d, return_last_avg=False):
    B, T, F = pred.shape
    pred_mat = batch_vector_2_matrix(pred, d, keep_sequence_dim=True)
    target_mat = batch_vector_2_matrix(target, d, keep_sequence_dim=True)

    pred_c = pred_mat.to("cpu")
    target_c = target_mat.to("cpu")

    pred_c_flat = pred_c.reshape(B, T, -1)
    target_c_flat = target_c.reshape(B, T, -1)

    conj_pred = torch.conj(pred_c_flat)
    numerator = torch.abs((conj_pred * target_c_flat).sum(-1)) ** 2
    norm_pred = torch.sum(torch.abs(pred_c_flat) ** 2, dim=-1)
    norm_target = torch.sum(torch.abs(target_c_flat) ** 2, dim=-1)
    denominator = norm_pred * norm_target

    fidelity = numerator / denominator

    if return_last_avg:
        return fidelity[:, -1].mean().item()
    else:
        return fidelity.mean().item()


def to_complex(t: torch.Tensor) -> torch.Tensor:
    """
    Converts tensor with shape [..., 2, H, W] (real, imag) to complex tensor [..., H, W]
    """
    return torch.complex(t[..., 0, :, :], t[..., 1, :, :])


def variation_loss(pred: torch.Tensor) -> torch.Tensor:
    """
    Encourages variation over time between predicted density matrices.

    Args:
        pred: Tensor of shape [B, T, 2, H, W] with last dim as (real, imag)
    Returns:
        Scalar reward (higher when frames vary more)
    """
    diffs = pred[:, 1:, ...] - pred[:, :-1, ...]
    return -torch.mean(diffs ** 2)


def trace_penalty(pred: torch.Tensor) -> torch.Tensor:
    """
    Penalizes deviation from Tr(ρ) = 1 for predicted density matrices.

    Args:
        pred: Tensor of shape [B, T, 2, H, W] with real/imag channels.

    Returns:
        Scalar penalty loss (0 if all traces ≈ 1)
    """
    pred_c = to_complex(pred)
    diagonals = torch.diagonal(pred_c, dim1=-2, dim2=-1)
    trace = diagonals.sum(dim=-1).real
    return torch.mean((trace - 1.0) ** 2)




def combined_loss(pred: torch.Tensor, target: torch.Tensor, params) -> torch.Tensor:
    """
    Combined loss for quantum matrix prediction.
    Includes:
    - MSE loss
    - Fidelity loss (1 - F)
    - Variation reward (rewarded, so subtracted)
    - Trace penalty (Tr ≈ 1)
    """

    mse_last_seq = torch.nn.functional.mse_loss(pred, target)

    var_loss = variation_loss(pred)

    return params.mse_w * mse_last_seq + params.var_w * var_loss




def compute_fidelity_sequence_2d_batched(pred, target):
    B, T, H, W = pred.shape
    fidelities = torch.zeros(B, T, device=pred.device, dtype=torch.float32)

    for t in range(T):
        A = pred[:, t]
        B_t = target[:, t]

        numerator = torch.abs(torch.sum(torch.conj(A) * B_t, dim=[1, 2])) ** 2
        denominator = torch.sum(torch.abs(A) ** 2, dim=[1, 2]) * torch.sum(torch.abs(B_t) ** 2, dim=[1, 2])
        fidelity = numerator / denominator
        fidelities[:, t] = fidelity.real

    return fidelities
