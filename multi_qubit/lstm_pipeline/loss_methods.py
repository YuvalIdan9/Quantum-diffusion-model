import torch
from lstm_pipeline.data_class import batch_vector_2_matrix
from lstm_pipeline.MatrixDataset import reconstruct_from_flattened
import numpy as np
from lstm_pipeline.MatrixDataset import reconstruct_from_flattened, flat
from lstm_pipeline.visualization import compute_fidelity_sequence_2d


def compute_pure_state_fidelity(pred, target, return_last_avg=False):
    """
    Computes the fidelity (squared cosine similarity) between sequences of pure quantum states,
    where the input tensors are flattened representations of complex matrices.

    Args:
        pred (Tensor): [B, T, 2*H*W] or [T, 2*H*W] flattened complex state predictions.
        target (Tensor): Same shape as pred. Ground truth complex states.
        return_last_avg (bool): If True, returns average fidelity of last time step only.

    Returns:
        float: Average fidelity over batch and time (or only last time step if return_last_avg=True).
    """
    pred_mat = reconstruct_from_flattened(pred)
    target_mat = reconstruct_from_flattened(target)
    pred_mat, target_mat = pred_mat.to("cpu"), target_mat.to("cpu")

    if pred_mat.dim() == 4:
        pred_mat = pred_mat.unsqueeze(1)
        target_mat = target_mat.unsqueeze(1)

    pred_c = torch.complex(pred_mat[0], pred_mat[1])
    target_c = torch.complex(target_mat[0], target_mat[1])

    B, T, H, W = pred_c.shape

    conj_pred = torch.conj(pred_c)
    numerator = torch.abs((conj_pred * target_c).reshape(B, T, -1).sum(-1)) ** 2
    norm_pred = torch.sum(torch.abs(pred_c) ** 2, dim=(-2, -1))
    norm_target = torch.sum(torch.abs(target_c) ** 2, dim=(-2, -1))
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
    diffs = torch.abs(pred[:, 1:, ...] - pred[:, :-1, ...])
    return torch.mean(diffs)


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



def combined_loss(pred: torch.Tensor, target: torch.Tensor,
                  mse_weight=1.0,
                  variation_weight=0.1,
                  fidelity_weight=1.0,
                  trace_weight=0.1) -> torch.Tensor:
    """
    Combined loss for quantum matrix prediction.
    Includes:
    - MSE loss
    - Fidelity loss (1 - F)
    - Variation reward (rewarded, so subtracted)
    - Trace penalty (Tr ≈ 1)
    """
    pred_recon = reconstruct_from_flattened(pred)
    target_recon = reconstruct_from_flattened(target)
    pred_c = pred_recon[0] + 1.0j * pred_recon[1]
    target_c = target_recon[0] + 1.0j * target_recon[1]
    t_ct = torch.transpose(torch.conj(target_c), -2, -1)
    t_cc = torch.stack([t_ct.real, t_ct.imag], dim=0)
    t_con_f = flat(t_cc)
    mse_seq = torch.nn.functional.mse_loss(pred, target, 1)
    mse_seq2 = torch.nn.functional.mse_loss(pred, t_con_f, 2)
    norm = torch.abs(1- torch.sum(pred_c,dim = [1,2]).mean().real)
    var_loss = variation_loss(pred)

    return   mse_weight * mse_seq + variation_weight * mse_seq2



def fid(pred, target):

    numerator = torch.abs(torch.sum(torch.conj(pred) * target, dim=[1, 2]))
    denominator = torch.sqrt(torch.sum(torch.abs(pred) ** 2, dim=[1, 2]) * torch.sum(torch.abs(target) ** 2, dim=[1, 2]))
    fidelity = numerator / denominator
    fidelities = fidelity.real

    return torch.sqrt(torch.abs(1 - fidelities))
