import math
import torch


def _infer_dim_from_compact_size(compact_size: int) -> int:
    n = int(math.isqrt(compact_size))
    if n * n != compact_size:
        raise ValueError(f"Compact size must be a perfect square, got {compact_size}")
    return n


def pack_full_to_compact(full: torch.Tensor) -> torch.Tensor:
    """
    Convert full complex matrix representation [B, 2, N, N] into compact [B, N^2].
    Layout:
      [upper_real(i<j), upper_imag(i<j), diagonal_real]
    """
    if full.ndim != 4 or full.shape[1] != 2 or full.shape[-1] != full.shape[-2]:
        raise ValueError(f"Expected [B, 2, N, N], got {tuple(full.shape)}")

    bsz, _, n, _ = full.shape
    tri_i, tri_j = torch.triu_indices(n, n, offset=1, device=full.device)
    upper_real = full[:, 0, tri_i, tri_j]
    upper_imag = full[:, 1, tri_i, tri_j]
    diag_real = torch.diagonal(full[:, 0], dim1=-2, dim2=-1)
    return torch.cat([upper_real, upper_imag, diag_real], dim=1).reshape(bsz, n * n)


def unpack_compact_to_full(compact: torch.Tensor) -> torch.Tensor:
    """
    Convert compact [B, N^2] (or [B, 1, N, N]) into Hermitian full [B, 2, N, N].
    Diagonal is forced to be real and imaginary diagonal set to 0.
    """
    if compact.ndim == 4:
        if compact.shape[1] != 1:
            raise ValueError(f"4D compact tensor must have channel=1, got {tuple(compact.shape)}")
        compact = compact.flatten(start_dim=1)
    elif compact.ndim != 2:
        raise ValueError(f"Expected [B, N^2] or [B, 1, N, N], got {tuple(compact.shape)}")

    bsz, compact_size = compact.shape
    n = _infer_dim_from_compact_size(compact_size)
    tri_count = n * (n - 1) // 2

    upper_real = compact[:, :tri_count]
    upper_imag = compact[:, tri_count:2 * tri_count]
    diag_real = compact[:, 2 * tri_count:]
    if diag_real.shape[1] != n:
        raise ValueError(f"Invalid compact layout for N={n}, got diag width={diag_real.shape[1]}")

    real = torch.zeros((bsz, n, n), dtype=compact.dtype, device=compact.device)
    imag = torch.zeros((bsz, n, n), dtype=compact.dtype, device=compact.device)

    tri_i, tri_j = torch.triu_indices(n, n, offset=1, device=compact.device)
    real[:, tri_i, tri_j] = upper_real
    imag[:, tri_i, tri_j] = upper_imag

    real[:, tri_j, tri_i] = upper_real
    imag[:, tri_j, tri_i] = -upper_imag

    diag_idx = torch.arange(n, device=compact.device)
    real[:, diag_idx, diag_idx] = diag_real
    imag[:, diag_idx, diag_idx] = 0.0

    return torch.stack([real, imag], dim=1)
