
from torch.utils.data import Dataset
import os
import torch
import matplotlib.pyplot as plt


class MatrixDataset(Dataset):
    def __init__(self, X):

        real, imag = X[0], X[1]

        real_flat = (torch.as_tensor(real, dtype=torch.float32)
                     .reshape((real.shape[0], real.shape[1], real.shape[2] * real.shape[3])))

        imag_flat = (torch.as_tensor(imag, dtype=torch.float32)
                     .reshape((imag.shape[0], imag.shape[1], imag.shape[2] * imag.shape[3])))

        X_new = torch.cat([real_flat, imag_flat], dim=2)
        self.X = X_new.flip(1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x_seq = self.X[idx]

        X_input = x_seq[:-1]
        Y_target = x_seq[1:]

        return X_input, Y_target

def flat(X):
    real, imag = X[0], X[1]

    real_flat = (torch.as_tensor(real, dtype=torch.float32)
                 .reshape((real.shape[0], real.shape[1], real.shape[2] * real.shape[3])))

    imag_flat = (torch.as_tensor(imag, dtype=torch.float32)
                 .reshape((imag.shape[0], imag.shape[1], imag.shape[2] * imag.shape[3])))

    X_new = torch.cat([real_flat, imag_flat], dim=2)
    X = X_new.flip(1)

    return  X

def reconstruct_from_flattened(flattened_tensor):
    """
    Reconstructs real and imaginary parts from a flattened tensor into separate 2D matrices.

    Args:
        flattened_tensor (Tensor): A tensor of shape [Batch, Seq, 2 * H * W] or [Seq, 2 * H * W],
                                   where the first half along the last dimension is the real part
                                   and the second half is the imaginary part of a matrix.

    Returns:
        Tensor: A tensor of shape [2, Batch, Seq, H, W] (or [2, Seq, H, W] if unbatched),
                where [0, ...] is real, and [1, ...] is imaginary.
    """
    unbatched = False
    if flattened_tensor.dim() == 2:
        flattened_tensor = flattened_tensor.unsqueeze(0)
        unbatched = True

    B, Seq, F = flattened_tensor.shape
    assert F % 2 == 0, "Feature dimension must be even to split into real and imag."

    H_W = F // 2
    H = W = int(H_W ** 0.5)
    assert H * W == H_W, "Inferred dimensions are not square."

    real_flat = flattened_tensor[:, :, :H_W]
    imag_flat = flattened_tensor[:, :, H_W:]

    real = real_flat.reshape(B, Seq, H, W)
    imag = imag_flat.reshape(B, Seq, H, W)

    out = torch.stack([real, imag], dim=0)
    if unbatched:
        out = out[:, 0]
    return out


def plot_reconstruction(X, sample_index=0, seq_index=0):
    """
    Flattens and reconstructs a complex matrix sample and plots original vs reconstructed.

    Args:
        X (Tensor): Tensor of shape [2, sample_size, seq, H, W], with real and imaginary parts.
        sample_index (int): Which sample to visualize from batch.
        seq_index (int): Which timestep in the sequence to visualize.
    """
    real, imag = X[0], X[1]

    sample_size, seq, H, W = real.shape

    real_flat = real.reshape((sample_size, seq, H * W))
    imag_flat = imag.reshape((sample_size, seq, H * W))

    X_flat = torch.cat([real_flat, imag_flat], dim=2)
    X_flat = X_flat.flip(1)

    reconstructed = reconstruct_from_flattened(X_flat)

    orig_real = real[sample_index, seq_index]
    orig_imag = imag[sample_index, seq_index]

    recon_real = reconstructed[0, sample_index, seq - 1 - seq_index]
    recon_imag = reconstructed[1, sample_index, seq - 1 - seq_index]

    fig, axes = plt.subplots(2, 2, figsize=(8, 6))

    axes[0, 0].imshow(orig_real.cpu(), cmap='gray')
    axes[0, 0].set_title("Original Real")
    axes[0, 1].imshow(orig_imag.cpu(), cmap='gray')
    axes[0, 1].set_title("Original Imag")

    axes[1, 0].imshow(recon_real.cpu(), cmap='gray')
    axes[1, 0].set_title("Reconstructed Real")
    axes[1, 1].imshow(recon_imag.cpu(), cmap='gray')
    axes[1, 1].set_title("Reconstructed Imag")

    for ax in axes.flatten():
        ax.axis('off')
    plt.tight_layout()
    plt.show()
