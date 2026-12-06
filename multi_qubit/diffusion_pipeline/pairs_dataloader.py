from torch.utils.data import Dataset
import torch
import numpy as np
from typing import Optional, Tuple, List, Union, Dict
import cupy as cp


class PairsDataLoader(Dataset):
    def __init__(
        self,
        X: Union[torch.Tensor, np.ndarray],
        augment: bool = False,
        normalize_by_clean: bool = False,
        use_only_seq_sides: bool = False,
        dtype: torch.dtype = torch.float32,
    ):

        X = self._convert_object_to_tensor(X)

        if X.ndim != 5 or X.shape[0] != 2:
            raise ValueError("X must have shape [2, sample_size, seq, H, W]")

        self.X = X.to(dtype)
        self.clean_index = 0
        self.sample_size = X.shape[1]
        self.seq_len = X.shape[2]
        self.H = X.shape[3]
        self.W = X.shape[4]

        self.use_only_seq_sides = use_only_seq_sides

        if self.use_only_seq_sides:
            most_noisy_index = self.seq_len - 1
            if most_noisy_index == self.clean_index:
                self.noisy_indices = []
            else:
                self.noisy_indices: List[int] = [most_noisy_index]
        else:
            self.noisy_indices: List[int] = [s for s in range(self.seq_len) if s != self.clean_index]

        self.pairs: List[Tuple[int, int]] = [
            (sample_idx, n_idx) for sample_idx in range(self.sample_size) for n_idx in self.noisy_indices
        ]

        self.augment = augment
        self.normalize_by_clean = normalize_by_clean

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _convert_object_to_tensor(x):
        if isinstance(x, torch.Tensor):
            return x
        if isinstance(x, cp.ndarray):
            return torch.utils.dlpack.from_dlpack(x.toDlpack())
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x)
        raise TypeError(f"Unsupported type: {type(x)}")

    @staticmethod
    def _magnitude(t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.clamp(t[0]**2 + t[1]**2, min=1e-20))

    def _maybe_normalize(self, x_noisy: torch.Tensor, x_clean: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Normalize both tensors by the median magnitude of the clean target so that median|clean| ≈ 1.
        Returns the normalized tensors and the scale used.
        """
        if not self.normalize_by_clean:
            return x_noisy, x_clean, 1.0

        mag = self._magnitude(x_clean)
        scale = torch.median(mag.flatten())
        scale = float(scale.item()) if scale > 0 else 1.0
        x_noisy = x_noisy / scale
        x_clean = x_clean / scale
        return x_noisy, x_clean, scale

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, int, float]]:
        n, s = self.pairs[idx]

        x_clean = self.X[:, n, self.clean_index, :, :]
        x_noisy = self.X[:, n, s, :, :]

        x_noisy, x_clean, scale = self._maybe_normalize(x_noisy, x_clean)

        return {
            "noisy": x_noisy,
            "clean": x_clean,
            "sample_index": n,
            "seq_index": s,
            "norm_scale": scale,
        }
