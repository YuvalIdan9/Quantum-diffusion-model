import torch
from torch.utils.data import Dataset


def batch_vector_2_matrix(pred, d, keep_sequence_dim=False):
    """
    input: [Batch, Sequence, Features]
    output: [Batch * Sequence, d, 2, 2] if keep_sequence_dim is False (Default).
    if keep_sequence_dim is True, the output is [Batch, Sequence, d, 2, 2] instead
    """
    b, seq, f = pred.shape
    pred = pred.reshape(b * seq, f)
    half_index = pred.shape[1] // 2
    real = pred[:, :half_index].reshape(-1, d, 2, 2).squeeze(0)
    imag = pred[:, half_index:].reshape(-1, d, 2, 2).squeeze(0)
    mat_complex = real + 1j * imag

    if keep_sequence_dim:
        mat_complex = mat_complex.reshape(b, seq, d, 2, 2)

    return mat_complex


class MyDataset(Dataset):
    def __init__(self, X_):
        """
        X_: shape: [2, samples, sequence, d, 2, 2]
        shape[0] is for real and imaginary
        shape[1] holds all the generated samples
        shape[2] holds the sequence of each generated sample
        shape[3] hold d
        shape[4 and 5] hold mat size, always 2

        This function set self.X which is the ready for training flatten state, with shape [samples, sequence, features]
        """

        self.X = self.flatten_batch(X_)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x_seq = self.X[idx]

        X_input = x_seq[:-1]
        Y_target = x_seq[1:]
        return X_input, Y_target

    @staticmethod
    def flatten_batch(X):
        """
        gets numpy array of shape [2, batch, seq, d, 2, 2]

        Args:
            X:

        Returns:
        """

        real_com, samples_size, seq, d, two1, two2 = X.shape

        X = torch.as_tensor(X, dtype=torch.float32).reshape(real_com, samples_size, seq, -1)

        real = X[0]
        imag = X[1]

        flat = torch.cat([real, imag], dim=-1)

        X = flat.flip(1)
        return X

    def test_flatten(self, before, after):
        """
        before numpy array of shape => 2, batch, seq, d, 2, 2
        after torch tensor of shape => batch, seq, features
        """
        before_flattened = self.flatten_batch(before)
        print(f'is equal flatten : {torch.allclose(before_flattened, after)}')

        after_reconstructed = batch_vector_2_matrix(after.flip(1), before.shape[3], True)
        before_c = torch.as_tensor(before[0] + 1j * before[1], dtype=torch.complex64)
        print(f'is equal reconstructed : {torch.allclose(before_c, after_reconstructed)}')

    def __check_flatten_2_metrix(self):
        print("Checking density matrix trace for first 5 samples...")
        X = self.X[:5]
        for sample_idx in range(X.shape[0]):
            for t in range(X.shape[1]):
                vec = X[sample_idx, t]
                real = vec[:4].reshape(2, 2)
                imag = vec[4:].reshape(2, 2)
                mat = real + 1j * imag
                trace = torch.trace(mat)
                real_trace = trace.real.item()
                imag_trace = trace.imag.item()

                if not (abs(real_trace - 1) < 1e-4 and abs(imag_trace) < 1e-4):
                    print(
                        f"WARNING: Sample {sample_idx}, t={t} has bad trace: real={real_trace:.5f}, imag={imag_trace:.5f}"
                    )

    def __check_metrix(self, X):
        """
        X: [2, sample_size, sequence, d, rows, cols]
        """
        com, samples, seq, d, rows, cols = X.shape
        for i in range(samples):
            for j in range(seq):
                mat_r = X[0, i, j, 0]
                mat_i = X[1, i, j, 0]
                mat = mat_r + 1j * mat_i

                trace = torch.trace(mat)
                real_trace = trace.real.item()
                imag_trace = trace.imag.item()

                if not (abs(real_trace - 1) < 1e-4 and abs(imag_trace) < 1e-4):
                    print(
                        f"WARNING: Sample has bad trace: real={real_trace:.5f}, imag={imag_trace:.5f}")

    def __check_sample(self, sample):
        seq_len, feature_dim = sample.shape
        half = feature_dim // 2
        real = sample[:, :half]
        imag = sample[:, half:]

        d, rows, cols = self.d, self.rows, self.cols

        real = real.view(seq_len, d, rows, cols)
        imag = imag.view(seq_len, d, rows, cols)

        complex_matrices = real + 1j * imag

        traces = complex_matrices.diagonal(dim1=-2, dim2=-1).sum(dim=-1).real

        if not torch.allclose(traces, torch.ones_like(traces), atol=1e-6):
            raise ValueError("Sample is not trace preserving")
