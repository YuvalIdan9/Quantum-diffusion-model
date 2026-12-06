import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 bidirectional=False, dropout_prob=0.2, use_residual=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.bidirectional = bidirectional
        self.use_residual = use_residual

        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)

        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, bidirectional=bidirectional)

        self.norm1 = nn.LayerNorm(lstm_out_dim)

        self.mlp = nn.Sequential(
            nn.Linear(lstm_out_dim, lstm_out_dim),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(lstm_out_dim, lstm_out_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(lstm_out_dim // 2, output_dim),
        )


    def forward(self, x, h0=None, c0=None):
        B = x.size(0)
        num_dirs = 2 if self.bidirectional else 1

        if h0 is None:
            h0 = torch.zeros(self.num_layers * num_dirs, B, self.hidden_dim, device=x.device)
            c0 = torch.zeros_like(h0)

        out, (h, c) = self.lstm(x, (h0, c0))
        out = self.norm1(out)
        out = self.mlp(out)


        if self.use_residual:
            if out.shape == x.shape:
                out = out + x
            else:
                raise ValueError("Residual connection skipped due to shape mismatch.")

        return out, (h, c)
