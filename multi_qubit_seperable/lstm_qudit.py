import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 bidirectional=False, dropout_prob=0.3, use_residual=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.bidirectional = bidirectional
        self.use_residual = use_residual
        self.scale = 1.0

        lstm_output_dim = hidden_dim * (2 if bidirectional else 1)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            bidirectional=bidirectional, batch_first=True)

        self.layer_norm = nn.LayerNorm(lstm_output_dim)

        self.fc1 = nn.Linear(lstm_output_dim, lstm_output_dim // 2)
        self.fc2 = nn.Linear(lstm_output_dim // 2, output_dim)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x, h0=None, c0=None):
        batch_size = x.size(0)
        if h0 is None or c0 is None:
            num_directions = 2 if self.bidirectional else 1
            h0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_dim, device=x.device)
            c0 = torch.zeros_like(h0)

        out, (h_n, c_n) = self.lstm(x, (h0, c0))
        out = self.layer_norm(out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)

        if self.use_residual:
            assert x.shape == out.shape
            print("How?")
            out = out + x

        return out, (h_n, c_n)
