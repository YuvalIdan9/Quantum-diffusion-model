import gc
from tqdm import tqdm
import collections.abc
import torch.nn.functional as F
import matplotlib as plt

if not hasattr(collections, 'Callable'):
    collections.Callable = collections.abc.Callable


import torch
import torch.nn as nn

mse_loss = nn.MSELoss()


def smoothness_loss(predictions, weight):
    diff = predictions[:, 1:, :] - predictions[:, :-1, :]
    return weight * torch.mean(diff ** 2)


def custom_loss(predictions, targets, lambda_norm=1):
    mse_loss = nn.MSELoss()(predictions, targets)

    norm_deviation = (predictions.norm(dim=-1) - targets.norm(dim = -1)) ** 2
    norm_penalty = norm_deviation.mean()

    loss = mse_loss + lambda_norm * norm_penalty 
    return loss


class AffineLSTMModel(nn.Module):
    def __init__(self, input_size=3, hidden_size=200, output_dim=3, num_layers=5):
        super(AffineLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_dim = output_dim

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, output_dim)
        self.act = nn.PReLU(init=0.02)
        self.h0 = None
        self.c0 = None

    def reset_states(self):
        """Resets hidden and cell states to None."""
        self.h0 = None
        self.c0 = None

    def forward(self, x):
        batch_size = x.size(0)
        if self.h0 is None or self.c0 is None:
            self.h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
            self.c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
        elif self.h0.size(1) != batch_size:
            self.h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
            self.c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device, dtype=x.dtype)

        out, (self.h0, self.c0) = self.lstm(x, (self.h0, self.c0))

        self.h0 = self.h0.detach()
        self.c0 = self.c0.detach()

        out = self.act(out)
        out = self.fc(out)
        return out


    def predict_sequence(self, partial_sequence, total_length):
        """
        partial_sequence : (B, 1, input_size)  or  (B, t, input_size)
        total_length     : final number of time‑steps you want
        """
        device = next(self.parameters()).device
        partial_sequence = partial_sequence.to(device)

        if partial_sequence.dim() == 2:
            partial_sequence = partial_sequence.unsqueeze(1)

        B, t, _ = partial_sequence.size()

        h = torch.zeros(self.num_layers, B, self.hidden_size, device=device)
        c = torch.zeros(self.num_layers, B, self.hidden_size, device=device)

        _, (h, c) = self.lstm(partial_sequence, (h, c))

        preds = partial_sequence.clone()
        current_input = preds[:, -1:, :]

        for _ in range(total_length - t):
            out, (h, c) = self.lstm(current_input, (h, c))
            next_val = self.fc(self.act(out[:, -1, :]))
            next_val = next_val.unsqueeze(1)
            preds      = torch.cat([preds, next_val], dim=1)
            current_input = next_val

        return preds


def train_model(model, train_loader, num_epochs=250, learning_rate=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_history = []

    for epoch in tqdm(range(num_epochs)):
        model.train()
        for targets in train_loader:
            targets = targets.to(device)

            outputs = model(targets)
            loss = custom_loss(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_history.append(loss.item())

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

    del optimizer, loss_history
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()
    return []
