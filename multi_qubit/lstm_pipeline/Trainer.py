import os
import math

import matplotlib.pyplot as plt
import torch
import wandb
from collections import defaultdict
from dataclasses import asdict
from lstm_pipeline.loss_methods import compute_pure_state_fidelity
from lstm_pipeline.lstm_qudit import LSTMModel
import torch.optim as optim
from lstm_pipeline.loss_methods import combined_loss


class Trainer:
    def __init__(self, train_loader, val_loader, test_loader, params, config, writer=None):


        self.model = LSTMModel(
            input_dim=params.input_features,
            hidden_dim=params.hidden_dim,
            num_layers=params.num_layers,
            output_dim=params.output_features
        ).to(config.device)

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.writer = writer

        self.params = params

        self.optimizer = optim.Adam(self.model.parameters(), lr=params.learning_rate, weight_decay=params.weight_decay)

        self.loss_function = lambda pred, target: combined_loss(
            pred,
            target,
            mse_weight=params.mse_w,
            variation_weight=params.variation_reward_w
        )

        self.scheduler = params.teacher_forcing_decay_scheduler
        self.current_teacher_forcing_prob = 1.0
        self.scheduler = params.teacher_forcing_decay_scheduler
        self.current_teacher_forcing_prob = 1.0

        self.best_fidelity = -float("inf")
        self.history_metrics = defaultdict(list)

        if self.config.track_experiment:
            self.config.wandb_init = wandb.init(project="my-model-training-project")
            self.config.wandb_init.config.update(asdict(params))

    def train(self):
        for epoch in range(1, self.params.num_epochs + 1):
            self._teacher_forcing_prob(epoch)
            train_loss, train_fid = self.train_one_epoch()
            val_loss, val_fid = self.validate_one_epoch()
            test_metrics = self.test_model()
            current_fid = test_metrics["test_fidelity"]

            self._log_epoch(train_loss, val_loss, train_fid, val_fid, current_fid, epoch)
            self._save_best_model_if_needed(current_fid, epoch)

            for key, val in test_metrics.items():
                self.history_metrics[key].append(val)


        self._save_checkpoint()
        print("Saved final model.")
        return self.history_metrics

    def _plot(self, values):
        plt.plot(values)
        plt.title("Value Plot")
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.grid(True)
        plt.savefig("plot.png")
        plt.close()

    def train_one_epoch(self):
        self.model.train()
        total_loss, total_fid = 0.0, 0.0

        for inputs, targets in self.train_loader:
            inputs, targets = inputs.to(self.config.device), targets.to(self.config.device)
            self.optimizer.zero_grad()
            outputs = self._autoregressive_forward(inputs, targets)

            loss = self.loss_function(outputs, targets)
            loss.backward()
            self.optimizer.step()
            total_fid += compute_pure_state_fidelity(outputs, targets, self.params.d)
            total_loss += loss.item()
            del inputs, targets, outputs, loss
            torch.cuda.empty_cache()

        return total_loss / len(self.train_loader), total_fid / len(self.train_loader)

    def validate_one_epoch(self):
        self.model.eval()
        total_loss, total_fid = 0.0, 0.0

        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(self.config.device), targets.to(self.config.device)
                outputs = self._autoregressive_forward(inputs, targets)
                loss = self.loss_function(outputs, targets)
                total_fid += compute_pure_state_fidelity(outputs, targets, self.params.d)
                total_loss += loss.item()
                del inputs, targets, outputs, loss
                torch.cuda.empty_cache()

        return total_loss / len(self.val_loader), total_fid / len(self.val_loader)

    def test_model(self):
        self.model.eval()
        total_fid = 0.0

        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.config.device), targets.to(self.config.device)
                outputs = self._autoregressive_forward(inputs, use_teacher_forcing=False)
                total_fid += compute_pure_state_fidelity(outputs, targets, self.params.d)

        gt_seq = torch.cat([inputs[:, 0, :].unsqueeze(1), targets], dim=1)
        pred_seq = torch.cat([inputs[:, 0, :].unsqueeze(1), outputs], dim=1)

        avg_fid = total_fid / len(self.test_loader)

        return {
            "custom_metric_fid": avg_fid,
            "test_fidelity": avg_fid,
            "real_seq_mats": None,
            "pred_seq_mats": None,
            "pred_seq": pred_seq,
            "gt_seq": gt_seq
        }

    def _autoregressive_forward(self, inputs, targets=None, use_teacher_forcing=True):
        batch_size, seq_len, features = inputs.shape
        outputs = torch.zeros(batch_size, seq_len, features, device=inputs.device)
        current_input = inputs[:, 0:1]

        h = None
        c = None

        for t in range(seq_len):
            output, (h, c) = self.model(current_input, h, c)
            outputs[:, t:t + 1] = output

            if t + 1 < seq_len:
                if use_teacher_forcing and targets is not None:
                    use_truth = (torch.rand(batch_size, 1, 1, device=inputs.device)
                                 < self.current_teacher_forcing_prob).float()
                    next_input = use_truth * inputs[:, t + 1:t + 2] + (1 - use_truth) * output
                else:
                    next_input = output
                current_input = next_input

        return outputs

    def _teacher_forcing_prob(self, epoch):

        if self.scheduler == "linear":
            self.current_teacher_forcing_prob = max(0.0, 1.0 - epoch / self.params.num_epochs)

        elif self.scheduler == "linear_plateau":
            warmup_epochs = self.params.tf_linear_warmup_epochs
            min_prob = 0.05
            if epoch < warmup_epochs:
                slope = (1.0 - min_prob) / warmup_epochs
                self.current_teacher_forcing_prob = max(min_prob, 1.0 - slope * epoch)
            else:
                self.current_teacher_forcing_prob = min_prob

        elif self.scheduler == "inverse_sigmoid":
            alpha = 5
            k = self.params.num_epochs / alpha
            self.current_teacher_forcing_prob = k / (k + math.exp(epoch / k))

        else:
            raise ValueError(f"Unknown schedule: {self.scheduler}")

    def _log_epoch(self, train_loss, val_loss, train_fid, val_fid, test_fid, epoch):
        print(
            f"Epoch [{epoch}/{self.params.num_epochs}]: "
            f"Train Loss: {train_loss:.6f}, "
            f"Val Loss: {val_loss:.6f}, "
            f"Train Fid: {train_fid:.4f}, "
            f"Val Fid: {val_fid:.4f}, "
            f"Test Fid: {test_fid:.4f}"
        )

        if self.config.wandb_init:
            self.config.wandb_init.log({
                "Loss/Train": train_loss,
                "Loss/Validation": val_loss,
                "Fidelity/Validation": val_fid,
                "Fidelity/Test": test_fid
            }, step=epoch)

    def _save_checkpoint(self):
        if self.config.save_last_model_path:
            torch.save(self.model.state_dict(), self.config.save_last_model_path)
            if self.config.track_experiment:
                my_model_artifact = self.config.wandb_init.log_artifact(self.config.save_last_model_path, type="model")
                my_model_artifact = self.config.wandb_init.log_artifact(self.config.save_best_model_path, type="model")

    def _save_best_model_if_needed(self, current_fid, epoch):
        if current_fid > self.best_fidelity:
            self.best_fidelity = current_fid
            torch.save(self.model.state_dict(), self.config.save_best_model_path)
            print(f"Saved best model at epoch {epoch} (fid: {self.best_fidelity:.4f})")

    def load_model(self, mode="best"):
        path = self.config.save_best_model_path if mode == "best" else self.config.save_last_model_path
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, map_location=self.config.device))
            print(f"Loaded model from {path}")
        else:
            raise FileNotFoundError(f"No model found at {path}")
