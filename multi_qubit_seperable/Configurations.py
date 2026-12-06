import os
import uuid
from dataclasses import dataclass
from typing import Callable
import torch
import torch.optim as optim
from loss_methods import combined_loss


@dataclass
class RunParams:
    d: int = 10
    epsilon: float = 0.1
    data_set_size: int = 2000
    purity: float = 0.55

    batch_size: int = 64
    num_epochs: int = 200
    input_features: int = 2 * d * 2 * 2
    output_features: int = input_features

    hidden_dim: int = 777
    num_layers: int = 1

    mse_w: float =  4.771276626711778
    var_w: float = 1.821297205727654
    trace_w: float = 0.1

    teacher_forcing_decay_scheduler: str = "linear_plateau"
    tf_linear_warmup_epochs: int = 58

    weight_decay: float = 1.4e-6
    learning_rate: float = 0.000904206973911989

    criterion: Callable = combined_loss

    def create_optimizer(self, model):
        return optim.Adam(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)


@dataclass
class Config:
    log_dir: str = "runs"
    track_experiment: bool = True
    train_from_scratch: bool = True

    wandb_init = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_best_model_path: str = os.path.join("models", "best.pt")
    save_last_model_path: str = os.path.join("models", "last.pt")
    vis_folder_path: str = os.path.join("plots", "mat_diffusion")
    fid_epoch_file_path: str = os.path.join('plots', 'fidelity_epoch', f"{uuid.uuid4().hex}.png")
