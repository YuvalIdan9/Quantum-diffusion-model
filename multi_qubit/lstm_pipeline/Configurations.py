import os
import uuid
from dataclasses import dataclass
from typing import Callable
import torch
import torch.optim as optim
from lstm_pipeline.loss_methods import combined_loss


@dataclass
class RunParams:
    d: int = 5
    epsilon: float = 0.18
    data_set_size: int = 20000
    purity: float = 0.6
    m: int = d - 1

    batch_size: int = 16
    num_epochs: int = 400
    input_features: int = 2 * (2 ** d) * (2 ** d)
    output_features: int = input_features

    hidden_dim: int = 488
    num_layers: int = 2

    mse_w: float = 1.9481050911740403
    variation_reward_w: float = 0.699666775343387

    teacher_forcing_decay_scheduler: str = "linear"
    tf_linear_warmup_epochs: int = 85

    weight_decay: float = 7.888318905413866e-12
    learning_rate: float = 6.181341502808575e-05

    criterion: Callable = combined_loss

    def create_optimizer(self, model):
        return optim.Adam(model.parameters(), lr=self.learning_rate, fused=True)


@dataclass
class Config:
    log_dir: str = "runs"
    track_experiment: bool = False
    train_from_scratch: bool = True

    wandb_init = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_best_model_path: str = os.path.join("models", "best.pt")
    save_last_model_path: str = os.path.join("models", "last.pt")
    vis_folder_path: str = os.path.join("plots", "mat_diffusion")
    fid_epoch_file_path: str = os.path.join('plots', 'fidelity_epoch', f"{uuid.uuid4().hex}.png")
    data_dir: str = "saved_samples"
