import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional, Any, Dict
import torch
import torch.optim as optim
from diffusion_pipeline.engine_denoise import compute_pure_state_fidelity


@dataclass
class RunParams:

    d: int = 5
    epsilon: float = 0.12
    data_set_size: int = 15000
    purity: float = 0.6
    m: int = d - 1

    batch_size: int = 300
    num_epochs: int = 50

    weight_decay: float = 1e-3
    learning_rate: float = 5e-5

    criterion_fid_w: float = 10.0
    criterion_l1_w: float = 0.01
    use_fidelity_in_loss: bool = True

    def get_criterion_func(self):
        if self.use_fidelity_in_loss:
            def criterion(pred, target):
                fid = compute_pure_state_fidelity(pred, target)
                l1 = torch.nn.L1Loss()(pred, target)
                return (1 - fid) * self.criterion_fid_w + l1 * self.criterion_l1_w
        else:
            def criterion(pred, target):
                l1 = torch.nn.L1Loss()(pred, target)
                mse = torch.nn.MSELoss()(pred, target)
                return l1 * self.criterion_l1_w + mse * (self.criterion_fid_w / 10.0)
        
        return criterion

    def create_optimizer(self, model):
        raise NotImplementedError("This configuration file doesnt include this function, use the other one")


@dataclass
class Config:
    log_dir: str = "runs"
    track_experiment: bool = False
    train_from_scratch: bool = True

    use_ema: bool = True
    use_amp: bool = True
    ema_decay: float = 0.999
    max_grad_norm: float = 1.0
    enforce_psd_during_training: bool = True

    data_range_for_psnr: float = 1.0
    early_stop_patience: int = 500
    ckpt_dir: str = f"diffusion_outputs/{datetime.now().strftime('%d-%m-%Y_%H-%M-%S')}"
    data_dir: str = "saved_samples_test"

    use_only_seq_sides: bool = False
    save_as_batches: bool = False
    use_lazy_loading: str = "auto"
    samples_per_batch_file: int = 5

    wandb_init: Optional[Dict[str, Any]] = None
    device: torch.device = field(default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    save_best_model_path: str = field(default_factory=lambda: os.path.join("models", "best.pt"))
    save_last_model_path: str = field(default_factory=lambda: os.path.join("models", "last.pt"))
    vis_folder_path: str = field(default_factory=lambda: os.path.join("plots", "mat_diffusion"))
    fid_epoch_file_path: str = field(
        default_factory=lambda: os.path.join("plots", "fidelity_epoch", f"{uuid.uuid4().hex}.png"))
