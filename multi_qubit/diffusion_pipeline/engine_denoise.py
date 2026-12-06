from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import time


def compute_pure_state_fidelity(pred: torch.Tensor, target: torch.Tensor, get_avg=True):
    """
    Computes the average fidelity between two batches of pure quantum states.

    Args:
        get_avg: True when we want to get the average over the Batch, else we get a tensor of shape [B, 1]
        pred (torch.Tensor): Predicted states of shape [B, 2, H, W], where [:,0] is real and [:,1] is imaginary.
        target (torch.Tensor): Target states of the same shape as pred.

    Returns:
        float or Tensor: Mean fidelity across the batch.
    """

    pred = pred.to(torch.float32)
    target = target.to(torch.float32)

    pred_c = torch.complex(pred[:, 0], pred[:, 1])
    target_c = torch.complex(target[:, 0], target[:, 1])

    overlap = (torch.conj(pred_c) * target_c).reshape(pred.shape[0], -1).sum(-1)
    phase = torch.angle(overlap)
    pred_c = pred_c * torch.exp(-1j * phase).unsqueeze(-1).unsqueeze(-1)

    conj_pred = torch.conj(pred_c)
    numerator = torch.abs((conj_pred * target_c).reshape(pred.shape[0], -1).sum(-1)) ** 2
    norm_pred = torch.sum(torch.abs(pred_c) ** 2, dim=(-2, -1))
    norm_target = torch.sum(torch.abs(target_c) ** 2, dim=(-2, -1))
    denominator = norm_pred * norm_target

    fidelity = numerator / denominator.clamp(min=1e-12)
    return fidelity.mean() if get_avg else fidelity


def complex_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    mse = torch.mean((pred - target) ** 2)
    if mse <= 0:
        return float("inf")
    return float(20.0 * torch.log10(torch.tensor(data_range)) - 10.0 * torch.log10(mse.cpu()))


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def enforce_density_matrix(full: torch.Tensor) -> torch.Tensor:
    """
    Projects a Hermitian [B, 2, N, N] tensor onto valid density matrices: PSD + Tr=1.
    Eigenvalue clamping: λ → max(λ, 0), normalize Σλ = 1.
    Differentiable via torch.linalg.eigh.
    Cast to float32 internally — eigh does not support float16 (ComplexHalf).
    """
    orig_dtype = full.dtype
    full = full.to(torch.float32)
    rho_c = torch.complex(full[:, 0], full[:, 1])
    eigenvalues, eigenvectors = torch.linalg.eigh(rho_c)
    eigenvalues = eigenvalues.clamp(min=0)
    trace = eigenvalues.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    eigenvalues = eigenvalues / trace
    rho_psd = eigenvectors @ torch.diag_embed(eigenvalues.to(rho_c.dtype)) @ eigenvectors.mH
    return torch.stack([rho_psd.real, rho_psd.imag], dim=1).to(orig_dtype)


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self._initialized = False

    @torch.no_grad()
    def update(self, model: nn.Module):
        if not self._initialized:
            self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            self._initialized = True
            return

        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n not in self.shadow:
                self.shadow[n] = p.detach().clone()
            else:
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        for n, p in model.named_parameters():
            if n in self.shadow:
                p.data.copy_(self.shadow[n].data)

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow, "_initialized": self._initialized}

    def load_state_dict(self, state):
        self.decay = state["decay"]
        self.shadow = state["shadow"]
        self._initialized = state.get("_initialized", True)


@dataclass
class EngineConfig:
    device: torch.device
    max_grad_norm: Optional[float] = 1.0
    use_amp: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999
    data_range_for_psnr: float = 1.0
    ckpt_dir: str = "./checkpoints"
    early_stop_patience: int = 15
    fidelity_target: Optional[float] = None

    def __post_init__(self):
        os.makedirs(self.ckpt_dir, exist_ok=True)

    @classmethod
    def from_config(cls, cfg: "Config", **overrides):
        data = dict(
            device=cfg.device,
            max_grad_norm=cfg.max_grad_norm,
            use_amp=cfg.use_amp,
            use_ema=cfg.use_ema,
            ema_decay=cfg.ema_decay,
            data_range_for_psnr=cfg.data_range_for_psnr,
            ckpt_dir=cfg.ckpt_dir,
            early_stop_patience=cfg.early_stop_patience,
            fidelity_target=getattr(cfg, "fidelity_target", None),
        )
        data.update(overrides)
        return cls(**data)



class DenoiseEngine:
    def __init__(
            self,
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            config: EngineConfig,
            scheduler=None,
            criterion=None,
            start_epoch: int = 0,
            configuration=None,
            save_models: bool = True,
            run_parameters=None,
    ):
        self.save_models = save_models
        self.configuration = configuration
        self.run_parameters = run_parameters
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.cfg = config
        self.device_type_str = "cuda" if str(self.cfg.device).startswith("cuda") else "cpu"
        self.criterion = criterion
        self.scaler = GradScaler(self.device_type_str,
                                 enabled=(self.cfg.use_amp and self.device_type_str.startswith("cuda")))
        self.ema = EMA(self.model, decay=self.cfg.ema_decay) if self.cfg.use_ema else None
        os.makedirs(self.cfg.ckpt_dir, exist_ok=True)
        self.start_epoch = start_epoch

    def _model_predict_full(self, noisy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            raw_pred: model raw output [B, 2, N, N]
            pred_full: physically valid output [B, 2, N, N]

        Hermitian enforcement via symmetrization, then:
          - During training (default): Tr=1 only (fast path)
          - During training with enforce_psd_during_training=True, or always at val/test:
            full PSD + Tr=1 projection via eigenvalue clamping
        """
        raw_pred = self.model(noisy)
        real = (raw_pred[:, 0] + raw_pred[:, 0].transpose(-1, -2)) / 2
        imag = (raw_pred[:, 1] - raw_pred[:, 1].transpose(-1, -2)) / 2
        pred_herm = torch.stack([real, imag], dim=1)
        enforce_train = (
            self.configuration is not None and
            getattr(self.configuration, "enforce_psd_during_training", False)
        )
        if not self.model.training or enforce_train:
            with torch.no_grad():
                proj = enforce_density_matrix(pred_herm)
            if self.model.training:
                pred_full = pred_herm + (proj - pred_herm).detach()
            else:
                pred_full = proj
        else:
            trace = torch.diagonal(pred_herm[:, 0], dim1=-2, dim2=-1).sum(dim=-1)
            pred_full = pred_herm / trace.abs().clamp(min=1e-2).view(-1, 1, 1, 1)
        return raw_pred, pred_full


    def train_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        running_l1, running_l2, running_psnr, running_fid = 0.0, 0.0, 0.0, 0.0
        n_samples = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
        update_freq = max(1, len(loader) // 20)
        
        for batch_idx, batch in enumerate(pbar):
            batch = move_batch_to_device(batch, self.cfg.device)
            noisy, clean = batch["noisy"], batch["clean"]

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(self.device_type_str, enabled=self.scaler.is_enabled()):
                _, pred = self._model_predict_full(noisy)
                loss = self.criterion(pred, clean)

            self.scaler.scale(loss).backward()
            if self.cfg.max_grad_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.ema is not None:
                self.ema.update(self.model)

            bsz = noisy.size(0)
            n_samples += bsz
            
            with torch.no_grad():
                diff = pred - clean
                l1_tensor = torch.mean(torch.abs(diff), dim=(1, 2, 3))
                l2_tensor = torch.mean(diff ** 2, dim=(1, 2, 3))
                fid_tensor = compute_pure_state_fidelity(pred, clean, get_avg=False)
                
                running_l1 += l1_tensor.sum().item()
                running_l2 += l2_tensor.sum().item()
                running_fid += fid_tensor.sum().item()
                
                psnr = complex_psnr(pred, clean, self.cfg.data_range_for_psnr)
                running_psnr += psnr * bsz

                if batch_idx % update_freq == 0 or batch_idx == len(loader) - 1:
                    l1_val = l1_tensor.mean().item()
                    fid_val = fid_tensor.mean().item()
                    
                    if torch.cuda.is_available():
                        mem = torch.cuda.memory_allocated(self.cfg.device) / (1024 ** 2)
                        mem_max = torch.cuda.max_memory_allocated(self.cfg.device) / (1024 ** 2)
                        pbar.set_postfix({
                            "L1": f"{l1_val:.4f}",
                            "Fid": f"{fid_val:.2f}",
                            "Mem(MB)": f"{mem:.0f}/{mem_max:.0f}"
                        })
                    else:
                        pbar.set_postfix({"L1": f"{l1_val:.4f}", "Fid": f"{fid_val:.2f}"})

        return {
            "train_l1": running_l1 / max(n_samples, 1),
            "train_l2": running_l2 / max(n_samples, 1),
            "train_psnr": running_psnr / max(n_samples, 1),
            "train_fidelity": running_fid / max(n_samples, 1),
        }

    @torch.no_grad()
    def validate_one_epoch(self, loader: DataLoader, epoch: int, use_ema: bool = True) -> Dict[str, float]:
        backup = {}
        if use_ema and self.ema is not None:
            for n, p in self.model.named_parameters():
                backup[n] = p.data.clone()
            self.ema.copy_to(self.model)

        self.model.eval()
        running_l1, running_l2, running_psnr, running_fid = 0.0, 0.0, 0.0, 0.0
        n_samples = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch} [val]", leave=False)
        for batch in pbar:
            batch = move_batch_to_device(batch, self.cfg.device)
            noisy, clean = batch["noisy"], batch["clean"]
            with autocast(self.device_type_str, enabled=False):
                _, pred = self._model_predict_full(noisy)

            fid = compute_pure_state_fidelity(pred, clean).item()
            l1 = torch.mean(torch.abs(pred - clean)).item()
            l2 = torch.mean((pred - clean) ** 2).item()
            psnr = complex_psnr(pred, clean, self.cfg.data_range_for_psnr)
            bsz = noisy.size(0)
            running_l1 += l1 * bsz
            running_l2 += l2 * bsz
            running_psnr += psnr * bsz
            running_fid += fid * bsz
            n_samples += bsz
            pbar.set_postfix({"L1": f"{l1:.4f}", "Fidelity": f"{fid:.2f}"})

        if use_ema and self.ema is not None:
            for n, p in self.model.named_parameters():
                p.data.copy_(backup[n])

        return {
            "val_l1": running_l1 / max(n_samples, 1),
            "val_l2": running_l2 / max(n_samples, 1),
            "val_psnr": running_psnr / max(n_samples, 1),
            "val_fidelity": running_fid / max(n_samples, 1),
        }

    @torch.no_grad()
    def test_loop(self, loader: DataLoader) -> Dict[str, float]:
        backup = {}
        if self.ema is not None:
            for n, p in self.model.named_parameters():
                backup[n] = p.data.clone()
            self.ema.copy_to(self.model)

        self.model.eval()
        running_l1, running_l2, running_psnr, running_fid = 0.0, 0.0, 0.0, 0.0
        n_samples = 0

        pbar = tqdm(loader, desc="Test", leave=False)
        for batch in pbar:
            batch = move_batch_to_device(batch, self.cfg.device)
            noisy, clean = batch["noisy"], batch["clean"]
            _, pred = self._model_predict_full(noisy)
            fid = compute_pure_state_fidelity(pred, clean).item()
            l1 = torch.mean(torch.abs(pred - clean)).item()
            l2 = torch.mean((pred - clean) ** 2).item()
            psnr = complex_psnr(pred, clean, self.cfg.data_range_for_psnr)
            bsz = noisy.size(0)
            running_fid += fid * bsz
            running_l1 += l1 * bsz
            running_l2 += l2 * bsz
            running_psnr += psnr * bsz
            n_samples += bsz
            pbar.set_postfix({"L1": f"{l1:.4f}", "Fidelity": f"{fid:.2f}"})

        if self.ema is not None:
            for n, p in self.model.named_parameters():
                p.data.copy_(backup[n])

        return {
            "test_l1": running_l1 / max(n_samples, 1),
            "test_l2": running_l2 / max(n_samples, 1),
            "test_psnr": running_psnr / max(n_samples, 1),
            "test_fidelity": running_fid / max(n_samples, 1),
        }


    @torch.no_grad()
    def predict_batch(self, noisy: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        noisy = noisy.to(self.cfg.device, non_blocking=True)
        with autocast(self.device_type_str, enabled=False):
            _, pred = self._model_predict_full(noisy)
        return pred

    @torch.no_grad()
    def predict_tiles(
            self,
            noisy: torch.Tensor,
            tile_size: Tuple[int, int] = (512, 512),
            overlap: int = 64,
    ) -> torch.Tensor:
        self.model.eval()
        device = noisy.device
        B, C, H, W = noisy.shape
        th, tw = tile_size

        out = torch.zeros_like(noisy, device=device)
        weight = torch.zeros((1, 1, H, W), device=device)

        wy = torch.hann_window(th, device=device).reshape(1, 1, th, 1)
        wx = torch.hann_window(tw, device=device).reshape(1, 1, 1, tw)
        w2d = (wy * wx).clamp_min(1e-6)

        ys = list(range(0, max(H - th, 0) + 1, th - overlap)) or [0]
        xs = list(range(0, max(W - tw, 0) + 1, tw - overlap)) or [0]

        for y in ys:
            for x in xs:
                patch = noisy[:, :, y:y + th, x:x + tw]
                ph = th - patch.size(-2)
                pw = tw - patch.size(-1)
                if ph > 0 or pw > 0:
                    patch = torch.nn.functional.pad(patch, (0, pw, 0, ph))

                with autocast(self.device_type_str, enabled=False):
                    pred = self.model(patch.to(self.cfg.device))
                pred = pred[:, :, :min(th, H - y), :min(tw, W - x)]

                w = w2d[:, :, :pred.size(-2), :pred.size(-1)]
                out[:, :, y:y + pred.size(-2), x:x + pred.size(-1)] += pred * w
                weight[:, :, y:y + pred.size(-2), x:x + pred.size(-1)] += w

        out = out / weight.clamp_min(1e-6)
        return out

    def save_checkpoint(self, epoch: int, val_metrics: Dict[str, float], filename: str = "last.pth", path_: str = None):
        payload = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "scheduler": (self.scheduler.state_dict() if self.scheduler is not None else None),
            "ema": (self.ema.state_dict() if self.ema is not None else None),
            "val_metrics": val_metrics,
            "config": self.cfg.__dict__,
        }
        path_ = path_ if path_ else self.cfg.ckpt_dir
        full_path = os.path.join(path_, filename)
        torch.save(payload, full_path)

    def load_checkpoint(self, path: str, strict: bool = True) -> int:
        ckpt = torch.load(path, map_location=self.cfg.device)
        self.model.load_state_dict(ckpt["model"], strict=strict)
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") and self.scheduler is not None:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        if ckpt.get("ema") and self.ema is not None:
            self.ema.load_state_dict(ckpt["ema"])
        self.start_epoch = int(ckpt.get("epoch", 0))
        return self.start_epoch

    def early_stop_check(self, best_metric_history: List[float], current_metric: float) -> Tuple[bool, List[float]]:
        best_metric_history.append(current_metric)
        patience = self.cfg.early_stop_patience
        if len(best_metric_history) > patience:
            recent = best_metric_history[-patience:]
            if max(recent) < max(best_metric_history[:-patience] or [float("-inf")]):
                return True, best_metric_history
        return False, best_metric_history


    def fit(
            self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            max_epochs: int,
            *,
            test_loader: Optional[DataLoader] = None,
            checkpoint_best_name: str = "best.pth",
            checkpoint_last_name: str = "last.pth",
            validate_with_ema: bool = True,
            verbose: bool = True,
    ) -> Dict[str, object]:
        """
        Full training/validation loop with early stopping and optional testing.
        Returns:
          {
            "history": List[dict(metrics per epoch)],
            "best_epoch": int,
            "best_val_l1": float,
            "test_metrics": Optional[dict]
          }
        """
        history: List[Dict[str, float]] = []
        best_val = float("-inf")
        best_epoch = self.start_epoch
        best_history_window: List[float] = []

        total_train_start = time.time()
        epoch_times: List[float] = []

        for epoch in range(self.start_epoch, max_epochs):

            epoch_start = time.time()

            train_metrics = self.train_one_epoch(train_loader, epoch)
            val_metrics = self.validate_one_epoch(val_loader, epoch, use_ema=validate_with_ema)

            if self.scheduler is not None:
                import inspect
                if 'metrics' in inspect.signature(self.scheduler.step).parameters:
                    self.scheduler.step(val_metrics["val_fidelity"])
                else:
                    self.scheduler.step()

            if self.save_models:
                self.save_checkpoint(epoch, val_metrics, filename=checkpoint_last_name)
            if self.save_models and val_metrics["val_fidelity"] > best_val:
                best_val = val_metrics["val_fidelity"]
                best_epoch = epoch
                self.save_checkpoint(epoch, val_metrics, filename=checkpoint_best_name)

            stop, best_history_window = self.early_stop_check(best_history_window, val_metrics["val_fidelity"])

            reached_target = (
                self.cfg.fidelity_target is not None
                and val_metrics["val_fidelity"] >= self.cfg.fidelity_target
            )

            all_metrics = {"epoch": epoch, **train_metrics, **val_metrics}
            history.append(all_metrics)

            epoch_duration = time.time() - epoch_start
            epoch_times.append(epoch_duration)

            if verbose:
                prec = 4
                msg = (
                    f"[Epoch {epoch:03d}]  "
                    f"Train → L1: {all_metrics['train_l1']:.{prec}f} | Fid: {all_metrics['train_fidelity']:.{prec}f}  ||  "
                    f"Val → L1: {all_metrics['val_l1']:.{prec}f} | Fid: {all_metrics['val_fidelity']:.{prec}f}  "
                    f"(time: {epoch_duration:.2f}s)"
                )
                print(f"[Epoch {epoch}] {msg}")

            if reached_target:
                if verbose:
                    print(
                        f"Fidelity target reached "
                        f"(val_fidelity={val_metrics['val_fidelity']:.4f} "
                        f">= {self.cfg.fidelity_target}); stopping early."
                    )
                break

            if stop:
                if verbose:
                    print("Early stopping triggered.")
                break

        total_train_time = time.time() - total_train_start

        test_metrics = None
        if self.save_models and test_loader is not None:
            best_path = os.path.join(self.cfg.ckpt_dir, checkpoint_best_name)
            if os.path.isfile(best_path):
                _ = self.load_checkpoint(best_path, strict=False)
            test_metrics = self.test_loop(test_loader)
            if verbose:
                print("[Test] ", test_metrics)

        epoch_num = len(history)
        return {
            "history": history,
            "best_epoch": best_epoch,
            "best_val_fidelity": best_val,
            "test_metrics_best": test_metrics,
            "train_time": total_train_time,
            "train_time_per_epoch": epoch_times,
            "epochs_num": epoch_num
        }
