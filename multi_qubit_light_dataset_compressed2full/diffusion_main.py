"""Training entry point for the compressed-local to full-global diffusion pipeline."""
from datetime import datetime
import os
import cupy as cp
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from diffusion_pipeline.general_configurations import Config, RunParams
from diffusion_pipeline.pairs_dataloader import PairsDataLoader
from data_generation.process_generate_compressed2full import generate_data
from diffusion_pipeline.engine_denoise import DenoiseEngine, EngineConfig, compute_pure_state_fidelity

from diffusion_pipeline.model_architectures.model_dncnn import DnCNNLike
from diffusion_pipeline.model_architectures.model_unet_attention import DenoiseUNet
from diffusion_pipeline.model_architectures.model_vision_transform import VisionTransformerDenoiser
from diffusion_pipeline.model_architectures.model_unet_plain import PlainUNetAdaptive
from diffusion_pipeline.model_architectures.model_unet_attention_PS_enhanced import UNetAttentionEnhanced
from diffusion_pipeline.model_architectures.model_decompression import QuantumDecompressionNet

from diffusion_pipeline.save_model_results import visualize_and_save


class SpatialToCompactOutput(nn.Module):
    """
    Wraps a spatial model that outputs [B, 1, N, N] and returns [B, N^2].
    """

    def __init__(self, base_model: nn.Module, expected_resolution: int):
        super().__init__()
        self.base_model = base_model
        self.expected_resolution = expected_resolution

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_model(x)
        if y.ndim != 4 or y.shape[1] != 1:
            raise RuntimeError(f"Expected wrapped model output [B, 1, N, N], got {tuple(y.shape)}")
        if y.shape[-2] != self.expected_resolution or y.shape[-1] != self.expected_resolution:
            raise RuntimeError(
                f"Expected wrapped model spatial size {self.expected_resolution}x{self.expected_resolution}, "
                f"got {y.shape[-2]}x{y.shape[-1]}"
            )
        return y.flatten(start_dim=1)


def create_directories(config):
    """
    generate needed directories inside the root project
    """
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config.save_best_model_path), exist_ok=True)
    os.makedirs(os.path.dirname(config.save_last_model_path), exist_ok=True)


def create_data_loaders(params, config):
    mempool = cp.get_default_memory_pool()
    pinned_mempool = cp.get_default_pinned_memory_pool()

    os.makedirs(config.data_dir, exist_ok=True)

    data_paths = {
        "train": os.path.join(config.data_dir, "train", "data.pth"),
        "val": os.path.join(config.data_dir, "val", "data.pth"),
        "test": os.path.join(config.data_dir, "test", "data.pth"),
    }

    requested_meta = {
        "epsilon": params.epsilon,
        "data_set_size": params.data_set_size,
        "purity": params.purity,
        "d": params.d,
        "m": params.m,
    }

    def _generate_and_save():
        print("Generating data...")
        train_tuple, val_tuple, test_tuple = generate_data(
            params.epsilon,
            params.data_set_size,
            params.purity,
            params.d,
            params.m,
            (None, None),
        )

        train_data_local = (cp.asnumpy(train_tuple[0]), cp.asnumpy(train_tuple[1]))
        val_data_local = (cp.asnumpy(val_tuple[0]), cp.asnumpy(val_tuple[1]))
        test_data_local = (cp.asnumpy(test_tuple[0]), cp.asnumpy(test_tuple[1]))

        mempool.free_all_blocks()
        pinned_mempool.free_all_blocks()

        seq_len = int(train_data_local[0].shape[2])
        meta_with_seq = {**requested_meta, "seq_len": seq_len}
        print(f"Dataset sequence length (diffusion steps): {seq_len}")

        print("Saving generated data for consistent evaluation...")
        for key, data in zip(["train", "val", "test"], [train_data_local, val_data_local, test_data_local]):
            sample_dir = os.path.join(config.data_dir, key)
            os.makedirs(sample_dir, exist_ok=True)
            torch.save({"data": data, "meta": meta_with_seq}, data_paths[key], pickle_protocol=5)
        print(f"Data saved to {config.data_dir}")
        return train_data_local, val_data_local, test_data_local

    data_exists = all(os.path.exists(p) for p in data_paths.values())
    if data_exists:
        print(f"Loading existing data from {config.data_dir}...")
        train_blob = torch.load(data_paths["train"], weights_only=False)
        val_blob = torch.load(data_paths["val"], weights_only=False)
        test_blob = torch.load(data_paths["test"], weights_only=False)

        saved_meta = train_blob.get("meta", {})
        print(
            "Dataset parameters:\n"
            f"  epsilon        = {saved_meta.get('epsilon')}\n"
            f"  data_set_size  = {saved_meta.get('data_set_size')}\n"
            f"  purity         = {saved_meta.get('purity')}\n"
            f"  d              = {saved_meta.get('d')}\n"
            f"  m              = {saved_meta.get('m')}\n"
            f"  seq_len        = {saved_meta.get('seq_len', 'unknown (pre-existing dataset)')}"
        )

        _GENERATION_KEYS = {"epsilon", "data_set_size", "purity", "d", "m"}
        saved_gen  = {k: v for k, v in saved_meta.items()  if k in _GENERATION_KEYS}
        request_gen = {k: v for k, v in requested_meta.items() if k in _GENERATION_KEYS}

        if saved_gen == request_gen:
            print("Loaded existing data")
            train_data = train_blob["data"]
            val_data = val_blob["data"]
            test_data = test_blob["data"]
        else:
            error_str = (
                "Loaded dataset parameters do not match requested run parameters. "
                f"Requested: {request_gen}, loaded: {saved_gen}. "
                "Please point to a matching data_dir or remove the cached dataset."
            )
            print(error_str)
            raise ValueError(error_str)
    else:
        train_data, val_data, test_data = _generate_and_save()

    train_loader = DataLoader(PairsDataLoader(train_data, use_only_seq_sides=config.use_only_seq_sides),
                              batch_size=params.batch_size, shuffle=True)
    val_loader = DataLoader(PairsDataLoader(val_data, use_only_seq_sides=config.use_only_seq_sides),
                            batch_size=params.batch_size)
    test_loader = DataLoader(PairsDataLoader(test_data, use_only_seq_sides=config.use_only_seq_sides),
                             batch_size=params.batch_size)

    print(
        f"Sample Sizes:\n"
        f"Number of Train Samples\t{len(train_loader) * params.batch_size}\tNumber of Batches:\t{len(train_loader)}\n"
        f"Number of Vali Samples\t{len(val_loader) * params.batch_size}\tNumber of Batches:\t{len(val_loader)}\n"
        f"Number of Test Samples\t{len(test_loader) * params.batch_size}\tNumber of Batches:\t{len(test_loader)}"
    )

    return train_loader, val_loader, test_loader


def build_experiment_name(config):
    """
    generate unique and meaningful experiment filename each run
    Returns: str
    """

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    return (f"{timestamp}_d{config.d}_h{config.hidden_dim}"
            f"_purity{config.purity}_eps{config.epsilon}"
            f"lr{config.learning_rate}_")


def choose_model(model_name, params, conf, **model_kwargs):
    """
    Factory function to instantiate models by filename.

    Args:
        model_name: Name of the model architecture
        params: RunParams object containing data/training configuration
        conf: Config object containing device and system settings
        **model_kwargs: Optional model-specific hyperparameters to override defaults

    Returns:
        Model instance moved to the appropriate device

    Example:
        # Use defaults
        model = choose_model("VisionTransformer", params, conf)

        # Override specific hyperparameters
        model = choose_model("VisionTransformer", params, conf,
                           patch_size=16, embed_dim=256, depth=8)
    """
    print(f"Training the following model: {model_name}")
    image_res = 2 ** params.d
    in_ch = 2 * params.d
    out_ch = 1

    def _vit_patch_for_resolution(resolution: int) -> int:
        return min(16, max(2, resolution // 4))

    def _warn_if_untested_d(name: str):
        if params.d < 3 or params.d > 7:
            print(f"WARNING: {name} with d={params.d} was not tested thoroughly (tested range: 3 <= d <= 7).")

    def _vit_defaults_for_d() -> dict:
        if params.d <= 4:
            embed_dim, depth, num_heads = 256, 6, 8
        elif params.d <= 6:
            embed_dim, depth, num_heads = 384, 8, 8
        elif params.d <= 8:
            embed_dim, depth, num_heads = 512, 10, 8
        else:
            embed_dim, depth, num_heads = 512, 12, 8

        return {
            "in_ch": in_ch,
            "out_ch": out_ch,
            "img_size": image_res,
            "patch_size": _vit_patch_for_resolution(image_res),
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "mlp_ratio": 4.0,
            "dropout": 0.1,
            "keep_input_spatial": False,
        }

    def _unet_attention_enhanced_defaults_for_d() -> dict:
        stages = max(1, params.d - 1)
        growth = (1, 2, 4, 6, 8, 10, 12, 12, 12, 12)
        ch_mult = growth[:stages] if stages <= len(growth) else growth + (12,) * (stages - len(growth))

        if params.d <= 4:
            base_ch, num_res_blocks, num_heads = 64, 3, 8
        elif params.d <= 6:
            base_ch, num_res_blocks, num_heads = 48, 2, 4
        elif params.d <= 8:
            base_ch, num_res_blocks, num_heads = 32, 2, 4
        else:
            base_ch, num_res_blocks, num_heads = 24, 1, 2

        attention_resolutions = tuple(
            sorted(set([max(0, stages - 3), max(0, stages - 2)]))
        )

        return {
            "in_ch": in_ch,
            "out_ch": out_ch,
            "img_size": 2,
            "base_ch": base_ch,
            "ch_mult": ch_mult,
            "num_res_blocks": num_res_blocks,
            "attention_resolutions": attention_resolutions,
            "num_heads": num_heads,
            "dropout": 0.15,
            "use_pos_enc_input": True,
            "target_resolution": image_res,
        }

    def _dncnn_defaults_for_d() -> dict:
        if params.d <= 4:
            width, num_layers = 64, 15
        elif params.d <= 6:
            width, num_layers = 80, 19
        elif params.d <= 8:
            width, num_layers = 96, 23
        else:
            width, num_layers = 112, 27

        return {
            "in_ch": in_ch,
            "out_ch": out_ch,
            "width": width,
            "num_layers": num_layers,
            "use_bn": True,
            "act": "silu",
            "target_resolution": image_res,
        }

    if model_name == "VisionTransformer":
        _warn_if_untested_d("VisionTransformer")
        defaults = _vit_defaults_for_d()
        defaults.update(model_kwargs)
        return SpatialToCompactOutput(VisionTransformerDenoiser(**defaults).to(conf.device), image_res)

    elif model_name == "Unet":
        defaults = {
            "in_ch": in_ch,
            "out_ch": out_ch,
            "base_ch": 48,
            "ch_mult": (1, 2, 3, 4),
            "num_res_blocks": 2,
            "dropout": 0.15,
            "min_resolution": 2,
            "target_resolution": image_res,
        }
        defaults.update(model_kwargs)
        return SpatialToCompactOutput(PlainUNetAdaptive(**defaults).to(conf.device), image_res)

    elif model_name == "UnetAttentionEnhanced":
        _warn_if_untested_d("UnetAttentionEnhanced")
        defaults = _unet_attention_enhanced_defaults_for_d()
        defaults.update(model_kwargs)
        return SpatialToCompactOutput(UNetAttentionEnhanced(**defaults).to(conf.device), image_res)

    elif model_name == "UnetAttention":
        defaults = {
            "in_ch": in_ch,
            "out_ch": out_ch,
            "base_ch": 48,
        }
        defaults.update(model_kwargs)
        return SpatialToCompactOutput(DenoiseUNet(**defaults).to(conf.device), image_res)

    elif model_name == "DnCNN":
        _warn_if_untested_d("DnCNN")
        defaults = _dncnn_defaults_for_d()
        defaults.update(model_kwargs)
        return SpatialToCompactOutput(DnCNNLike(**defaults).to(conf.device), image_res)

    elif model_name == "QuantumDecompression":
        defaults = {
            "d": params.d,
            "in_ch": in_ch,
            "out_ch": out_ch,
            "base_ch": 48,
            "ch_decay": (1.0, 0.75, 0.5, 0.5, 0.25),
            "num_res_blocks": 1,
            "use_attention": (False, False, False, False, False, False, False, False),
            "num_heads": 2,
            "dropout": 0.1,
        }
        defaults.update(model_kwargs)
        return SpatialToCompactOutput(QuantumDecompressionNet(**defaults).to(conf.device), image_res)

    else:
        raise ValueError(f"Unknown model name: {model_name}. "
                         f"Available models: VisionTransformer, Unet, UnetAttentionEnhanced, "
                         f"UnetAttention, DnCNN, QuantumDecompression")


def main(checkpoint_path=None, run_params=RunParams(), config=Config(), model_name="VisionTransformer"):
    print(run_params)
    create_directories(config)
    print(f"Attempting to use {config.device}")

    train_loader, val_loader, test_loader = create_data_loaders(run_params, config)
    model = choose_model(model_name, run_params, config)

    optimizer = torch.optim.AdamW(model.parameters(), lr=run_params.learning_rate, weight_decay=run_params.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=10,
        min_lr=1e-7
    )

    engine = DenoiseEngine(
        configuration=config,
        run_parameters=run_params,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        config=EngineConfig.from_config(config),
        criterion=run_params.get_criterion_func(),
    )

    if checkpoint_path:
        print(f"Loading checkpoint from {checkpoint_path}")
        start_epoch = engine.load_checkpoint(checkpoint_path, strict=True)
        print(f"Resuming training from epoch {start_epoch + 1}")

    result = engine.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=run_params.num_epochs,
        test_loader=test_loader,
        checkpoint_best_name="best.pth",
        checkpoint_last_name="last.pth",
        validate_with_ema=True,
        verbose=True,
    )

    print("Best epoch:", result["best_epoch"], "Best val Fidelity:", result["best_val_fidelity"])
    print(result)
    visualize_and_save(result, engine, train_loader, val_loader, test_loader, outdir=config.ckpt_dir)


if __name__ == "__main__":
    main()

