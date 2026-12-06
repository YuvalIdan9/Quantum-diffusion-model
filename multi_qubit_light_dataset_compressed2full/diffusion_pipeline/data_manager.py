"""
Data management for quantum diffusion model.
Handles data generation, saving, and loading in both single-file and batched formats.
"""

import os
import numpy as np
import cupy as cp
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffusion_pipeline.pairs_dataloader import PairsDataLoader
from data_generation.process_generate_compressed2full import generate_data


def get_data_paths(data_dir):
    """Get file paths for single-file format (train/val/test)."""
    return {
        'train': os.path.join(data_dir, 'train', 'data.pth'),
        'val': os.path.join(data_dir, 'val', 'data.pth'),
        'test': os.path.join(data_dir, 'test', 'data.pth'),
    }


def get_batch_files(data_dir, split):
    """
    Get all batch files for a given split (train/val/test).
    Returns sorted list of batch file paths.
    """
    split_dir = os.path.join(data_dir, split)
    if not os.path.exists(split_dir):
        return []

    batch_files = []
    for filename in os.listdir(split_dir):
        if filename.startswith('data_batch_') and filename.endswith('.pth'):
            batch_files.append(os.path.join(split_dir, filename))

    batch_files.sort(key=lambda x: int(os.path.basename(x).split('_')[2].split('.')[0]))
    return batch_files


def load_and_concatenate_batches(batch_files):
    """
    Load all batch files and concatenate them along the sample dimension.
    Returns concatenated data (as tuple of compressed, full) and metadata from first batch.
    """
    if not batch_files:
        return None, None

    all_compressed = []
    all_full = []
    meta = None

    print(f"Loading {len(batch_files)} batch files...")
    for batch_file in tqdm(batch_files):
        blob = torch.load(batch_file, weights_only=False)
        data = blob["data"]
        all_compressed.append(data[0])
        all_full.append(data[1])
        if meta is None:
            meta = blob["meta"]

    concatenated_compressed = np.concatenate(all_compressed, axis=1)
    concatenated_full = np.concatenate(all_full, axis=1)

    return (concatenated_compressed, concatenated_full), meta


def generate_and_save(params, data_dir, requested_meta, config, mempool=cp.get_default_memory_pool(), pinned_mempool=cp.get_default_pinned_memory_pool()):
    """
    Generate quantum data and save to disk.

    Args:
        params: RunParams with data generation settings
        data_dir: Directory to save data
        requested_meta: Metadata dict for the dataset
        config: Config with save_as_batches and samples_per_batch_file settings
        mempool: CuPy memory pool
        pinned_mempool: CuPy pinned memory pool
    """

    if config.save_as_batches:
        samples_per_batch = config.samples_per_batch_file
        num_batches = (params.data_set_size + samples_per_batch - 1) // samples_per_batch

        print(f"Generating {params.data_set_size} samples across {num_batches} batch files")
        print(f"Samples per batch file: {samples_per_batch}, matrix size: [{2 ** params.d}, {2 ** params.d}] (d = {params.d})")

        context = (None, None)
        samples_generated = 0

        for batch_idx in tqdm(range(num_batches)):
            samples_this_batch = min(samples_per_batch, params.data_set_size - samples_generated)

            train_data, val_data, test_data = generate_data(
                params.epsilon,
                samples_this_batch,
                params.purity,
                params.d,
                params.m,
                context
            )

            train_data = (cp.asnumpy(train_data[0]), cp.asnumpy(train_data[1]))
            val_data = (cp.asnumpy(val_data[0]), cp.asnumpy(val_data[1]))
            test_data = (cp.asnumpy(test_data[0]), cp.asnumpy(test_data[1]))

            samples_generated += samples_this_batch

            mempool.free_all_blocks()
            pinned_mempool.free_all_blocks()

            for key, data in zip(['train', 'val', 'test'], [train_data, val_data, test_data]):
                sample_dir = os.path.join(data_dir, key)
                os.makedirs(sample_dir, exist_ok=True)
                batch_filename = f"data_batch_{batch_idx}.pth"
                batch_path = os.path.join(sample_dir, batch_filename)
                torch.save(
                    {
                        "data": data,
                        "meta": requested_meta,
                    },
                    batch_path,
                    pickle_protocol=5
                )

        print(f"✓ Data saved to {data_dir} (generated {samples_generated} samples total)")

    else:
        print(f"Generating {params.data_set_size} samples, matrix size: [{2 ** params.d}, {2 ** params.d}] (d = {params.d})")

        train_data, val_data, test_data = generate_data(
            params.epsilon,
            params.data_set_size,
            params.purity,
            params.d,
            params.m,
            (None, None)
        )

        train_data = (cp.asnumpy(train_data[0]), cp.asnumpy(train_data[1]))
        val_data = (cp.asnumpy(val_data[0]), cp.asnumpy(val_data[1]))
        test_data = (cp.asnumpy(test_data[0]), cp.asnumpy(test_data[1]))

        mempool.free_all_blocks()
        pinned_mempool.free_all_blocks()

        data_paths = get_data_paths(data_dir)
        for key, data in zip(['train', 'val', 'test'], [train_data, val_data, test_data]):
            sample_dir = os.path.join(data_dir, key)
            os.makedirs(sample_dir, exist_ok=True)
            torch.save(
                {
                    "data": data,
                    "meta": requested_meta,
                },
                data_paths[key],
                pickle_protocol=5
            )

        print(f"✓ Data saved to {data_dir} (single-file format)")


def _detect_data_format(data_dir):
    """
    Detect what data format exists in the directory.

    Returns:
        tuple: (format_type, data_info)
            format_type: "batches", "single_files", or "none"
            data_info: dict with format-specific information
    """
    train_batches = get_batch_files(data_dir, 'train')
    val_batches = get_batch_files(data_dir, 'val')
    test_batches = get_batch_files(data_dir, 'test')
    batches_exist = all([train_batches, val_batches, test_batches])

    if batches_exist:
        print("Existing Datatype: Batch Files")
        return "batches", {
            'train': train_batches,
            'val': val_batches,
            'test': test_batches
        }

    data_paths = get_data_paths(data_dir)
    single_files_exist = all(os.path.exists(p) for p in data_paths.values())

    if single_files_exist:
        print("Existing Datatype: Single Files")
        return "single_files", data_paths

    return "none", {}


def _load_batch_format(batch_info):
    """Load data in batch format and return metadata."""
    train_batches = batch_info['train']
    first_batch = torch.load(train_batches[0], weights_only=False)
    saved_meta = first_batch["meta"]
    data = first_batch["data"]
    samples_per_batch = data[0].shape[1] if isinstance(data, tuple) else data.shape[1]

    print(f"Found {len(train_batches)} batch files...")

    return {
        'format': 'batches',
        'train_batches': train_batches,
        'val_batches': batch_info['val'],
        'test_batches': batch_info['test'],
        'samples_per_batch': samples_per_batch,
        'meta': saved_meta,
        'use_lazy': True
    }


def _load_single_file_format(data_paths):
    """Load data in single-file format."""
    print(f"Loading existing data (single-file format)...")

    train_blob = torch.load(data_paths['train'], weights_only=False)
    val_blob = torch.load(data_paths['val'], weights_only=False)
    test_blob = torch.load(data_paths['test'], weights_only=False)

    return {
        'format': 'single_files',
        'train_data': train_blob["data"],
        'val_data': val_blob["data"],
        'test_data': test_blob["data"],
        'meta': train_blob["meta"],
        'use_lazy': False
    }


def _generate_and_load_data(params, data_dir, requested_meta, config):
    """Generate new data and return it in the appropriate format."""
    generate_and_save(data_dir=data_dir, params=params, requested_meta=requested_meta, config=config)

    if config.save_as_batches:
        train_batches = get_batch_files(data_dir, 'train')
        val_batches = get_batch_files(data_dir, 'val')
        test_batches = get_batch_files(data_dir, 'test')

        first_batch = torch.load(train_batches[0], weights_only=False)
        data = first_batch["data"]
        samples_per_batch = data[0].shape[1] if isinstance(data, tuple) else data.shape[1]

        return {
            'format': 'batches',
            'train_batches': train_batches,
            'val_batches': val_batches,
            'test_batches': test_batches,
            'samples_per_batch': samples_per_batch,
            'meta': first_batch["meta"],
            'use_lazy': True
        }
    else:
        data_paths = get_data_paths(data_dir)
        train_blob = torch.load(data_paths['train'], weights_only=False)
        val_blob = torch.load(data_paths['val'], weights_only=False)
        test_blob = torch.load(data_paths['test'], weights_only=False)

        return {
            'format': 'single_files',
            'train_data': train_blob["data"],
            'val_data': val_blob["data"],
            'test_data': test_blob["data"],
            'meta': train_blob["meta"],
            'use_lazy': False
        }


def _apply_lazy_loading_config(data_info, config):
    """Apply lazy loading configuration and handle format mismatches."""
    use_lazy = data_info['use_lazy']

    if config is not None and config.use_lazy_loading != "auto":
        if config.use_lazy_loading == "always":
            use_lazy = True
        elif config.use_lazy_loading == "never":
            use_lazy = False

    if use_lazy and data_info['format'] != 'batches':
        print("⚠ WARNING: Lazy loading requested but only single-file format available. Loading into memory.")
        use_lazy = False

    if not use_lazy and data_info['format'] == 'batches':
        print("Loading all batch files into memory (use_lazy_loading = 'never')...")
        data_info['train_data'], _ = load_and_concatenate_batches(data_info['train_batches'])
        data_info['val_data'], _ = load_and_concatenate_batches(data_info['val_batches'])
        data_info['test_data'], _ = load_and_concatenate_batches(data_info['test_batches'])

    data_info['use_lazy'] = use_lazy
    return data_info


def _create_dataloaders_from_info(data_info, params):
    """Create PyTorch DataLoaders from data info."""
    if data_info['use_lazy']:
        train_loader = DataLoader(
            PairsDataLoader(batch_files=data_info['train_batches'], samples_per_batch=data_info['samples_per_batch']),
            batch_size=params.batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            PairsDataLoader(batch_files=data_info['val_batches'], samples_per_batch=data_info['samples_per_batch']),
            batch_size=params.batch_size
        )
        test_loader = DataLoader(
            PairsDataLoader(batch_files=data_info['test_batches'], samples_per_batch=data_info['samples_per_batch']),
            batch_size=params.batch_size
        )
    else:
        train_loader = DataLoader(PairsDataLoader(data_info['train_data']), batch_size=params.batch_size, shuffle=True)
        val_loader = DataLoader(PairsDataLoader(data_info['val_data']), batch_size=params.batch_size)
        test_loader = DataLoader(PairsDataLoader(data_info['test_data']), batch_size=params.batch_size)

    return train_loader, val_loader, test_loader


def _print_dataset_info(data_info, requested_meta, train_loader, val_loader, test_loader, params):
    """Print dataset information and statistics."""
    saved_meta = data_info['meta']

    if data_info['use_lazy']:
        print("✓ Using lazy loading (batch files will be loaded on-demand)")
    else:
        print("✓ Loaded existing data")

    meta_str = (
        f"Dataset parameters:\n"
        f"  epsilon        = {saved_meta['epsilon']}\n"
        f"  data_set_size  = {saved_meta['data_set_size']}\n"
        f"  purity         = {saved_meta['purity']}\n"
        f"  d              = {saved_meta['d']}\n"
        f"  m              = {saved_meta['m']}"
    )
    if data_info['use_lazy']:
        meta_str += f"\n  samples_per_batch = {data_info['samples_per_batch']}"
    print(meta_str)

    if saved_meta != requested_meta:
        raise ValueError("Loaded dataset parameters do not match requested parameters")

    print(
        f"Sample Sizes:\n"
        f"Number of Train Samples\t{len(train_loader) * params.batch_size}\tNumber of Batches:\t{len(train_loader)}\n"
        f"Number of Vali Samples\t{len(val_loader) * params.batch_size}\tNumber of Batches:\t{len(val_loader)}\n"
        f"Number of Test Samples\t{len(test_loader) * params.batch_size}\tNumber of Batches:\t{len(test_loader)}"
    )


def create_data_loaders(params, data_dir, config=None):
    """
    Create PyTorch DataLoaders for training, validation, and testing.

    Handles both single-file and batched data formats, with optional lazy loading.

    Args:
        params: RunParams with dataset parameters
        data_dir: Directory containing the data
        config: Config with lazy loading settings (optional)

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    os.makedirs(data_dir, exist_ok=True)

    requested_meta = {
        "epsilon": params.epsilon,
        "data_set_size": params.data_set_size,
        "purity": params.purity,
        "d": params.d,
        "m": params.m,
    }

    format_type, format_info = _detect_data_format(data_dir)

    if format_type == "batches":
        data_info = _load_batch_format(format_info)
    elif format_type == "single_files":
        data_info = _load_single_file_format(format_info)
    else:
        data_info = _generate_and_load_data(params, data_dir, requested_meta, config)

    data_info = _apply_lazy_loading_config(data_info, config)

    train_loader, val_loader, test_loader = _create_dataloaders_from_info(data_info, params)

    _print_dataset_info(data_info, requested_meta, train_loader, val_loader, test_loader, params)

    return train_loader, val_loader, test_loader
