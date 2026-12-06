from datetime import datetime
import os
import uuid

from torch.utils.data import DataLoader
import torch
from lstm_pipeline.Configurations import Config, RunParams
from lstm_pipeline.MatrixDataset import MatrixDataset
from data_generation.quantum_process_generate import generate_data

from lstm_pipeline.Trainer import Trainer
from lstm_pipeline.visualization import (
    plot_qbit_graphs,
    plot_pred_target_matrix_seq,
)


def create_directories(config):
    """
    generate needed directories inside the root project
    """
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config.save_best_model_path), exist_ok=True)
    os.makedirs(os.path.dirname(config.save_last_model_path), exist_ok=True)


def create_data_loaders(params, data_dir):
    """
    generate torch DataLoader objects from torch.utils.data, for train, validation and test
    Returns: (train_loader, val_loader, test_loader)
    """
    os.makedirs(data_dir, exist_ok=True)
    print("Generating data...")
    train_data, val_data, test_data, contexts = generate_data(params.epsilon, params.data_set_size, params.purity, params.d,
                                                    params.m)
    print(f"building Dataloaders with sequence size: {train_data.shape[2]} and Matrix Shape: {train_data.shape[3:]}\n")

    data_sets = {'train': train_data, 'val': val_data, 'test': test_data}

    for key, data in data_sets.items():
        sample_dir = os.path.join(data_dir, key)
        os.makedirs(sample_dir, exist_ok=True)
        torch.save(data, os.path.join(sample_dir, 'data.pth'),  pickle_protocol=5,)

    train_data = torch.load(os.path.join(data_dir, 'train', 'data.pth'), weights_only=False)
    val_data = torch.load(os.path.join(data_dir, 'val', 'data.pth'), weights_only=False)
    test_data = torch.load(os.path.join(data_dir, 'test', 'data.pth'), weights_only=False)

    train_dataset = MatrixDataset(train_data)
    val_dataset = MatrixDataset(val_data)
    test_dataset = MatrixDataset(test_data)

    train_loader = DataLoader(MatrixDataset(train_data), batch_size=params.batch_size, shuffle=True)
    val_loader = DataLoader(MatrixDataset(val_data), batch_size=params.batch_size)
    test_loader = DataLoader(MatrixDataset(test_data), batch_size=params.batch_size)


    print(f"Sample Sizes: \n"
          f"Number of Train Samples\t{len(train_loader) * params.batch_size}\tN umber of Batches:\t{len(train_loader)}\n"
          f"Number of Vali Samples\t{len(val_loader) * params.batch_size}\tNumber of Batches:\t{len(val_loader)}\n"
          f"Number of Test Samples\t{len(test_loader) * params.batch_size}\tNumber of Batches:\t{len(test_loader)}")

    return train_loader, val_loader, test_loader


def build_experiment_name(config):
    """
    generate unique and meaningful experiment name each run
    Returns: str
    """

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    return (f"{timestamp}_d{config.d}_h{config.hidden_dim}"
            f"_purity{config.purity}_eps{config.epsilon}"
            f"lr{config.learning_rate}_")


def visualize(metrics, config, max_fig_save=4):
    preds, ground_turth = metrics['pred_seq'], metrics['gt_seq']

    for i in range(min(preds.shape[0], max_fig_save)):
        plot_pred_target_matrix_seq(preds[i],
                                    ground_turth[i],
                                    f'{config.vis_folder_path}\\{uuid.uuid4().hex}.png',
                                    config=config)



def main():
    """
    Runs the main script of training and or visualization based on the RunParams parameters
    """
    run_params = RunParams()
    print(run_params)
    config = Config()
    create_directories(config)
    print(f'Attempting to use {config.device}')

    train_loader, val_loader, test_loader = create_data_loaders(run_params, config.data_dir)
    trainer = Trainer(train_loader, val_loader, test_loader, run_params, config)

    if config.train_from_scratch:
        trainer.train()

    trainer.load_model(mode='best')
    test_metrics = trainer.test_model()
    visualize(test_metrics, config)


if __name__ == "__main__":
    main()
