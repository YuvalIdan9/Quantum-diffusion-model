# Quantum Diffusion Model

These experiments train neural networks to estimate an initial quantum state from simulated weak-measurement trajectories. The simulator starts with a known state, adds noise over a sequence of steps, and supplies the original state as a reference for evaluation. Fidelity measures how closely a prediction matches its reference.

The single-qubit LSTM works with three-component Bloch vectors. The multi-qubit models work with density matrices, storing real and imaginary parts in separate channels. One experiment takes only the local state of each qubit and predicts a global state. Its fidelity measures reconstruction on the simulated data distribution. Local states alone do not uniquely determine the global state.

## First run on CPU

Use Python 3.11. From a terminal on macOS or Linux:

```bash
git clone https://github.com/YuvalIdan9/Quantum-diffusion-model.git
cd Quantum-diffusion-model
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python qubit/main_lstm.py --smoke
```

The smoke run generates 10 trajectories, trains for one epoch, prints the mean fidelity on the three held-out trajectories, and saves `single_qubit_smoke.png` in the current directory. The score varies with the random samples and weights. Omit `--smoke` to run the full dataset-size sweep.

Two more checks run from the repository root:

```bash
python -m pytest -q
python multi_qubit_light_dataset_compressed2full/diffusion_pipeline/model_architectures/model_decompression.py
```

The test suite checks single-qubit states and skips the separable data test when CuPy is absent. The model example passes four synthetic inputs of shape `(10, 2, 2)` through the decompression network. Each output has shape `(2, 32, 32)`, the real and imaginary channels of a five-qubit matrix.

## Multi-qubit training on NVIDIA GPUs

The multi-qubit generators use CuPy. In the Python environment above, install a CUDA 12-compatible PyTorch build for your GPU using the [PyTorch installer](https://pytorch.org/get-started/locally/), then run:

```bash
python -m pip install -r requirements-cuda.txt
python -c "import torch, cupy; assert torch.cuda.is_available(); print(cupy.arange(3).get())"
python -m pytest -q
```

Choose one command below. Run each from the repository root in a POSIX shell. The parentheses keep datasets and outputs in the experiment directory.

| Experiment | Command |
|---|---|
| Denoise full density matrices with a vision transformer by default | `(cd multi_qubit && python diffusion_main.py)` |
| Learn the reverse full-matrix trajectory with an LSTM | `(cd multi_qubit && python lstm_main.py)` |
| Predict a global matrix from local qubit states | `(cd multi_qubit_light_dataset_compressed2full && python diffusion_main.py)` |
| Compare training sizes using subsets of one dataset | `(cd multi_qubit_light_dataset_compressed2full && python multi_data_main.py)` |
| Repeat training on a fresh dataset for each size | `(cd multi_qubit_light_dataset_compressed2full && python multi_data_fresh_main.py)` |
| Train an LSTM on separable states | `(cd multi_qubit_seperable && python main.py)` |

### Training settings

Edit the experiment's `RunParams` before launching. The single-run defaults are:

| Experiment | Qubits | Noise strength | Trajectories | Batch size | Epochs |
|---|---:|---:|---:|---:|---:|
| [Full-matrix diffusion](multi_qubit/diffusion_pipeline/general_configurations.py) | 6 | 0.18 | 10,000 | 256 | 10 |
| [Full-matrix LSTM](multi_qubit/lstm_pipeline/Configurations.py) | 5 | 0.18 | 20,000 | 16 | 400 |
| [Local-to-global diffusion](multi_qubit_light_dataset_compressed2full/diffusion_pipeline/general_configurations.py) | 5 | 0.12 | 15,000 | 300 | 50 |
| [Separable LSTM](multi_qubit_seperable/Configurations.py) | 10 | 0.10 | 2,000 | 64 | 200 |

### Results

Diffusion runs write checkpoints and evaluation outputs under the experiment's `diffusion_outputs/` directory. Dataset sweeps record the model name, dataset size, and test fidelity in `fidelity_results.jsonl`. To regenerate the figure, pass your sweep's results file:

```bash
python multi_qubit_light_dataset_compressed2full/plot_fidelity.py path/to/fidelity_results.jsonl
```

The PNG is written beside the input file. For repeated runs, the curve shows the mean and the band shows one standard deviation.

![Example density matrices for a noisy input, model prediction, and reference state](readme_res/from%20right%20to%20left,%20noisy%20pred%20and%20gt.png)

![Average fidelity across training dataset sizes](readme_res/average%20fid%20as%20a%20function%20of%20training%20set%20size.png)

Architecture diagrams: [attention U-Net](readme_res/enhanced-unet%20block%20architecture.png) and [vision transformer](readme_res/visiontransform%20block%20archtecture.png).

## License and citation

For academic use, cite Yuval Idan, Ofek Nourian, Elad Mentovich, Taylor L. Patti, and Eliahu Cohen (2026), [*Quantum Error Mitigation with Diffusion-Like Models*, arXiv:2608.05382](https://arxiv.org/abs/2608.05382).

See the [Academic Non-Commercial License](LICENSE) for permitted uses. To identify the software version used in an experiment, record the repository URL and the commit from `git rev-parse HEAD`.
