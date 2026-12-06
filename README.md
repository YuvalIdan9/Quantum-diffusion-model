# Quantum Diffusion Model

**Paper:** Yuval Idan, Ofek Nourian, Elad Mentovich, Taylor L. Patti, and Eliahu Cohen (2026). [*Quantum Error Mitigation with Diffusion-Like Models*](https://arxiv.org/abs/2608.05382). arXiv:2608.05382 [quant-ph].

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" alt="Python 3.11"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/License-Academic--NC-red" alt="License: Academic NC"/>
  <img src="https://img.shields.io/badge/Status-Research-yellow" alt="Status: Research"/>
  <img src="https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white" alt="CUDA 12"/>
</p>

Can a neural network recover a useful estimate of a quantum state after noise has erased some of its information? We study this question on simulated trajectories, where the initial state is known and reconstruction fidelity can be measured directly.

<p align="center">
  <img src="readme_res/from right to left, noisy pred and gt.png" alt="Noisy input, model prediction, and ground truth density matrices" width="90%"/>
</p>

*Example reconstruction comparing the noisy state, the model prediction, and the original state.*

## How the experiments work

**Forward process.** Starting from a pure state, the simulator applies weak measurements in randomly selected Pauli bases. The interaction strength ε controls the disturbance at each step. The resulting trajectory follows ρ₀ → ρ₁ → … → ρₜ, from the initial state to a noisier state.

**Learned denoising.** The models use examples from this simulated channel to estimate earlier states. The LSTM learns the sequence in reverse. The diffusion models represent a density matrix as two image channels, one real and one imaginary. Their default objective combines a fidelity penalty with an elementwise reconstruction loss:

```text
loss = w_fid × (1 − fidelity) + w_L1 × L1_error
```

| Experiment directory | What the model learns |
|---|---|
| [Single qubit](qubit/) | An LSTM reconstructs a trajectory of three-component Bloch vectors. |
| [Full matrix](multi_qubit/) | An LSTM or denoiser uses full density matrices, which retain correlations between qubits. |
| [Local to global](multi_qubit_light_dataset_compressed2full/) | A model takes one reduced 2 × 2 matrix per qubit and estimates the global state. Local states alone do not determine the correlations, so fidelity depends on the training distribution. |
| [Separable states](multi_qubit_seperable/) | An LSTM learns trajectories of separable registers, providing a comparison with the entangled-state experiments. |

### Model architectures

The attention U-Net combines local convolutional features across resolutions through skip connections. The vision transformer divides the matrix representation into patches and uses attention between them. The diagrams show the building blocks used by each denoiser.

<p align="center">
  <img src="readme_res/enhanced-unet block architecture.png" alt="Enhanced U-Net Block" width="45%"/>
  &nbsp;&nbsp;
  <img src="readme_res/visiontransform block archtecture.png" alt="Vision Transformer Block" width="45%"/>
</p>
<p align="center"><em>Left: Enhanced U-Net block with attention. &nbsp; Right: Vision Transformer block.</em></p>

### Fidelity versus training set size

The dataset-size sweeps measure how reconstruction fidelity on held-out states changes as more training trajectories become available. The figure shows the average across evaluation examples.

<p align="center">
  <img src="readme_res/average fid as a function of training set size.png" alt="Fidelity vs. Dataset Size" width="60%"/>
</p>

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

## License and citation

For academic use, cite Yuval Idan, Ofek Nourian, Elad Mentovich, Taylor L. Patti, and Eliahu Cohen (2026), [*Quantum Error Mitigation with Diffusion-Like Models*, arXiv:2608.05382](https://arxiv.org/abs/2608.05382).

See the [Academic Non-Commercial License](LICENSE) for permitted uses. To identify the software version used in an experiment, record the repository URL and the commit from `git rev-parse HEAD`.
