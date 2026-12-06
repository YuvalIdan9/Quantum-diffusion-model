import gc
import torch
from functions import density_metrices, generate_IC_POVM, diffusion_process, bloch_to_vector, vec_to_bloch, inv_prop
from print_vec import print_sequance
from lstm_model import AffineLSTMModel, train_model
from torch.utils.data import TensorDataset, DataLoader
from generate_data import generate_data
import argparse
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description="Train and evaluate the single-qubit LSTM.")
parser.add_argument("--smoke", action="store_true", help="Train for one epoch on 10 trajectories.")
smoke = parser.parse_args().smoke

d = [10] if smoke else [50, 100, 200, 300,400,500,600,700,800,900,1000,1100,1200,1300,1400,1500]
N_RUNS = 1 if smoke else 10
successes = []
print(torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for data_set_size in d:
    run_fidelities = []
    center = [0, 0]
    equ = 1
    epsilon = 0.1
    for run in range(N_RUNS):
        rho_out_vec = generate_data(epsilon, data_set_size, equ, center)
        rho_out_vec = rho_out_vec.to(dtype=torch.float32)
        test_data, train_data = torch.split(rho_out_vec, [int(0.3 * data_set_size), data_set_size - int(0.3 * data_set_size)],
                                            dim=0)
        model = AffineLSTMModel().to(dtype=torch.float32).to(device)
        batch_size = 64
        train_data = train_data
        train_loader = DataLoader(train_data.flip(1), batch_size=batch_size, shuffle=True)
        train_model(model, train_loader, num_epochs=1 if smoke else 250)
        test_data = torch.flip(test_data, [1])
        initial_state = test_data[:, 0, :].to(device)

        model.eval()
        model.reset_states()
        with torch.no_grad():
            predict = model.predict_sequence(initial_state, train_data.size(1))
            norms = predict.norm(dim=-1)
            mask = norms > 1
            predict[mask] = predict[mask] / norms[mask].unsqueeze(-1)
            prediction_state = torch.empty(predict.size(0), predict.size(1), 2, 2).to(dtype=torch.complex128)
            prediction_state = prediction_state.to(device="cpu")
            eval_device = torch.device("cpu")
            for i in range(test_data.size(0)):
                for j in range(test_data.size(1)):
                    prediction_state[i, j, :] = vec_to_bloch(predict[i, j, :].to(eval_device))
            test_data_rho = vec_to_bloch(test_data)
            average_fid = 0
            avanorm = 0
            test_data_rho = test_data_rho.to(eval_device)
            for i in range(test_data_rho.size(0)):
                average_fid += torch.trace(test_data_rho[i, -1, :] @ prediction_state[i, -1, :].to(dtype=torch.complex128))
                avanorm += torch.trace(prediction_state[i, -1, :].to(dtype=torch.complex128) @ (prediction_state[i, -1, :].conj().t())) ** 2
            average_fid = average_fid / test_data_rho.size(0)
            avanorm = avanorm / test_data_rho.size(0)
        x = average_fid.item() if hasattr(average_fid, 'item') else average_fid
        fid_val = (x.real if isinstance(x, complex) else float(x))
        run_fidelities.append(fid_val)
        print(f"  d = {data_set_size}, run {run + 1}/{N_RUNS}  ->  fidelity = {fid_val:.6f}")

        if not smoke and data_set_size == d[-1] and run == N_RUNS - 1:
            n_show = min(prediction_state.size(0), 6)
            for i in range(n_show):
                print_sequance(test_data[i], predict[i], title=f"Sample {i + 1}")

        del model, rho_out_vec, train_data, test_data, train_loader, initial_state, predict
        del prediction_state, test_data_rho, norms, mask
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    mean_fid = sum(run_fidelities) / N_RUNS
    successes.append(mean_fid)
    print(f"Dataset size: {data_set_size}  ->  Mean fidelity (over {N_RUNS} runs): {mean_fid:.6f}\n")

print("\n--- Mean fidelity vs dataset size ---")
for ds, s in zip(d, successes):
    print(f"  d = {ds}:  mean fidelity = {float(s):.6f}")

fig, ax = plt.subplots(figsize=(9, 5.5), facecolor='white')
ax.set_facecolor('white')
successes_plot = [float(s) for s in successes]
ax.plot(d, successes_plot, marker='o', linestyle='-', linewidth=2.5, markersize=10,
        color='#2563eb', markerfacecolor='#3b82f6', markeredgecolor='#1e40af', markeredgewidth=1.5,
        label=f'Mean fidelity (over {N_RUNS} runs)')
ax.set_xlabel('Number of Training Examples', fontsize=12, fontweight='500')
ax.set_ylabel('Fidelity', fontsize=12, fontweight='500')
ax.tick_params(axis='both', labelsize=10)
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='lower right', fontsize=10)
ax.set_xlim(min(d) - 200, max(d) + 200)
ax.set_ylim(0, 1.05)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_color('#cbd5e1')
plt.tight_layout()
if smoke:
    fig.savefig("single_qubit_smoke.png")
else:
    plt.show()
