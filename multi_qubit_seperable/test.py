from data_class import MyDataset
import torch
from torch.utils.data import DataLoader
from quantum_process_generate_sep import generate_data_d
import cupy as cp


def test_data(train, test):
    test = test[0] + 1j * test[1]
    train = train[0] + 1j * train[1]
    traces_test = cp.einsum('...ii', test)
    traces_train = cp.einsum('...ii', train)
    try:
        assert cp.allclose(traces_test, 1, atol=1e-6) and cp.allclose(traces_train, 1, atol=1e-6)
        print("✅ Test passed: every trace is (approximately) 1.")
    except AssertionError:
        print("❌ Test failed: at least one trace is not 1!")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
epsilon = 0.09
d = 1
data_set_size = 5_000
batch_size = 32
num_epochs = 50
purity = 0.7
learning_rate = 1e-3
train, test = generate_data_d(epsilon, data_set_size, purity, d)

test_data(train, test)
dataset = MyDataset(train)
loader = DataLoader(dataset,
                    batch_size=64,
                    shuffle=True,
                    num_workers=0)

for x, y in loader:
    for i in range(x.shape[0]):
        geometric_fidelity(x[i], y[i])
    pass
