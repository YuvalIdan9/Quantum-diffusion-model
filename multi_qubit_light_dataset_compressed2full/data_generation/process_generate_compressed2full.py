import random
import cupy as cp
import os
from functools import reduce


def kron_list(vecs):
    return reduce(lambda A, B: cp.kron(A, B), vecs)

phase = cp.exp(cp.pi * 1j / 4).item()
universal_set = {
    'I': cp.array([[1, 0], [0, 1]], dtype=cp.complex128),
    'X': cp.array([[0, 1], [1, 0]], dtype=cp.complex128),
    'Y': cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128),
    'Z': cp.array([[1, 0], [0, -1]], dtype=cp.complex128),
    'H': cp.array([[1, 1], [1, -1]], dtype=cp.complex128) / cp.sqrt(2),
    'S': cp.array([[1, 0], [0, 1j]], dtype=cp.complex128),
    'T': cp.array([[1, 0], [0, phase]], dtype=cp.complex128)
}


def generate_data(epsilon, data_set_size, purity, d, m, context=(None, None)):
    ulayer, operatorslayer = context
    rho_out, ulayer = randomize_state(data_set_size, d, m, ulayer)
    density, operatorslayer = diffusion_noise_d(epsilon, rho_out, purity, d, operatorslayer)
    context = (ulayer, operatorslayer)
    comparass_density = local_2x2_blocks_batched(density)
    train_size = int(0.8 * data_set_size)
    val_size = int(0.1 * data_set_size)

    train_datac, val_datac, test_datac = cp.split(density, [train_size, train_size + val_size], axis=0)
    train_data, val_data, test_data = cp.split(comparass_density, [train_size, train_size + val_size], axis=0)

    train_data_real = train_data.real
    train_data_im = train_data.imag
    train_data_sep = cp.stack(
        [train_data_real,
         train_data_im]
    )

    val_data_real = val_data.real
    val_data_im = val_data.imag
    val_data_sep = cp.stack(
        [val_data_real,
         val_data_im]
    )

    test_data_real = test_data.real
    test_data_im = test_data.imag
    test_data_sep = cp.stack(
        [test_data_real,
         test_data_im],
    )

    train_data_realc = train_datac.real
    train_data_imc = train_datac.imag
    train_data_sepc = cp.stack(
        [train_data_realc,
         train_data_imc]
    )

    val_data_realc = val_datac.real
    val_data_imc = val_datac.imag
    val_data_sepc = cp.stack(
        [val_data_realc,
         val_data_imc]
    )

    test_data_realc = test_datac.real
    test_data_imc = test_datac.imag
    test_data_sepc = cp.stack(
        [test_data_realc,
         test_data_imc],
    )

    pool = cp.get_default_memory_pool()
    print(f"Used: {pool.used_bytes() / 1024 ** 2:.2f} MB")
    print(f"Total (cached): {pool.total_bytes() / 1024 ** 2:.2f} MB")

    cp._default_memory_pool = cp.cuda.MemoryPool()
    cp._default_pinned_memory_pool = cp.cuda.PinnedMemoryPool()
    return (train_data_sep, train_data_sepc), (val_data_sep, val_data_sepc), (test_data_sep, test_data_sepc)



def randomize_state(data_set_size, d, m, ulayer):
    psi = density_matrices(data_set_size, d)
    if ulayer is None:
        ulayer = entangelment(d, m)
    psi_col = psi[:, :, None]
    out_col = cp.matmul(ulayer[None, :, :],
                        psi_col)
    out = out_col[:, :, 0]
    rho = cp.einsum('bi,bj->bij', out, out.conj())
    return rho, ulayer

def density_matrices(num_samples: int, d: int) -> cp.ndarray:
    """
    Generate `num_samples` random pure‐state density matrices
    on `d` qubits.  Returns an array of shape (B, 2**d, 2**d).
    """
    rnd = cp.random.rand(num_samples, d, 2)
    theta = rnd[..., 0] * (2*cp.pi)
    phi   = rnd[..., 1] *    cp.pi

    psi = cp.stack([
        cp.cos(theta/2),
        cp.sin(theta/2) * cp.exp(-1j * phi)
    ], axis=-1)



    psi_full = cp.stack([ kron_list(psi[b]) for b in range(num_samples) ],
                        axis=0)

    return psi_full

def entangelment(d, m):
    coins = cp.random.randint(0, d - 1, size=(m, 2), dtype=cp.int64)
    ulayer = cp.eye(2 ** d, dtype=cp.complex128)
    for i in range(m):
        idx0 = coins[i, 0].item()
        idx1 = coins[i, 1].item()
        cnot = generate_cnot(idx0, idx1, d)
        ulayer = cnot @ ulayer
    return ulayer





def generate_cnot(idx0,idx1,d):
    X = universal_set['X']
    p0 = cp.array([[1, 0], [0, 0]], dtype=cp.complex128)
    p1 = cp.array([[0, 0], [0, 1]], dtype=cp.complex128)

    identities = cp.stack([cp.eye(2, dtype=cp.complex128) for _ in range(d)],
                          axis=0)
    if idx0 == idx1:
        return kron_list(identities)
    else:
        cnot1 = identities.copy()
        cnot2 = identities.copy()
        cnot1[idx0] = p0
        cnot2[idx0] = p1
        cnot2[idx1] = X
        cnot1 = cp.array(cnot1, dtype=cp.complex128)
        cnot2 = cp.array(cnot2, dtype=cp.complex128)
        branch0 = kron_list(cnot1)
        branch1 = kron_list(cnot2)
        cnot = branch0 + branch1

    return cnot




def diffusion_noise_d(epsilon, rho, purity, d, operatorslayer):
    if operatorslayer is None:
        rho_d = rho[0]
        operator_list = []
        trace_outcome = cp.trace(rho_d @ rho_d.conj().T)
        while trace_outcome > purity:
            observation = []
            g = [random.randint(0, 3) for _ in range(d)]
            observation, rho_d = multilayer_noise(epsilon, d, g ,rho_d)
            trace_outcome = cp.trace(rho_d @ rho_d.conj().T)
            operator_list.append(observation)
        operatorslayer = cp.asarray(operator_list)
    rho_noisy = evolved(rho, epsilon, operatorslayer, d)

    return rho_noisy.transpose(1, 0, 2, 3), operatorslayer

def evolved(rho, epsilon, operators, d):
    rho_out = [rho]
    for i in range(len(operators)):
        rho = evoluved_layer(epsilon, d, operators ,rho)
        rho_out.append(rho)
    rho_noisy = cp.stack(rho_out)

    return rho_noisy


def local_noise(operator,i,d):
    if i == 0:
        kraus = operator
        for i in range(d-1):
            kraus = cp.kron(kraus, cp.eye(2, dtype=cp.complex128))
    else:
        kraus = cp.eye(2, dtype=cp.complex128)
        for k in range(1,d):
            if k == i:
                kraus = cp.kron(kraus, operator)
            else:
                kraus = cp.kron(kraus, cp.eye(2, dtype=cp.complex128))

    return kraus


def multilayer_noise(epsilon, d, g ,rho_d):
    rho = rho_d.copy()
    observation = []

    for i in range(d):
        operator = local_noise(pauli[g[i]], i, d)
        rho = (1 - epsilon) * rho + epsilon * operator @ rho @ operator.conj().transpose(-1, -2)
        observation.append(g)

        return observation , rho

pauli = cp.stack([
    cp.eye(2, dtype=cp.complex128),
    cp.array([[0, 1], [1, 0]], dtype=cp.complex128),
    cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128),
    cp.array([[1, 0], [0, -1]], dtype=cp.complex128)
])

def evoluved_layer(epsilon, d, g ,rho_d):
    rho = rho_d.copy()
    observation = []

    for i in range(d):
        operator = local_noise(pauli[g[i]], i, d).squeeze(0)
        for k in range(len(operator)):
            rho = (1 - epsilon) * rho + epsilon * operator[k] @ rho @ operator[k].conj().transpose(-1, -2)

        return rho

def local_2x2_blocks_batched(rho):
    """
    rho: (b, s, 2^m, 2^m)
    returns: (b, s, m, 2, 2)
    """
    b, s, n1, n2 = rho.shape
    assert n1 == n2
    assert n1 & (n1 - 1) == 0

    m = n1.bit_length() - 1

    T = rho.reshape((b, s) + (2,) * m + (2,) * m)

    locals = cp.empty((b, s, m, 2, 2), dtype=rho.dtype)

    for k in range(m):
        R = T
        cur_m = m

        for i in reversed(range(m)):
            if i != k:
                R = R.trace(
                    axis1=2 + i,
                    axis2=2 + i + cur_m
                )
                cur_m -= 1

        locals[:, :, k, :, :] = R

    return locals


