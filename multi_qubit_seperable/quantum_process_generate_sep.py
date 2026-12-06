import numpy as np
import random
import itertools
import cupy as cp
import torch
from torch import Tensor




def generate_data_d(epsilon, data_set_size,purity ,d):
    rho_out = generate_state_d(data_set_size, d)
    density = diffusion_process_d(epsilon, rho_out, purity, d)

    train_size = int(0.8 * data_set_size)
    val_size = int(0.1 * data_set_size)

    train_data, val_data, test_data = cp.split(density, [train_size, train_size + val_size], axis=0)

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

    return train_data_sep, val_data_sep, test_data_sep


def generating_quantum_state():
    first =   cp.random.rand(1) * (2 * cp.pi )
    second =  + cp.random.rand(1) * (cp.pi )
    return cp.concatenate((first, second), axis=0)


def density_metrices(num_sampels, d):
    rho = cp.empty((num_sampels, d ,2 ,2), dtype=cp.complex128)
    for k in range (d):
        random_numbers = cp.random.rand(num_sampels, 2)
        theta1 =   random_numbers[:, 0] * (2 * cp.pi )
        phi1 = random_numbers[:, 1] * (cp.pi )
        psi = cp.array([
            [cp.cos(theta1 / 2)],
            [cp.sin(theta1 / 2) * cp.exp(-1j * phi1)]
        ], dtype=cp.complex128)
        psi = psi.transpose(2, 0, 1)
        rho_loc =   cp.einsum('bik,bjk->bij', psi, psi.conj())
        rho[:,k,:] = rho_loc 
    return rho


def generate_state_d(num_samples, d):
    rho_in = density_metrices(num_samples, d)  
    return rho_in



def evolve(rho, epsilon, index):
    max_len = max(len(row) for row in index)
    iteration = cp.full((len(index) , max_len), 0 ,dtype=cp.float64)
    for i in range(len(index)):
           iteration[i,:len(index[i])] = index[i]

    evoled = cp.full(rho.shape + (max_len + 1,), 0, dtype=cp.complex128)
    evoled = evoled.transpose(0,-1, 1, 2, 3)
    evoled[:,0,:,:,:] = rho
    for j in range(len(iteration[:,0])):
      for i in range(len(iteration[0])):
        evoled[:,i + 1,j] = (1 - epsilon) * evoled[:,i,j] + epsilon * pauli[iteration[j,i].item()] @ evoled[:,i,j] @  pauli[iteration[j,i].item()]
    return evoled


def diffusion_process_d(epsilon, rho_in, purity,d):
    observasions = []
    noise = []
    for i in range(d):
        k = 0
        tensor = rho_in[0, i]
        trace_outcome = cp.trace(tensor @ tensor.conj().T)
        c = 0
        observasions = []
        while float(trace_outcome.real) > (purity):
            c += 1
            g = random.randint(0, 3)
            tensor = diffusion_noise_d(epsilon, tensor, pauli[g])
            trace_outcome = cp.trace(cp.matmul(tensor , tensor.transpose(-2, -1)))
            observasions.append(g)
        observasions = cp.array(observasions)
        noise.append(observasions)
        
    print('sequence length {}'.format(c))
    full_seq = evolve(rho_in, epsilon, noise)

    return full_seq



def diffusion_noise_d(epsilon, rho, ope):

    measure = ope @ rho @ ope
    new_rho = (1 - epsilon) * rho + epsilon * measure 
    
    return new_rho



pauli = cp.stack([
    cp.eye(2, dtype=cp.complex128),
    cp.array([[0, 1], [1, 0]], dtype=cp.complex128),
    cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128),
    cp.array([[1, 0], [0, -1]], dtype=cp.complex128)
])  






     

    

