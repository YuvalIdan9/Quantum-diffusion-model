import torch as py
import numpy as np
from lstm_model import diffusion_process, rotation_matrices, generating_quantum_state, construct_rotation_matrix, generate_data, generate_IC_POVM, measurement_device, density_metrices, diffusion_noise, my_model, train_model, fidelity_measurement, bloch_to_vector, bloch_sphere_rotation, vec_to_bloch
import torch
import pytest
from numpy import random


def test_checking_states():
    n = 5
    [rho, rot] = density_metrices(n)
    assert len(rho) == n
    assert len(rho) == len(rot)
    k = torch.stack(rho)
    for i in range(n):
        assert np.isclose(k[i][0][0] + k[i][1][1], 1) == True
    for i in range(n):
        rho_squre = torch.bmm(k, k)
        sum_of_them = torch.trace(rho_squre[i]).to(torch.float64)
        assert np.isclose(sum_of_them, 1) == True


def test_checking_my_measurement_device():
    observable = py.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
    [denmat, rot] = density_metrices(1)
    denmat = torch.stack(denmat)
    g = random.randint(0,
                       3)
    p = generate_IC_POVM()
    projected = diffusion_noise(1, denmat[0], p, g)
    assert np.isclose(py.trace(projected), 1)
    projected = diffusion_noise(1, denmat[0], p, g)
    projected2 = projected * projected.conj().t()
    print(projected2)
    assert float(py.trace(projected2)) < 1


def test_data_is_ok():
    n = 5
    [rho_in, rot] = density_metrices(n)
    g = random.randint(0,
                       3)
    epsilon = 0.01
    p = generate_IC_POVM()
    pointer = torch.tensor([0, 0, 0])
    [order, rho_out] = diffusion_process(epsilon, rho_in, p, pointer)
    print(f'the length:{len(rho_out[0][:])}')
    assert len(rho_out[0][:]) == len(order)


def checking_fid_with_mix():
    n = 5
    [rho_in, rot] = density_metrices(n)
    mm_s = torch.tensor((1 / 2) * torch.tensor([[1, 0], [0, 1]]), dtype=torch.complex128)
    assert np.isclose(fidelity_measurement(mm_s, rho_in[0]), 1 / np.sqrt(2))


def test_Rotations():
    n = 5
    [rho_in, rot] = density_metrices(n)
    for i in range(len(rot)):
        assert np.isclose(rho_in[i],
                          (rot[i] @ rho_in[0] @ torch.transpose(torch.conj(rot[i]), 0, 1))).all()


def checking_fidelity():
    n = 5
    [rho_in, rot] = density_metrices(n)
    for i in range(len(rot)):
        assert np.isclose(fidelity_measurement(rho_in[i], rho_in[i]), 1)


def checking_Bloch_vectors():
    n = 5
    [rho_in, rot] = density_metrices(n)
    epsilon = 0.1
    p = generate_IC_POVM()
    pointer = torch.tensor([0, 0, 0])
    [order, rho_out] = diffusion_process(epsilon, rho_in, p,
                                         pointer)
    rho_out_vec = bloch_to_vector(rho_out)
    sigma_y = torch.tensor([[0, -1j], [1j, 0]])
    sigma_x = torch.tensor([[0, 1], [1, 0]])
    sigma_z = torch.tensor([[1, 0], [0, -1]])
    rho = torch.zeros(rho_out_vec.size(dim=0), rho_out_vec.size(dim=1), 2, 2, dtype=torch.complex128)
    sigma_vec = torch.stack([sigma_x, sigma_y, sigma_z])
    for k in range(rho_out_vec.size(dim=0)):
        for p in range(rho_out_vec.size(dim=1)):
            rho[k, p, :, :] = (1 / 2) * (
                    torch.tensor([[1, 0], [0, 1]]) + rho_out_vec[k, p, 0] * sigma_vec[0] + rho_out_vec[k, p, 1] *
                    sigma_vec[1] + rho_out_vec[k, p, 2] * sigma_vec[2])
            assert torch.allclose(rho[k, p, :, :], vec_to_bloch(rho_out_vec[k,p,:]))




def test_checking_states():
    n = 5
    [rho, rot] = generate_state(n)
    assert len(rho) == n
    assert len(rho) == len(rot)
    k = torch.stack(rho)
    for i in range(n):
        assert np.isclose(k[i][0][0] + k[i][1][1], 1) == True
    for i in range(n):
        rho_squre = torch.bmm(k, k)
        sum_of_them = torch.trace(rho_squre[i]).to(torch.float64)
        assert np.isclose(sum_of_them, 1) == True


def test_checking_my_measurement_device():
    observable = py.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
    [denmat, rot] = density_metrices(1)
    denmat = torch.stack(denmat)
    g = random.randint(0,
                       3)
    p = generate_IC_POVM()
    projected = diffusion_noise(1, denmat[0], p, g)
    assert np.isclose(py.trace(projected), 1)
    projected = diffusion_noise(1, denmat[0], p, g)
    projected2 = projected * projected.conj().t()
    print(projected2)
    assert float(py.trace(projected2)) < 1


def test_data_is_ok():
    n = 5
    [rho_in, rot] = density_metrices(n)
    g = random.randint(0,
                       3)
    epsilon = 0.01
    p = generate_IC_POVM()
    pointer = torch.tensor([0, 0, 0])
    [order, rho_out] = diffusion_process(epsilon, rho_in, p, pointer)
    print(f'the length:{len(rho_out[0][:])}')
    assert len(rho_out[0][:]) == len(order)


def checking_fid_with_mix():
    n = 5
    [rho_in, rot] = density_metrices(n)
    mm_s = torch.tensor((1 / 2) * torch.tensor([[1, 0], [0, 1]]), dtype=torch.complex128)
    assert np.isclose(fidelity_measurement(mm_s, rho_in[0]), 1 / np.sqrt(2))


def test_Rotations():
    n = 5
    [rho_in, rot] = density_metrices(n)
    for i in range(len(rot)):
        assert np.isclose(rho_in[i],
                          (rot[i] @ rho_in[0] @ torch.transpose(torch.conj(rot[i]), 0, 1))).all()


def checking_fidelity():
    n = 5
    [rho_in, rot] = density_metrices(n)
    for i in range(len(rot)):
        assert np.isclose(fidelity_measurement(rho_in[i], rho_in[i]), 1)


def checking_Bloch_vectors():
    n = 5
    [rho_in, rot] = density_metrices(n)
    epsilon = 0.1
    p = generate_IC_POVM()
    pointer = torch.tensor([0, 0, 0])
    [order, rho_out] = diffusion_process(epsilon, rho_in, p,
                                         pointer)
    rho_out_vec = bloch_to_vector(rho_out)
    sigma_y = torch.tensor([[0, -1j], [1j, 0]])
    sigma_x = torch.tensor([[0, 1], [1, 0]])
    sigma_z = torch.tensor([[1, 0], [0, -1]])
    rho = torch.zeros(rho_out_vec.size(dim=0), rho_out_vec.size(dim=1), 2, 2, dtype=torch.complex128)
    sigma_vec = torch.stack([sigma_x, sigma_y, sigma_z])
    for k in range(rho_out_vec.size(dim=0)):
        for p in range(rho_out_vec.size(dim=1)):
            rho[k, p, :, :] = (1 / 2) * (
                    torch.tensor([[1, 0], [0, 1]]) + rho_out_vec[k, p, 0] * sigma_vec[0] + rho_out_vec[k, p, 1] *
                    sigma_vec[1] + rho_out_vec[k, p, 2] * sigma_vec[2])
            assert torch.allclose(rho[k, p, :, :], vec_to_bloch(rho_out_vec[k,p,:]))

