import torch
from functions import density_metrices, generate_IC_POVM, diffusion_process, bloch_to_vector
import numpy as np

def generate_data(epsilon, data_set_size, equ, center):
    
    pointer = torch.tensor([0, 0, 0])
    [rho_in, rots] = density_metrices(data_set_size, equ, center)
    p = generate_IC_POVM()
    [order, rho_out] = diffusion_process(epsilon, rho_in, p, pointer)
    rho_out_vec = bloch_to_vector(rho_out)
    return rho_out_vec



