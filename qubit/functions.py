import torch
import numpy as np
import random
import matplotlib.pyplot as plt


def bloch_to_vector(rho):
    rx = 2 * rho[..., 0, 1].real

    ry = -2 * rho[..., 0, 1].imag

    rz = rho[..., 0, 0].real - rho[..., 1, 1].real

    vec = torch.stack([rx, ry, rz], dim=-1)
    return vec


def vec_to_bloch(vec):
    iden = torch.tensor([[1, 0], [0, 1]])
    sigma_x = torch.tensor([[0, 1], [1, 0]])
    sigma_y = torch.tensor([[0, -1j], [1j, 0]])
    sigma_z = torch.tensor([[1, 0], [0, -1]])
    if len(vec.size()) > 1:
        rho = torch.zeros(vec.size(dim=0), vec.size(dim=1), 2, 2, dtype=torch.complex128)
        for k in range(vec.size(dim=0)):
            for i in range(vec.size(dim=1)):
                rho[k, i, :] = (1 / 2) * torch.tensor(
                    iden + vec[k, i, 0] * sigma_x + vec[k, i, 1] * sigma_y +
                    vec[k, i, 2] * sigma_z, dtype=torch.complex128)
    else:
        rho = (1 / 2) * torch.tensor(
            iden + vec[0] * sigma_x + vec[1] * sigma_y +
            vec[2] * sigma_z, dtype=torch.complex128)
    return rho


def rotation_matrices(angels):
    if not angels.requires_grad:
        angels = angels.detach().requires_grad_(True)
    angels = angels.to(torch.complex128)
    n = len(angels[:, 0])

    I = torch.eye(2, dtype=torch.complex128)
    sigma_x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    sigma_y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
    sigma_z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)

    I = I.unsqueeze(0).expand(n, 2, 2)
    sigma_x = sigma_x.unsqueeze(0).expand(n, 2, 2)
    sigma_y = sigma_y.unsqueeze(0).expand(n, 2, 2)
    sigma_z = sigma_z.unsqueeze(0).expand(n, 2, 2)

    nx = angels[:, 0].view(n, 1, 1).expand(n, 2, 2)
    ny = angels[:, 1].view(n, 1, 1).expand(n, 2, 2)
    nz = angels[:, 2].view(n, 1, 1).expand(n, 2, 2)
    a = angels[:, 3]

    cos_a = torch.cos(a).view(n, 1, 1).to(torch.complex128)
    sin_a = torch.sin(a).view(n, 1, 1).to(torch.complex128)

    out = torch.bmm(cos_a * I, I) - 1j * sin_a * (
            torch.bmm(nx, sigma_x) +
            torch.bmm(ny, sigma_y) +
            torch.bmm(nz, sigma_z)
    )

    return out


def generating_quantum_state(equ, center):
    first = center[0] + torch.rand(1) * (2 * torch.pi / equ)
    second = center[1] + torch.rand(1) * (torch.pi/ equ)
    return torch.cat((first, second), 0)


def construct_rotation_matrix(phi_t, omega_t, theta_t):
    exp_neg_phi_omega = torch.exp(-1j * (phi_t + omega_t))
    exp_pos_phi_omega = torch.exp(1j * (phi_t - omega_t))
    cos_theta_half = torch.cos(theta_t / 2)

    U_rot = torch.tensor([
        [exp_neg_phi_omega * cos_theta_half, -exp_pos_phi_omega],
        [-exp_pos_phi_omega, exp_neg_phi_omega * cos_theta_half]
    ], dtype=torch.complex64)

    return U_rot

def generate_data(num_samples, rho1,
                  rho2):
    data = []
    for i in range(num_samples):
        A = rho1[i]
        B = rho2[i]

        phi_t = torch.rand(1).item() * 2 * torch.pi
        omega_t = torch.rand(1).item() * 2 * torch.pi
        theta_t = torch.rand(1).item() * 2 * torch.pi

        R = construct_rotation_matrix(phi_t, omega_t, theta_t)

        input_data = torch.cat((A.flatten(), B.flatten()))

        data.append((input_data, torch.tensor([phi_t, theta_t, omega_t])))

    return data


def generate_IC_POVM():
    p1 = []
    p2 = []
    p3 = []
    p1.append((1 / 3) * torch.tensor([[1, 0], [0, 0]], dtype=torch.complex128))
    p1.append((1 / 3) * torch.tensor([[0, 0], [0, 1]], dtype=torch.complex128))
    p1 = torch.stack(p1)
    p2.append((1 / 3) * torch.tensor([[1, 1], [1, 1]], dtype=torch.complex128))
    p2.append((1 / 3) * torch.tensor([[1, -1], [-1, 1]], dtype=torch.complex128))
    p2 = torch.stack(p2)
    p3.append((1 / 3) * torch.tensor([[1, -1j], [1j, 1]], dtype=torch.complex128))
    p3.append((1 / 3) * torch.tensor([[1, 1j], [-1j, 1]], dtype=torch.complex128))
    p3 = torch.stack(p3)
    p = torch.stack([p1, p2, p3])

    return p


def measurement_device(sd, ope, g):
    isinstance(sd, torch.Tensor)
    isinstance(ope, torch.Tensor)

    result = torch.matmul(torch.matmul(ope[g, 0], sd),
                          torch.transpose(ope[g, 0], 0, 1).conj()) + torch.matmul(torch.matmul(ope[g, 1], sd),
                          torch.transpose(ope[g, 1], 0, 1).conj())
    return result


def bloch_sphere_rotation(theta, phi):
    Rz_phi = torch.tensor([
        [torch.exp(-1j * phi / 2), 0],
        [0, torch.exp(1j * phi / 2)]
    ], dtype=torch.complex128)

    Ry_theta = torch.tensor([
        [torch.cos(theta / 2), -torch.sin(theta / 2)],
        [torch.sin(theta / 2), torch.cos(theta / 2)]
    ], dtype=torch.complex128)

    rotation_matrix = Rz_phi @ Ry_theta

    return rotation_matrix


def density_metrices(
        num_sampels , equ, center):
    data = []
    rot_mat = []
    for k in range(num_sampels):
        if k == 0:
            [theta1, phi1] = generating_quantum_state(equ, center)
            psi = torch.from_numpy(
                np.cos(theta1 / 2) * np.transpose(np.matrix([1, 0])) + np.sin(theta1 / 2) * np.exp(
                    -1j * phi1) * np.transpose(
                    np.matrix([0, 1])))
            rho0 = psi @ torch.conj(torch.transpose(psi, 0, 1))
            data.append((torch.tensor(rho0)))
            rot = torch.eye(2, dtype=torch.complex128)
            rot = rot.to(torch.complex128)
            rot_mat.append(torch.tensor(rot))
        else:
            [theta, phi] = generating_quantum_state(equ, center)
            rot = bloch_sphere_rotation(theta, phi)
            rho = rot @ rho0 @ torch.transpose(rot, 0, 1).conj()
            rot = rot.to(torch.complex128)
            rot_mat.append(torch.tensor(rot))
            data.append((torch.tensor(rho)))

    return [data, rot_mat]


def random_rotate_qubit(rho):

    dtype = torch.complex128

    theta_x = 2 * torch.pi * torch.rand(1, dtype=torch.float64)/50
    theta_y = 2 * torch.pi * torch.rand(1, dtype=torch.float64)/50
    theta_z = 2 * torch.pi * torch.rand(1, dtype=torch.float64)/50

    sigma_x = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    sigma_y = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype)
    sigma_z = torch.tensor([[1, 0], [0, -1]], dtype=dtype)
    I = torch.eye(2, dtype=dtype)

    Rx = torch.cos(theta_x / 2) * I - 1j * torch.sin(theta_x / 2) * sigma_x
    Ry = torch.cos(theta_y / 2) * I - 1j * torch.sin(theta_y / 2) * sigma_y
    Rz = torch.cos(theta_z / 2) * I - 1j * torch.sin(theta_z / 2) * sigma_z

    rotations = [('x', Rx, theta_x), ('y', Ry, theta_y), ('z', Rz, theta_z)]

    random.shuffle(rotations)

    print("Implemented rotations in random order:")
    for axis, R, angle in rotations:
        print(f"  Rotation around {axis}-axis with angle {angle.item():.3f} radians")

    U = I.clone()
    for axis, R, angle in rotations:
        U = R @ U

    print("\nOverall unitary U:")
    print(U)

    rotated_rho = U @ rho @ U.conj().T
    return rotated_rho, U



def diffusion_noise(epsilon, rho, b, c):
    new_rho = (1 - epsilon) * rho + epsilon * measurement_device(rho, b, c)
    new_rho = new_rho / torch.trace(new_rho)
    return new_rho

def diffusion_process(epsilon, rho_in, p,
                      pointer):
    glob_rho_list = []
    observasions = []
    for i in range(len(rho_in)):
        rho_list = []
        rotations = []
        rho_list.append(
            rho_in[i])
        if i == 0:
            k = 0
            tensor = rho_in[i]
            trace_outcome = torch.trace(tensor @ tensor.conj().t())
            c = 0
            rho = tensor
            threshold = torch.tensor(1 / 2 + 0.05, dtype=trace_outcome.real.dtype, device=trace_outcome.device)
            while (torch.isfinite(trace_outcome).item() and (trace_outcome.real > threshold).item()):
                c = c + 1
                g = random.randint(0,3)
                if g == 3:
                    rho, rot = random_rotate_qubit(rho)
                    rotations.append(rot)
                else:
                    rho = diffusion_noise(epsilon, rho, p, g)
                rho_list.append(rho)
                trace_outcome = torch.trace(rho @ rho.t().conj())
                observasions.append(g)
                k = k + 1
            full_seq = torch.stack(rho_list)
            glob_rho_list.append(full_seq)
            rotations2 = torch.stack(rotations)
        else:
            c = 0
            tensor1 = rho_in[i]
            rho = tensor1
            for g in observasions:
                if g == 3:
                    rho = rotations2[c] @ rho @ rotations2[c].conj().T
                    c = c + 1
                else:
                    rho = diffusion_noise(epsilon, rho, p, g)
                rho_list.append(rho)
            full_seq2 = torch.stack(rho_list)
            glob_rho_list.append(full_seq2)
    glob_rho_list = torch.stack(glob_rho_list)
    return [observasions,
            glob_rho_list]

def fidelity_measurement(rho, sigma):
    numirator = torch.trace(sigma @ rho)
    dominator = torch.sqrt(torch.trace(sigma @ sigma) * torch.trace(rho @ rho))
    fid = numirator / dominator
    return fid


def checking_channels_fidelty(inv_cha,rho):
    A = inv_cha[0]
    B = inv_cha[1]
    for k in reversed(range(len(inv_cha) - 1)):
        rho[k] = A[k] @ rho[k] + B[k]
    return rho


def rotation_x(theta):
    return torch.tensor([[np.cos(theta / 2), -1j * np.sin(theta / 2)],
                         [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=torch.complex64)


def rotation_y(theta):
    return torch.tensor([[np.cos(theta / 2), -np.sin(theta / 2)],
                         [np.sin(theta / 2), np.cos(theta / 2)]], dtype=torch.complex64)


def rotation_z(theta):
    return torch.tensor([[np.exp(-1j * theta / 2), 0],
                         [0, np.exp(1j * theta / 2)]], dtype=torch.complex64)


def create_rotation_matrix(angles_list):
    R = []
    for angles in angles_list:
        """Create a rotation matrix given an axis and angle."""
        axis = [angles[0], angles[1], angles[2]]
        angle = angles[3]

        theta_x = angle * axis[0].item()
        theta_y = angle * axis[1].item()
        theta_z = angle * axis[2].item()

        Rx = rotation_x(theta_x)
        Ry = rotation_y(theta_y)
        Rz = rotation_z(theta_z)

        U = Rz @ Ry @ Rx
        R.append(U)
    R_new = torch.stack(R)
    return R_new.type(torch.complex128)


def inv_prop(inv_cha, rho):
    rho = rho[0]
    A = inv_cha[0]
    B = inv_cha[1]
    for k in range(len(rho[0])):
        rho[k] = A[0][k] @ rho[k] + B[0][k]
    return rho

def print_sequance(vec1, vec2):
    vec1 = vec1.detach().cpu().numpy()
    vec2 = vec2.detach().cpu().numpy()
    scale_factor = 1
    set1 = []
    set2 = []

    for i in range(vec1.shape[0]):
        set1.append(vec1[i, :])
        set2.append(vec2[i, :])

    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_wireframe(x, y, z, color='gray', alpha=0.5)

    for vector in set1:
        ax.quiver(0, 0, 0, vector[0], vector[1], vector[2], color='blue', arrow_length_ratio=0.1)

    for vector in set2:
        ax.quiver(0, 0, 0, vector[0], vector[1], vector[2], color='red', arrow_length_ratio=0.1)

    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    ax.set_zlim([-1.5, 1.5])

    ax.set_xlabel("$<\sigma_x>$")
    ax.set_ylabel("$<\sigma_y>$")
    ax.set_zlabel("$<\sigma_z> $")

    plt.title("Blue - target, Red -prediction")
    plt.tight_layout()
    plt.show()