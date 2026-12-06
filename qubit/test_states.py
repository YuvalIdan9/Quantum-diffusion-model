import torch
from .functions import bloch_to_vector, density_metrices, diffusion_noise, generate_IC_POVM, vec_to_bloch


def test_generated_states_are_rotated_pure_states():
    states, rotations = density_metrices(5, 1, [0, 0])
    for state, rotation in zip(states, rotations):
        torch.testing.assert_close(state, rotation @ states[0] @ rotation.mH)
        torch.testing.assert_close(state.trace(), state.new_tensor(1))
        torch.testing.assert_close(state @ state, state)


def test_noise_preserves_density_matrix():
    state = torch.diag(torch.tensor([1, 0], dtype=torch.complex128))
    for outcome in range(3):
        noisy = diffusion_noise(0.1, state, generate_IC_POVM(), outcome)
        torch.testing.assert_close(noisy.trace(), state.new_tensor(1))
        torch.testing.assert_close(noisy, noisy.mH)
        assert torch.linalg.eigvalsh(noisy).min() >= -1e-12


def test_bloch_round_trip():
    states, _ = density_metrices(5, 1, [0, 0])
    for state in states:
        torch.testing.assert_close(vec_to_bloch(bloch_to_vector(state)), state)
