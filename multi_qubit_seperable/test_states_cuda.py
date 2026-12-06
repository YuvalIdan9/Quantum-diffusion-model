import pytest


def test_generated_splits_have_unit_trace():
    cp = pytest.importorskip("cupy")
    from quantum_process_generate_sep import generate_data_d

    splits = generate_data_d(0.1, 20, 0.7, 2)
    assert [split.shape[1] for split in splits] == [16, 2, 2]
    for split in splits:
        states = split[0] + 1j * split[1]
        assert cp.allclose(states.trace(axis1=-2, axis2=-1), 1)
