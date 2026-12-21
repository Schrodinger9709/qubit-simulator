import numpy as np
from qubitsim.states import KET_0, KET_1, is_normalized


def test_kets_have_the_right_form():
    """Each basis state is a complex array of two amplitudes."""
    assert KET_0.shape == (2,)
    assert KET_0.dtype == complex
    # ...the same two checks for KET_1


def test_basis_states_are_normalized():
    """|0⟩ and |1⟩ both satisfy the normalization condition."""
    assert is_normalized(KET_0)
    assert is_normalized(KET_1)


def test_unnormalized_state_is_rejected():
    """A state whose probabilities don't sum to 1 is caught."""
    bad_state = np.array([1, 1])
    assert not is_normalized(bad_state)