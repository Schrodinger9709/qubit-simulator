import numpy as np
from qubitsim.states import KET_0, KET_1, is_normalized
from qubitsim.gates import I, X, Z, H, is_unitary, apply
from qubitsim.measure import probabilities, sample, measure

# Test for states.py:

def test_kets_have_the_right_form():
    '''Each basis state is a complex array of two amplitudes.'''
    assert KET_0.shape == (2,)
    assert KET_0.dtype == complex
    assert KET_1.shape == (2,)
    assert KET_1.dtype == complex


def test_basis_states_are_normalized():
    '''|0⟩ and |1⟩ both satisfy the normalization condition.'''
    assert is_normalized(KET_0)
    assert is_normalized(KET_1)


def test_unnormalized_state_is_rejected():
    '''A state whose probabilities don't sum to 1 is caught.'''
    bad_state = np.array([1, 1])
    assert not is_normalized(bad_state)

# Test for gates.py:

def test_gates_are_unitary():
    '''Checks if I, X, Z, and H are unitary.'''
    assert is_unitary(I)
    assert is_unitary(X)
    assert is_unitary(Z)
    assert is_unitary(H)
    assert not is_unitary(np.array([[1, 1], [0, 1]], dtype=complex))

def test_x_flips_basis_states():
    ''' Demonstrates that the X gate flips the basis states of KET_0 and KET_1. '''
    actual = apply(X, KET_0)
    expected = KET_1
    assert np.allclose(actual, expected)

    actual = apply(X, KET_1)
    expected = KET_0
    assert np.allclose(actual, expected)

def test_hadamard_creates_superposition():
    ''' Demonstrates that the Hadamard gate creates a superposition from KET_0 and KET_1.'''
    actual = apply(H, KET_0)
    expected = (KET_0 + KET_1) / np.sqrt(2)
    assert np.allclose(actual, expected)

    actual = apply(H, KET_1)
    expected = (KET_0 - KET_1) / np.sqrt(2)
    assert np.allclose(actual, expected)

def test_hadamard_twice_is_identity():
    ''' Demonstrates that the Hadamard gate applied twice acts as an identity gate.'''
    once = apply(H, KET_0)
    actual = apply(H, once) 
    expected = KET_0
    assert np.allclose(actual, expected)

def test_apply_puts_gate_on_the_left():
    ''' Demonstrates what happens when placing the gate on the left--the order of the matrix multiplication matters. '''
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)  # Y is not symmetric, so writing the multiplication in the wrong order gives -i|1>.
    actual = apply(Y, KET_0)
    expected = 1j * KET_1
    assert np.allclose(actual, expected)

# Tests for measure.py:

def test_probabilities():
    ''' Test the probabilities for a superposition and basis state.'''
    actual = probabilities(apply(H, KET_0))
    expected = [0.5, 0.5]
    assert np.allclose(actual, expected)

    actual = probabilities(KET_1)
    expected = [0, 1]
    assert np.allclose(actual, expected)

def test_sampling_follows_born_rule():
    ''' Verifies that a sample H|0> follows the Born rule.'''
    shots = 10000
    rng = np.random.default_rng(seed=32)
    counts = sample((apply(H, KET_0)), shots, rng)
    
    assert counts['0'] + counts['1'] == shots

    fraction_0 = counts['0'] / shots
    assert abs(fraction_0 - 0.5) < 0.02

def test_measurement_collapses_state():
    ''' Tests that once a state collapses, repeated measurements give the same outcome.'''
    rng = np.random.default_rng(seed=21)
    outcome, collapsed = measure(apply(H, KET_0), rng)

    if outcome == 0:
        expected = KET_0
    elif outcome == 1:
        expected = KET_1

    assert np.allclose(collapsed, expected)

    for _ in range(100):
        new_outcome, _ = measure(collapsed, rng)
        assert new_outcome == outcome