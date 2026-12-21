''' To understand the main single-qubit gates and how they act upon qubit states. '''

# Single-qubit gates are defined through creating 2 x 2 matrices:
import numpy as np

# A single-qubit qubit gate is a 2 x 2 array--a list of rows-- with shape of (2, 2):
I = np.array([[1, 0], [0, 1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)

def is_unitary(U):
    ''' Returns True if U is unitary, i.e. U†U equals the identity.'''
    
    U_dagger = U.conj().T
    product = U_dagger @ U

    return bool(np.allclose(product, np.eye(U.shape[0])))

def apply(gate, state):
    ''' Returns a new state--the array after the gate acts. '''

    new_state = gate @ state
    
    return new_state