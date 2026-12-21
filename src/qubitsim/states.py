''' To understand single-qubit basis states and a check that a state vector is normalized. '''

# To begin, we need to build an array to represent a quantum state. We can use the numpy library to create this:
import numpy as np

# A qubit state is a 1D NumPy array of two complex numbers--the amplitudes. We can define these two states as follows:
KET_0 = np.array([1, 0], dtype=complex)  # represents the state |0> with a complex array

KET_1 = np.array([0, 1], dtype=complex)  # represents the state |1> with a complex array

# Now we can create a function that checks if the normalization is valid:
def is_normalized(state):
    '''Returns True if the sum of the squared magnitudes of the amplitudes sum to 1.'''

    magnitudes = np.abs(state)           # magnitude of each amplitude
    probabilities = np.abs(state) ** 2   # probability of each outcome
    total = np.sum(np.abs(state) ** 2)   # sum of the probabities -> should be 1
    
    return bool(np.isclose(np.sum(probabilities), 1))
