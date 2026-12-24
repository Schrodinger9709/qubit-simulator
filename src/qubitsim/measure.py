''' To demonstrate the two rules of measurement: the Born rule and measurement collapse.'''

import numpy as np
from qubitsim.states import KET_0, KET_1

# If we measure α|0⟩ + β|1⟩, that will give 0 with probability |α|^2 and 1 with probability |β|^2. 
# So, let us define a function that gives probabilites of the Born rule:

def probabilities(state):
    ''' Returns the array representing the Born rule probabilities [|α|^2, |β|^2] of a state.'''
    
    magnitudes = np.abs(state)
    probs = magnitudes ** 2

    return probs

# We will also create a function that simulates measuring numerous identical copies of a state and return its counts:

def sample(state, shots, rng):
    ''' Measure shots copies of the state; returns the counts like {'0': n0, '1': n1}.'''

    outcomes = rng.choice(2, size=shots, p=probabilities(state))    # Use NumPy's random number generator to simulate the randomness of measurement.
    tallies = np.bincount(outcomes, minlength=2)

    return {'0': int(tallies[0]), '1': int(tallies[1])}

def measure(state, rng):
    ''' Returns the outcome and the collapsed state resulting from a single measurement.'''

    outcome = rng.choice(2, p=probabilities(state))  # No size, returns a single number instead of an array.

    if outcome == 0:
        new_state = KET_0
    else: 
        new_state = KET_1

    return int(outcome), new_state