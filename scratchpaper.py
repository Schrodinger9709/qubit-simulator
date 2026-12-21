v = np.array([2, 5, 7])
v[0]        # -> 2  (counting starts at 0, like the qubit 0)
v.shape     # -> (3,) : 1D array with three entries

# Since amplitudes are complex numbers, we can define a complex array:
w = np.array([1, 1j]) / np.sqrt(2)  # the state (|0> + i|1>)/sqrt(2)
w.dtype                             # -> complex128 : 128 bits in total 64 bits for real part and 64 bits for imagimary part

# Now we can begin normalizing our state vector, which means the sum of the square of the amplitude must be equal to 1:
np.abs(w)                # magnitude of each amplitude
np.abs(w) ** 2           # probability of each outcome
np.sum(np.abs(w) ** 2)   # sum of the probailities, should be 1 for a normalized state vector
