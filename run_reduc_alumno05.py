import time
import numpy as np
from numba import njit, prange, set_num_threads

@njit
def reduc_njit(A):
    s = 0.0
    for i in range(A.size):
        s += A[i]
    return s

set_num_threads(4)

@njit(parallel=True)
def reduc_prange(A):
    s = 0.0
    for i in prange(A.size):
        s += A[i]
    return s

value = 5 * 10**4
rng = np.random.default_rng(42)
X = rng.random(value)

_ = reduc_njit(X[:100])
_ = reduc_prange(X[:100])

t0 = time.perf_counter()
res_njit = reduc_njit(X)
print(f"Numba @njit: {res_njit:.10f} ({time.perf_counter() - t0:.6f} s)", flush=True)

t0 = time.perf_counter()
res_prange = reduc_prange(X)
print(f"Numba prange(4): {res_prange:.10f} ({time.perf_counter() - t0:.6f} s)", flush=True)

t0 = time.perf_counter()
res_np = np.sum(X)
print(f"numpy.sum(): {res_np:.10f} ({time.perf_counter() - t0:.6f} s)", flush=True)
