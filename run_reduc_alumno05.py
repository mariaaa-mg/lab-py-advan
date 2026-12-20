import os
import sys
import time
from multiprocessing import Pool
import numpy as np
from numba import njit, prange, set_num_threads

@njit
def reduc_njit(A):
    s = 0.0
    for i in range(A.size):
        s += A[i]
    return s

def _pool_worker(chunk):
    return reduc_njit(chunk)

def reduc_pool(A, nprocs):
    if nprocs == 1:
        return float(reduc_njit(A))
    chunks = np.array_split(A, nprocs)
    with Pool(processes=nprocs) as pool:
        partials = pool.map(_pool_worker, chunks)
    return float(sum(partials))

@njit(parallel=True)
def reduc_prange(A):
    s = 0.0
    for i in prange(A.size):
        s += A[i]
    return s

def main():
    value = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("VALUE", 10**8))
    cores_env = os.environ.get("CORES", "1,2,4,8")
    cores_list = [int(x) for x in cores_env.split(",") if x.strip()]

    rng = np.random.default_rng(42)
    X = rng.random(value)

    _ = reduc_njit(X[:100])
    t0 = time.perf_counter()
    res_njit = reduc_njit(X)
    t_njit = time.perf_counter() - t0
    print(f"VALUE={value} | Numba @njit: {res_njit:.10f} ({t_njit:.6f} s)", flush=True)

    t0 = time.perf_counter()
    res_np = float(np.sum(X))
    t_np = time.perf_counter() - t0
    print(f"VALUE={value} | numpy.sum(): {res_np:.10f} ({t_np:.6f} s)", flush=True)

    for c in cores_list:
        set_num_threads(c)
        _ = reduc_prange(X[:100])

        t0 = time.perf_counter()
        res_pool = reduc_pool(X, c)
        t_pool = time.perf_counter() - t0
        sp_pool = t_njit / t_pool if t_pool > 0 else 0.0

        t0 = time.perf_counter()
        res_pr = reduc_prange(X)
        t_pr = time.perf_counter() - t0
        sp_pr = t_njit / t_pr if t_pr > 0 else 0.0

        print(
            f"CORES={c} | Pool={t_pool:.6f}s (sp_njit={sp_pool:.2f}x, sum={res_pool:.6f}) | "
            f"prange={t_pr:.6f}s (sp_njit={sp_pr:.2f}x, sum={res_pr:.6f})",
            flush=True,
        )

if __name__ == "__main__":
    main()
