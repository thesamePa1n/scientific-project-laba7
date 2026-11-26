import time
from statistics import median
import numpy as np
from scipy.sparse.linalg import spsolve
from .matrices import build_dense_matrix, build_rhs, build_sparse_matrix

def residual_metrics(matrix, solution, rhs):
    r = matrix @ solution - rhs
    abs_res = float(np.linalg.norm(r))
    b_norm = float(np.linalg.norm(rhs))
    rel_res = abs_res / b_norm if b_norm > 0 else float("nan")
    return {"abs": abs_res, "rel": rel_res}

def solve_dense(matrix, rhs):
    return np.linalg.solve(matrix, rhs)

def solve_sparse(matrix, rhs):
    return spsolve(matrix, rhs)

def solutions_close(u1, u2, rtol=1e-10, atol=1e-12):
    return bool(np.allclose(u1, u2, rtol=rtol, atol=atol))

def dense_memory_bytes(n):
    return 8 * n * n

def csr_memory_bytes(matrix):
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)

def _median_time(func, repeats):
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = func()
        times.append(time.perf_counter() - t0)
    return median(times), result

def benchmark_variant(alpha, f, sizes, dense_limit=320, repeats=5):
    rows = []
    for n in sizes:
        _, b = build_rhs(n, f)

        t_build_sp, A_sp = _median_time(lambda: build_sparse_matrix(n, alpha), repeats)
        t_solve_sp, u_sp = _median_time(lambda: solve_sparse(A_sp, b), repeats)
        res_sp = residual_metrics(A_sp, u_sp, b)

        row = {
            "N": n,
            "nnz": int(A_sp.nnz),
            "csr_build_s": t_build_sp,
            "csr_solve_s": t_solve_sp,
            "csr_abs_res": res_sp["abs"],
            "csr_rel_res": res_sp["rel"],
            "csr_bytes": csr_memory_bytes(A_sp),
            "dense_bytes": dense_memory_bytes(n),
            "dense_real": n <= dense_limit,
            "dense_build_s": float("nan"),
            "dense_solve_s": float("nan"),
            "dense_abs_res": float("nan"),
            "dense_rel_res": float("nan"),
            "solutions_close": "",
        }

        if n <= dense_limit:
            t_build_d, A_d = _median_time(lambda: build_dense_matrix(n, alpha), repeats)
            t_solve_d, u_d = _median_time(lambda: solve_dense(A_d, b), repeats)
            res_d = residual_metrics(A_d, u_d, b)
            row.update(
                dense_build_s=t_build_d,
                dense_solve_s=t_solve_d,
                dense_abs_res=res_d["abs"],
                dense_rel_res=res_d["rel"],
                solutions_close=solutions_close(u_d, u_sp),
            )
        rows.append(row)
    return rows