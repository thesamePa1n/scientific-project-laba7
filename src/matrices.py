import numpy as np
from scipy.sparse import diags_array

def _check_params(n, alpha=None):
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("N должно быть целым числом, N >= 2")
    if alpha is not None and not alpha > 0:
        raise ValueError("Параметр alpha должен быть > 0")

def build_rhs(n, f):
    _check_params(n)
    x = np.arange(1, n + 1, dtype=np.float64) / (n + 1)
    b = np.asarray(f(x), dtype=np.float64)
    if b.shape != (n,):
        raise ValueError(f"Форма правой части {b.shape}, ожидалось ({n},)")
    if not np.all(np.isfinite(b)):
        raise ValueError("Правая часть содержит нечисловые или бесконечные значения")
    return x, b

def build_dense_matrix(n, alpha):
    _check_params(n, alpha)
    main = np.full(n, 2.0 + alpha)
    off = np.full(n - 1, -1.0)
    return np.diag(main) + np.diag(off, k=-1) + np.diag(off, k=1)

def build_sparse_matrix(n, alpha):
    _check_params(n, alpha)
    main = np.full(n, 2.0 + alpha)
    off = np.full(n - 1, -1.0)
    return diags_array((off, main, off), offsets=(-1, 0, 1), shape=(n, n), format="csr")

def check_matrices_equal(n, alpha):
    dense = build_dense_matrix(n, alpha)
    sparse = build_sparse_matrix(n, alpha)
    return bool(np.array_equal(dense, sparse.toarray()))