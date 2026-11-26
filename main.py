import csv
from pathlib import Path
import matplotlib.pyplot as plt
from src.analysis import benchmark_variant, residual_metrics, solutions_close, solve_dense, solve_sparse
from src.matrices import build_dense_matrix, build_rhs, build_sparse_matrix, check_matrices_equal

VARIANT = 1
ALPHA = 0.10
f = lambda x: 1 + x

SIZES = [80, 160, 320, 1000, 5000, 20000]
DENSE_LIMIT = 320
REPEATS = 5
SMALL_N = 8
RESULTS_DIR = Path(__file__).parent / "results"

def small_comparison(alpha, f, n=SMALL_N):
    A_d = build_dense_matrix(n, alpha)
    A_s = build_sparse_matrix(n, alpha)
    _, b = build_rhs(n, f)

    print(f"[Малая задача N={n}]")
    print(f"  shape={A_s.shape}, nnz={A_s.nnz} (ожидается {3 * n - 2}), "
          f"dtype={A_s.dtype}, format={A_s.format}")
    print(f"  матрицы совпадают (toarray): {check_matrices_equal(n, alpha)}")

    u_d = solve_dense(A_d, b)
    u_s = solve_sparse(A_s, b)
    print(f"  решения совпадают (allclose): {solutions_close(u_d, u_s)}")
    print(f"  невязки dense : {residual_metrics(A_d, u_d, b)}")
    print(f"  невязки sparse: {residual_metrics(A_s, u_s, b)}")

def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def plot_memory(rows, path, variant):
    ns = [r["N"] for r in rows]
    dense_mib = [r["dense_bytes"] / 2**20 for r in rows]
    csr_mib = [r["csr_bytes"] / 2**20 for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(ns, dense_mib, "o-", label="Плотная матрица, 8N² байт")
    ax.loglog(ns, csr_mib, "s-", label="CSR (data + indices + indptr)")
    ax.set_xlabel("Размер системы N")
    ax.set_ylabel("Память, МиБ")
    ax.set_title(f"Память: плотное хранение и CSR (вариант {variant})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def print_summary(rows):
    print("\n[Сводка]")
    header = f"{'N':>6} {'nnz':>7} {'rel_res CSR':>12} {'CSR, КиБ':>10} {'dense, МиБ':>11} {'solve CSR, с':>13}"
    print(header)
    for r in rows:
        print(f"{r['N']:>6} {r['nnz']:>7} {r['csr_rel_res']:>12.2e} "
              f"{r['csr_bytes'] / 1024:>10.2f} {r['dense_bytes'] / 2**20:>11.2f} "
              f"{r['csr_solve_s']:>13.3e}")

def main():
    print(f"Вариант {VARIANT}: alpha={ALPHA}\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    small_comparison(ALPHA, f)

    rows = benchmark_variant(ALPHA, f, SIZES, dense_limit=DENSE_LIMIT, repeats=REPEATS)
    save_csv(rows, RESULTS_DIR / "experiment.csv")
    plot_memory(rows, RESULTS_DIR / "memory.png", VARIANT)
    print_summary(rows)
    print(f"\nСохранено: {RESULTS_DIR / 'experiment.csv'}, {RESULTS_DIR / 'memory.png'}")

if __name__ == "__main__":
    main()