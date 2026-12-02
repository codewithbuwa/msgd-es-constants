"""Reproduce the two tables of the matrix numerical illustration (m = 40, d = 5, seed 2026).

Run from the repository root:  python3 scripts/illustration_matrix.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from msgd_es.matrix import M_single, M_tau, constants, make_problem, rel_lmax, weights  # noqa: E402


def main():
    A = make_problem()
    m, d = A.shape
    c = constants(A, 1.0)
    print(f"m={m}, d={d}:  mu={c['mu']:.4f}  lambda_max(Q)={c['lam']:.4f}  a_max^2={c['a2']:.3f}\n")
    print("Table 1: single-row constant L_max")
    print(f"{'p':>4} {'older':>10} {'first':>8} {'second':>8} {'exact':>8}")
    for p in (0.3, 0.5, 0.7, 1.0):
        c = constants(A, p)
        ex = rel_lmax(M_single(A, p), c["Q"])
        print(f"{p:4.1f} {c['L_old']:10.2f} {c['L_first']:8.2f} {c['L_second']:8.2f} {ex:8.2f}")
    p = 0.7
    c = constants(A, p)
    M = M_single(A, p)
    print(f"\nTable 2: tau-nice constant at p={p}")
    print(f"{'tau':>4} | {'older':>8} {'new':>6} {'exact':>6} | {'step older':>10} {'new':>6} {'exact':>6} | "
          f"{'t* older':>8} {'new':>4} {'exact':>5}")
    for tau in (1, 10, 40):
        a_t, b_t = weights(m, tau)
        Lo = a_t * c["L_old"] + b_t * c["Lfull_old"]
        Ln = a_t * c["L_first"] + b_t * c["Lfull_new"]
        Le = rel_lmax(M_tau(A, p, tau, M), c["Q"])
        ts = [4 * math.ceil(L / c["mu"]) for L in (Lo, Ln, Le)]
        print(f"{tau:4d} | {Lo:8.2f} {Ln:6.2f} {Le:6.2f} | {1/(2*Lo):10.4f} {1/(2*Ln):6.3f} {1/(2*Le):6.3f} | "
              f"{ts[0]:8d} {ts[1]:4d} {ts[2]:5d}")


if __name__ == "__main__":
    main()
