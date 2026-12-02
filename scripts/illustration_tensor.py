"""Reproduce the two tables of the tensor numerical illustration (m = 20, l = 3, n = 4, seed 2026).

Run from the repository root:  python3 scripts/illustration_tensor.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from msgd_es.tensor import (EH2_exact, M_single, M_tau, bcirc_row, constants, flat, make_problem,  # noqa: E402
                            perms, rel_lmax, weights)


def main():
    A = make_problem()
    m, l, n = A.shape
    c = constants(A, 1.0)
    F2 = (A**2).sum((1, 2))
    print(f"m={m}, l={l}, n={n}:  mu={c['mu']:.4f}  lambda_max(Q)={c['lam']:.4f}  a_F^2={c['aF2']:.3f}  "
          f"Bbar={c['Bbar']:.3f}  Cbar={c['Cbar']:.3f}  max b_ij={c['bmax']:.3f}  rho_i/||A_i||^2 in "
          f"[{(c['rho']/F2).min():.2f}, {(c['rho']/F2).max():.2f}]\n")
    print("Table 1: single-row constant L_max")
    print(f"{'p':>4} {'older':>10} {'new':>8} {'new,mu':>8} {'coarse':>8} {'exact':>8}   (previous version)")
    for p in (0.3, 0.5, 0.7, 1.0):
        c = constants(A, p)
        ex = rel_lmax(M_single(A, p), c["Q"])
        print(f"{p:4.1f} {c['Lmax_old']:10.1f} {c['Lmax_new']:8.2f} {c['Lmax_mu']:8.2f} {c['Lmax_coarse']:8.2f} "
              f"{ex:8.2f}   ({c['Lmax_prev']:.2f})")
    p = 0.7
    c = constants(A, p)
    M = M_single(A, p)
    print(f"\nTable 2: tau-nice constant at p={p}")
    print(f"{'tau':>4} | {'older':>8} {'new':>7} {'exact':>6} | {'step older':>10} {'new':>7} {'exact':>6} | "
          f"{'t* older':>8} {'new':>5} {'exact':>5}")
    for tau in (1, 5, 20):
        a_t, b_t = weights(m, tau)
        Lo = a_t * c["Lmax_old"] + b_t * c["Lfull_old"]
        Ln = a_t * c["Lmax_new"] + b_t * c["Lfull_new"]
        Le = rel_lmax(M_tau(A, p, tau, M), c["Q"])
        ts = [4 * math.ceil(L / c["mu"]) for L in (Lo, Ln, Le)]
        print(f"{tau:4d} | {Lo:8.1f} {Ln:7.2f} {Le:6.2f} | {1/(2*Lo):10.5f} {1/(2*Ln):7.4f} {1/(2*Le):6.4f} | "
              f"{ts[0]:8d} {ts[1]:5d} {ts[2]:5d}")


    # share of the cross terms between the lifted copies in Sigma_i (text after Lemma "Exact second moment")
    p = 0.7
    m, l, n = A.shape
    P = perms(l, n)
    v = (1 - p) / p
    shares = []
    for i in range(m):
        a = flat(A[i]); s2 = a @ a
        Sa = v * s2 * np.outer(a, a) + v / p * np.diag(a**2 * (s2 - a**2))
        R = bcirc_row(A[i])
        Sig = EH2_exact(A[i], p) - np.linalg.matrix_power(R.T @ R, 2)
        cross = Sig - sum(P[r].T @ Sa @ P[r] for r in range(n))
        shares.append(np.linalg.norm(cross, 2) / np.linalg.norm(Sig, 2))
    print(f"\nCross terms at p={p}: ||cross||_2 / ||Sigma_i||_2 in [{min(shares):.2f}, {max(shares):.2f}]")


if __name__ == "__main__":
    main()
