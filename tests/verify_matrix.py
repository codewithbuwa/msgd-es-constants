"""Numerical checks of every identity and bound used in the matrix section (exact enumeration of masks)."""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from msgd_es.matrix import EH2, EH2_enumerate, M_single, M_tau, constants, rel_lmax, weights  # noqa: E402

rng = np.random.default_rng(3)
ok = True


def check(name, err, tol=1e-9):
    global ok
    ok &= err < tol
    print(f"  {name:62s} {err:9.2e}  {'ok' if err < tol else 'FAIL'}")


d = 4
E = lambda j, k: np.outer(np.eye(d)[j], np.eye(d)[k])  # noqa: E731
for p in (0.35, 0.8):
    a = rng.standard_normal(d)
    v = (1 - p) / p
    A2 = np.outer(a, a)
    n2 = a @ a
    B = np.diag(a**2 * (n2 - a**2))
    errd = errS = 0
    Sig = np.zeros((d, d))
    for bits in itertools.product([0, 1], repeat=d):
        dl = np.array(bits, float)
        pr = np.prod(np.where(dl == 1, p, 1 - p))
        at = a * dl
        G = np.outer(at, at)
        H = (G - (1 - p) * np.diag(np.diag(G))) / p**2
        u = dl / p - 1
        Gj = [sum(a[k] * (E(j, k) + E(k, j)) for k in range(d)) - a[j] * E(j, j) for j in range(d)]
        Zl = sum(u[j] * a[j] * Gj[j] for j in range(d))
        Zq = sum(u[j] * u[k] * a[j] * a[k] * E(j, k) for j in range(d) for k in range(d) if j != k)
        errd = max(errd, np.abs(H - A2 - Zl - Zq).max())
        Sig += pr * (H - A2) @ (H - A2)
    check(f"p={p}: Z = linear + quadratic (all masks)", errd)
    check(f"p={p}: Sigma = v||a||^2 a^T a + (1-p)/p^2 B", np.abs(Sig - (v * n2 * A2 + (1 - p) / p**2 * B)).max())
    check(f"p={p}: E[H^2] closed form vs enumeration", np.abs(EH2(a, p) - EH2_enumerate(a, p)).max())
    check(f"p={p}: G_j^2 = a^T a + (||a||^2 - a_j^2) E_jj",
          max(np.abs(Gj[j] @ Gj[j] - A2 - (n2 - a[j]**2) * E(j, j)).max() for j in range(d)))
# spectral bounds mu Q <= Q^2 <= lambda Q
A = rng.standard_normal((15, d))
Q = A.T @ A / 15
w = np.linalg.eigvalsh(Q)
check("lambda Q - Q^2 and Q^2 - mu Q are PSD",
      max(0, -np.linalg.eigvalsh(w[-1] * Q - Q @ Q)[0], -np.linalg.eigvalsh(Q @ Q - w[0] * Q)[0]))
# bounds above the exact constants
for p in (0.3, 0.6, 1.0):
    c = constants(A, p)
    M = M_single(A, p)
    check(f"p={p}: L_max first bound >= exact", max(0, rel_lmax(M, c["Q"]) - c["L_first"]))
    for tau in (1, 5, 15):
        a_t, b_t = weights(15, tau)
        check(f"p={p}, tau={tau}: L(tau) new >= exact",
              max(0, rel_lmax(M_tau(A, p, tau, M), c["Q"]) - (a_t * c["L_first"] + b_t * c["Lfull_new"])))
# minibatch second moment by Monte Carlo
p, tau = 0.7, 5
Mt = M_tau(A, p, tau, M_single(A, p))
e = rng.standard_normal(d)
acc, T = 0.0, 60000
for _ in range(T):
    S = rng.choice(15, tau, replace=False)
    g = np.zeros(d)
    for a in A[S] * (rng.random((tau, d)) < p):
        G = np.outer(a, a)
        g += (G - (1 - p) * np.diag(np.diag(G))) / p**2 @ e
    g /= tau
    acc += g @ g
check(f"M_tau by Monte Carlo (rel. error, {T} draws)", abs(acc / T - e @ Mt @ e) / (e @ Mt @ e), 0.02)
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
