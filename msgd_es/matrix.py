"""Matrix case: exact second moment of the debiased curvature and expected-smoothness constants.

Model: rows A_i (1 x d), entries observed independently with probability p, correction C = I, masks redrawn at
every iteration, tau-nice minibatches. Older constants: L_max = a^4/(p^4 mu), L_full = lambda + L_max/m
(a = max_i ||A_i||). New constants: L_max <= a^2/p + (1-p)/(4 p^2 mu) * mean_i ||A_i||^4,
L_full <= lambda + (1-p)/m (a^2/p + a^4/(4 p^2 mu)).
"""
import itertools
import math

import numpy as np


def make_problem(m=40, d=5, seed=2026):
    """Rows: norm 0.4 + 1.2*U drawn first, then d Box-Muller Gaussians (mulberry32, seed 2026)."""
    from .rng import gauss_from, mulberry32
    r = mulberry32(seed)
    g = gauss_from(r)
    rows = []
    for _ in range(m):
        sc = 0.4 + 1.2 * r()
        row = np.array([g() for _ in range(d)])
        rows.append(sc * row / np.linalg.norm(row))
    return np.array(rows)


# ---------------------------------------------------------------- exact second moments (closed forms)
def EH2(a, p):
    """E_D[H^2] = (||a||^2/p) a^T a + ((1-p)/p^2) B,  B = diag(a_j^2 (||a||^2 - a_j^2))."""
    s = a @ a
    return s / p * np.outer(a, a) + (1 - p) / p**2 * np.diag(a**2 * (s - a**2))


def EH2_enumerate(a, p):
    """Same quantity by enumerating all 2^d masks (independent check)."""
    d = len(a)
    out = np.zeros((d, d))
    for bits in itertools.product([0, 1], repeat=d):
        dl = np.array(bits, float)
        prob = np.prod(np.where(dl == 1, p, 1 - p))
        at = a * dl
        G = np.outer(at, at)
        H = (G - (1 - p) * np.diag(np.diag(G))) / p**2
        out += prob * H @ H
    return out


def M_single(A, p, enumerate_masks=False):
    f = EH2_enumerate if enumerate_masks else EH2
    return sum(f(a, p) for a in A) / len(A)


def M_tau(A, p, tau, M):
    m = len(A)
    Q = A.T @ A / m
    b = m * (tau - 1) / (tau * (m - 1))
    rank1 = sum((a @ a) * np.outer(a, a) for a in A) / m**2
    return M / tau + b * (Q @ Q - rank1)


def rel_lmax(X, Q):
    w, U = np.linalg.eigh(Q)
    Qm = U @ np.diag(w**-0.5) @ U.T
    return np.linalg.eigvalsh(Qm @ X @ Qm)[-1]


# ---------------------------------------------------------------- constants
def constants(A, p):
    m = len(A)
    Q = A.T @ A / m
    ev = np.linalg.eigvalsh(Q)
    mu, lam = ev[0], ev[-1]
    n2 = (A**2).sum(1)
    a2 = n2.max()                       # a_max^2
    s4 = (n2**2).mean()                 # (1/m) sum ||A_i||^4
    L_old = a2**2 / (p**4 * mu)
    L_first = a2 / p + (1 - p) * s4 / (4 * p**2 * mu)
    L_second = a2 / p + (1 - p) * a2**2 / (4 * p**2 * mu)
    Lfull_new = lam + (1 - p) / m * (a2 / p + a2**2 / (4 * p**2 * mu))
    Lfull_old = lam + L_old / m
    return dict(Q=Q, mu=mu, lam=lam, a2=a2, L_old=L_old, L_first=L_first, L_second=L_second,
                Lfull_new=Lfull_new, Lfull_old=Lfull_old)


def weights(m, tau):
    return (m - tau) / (tau * (m - 1)), m * (tau - 1) / (tau * (m - 1))
