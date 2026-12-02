"""Expected-smoothness constants for tensor mSGD (t-product, uniform missing model, C = C_U).

Everything is computed in the block-circulant (bcirc) domain, with the conventions of the paper:
  - row slice i has entries A[i, j, s], column j in 0..l-1, depth s in 0..n-1; N = l*n;
  - the flattened slice a_i is a vector of length N with entry index e = s*l + j;
  - R_i = bcirc(A_i::) is n x N, with column index c*l + j and R_i[r, c*l + j] = A[i, j, (r - c) mod n];
  - Pi_r is the N x N permutation with a_i Pi_r = row r of R_i;
  - K_ef = sum_r Pi_r^T E_ef Pi_r are the lifted matrix units.

Main functions
  curvature(a, mask, p)      random curvature H_{i,D_i} in the bcirc domain
  EH2_exact(a, p)            exact E_D[H^2] (Lemma: linear + quadratic decomposition, lifted units)
  constants(A, p)            mu, lambda, rho_i, Bbar, new and older L_max / L_full
  L_exact_single / L_exact_tau   smallest admissible constants lambda_max(Q^{-1/2} M Q^{-1/2})
"""
import itertools

import numpy as np


# ------------------------------------------------------------------ structure
def flat(Ai):
    """(l, n) row slice -> flattened vector, index e = s*l + j."""
    return Ai.T.reshape(-1)


def bcirc_row(Ai):
    """(l, n) -> R_i (n x N), R[r, c*l + j] = Ai[j, (r - c) mod n]."""
    l, n = Ai.shape
    R = np.zeros((n, n * l))
    for r in range(n):
        for c in range(n):
            R[r, c * l:(c + 1) * l] = Ai[:, (r - c) % n]
    return R


def perms(l, n):
    """Pi_r, r = 0..n-1: (Pi_r)[(j,s), (c,j')] = 1{j'=j, s = r - c mod n}."""
    N = l * n
    P = np.zeros((n, N, N))
    for r in range(n):
        for c in range(n):
            for j in range(l):
                s = (r - c) % n
                P[r, s * l + j, c * l + j] = 1.0
    return P


def shift(n):
    S = np.zeros((n, n))
    for c in range(n):
        S[c, (c + 1) % n] = 1.0
    return S


def lifted_unit(e, f, l, n, P=None):
    """K_ef = sum_r Pi_r^T E_ef Pi_r."""
    P = perms(l, n) if P is None else P
    N = l * n
    E = np.zeros((N, N))
    E[e, f] = 1.0
    return sum(P[r].T @ E @ P[r] for r in range(n))


# ------------------------------------------------------------------ curvature and its second moment
def matrix_curvature(at, p):
    G = np.outer(at, at)
    return (G - (1 - p) * np.diag(np.diag(G))) / p**2


def curvature(Ai, mask, p):
    """H_{i,D_i} = (1/p^2)[R~^T R~ - (1-p) Diag(R~^T R~)], R~ = bcirc(mask o Ai)."""
    R = bcirc_row(Ai * mask)
    G = R.T @ R
    return (G - (1 - p) * np.diag(np.diag(G))) / p**2


def EH2_enumerate(Ai, p):
    """E_D[H^2] by enumerating all 2^N masks (small sizes only)."""
    l, n = Ai.shape
    N = l * n
    out = np.zeros((N, N))
    for bits in itertools.product([0, 1], repeat=N):
        d = np.array(bits, float).reshape(n, l).T          # mask[j, s], entry e = s*l + j
        pr = np.prod(np.where(d == 1, p, 1 - p))
        H = curvature(Ai, d, p)
        out += pr * H @ H
    return out


def B_tensor(Ai):
    """bold B_i = I_n kron diag(b_ij), b_ij = sum_s A_ijs^2 (||A_i||^2 - A_ijs^2)."""
    l, n = Ai.shape
    s2 = (Ai**2).sum()
    b = ((Ai**2) * (s2 - Ai**2)).sum(1)
    return np.kron(np.eye(n), np.diag(b)), b


def EH2_exact(Ai, p):
    """Closed form: E[H^2] = (R^T R)^2 + Sigma_i,
    Sigma_i = v sum_e a_e^2 G_e^2 + v^2 ( B_i + sum_{e != f, j_e = j_f} a_e^2 a_f^2 S^{2(s_e - s_f)} kron E_{j_e j_e} ),
    G_e = sum_f a_f (K_ef + K_fe) - a_e K_ee,  v = (1-p)/p."""
    l, n = Ai.shape
    N = l * n
    v = (1 - p) / p
    a = flat(Ai)
    P = perms(l, n)
    K = {}

    def Ku(e, f):
        if (e, f) not in K:
            K[(e, f)] = lifted_unit(e, f, l, n, P)
        return K[(e, f)]

    Sig = np.zeros((N, N))
    for e in range(N):
        G = sum(a[f] * (Ku(e, f) + Ku(f, e)) for f in range(N)) - a[e] * Ku(e, e)
        Sig += v * a[e] ** 2 * G @ G
    Bt, _ = B_tensor(Ai)
    S = shift(n)
    extra = np.zeros((N, N))
    for e in range(N):
        for f in range(N):
            je, se, jf, sf = e % l, e // l, f % l, f // l
            if e != f and je == jf:
                Ejj = np.zeros((l, l))
                Ejj[je, je] = 1.0
                extra += a[e] ** 2 * a[f] ** 2 * np.kron(np.linalg.matrix_power(S, (2 * (se - sf)) % n), Ejj)
    Sig += v**2 * (Bt + extra)
    R = bcirc_row(Ai)
    RR = R.T @ R
    return RR @ RR + Sig


# ------------------------------------------------------------------ constants
def Q_of(A):
    m = A.shape[0]
    return sum(bcirc_row(A[i]).T @ bcirc_row(A[i]) for i in range(m)) / m


def rel_lmax(X, Q):
    w, U = np.linalg.eigh(Q)
    Qm = U @ np.diag(w**-0.5) @ U.T
    return float(np.linalg.eigvalsh(Qm @ X @ Qm)[-1])


def C_tensor(Ai):
    """bold C_i = I_n kron diag(c_ij), c_ij = sum_s A_ijs^2 (||A_ij:||^2 - A_ijs^2) (same-column mass, c_ij <= b_ij)."""
    l, n = Ai.shape
    col = (Ai**2).sum(1, keepdims=True)
    c = ((Ai**2) * (col - Ai**2)).sum(1)
    return np.kron(np.eye(n), np.diag(c)), c


def local_bound(Ai, p):
    """Upper bound of Lemma (row bound): (rho + n v ||A||^2) R^T R + n v B + v^2 (B + C)."""
    l, n = Ai.shape
    v = (1 - p) / p
    R = bcirc_row(Ai)
    rho = np.linalg.eigvalsh(R @ R.T)[-1]
    Bt, _ = B_tensor(Ai)
    Ct, _ = C_tensor(Ai)
    return (rho + n * v * (Ai**2).sum()) * R.T @ R + n * v * Bt + v**2 * (Bt + Ct)


def constants(A, p):
    """New constants (separate linear / quadratic bounds, averaged correction D) and the older constants of the draft.

    d_j = (n v + v^2) bbar_j + v^2 cbar_j,  Dbar = I_n kron diag(d_j),  kappa = lambda_max(Q^{-1/2} Dbar Q^{-1/2}).
    Lmax_new   = max_i (rho_i + n v ||A_i||^2) + kappa
    Lmax_mu    = max_i (rho_i + n v ||A_i||^2) + max_j d_j / mu
    Lmax_coarse (n >= 2) = n aF^2 / p + (n v + 2 v^2) (1 - 1/n) mean_i ||A_i||^4 / mu
    Lfull_new  = lambda + (n v aF^2 + kappa) / m
    Lmax_prev / Lfull_prev: previous version (Cauchy-Schwarz on the whole Z_i), kept for comparison.
    """
    m, l, n = A.shape
    v = (1 - p) / p
    Q = Q_of(A)
    ev, U = np.linalg.eigh(Q)
    mu, lam = ev[0], ev[-1]
    Qm = U @ np.diag(ev**-0.5) @ U.T
    F2 = (A**2).sum((1, 2))                                   # ||A_i::||_F^2
    aF2 = F2.max()
    rho = np.array([np.linalg.eigvalsh(bcirc_row(A[i]) @ bcirc_row(A[i]).T)[-1] for i in range(m)])
    b = np.array([B_tensor(A[i])[1] for i in range(m)])        # (m, l)
    c = np.array([C_tensor(A[i])[1] for i in range(m)])        # (m, l)
    bbar, cbar = b.mean(0), c.mean(0)
    Bbar = bbar.max()                                         # max_j (1/m) sum_i b_ij
    bmax = b.max()
    d = (n * v + v**2) * bbar + v**2 * cbar
    Dbar = np.kron(np.eye(n), np.diag(d))
    kappa = float(np.linalg.eigvalsh(Qm @ Dbar @ Qm)[-1])
    geo = (rho + n * v * F2).max()
    Lmax_new = geo + kappa
    Lmax_mu = geo + d.max() / mu
    Lmax_coarse = n * aF2 / p + (n * v + min(n, 2) * v**2) * (1 - 1 / n) * (F2**2).mean() / mu
    Lfull_new = lam + (n * v * aF2 + kappa) / m
    Lmax_prev = geo + n * v * Bbar / (p * mu)
    Lfull_prev = lam + n * (1 - p) / (m * p) * (aF2 + Bbar / (p * mu))
    Lmax_old = n**2 * aF2**2 / (p**4 * mu)                    # draft Lemma, a_max = max ||A_i::||_F
    Lfull_old = lam / n + Lmax_old / m                        # draft Lemma (with its 1/n)
    return dict(Q=Q, mu=mu, lam=lam, aF2=aF2, rho=rho, Bbar=Bbar, bmax=bmax, Cbar=cbar.max(), d=d, kappa=kappa,
                Lmax_new=Lmax_new, Lmax_mu=Lmax_mu, Lmax_coarse=Lmax_coarse, Lfull_new=Lfull_new,
                Lmax_prev=Lmax_prev, Lfull_prev=Lfull_prev, Lmax_old=Lmax_old, Lfull_old=Lfull_old)


def M_single(A, p):
    return sum(EH2_exact(A[i], p) for i in range(A.shape[0])) / A.shape[0]


def M_tau(A, p, tau, M=None):
    m = A.shape[0]
    M = M_single(A, p) if M is None else M
    Q = Q_of(A)
    b = m * (tau - 1) / (tau * (m - 1))
    RR2 = sum(np.linalg.matrix_power(bcirc_row(A[i]).T @ bcirc_row(A[i]), 2) for i in range(m)) / m**2
    return M / tau + b * (Q @ Q - RR2)


def make_problem(m=20, l=3, n=4, seed=2026):
    """Row slice: Frobenius norm 0.4 + 1.2*U drawn first, then l*n Box-Muller Gaussians,
    entry (j, s) = draw number s*l + j (mulberry32, seed 2026)."""
    from .rng import gauss_from, mulberry32
    r = mulberry32(seed)
    g = gauss_from(r)
    A = np.zeros((m, l, n))
    for i in range(m):
        sc = 0.4 + 1.2 * r()
        X = np.array([g() for _ in range(l * n)]).reshape(n, l).T
        A[i] = sc * X / np.linalg.norm(X)
    return A


def weights(m, tau):
    return (m - tau) / (tau * (m - 1)), m * (tau - 1) / (tau * (m - 1))
