"""Numerical checks of every identity and bound used in the tensor section (exact enumeration of masks)."""
import itertools
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from msgd_es.tensor import *  # noqa: E402,F401,F403

rng = np.random.default_rng(7)
ok = True
def check(name, err, tol=1e-9):
    global ok
    ok &= err < tol
    print(f"  {name:66s} {err:9.2e}  {'ok' if err < tol else 'FAIL'}")

for (l, n) in [(2, 3), (3, 2), (2, 2)]:
    print(f"l={l}, n={n}")
    Ai = rng.standard_normal((l, n)); a = flat(Ai); N = l * n; P = perms(l, n)
    # rows of R_i are a_i Pi_r
    R = bcirc_row(Ai)
    check("row r of bcirc(A_i::) = a_i Pi_r", max(np.abs(R[r] - a @ P[r]).max() for r in range(n)))
    # lifted units: K_ef = S^{s_e - s_f} kron E_{j_e j_f}, and the product rule
    S = shift(n); err = 0; err2 = 0
    for e, f, g, h in itertools.product(range(N), repeat=4):
        je, se, jf, sf, jg, sg, jh, sh = e % l, e // l, f % l, f // l, g % l, g // l, h % l, h // l
        Eu = lambda x, y: np.outer(np.eye(l)[x], np.eye(l)[y])
        Kef = lifted_unit(e, f, l, n, P)
        if g == 0 and h == 0:
            err = max(err, np.abs(Kef - np.kron(np.linalg.matrix_power(S, (se - sf) % n), Eu(je, jf))).max())
        if (e + f + g + h) % 5 == 0:   # subsample the product rule
            lhs = Kef @ lifted_unit(g, h, l, n, P)
            rhs = (jf == jg) * np.kron(np.linalg.matrix_power(S, (se - sf + sg - sh) % n), Eu(je, jh))
            err2 = max(err2, np.abs(lhs - rhs).max())
    check("K_ef = S^(s_e - s_f) kron E_(j_e j_f)", err)
    check("product rule K_ef K_gh = 1{j_f=j_g} S^(.) kron E_(j_e j_h)", err2)
    for p in (0.35, 0.8):
        # lift identity for every mask
        err = 0
        for bits in itertools.product([0, 1], repeat=N):
            d = np.array(bits, float).reshape(n, l).T
            H = curvature(Ai, d, p)
            Hl = sum(P[r].T @ matrix_curvature(flat(Ai * d), p) @ P[r] for r in range(n))
            err = max(err, np.abs(H - Hl).max())
        check(f"p={p}: lift H = sum_r Pi_r^T H_a Pi_r (all masks)", err)
        E1 = EH2_enumerate(Ai, p); E2 = EH2_exact(Ai, p)
        check(f"p={p}: exact second moment (closed form vs enumeration)", np.abs(E1 - E2).max())
        # row bound: E[H^2] <= (rho + n v ||A||^2) R^T R + (n v / p) B
        v = (1 - p) / p; rho = np.linalg.eigvalsh(R @ R.T)[-1]; Bt, _ = B_tensor(Ai)
        gap = (rho + n * v * (Ai**2).sum()) * R.T @ R + n * v / p * Bt - E2
        check(f"p={p}: row bound (matrix inequality, min eigenvalue >= 0)", max(0, -np.linalg.eigvalsh(gap)[0]))

print("constants on a random problem, several p and tau: bounds >= exact")
A = rng.standard_normal((12, 2, 3)) * 0.6
for p in (0.3, 0.6, 1.0):
    c = constants(A, p); M = M_single(A, p); Lex = rel_lmax(M, c["Q"])
    check(f"p={p}: L_max new >= exact ({c['Lmax_new']:.3f} vs {Lex:.3f})", max(0, Lex - c["Lmax_new"]))
    check(f"p={p}: coarse >= new (mu) >= new (kappa)", max(0, c["Lmax_new"] - c["Lmax_mu"], c["Lmax_mu"] - c["Lmax_coarse"]))
    check(f"p={p}: new <= previous version (L_max and L_full)",
          max(0, c["Lmax_new"] - c["Lmax_prev"], c["Lfull_new"] - c["Lfull_prev"]))
    for tau in (1, 4, 12):
        a_t, b_t = weights(12, tau)
        Ln = a_t * c["Lmax_new"] + b_t * c["Lfull_new"]
        Le = rel_lmax(M_tau(A, p, tau, M), c["Q"])
        check(f"p={p}, tau={tau}: L(tau) new >= exact ({Ln:.3f} vs {Le:.3f})", max(0, Le - Ln))
# minibatch second moment by Monte Carlo
p, tau = 0.6, 4; m = 12; Mt = M_tau(A, p, tau); e = rng.standard_normal(6); acc = 0; T = 40000
for _ in range(T):
    S_ = rng.choice(m, tau, replace=False); g = np.zeros(6)
    for i in S_:
        g += curvature(A[i], (rng.random((2, 3)) < p).astype(float), p) @ e
    g /= tau; acc += g @ g
check(f"M_tau by Monte Carlo (rel. error, {T} draws)", abs(acc / T - e @ Mt @ e) / (e @ Mt @ e), 0.02)
print("claims justified in the text (assumptions, reduction, row bound, limits, other models)")
B = rng.standard_normal((7, 3, 4)); m_, l_, n_ = B.shape; N_ = l_ * n_
Bc = np.block([[B[:, :, (r - c) % n_] for c in range(n_)] for r in range(n_)])
sv = np.sort(np.linalg.svd(Bc, compute_uv=False)); Bh = np.fft.fft(B, axis=2)
svf = np.sort(np.concatenate([np.linalg.svd(Bh[:, :, k], compute_uv=False) for k in range(n_)]))
check("sing. values of bcirc(A) = those of all Fourier slices", np.abs(sv - svf).max())
check("Q = bcirc(A)^T bcirc(A)/m = (1/m) sum_i R_i^T R_i", np.abs(Bc.T @ Bc / m_ - Q_of(B)).max())
Pn = perms(l_, n_); e1 = e2 = e3 = 0
for i in range(m_):
    Ai = B[i]; R = bcirc_row(Ai); rho = np.linalg.eigvalsh(R @ R.T)[-1]; s2 = (Ai**2).sum(); a = flat(Ai)
    e1 = max(e1, s2 - rho, rho - n_ * s2, 0)
    Ba = np.diag(a**2 * (s2 - a**2)); Bt, b = B_tensor(Ai)
    e2 = max(e2, np.abs(sum(Pn[r].T @ Ba @ Pn[r] for r in range(n_)) - Bt).max())
    e3 = max(e3, b.max() - (1 - 1 / n_) * s2**2, 0)
check("||A_i||^2 <= rho_i <= n ||A_i||^2", e1)
check("sum_r Pi_r^T B_a Pi_r = I_n kron diag(b_i)", e2)
check("b_ij <= (1 - 1/n) ||A_i||^4  (n >= 2)", e3)
worst = 0
for _ in range(500):
    Ai = rng.standard_normal((3, 4)); pp = rng.uniform(.1, 1); d = (rng.random((3, 4)) < pp).astype(float)
    sm = ((Ai * d)**2).sum()
    if sm > 0:
        worst = max(worst, np.linalg.norm(curvature(Ai, d, pp), 2) - 4 * sm / pp**2)
check("||H_i||_2 <= n ||a~_i||^2 / p^2 (old Lemma, final bound)", max(0, worst))
A2 = rng.standard_normal((10, 2, 3)) * 0.7
for pp in (1.0, 0.5):
    c = constants(A2, pp); Lf = rel_lmax(M_tau(A2, pp, 10), c["Q"])
    check(f"p={pp}: exact L_full >= lambda", max(0, c["lam"] - Lf))
B1 = rng.standard_normal((9, 4, 1))
for pp in (0.3, 0.7):
    ct = constants(B1, pp); F2 = (B1**2).sum((1, 2)); a2 = F2.max(); mu = ct["mu"]
    Lm = a2 / pp + (1 - pp) * (F2**2).mean() / (4 * pp**2 * mu)
    Lfm = ct["lam"] + (1 - pp) / 9 * (a2 / pp + a2**2 / (4 * pp**2 * mu))
    check(f"n=1, p={pp}: tensor bounds <= matrix bounds", max(0, ct["Lmax_new"] - Lm, ct["Lfull_new"] - Lfm))
Cc = rng.random((3, 3, 4)); bcC = np.block([[Cc[:, :, (r - c) % 4] for c in range(4)] for r in range(4)])
Pm = np.array([[Cc[e % 3, f % 3, (f // 3 - e // 3) % 4] for f in range(12)] for e in range(12)])
check("Pi_r bcirc(C) Pi_r^T = P, P_ef = C_(j_e j_f (s_f - s_e)), every r",
      max(np.abs(Pn[r] @ bcC @ Pn[r].T - Pm).max() for r in range(4)))
print("row bound with separate linear / quadratic estimates (and its equality at n = 1)")
for (l_, n_) in [(2, 3), (3, 4), (2, 5), (4, 2), (5, 1)]:
    gap = 0; eq = 0
    for _ in range(4):
        Ai = rng.standard_normal((l_, n_))
        for pp in (0.2, 0.5, 0.9):
            Dm = local_bound(Ai, pp) - EH2_exact(Ai, pp)
            gap = max(gap, -np.linalg.eigvalsh(Dm)[0])
            if n_ == 1:
                eq = max(eq, np.abs(Dm).max())
            Ct, c_ = C_tensor(Ai); _, b_ = B_tensor(Ai)
            gap = max(gap, (c_ - b_).max())
    check(f"l={l_}, n={n_}: E[H^2] <= local bound, and c_ij <= b_ij", max(0, gap))
    if n_ == 1:
        check("n=1: local bound = E[H^2] (equality)", eq)
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
