# Expected-smoothness constants for SGD with missing data

Code accompanying the note *Unconstrained Stochastic Gradient Descent for Incomplete Matrix and Tensor Linear
Systems: A Convergence Theory via Expected Smoothness*. It computes the expected-smoothness constants of the
debiased SGD estimator for linear systems with missing data, in the matrix case and in the tensor case
(t-product), compares the new constants with the older ones, and checks every identity used in the proofs.

## Setting

- Matrix case: $F(x)=\frac1{2m}\|Ax-b\|^2$, rows observed entrywise with probability $p$ (correction $C=I$).
- Tensor case: $F(\mathcal X)=\frac1{2m}\|\mathcal A*\mathcal X-\mathcal B\|^2$ under the t-product, uniform missing model
  ($\mathcal C=\mathcal C_U$); all computations are done in the block-circulant (bcirc) domain.
- Masks redrawn at every iteration, $\tau$-nice minibatches, $L(\tau)=a_\tau L_{\max}+b_\tau L_{\rm full}$.

| constant | older | new |
|---|---|---|
| matrix $L_{\max}$ | $a_{\max}^4/(p^4\mu)$ | $a_{\max}^2/p+(1-p)\,\overline{\|A_i\|^4}/(4p^2\mu)$ |
| matrix $L_{\rm full}$ | $\lambda+L_{\max}/m$ | $\lambda+\frac{1-p}{m}\big(a_{\max}^2/p+a_{\max}^4/(4p^2\mu)\big)$ |
| tensor $L_{\max}$ | $n^2a_F^4/(p^4\mu)$ | $\max_i(\rho_i+n\frac{1-p}p\|\mathcal A_{i::}\|^2)+n\frac{1-p}{p}\bar B/(p\mu)$ |
| tensor $L_{\rm full}$ | $\lambda/n+L_{\max}/m$ | $\lambda+\frac{n(1-p)}{mp}\big(a_F^2+\bar B/(p\mu)\big)$ |

"Exact" is the smallest admissible constant, $\lambda_{\max}(Q^{-1/2}M_\tau Q^{-1/2})$, where $M_\tau$ is the exact
minibatch second moment of the debiased curvature.

## Layout

```
msgd_es/
  rng.py       mulberry32 generator + Box-Muller (same data as the interactive pages)
  matrix.py    exact second moment E[H^2], M_tau, older/new constants (matrix case)
  tensor.py    bcirc blocks, permutations Pi_r, lifted units K_ef, exact second moment, constants (tensor case)
scripts/
  illustration_matrix.py   tables of the matrix illustration (m=40, d=5)
  illustration_tensor.py   tables of the tensor illustration (m=20, l=3, n=4)
tests/
  verify_matrix.py   linear + quadratic decomposition, Sigma_i, E[H^2] vs enumeration, mu Q <= Q^2 <= lambda Q,
                     bounds >= exact, M_tau by Monte Carlo
  verify_tensor.py   rows of bcirc = a_i Pi_r, K_ef = S^(s_e-s_f) kron E, product rule, lift identity (all masks),
                     exact second moment vs enumeration, row bound, bounds >= exact, M_tau by Monte Carlo
```

## Usage

```bash
pip install -r requirements.txt     # only numpy
python3 tests/verify_matrix.py      # a few seconds
python3 tests/verify_tensor.py      # a few seconds
python3 scripts/illustration_matrix.py
python3 scripts/illustration_tensor.py
```
or `bash run_all.sh`. Every check prints its error and `ok`/`FAIL`; the tests exit with a nonzero code on failure.

## Expected output (tables of the note)

Matrix, $m=40$, $d=5$ ($\mu=0.1144$, $\lambda=0.4424$, $a_{\max}^2=2.504$):

| $p$ | older | new (first) | new (second) | exact |
|---|---|---|---|---|
| 0.3 | 6763.42 | 43.05 | 114.87 | 19.46 |
| 0.5 | 876.54 | 13.93 | 32.40 | 6.76 |
| 0.7 | 228.17 | 6.31 | 11.96 | 3.47 |
| 1.0 | 54.78 | 2.50 | 2.50 | 1.93 |

Tensor, $m=20$, $\ell=3$, $n=4$ ($\mu=0.1436$, $\lambda=0.5858$, $a_F^2=2.378$, $\bar B=0.607$):

| $p$ | older | new | coarse | exact |
|---|---|---|---|---|
| 0.3 | 77836.1 | 157.96 | 368.57 | 35.10 |
| 0.5 | 10087.6 | 47.53 | 105.65 | 10.25 |
| 0.7 | 2625.9 | 18.61 | 40.11 | 5.04 |
| 1.0 | 630.5 | 4.18 | 9.51 | 3.07 |

## Notes

- Data generation: for each row (row slice), the norm $0.4+1.2\,U$ is drawn first, then the Gaussians, from the
  mulberry32 generator seeded with 2026; in the tensor case entry $(j,s)$ is draw number $s\ell+j$.
- The exact constants use closed forms; the tests check them against the enumeration of all $2^{d}$ (matrix) or
  $2^{\ell n}$ (tensor) masks of a row, so the enumeration is only practical for small sizes.
- The tensor bound averages the correction over the rows, $\bar B=\max_j\frac1m\sum_i b_{ij}$, instead of
  $\max_{i,j}b_{ij}$.
