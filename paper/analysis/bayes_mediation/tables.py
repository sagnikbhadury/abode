"""Likelihood tables of FORMULATION.md section 5 (agreed 17 Dec 2026): log p(labels | sigma_s, phi_f) for one image.
EP Gaussian -> importance sampling (1,000 antithetic draws, doubled to 8,000) -> accepted if ESS >= 200 and Pareto k < 0.7
-> otherwise sequential Monte Carlo, two runs of 1,000 particles averaged (two of 4,000 if they differ by more than 0.3)."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE / "agent_hier"), str(HERE.parent / "label_field"), str(HERE.parents[1])]
import label_field as lf, ep_table as ept
NEED, KMAX, M0, MMAX = 200, .7, 1000, 8000


def pareto_k(lw):
    """Shape of the generalized Pareto fit to the largest weights: tail size and estimator of loo::psis (Vehtari et al.; Zhang & Stephens 2009)."""
    S = len(lw); m = int(min(np.ceil(.2 * S), np.ceil(3 * np.sqrt(S)))); o = np.sort(lw - lw.max()); cut = o[-m - 1]
    x = np.exp(o[-m:]) - np.exp(cut); x = np.sort(x)
    if x[-1] <= 0 or x[0] == x[-1]: return -np.inf
    n = len(x); M = 30 + int(np.sqrt(n)); q = x[int(n / 4 + .5) - 1]
    if q <= 0: return np.inf
    th = 1 / x[-1] + (1 - np.sqrt(M / (np.arange(1, M + 1) - .5))) / (3 * q)
    k = np.log1p(-th[:, None] * x).mean(1); l = n * (np.log(-th / k) - k - 1); w = np.array([1 / np.exp(l - v).sum() for v in l])
    t = (th * w).sum(); k = np.log1p(-t * x).mean(); return (k * n + 5) / (n + 10)          # weak prior of loo


class Geo:
    """Everything that depends only on the square centres of one image; reused over simulated label sets."""
    def __init__(self, xy):
        self.K = lf.covariances(np.asarray(xy, float)); k = len(xy); self.LKi = np.empty_like(self.K); self.ld = np.empty(len(self.K))
        for g, K in enumerate(self.K):
            L = np.linalg.cholesky(K); self.LKi[g] = solve_triangular(L, np.eye(k), lower=True, check_finite=False); self.ld[g] = np.log(np.diag(L)).sum()


def ep(a, n, K, eta, it=60, damp=.9, tol=1e-3):
    """Same updates as agent_hier/ep_table.ep (checked against it); converged grid points leave the batch and triangular solves replace LU."""
    G, k = eta.shape; p = expit(eta); T = np.maximum(n * p * (1 - p), 1e-6); nu = T * eta + a - n * p; mu = np.full_like(eta, np.inf); S = np.empty_like(K); conv = np.zeros(G, bool); act = np.arange(G); I = np.eye(k)
    for _ in range(it):
        d = np.empty((len(act), k)); old = mu[act].copy()
        for j, g in enumerate(act):
            s = np.sqrt(T[g]); L = np.linalg.cholesky(I + s[:, None] * K[g] * s); V = solve_triangular(L, s[:, None] * K[g], lower=True, check_finite=False); S[g] = K[g] - V.T @ V; mu[g] = S[g] @ nu[g]; d[j] = np.diag(S[g])
        done = np.abs(mu[act] - old).max(1) < tol; conv[act[done]] = True; act, d = act[~done], d[~done]
        if not len(act): break
        vc = 1 / np.maximum(1 / d - T[act], 1e-8); mc = vc * (mu[act] / d - nu[act]); mh, vh, _l = ept.tilted(a, n, mc, vc)
        T[act] = (1 - damp) * T[act] + damp * np.maximum(1 / vh - 1 / vc, 1e-8); nu[act] = (1 - damp) * nu[act] + damp * (mh / vh - mc / vc)
    return mu, S, conv


def isamp(a, n, geo, g, mu, C, M, rng):
    z = rng.standard_normal((M // 2, len(a))); z = np.r_[z, -z]; e = mu + z @ C.T; u = e @ geo.LKi[g].T
    return e @ a - np.logaddexp(0, e) @ n - .5 * (u ** 2).sum(1) + .5 * (z ** 2).sum(1) + np.log(np.diag(C)).sum() - geo.ld[g]


FLAT, FAR = .99, 15.


def table(a, n, geo, rng, exact=False):
    """returns (G,4): log marginal, ESS, Pareto k, method (0 = importance sampling, 1 = SMC, 2 = SMC with 4,000, 3 = not refined) and the largest SMC gap.
    Two implementation rules, dated 17 Dec 2026 (exact=True switches both off):
      FLAT  ESS >= 99% of the draws is accepted whatever k is: the weights are nearly constant (relative SE <= 0.1/sqrt(1000) = 0.003) and k only describes
            the tail of negligible fluctuations;
      FAR   a grid point more than 15 log units below the best one of the image is not refined: it carries < 3.1e-7 of the likelihood of the best point."""
    eta = lf.laplace(a, n, geo.K)[1]; mu, S, conv = ep(a, n, geo.K, eta); G = len(geo.K); out = np.zeros((G, 4)); gap = 0.; LW = []; CH = []; I = 1e-9 * np.eye(len(a))
    for g in range(G):
        CH.append(np.linalg.cholesky(S[g] + I)); LW.append(isamp(a, n, geo, g, mu[g], CH[g], M0, rng)); out[g, :2] = ept.summ(LW[g])
    for g in np.argsort(-out[:, 0]):
        lw = LW[g]; z, e = out[g, :2]; best = out[:, 0].max(); flat = e >= FLAT * len(lw) and not exact; k = 0. if flat else pareto_k(lw); meth = 0
        ok = lambda: flat or (e >= NEED and k < KMAX)
        if not ok() and z < best - FAR and not exact: out[g] = z, e, k, 3; continue
        while not ok() and len(lw) < MMAX:
            lw = np.r_[lw, isamp(a, n, geo, g, mu[g], CH[g], len(lw), rng)]; z, e = ept.summ(lw); k = pareto_k(lw)
        if not ok():
            r = [ept.smc(a, n, geo.K[g], mu[g], S[g], 1000, rng)[0] for _ in range(2)]; meth = 1
            if abs(r[0] - r[1]) > .3: r = [ept.smc(a, n, geo.K[g], mu[g], S[g], 4000, rng)[0] for _ in range(2)]; meth = 2
            z = np.mean(r); gap = max(gap, abs(r[0] - r[1]))
        out[g] = z, e, k, meth
    return out, gap, conv.all()


def h_table(xys, rng, draws=400):
    """E(O | sigma, phi) for new fields, averaged over the square layouts of all images; uses no labels."""
    z = np.zeros(len(lf.GRID))
    for xy in xys:
        D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        for p in lf.PHIS:
            f = rng.standard_normal((draws, len(xy))) @ np.linalg.cholesky(lf.matern32(D, p) + 1e-8 * np.eye(len(xy))).T
            for g in np.flatnonzero((lf.GRID[:, 1] == p) & (lf.GRID[:, 0] > 0)): z[g] += lf.standardized_beta(lf.GRID[g, 0] * f).mean()
    z /= len(xys); z[0] = 1.; return z
