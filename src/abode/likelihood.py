"""Likelihood tables of the regional separation: log p(labels | sigma, phi) of one image at the 28 grid points.

Expectation propagation (EP) gives a Gaussian proposal; importance sampling with 1,000 antithetic draws
(doubled up to 8,000) is accepted when the effective sample size is at least 200 and the Pareto k is below 0.7.
Otherwise the value comes from sequential Monte Carlo (two runs of 1,000 particles, averaged; two of 4,000 if
they differ by more than 0.3).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit

from . import field as lf

NEED, KMAX, M0, MMAX = 200, .7, 1000, 8000
FLAT, FAR = .99, 15.
_X = np.linspace(-1, 1, 81)


def summ(lw):
    """log mean weight and effective sample size of log weights lw."""
    w = np.exp(lw - lw.max())
    return lw.max() + np.log(w.mean()), w.sum() ** 2 / (w ** 2).sum()


def tilted(a, n, m, v, it=30):
    """Mean, variance and log normaliser of N(eta; m, v) Binomial(a | n, expit(eta)), by the trapezoid rule
    on a sinh grid around the mode."""
    e = m.copy()
    for _ in range(it):
        p = expit(e); g = a - n * p - (e - m) / v; h = n * p * (1 - p) + 1 / v; e = e + np.clip(g / h, -2, 2)
    p = expit(e); s = 1 / np.sqrt(n * p * (1 - p) + 1 / v); U = np.arcsinh(9 * np.sqrt(v) / s)[..., None]; u = U * _X
    t = e[..., None] + s[..., None] * np.sinh(u)
    l = a[:, None] * t - n[:, None] * np.logaddexp(0, t) - .5 * (t - m[..., None]) ** 2 / v[..., None] + np.log(np.cosh(u) * U)
    c = l.max(-1, keepdims=True); w = np.exp(l - c); z = w.sum(-1, keepdims=True); w /= z; mu = (w * t).sum(-1)
    return mu, (w * (t - mu[..., None]) ** 2).sum(-1), (c + np.log(z))[..., 0] + np.log(s * (_X[1] - _X[0])) - .5 * np.log(2 * np.pi * v)


def smc(a, n, K, mu, S, M, rng, keep=.9, moves=5):
    """log marginal likelihood by sequential Monte Carlo from q = N(mu, S) to the posterior (tempered weights)."""
    k = len(a); C = np.linalg.cholesky(S + 1e-9 * np.eye(k)); LK = np.linalg.cholesky(K)
    c0 = np.log(np.diag(C)).sum() - np.log(np.diag(LK)).sum()

    def f(z):
        e = mu + z @ C.T; u = np.linalg.solve(LK, e.T)
        return (a * e - n * np.logaddexp(0, e)).sum(1) - .5 * (u ** 2).sum(0) + .5 * (z ** 2).sum(1) + c0

    z = rng.standard_normal((M, k)); lw = f(z); b = 0.; out = 0.; rho = .9; nt = 0
    while b < 1:
        lo, hi = 0., 1 - b
        for _ in range(30):
            d = (lo + hi) / 2; lo, hi = (d, hi) if summ(d * lw)[1] > keep * M else (lo, d)
        d = 1 - b if summ((1 - b) * lw)[1] > keep * M else max(lo, 1e-4); out += summ(d * lw)[0]; b = min(1., b + d); nt += 1
        w = np.exp(d * (lw - lw.max())); j = np.searchsorted(np.cumsum(w) / w.sum(), (rng.random() + np.arange(M)) / M).clip(max=M - 1)
        z, lw = z[j], lw[j]
        for _ in range(moves):
            zn = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal((M, k)); ln = f(zn); ok = np.log(rng.random(M)) < b * (ln - lw)
            z[ok], lw[ok] = zn[ok], ln[ok]
            r = ok.mean(); rho = np.clip(rho + (.05 if r < .25 else -.05 if r > .5 else 0) * (1 - rho) * 4, 0, .995)
    return out, nt


def pareto_k(lw):
    """Shape of the generalized Pareto fit to the largest weights (tail size and estimator of loo::psis)."""
    S = len(lw); m = int(min(np.ceil(.2 * S), np.ceil(3 * np.sqrt(S)))); o = np.sort(lw - lw.max()); cut = o[-m - 1]
    x = np.exp(o[-m:]) - np.exp(cut); x = np.sort(x)
    if x[-1] <= 0 or x[0] == x[-1]:
        return -np.inf
    n = len(x); M = 30 + int(np.sqrt(n)); q = x[int(n / 4 + .5) - 1]
    if q <= 0:
        return np.inf
    th = 1 / x[-1] + (1 - np.sqrt(M / (np.arange(1, M + 1) - .5))) / (3 * q)
    k = np.log1p(-th[:, None] * x).mean(1); l = n * (np.log(-th / k) - k - 1); w = np.array([1 / np.exp(l - v).sum() for v in l])
    t = (th * w).sum(); k = np.log1p(-t * x).mean()
    return (k * n + 5) / (n + 10)


class Geo:
    """Everything that depends only on the square centres of one image."""

    def __init__(self, xy):
        self.K = lf.covariances(np.asarray(xy, float)); k = len(xy)
        self.LKi = np.empty_like(self.K); self.ld = np.empty(len(self.K))
        for g, K in enumerate(self.K):
            L = np.linalg.cholesky(K)
            self.LKi[g] = solve_triangular(L, np.eye(k), lower=True, check_finite=False); self.ld[g] = np.log(np.diag(L)).sum()


def ep(a, n, K, eta, it=60, damp=.9, tol=1e-3):
    """Parallel damped EP for a_k ~ Binomial(n_k, expit(eta_k)), eta ~ N(0, K), started at the Laplace fit."""
    G, k = eta.shape; p = expit(eta); T = np.maximum(n * p * (1 - p), 1e-6); nu = T * eta + a - n * p
    mu = np.full_like(eta, np.inf); S = np.empty_like(K); conv = np.zeros(G, bool); act = np.arange(G); I = np.eye(k)
    for _ in range(it):
        d = np.empty((len(act), k)); old = mu[act].copy()
        for j, g in enumerate(act):
            s = np.sqrt(T[g]); L = np.linalg.cholesky(I + s[:, None] * K[g] * s)
            V = solve_triangular(L, s[:, None] * K[g], lower=True, check_finite=False); S[g] = K[g] - V.T @ V; mu[g] = S[g] @ nu[g]; d[j] = np.diag(S[g])
        done = np.abs(mu[act] - old).max(1) < tol; conv[act[done]] = True; act, d = act[~done], d[~done]
        if not len(act):
            break
        vc = 1 / np.maximum(1 / d - T[act], 1e-8); mc = vc * (mu[act] / d - nu[act]); mh, vh, _l = tilted(a, n, mc, vc)
        T[act] = (1 - damp) * T[act] + damp * np.maximum(1 / vh - 1 / vc, 1e-8); nu[act] = (1 - damp) * nu[act] + damp * (mh / vh - mc / vc)
    return mu, S, conv


def isamp(a, n, geo, g, mu, C, M, rng):
    z = rng.standard_normal((M // 2, len(a))); z = np.r_[z, -z]; e = mu + z @ C.T; u = e @ geo.LKi[g].T
    return e @ a - np.logaddexp(0, e) @ n - .5 * (u ** 2).sum(1) + .5 * (z ** 2).sum(1) + np.log(np.diag(C)).sum() - geo.ld[g]


def table(a, n, geo, rng, exact=False):
    """Likelihood table of one image.

    a, n : type-A counts and pair-cell counts of the squares; geo : ``Geo`` of the square centres.
    Returns (out, gap, ep_converged): out is (28, 4) with log marginal likelihood, ESS, Pareto k and method
    (0 importance sampling, 1 SMC, 2 SMC with 4,000 particles, 3 not refined); gap is the largest difference
    between two SMC runs.

    Two rules (exact=True switches both off): FLAT, an ESS of at least 99% of the draws is accepted whatever
    k is; FAR, a grid point more than 15 log units below the best one of the image is not refined."""
    a = np.asarray(a, float); n = np.asarray(n, float)
    eta = lf.laplace(a, n, geo.K)[1]; mu, S, conv = ep(a, n, geo.K, eta); G = len(geo.K)
    out = np.zeros((G, 4)); gap = 0.; LW = []; CH = []; I = 1e-9 * np.eye(len(a))
    for g in range(G):
        CH.append(np.linalg.cholesky(S[g] + I)); LW.append(isamp(a, n, geo, g, mu[g], CH[g], M0, rng)); out[g, :2] = summ(LW[g])
    for g in np.argsort(-out[:, 0]):
        lw = LW[g]; z, e = out[g, :2]; best = out[:, 0].max(); flat = e >= FLAT * len(lw) and not exact
        k = 0. if flat else pareto_k(lw); meth = 0

        def ok():
            return flat or (e >= NEED and k < KMAX)

        if not ok() and z < best - FAR and not exact:
            out[g] = z, e, k, 3
            continue
        while not ok() and len(lw) < MMAX:
            lw = np.r_[lw, isamp(a, n, geo, g, mu[g], CH[g], len(lw), rng)]; z, e = summ(lw); k = pareto_k(lw)
        if not ok():
            r = [smc(a, n, geo.K[g], mu[g], S[g], 1000, rng)[0] for _ in range(2)]; meth = 1
            if abs(r[0] - r[1]) > .3:
                r = [smc(a, n, geo.K[g], mu[g], S[g], 4000, rng)[0] for _ in range(2)]; meth = 2
            z = np.mean(r); gap = max(gap, abs(r[0] - r[1]))
        out[g] = z, e, k, meth
    return out, gap, bool(conv.all())


def h_table(xys, rng, draws=100):
    """Label-free mean of O at the 28 grid points, averaged over the square layouts xys of all images.

    The model uses it to express the organization differences on the scale of O (effective number of regions)."""
    z = np.zeros(len(lf.GRID))
    for xy in xys:
        xy = np.asarray(xy, float); D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        for p in lf.PHIS:
            f = rng.standard_normal((draws, len(xy))) @ np.linalg.cholesky(lf.matern32(D, p) + 1e-8 * np.eye(len(xy))).T
            for g in np.flatnonzero((lf.GRID[:, 1] == p) & (lf.GRID[:, 0] > 0)):
                z[g] += lf.standardized_beta(lf.GRID[g, 0] * f).mean()
    z /= len(xys); z[0] = 1.
    return z
