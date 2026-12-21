"""Corrected log p(a | sigma, phi): importance sampling with an expectation-propagation (EP) Gaussian as proposal.
ep(): parallel damped EP for a_k ~ Binomial(n_k, expit(eta_k)), eta ~ N(0, K), started at the Laplace fit; batched over grid points.
table(): log marginal likelihood, effective sample size and draws used per grid point; draws are increased until ess >= need."""
import numpy as np
from scipy.special import expit
X = np.linspace(-1, 1, 81)

def tilted(a, n, m, v, it=30):
    """mean and variance of N(eta; m, v) Binomial(a | n, eta): trapezoid rule on a sinh grid around the mode, +/- 9 prior SD,
    fine near the mode and wide enough for the flat side of a saturated logit."""
    e = m.copy()
    for _ in range(it):
        p = expit(e); g = a - n * p - (e - m) / v; h = n * p * (1 - p) + 1 / v; e = e + np.clip(g / h, -2, 2)
    p = expit(e); s = 1 / np.sqrt(n * p * (1 - p) + 1 / v); U = np.arcsinh(9 * np.sqrt(v) / s)[..., None]; u = U * X; t = e[..., None] + s[..., None] * np.sinh(u)
    l = a[:, None] * t - n[:, None] * np.logaddexp(0, t) - .5 * (t - m[..., None]) ** 2 / v[..., None] + np.log(np.cosh(u) * U)
    c = l.max(-1, keepdims=True); w = np.exp(l - c); z = w.sum(-1, keepdims=True); w /= z; mu = (w * t).sum(-1)
    return mu, (w * (t - mu[..., None]) ** 2).sum(-1), (c + np.log(z))[..., 0] + np.log(s * (X[1] - X[0])) - .5 * np.log(2 * np.pi * v)

def ep(a, n, K, eta, it=60, damp=.9, tol=1e-3):
    p = expit(eta); T = np.maximum(n * p * (1 - p), 1e-6); nu = T * eta + a - n * p; I = np.eye(len(a)); old = np.full_like(eta, np.inf)   # never stop at the Laplace start
    for _ in range(it):
        s = np.sqrt(T); L = np.linalg.cholesky(I + s[:, :, None] * K * s[:, None, :]); V = np.linalg.solve(L, s[:, :, None] * K); S = K - np.einsum("gji,gjl->gil", V, V)
        mu = np.einsum("gij,gj->gi", S, nu); d = np.einsum("gii->gi", S)
        done = np.abs(mu - old).max() < tol; old = mu; vc = 1 / np.maximum(1 / d - T, 1e-8); mc = vc * (mu / d - nu); mh, vh, lz = tilted(a, n, mc, vc)
        if done: break
        T = (1 - damp) * T + damp * np.maximum(1 / vh - 1 / vc, 1e-8); nu = (1 - damp) * nu + damp * (mh / vh - mc / vc)
    logz = (lz + .5 * np.log1p(T * vc) - .5 * (mc / vc + nu) ** 2 / (1 / vc + T) + .5 * mc ** 2 / vc).sum(1) - np.log(np.einsum("gii->gi", L)).sum(1) + .5 * (nu * mu).sum(1)
    return mu, S, logz, done

def smc(a, n, K, mu, S, M, rng, keep=.9, moves=5):
    """log marginal likelihood by sequential Monte Carlo from q = N(mu, S) to the posterior (weights tempered from 0 to 1);
    moves are autoregressive steps that leave q invariant, accepted with the tempered weight ratio."""
    k = len(a); C = np.linalg.cholesky(S + 1e-9 * np.eye(k)); LK = np.linalg.cholesky(K); c0 = np.log(np.diag(C)).sum() - np.log(np.diag(LK)).sum()
    def f(z):
        e = mu + z @ C.T; u = np.linalg.solve(LK, e.T); return (a * e - n * np.logaddexp(0, e)).sum(1) - .5 * (u ** 2).sum(0) + .5 * (z ** 2).sum(1) + c0
    z = rng.standard_normal((M, k)); lw = f(z); b = 0.; out = 0.; rho = .9; nt = 0
    while b < 1:
        lo, hi = 0., 1 - b
        for _ in range(30):
            d = (lo + hi) / 2; lo, hi = (d, hi) if summ(d * lw)[1] > keep * M else (lo, d)
        d = 1 - b if summ((1 - b) * lw)[1] > keep * M else max(lo, 1e-4); out += summ(d * lw)[0]; b = min(1., b + d); nt += 1
        w = np.exp(d * (lw - lw.max())); j = np.searchsorted(np.cumsum(w) / w.sum(), (rng.random() + np.arange(M)) / M).clip(max=M - 1); z, lw = z[j], lw[j]
        for _ in range(moves):
            zn = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal((M, k)); ln = f(zn); ok = np.log(rng.random(M)) < b * (ln - lw); z[ok], lw[ok] = zn[ok], ln[ok]
            r = ok.mean(); rho = np.clip(rho + (.05 if r < .25 else -.05 if r > .5 else 0) * (1 - rho) * 4, 0, .995)
    return out, nt

def isamp(a, n, K, mu, S, M, rng):
    """log weights of M antithetic draws from N(mu, S)."""
    k = len(a); z = rng.standard_normal((M // 2, k)); z = np.r_[z, -z]; C = np.linalg.cholesky(S + 1e-9 * np.eye(k)); LK = np.linalg.cholesky(K); e = mu + z @ C.T
    u = np.linalg.solve(LK, e.T)
    return (a * e - n * np.logaddexp(0, e)).sum(1) - .5 * (u ** 2).sum(0) + .5 * (z ** 2).sum(1) + np.log(np.diag(C)).sum() - np.log(np.diag(LK)).sum()

def summ(lw):
    w = np.exp(lw - lw.max()); return lw.max() + np.log(w.mean()), w.sum() ** 2 / (w ** 2).sum()

def table(a, n, K, eta, rng, need=100, M0=1000, Mmax=32000):
    mu, S = ep(a, n, K, eta)[:2]; out = np.zeros((len(K), 3))
    for g in range(len(K)):
        lw = isamp(a, n, K[g], mu[g], S[g], M0, rng); r = summ(lw)
        while r[1] < need and len(lw) < Mmax: lw = np.r_[lw, isamp(a, n, K[g], mu[g], S[g], len(lw), rng)]; r = summ(lw)
        out[g] = *r, len(lw)
    return out
