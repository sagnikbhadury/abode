"""Spatial label-field model for one cell-type pair (prototype, 2026-12-16).

Quadrat k of an image holds n_k pair cells, a_k of type A:
    a_k ~ Binomial(n_k, expit(eta_k)),  eta = mu + sigma * f,  f ~ GP(0, Matern-3/2(range phi)),
    mu ~ N(0, TAU^2).
For each (sigma, phi) on a grid the latent eta is integrated out by the Laplace approximation
(Rasmussen & Williams 2006, Algorithm 3.1, binomial likelihood). The prior over the grid is
estimated by EM from all images pooled, WITHOUT using the group label.

Organization of an image = composition-standardized beta diversity of its field: the intercept is
moved so that the mean of expit(c + eta_k) over quadrats is 1/2, and O = 2 / exp(mean_k H(p_k)),
1 <= O <= 2. Multiplying one type's intensity by a constant shifts eta by a constant, so O is
unchanged, including when a type is absent from a region (|eta| -> infinity).
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit, xlogy

TAU = 2.0
SIGMAS = np.array([0., .15, .3, .5, .75, 1., 1.5, 2.2, 3.2, 4.5])
PHIS = np.array([100., 250., 600.])
GRID = np.array([(0., PHIS[0])] + [(s, p) for s in SIGMAS[1:] for p in PHIS])


def matern32(D, phi):
    r = np.sqrt(3.) * D / phi
    return (1 + r) * np.exp(-r)


def quadrats(x, y, is_a, size=100.):
    q = np.column_stack([np.floor(np.asarray(x) / size), np.floor(np.asarray(y) / size)])
    u, c = np.unique(q, axis=0, return_inverse=True); c = c.ravel()
    return (u + .5) * size, np.bincount(c, weights=np.asarray(is_a, float)), np.bincount(c).astype(float)


def loglik(a, n, eta):
    return (a * eta - n * np.logaddexp(0, eta)).sum(-1)


def laplace(a, n, K, tol=1e-8, maxit=100):
    """Batched Laplace fit for covariances K (G,k,k). Returns log marginal, mode, posterior covariance."""
    G, k, _ = K.shape
    eta = np.zeros((G, k)); alpha = np.zeros((G, k)); I = np.eye(k)
    obj = loglik(a, n, eta)
    for _ in range(maxit):
        p = expit(eta); W = n * p * (1 - p); s = np.sqrt(W)
        B = I + s[:, :, None] * K * s[:, None, :]
        b = W * eta + a - n * p
        Kb = np.einsum("gij,gj->gi", K, b)
        al_new = b - s * np.linalg.solve(B, (s * Kb)[..., None])[..., 0]
        step = np.ones(G); d_al = al_new - alpha
        for _h in range(30):                                   # step halving keeps the objective increasing
            al = alpha + step[:, None] * d_al; et = np.einsum("gij,gj->gi", K, al)
            ob = loglik(a, n, et) - .5 * (al * et).sum(1)
            bad = ob < obj - 1e-10
            if not bad.any(): break
            step[bad] *= .5
        done = np.max(np.abs(ob - obj)) < tol
        alpha, eta, obj = al, et, ob
        if done: break
    else:
        raise RuntimeError("Laplace mode search did not converge")
    p = expit(eta); s = np.sqrt(n * p * (1 - p))
    L = np.linalg.cholesky(I + s[:, :, None] * K * s[:, None, :])
    lml = obj - np.log(np.einsum("gii->gi", L)).sum(1)
    V = np.linalg.solve(L, s[:, :, None] * K)
    return lml, eta, K - np.einsum("gji,gjl->gil", V, V)


def standardized_beta(eta):
    """O for fields eta (..., k), equal quadrat weights."""
    lo = -eta.max(-1) - 1.; hi = -eta.min(-1) + 1.
    for _ in range(50):
        c = (lo + hi) / 2; up = expit(eta + c[..., None]).mean(-1) < .5
        lo = np.where(up, c, lo); hi = np.where(up, hi, c)
    p = expit(eta + ((lo + hi) / 2)[..., None])
    return 2 / np.exp(-(xlogy(p, p) + xlogy(1 - p, 1 - p)).mean(-1))


def covariances(xy, grid=GRID):
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    return np.stack([s * s * matern32(D, ph) for s, ph in grid]) + TAU ** 2 + 1e-6 * np.eye(len(xy))


def fit_image(xy, a, n, rng, draws=30):
    """log marginal likelihood and E[O | data, grid point] over the grid."""
    lml, eta, S = laplace(a, n, covariances(xy))
    C = np.linalg.cholesky(S + 1e-7 * np.eye(len(a)))
    e = eta[:, None] + np.einsum("gij,gdj->gdi", C, rng.standard_normal((len(GRID), draws, len(a))))
    O = standardized_beta(e).mean(1)
    O[GRID[:, 0] == 0] = 1.0
    return lml, O


def pooled_prior(L, it=2000, tol=1e-9):
    """EM for the grid prior (nonparametric maximum likelihood on a fixed grid); ignores group."""
    R = np.exp(L - L.max(1, keepdims=True)); w = np.full(L.shape[1], 1 / L.shape[1])
    for _ in range(it):
        q = R * w; q /= q.sum(1, keepdims=True); new = q.mean(0)
        if np.abs(new - w).max() < tol: break
        w = new
    q = R * w
    return w, q / q.sum(1, keepdims=True)
