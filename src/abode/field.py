"""Gaussian-process label field of one cell-type pair in one image.

Square k of an image holds n_k cells of the pair, a_k of them of type A:

    a_k ~ Binomial(n_k, expit(mu + sigma * f(s_k))),   f ~ GP(0, Matern-3/2 with range phi),   mu ~ N(0, TAU^2).

sigma is the regional separation of the image. It is evaluated on a fixed grid of
(sigma, phi) values (``GRID``, 28 points); ``abode.likelihood`` computes the log
marginal likelihood of the labels at every grid point.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, xlogy

TAU = 2.0
SIGMAS = np.array([0., .15, .3, .5, .75, 1., 1.5, 2.2, 3.2, 4.5])
PHIS = np.array([100., 250., 600.])
#: the 28 grid points: (0, 100) first, then every sigma > 0 with each range in PHIS
GRID = np.array([(0., PHIS[0])] + [(s, p) for s in SIGMAS[1:] for p in PHIS])


def grid_index(s: int, f: int) -> int:
    """Column of GRID for sigma level s (0..9) and range f (0..2)."""
    return 0 if s == 0 else 1 + 3 * (s - 1) + f


def matern32(D, phi):
    r = np.sqrt(3.) * D / phi
    return (1 + r) * np.exp(-r)


def quadrats(x, y, is_a, size=100.):
    """Square centres, type-A counts and pair-cell counts of the occupied squares of side ``size``.

    Squares are floor(x / size), floor(y / size); empty squares are dropped."""
    q = np.column_stack([np.floor(np.asarray(x, float) / size), np.floor(np.asarray(y, float) / size)])
    u, c = np.unique(q, axis=0, return_inverse=True)
    c = c.ravel()
    return (u + .5) * size, np.bincount(c, weights=np.asarray(is_a, float)), np.bincount(c).astype(float)


def loglik(a, n, eta):
    return (a * eta - n * np.logaddexp(0, eta)).sum(-1)


def laplace(a, n, K, tol=1e-8, maxit=100):
    """Batched Laplace fit for covariances K (G, k, k). Returns log marginal, mode, posterior covariance."""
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
        for _h in range(30):                       # step halving keeps the objective increasing
            al = alpha + step[:, None] * d_al; et = np.einsum("gij,gj->gi", K, al)
            ob = loglik(a, n, et) - .5 * (al * et).sum(1)
            bad = ob < obj - 1e-10
            if not bad.any():
                break
            step[bad] *= .5
        done = np.max(np.abs(ob - obj)) < tol
        alpha, eta, obj = al, et, ob
        if done:
            break
    else:
        raise RuntimeError("Laplace mode search did not converge")
    p = expit(eta); s = np.sqrt(n * p * (1 - p))
    L = np.linalg.cholesky(I + s[:, :, None] * K * s[:, None, :])
    lml = obj - np.log(np.einsum("gii->gi", L)).sum(1)
    V = np.linalg.solve(L, s[:, :, None] * K)
    return lml, eta, K - np.einsum("gji,gjl->gil", V, V)


def standardized_beta(eta):
    """Effective number of regions O (1 <= O <= 2) of fields eta (..., k), equal square weights.

    The intercept is moved so that the mean of expit(c + eta_k) is 1/2, so O does not depend on
    the balance of the two cell types."""
    lo = -eta.max(-1) - 1.; hi = -eta.min(-1) + 1.
    for _ in range(50):
        c = (lo + hi) / 2; up = expit(eta + c[..., None]).mean(-1) < .5
        lo = np.where(up, c, lo); hi = np.where(up, hi, c)
    p = expit(eta + ((lo + hi) / 2)[..., None])
    return 2 / np.exp(-(xlogy(p, p) + xlogy(1 - p, 1 - p)).mean(-1))


def covariances(xy, grid=GRID):
    """Prior covariance of eta at the square centres xy for every grid point, shape (G, k, k)."""
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    return np.stack([s * s * matern32(D, ph) for s, ph in grid]) + TAU ** 2 + 1e-6 * np.eye(len(xy))
