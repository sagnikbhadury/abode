"""Correctness checks for label_field.py; run before any scenario."""
import numpy as np
from scipy.special import expit, logsumexp
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern
import label_field as lf

rng = np.random.default_rng(1)
g = np.arange(6) * 100. + 50; xy = np.array([(u, v) for u in g for v in g])
D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
def field(s, ph, XYD=D): return s * np.linalg.cholesky(lf.matern32(XYD, ph) + 1e-9 * np.eye(len(XYD))) @ rng.standard_normal(len(XYD))

print("1. log marginal likelihood vs scikit-learn's independent Laplace GP classifier")
worst = 0
for s, ph in [(.5, 100.), (1.5, 250.), (3.2, 600.)]:
    n = rng.poisson(5, len(xy)) + 1.; a = rng.binomial(n.astype(int), expit(.4 + field(s, ph))).astype(float)
    Xr = np.repeat(xy, n.astype(int), 0); yr = np.concatenate([[1] * int(u) + [0] * int(m - u) for u, m in zip(a, n)])
    k = C(lf.TAU ** 2, "fixed") + C(s * s, "fixed") * Matern(ph, "fixed", nu=1.5)
    ref = GaussianProcessClassifier(k, optimizer=None, max_iter_predict=200).fit(Xr, yr).log_marginal_likelihood_value_
    K = (s * s * lf.matern32(D, ph) + lf.TAU ** 2 + 1e-9 * np.eye(len(xy)))[None]
    mine = lf.laplace(a, n, K)[0][0]; worst = max(worst, abs(mine - ref)); print(f"   sigma {s} phi {ph}: mine {mine:.5f} sklearn {ref:.5f}")
assert worst < 1e-3

print("2. Laplace vs importance sampling (accuracy of the approximation itself)")
for s, ph in [(.5, 250.), (1.5, 250.), (3.2, 250.)]:
    n = rng.poisson(6, len(xy)) + 1.; a = rng.binomial(n.astype(int), expit(field(s, ph))).astype(float)
    K = s * s * lf.matern32(D, ph) + lf.TAU ** 2 + 1e-6 * np.eye(len(xy))
    l, m, S = lf.laplace(a, n, K[None]); Ls = np.linalg.cholesky(S[0] * 1.2); z = rng.standard_normal((200000, len(a))); e = m[0] + z @ Ls.T
    Lk = np.linalg.cholesky(K); r = np.linalg.solve(Lk, e.T)
    lw = lf.loglik(a, n, e) - .5 * (r ** 2).sum(0) - np.log(np.diag(Lk)).sum() + .5 * (z ** 2).sum(1) + np.log(np.diag(Ls)).sum()
    w = np.exp(lw - lw.max()); O = lf.standardized_beta(e[:20000]); w2 = w[:20000]
    d = m[0] + rng.standard_normal((20000, len(a))) @ np.linalg.cholesky(S[0]).T
    print(f"   sigma {s}: log-evidence Laplace {l[0]:.3f}, IS {logsumexp(lw) - np.log(len(lw)):.3f} (ESS {w.sum()**2/(w**2).sum():.0f});"
          f"  E[O] Laplace {lf.standardized_beta(d).mean():.4f}, IS {(w2 @ O) / w2.sum():.4f}")

print("3. O: shift invariance, bounds, limiting cases")
e = field(1.5, 250.); assert abs(lf.standardized_beta(e) - lf.standardized_beta(e + 1.7)) < 1e-9
h = np.where(xy[:, 0] < 300, 0., 40.); print("   half-absent field:", [round(float(lf.standardized_beta(h + c)), 6) for c in (0, -np.log(2))])
assert abs(lf.standardized_beta(h) - lf.standardized_beta(h - np.log(2))) < 1e-9
assert abs(lf.standardized_beta(np.zeros(36)) - 1) < 1e-9 and abs(lf.standardized_beta(np.where(xy[:, 0] < 300, -40., 40.)) - 2) < 1e-6

print("4. Recovery of image-level O from model-generated data (pooled prior)")
L, E, T = [], [], []
g = np.arange(10) * 100. + 50; XY = np.array([(u, v) for u in g for v in g]); DD = np.sqrt(((XY[:, None] - XY[None]) ** 2).sum(-1))
for i in range(80):
    s = rng.choice([0., .5, 1., 1.5]); f = field(s, 250., DD) if s else np.zeros(100)
    n = rng.poisson(6, 100); k = n > 0; a = rng.binomial(n, expit(rng.normal(0, .7) + f)).astype(float)
    l, o = lf.fit_image(XY[k], a[k], n[k].astype(float), rng); L.append(l); E.append(o); T.append(lf.standardized_beta(f[k]))
w, q = lf.pooled_prior(np.array(L)); est = (q * np.array(E)).sum(1); T = np.array(T)
print(f"   corr {np.corrcoef(est, T)[0,1]:.3f}, mean error {np.mean(est - T):+.4f}, RMSE {np.sqrt(np.mean((est-T)**2)):.4f}, SD of truth {T.std():.4f}")
print("CHECKS DONE")
