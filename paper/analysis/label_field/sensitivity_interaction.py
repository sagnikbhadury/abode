"""What drives the group x abundance interaction, and does a smaller spatial range matter? (2026-12-16, after the main result was read.)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import numpy as np, pandas as pd, statsmodels.api as sm
import label_field as lf, run_chosen_design as rd
T = pd.read_csv(rd.OUT / "PRIVATE_panc_image_organization.csv"); x = T.pathology.to_numpy(float); xc = x - x.mean(); cl = pd.factorize(T.patient)[0]
m1 = (T.log_pair_cells - T.log_pair_cells.mean()).to_numpy(); m2 = (T.log_count_ratio - T.log_count_ratio.mean()).to_numpy(); q = m2 ** 2 - np.mean(m2 ** 2); o = np.ones(len(x))
def show(nm, y, D, names, joint=None):
    r = sm.OLS(y, np.column_stack(D)).fit(cov_type="cluster", cov_kwds={"groups": cl}, use_t=True); ci = r.conf_int()
    print(nm, "|", "; ".join(f"{n} {r.params[i]:.4f} ({ci[i][0]:.4f},{ci[i][1]:.4f}) p={r.pvalues[i]:.4f}" for i, n in enumerate(names) if n != "1"))
    if joint: R = np.eye(len(names))[joint]; print("    joint", [names[j] for j in joint], float(r.f_test(R).pvalue))
for lab, c in (("100", "Y_100"), ("shifted", "Y_100 shifted"), ("50", "Y_50"), ("150", "Y_150")):
    y = T[c].to_numpy(); print("==", lab)
    show("full", y, [o, x, m1, m2, q, xc * m1, xc * m2], ["1", "X", "M1", "M2", "M2sq", "XM1", "XM2"], [5, 6]); show("no quadratic", y, [o, x, m1, m2, xc * m1, xc * m2], ["1", "X", "M1", "M2", "XM1", "XM2"], [4, 5])
    show("ratio only", y, [o, x, m1, m2, xc * m2], ["1", "X", "M1", "M2", "XM2"])
b = []; rng = np.random.default_rng(3); idx = [np.flatnonzero(cl == k) for k in range(cl.max() + 1)]; y = T.Y_100.to_numpy()
for _ in range(999):
    i = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]); D = np.column_stack([o, x, m1, m2, q, xc * m1, xc * m2])[i]; g = np.linalg.lstsq(D, y[i], rcond=None)[0]; b.append([g[6], g[3] - x.mean() * g[6], g[3] + (1 - x.mean()) * g[6], g[5]])
print("bootstrap intervals: XM2, slope IPMN, slope PDAC, XM1", np.quantile(b, [.025, .975], axis=0).round(4).T.tolist())
# leverage: drop the images with the most extreme ratio
k = np.argsort(-np.abs(m2))[:3]; s = np.setdiff1d(np.arange(len(x)), k); r = sm.OLS(y[s], np.column_stack([o, x, m1, m2, q, xc * m1, xc * m2])[s]).fit(cov_type="cluster", cov_kwds={"groups": cl[s]}, use_t=True)
print("without the 3 most extreme ratios: joint p", float(r.f_test(np.eye(7)[5:]).pvalue), "XM2", r.params[6], r.pvalues[6])
# smaller range added to the grid
lf.PHIS = np.array([50., 100., 250., 600.]); lf.GRID = np.array([(0., 50.)] + [(a, p) for a in lf.SIGMAS[1:] for p in lf.PHIS])
t = T; c = pd.read_csv(rd.ROOT / "data" / rd.FILES["panc"], usecols=["patient", "img", "X", "Y", "type"]); g = {k: d[d.type.isin([t.cell_a[0], t.cell_b[0]])] for k, d in c.groupby(["patient", "img"])}; G = lf.GRID
cov = lambda xy: np.stack([s * s * lf.matern32(np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)), ph) for s, ph in G]) + lf.TAU ** 2 + 1e-6 * np.eye(len(xy)); lf.covariances = cov
for sh in (0., 50.):
    L, E = zip(*[lf.fit_image(*lf.quadrats(d.X + sh, d.Y + sh, (d.type == t.cell_a[0]).to_numpy()), np.random.default_rng([11, i]), draws=50) for i, d in enumerate(g[(p, im)] for p, im in zip(t.patient, t.img))])
    w, qq = lf.pooled_prior(np.array(L)); r, _ = rd.analyse(t.assign(Y=(qq * np.array(E)).sum(1)), "linear", 999); print("range 50 added, shift", sh, {k: round(float(r[k]), 4) for k in ("mean0", "mean1", "total", "total_p", "organization", "organization_lo", "organization_hi", "organization_p", "interaction_p")}, "weight at 50:", round(w[G[:, 1] == 50].sum(), 3), flush=True)
