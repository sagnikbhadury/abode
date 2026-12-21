"""Sensitivity of the pancreatic CD4-CD8 result under the selected design (field:linear). PRIVATE inputs. 2026-12-16.
The 75 primary images are kept in every run, so only the analysis choice changes. Runs: quadrat side 50-150, half-quadrat shift,
one image per patient (largest), images with >= 20 of each type, mediators entered with splines-free extras (cell density), and
the slope of organization on the CD4:CD8 ratio within each lesion."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import numpy as np, pandas as pd, statsmodels.api as sm
import label_field as lf, run_chosen_design as rd
t = pd.read_csv(rd.RO / "panc_primary_pair_table.csv"); c = pd.read_csv(rd.ROOT / "data" / rd.FILES["panc"], usecols=["patient", "img", "X", "Y", "type"])
g = {k: d[d.type.isin([t.cell_a[0], t.cell_b[0]])] for k, d in c.groupby(["patient", "img"])}; rows = []; Ys = {}


def O(size=100., shift=0.):
    L, E = [], []
    for i, (p, im) in enumerate(zip(t.patient, t.img)):
        d = g[(p, im)]; l, e = lf.fit_image(*lf.quadrats(d.X + shift, d.Y + shift, (d.type == t.cell_a[0]).to_numpy(), size=size), np.random.default_rng([11, i]), draws=50); L.append(l); E.append(e)
    w, q = lf.pooled_prior(np.array(L)); return (q * np.array(E)).sum(1), w


def add(name, d): r, _ = rd.analyse(d, "linear", 999); rows.append(dict(run=name, **r)); print(name, {k: round(float(r[k]), 4) for k in ("n_images", "total", "total_lo", "total_hi", "total_p", "organization", "organization_lo", "organization_hi", "organization_p", "interaction_p", "slope_ratio_0", "slope_ratio_1")}, flush=True)


for nm, s, h in (("100", 100, 0), ("50", 50, 0), ("75", 75, 0), ("125", 125, 0), ("150", 150, 0), ("100 shifted", 100, 50)):
    y, w = O(s, h); Ys[nm] = y; add(nm, t.assign(Y=y))
    if nm == "100": pd.DataFrame(lf.GRID, columns=["sigma", "phi"]).assign(weight=w).to_csv(rd.OUT / "panc_prior_weights.csv", index=False)
T = t.assign(Y=Ys["100"]); add("one image per patient", T.sort_values("log_pair_cells").groupby("patient").tail(1))
n = np.exp(T.log_pair_cells) - 1; rr = np.exp(T.log_count_ratio); lo = np.minimum(n * rr / (1 + rr), n / (1 + rr)); add("at least 20 of each type", T[lo >= 19.5]); add("at least 50 of each type", T[lo >= 49.5])
pd.DataFrame(rows).to_csv(rd.OUT / "panc_sensitivity_field_linear.csv", index=False); T.assign(**{f"Y_{k}": v for k, v in Ys.items()}).to_csv(rd.OUT / "PRIVATE_panc_image_organization.csv", index=False)
# slopes by lesion with intervals (interaction model without the quadratic term is reported too)
x = T.pathology.to_numpy(float); m1 = T.log_pair_cells - T.log_pair_cells.mean(); m2 = T.log_count_ratio - T.log_count_ratio.mean(); cl = pd.factorize(T.patient)[0]
for nm, f in (("by lesion, adjusted for total", lambda: np.column_stack([1 - x, x, m1, (1 - x) * m2, x * m2])),):
    r = sm.OLS(T.Y.to_numpy(), f()).fit(cov_type="cluster", cov_kwds={"groups": cl}, use_t=True); ci = r.conf_int(); k = r.t_test([0, 0, 0, -1, 1])
    for j, l in ((3, "IPMN"), (4, "PDAC")): print(nm, l, np.round([r.params[j], *ci[j], r.pvalues[j]], 4))
    print("difference", np.round([k.effect[0], *k.conf_int()[0], float(k.pvalue)], 5))
print("group sd/means", T.groupby("pathology").Y.agg(["mean", "std", "median"]).round(3)); print("leave-one-patient-out organization:", end=" ")
b = [rd.sm.OLS(d.Y, rd.design(d.pathology.to_numpy(float), d.log_pair_cells.to_numpy(), d.log_count_ratio.to_numpy(), "linear")).fit().params.iloc[1] for p in T.patient.unique() for d in [T[T.patient != p]]]; print(round(min(b), 4), round(max(b), 4))
