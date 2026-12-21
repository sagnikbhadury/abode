"""Confirmation of the selected design on fresh simulated labels, with every competitor on the same tissue (2026-12-16).

Same cohorts, scenarios, label model and tests as cohort_design_study.py (selection stage, 200 replicates), but new random
seeds. FIXED BEFORE RUNNING:
  * 500 new replicates per scenario and cohort for raw, excess, field, matched and SPIAT; the first 100 of them also for
    squidpy (here) and spicyR and SpaceANOVA (run_r_competitors.R, which reads the label files written here).
  * The selected design, field:linear, is confirmed if its rejection is <= 0.08 in random, smooth, exclusion, mediated and
    crossed in both cohorts on the NEW replicates alone. Otherwise it is not confirmed and the paper says so.
  * Every per-image statistic is given the same three tests (total, linear, inter). Nothing is re-selected from this stage.
Grid for SPIAT: squares of about 100 units (12 x 12 pancreas, 17 x 17 colorectal).
Usage: confirm_design_study.py <reps> <workers>; label files go to work (local only: real positions)."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.special import expit
import cohort_design_study as cd, label_field as lf, competitors as cp
LAB = Path("work"); NTOOL = 100; K = {"panc": 12, "crc": 17}
OUTC = ["raw", "excess", "field", "matched", "sq30", "sq100", "spiat_prev", "spiat_moran", "spiat_mean"]; KEYS = ["total", "coef", "linear", "inter", "xm", "n"]


def rawxy(name):
    """coordinates in the row order used by cohort()"""
    f, A, B = cd.COH[name]; t = pd.read_csv(cd.ROOT / f"revision_outputs/{name}_primary_pair_table.csv"); t = t[(t.cell_a == A) & (t.cell_b == B)].reset_index(drop=True)
    c = pd.read_csv(cd.ROOT / "data" / f, usecols=["patient", "img", "X", "Y", "type"]); c = c[c.type.isin([A, B])]; g = {k: d for k, d in c.groupby(["patient", "img"])}
    return t, [g[(p, i)][["X", "Y"]].to_numpy(float) for p, i in zip(t.patient, t.img)]


_X = {}
def one(job):
    name, sc, rep = job; x, cl, z2, ims = cd.cohort(name)
    if name not in _X: _X[name] = rawxy(name)[1]
    XY = _X[name]; rng = np.random.default_rng([2027, list(cd.COH).index(name), cd.SC.index(sc), rep]); pe = rng.normal(0, .3, cl.max() + 1)
    L, E, N, NA, labs = [], [], [], [], []; Y = {k: [] for k in OUTC if k != "field"}
    for i, im in enumerate(ims):
        s = np.exp(pe[cl[i]])                                   # label model: identical to cohort_design_study.one
        if sc == "random": s = 0.
        if sc == "mediated": s *= np.exp(-.35 * z2[i])
        if sc == "crossed": s *= np.exp(.35 * z2[i] * (1 if x[i] == 0 else -1))
        if sc == "change": s *= 1.2 if x[i] == 0 else .8
        f = s * im["CH"] @ rng.standard_normal(len(im["CH"]))
        if sc == "exclusion" or (sc == "excl_change" and x[i] == 0): f = np.where(im["CH"] @ rng.standard_normal(len(f)) > .674, -40., f)
        e = f[im["h"]]; lo, hi = -15., 60.
        for _ in range(50):
            c = (lo + hi) / 2
            if expit(c + e).sum() < im["na"]: lo = c
            else: hi = c
        a = rng.random(im["n"]) < expit(c + e); q = im["q"]; labs.append(a); N.append(len(a)); NA.append(a.sum())
        l, o = lf.fit_image(im["xy"], np.bincount(q, weights=a), np.bincount(q).astype(float), rng, draws=20); L.append(l); E.append(o)
        Y["raw"].append(cp.raw_beta(a, q)); Y["excess"].append(cd.excess(a, q, rng)); Y["matched"].append(cd.matched(a, q, rng))
        z = cp.squidpy_z(XY[i], a, rep * 1000 + i) if rep < NTOOL and 0 < a.sum() < len(a) else (np.nan, np.nan); Y["sq30"].append(z[0]); Y["sq100"].append(z[1])
        for k, v in zip(OUTC[6:], cp.spiat_grid(XY[i], a, K[name])): Y[k].append(v)
    if rep < NTOOL: np.concatenate(labs).astype(np.uint8).tofile(LAB / f"{name}_{sc}_{rep:03d}.bin")
    N, NA = np.array(N, float), np.array(NA, float); m1, m2 = np.log1p(N), np.log((NA + .5) / (N - NA + .5))
    Y["field"] = (lf.pooled_prior(np.array(L))[1] * np.array(E)).sum(1); r = dict(cohort=name, scenario=sc, rep=rep)
    for k in OUTC:
        y = np.array(Y[k], float); y[~np.isfinite(y)] = np.nan; t = cd.tests(y, x, cl, m1, m2) if np.isfinite(y).sum() > 20 else {}
        r.update({f"{k}:{j}": t.get(j, np.nan) for j in KEYS})
    return r


if __name__ == "__main__":
    R, W = int(sys.argv[1]), int(sys.argv[2]); LAB.mkdir(exist_ok=True); ck = cd.OUT / f"confirm_design_{R}.csv"
    for nm in cd.COH:
        t, XY = rawxy(nm); x, cl, _, ims = cd.cohort(nm)
        pd.concat([pd.DataFrame(dict(img=i, patient=cl[i], group=int(x[i]), x=p[:, 0], y=p[:, 1])) for i, p in enumerate(XY)]).to_csv(LAB / f"{nm}_coords.csv", index=False)
    jobs = [(c, s, r) for r in range(R) for c in cd.COH for s in cd.SC]
    if ck.exists(): h = pd.read_csv(ck); h = set(zip(h.cohort, h.scenario, h.rep)); jobs = [j for j in jobs if j not in h]
    with ProcessPoolExecutor(W) as ex:
        for row in ex.map(one, jobs): pd.DataFrame([row]).to_csv(ck, mode="a", header=not ck.exists(), index=False)
    d = pd.read_csv(ck); assert len(d) == R * 14; pc = [c for c in d if c.split(":")[-1] in ("total", "linear", "inter", "xm")]
    s = d.groupby(["cohort", "scenario"], sort=False)[pc].agg(lambda p: (p.dropna() < .05).mean()); s.to_csv(cd.OUT / f"confirm_rates_{R}.csv"); print(s.T.round(3).to_string())
