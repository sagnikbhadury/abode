"""Scenario study for the label-field organization measure.
Rule fixed before running: rejection <= 0.08 over 200 replicates in every no-change scenario, >= 0.80 under change.
Usage: python run_scenarios.py <replicates> <workers>"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
import label_field as lf
from diversity_decomp.core import build_pair_table, _cluster_fit
OUT = ROOT / "revision_outputs" / "label_field"

NO_CHANGE = ["null", "abundance", "shared_partial", "shared_half", "gp_shared"]
CHANGE = ["partial_organization", "half_organization", "gp_organization"]
g10 = np.arange(40) * 25. + 12.5; FINE = np.array([(u, v) for u in g10 for v in g10])
DF = np.sqrt(((FINE[:, None] - FINE[None]) ** 2).sum(-1)); CF = None

def image(sc, x, rng):
    """cells of one image. gp_*: labels from the model; otherwise B confined/tilted to the left half."""
    global CF
    nb = rng.poisson(600 if x and sc in ("abundance", "shared_partial", "shared_half", "gp_shared") else 300); na = rng.poisson(300)
    ax, ay = rng.uniform(0, 1000, (2, na))
    if sc.startswith("gp"):
        if CF is None: CF = np.linalg.cholesky(lf.matern32(DF, 250.) + 1e-8 * np.eye(len(FINE)))
        s = .5 if (sc == "gp_organization" and not x) else 1.
        # B intensity proportional to exp(-s f): log odds of A vs B = const + s f, same law in both groups for gp_shared
        w = np.exp(-s * CF @ rng.standard_normal(len(FINE))); c = rng.choice(len(FINE), nb, p=w / w.sum())
        bx, by = (FINE[c] + rng.uniform(-12.5, 12.5, (nb, 2))).T
    else:
        left = {"shared_partial": .75, "shared_half": 1.}.get(sc, .5)
        if x: left = {"partial_organization": .75, "half_organization": 1.}.get(sc, left)
        bx = np.where(rng.random(nb) < left, 0, 500) + rng.uniform(0, 500, nb); by = rng.uniform(0, 1000, nb)
    return np.r_[ax, bx], np.r_[ay, by], np.r_[np.ones(na, bool), np.zeros(nb, bool)]

def one(job):
    sc, rep = job; rng = np.random.default_rng([20261216, (NO_CHANGE + CHANGE).index(sc), rep])
    L, E, X, cells = [], [], [], []
    for x in (0, 1):
        for i in range(30):
            cx, cy, a = image(sc, x, rng); l, o = lf.fit_image(*lf.quadrats(cx, cy, a), rng); L.append(l); E.append(o); X.append(x)
            cells.append(pd.DataFrame({"pathology": x, "patient": f"{x}_{i}", "img": f"{x}_{i}", "X": cx, "Y": cy, "type": np.where(a, "A", "B")}))
    w, q = lf.pooled_prior(np.array(L)); O = (q * np.array(E)).sum(1); X = np.array(X, float)
    t = build_pair_table(pd.concat(cells), "A", "B", n_label_permutations=99, permutation_seed=rep)
    r = dict(scenario=sc, rep=rep, mean_O0=O[X == 0].mean(), mean_O1=O[X == 1].mean())
    for nm, y, xx in (("field", O, X), ("excess", t.hill_beta_excess.to_numpy(), t.pathology.to_numpy(float))):
        if y.std() < 1e-10: r[nm + "_coef"], r[nm + "_p"] = 0., 1.; continue
        f = _cluster_fit(y, xx[:, None], np.arange(len(y))); r[nm + "_coef"], r[nm + "_p"] = f.params[1], f.pvalues[1]
    return r

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); R = int(sys.argv[1])
    with ProcessPoolExecutor(int(sys.argv[2])) as ex: d = pd.DataFrame(list(ex.map(one, [(s, r) for r in range(R) for s in NO_CHANGE + CHANGE])))
    d.to_csv(OUT / f"scenarios_{R}.csv", index=False)
    s = d.groupby("scenario", sort=False).agg(n=("rep", "size"), field_reject=("field_p", lambda p: (p < .05).mean()), excess_reject=("excess_p", lambda p: (p < .05).mean()),
        O0=("mean_O0", "mean"), O1=("mean_O1", "mean"), field_coef=("field_coef", "mean"), excess_coef=("excess_coef", "mean"))
    s["target"] = ["<=0.08" if k in NO_CHANGE else ">=0.80" for k in s.index]
    s.to_csv(OUT / f"summary_{R}.csv"); print(s.round(4).to_string())
