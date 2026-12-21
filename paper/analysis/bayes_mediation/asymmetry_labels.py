"""Simulated labels on the real tissue and their signed asymmetry at 30 pixels (ASYMMETRY_EXTENSION.md, check b). Usage: asymmetry_labels.py <workers> [cohorts, default panc,crc; hcc added 18 Dec -> truth_hcc.csv]
Writes one table per cohort x scenario: rep, img, na, nb, y; and truth_<cohort>.csv with the simulated true Delta_org."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "label_field"))
import cohort_design_study as cd, confirm_design_study as cf
OUT = Path("work/asym"); REPS = dict(random=500, smooth=500, exclusion=500, mediated=500, crossed=100, change=100, excl_change=100); _X = {}

def asym(xy, a, d=30.):
    A, B = xy[a], xy[~a]
    if len(A) == 0 or len(B) == 0: return np.nan
    return 100 * ((cKDTree(A).query(B)[0] <= d).mean() - (cKDTree(B).query(A)[0] <= d).mean())

def label(im, sc, x, z2, pe, rng):
    s = np.exp(pe)                                                  # label model of cohort_design_study.one
    if sc == "random": s = 0.
    if sc == "mediated": s *= np.exp(-.35 * z2)
    if sc == "crossed": s *= np.exp(.35 * z2 * (1 if x == 0 else -1))
    if sc == "change": s *= 1.2 if x == 0 else .8
    f = s * im["CH"] @ rng.standard_normal(len(im["CH"]))
    if sc == "exclusion" or (sc == "excl_change" and x == 0): f = np.where(im["CH"] @ rng.standard_normal(len(f)) > .674, -40., f)
    e = f[im["h"]]; lo, hi = -15., 60.
    for _ in range(50):
        c = (lo + hi) / 2
        if expit(c + e).sum() < im["na"]: lo = c
        else: hi = c
    return rng.random(im["n"]) < expit(c + e)

def one(job):
    name, sc, rep = job; x, cl, z2, ims = cd.cohort(name)
    if name not in _X: _X[name] = cf.rawxy(name)[1]
    XY = _X[name]; rng = np.random.default_rng([31727, list(cd.COH).index(name), cd.SC.index(sc), rep]); pe = rng.normal(0, .3, cl.max() + 1); rows = []; alt = []
    for i, im in enumerate(ims):
        a = label(im, sc, x[i], z2[i], pe[cl[i]], rng); y = asym(XY[i], a); rows.append((rep, i, int(cl[i]), int(x[i]), int(a.sum()), int((~a).sum()), y))
        if sc in ("crossed", "change", "excl_change"): alt.append(asym(XY[i], label(im, sc, 1 - x[i], z2[i], pe[cl[i]], rng)) - y)   # same image under the other group's law
    t = np.nan
    if alt: dlt = np.array(alt) * np.where(x == 0, 1, -1); t = .5 * (np.nanmean(dlt[x == 0]) + np.nanmean(dlt[x == 1]))
    return name, sc, rep, rows, t

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); T = []
    # the function must reproduce the stored observed asymmetry
    A = pd.read_csv(cd.ROOT.parent / "asymmetry project/revision_outputs/pancreatic_corrected_pair_table.csv"); A = A[(A.cell_a == "CD4 T cell") & (A.cell_b == "CD8 T cell")].set_index("img").asymmetry_signed
    f, a, b = cd.COH["panc"]; t = pd.read_csv(cd.ROOT / "revision_outputs/panc_primary_pair_table.csv"); t = t[(t.cell_a == a) & (t.cell_b == b)]; c = pd.read_csv(cd.ROOT / "data" / f, usecols=["patient", "img", "X", "Y", "type"])
    e = [asym(g[["X", "Y"]].to_numpy(float), (g.type == a).to_numpy()) - A[i] for i in t.img for g in [c[(c.img == i) & c.type.isin([a, b])]]]; print("max |difference| from stored asymmetry:", np.abs(e).max(), len(e)); assert np.abs(e).max() < 1e-6
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        CO = sys.argv[2].split(",") if len(sys.argv) > 2 else ["panc", "crc"]
        for co in CO:
            for sc, R in REPS.items():
                q = list(ex.map(one, [(co, sc, r) for r in range(R)], chunksize=5)); D = pd.DataFrame([r for z in q for r in z[3]], columns=["rep", "img", "patient", "x", "na", "nb", "y"]); D.to_csv(OUT / f"{co}_{sc}.csv", index=False)
                v = np.array([z[4] for z in q]); T.append(dict(cohort=co, scenario=sc, truth=0. if np.isnan(v).all() else v.mean(), se=0. if np.isnan(v).all() else v.std(ddof=1) / np.sqrt(len(v)), missing=int(D.y.isna().sum()))); print(T[-1], flush=True)
    pd.DataFrame(T).to_csv(OUT / ("truth.csv" if CO == ["panc", "crc"] else f"truth_{'_'.join(CO)}.csv"), index=False)
