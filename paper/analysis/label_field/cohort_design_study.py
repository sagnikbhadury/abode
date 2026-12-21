"""Which analysis design answers the clinical question in THESE cohorts? (plasmode study, 2026-12-16)

Real images, cell positions, patients, pathology groups and per-image counts are kept; only A/B labels are simulated:
P(A at s) = expit(c_i + field_i(s)), with c_i solved so the expected A count equals the observed one. The real group
differences in cell number and balance are therefore present in every scenario.

Scenarios (log sigma_i includes a patient effect N(0, 0.3^2); range 250 coordinate units)
  random      no organization in either group                         organization change: none
  smooth      same smooth field law in both groups                    none
  exclusion   smooth + type A absent from ~25% of the area, both      none
  mediated    log sigma falls with the count ratio, same in both      none at fixed abundance
  crossed     slope of log sigma on count ratio has opposite sign     none at the average abundance; interaction present
  change      sigma 1.2 (group 0) vs 0.8 (group 1)                    yes
  excl_change exclusion in group 0 only                               yes
Outcomes: excess beta (current), label-field O, matched-count excess beta (M cells of each type, repeated subsampling).
Organization tests (patient-clustered, t with clusters-1 df): total; linear-adjusted c'; interaction model
Y ~ X + M1 + M2 + M2^2 + X:M1 + X:M2 (X effect at average abundance) and its joint interaction test.

RULE FIXED BEFORE RUNNING. A design (outcome x test) is valid if it rejects <= 0.08 in random, smooth, exclusion and, for
adjusted tests, mediated and crossed, in BOTH cohorts. Among valid designs the best has the highest mean rejection over change and excl_change.
If none is valid, that is the result. Usage: cohort_design_study.py <reps> <workers>"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.special import expit
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(ROOT)]
import label_field as lf
from diversity_decomp.core import hill_partition
OUT = ROOT / "revision_outputs" / "label_field"
SC = ["random", "smooth", "exclusion", "mediated", "crossed", "change", "excl_change"]
NONE_ = ["random", "smooth", "exclusion"]; M = 20; NSUB = 20
COH = {"panc": ("IPMN1_PDAC2_data_cleaned.csv", "CD4 T cell", "CD8 T cell"), "crc": ("CRC_data_cleaned_corrected.csv", "B cells", "CD163+ macros"),
       "hcc": ("HCC_CD4_CD8_reindexed.csv", "CD4 T cell", "CD8 T cell")}   # hcc added 18 Dec 2026 (FORMULATION.md N9)
SQ = {"hcc": 200.}                                                         # square side in units; 100 unless listed (N9)
_C = {}

def cohort(name):
    if name in _C: return _C[name]
    f, A, B = COH[name]; S = SQ.get(name, 100.)
    t = pd.read_csv(ROOT / f"revision_outputs/{name}_primary_pair_table.csv"); t = t[(t.cell_a == A) & (t.cell_b == B)].reset_index(drop=True)
    c = pd.read_csv(ROOT / "data" / f, usecols=["patient", "img", "X", "Y", "type"]); c = c[c.type.isin([A, B])]
    g = {k: d for k, d in c.groupby(["patient", "img"])}; ims = []
    for p, i in zip(t.patient, t.img):
        d = g[(p, i)]; xy = d[["X", "Y"]].to_numpy(float); u, q = np.unique(np.floor(xy / S), axis=0, return_inverse=True); q = q.ravel()
        # field simulated on a lattice of half the analysis quadrat (50 units when S = 100)
        v, h = np.unique(np.floor(xy / (S / 2)), axis=0, return_inverse=True); v = (v + .5) * (S / 2); D = np.sqrt(((v[:, None] - v[None]) ** 2).sum(-1))
        ims.append(dict(xy=(u + .5) * S, q=q, h=h.ravel(), n=len(d), na=int((d.type == A).sum()), CH=np.linalg.cholesky(lf.matern32(D, 250.) + 1e-8 * np.eye(len(v)))))
    z = lambda s: ((s - s.mean()) / s.std(ddof=1)).to_numpy()
    _C[name] = (t.pathology.to_numpy(float), pd.factorize(t.patient)[0], z(t.log_count_ratio), ims); return _C[name]

def excess(a_lab, q, rng, P=99, minq=3):
    """excess beta; for P permutations the labels are shuffled over the retained cells (as in core.py)"""
    n = np.bincount(q); keep = n >= minq
    if keep.sum() < 2: return np.nan
    s = keep[q]; qq = (np.cumsum(keep) - 1)[q[s]]; lab = a_lab[s].astype(float); k = keep.sum(); nn = n[keep].astype(float)
    if lab.sum() in (0, len(lab)): return 0.
    L = np.vstack([lab, rng.permuted(np.tile(lab, (P, 1)), axis=1)])
    cnt = np.bincount((np.arange(P + 1)[:, None] * k + qq).ravel(), weights=L.ravel(), minlength=(P + 1) * k).reshape(P + 1, k)
    p = cnt / nn; ent = lambda p: -(lf.xlogy(p, p) + lf.xlogy(1 - p, 1 - p)); pg = lab.mean()
    b = np.exp(ent(pg) - (ent(p) * nn).sum(1) / nn.sum()); return b[0] - b[1:].mean()

def matched(a, q, rng):
    A, B = np.flatnonzero(a), np.flatnonzero(~a)
    if min(len(A), len(B)) < M: return np.nan
    o = []
    for _ in range(NSUB):
        s = np.r_[rng.choice(A, M, False), rng.choice(B, M, False)]; _, qq = np.unique(q[s], return_inverse=True); o.append(excess(a[s], qq, rng, 29, 2))
    return np.nanmean(o)

def tests(y, x, cl, m1, m2):
    ok = np.isfinite(y); y, x, cl, m1, m2 = y[ok], x[ok], cl[ok], m1[ok], m2[ok]; m1, m2 = m1 - m1.mean(), m2 - m2.mean(); r = {}
    one = np.ones(len(y))
    if np.std(y) < 1e-10: return dict(total=1., coef=0., linear=1., inter=1., xm=1., n=len(y))  # same key order as below: rows are appended to the CSV by position
    f = lambda D: sm.OLS(y, np.column_stack(D)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(cl)[0]}, use_t=True)
    g = f([one, x]); r["total"], r["coef"] = g.pvalues[1], g.params[1]; r["linear"] = f([one, x, m1, m2]).pvalues[1]
    xc = x - x.mean(); w = f([one, x, m1, m2, m2 ** 2 - np.mean(m2 ** 2), xc * m1, xc * m2]); r["inter"] = w.pvalues[1]
    r["xm"] = float(w.f_test(np.eye(7)[5:]).pvalue); r["n"] = len(y); return r

def one(job):
    name, sc, rep = job; x, cl, z2, ims = cohort(name); rng = np.random.default_rng([77, list(COH).index(name), SC.index(sc), rep])
    pe = rng.normal(0, .3, cl.max() + 1); L, E, ex, ma, N, NA = [], [], [], [], [], []
    for i, im in enumerate(ims):
        s = np.exp(pe[cl[i]])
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
        a = rng.random(im["n"]) < expit(c + e); q = im["q"]; n = np.bincount(q).astype(float)
        l, o = lf.fit_image(im["xy"], np.bincount(q, weights=a), n, rng, draws=20); L.append(l); E.append(o)
        ex.append(excess(a, q, rng)); ma.append(matched(a, q, rng)); N.append(len(a)); NA.append(a.sum())
    N, NA = np.array(N, float), np.array(NA, float); m1, m2 = np.log1p(N), np.log((NA + .5) / (N - NA + .5))
    _, w = lf.pooled_prior(np.array(L)); O = (w * np.array(E)).sum(1); r = dict(cohort=name, scenario=sc, rep=rep)
    for nm, y in (("excess", np.array(ex)), ("field", O), ("matched", np.array(ma))): r.update({f"{nm}:{k}": v for k, v in tests(y, x, cl, m1, m2).items()})
    return r

def report(d):
    pc = [c for c in d if c.split(":")[-1] in ("total", "linear", "inter", "xm")]
    s = d.groupby(["cohort", "scenario"], sort=False)[pc].agg(lambda p: (p < .05).mean()); print(s.round(3).T.to_string()); rows = []
    for c in pc:
        if c.endswith("xm"): continue
        nul = NONE_ + ([] if c.endswith("total") else ["mediated", "crossed"]); v = s[c].unstack(0)
        rows.append(dict(design=c, worst_null=v.loc[nul].max().max(), valid=bool((v.loc[nul] <= .08).all().all()), power=v.loc[["change", "excl_change"]].mean().mean()))
    r = pd.DataFrame(rows).sort_values(["valid", "power"], ascending=False); print(r.round(3).to_string(index=False)); return s, r

if __name__ == "__main__":
    R = int(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
    for nm in COH:
        x, cl, _, ims = cohort(nm); a = np.array([i["na"] for i in ims]); b = np.array([i["n"] - i["na"] for i in ims])
        for g in (0, 1): print(nm, "group", g, "images", int((x == g).sum()), "patients", len(set(cl[x == g])), "A median/min", np.median(a[x == g]), a[x == g].min(), "B", np.median(b[x == g]), b[x == g].min(), "images with >=20 of each", int((np.minimum(a, b)[x == g] >= 20).sum()))
        im = ims[0]; print("  images x quadrats:", np.median([len(i["xy"]) for i in ims]))
    ck = OUT / f"cohort_design_{R}.csv"; jobs = [(c, s, r) for r in range(R) for c in COH for s in SC]
    if ck.exists():                                                # resume
        have = pd.read_csv(ck); have = set(zip(have.cohort, have.scenario, have.rep)); jobs = [j for j in jobs if j not in have]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex_:
        for row in ex_.map(one, jobs): pd.DataFrame([row]).to_csv(ck, mode="a", header=not ck.exists(), index=False)
    d = pd.read_csv(ck); assert len(d) == R * len(COH) * len(SC)
    s, r = report(d); s.to_csv(OUT / f"cohort_design_rates_{R}.csv"); r.to_csv(OUT / f"cohort_design_ranking_{R}.csv", index=False)
