"""Simulated cohorts for the checks of FORMULATION.md section 7. Only labels are simulated; square layouts, cells per square, patients, groups are the real ones.
  simulate.py h                                  label-free mean O per grid point, h_<cohort>.csv
  simulate.py sbc  <cohort> <first> <last> <workers>   parameters from the priors of section 2, labels from the model itself
  simulate.py plas <scenario,..|all> <cohort,..> <first> <last> <workers>   the seven design scenarios (generator identical to confirm_design_study.one)
One CSV per data set (patient, x, m1, m2, l1..l28) in OUT, plus <name>.truth.csv. OUT is local and private (not in Dropbox, never published)."""
import os, sys; sys.dont_write_bytecode = True
import tables as T, numpy as np, pandas as pd, label_field as lf, ep_table as ept, cohort_design_study as cd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit
from scipy.stats import norm
OUT = Path(os.environ.get("LABELFIELD_OUT", "work/bayes")); SEED = 2028
SIG = lf.SIGMAS; CUT = np.log(np.r_[.075, np.sqrt(SIG[1:-1] * SIG[2:])]); _G = {}
ix = lambda s, f: 0 if s == 0 else 1 + 3 * (s - 1) + f                         # level s (0..9), range f (0..2) -> column of GRID


def shared_geo(nm, ims):
    """Geo objects whose matrices are read-only memory maps, so that all workers share one copy (about 1 GB for crc). Values are those of T.Geo."""
    d = OUT / "geo"; d.mkdir(parents=True, exist_ok=True); out = []
    for i, im in enumerate(ims):
        f = [d / f"{nm}_{i:03d}_{v}.npy" for v in ("K", "LKi", "ld")]
        if not f[2].exists():
            g = T.Geo(im["xy"])
            for q, v in zip(f, (g.K, g.LKi, g.ld)): np.save(str(q), v)
        g = T.Geo.__new__(T.Geo); g.K, g.LKi = np.load(f[0], mmap_mode="r"), np.load(f[1], mmap_mode="r"); g.ld = np.load(f[2]); out.append(g)
    return out


def base(nm):
    if nm not in _G:
        x, cl, z2, ims = cd.cohort(nm); geo = shared_geo(nm, ims)
        N = np.array([i["n"] for i in ims], float); NA = np.array([i["na"] for i in ims], float)
        _G[nm] = dict(x=x, cl=cl, z2=z2, ims=ims, geo=geo, ns=[np.bincount(i["q"]).astype(float) for i in ims], m1=np.log1p(N), m2=np.log((NA + .5) / (N - NA + .5)))
    return _G[nm]


def save(name, B, m1, m2, LL, info, truth):
    d = pd.DataFrame(LL, columns=[f"l{k + 1}" for k in range(28)]); d.insert(0, "m2", m2); d.insert(0, "m1", m1); d.insert(0, "x", B["x"].astype(int)); d.insert(0, "patient", B["cl"])
    pd.DataFrame([{**truth, **info}]).to_csv(OUT / f"{name}.truth.csv", index=False); t = OUT / f"{name}.tmp"; d.to_csv(t, index=False); t.replace(OUT / f"{name}.csv")


def info(res):
    m = np.array([r[0][:, 3] for r in res]); return dict(smc=float(np.isin(m, (1, 2)).mean()), skipped=float((m == 3).mean()), smc_gap=max(r[1] for r in res), min_ess=min(r[0][r[0][:, 3] == 0, 1].min() for r in res), ep_ok=all(r[2] for r in res))


def levels(m, sd):
    c = norm.cdf((CUT[None] - np.asarray(m)[:, None]) / np.broadcast_to(sd, len(m))[:, None]); return np.diff(np.c_[np.zeros(len(m)), c, np.ones(len(m))], axis=1)


def sbc(job):
    nm, rep = job; name = f"sbc_{nm}_{rep:04d}"
    if (OUT / f"{name}.csv").exists(): return
    B = base(nm); rng = np.random.default_rng([SEED, 9, list(cd.COH).index(nm), rep]); x = B["x"] - .5; cl = B["cl"]; z = lambda v: (v - v.mean()) / v.std(ddof=1)
    z1, z2 = z(B["m1"]), z(B["m2"]); q2 = z2 ** 2 - np.mean(z2 ** 2); al = rng.normal(np.log(.8), 1); de = rng.normal(0, .5); b = rng.normal(0, 1, 2); b3 = rng.normal(0, .25); th = rng.normal(0, .5, 2)
    om = abs(rng.normal(0, .5)); r = rng.beta(2, 2); w = rng.dirichlet(np.ones(3)); cnt = np.bincount(cl); u = rng.normal(size=len(cnt)); rp = cnt[cl] > 1
    eta = lambda g: al + b[0] * z1 + b[1] * z2 + b3 * q2 + g * (de + th[0] * z1 + th[1] * z2)
    ls = rng.normal(eta(x) + rp * om * np.sqrt(r) * u[cl], np.sqrt(om ** 2 * np.where(rp, 1 - r, 1) + .01)); s = np.searchsorted(CUT, ls); f = rng.choice(3, len(x), p=w); res = []
    for i, geo in enumerate(B["geo"]):
        g = ix(s[i], f[i]); e = np.linalg.cholesky(geo.K[g]) @ rng.standard_normal(len(B["ns"][i])); a = rng.binomial(B["ns"][i].astype(int), expit(e)).astype(float); res.append(T.table(a, B["ns"][i], geo, rng))
    h = np.loadtxt(OUT / f"h_{nm}.csv"); hs = np.array([[h[ix(k, j)] for j in range(3)] for k in range(10)]) @ w; D = (levels(eta(.5), np.sqrt(om ** 2 + .01)) - levels(eta(-.5), np.sqrt(om ** 2 + .01))) @ hs
    tr = {"b[1]": al, "b[2]": de, "b[3]": b[0], "b[4]": b[1], "b[5]": b3, "b[6]": th[0], "b[7]": th[1], "omega": om, "r": r, "w[1]": w[0], "w[2]": w[1], "w[3]": w[2], "D_org_fix": .5 * D[x < 0].mean() + .5 * D[x > 0].mean()}
    save(name, B, B["m1"], B["m2"], np.array([q[0][:, 0] for q in res]), info(res), tr)


_O = {}
def curve(nm, S=np.r_[.02, np.arange(.2, 5.01, .2)]):
    """mean O of fields of range 250 at the square centres as a function of sigma, averaged over the layouts of the cohort (60 fields per image)"""
    if nm not in _O:
        rng = np.random.default_rng([SEED, 2]); o = np.zeros(len(S))
        for im in cd.cohort(nm)[3]:
            D = np.sqrt(((im["xy"][:, None] - im["xy"][None]) ** 2).sum(-1)); f = rng.standard_normal((60, len(D))) @ np.linalg.cholesky(lf.matern32(D, 250.) + 1e-8 * np.eye(len(D))).T; o += [lf.standardized_beta(s * f).mean() for s in S]
        _O[nm] = S, o / len(cd.cohort(nm)[3])
    return _O[nm]


def true_D(nm, sc):
    """D_org of the generating scenario at the observed abundance; patient effect N(0, 0.3^2) integrated out by Gauss-Hermite quadrature."""
    x, cl, z2, _ = cd.cohort(nm); S, o = curve(nm); gx, gw = np.polynomial.hermite_e.hermegauss(15); gw = gw / gw.sum()
    def mu(g):
        l = np.zeros(len(z2)) if sc in ("random", "smooth", "change") else -.35 * z2 if sc == "mediated" else .35 * z2 * (1 if g == 0 else -1)
        if sc == "change": l = l + np.log(1.2 if g == 0 else .8)
        return np.zeros(len(z2)) + 1 if sc == "random" else sum(q * np.interp(np.exp(l + .3 * v), S, o) for v, q in zip(gx, gw))
    d = mu(1) - mu(0); cnt = np.bincount(cl); W = 1 / cnt[cl]; return .5 * np.average(d[x == 0], weights=W[x == 0]) + .5 * np.average(d[x == 1], weights=W[x == 1])


def plas(job):
    nm, sc, rep = job; name = f"plas_{nm}_{sc}_{rep:04d}"
    if (OUT / f"{name}.csv").exists(): return
    B = base(nm); x, cl, z2 = B["x"], B["cl"], B["z2"]; rng = np.random.default_rng([SEED, list(cd.COH).index(nm), cd.SC.index(sc), rep]); pe = rng.normal(0, .3, cl.max() + 1); res, N, NA = [], [], []
    for i, im in enumerate(B["ims"]):
        s = np.exp(pe[cl[i]])                                                     # label generator: identical to confirm_design_study.one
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
        a = rng.random(im["n"]) < expit(c + e); N.append(len(a)); NA.append(a.sum()); res.append(T.table(np.bincount(im["q"], weights=a).astype(float), B["ns"][i], B["geo"][i], rng))
    N, NA = np.array(N, float), np.array(NA, float); save(name, B, np.log1p(N), np.log((NA + .5) / (N - NA + .5)), np.array([q[0][:, 0] for q in res]), info(res), {})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); m = sys.argv[1]
    if m != "h":
        for nm in (sys.argv[2] if m == "sbc" else sys.argv[3]).split(","): shared_geo(nm, cd.cohort(nm)[3])   # only the cohorts of this run (18 Dec)                        # written once, before the workers start
    if m == "h" and len(sys.argv) > 2:                                         # 18 Dec: h table of further cohorts only, e.g. simulate.py h hcc
        for nm in sys.argv[2].split(","): np.savetxt(OUT / f"h_{nm}.csv", T.h_table([i["xy"] for i in cd.cohort(nm)[3]], np.random.default_rng([SEED, 1]), 100))
    elif m == "h":
        for nm in ("panc", "crc"):
            np.savetxt(OUT / f"h_{nm}.csv", T.h_table([i["xy"] for i in cd.cohort(nm)[3]], np.random.default_rng([SEED, 1]), 100))
        pd.DataFrame([dict(cohort=nm, scenario=sc, D_org=true_D(nm, sc)) for nm in ("panc", "crc") for sc in ("random", "smooth", "mediated", "crossed", "change")]).to_csv(OUT / "true_D.csv", index=False); print(pd.read_csv(OUT / "true_D.csv"))
    elif m == "sbc":
        with ProcessPoolExecutor(int(sys.argv[5])) as ex: list(ex.map(sbc, [(sys.argv[2], r) for r in range(int(sys.argv[3]), int(sys.argv[4]))]))
    elif m == "plas":
        sc = cd.SC if sys.argv[2] == "all" else sys.argv[2].split(","); J = [(c, s, r) for r in range(int(sys.argv[4]), int(sys.argv[5])) for c in sys.argv[3].split(",") for s in sc]
        with ProcessPoolExecutor(int(sys.argv[6])) as ex: list(ex.map(plas, J))
