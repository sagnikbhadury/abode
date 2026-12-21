"""Checks of the pancreas regional-separation fit required by FORMULATION.md section 7 (written 19 Dec 2026). All outputs are local and private:
work/real (patient data, never published). Run with SQ=<square side> in the environment for the square-size inputs.
  checks_panc.py sq <workers>       likelihood tables and label-free h of the pancreas pair with squares of side SQ (default 100)
  checks_panc.py smcflags           which grid points of which images used the SMC fallback (recomputed with the original seeds; must reproduce the stored table)
  checks_panc.py ppc <workers>      posterior predictive check: labels replicated from posterior draws (real/panc_draws.csv, written by checks_panc_field.R draws)"""
import os, sys; sys.dont_write_bytecode = True
import real_inputs as ri, tables as T, numpy as np, pandas as pd, label_field as lf
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit
SQ = float(os.environ.get("SQ", "100")); ri.cd.SQ["panc"] = SQ; D = ri.O; P = D / "field_panc.csv"
SIG = lf.SIGMAS; CUT = np.log(np.r_[.075, np.sqrt(SIG[1:-1] * SIG[2:])]); ix = lambda s, f: 0 if s == 0 else 1 + 3 * (s - 1) + f


def rows():
    d = pd.read_csv(P); assert len(d) == 75 and (d.pair == 0).all(); return d


def tab(j):                                                     # same seeds as real_inputs.one
    k, p, i, a, b, n = j; xy, y, m = ri.inp("panc", p, i, a, b); rng = np.random.default_rng([2029, list(ri.cd.COH).index("panc"), k, n]); r = T.table(y, m, T.Geo(xy), rng)
    return r[0][:, 0], r[0][:, 3], r[1], bool(r[2])


def moran(y, m, xy):
    """Moran's I of the standardized square residuals; neighbours = squares that touch (centres within 1.5 sides)"""
    p = y.sum() / m.sum(); e = (y - m * p) / np.sqrt(np.maximum(m * p * (1 - p), 1e-9)); e = e - e.mean()
    W = (np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) < 1.5 * SQ).astype(float); np.fill_diagonal(W, 0); return len(e) / W.sum() * (e @ W @ e) / (e @ e)


def rep(j):
    """observed statistic and replicated statistics of one image over all posterior draws"""
    t, r, Dr = j; xy, y, m = ri.inp("panc", r["patient"], r["img"], r["a"], r["b"]); rng = np.random.default_rng([2030, t]); Dm = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    C = {p: np.linalg.cholesky(lf.matern32(Dm, p) + 1e-8 * np.eye(len(xy))) for p in lf.PHIS}; out = []
    for d in Dr.itertuples():
        sg = SIG[np.searchsorted(CUT, rng.normal(d.m, d.sd))]; f = sg * C[lf.PHIS[rng.choice(3, p=[d.w1, d.w2, d.w3])]] @ rng.standard_normal(len(xy)); lo, hi = -15., 15.
        for _ in range(50):
            c = (lo + hi) / 2
            if (m * expit(c + f)).sum() < y.sum(): lo = c
            else: hi = c
        out.append(moran(rng.binomial(m.astype(int), expit(c + f)).astype(float), m, xy))
    return r["img"], moran(y, m, xy), np.array(out)


if __name__ == "__main__":
    md = sys.argv[1]; d = rows()
    if md == "sq":
        J = [(0, r.patient, r.img, r.a, r.b, n) for n, r in enumerate(d.itertuples())]
        with ProcessPoolExecutor(int(sys.argv[2])) as ex: q = list(ex.map(tab, J))
        o = d[["cohort", "pair", "a", "b", "patient", "img", "m1", "m2", "n", "na", "x"]].copy(); o["smc"] = [np.isin(v[1], (1, 2)).mean() for v in q]
        for c in range(28): o[f"l{c + 1}"] = [v[0][c] for v in q]
        o.to_csv(D / f"field_panc_sq{int(SQ)}.csv", index=False)
        xys = [ri.inp("panc", r.patient, r.img, r.a, r.b)[0] for r in d.itertuples()]; np.savetxt(D / f"h_panc_sq{int(SQ)}.csv", T.h_table(xys, np.random.default_rng([2028, 1]), 100))
        print("square side", SQ, "| images", len(o), "| SMC share", round(o.smc.mean(), 4), "| EP converged", all(v[3] for v in q))
    if md == "smcflags":
        J = [(0, r.patient, r.img, r.a, r.b, n) for n, r in enumerate(d.itertuples())]; L = [f"l{c + 1}" for c in range(28)]; out = []
        for n, r in enumerate(d.itertuples()):
            if r.smc == 0: continue
            v = tab(J[n]); assert np.allclose(v[0], d.loc[n, L].to_numpy(float), atol=1e-9), r.img
            out += [(r.img, c + 1) for c in np.flatnonzero(np.isin(v[1], (1, 2)))]
        pd.DataFrame(out, columns=["img", "col"]).to_csv(D / "field_panc_smcflags.csv", index=False); print("SMC grid points:", len(out), "in", len({o[0] for o in out}), "images; stored tables reproduced")
    if md == "ppc":
        Dr = pd.read_csv(D / "panc_draws_ppc.csv").rename(columns={"w.1.": "w1", "w.2.": "w2", "w.3.": "w3"}); J = [(t, r._asdict(), Dr[Dr.img == r.img]) for t, r in enumerate(d.itertuples())]
        with ProcessPoolExecutor(int(sys.argv[2])) as ex: q = list(ex.map(rep, J))
        pd.DataFrame({"img": [v[0] for v in q], "obs": [v[1] for v in q]}).to_csv(D / "panc_ppc_obs.csv", index=False)
        np.savetxt(D / "panc_ppc_rep.csv", np.array([v[2] for v in q]), delimiter=","); print("replicated", len(q), "images x", len(q[0][2]), "draws")
