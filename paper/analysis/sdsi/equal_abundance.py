"""Directional proximity at equal abundance (17 Dec 2026). Equations (org), (ab) of the manuscript with mu(x, m) replaced by a linear model for the signed asymmetry.
Reads the asymmetry project's per-image tables (read only). Writes group-level results only."""
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import t as tdist
R = Path(__file__).resolve().parents[2]; A = R.parent / "asymmetry project"; OUT = R / "revision_outputs/sdsi"
P = pd.read_csv(A / "revision_outputs/pancreatic_corrected_pair_table.csv"); print(P.cell_pair.value_counts().to_dict()); P = P[(P.cell_a == "CD4 T cell") & (P.cell_b == "CD8 T cell") & (P.count_a > 0) & (P.count_b > 0)]; assert len(P) == 102 and P.img.is_unique
C = pd.read_csv(A / "legacy_results/CRC_sensitivity_analysis/threshold_30um/decomposition_data.csv")


def parts(d, inter, w=None):
    """(total, org, ab, org at group 0, org at group 1); w = image weights of a patient bootstrap"""
    x = d.pathology.to_numpy(float); m = d[["log_count_a", "log_count_b"]].to_numpy(float); y = d.asymmetry_signed.to_numpy(float); w = np.ones(len(x)) if w is None else w
    f = lambda x, m: np.c_[np.ones(len(m)), np.broadcast_to(x, len(m)), m] if not inter else np.c_[np.ones(len(m)), np.broadcast_to(x, len(m)), m, np.reshape(x, (-1, 1)) * m]
    s = np.sqrt(w); b = np.linalg.lstsq(f(x, m) * s[:, None], y * s, rcond=None)[0]; E = lambda g, h: np.average(f(float(h), m[x == g]) @ b, weights=w[x == g])
    o0, o1 = E(0, 1) - E(0, 0), E(1, 1) - E(1, 0); ab = .5 * sum(E(1, h) - E(0, h) for h in (0, 1)); return np.array([E(1, 1) - E(0, 0), .5 * (o0 + o1), ab, o0, o1])


def clustered(d):
    X = np.c_[np.ones(len(d)), d.pathology, d.log_count_a, d.log_count_b].astype(float); r = sm.OLS(d.asymmetry_signed.to_numpy(float), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.patient)[0]}, use_t=True); return r.params[1], r.conf_int()[1], r.pvalues[1]


rows = []
def run(name, d, B=1999):
    d = d.reset_index(drop=True); cl = pd.factorize(d.patient)[0]; g = d.groupby(cl).pathology.first().to_numpy(); G = len(g)
    print(name, "images", d.groupby("pathology").size().tolist(), "patients", d.groupby("pathology").patient.nunique().tolist(), "c' OLS", np.round(clustered(d)[0], 2), np.round(clustered(d)[1], 2), "p %.4f" % clustered(d)[2])
    for inter in (False, True):
        e = parts(d, inter); rng = np.random.default_rng(20261217); D = []
        for _ in range(B):
            k = np.bincount(rng.integers(0, G, G), minlength=G)
            if min(k[g == 0].sum(), k[g == 1].sum()) < 3: continue
            w = k[cl].astype(float); q = w > 0; D.append(parts(d[q], inter, w[q]))
        D = np.array(D); lo, hi = np.percentile(D, [2.5, 97.5], axis=0); pv = [min(1, 2 * min((D[:, j] >= 0).sum() + 1, (D[:, j] <= 0).sum() + 1) / (len(D) + 1)) for j in range(5)]
        assert abs(e[0] - e[1] - e[2]) < 1e-8
        for j, k in enumerate(("total", "org", "ab", "org_at_group0", "org_at_group1")): rows.append(dict(data=name, interaction=inter, quantity=k, est=e[j], lo=lo[j], hi=hi[j], p_boot=pv[j], B=len(D)))


run("panc CD4-CD8", P); run("panc CD4-CD8, >=10 each", P[(P.count_a >= 10) & (P.count_b >= 10)])
E75 = pd.read_csv(R / "revision_outputs/panc_primary_pair_table.csv")[["img"]]; run("panc CD4-CD8, 75 images of the organization model", P[P.img.isin(E75.img)])
c = C[C.cell_pair.str.contains("CD163") & C.cell_pair.str.contains("B cell")] if "cell_pair" in C else C
print(c.cell_pair.unique()); c = c[(c.count_a > 0) & (c.count_b > 0)]; run("crc B-CD163", c)
T = pd.DataFrame(rows); T.to_csv(OUT / "asymmetry_equal_abundance.csv", index=False); print(T.round(3).to_string())
