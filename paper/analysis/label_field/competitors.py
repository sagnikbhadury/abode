"""Per-image statistics of the published tools, for the simulation comparison (2026-12-16).

spiat_grid : the three grid-entropy summaries of SPIAT (Feng et al. 2023), rewritten from the package source
             (grid_metrics, calculate_entropy, calculate_percentage_of_grids, calculate_spatial_autocorrelation) because
             the package needs about 8 s per image. `python competitors.py` checks it against saved SPIAT output.
squidpy_z  : neighbourhood-enrichment z-score of the A-B pair, squidpy itself (Palla et al. 2022).
raw_beta   : uncalibrated order-1 Hill beta on 100-unit quadrats with >= 3 pair cells.
"""
import sys, warnings, logging
from pathlib import Path
import numpy as np
from scipy.special import xlogy
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]


def _cut(v, k):
    """SPIAT squares are open on the left and closed on the right, so a cell at the minimum belongs to none (-1)."""
    e = np.linspace(v.min(), v.max(), k + 1); return np.searchsorted(e, v, side="left") - 1


def spiat_grid(xy, a, k, threshold=.75):
    gx, gy = _cut(xy[:, 0], k), _cut(xy[:, 1], k); ok = (gx >= 0) & (gy >= 0)
    cell = (gy * k + gx)[ok]; n = np.bincount(cell, minlength=k * k).astype(float); na = np.bincount(cell, weights=a[ok].astype(float), minlength=k * k)
    with np.errstate(all="ignore"): p = na / n; h = -(xlogy(p, p) + xlogy(1 - p, 1 - p)) / np.log(2)
    both = (na > 0) & (na < n); v = np.where(both, h, 0.)                 # squares with one type are NA in SPIAT, read as 0 below
    mean = np.where(both, h, np.where(n == 0, 0., np.nan)); g = v.reshape(k, k)
    c = xy[:, 0].max() / k; d = round(c * 2); z = g - g.mean(); s = w = 0.     # SPIAT sizes the raster by max X in both directions
    for i in range(-3, 4):
        for j in range(-3, 4):
            if (i, j) == (0, 0) or np.hypot(i, j) * c > d + 1e-9: continue
            A = z[max(i, 0):k + min(i, 0), max(j, 0):k + min(j, 0)]; B = z[max(-i, 0):k + min(-i, 0), max(-j, 0):k + min(-j, 0)]
            s += (A * B).sum(); w += A.size
    m = k * k / w * s / (z ** 2).sum() if (z ** 2).sum() > 0 else np.nan
    return 100 * (v >= threshold).mean(), m, (np.nanmean(mean) if np.isfinite(mean).any() else np.nan)


def squidpy_z(xy, a, seed, radii=(30., 100.), perms=199):
    import anndata as ad, pandas as pd, squidpy as sq
    warnings.filterwarnings("ignore"); logging.getLogger("squidpy").setLevel(logging.ERROR); o = []
    D = ad.AnnData(X=np.zeros((len(a), 1)), obs=pd.DataFrame({"ct": pd.Categorical(np.where(a, "A", "B"), categories=["A", "B"])}), obsm={"spatial": xy})
    for r in radii:
        sq.gr.spatial_neighbors(D, coord_type="generic", radius=float(r), delaunay=False)
        sq.gr.nhood_enrichment(D, cluster_key="ct", n_perms=perms, seed=seed, show_progress_bar=False, numba_parallel=False)
        o.append(float(np.asarray(D.uns["ct_nhood_enrichment"]["zscore"])[0, 1]))
    return o


def raw_beta(a, q, minq=3):
    n = np.bincount(q).astype(float); na = np.bincount(q, weights=a.astype(float)); s = n >= minq
    if s.sum() < 2: return np.nan
    n, na = n[s], na[s]; p = na / n; ent = lambda p: -(xlogy(p, p) + xlogy(1 - p, 1 - p))
    return np.exp(ent(na.sum() / n.sum()) - (ent(p) * n).sum() / n.sum())


if __name__ == "__main__":
    import pandas as pd, time
    sys.path[:0] = [str(HERE.parent), str(ROOT)]; import run_competitor_simulation as rc
    sv = pd.read_csv(ROOT / "revision_outputs/spiat_per_image.csv", keep_default_na=False, na_values=["", "NA"]).set_index(["scenario", "replicate", "img"])
    pi = pd.read_csv(ROOT / "revision_outputs/competitor_per_image.csv", keep_default_na=False, na_values=[""]).set_index(["scenario", "replicate", "img"])
    R = []
    for sc in rc.SCENARIOS:
        for rep in (0, 7):
            D = rc.simulate_dataset(sc, 100000 + rep + 1000 * rc.SCENARIOS.index(sc))
            for k, (im, d) in enumerate(D.groupby("img", sort=False)):
                xy, a = d[["X", "Y"]].to_numpy(), (d.type == "A").to_numpy(); t = time.time(); s = spiat_grid(xy, a, 10); t1 = time.time() - t
                q = np.unique(np.floor(xy / 100), axis=0, return_inverse=True)[1].ravel(); z = squidpy_z(xy, a, 900000 + 100 * rep + k) if k < 4 else (np.nan,) * 2
                u, w = sv.loc[(sc, rep, im)], pi.loc[(sc, rep, im)]
                R.append([s[0] - u.spiat_prevalence, s[1] - u.spiat_moran, s[2] - u.spiat_mean_entropy, raw_beta(a, q) - w.hill_beta_diversity, z[0] - w.sq_z_r30, z[1] - w.sq_z_r100, t1, time.time() - t])
    R = pd.DataFrame(R, columns=["prevalence", "moran", "mean_entropy", "raw_beta", "sq30", "sq100", "s_spiat", "s_all"]); print(len(R), "images; largest absolute difference from the saved package output")
    print(R.iloc[:, :6].abs().max()); print(R[["s_spiat", "s_all"]].mean())
