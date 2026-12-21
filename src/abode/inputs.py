"""From a table of segmented cells to the per-image inputs of the model.

The cell table has one row per cell with an image identifier, a patient identifier, the group of the image
(0 or 1), the cell position and the cell type. Column names are arguments; the defaults are
``image, patient, group, x, y, type``.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import field as lf
from . import likelihood as lk

COLS = dict(image="image", patient="patient", group="group", x="x", y="y", type="type")


def signed_asymmetry(xy, is_a, radius=30.):
    """Signed asymmetry Y = C_B - C_A in percentage points.

    C_A is the percentage of type-A cells with at least one type-B cell within ``radius``; C_B is the
    percentage of type-B cells with a type-A cell within ``radius``. NaN when a type is absent."""
    xy = np.asarray(xy, float); is_a = np.asarray(is_a, bool)
    A, B = xy[is_a], xy[~is_a]
    if len(A) == 0 or len(B) == 0:
        return np.nan
    return 100 * ((cKDTree(A).query(B)[0] <= radius).mean() - (cKDTree(B).query(A)[0] <= radius).mean())


def _images(cells, a, b, cols, min_each):
    c = {**COLS, **(cols or {})}
    need = [c[k] for k in ("image", "patient", "group", "x", "y", "type")]
    miss = [v for v in need if v not in cells.columns]
    if miss:
        raise KeyError(f"cell table has no column(s) {miss}; pass cols={{...}} to name them")
    d = cells[cells[c["type"]].isin([a, b])]
    out = []
    for img, g in d.groupby(c["image"], sort=True):
        if g[c["patient"]].nunique() != 1 or g[c["group"]].nunique() != 1:
            raise ValueError(f"image {img!r} has more than one patient or group")
        is_a = (g[c["type"]] == a).to_numpy()
        if is_a.sum() < min_each or (~is_a).sum() < min_each:
            continue
        out.append(dict(image=img, patient=g[c["patient"]].iloc[0], x=int(g[c["group"]].iloc[0]),
                        xy=g[[c["x"], c["y"]]].to_numpy(float), is_a=is_a))
    if not out:
        raise ValueError("no image has enough cells of both types")
    if not set(o["x"] for o in out) <= {0, 1}:
        raise ValueError("the group column must be coded 0 and 1")
    return out


def asymmetry_inputs(cells, a, b, radius=30., min_each=10, cols=None):
    """Per-image signed asymmetry of the pair (a, b).

    Returns a DataFrame with image, patient, x (group), na, nb, y: the input of ``abode.fit_asymmetry``.
    Images with fewer than ``min_each`` cells of either type are left out."""
    rows = []
    for im in _images(cells, a, b, cols, min_each):
        rows.append(dict(image=im["image"], patient=im["patient"], x=im["x"], na=int(im["is_a"].sum()),
                         nb=int((~im["is_a"]).sum()), y=signed_asymmetry(im["xy"], im["is_a"], radius)))
    return pd.DataFrame(rows)


def _field_one(job):
    im, square, seed, k = job
    xy, na_k, n_k = lf.quadrats(im["xy"][:, 0], im["xy"][:, 1], im["is_a"], square)
    out, gap, ok = lk.table(na_k, n_k, lk.Geo(xy), np.random.default_rng([seed, k]))
    N, NA = n_k.sum(), na_k.sum()
    return (dict(image=im["image"], patient=im["patient"], x=im["x"], m1=np.log1p(N), m2=np.log((NA + .5) / (N - NA + .5)),
                 n=int(N), na=int(NA), squares=len(n_k), smc=float(np.isin(out[:, 3], (1, 2)).mean()), smc_gap=gap, ep_ok=ok,
                 **{f"l{g + 1}": out[g, 0] for g in range(len(lf.GRID))}), xy)


def field_inputs(cells, a, b, square=100., min_each=10, cols=None, seed=2029, workers=1, layout_draws=100):
    """Likelihood tables of the regional separation of the pair (a, b), one row per image.

    Returns (table, h28). ``table`` has image, patient, x, m1 = log(1 + cells of the pair), m2 = log ratio of
    type-A to type-B counts, the 28 log likelihoods l1..l28 and quality columns (smc = share of grid points
    computed by SMC, smc_gap, ep_ok). ``h28`` is the label-free mean of O at the 28 grid points for these
    square layouts; ``abode.fit_field`` needs both.

    ``square`` is the side of the squares in the units of x and y. This step is the slow one: a few seconds
    to a minute per image; ``workers`` > 1 runs images in parallel processes."""
    ims = _images(cells, a, b, cols, min_each)
    jobs = [(im, float(square), seed, k) for k, im in enumerate(ims)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_field_one, jobs, chunksize=1))
    else:
        res = [_field_one(j) for j in jobs]
    t = pd.DataFrame([r[0] for r in res])
    h28 = lk.h_table([r[1] for r in res], np.random.default_rng([seed, 1]), layout_draws)
    return t, h28
