import numpy as np
import pandas as pd
import pytest

import abode
from abode import field as lf, likelihood as lk


def test_signed_asymmetry_simple():
    xy = np.array([[0, 0], [10, 0], [100, 0], [200, 0]], float)
    is_a = np.array([True, False, True, True])            # 3 A, 1 B; one A and the B are within 30
    assert abode.signed_asymmetry(xy, is_a, 30) == pytest.approx(100 * (1 - 1 / 3))
    assert np.isnan(abode.signed_asymmetry(xy, np.ones(4, bool)))


def test_quadrats_counts():
    xy, na, n = abode.quadrats([5, 15, 150, 160], [5, 5, 5, 5], [1, 0, 1, 1], size=100)
    assert n.tolist() == [2, 2] and na.tolist() == [1, 2] and xy.tolist() == [[50, 50], [150, 50]]


def test_grid_and_index():
    assert len(lf.GRID) == 28
    for s in range(10):
        for f in range(3):
            g = lf.grid_index(s, f)
            assert lf.GRID[g, 0] == lf.SIGMAS[s] and (s == 0 or lf.GRID[g, 1] == lf.PHIS[f])


def test_likelihood_prefers_separation():
    xy = np.array([(i + .5, j + .5) for i in range(6) for j in range(6)]) * 100
    a = np.where(xy[:, 0] < 300, 9., 1.); n = np.full(len(a), 10.)    # left half mostly type A
    out, gap, ok = lk.table(a, n, lk.Geo(xy), np.random.default_rng(1))
    assert np.isfinite(out[:, 0]).all() and out[:, 0].argmax() != 0 and out[:, 0].max() > out[0, 0] + 5


def _toy(n=12):
    rng = np.random.default_rng(0)
    return pd.DataFrame(dict(x=np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int), patient=[f"p{i // 2 if i < 4 else i}" for i in range(n)],
                             na=rng.integers(10, 50, n), nb=rng.integers(10, 50, n), y=rng.normal(0, 10, n),
                             m1=rng.normal(5, 1, n), m2=rng.normal(0, 1, n), **{f"l{k}": rng.normal(0, 1, n) for k in range(1, 29)}))


def test_stan_data_layout():
    d = _toy(); s = abode.asymmetry_data(d)
    assert s["N"] == 12 and np.asarray(s["X"]).shape == (12, 7) and s["J"] == 10 and s["JR"] == 2
    h = np.r_[1., np.linspace(1.01, 1.5, 27)]; f = abode.field_data(d, h)
    assert np.asarray(f["L"]).shape == (3, 12, 10) and np.asarray(f["h"]).shape == (10, 3)
    assert np.allclose(np.asarray(f["L"]).max(2) <= 1, True)


def test_patient_in_two_groups_is_rejected():
    d = _toy(); d.loc[0, "patient"] = d.loc[11, "patient"]
    with pytest.raises(ValueError):
        abode.asymmetry_data(d)


def test_stan_files_present():
    for k in ("field", "asymmetry"):
        for sd in (.5, .25):
            assert abode.stan_file(k, sd).exists()
