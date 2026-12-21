"""ABODE on a small simulated cohort: two groups of patients, CD4 and CD8 T cells in each image.

Group 1 images have more strongly separated CD4 and CD8 regions than group 0 images, and also more CD4 cells.
Run:  python examples/synthetic_example.py   (about 2-4 minutes; needs CmdStan, see the README)
"""
import numpy as np
import pandas as pd
from scipy.special import expit

import abode


def simulate(n_patients=40, side=600., seed=1):
    rng = np.random.default_rng(seed); rows = []
    for p in range(n_patients):
        g = int(p >= n_patients // 2)
        for k in range(1 + (rng.random() < .3)):                       # some patients have two images
            n = rng.poisson(500); xy = rng.uniform(0, side, (n, 2))
            ph = rng.uniform(0, 2 * np.pi, 2); f = np.sin(xy[:, 0] / 120 + ph[0]) + np.sin(xy[:, 1] / 150 + ph[1])
            sigma = 1.8 if g else .6                                    # regional separation of the image
            shift = .4 if g else 0.                                     # group 1 also has more CD4 cells
            is_cd4 = rng.random(n) < expit(shift + sigma * f + rng.normal(0, .2))
            rows.append(pd.DataFrame(dict(image=f"P{p:02d}_{k}", patient=f"P{p:02d}", group=g, x=xy[:, 0], y=xy[:, 1],
                                          type=np.where(is_cd4, "CD4 T cell", "CD8 T cell"))))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    cells = simulate()
    print(cells.head(), "\n", cells.groupby("group").image.nunique().rename("images per group"), "\n")

    # Feature 2: signed asymmetry at radius 30 (units of x and y)
    t = abode.asymmetry_inputs(cells, "CD4 T cell", "CD8 T cell", radius=30)
    fit = abode.fit_asymmetry(t)
    print("Signed asymmetry (points), rhat", round(fit.rhat, 3), "ESS", round(fit.ess), "divergences", fit.divergences)
    print(fit.summary().round(3), "\n")

    # Feature 1: regional separation with squares of side 100
    table, h28 = abode.field_inputs(cells, "CD4 T cell", "CD8 T cell", square=100, workers=4)
    fit = abode.fit_field(table, h28)
    print("Regional separation (effective number of regions), rhat", round(fit.rhat, 3), "ESS", round(fit.ess), "divergences", fit.divergences)
    print(fit.summary().round(4))
