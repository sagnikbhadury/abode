"""Figures 2 and 5 of the SDSI manuscript (17 Dec 2026; figure review 19 Dec 2026).

figure1_two_measures  simulated cells only (Figure 2 of the manuscript)
figure2_directional   group-level estimates only (Figure 5): ABODE posterior summaries from asymmetry_bayes.csv, and the
                      least-squares analysis from figure2_values.csv (patient bootstrap, written on 17 Dec 2026 by the
                      earlier version of this script). The csv is read, never rewritten; `check` recomputes it and compares.

Run:  python -B figures.py            (both figures)
      python -B figures.py 1 | 2      (one figure)
      python -B figures.py check      (recompute the least-squares values from the pair tables and compare; writes nothing)
"""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from figures_pipeline import (mpl, plt, lf, R, OUT, BLUE, ORANGE, INK, MUTE, GRID, PART, MINUS, save, tag_panels, est, part_handles, frame)
A = R.parent / "asymmetry project"


def figure1():
    rng = np.random.default_rng(12); W, H = 1000, 800; n = 600; xy = np.c_[rng.uniform(0, W, n), rng.uniform(0, H, n)]
    g = np.array([(i * 100. + 50, j * 100. + 50) for i in range(W // 100) for j in range(H // 100)]); D = np.sqrt(((g[:, None] - g[None]) ** 2).sum(-1))
    f = np.linalg.cholesky(lf.matern32(D, 250.) + 1e-8 * np.eye(len(g))) @ rng.standard_normal(len(g)); f = 3 * (f - f.mean()) / f.std(); sq = (xy[:, 0] // 100).astype(int) * (H // 100) + (xy[:, 1] // 100).astype(int)
    P = [("Equal numbers, random labels", .5, 0 * f), ("Fewer CD8 T cells, random labels", .9, 0 * f), ("Numbers of a, separate regions", .5, f)]
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.75), gridspec_kw=dict(wspace=.08, left=.01, right=.99, top=.86, bottom=.3)); u = rng.random(n); vals = []
    for a, (t, share, e) in zip(ax, P):
        s = e[sq] + np.log(u / (1 - u)) * (-1); k = int(round(share * n)); cd4 = np.zeros(n, bool); cd4[np.argsort(-s)[:k]] = True
        p, q = xy[cd4], xy[~cd4]; c48 = 100 * (cKDTree(q).query(p)[0] <= 30).mean(); c84 = 100 * (cKDTree(p).query(q)[0] <= 30).mean(); O = float(lf.standardized_beta(e)) if np.any(e) else 1.
        a.scatter(*p.T, s=4.5, c=BLUE, lw=0, label="CD4 T cell"); a.scatter(*q.T, s=8, c=ORANGE, marker="^", lw=0, label="CD8 T cell"); a.set(xlim=(0, W), ylim=(0, H), aspect="equal"); frame(a)
        a.set_title(t); Y = round(c84 - c48) + 0; vals.append((k, O, c48, c84, Y))
        a.text(.5, -.05, f"CD4 : CD8 = {k} : {n - k}\nregional separation {O:.2f}\ncovered: {c48:.0f}% of CD4, {c84:.0f}% of CD8 T cells\nsigned asymmetry {Y:d} points".replace("-", MINUS),
               transform=a.transAxes, ha="center", va="top", fontsize=6.8, linespacing=1.4); print(t, k, O, c48, c84)
    # tie the drawn values to the caption: asymmetry moves by about 70 points from a to b, and not from a to c; separation rises only in c
    assert [v[4] for v in vals] == [-1, 70, 0] and [round(v[1], 2) for v in vals] == [1.0, 1.0, 1.39], vals
    assert vals[2][2] < vals[0][2] and vals[2][3] < vals[0][3]
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(.99, 1.0), markerscale=1.8, handletextpad=.2, columnspacing=1.2)
    tag_panels(fig, list(zip(ax, "abc"))); save(fig, "figure1_two_measures")


# ---------------------------------------------------------------- least squares with a patient bootstrap (check only)
def design(x, m, kind):
    c = [np.ones(len(m)), np.broadcast_to(float(x) if np.ndim(x) == 0 else x, len(m))]
    if kind == "ratio": return np.c_[tuple(c) + (m[:, 0] - m[:, 1],)]
    c += [m[:, 0], m[:, 1]]
    if kind == "quadratic": c += [m[:, 0] ** 2, m[:, 1] ** 2]
    if kind == "interaction": c += [c[1] * m[:, 0], c[1] * m[:, 1]]
    return np.c_[tuple(c)]


def parts(x, m, y, w, kind):
    s = np.sqrt(w); b = np.linalg.lstsq(design(x, m, kind) * s[:, None], y * s, rcond=None)[0]; E = lambda g, h: np.average(design(h, m[x == g], kind) @ b, weights=w[x == g])
    o0, o1 = E(0, 1) - E(0, 0), E(1, 1) - E(1, 0); return np.array([E(1, 1) - E(0, 0), (E(1, 0) - E(0, 0) + E(1, 1) - E(0, 1)) / 2, (o0 + o1) / 2, o0, o1])


def boot(d, kind, B=1999):
    x = d.pathology.to_numpy(float); m = d[["log_count_a", "log_count_b"]].to_numpy(float); y = d.asymmetry_signed.to_numpy(float); cl = pd.factorize(d.patient)[0]; G = cl.max() + 1; rng = np.random.default_rng(20261217); e = parts(x, m, y, np.ones(len(x)), kind); S = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[cl].astype(float); q = w > 0; S.append(parts(x[q], m[q], y[q], w[q], kind))
    return e, *np.percentile(S, [2.5, 97.5], axis=0)


def table(r):
    d = pd.read_csv(A / f"revision_outputs/pancreatic_radius_{r}um_pair_table.csv"); d = d[(d.cell_a == "CD4 T cell") & (d.cell_b == "CD8 T cell") & (d.count_a > 0) & (d.count_b > 0)].reset_index(drop=True); assert len(d) == 102; return d


def check():
    """Recompute figure2_values.csv as the earlier script did and compare; nothing is written."""
    rows = []
    for r in (10, 20, 30, 40, 50):
        e, lo, hi = boot(table(r), "linear"); rows += [("radius", str(r), n, e[k], lo[k], hi[k]) for n, k in (("Total", 0), ("Abundance-related", 1), ("Organization", 2))]
    d = table(30); t10 = d[(d.count_a >= 10) & (d.count_b >= 10)].reset_index(drop=True); t75 = d[d.img.isin(pd.read_csv(R / "revision_outputs/panc_primary_pair_table.csv").img)].reset_index(drop=True)
    for n, q, kind, k in LS_SPECS(d, t10, t75):
        e, lo, hi = boot(q, kind); rows.append(("specification", n, "Organization", e[k], lo[k], hi[k]))
    new = pd.DataFrame(rows, columns=["panel", "setting", "part", "est", "lo", "hi"]); old = pd.read_csv(OUT / "figure2_values.csv", dtype={"setting": str})
    assert (new[["panel", "setting", "part"]].values == old[["panel", "setting", "part"]].values).all()
    print("largest difference from figure2_values.csv:", float(np.abs(new[["est", "lo", "hi"]].to_numpy() - old[["est", "lo", "hi"]].to_numpy()).max()))


LS_SPECS = lambda d, t10, t75: [("Linear (main analysis)", d, "linear", 2), ("Quadratic in log counts", d, "quadratic", 2), ("Log ratio only", d, "ratio", 2), ("Slopes by lesion", d, "interaction", 2),
                                ("at IPMN abundance", d, "interaction", 3), ("at PDAC abundance", d, "interaction", 4), ("$\\geq$10 cells of each type", t10, "linear", 2), ("75 images of the field model", t75, "linear", 2)]


# ---------------------------------------------------------------- Figure 5 of the manuscript: directional proximity in the pancreas
def figure2():
    AB = OUT / "asymmetry_bayes.csv"; RAD = {10: "panc radius 10", 20: "panc radius 20", 30: "panc main", 40: "panc radius 40", 50: "panc radius 50"}
    # ties to the text (Section 6 and Table 4)
    chk = lambda an, q, v: [round(float(z), 1) for z in est(AB, an, q)] == v
    assert chk("panc main", "D_total", [33.3, 20.8, 47.3]) and chk("panc main", "D_ab", [38.9, 26.6, 53.0]) and chk("panc main", "D_org", [-5.6, -12.3, .9])
    assert chk("panc radius 20", "D_org", [-6.5, -12.9, -.2]) and chk("panc >=10 of each", "D_org", [-3.8, -9.8, 2.1]) and chk("panc regional separation set", "D_org", [-2.7, -9.0, 3.4])
    assert round(float(est(AB, "panc interaction prior SD 0.25", "D_org")[0]), 1) == -5.6
    assert sorted(round(float(est(AB, a, "D_org")[0]), 1) for a in RAD.values()) == [-6.5, -5.6, -5.1, -4.9, -2.5]
    ls = pd.read_csv(OUT / "figure2_values.csv"); ls = ls[ls.panel == "specification"].set_index("setting")
    LS = [("Linear model", "Linear (main analysis)"), ("Quadratic in log counts", "Quadratic in log counts"), ("Log ratio only", "Log ratio only"), ("Slopes by lesion", "Slopes by lesion"),
          ("   at IPMN abundance", "at IPMN abundance"), ("   at PDAC abundance", "at PDAC abundance"), ("$\\geq$10 cells of each type (80)", "$\\geq$10 cells of each type"), ("Regional separation set (75)", "75 images of the field model")]
    assert [round(ls.loc[k, "est"], 1) for _, k in LS] == [-9.4, -5.2, -4.1, -12.9, -6.9, -19.0, -6.2, -4.5]
    assert [round(ls.loc["Slopes by lesion", c], 1) for c in ("lo", "hi")] == [-21.3, -4.7] and [round(ls.loc["at PDAC abundance", c], 1) for c in ("lo", "hi")] == [-30.5, -8.5]
    BY = [("All 102 images", "panc main", "D_org"), ("   at IPMN abundance", "panc main", "D_org_at0"), ("   at PDAC abundance", "panc main", "D_org_at1"),
          ("Narrower prior on the interaction", "panc interaction prior SD 0.25", "D_org"), ("$\\geq$10 cells of each type (80)", "panc >=10 of each", "D_org"), ("Regional separation set (75)", "panc regional separation set", "D_org")]

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.3), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=.75, left=.08, right=.99, top=.9, bottom=.13))
    for r, an in RAD.items():
        for j, (nm, q, c, mk) in enumerate(PART):
            m, lo, hi = est(AB, an, q); a.plot([r + (j - 1) * 2.2] * 2, [lo, hi], color=c, lw=1.3, solid_capstyle="butt"); a.plot(r + (j - 1) * 2.2, m, mk, color=c, ms=4.2, mec="white", mew=.5, zorder=3)
    a.axhline(0, c=MUTE, lw=.6); a.set(xlabel="radius (pixels)", ylabel=f"PDAC {MINUS} IPMN (percentage points)", xticks=list(RAD)); a.set_xlim(4, 56)
    a.set_title("Signed asymmetry and its two parts"); a.yaxis.grid(True, c=GRID, lw=.5); a.set_axisbelow(True)
    a.legend(handles=part_handles(), frameon=False, loc="upper left", handletextpad=.3, borderaxespad=0, handlelength=1.5, labelspacing=.3); a.set_ylim(-22, 68)

    rows = [("ABODE", None)] + [(n, ("b", an, q)) for n, an, q in BY] + [("Least squares", None)] + [(n, ("l", k)) for n, k in LS]
    yt, yl, hdr = [], [], []
    for i, (n, spec) in enumerate(rows):
        y = -i - (1 if i > len(BY) else 0) * .4; yt.append(y); yl.append(n)
        if spec is None: hdr.append(i); continue
        if spec[0] == "b": m, lo, hi = est(AB, spec[1], spec[2]); kw = dict(mfc=BLUE)
        else: m, lo, hi = ls.loc[spec[1], ["est", "lo", "hi"]]; kw = dict(mfc="white")
        b.plot([lo, hi], [y, y], color=BLUE, lw=1.3, solid_capstyle="butt"); b.plot(m, y, "s", mec=BLUE, mew=.9, ms=4, zorder=3, **kw)
    b.axvline(0, c=MUTE, lw=.6); b.set_yticks(yt); b.set_yticklabels(yl); b.tick_params(axis="y", length=0); b.set_ylim(yt[-1] - .7, .7)
    for i in hdr: b.get_yticklabels()[i].set_fontweight("bold")
    b.set_xlabel("organization difference (percentage points)"); b.xaxis.grid(True, c=GRID, lw=.5); b.set_axisbelow(True); b.set_title("Organization difference at 30 px")
    fig.canvas.draw(); lab = b.get_yticklabels(); wpt = max(t.get_window_extent().width for t in lab) * 72 / fig.dpi
    b.tick_params(axis="y", pad=wpt + 3); [t.set_ha("left") for t in lab]          # left-aligned labels keep the indent of the sub-rows
    tag_panels(fig, [(a, "a"), (b, "b")]); save(fig, "figure2_directional")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["1", "2"]: {"1": figure1, "2": figure2, "check": check}[k]()
