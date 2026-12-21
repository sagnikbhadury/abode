"""Feature figures of Section 3 (20 Dec 2026): each feature drawn on real cores of the public HCC cohort.

figure_field_example  regional separation: a mixed core and a separated core with similar numbers of CD4 and CD8 T cells
figure_asym_example   signed asymmetry: coverage at 30 px in a balanced core and in a core with many more CD4 T cells

Cells are the segmented CD4 and CD8 T cells of data/HCC_CD4_CD8_reindexed.csv (Qiu et al. 2024, public).
Every plotted feature value is recomputed from the cells and asserted against the inputs of the fits
(real/field_hcc.csv, real/asym_hcc.csv). Style and helpers are those of figures_pipeline.py.
"""
import sys; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.spatial import cKDTree
from figures_pipeline import (R, REAL, lf, save, tag_panels, frame, BLUE, ORANGE, INK, MUTE, GRID, UM_PER_PX_HCC, MINUS)

SQ, RAD = 200., 30.
CELLS = pd.read_csv(R / "data/HCC_CD4_CD8_reindexed.csv")
FLD = pd.read_csv(REAL / "field_hcc.csv"); ASY = pd.read_csv(REAL / "asym_hcc.csv"); ASY = ASY[ASY.radius == 30]


def core(img):
    c = CELLS[CELLS.img == img]
    A = c[c.type == "CD4 T cell"][["X", "Y"]].to_numpy(float); B = c[c.type == "CD8 T cell"][["X", "Y"]].to_numpy(float)
    me = ASY[ASY.img == img].iloc[0]; assert (len(A), len(B)) == (me.na, me.nb), img
    return A, B, me


def coverage(A, B):
    ka = cKDTree(B).query(A)[0] <= RAD; kb = cKDTree(A).query(B)[0] <= RAD
    return ka, kb, 100 * ka.mean(), 100 * kb.mean()


def extent(ax, A, B, pad=40):
    x0, y0 = np.minimum(A.min(0), B.min(0)); x1, y1 = np.maximum(A.max(0), B.max(0))
    ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y1 + pad, y0 - pad), aspect="equal"); frame(ax); return x0, y0, x1, y1


def scalebar(ax, x1, y1, um, pad=40):
    sb = um / UM_PER_PX_HCC; ax.plot([x1 - sb, x1], [y1 + pad * .3] * 2, color=INK, lw=1.2, clip_on=False, solid_capstyle="butt")
    ax.text(x1 - sb / 2, y1 + pad * .3 + 35, f"{um} µm", ha="center", va="top", fontsize=6)


def cells(ax, A, B, s=1.6):
    ax.scatter(*A.T, s=s, c=BLUE, lw=0); ax.scatter(*B.T, s=s * 1.5, c=ORANGE, marker="^", lw=0)


# ------------------------------------------------------------------ regional separation
def figure_field_example():
    CORES = [("H207_A", "Mixed core"), ("H168_A", "Separated core")]
    cmap = LinearSegmentedColormap.from_list("d", [ORANGE, "#d9d9d9", BLUE]); nrm = Normalize(0, 1)
    fig = plt.figure(figsize=(6.5, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], wspace=.42, hspace=.42, left=.03, right=.99, top=.93, bottom=.1)
    tags = []; prof = {}
    for r, (img, name) in enumerate(CORES):
        A, B, me = core(img); fi = FLD[FLD.img == img].iloc[0]; L = fi[[f"l{k}" for k in range(1, 29)]].to_numpy(float)
        P = np.r_[A, B]; lab = np.r_[np.ones(len(A)), np.zeros(len(B))]
        sxy, sa, sn = lf.quadrats(P[:, 0], P[:, 1], lab, SQ)
        lap = lf.laplace(sa, sn, lf.covariances(sxy)[:4])[0]
        assert np.allclose(lap - lap[0], L[:4] - L[0], atol=.1), (img, lap - lap[0], L[:4] - L[0])   # squares are those of the fit
        ax = fig.add_subplot(gs[r, 0]); tags.append((ax, "abcd"[2 * r]))
        cells(ax, A, B); x0, y0, x1, y1 = extent(ax, A, B); scalebar(ax, x1, y1, 250)
        ax.set_title(f"{name}: {len(A)} CD4, {len(B)} CD8 T cells")
        ax = fig.add_subplot(gs[r, 1]); tags.append((ax, "abcd"[2 * r + 1]))
        for (cx, cy), a_, n_ in zip(sxy, sa, sn):
            ax.add_patch(Rectangle((cx - SQ / 2 + 5, cy - SQ / 2 + 5), SQ - 10, SQ - 10, color=cmap(nrm(a_ / n_)), lw=0))
        extent(ax, A, B); ax.set_title(f"CD4 share in {len(sn)} squares of 200 px")
        rel = L - L[0]; prof[name] = np.r_[0, [max(rel[1 + 3 * (s - 1) + f] for f in range(3)) for s in range(1, 10)]]
        S = lf.SIGMAS; k = int(np.argmax(prof[name])); prof[name + "_hat"] = (S[k], prof[name][k])
    cax = fig.add_axes([.38, .045, .26, .016])
    cb = fig.colorbar(mpl.cm.ScalarMappable(nrm, cmap), cax=cax, orientation="horizontal", ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=6, length=2, pad=1.5); cb.outline.set_visible(False); cb.set_label("share of CD4 T cells in the square", fontsize=6.3, labelpad=2)
    leg = [mpl.lines.Line2D([], [], ls="", marker="o", ms=3, color=BLUE, label="CD4 T cell"), mpl.lines.Line2D([], [], ls="", marker="^", ms=3.4, color=ORANGE, label="CD8 T cell")]
    fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(.04, .025), ncol=2, frameon=False, fontsize=6.5, handletextpad=.2, columnspacing=1)
    ax = fig.add_subplot(gs[:, 2]); tags.append((ax, "e")); S = lf.SIGMAS
    for (img, name), col, mk in zip(CORES, ["#9a9a9a", INK], ["o", "s"]):
        ax.plot(S, prof[name], "-" + mk, color=col, ms=3, lw=1, mec="white", mew=.4, label=name.lower().replace(" core", ""))
        s_, v_ = prof[name + "_hat"]; ax.annotate(rf"$\hat\sigma$ = {s_:g}", (s_, v_), xytext=(4, 5), textcoords="offset points", fontsize=6.3, color=col)
    ax.axhline(0, color=MUTE, lw=.5); ax.set_xlabel(r"field strength $\sigma$"); ax.set_ylabel(r"log likelihood relative to $\sigma$ = 0")
    ax.legend(frameon=False, loc="lower left", fontsize=6.5); ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.set_title("Likelihood of the labels\n(best of the three ranges)")
    assert prof["Mixed core_hat"][1] < 2 and prof["Separated core_hat"][1] > 100
    tag_panels(fig, tags); save(fig, "figure_field_example")


# ------------------------------------------------------------------ signed asymmetry
def figure_asym_example():
    CORES = [("H017_A", "Balanced core"), ("H136_A", "More CD4 T cells")]
    fig = plt.figure(figsize=(6.5, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, .8], wspace=.42, left=.02, right=.99, top=.86, bottom=.17)
    tags = []; vals = []
    for j, (img, name) in enumerate(CORES):
        A, B, me = core(img); ka, kb, cA, cB = coverage(A, B); assert abs((cB - cA) - me.y) < 1e-6, (img, cB - cA, me.y)
        vals.append((name, len(A), len(B), cA, cB))
        ax = fig.add_subplot(gs[j]); tags.append((ax, "ab"[j])); W = 800.; P = np.r_[A, B]; t = cKDTree(P)
        x0, y0 = P.min(0); x1, y1 = P.max(0)
        cand = np.array([(u, v) for u in np.arange(x0 + W / 2, x1 - W / 2, 40) for v in np.arange(y0 + W / 2, y1 - W / 2, 40)])
        cx, cy = cand[np.argmax([len(t.query_ball_point(q, W / 2, p=np.inf)) for q in cand])]; wx, wy = cx - W / 2, cy - W / 2
        inn = lambda Z: (Z[:, 0] > wx) & (Z[:, 0] < wx + W) & (Z[:, 1] > wy) & (Z[:, 1] < wy + W)
        iA, iB = inn(A), inn(B)
        for p in B[iB][:: max(1, iB.sum() // 6)][:6]: ax.add_patch(Circle(p, RAD, fill=False, ec=MUTE, lw=.4, ls=(0, (2, 1.5))))
        ax.scatter(*A[iA & ka].T, s=9, c=BLUE, lw=0); ax.scatter(*A[iA & ~ka].T, s=9, facecolors="white", edgecolors=BLUE, lw=.7)
        ax.scatter(*B[iB & kb].T, s=12, c=ORANGE, marker="^", lw=0); ax.scatter(*B[iB & ~kb].T, s=12, marker="^", facecolors="white", edgecolors=ORANGE, lw=.7)
        ax.set(xlim=(wx, wx + W), ylim=(wy + W, wy), aspect="equal"); frame(ax)
        sb = 50 / UM_PER_PX_HCC; ax.plot([wx + W - 20 - sb, wx + W - 20], [wy + W + 25] * 2, color=INK, lw=1.2, clip_on=False, solid_capstyle="butt")
        ax.text(wx + W - 20 - sb / 2, wy + W + 50, "50 µm", ha="center", va="top", fontsize=6)
        ax.set_title(f"{name}\n{len(A)} CD4 and {len(B)} CD8 T cells")
    leg = [mpl.lines.Line2D([], [], ls="", marker="o", ms=3.4, color=BLUE, label="CD4, covered"),
           mpl.lines.Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=BLUE, label="CD4, not covered"),
           mpl.lines.Line2D([], [], ls="", marker="^", ms=3.8, color=ORANGE, label="CD8, covered"),
           mpl.lines.Line2D([], [], ls="", marker="^", ms=3.8, mfc="white", mec=ORANGE, label="CD8, not covered"),
           mpl.lines.Line2D([], [], ls=(0, (2, 1.5)), color=MUTE, lw=.6, label="30 px around a CD8 T cell")]
    fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(.02, 0), ncol=5, frameon=False, fontsize=6.3, handletextpad=.2, columnspacing=.9)
    ax = fig.add_subplot(gs[2]); tags.append((ax, "c")); w = .34
    for i, (name, nA, nB, cA, cB) in enumerate(vals):
        ax.bar(i - w / 2, cA, w * .92, color=BLUE); ax.bar(i + w / 2, cB, w * .92, color=ORANGE)
        ax.text(i - w / 2, cA + 1.5, f"{cA:.0f}", ha="center", fontsize=6.3); ax.text(i + w / 2, cB + 1.5, f"{cB:.0f}", ha="center", fontsize=6.3)
        y = cB - cA; ax.text(i, max(cA, cB) + 11, rf"$Y$ = {'+' if y > 0 else MINUS}{abs(y):.1f}", ha="center", fontsize=6.5, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["balanced", "more CD4"]); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100); ax.set_ylabel("cells covered at 30 px (%)"); ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=BLUE, label=r"$C^{A}$: CD4 with a CD8 neighbor"), Rectangle((0, 0), 1, 1, color=ORANGE, label=r"$C^{B}$: CD8 with a CD4 neighbor")],
              frameon=False, fontsize=6, loc="upper left", handlelength=1, borderaxespad=0)
    ax.set_title("Coverages and signed asymmetry\n(whole core)")
    assert abs(vals[0][4] - vals[0][3]) < 2 and vals[1][4] - vals[1][3] > 20
    tag_panels(fig, tags); save(fig, "figure_asym_example")
    return vals


def shuffled_asymmetry(img, reps=999, seed=1):
    """Signed asymmetry when the CD4/CD8 labels are permuted over the same cell positions (caption of fig:asym_example)."""
    A, B, me = core(img); P = np.r_[A, B]; lab = np.r_[np.ones(len(A), bool), np.zeros(len(B), bool)]; rng = np.random.default_rng(seed)
    def Y(l): return 100 * ((cKDTree(P[l]).query(P[~l])[0] <= RAD).mean() - (cKDTree(P[~l]).query(P[l])[0] <= RAD).mean())
    ys = np.array([Y(rng.permutation(lab)) for _ in range(reps)]); return Y(lab), ys.mean(), *np.percentile(ys, [2.5, 97.5])


if __name__ == "__main__":
    sh = shuffled_asymmetry("H136_A"); print("H136_A observed %.1f, shuffled mean %.1f, 95%% range %.1f to %.1f" % sh)
    assert round(sh[0], 1) == 23.4 and round(sh[1]) == 32 and (round(sh[2]), round(sh[3])) == (28, 37)
    figure_field_example(); print(figure_asym_example())
