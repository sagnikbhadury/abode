"""Pipeline, simulation and cohort figures of the SDSI manuscript (19 Dec 2026; figure review 19 Dec 2026).

figure1_pipeline   one public HCC core (H036_A) from cells to features, then the HCC cohort and the ABODE decomposition
figure3_simulation calibration coverage and rejection rates in the design scenarios
figure5_cohorts    decompositions in the three cohorts, and all CRC pairs

Only public HCC cells are drawn as single images. Pancreatic data enter as group-level estimates only.
Every plotted number is read from revision_outputs/ or the local inputs of the fits; asserts tie them to the reported values.
The shared style (fonts, colours, panel tags) is also imported by figures.py.
"""
import sys, re, glob; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; FIG = R / "manuscript/sdsi/figures"; OUT = R / "revision_outputs/sdsi"
REAL = Path("work/real")
sys.path[:0] = [str(HERE.parent / "label_field")]
import label_field as lf

# meaning-bound colours: organization blue, abundance-related orange, total ink; CD4 blue dots, CD8 orange triangles
BLUE, ORANGE, INK, MUTE, GRID, BAND = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4", "#efefef"
LIGHTBLUE = "#9cc7f2"
# colours for categories that carry neither meaning (groups, methods); none is blue or orange
AQUA, YELLOW, MAGENTA, PURPLE, GREY = "#00b894", "#e0a100", "#d9619b", "#7b4fb3", "#8c8c8c"
mpl.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.edgecolor": MUTE, "axes.linewidth": .6, "xtick.color": MUTE, "ytick.color": MUTE,
                     "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 7.5, "axes.titlelocation": "left", "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
PART = (("Total", "D_total", INK, "D"), ("Abundance-related", "D_ab", ORANGE, "o"), ("Organization", "D_org", BLUE, "s"))
UM_PER_PX_HCC = 0.377442
TAGSIZE = 8.5
MINUS = "\u2212"


def save(f, n):
    f.savefig(FIG / f"{n}.pdf", bbox_inches="tight", pad_inches=.02); f.savefig(FIG / f"{n}.png", dpi=600, bbox_inches="tight", pad_inches=.02)
    w, h = f.get_size_inches(); plt.close(f); print("wrote", n)


def tag_panels(fig, pairs):
    """Bold lower-case tag at the left edge of each panel (y label included), level with the top of its title.
    A title that would collide with the tag is moved to the right of it."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    for ax, s in pairs:
        t = ax._left_title if ax._left_title.get_text() else ax.title
        ab = ax.get_window_extent(r); yb = ax.yaxis.get_tightbbox(r); x0 = min(ab.x0, yb.x0) if yb is not None else ab.x0
        tb = t.get_window_extent(r) if t.get_text() else ab
        k = fig.text(*inv.transform((x0, tb.y1)), s, fontsize=TAGSIZE, fontweight="bold", ha="left", va="top")
        kb = k.get_window_extent(r)
        if t.get_text() and kb.x1 + 3 > tb.x0: t.set_x(t.get_position()[0] + (kb.x1 + 4 - tb.x0) / ab.width)


def est(path, analysis, q):
    d = pd.read_csv(path); r = d[(d.analysis == analysis) & (d.quantity == q)]; assert len(r) == 1, (path, analysis, q); r = r.iloc[0]
    return r["mean"], r["lo"], r["hi"]


def forest(ax, rows, unit, ms=4.2):
    """rows: list of (label, path, analysis); three parts per row, offset vertically."""
    ax.axvline(0, color=MUTE, lw=.6, zorder=0); yt = []
    for i, (lab, path, an) in enumerate(rows):
        y0 = len(rows) - 1 - i; yt.append(y0)
        for k, (nm, q, c, mk) in enumerate(PART):
            m, lo, hi = est(path, an, q); y = y0 + .24 - .24 * k
            ax.plot([lo, hi], [y, y], color=c, lw=1.3, solid_capstyle="butt"); ax.plot(m, y, mk, color=c, ms=ms, mec="white", mew=.5, zorder=3)
    ax.set_yticks(yt); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-.6, len(rows) - .4); ax.tick_params(axis="y", length=0)
    ax.set_xlabel(unit); ax.grid(axis="x", color=GRID, lw=.5); ax.set_axisbelow(True)


def part_handles(ms=4):
    return [mpl.lines.Line2D([], [], color=c, marker=mk, ms=ms, mec="white", mew=.5, lw=1.3, label=nm) for nm, _, c, mk in PART]


def frame(ax):
    ax.set(xticks=[], yticks=[])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(GRID)


# ---------------------------------------------------------------- Figure 1: pipeline
def figure1():
    IMG = "H036_A"; SQ = 200.; RAD = 30.
    cells = pd.read_csv(R / "data/HCC_CD4_CD8_reindexed.csv"); c = cells[cells.img == IMG]
    A = c[c.type == "CD4 T cell"][["X", "Y"]].to_numpy(); B = c[c.type == "CD8 T cell"][["X", "Y"]].to_numpy()
    asym = pd.read_csv(REAL / "asym_hcc.csv"); a30 = asym[asym.radius == 30]; me = a30[a30.img == IMG].iloc[0]
    assert (len(A), len(B)) == (me.na, me.nb), "cell counts differ from the fitted inputs"
    covA = 100 * (cKDTree(B).query(A)[0] <= RAD).mean(); covB = 100 * (cKDTree(A).query(B)[0] <= RAD).mean()
    assert abs((covB - covA) - me.y) < 1e-6, (covB - covA, me.y)      # Y = C_B - C_A as fitted
    fld = pd.read_csv(REAL / "field_hcc.csv"); fi = fld[fld.img == IMG].iloc[0]; L = fi[[f"l{k}" for k in range(1, 29)]].to_numpy(float)
    # squares on the grid of the fit (origin 0, side 200 px); the Laplace values of the weakest fields must agree with the fitted table
    P = np.r_[A, B]; lab = np.r_[np.ones(len(A)), np.zeros(len(B))]
    sxy, sa, sn = lf.quadrats(P[:, 0], P[:, 1], lab, SQ); assert len(sn) == 237
    lap = lf.laplace(sa, sn, lf.covariances(sxy)[:4])[0]
    assert np.allclose(lap - lap[0], L[:4] - L[0], atol=.1), (lap - lap[0], L[:4] - L[0])

    fig = plt.figure(figsize=(6.5, 5.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.0], hspace=.62, left=.06, right=.99, top=.93, bottom=.08)
    top = gs[0].subgridspec(1, 4, wspace=.62, width_ratios=[1, 1, .95, 1]); bot = gs[1].subgridspec(1, 3, wspace=.5, width_ratios=[1, 1, 1.15])
    x0, y0 = np.minimum(A.min(0), B.min(0)); x1, y1 = np.maximum(A.max(0), B.max(0)); pad = 40; tags = []

    # (a) cells
    ax = fig.add_subplot(top[0]); tags.append((ax, "a"))
    ax.scatter(*A.T, s=1.5, c=BLUE, lw=0, label=f"CD4 T cell ({len(A)})"); ax.scatter(*B.T, s=2.3, c=ORANGE, marker="^", lw=0, label=f"CD8 T cell ({len(B)})")
    ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y1 + pad, y0 - pad), aspect="equal"); frame(ax)
    sb = 250 / UM_PER_PX_HCC; ax.plot([x1 - sb, x1], [y1 + pad * .2] * 2, color=INK, lw=1.2, clip_on=False, solid_capstyle="butt")
    ax.text(x1 - sb / 2, y1 + pad * .2 + 40, "250 µm", ha="center", va="top", fontsize=6)
    ax.set_title("Segmented cells\none HCC core")
    ax.legend(loc="upper left", bbox_to_anchor=(-.03, -.11), ncol=1, frameon=False, markerscale=3, handletextpad=.1, fontsize=6.3, borderaxespad=0, labelspacing=.3)

    # (b) squares coloured by CD4 share, on the grid of the fit
    ax = fig.add_subplot(top[1]); tags.append((ax, "b"))
    cmap = LinearSegmentedColormap.from_list("d", [ORANGE, "#d9d9d9", BLUE]); nrm = Normalize(0, 1)
    for (cx, cy), a_, n_ in zip(sxy, sa, sn):
        ax.add_patch(Rectangle((cx - SQ / 2 + 5, cy - SQ / 2 + 5), SQ - 10, SQ - 10, color=cmap(nrm(a_ / n_)), lw=0))
    ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y1 + pad, y0 - pad), aspect="equal"); frame(ax)
    ax.set_title(f"Regional separation\n{len(sn)} squares of 200 px")
    cax = ax.inset_axes([.08, -.1, .84, .045]); cb = fig.colorbar(mpl.cm.ScalarMappable(nrm, cmap), cax=cax, orientation="horizontal", ticks=[0, .5, 1])
    cb.ax.tick_params(labelsize=6, length=2, pad=1.5); cb.outline.set_visible(False); cb.ax.set_xticklabels(["0", "0.5", "1"])
    cb.set_label("share of CD4 T cells in the square", fontsize=6.3, labelpad=2)

    # (c) field likelihood over the grid
    ax = fig.add_subplot(top[2]); tags.append((ax, "c")); S = lf.SIGMAS; rel = L - L[0]
    for f, (phi, col, mk) in enumerate(zip(lf.PHIS, ["#b3b3b3", "#6e6e6e", INK], ["o", "s", "^"])):
        ax.plot(S, np.r_[0, [rel[1 + 3 * (s - 1) + f] for s in range(1, 10)]], "-" + mk, color=col, ms=2.4, lw=.9, mec="white", mew=.3, label=f"range {int(phi)} px")
    ax.axhline(0, color=MUTE, lw=.5); ax.set_xlabel(r"field strength $\sigma$", labelpad=1.5); ax.set_ylabel("log likelihood,\n" + r"relative to $\sigma$ = 0", labelpad=1)
    ax.set_ylim(-80, 40); ax.legend(frameon=False, fontsize=6, loc="lower left", handlelength=1.6, borderaxespad=.2, labelspacing=.25); ax.set_box_aspect(1)
    ax.set_title("Regional separation\nlikelihood of the labels"); ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)

    # (d) directional proximity in a window
    ax = fig.add_subplot(top[3]); tags.append((ax, "d")); W = 1100.; t = cKDTree(P)
    cand = np.array([(u, v) for u in np.arange(x0 + W / 2, x1 - W / 2, 50) for v in np.arange(y0 + W / 2, y1 - W / 2, 50)])
    cx, cy = cand[np.argmax([len(t.query_ball_point(q, W / 2, p=np.inf)) for q in cand])]; wx, wy = cx - W / 2, cy - W / 2
    inA = (A[:, 0] > wx) & (A[:, 0] < wx + W) & (A[:, 1] > wy) & (A[:, 1] < wy + W); inB = (B[:, 0] > wx) & (B[:, 0] < wx + W) & (B[:, 1] > wy) & (B[:, 1] < wy + W)
    ka = cKDTree(B).query(A)[0] <= RAD; kb = cKDTree(A).query(B)[0] <= RAD
    ax.scatter(*A[inA & ka].T, s=7, c=BLUE, lw=0); ax.scatter(*A[inA & ~ka].T, s=7, facecolors="white", edgecolors=BLUE, lw=.6)
    ax.scatter(*B[inB & kb].T, s=9, c=ORANGE, marker="^", lw=0); ax.scatter(*B[inB & ~kb].T, s=9, marker="^", facecolors="white", edgecolors=ORANGE, lw=.6)
    ax.set(xlim=(wx, wx + W), ylim=(wy + W, wy), aspect="equal"); frame(ax)
    ax.set_title("Signed asymmetry\nneighbor within 30 px")
    sb = 80 / UM_PER_PX_HCC; ax.plot([wx + W - sb - 30, wx + W - 30], [wy + W + 35] * 2, color=INK, lw=1.2, clip_on=False, solid_capstyle="butt")
    ax.text(wx + W - sb / 2 - 30, wy + W + 75, "80 µm", ha="center", va="top", fontsize=6)
    ax.text(0, -.15, f"whole core: {covA:.0f}% of CD4 and\n{covB:.0f}% of CD8 T cells covered,\nsigned asymmetry {covB - covA:+.1f} points",
            transform=ax.transAxes, va="top", fontsize=6.3, linespacing=1.3)


    # bottom: cohort level
    d = fld[["img", "m1", "m2", "x"]].merge(a30[["img", "y"]], on="img"); assert len(d) == 237
    g1, g0 = d[d.x == 1], d[d.x == 0]; assert (len(g1), len(g0)) == (46, 191)
    ax = fig.add_subplot(bot[0]); tags.append((ax, "e"))
    ax.scatter(g0.m1, g0.m2, s=6, facecolors="none", edgecolors=GREY, lw=.5, label=f"no emboli ({len(g0)})")
    ax.scatter(g1.m1, g1.m2, s=7, c=AQUA, lw=0, label=f"emboli ({len(g1)})")
    ax.set_xlabel("log total, $M_1$"); ax.set_ylabel("log ratio of CD4 to CD8, $M_2$"); ax.set_title(f"Abundance of the {len(d)} cores")
    ax.legend(frameon=False, loc="lower center", ncol=2, handletextpad=.1, borderaxespad=.2, columnspacing=.8); ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.set_ylim(-4.2, 3.2)

    ax = fig.add_subplot(bot[1]); tags.append((ax, "f"))
    ax.scatter(g0.m2, g0.y, s=6, facecolors="none", edgecolors=GREY, lw=.5); ax.scatter(g1.m2, g1.y, s=7, c=AQUA, lw=0)
    r0 = d[d.img == IMG].iloc[0]; ax.scatter(r0.m2, r0.y, s=45, facecolors="none", edgecolors=INK, lw=.9)
    ax.annotate("core of a to d", (r0.m2, r0.y), (10, -16), textcoords="offset points", fontsize=6.3, arrowprops=dict(arrowstyle="-", color=INK, lw=.5, shrinkA=0, shrinkB=4))
    ax.axhline(0, color=MUTE, lw=.5); ax.set_xlabel("log ratio of CD4 to CD8, $M_2$"); ax.set_ylabel("signed asymmetry at 30 px (points)")
    ax.set_title("Feature and abundance"); ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)

    sub = bot[2].subgridspec(2, 1, hspace=1.25)
    for k, (path, unit, ttl) in enumerate([(OUT / "field_bayes_hcc.csv", "difference in $O$", "ABODE, emboli minus none\nregional separation"),
                                           (OUT / "asymmetry_bayes_hcc.csv", "difference (points)", "signed asymmetry at 30 px")]):
        ax = fig.add_subplot(sub[k]); forest(ax, [("", path, "hcc vascular tumour emboli")], unit); ax.set_yticks([]); ax.set_title(ttl)
        ax.spines["left"].set_visible(False)
        if k == 0: tags.append((ax, "g")); ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(.02))
        else:
            ax.legend(handles=part_handles(), frameon=False, loc="upper center", bbox_to_anchor=(.45, -.62), ncol=3, handlelength=1.3, columnspacing=.8, handletextpad=.3)
    gpos = fig.axes[-2].get_position(); top_y = min(a.get_position().y0 for a in fig.axes[:4])
    fig.add_artist(FancyArrowPatch((.5, top_y - .085), (.5, gpos.y1 + .075), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8, color=MUTE, lw=.8))
    fig.text(.512, (top_y - .085 + gpos.y1 + .075) / 2, f"repeat for every core of the cohort ({len(d)} HCC cores)", fontsize=6.5, color=MUTE, va="center")
    tag_panels(fig, tags)
    # arrows from the cells to the regional-separation steps, drawn in the gaps after layout
    r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    for i in (0, 1):
        a_, b_ = fig.axes[i], fig.axes[i + 1]; pa = a_.get_window_extent(r); yb = b_.yaxis.get_tightbbox(r); pb = b_.get_window_extent(r)
        xe = min(pb.x0, yb.x0) if yb is not None else pb.x0; ym = (pa.y0 + pa.y1) / 2
        (u0, v0), (u1, _) = inv.transform([(pa.x1 + 4, ym), (xe - 4, ym)])
        fig.add_artist(FancyArrowPatch((u0, v0), (u1, v0), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, color=MUTE, lw=.8))
    save(fig, "figure1_pipeline")


# ---------------------------------------------------------------- Figure 3: simulations
def read_cal(path):
    out, co = {}, None
    for line in open(path, encoding="utf8"):
        m = re.match(r"== (\w+)", line)
        if m: co = m.group(1); out[co] = {}; continue
        m = re.match(r"(\S+)\s+([0-9.]+)\s+(\d+)", line)
        if m and co: out[co][m.group(1)] = int(m.group(3))
    return out


# b[1..7] are the coefficients of eq. (2) in the order of the Stan programs: alpha, delta, beta1, beta2, beta3, theta1, theta2
PARNAME = {"b[1]": r"$\alpha$", "b[2]": r"$\delta$", "b[3]": r"$\beta_1$", "b[4]": r"$\beta_2$", "b[5]": r"$\beta_3$", "b[6]": r"$\theta_1$", "b[7]": r"$\theta_2$",
           "omega": r"$\omega$", "r": r"$r$", "w[1]": r"$w_1$", "w[2]": r"$w_2$", "kappa": r"$\kappa$", "D_org_fix": r"$\Delta_{\mathrm{org}}$"}


def figure3():
    cf = {**read_cal(OUT / "field_calibration.txt"), **read_cal(OUT / "field_calibration_hcc.txt")}
    ca = {**read_cal(OUT / "asymmetry_calibration.txt"), **read_cal(OUT / "asymmetry_calibration_hcc.txt")}
    assert cf["hcc"]["b[2]"] == 192 and ca["hcc"]["D_org_fix"] == 167, "calibration files differ from the reported values"
    assert (cf["panc"]["b[2]"], cf["crc"]["b[2]"], cf["panc"]["D_org_fix"], cf["crc"]["D_org_fix"], cf["hcc"]["D_org_fix"]) == (180, 178, 178, 178, 185)
    assert (ca["panc"]["D_org_fix"], ca["crc"]["D_org_fix"], ca["hcc"]["b[2]"]) == (177, 184, 167)
    SC = ["random", "smooth", "exclusion", "mediated", "crossed", "change", "excl_change"]; RN = ["i", "ii", "iii", "iv", "v", "vi", "vii"]
    ff = pd.read_csv(OUT / "field_false_positive.csv"); fa = pd.read_csv(OUT / "asymmetry_false_positive.csv")
    cd = pd.read_csv(R / "revision_outputs/label_field/confirm_design_500.csv")
    rt = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "revision_outputs/label_field/r_tools/r_tools_shard*.csv")))])
    rt = rt.drop_duplicates(["cohort", "scenario", "rep"])
    # tie to the tables in the text
    chk = lambda co, sc: (cd[(cd.cohort == co) & (cd.scenario == sc)]["field:total"] < .05).mean()
    assert round(chk("panc", "exclusion"), 2) == .22 and round(chk("crc", "exclusion"), 2) == .81
    sp = lambda co, sc, col: (rt[(rt.cohort == co) & (rt.scenario == sc)][col] < .05).mean()
    assert round(sp("panc", "random", "spicyr"), 2) == 1.0 and round(sp("crc", "exclusion", "sa_univ"), 2) == .62
    assert (cd[(cd.cohort == "crc") & (cd.scenario == "exclusion")]["field:linear"] < .05).sum() == 43
    assert ff[(ff.cohort == "panc") & (ff.scenario == "change")].eval("`n_0.975` / N").round(2).iloc[0] == .77
    assert fa[(fa.cohort == "panc") & (fa.scenario == "excl_change")][["bayes", "ols"]].values.tolist() == [[.65, .49]]

    fig = plt.figure(figsize=(6.5, 4.6)); gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=.5, left=.08, right=.995, top=.95, bottom=.15)
    top = gs[0].subgridspec(1, 2, wspace=.2); bot = gs[1].subgridspec(1, 2, wspace=.16)
    botl = bot[0].subgridspec(1, 2, wspace=.12); botr = bot[1].subgridspec(1, 2, wspace=.12); tags = []
    coh = {"panc": ("pancreas", INK, "o", INK), "crc": ("CRC", GREY, "s", GREY), "hcc": ("HCC", "white", "^", INK)}
    for j, (cal, ttl) in enumerate([(cf, "Calibration, regional separation"), (ca, "Calibration, signed asymmetry")]):
        ax = fig.add_subplot(top[j]); tags.append((ax, "ab"[j])); keys = [k for k in cal["panc"] if k in cal["hcc"]]
        ax.axhspan(168, 190, color=BAND, lw=0, zorder=0); ax.axhline(180, color=MUTE, lw=.6, ls=":")
        for i, co in enumerate(["panc", "crc", "hcc"]):
            nm, fc, mk, ec = coh[co]; v = [cal[co][k] for k in keys]
            ax.plot(np.arange(len(keys)) + (i - 1) * .22, v, mk, mfc=fc, mec=ec, mew=.6, ms=3.6, label=nm, ls="none")
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([PARNAME[k] for k in keys], fontsize=7); ax.tick_params(axis="x", length=0)
        ax.set_ylim(160, 197); ax.set_xlim(-.6, len(keys) - .4)
        if j == 0: ax.set_ylabel("90% intervals that contain\nthe true value (of 200)")
        else: ax.set_yticklabels([])
        ax.set_title(ttl); ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True)
        if j == 0: ax.legend(frameon=False, ncol=3, loc="upper left", handletextpad=.1, columnspacing=1, borderaxespad=.2)

    MF = [("ABODE", BLUE, "o", "-"), ("plug-in $O$, no adjustment", GREY, "s", "--"), ("plug-in $O$, linear adjustment", AQUA, "D", "-"),
          ("plug-in $O$, with interactions", YELLOW, "v", "-"), ("spicyR", MAGENTA, "^", "-"), ("SpaceANOVA", PURPLE, "P", "-")]
    MA = [("ABODE", BLUE, "o", "-"), ("least squares, linear model", AQUA, "D", "-")]
    sty = dict(ms=3.3, lw=.9, mec="white", mew=.4); x = np.arange(7); first = []
    for j, co in enumerate(["panc", "crc"]):
        ax = fig.add_subplot(botl[j]); first.append(ax)
        ab = [ff[(ff.cohort == co) & (ff.scenario == s)].eval("`n_0.975` / N").iloc[0] for s in SC]
        ys = [ab, [chk(co, s) for s in SC], [(cd[(cd.cohort == co) & (cd.scenario == s)]["field:linear"] < .05).mean() for s in SC],
              [(cd[(cd.cohort == co) & (cd.scenario == s)]["field:inter"] < .05).mean() for s in SC], [sp(co, s, "spicyr") for s in SC], [sp(co, s, "sa_univ") for s in SC]]
        for (n, c, m, ls), y in reversed(list(zip(MF, ys))): ax.plot(x, y, ls, marker=m, color=c, label=n, zorder=3 if n == "ABODE" else 2, **sty)
        ax.axvspan(4.5, 6.5, color=BAND, lw=0, zorder=0); ax.axhline(.05, color=MUTE, lw=.6, ls=":")
        ax.set_xticks(x); ax.set_xticklabels(RN, fontsize=6.3); ax.set_ylim(-.03, 1.03); ax.set_xlim(-.5, 6.5); ax.tick_params(axis="x", length=0)
        ax.set_title("Regional separation\nPancreas" if j == 0 else "\nCRC"); ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True)
        ax.set_xlabel("scenario", labelpad=1.5)
        if j == 0: ax.set_ylabel("rejection rate"); tags.append((ax, "c"))
        else: ax.set_yticklabels([])
    h, l = first[0].get_legend_handles_labels()
    first[0].legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(-.32, -.27), ncol=2, frameon=False, handletextpad=.3, columnspacing=1, handlelength=2.2, labelspacing=.35)
    for j, co in enumerate(["panc", "crc"]):
        ax = fig.add_subplot(botr[j]); sub = fa[fa.cohort == co].set_index("scenario").loc[SC]
        for (n, c, m, ls), col in reversed(list(zip(MA, ["bayes", "ols"]))): ax.plot(x, sub[col].to_numpy(), ls, marker=m, color=c, label=n, zorder=3 if n == "ABODE" else 2, **sty)
        for i in np.flatnonzero(sub.truth.to_numpy() != 0): ax.axvspan(i - .5, i + .5, color=BAND, lw=0, zorder=0)
        ax.axhline(.05, color=MUTE, lw=.6, ls=":")
        ax.set_xticks(x); ax.set_xticklabels(RN, fontsize=6.3); ax.set_ylim(-.03, 1.03); ax.set_xlim(-.5, 6.5); ax.tick_params(axis="x", length=0)
        ax.set_title("Signed asymmetry\nPancreas" if j == 0 else "\nCRC"); ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True)
        ax.set_xlabel("scenario", labelpad=1.5)
        if j == 0:
            tags.append((ax, "d")); h, l = ax.get_legend_handles_labels()
            ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(-.08, -.27), ncol=1, frameon=False, handletextpad=.3, handlelength=2.2, labelspacing=.35)
        else: ax.set_yticklabels([])
    tag_panels(fig, tags)
    save(fig, "figure3_simulation")


# ---------------------------------------------------------------- Figure 5: cohorts
def figure5():
    fig = plt.figure(figsize=(6.5, 4.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=.55, wspace=.2, left=.135, right=.99, top=.9, bottom=.08)
    rows_f = [(f"Pancreas\nPDAC {MINUS} IPMN", OUT / "field_bayes.csv", "panc main"), (f"CRC\nDII {MINUS} CLR", OUT / "field_bayes.csv", "crc B cells | CD163+ macros"),
              (f"HCC\nemboli {MINUS} none", OUT / "field_bayes_hcc.csv", "hcc vascular tumour emboli"), (f"HCC\ncirrhosis {MINUS} none", OUT / "field_bayes_hcc.csv", "hcc cirrhosis")]
    rows_a = [(l, Path(str(p).replace("field_bayes", "asymmetry_bayes")), a) for l, p, a in rows_f]
    assert abs(est(OUT / "field_bayes.csv", "panc main", "D_org")[0] + .0651) < 1e-3 and abs(est(OUT / "asymmetry_bayes.csv", "panc main", "D_ab")[0] - 38.9) < .05
    assert abs(est(OUT / "field_bayes.csv", "crc B cells | CD163+ macros", "D_org")[0] + .028) < 5e-4 and abs(est(OUT / "asymmetry_bayes.csv", "crc B cells | CD163+ macros", "D_total")[0] + 17.4) < .05
    assert abs(est(OUT / "field_bayes_hcc.csv", "hcc cirrhosis", "D_ab")[0] + .010) < 5e-4 and abs(est(OUT / "asymmetry_bayes_hcc.csv", "hcc cirrhosis", "D_total")[0] + 5.4) < .05
    tags = []
    ax = fig.add_subplot(gs[0, 0]); forest(ax, rows_f, "difference in regional separation $O$"); ax.set_title("Regional separation"); tags.append((ax, "a"))
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(.05))
    ax2 = fig.add_subplot(gs[0, 1]); forest(ax2, rows_a, "difference in signed asymmetry (points)"); ax2.set_yticklabels([]); ax2.set_title("Signed asymmetry at 30 px"); tags.append((ax2, "b"))
    fig.legend(handles=part_handles(), frameon=False, loc="lower center", bbox_to_anchor=(.595, .955), ncol=3, handlelength=1.6, columnspacing=1.4)
    for a_ in (ax, ax2):
        for yl in np.arange(.5, 3.5): a_.axhline(yl, color=GRID, lw=.5, zorder=0)

    for j, (path, unit, ttl) in enumerate([(OUT / "field_bayes.csv", "organization difference in $O$", "CRC, all pairs: regional separation"),
                                           (OUT / "asymmetry_bayes.csv", "organization difference (points)", "CRC, all pairs: signed asymmetry")]):
        d = pd.read_csv(path); d = d[d.analysis.str.startswith("crc ") & (d.quantity == "D_org")].copy()
        if j == 1: d = d[~d.analysis.str.contains("radius|>=|set|prior")]
        assert len(d) == (74, 118)[j]
        d = d.sort_values("mean").reset_index(drop=True); hit = d.analysis == "crc B cells | CD163+ macros"
        ax = fig.add_subplot(gs[1, j]); x = np.arange(len(d))
        ax.vlines(x, d.lo, d.hi, color=LIGHTBLUE, lw=.7); ax.plot(x, d["mean"], "s", color=BLUE, ms=1.6, mew=0)
        ax.vlines(x[hit], d.lo[hit], d.hi[hit], color=INK, lw=1.1); ax.plot(x[hit], d["mean"][hit], "s", color=INK, ms=3)
        ax.annotate("B cells with CD163$^+$ macrophages", (x[hit][0], d.lo[hit].iloc[0]), (8, -10), textcoords="offset points", ha="left", va="top", fontsize=6.3,
                    bbox=dict(boxstyle="square,pad=.15", fc="white", ec="none", alpha=.85), arrowprops=dict(arrowstyle="-", color=INK, lw=.5, shrinkA=0, shrinkB=1))
        ax.axhline(0, color=MUTE, lw=.6); ax.set_xticks([]); ax.set_xlim(-2, len(d) + 1)
        ax.set_xlabel(f"{len(d)} pairs of cell types, ordered by estimate"); ax.set_ylabel(unit)
        qmin = d.q.min(); assert round(qmin, 2) == (.85, 1.0)[j]
        ax.set_title(ttl); ax.text(1, .03, f"smallest $q$ = {qmin:.2f}", transform=ax.transAxes, ha="right", fontsize=6.3, color=MUTE)
        ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True); ax.spines["bottom"].set_visible(False); tags.append((ax, "cd"[j]))
        print(ttl, len(d), "pairs, smallest q", round(qmin, 3))
    tag_panels(fig, tags)
    save(fig, "figure5_cohorts")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["1", "3", "5"]: {"1": figure1, "3": figure3, "5": figure5}[f]()
