"""Inputs for the real-data fits. Results are not shown here. All files are local (patient data): work/real
  real_inputs.py asym            signed asymmetry tables: pancreas CD4-CD8 and all CRC pairs, radii 10-50 (from the asymmetry project, read only)
  real_inputs.py check           field inputs of the two main pairs must equal those of the simulation code (no likelihood is computed)
  real_inputs.py field <workers> likelihood tables of the pancreas pair and of every eligible CRC pair; LOCKED until the false-positive check of the field model is scored"""
import os, sys; sys.dont_write_bytecode = True
import tables as T, numpy as np, pandas as pd, cohort_design_study as cd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
O = Path("work/real"); R = cd.ROOT; A = R.parent / "asymmetry project"; GATE = R / "revision_outputs/sdsi/field_false_positive.csv"; _C = {}

def cells(co):
    if co not in _C: f = cd.COH[co][0]; c = pd.read_csv(R / "data" / f, usecols=["patient", "img", "X", "Y", "type"]); _C[co] = {k: d for k, d in c.groupby(["patient", "img"])}
    return _C[co]

def asym():
    """pancreas: computed from the cell positions and checked at 30 px against the corrected table; CRC: stored values, with the main pair recomputed as a check"""
    from asymmetry_labels import asym as f
    out = []; e = set(pd.read_csv(R / "revision_outputs/panc_primary_pair_table.csv").img); p = pd.read_csv(A / "revision_outputs/pancreatic_corrected_pair_table.csv"); p = p[(p.cell_a == "CD4 T cell") & (p.cell_b == "CD8 T cell") & (p.count_a > 0) & (p.count_b > 0)]; c = cells("panc"); worst = 0.
    for r in p.itertuples():
        d = c[(r.patient, r.img)]; d = d[d.type.isin(["CD4 T cell", "CD8 T cell"])]; xy = d[["X", "Y"]].to_numpy(float); s = (d.type == "CD4 T cell").to_numpy(); assert s.sum() == r.count_a and (~s).sum() == r.count_b
        for q in (10, 20, 30, 40, 50):
            y = f(xy, s, float(q)); out.append(("panc", q, "CD4 T cell", "CD8 T cell", r.img, r.patient, int(r.pathology), r.count_a, r.count_b, y, r.img in e))
            if q == 30: worst = max(worst, abs(y - r.asymmetry_signed))
    D = pd.DataFrame(out, columns=["cohort", "radius", "a", "b", "img", "patient", "x", "na", "nb", "y", "set75"]); assert worst < 1e-8
    print("pancreas images", len(p), "patients", p.patient.nunique(), "| largest difference from the corrected table", worst, "| regional separation set", int(D[D.radius == 30].set75.sum())); worst = 0.; n = 0; C = cells("crc")
    t = pd.read_csv(A / "legacy_results/CRC_sensitivity_analysis/threshold_30um/decomposition_data.csv"); t = t[(t.count_a > 0) & (t.count_b > 0)]; t["img"] = t.obs_id.str.split("_", n=1).str[1]
    for r in t[t.cell_pair.str.contains("CD163") & t.cell_pair.str.contains("B cell")].itertuples():
        d = C[(r.patient, r.img)]; d = d[d.type.isin([r.cell_a, r.cell_b])]; n += 1; worst = max(worst, abs(f(d[["X", "Y"]].to_numpy(float), (d.type == r.cell_a).to_numpy()) - r.asymmetry_signed))
    print("CRC main pair recomputed:", n, "images, largest difference", worst); assert worst < 1e-8
    D = pd.concat([D, pd.DataFrame(dict(cohort="crc", radius=30, a=t.cell_a, b=t.cell_b, img=t.img, patient=t.patient, x=t.pathology.astype(int), na=t.count_a, nb=t.count_b, y=t.asymmetry_signed, set75=False))]); D.to_csv(O / "asym.csv", index=False)

def asym_hcc():
    """HCC CD4-CD8 signed asymmetry from the cell positions at radii 10-50 units (18 Dec 2026). Writes the table only; nothing is summarised here."""
    from asymmetry_labels import asym as f
    t = pd.read_csv(R / "revision_outputs/hcc_primary_pair_table.csv"); c = cells("hcc"); out = []
    for r in t.itertuples():
        d = c[(r.patient, r.img)]; d = d[d.type.isin(["CD4 T cell", "CD8 T cell"])]; xy = d[["X", "Y"]].to_numpy(float); s = (d.type == "CD4 T cell").to_numpy(); assert s.sum() == r.count_a and (~s).sum() == r.count_b
        for q in (10, 20, 30, 40, 50): out.append(("hcc", q, "CD4 T cell", "CD8 T cell", r.img, r.patient, int(r.pathology), int(r.cirrhosis), r.count_a, r.count_b, f(xy, s, float(q))))
    pd.DataFrame(out, columns=["cohort", "radius", "a", "b", "img", "patient", "x", "cirrhosis", "na", "nb", "y"]).to_csv(O / "asym_hcc.csv", index=False); print("HCC asymmetry table written:", len(t), "images x 5 radii")

def inp(co, p, i, a, b):
    d = cells(co)[(p, i)]; d = d[d.type.isin([a, b])]; S = cd.SQ.get(co, 100.); u, q = np.unique(np.floor(d[["X", "Y"]].to_numpy(float) / S), axis=0, return_inverse=True); q = q.ravel(); s = (d.type == a).to_numpy()
    return (u + .5) * S, np.bincount(q, weights=s).astype(float), np.bincount(q).astype(float)

def pairs(co):
    t = pd.read_csv(R / f"revision_outputs/{co}_primary_pair_table.csv"); g = t.groupby(["cell_a", "cell_b", "pathology"]).size().unstack(fill_value=0); return t, [k for k, r in g.iterrows() if r.min() >= 10]

def one(j):
    co, k, p, i, a, b, n = j; xy, y, m = inp(co, p, i, a, b); rng = np.random.default_rng([2029, list(cd.COH).index(co), k, n]); r = T.table(y, m, T.Geo(xy), rng); N, NA = m.sum(), y.sum(); z = r[0]
    return (co, k, a, b, p, i, np.log1p(N), np.log((NA + .5) / (N - NA + .5)), N, NA, np.isin(z[:, 3], (1, 2)).mean(), r[1], bool(r[2])) + tuple(z[:, 0])

if __name__ == "__main__":
    O.mkdir(exist_ok=True); m = sys.argv[1]
    if m == "asym": asym()
    if m == "asym_hcc": asym_hcc()
    if m == "check":
        for co in cd.COH:
            t, P = pairs(co); a, b = cd.COH[co][1:]; s = t[(t.cell_a == a) & (t.cell_b == b)].reset_index(drop=True); ims = cd.cohort(co)[3]; assert len(s) == len(ims)
            for r, im in zip(s.itertuples(), ims):
                xy, y, n = inp(co, r.patient, r.img, a, b); assert np.array_equal(xy, im["xy"]) and np.array_equal(n, np.bincount(im["q"])) and y.sum() == im["na"] == r.count_a
            print(co, "pairs with at least 10 images per group:", len(P), "| main pair inputs identical for", len(ims), "images")
    if m == "field":
        if not GATE.exists(): sys.exit("LOCKED: the false-positive check of the field model has not been scored")
        for co in cd.COH:
            f = O / f"field_{co}.csv"; t, P = pairs(co); J = [(co, k, r.patient, r.img, a, b, n) for k, (a, b) in enumerate(P) for n, r in enumerate(t[(t.cell_a == a) & (t.cell_b == b)].itertuples())]
            if f.exists(): continue
            if co == "hcc" and not (R / "revision_outputs/sdsi/field_calibration_hcc.txt").exists(): print("hcc LOCKED: HCC calibration not scored"); continue   # N9
            with ProcessPoolExecutor(int(sys.argv[2])) as ex: q = list(ex.map(one, J, chunksize=4))
            D = pd.DataFrame(q, columns=["cohort", "pair", "a", "b", "patient", "img", "m1", "m2", "n", "na", "smc", "smc_gap", "ep_ok"] + [f"l{i + 1}" for i in range(28)]); D = D.merge(t[["patient", "img", "cell_a", "cell_b", "pathology"] + (["cirrhosis"] if "cirrhosis" in t else [])].rename(columns=dict(cell_a="a", cell_b="b", pathology="x")), on=["patient", "img", "a", "b"]); assert len(D) == len(J); D.to_csv(f, index=False)
