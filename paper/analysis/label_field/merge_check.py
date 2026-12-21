"""Merged-paper check (2026-12-16): the CD4:CD8 shift and its survival association by image set, from the cleaned four-lineage labels used by both papers. Prints group-level results only."""
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
R = Path(__file__).resolve().parents[2]; A = R.parent / "asymmetry project"
c = pd.read_csv(R / "data/IPMN1_PDAC2_data_cleaned.csv", usecols=["patient", "img", "pathology", "type"] if "pathology" in pd.read_csv(R / "data/IPMN1_PDAC2_data_cleaned.csv", nrows=1) else ["patient", "img", "type"])
if "pathology" not in c: c["pathology"] = c.patient.astype(str).str.startswith("PDAC").astype(int)
c["pathology"] = c.patient.astype(str).str.startswith("PDAC").astype(int); c["patient"] = c.patient.replace({"PDAC_201": "PDAC_36"})
w = c.groupby(["patient", "img", "pathology", "type"]).size().unstack(fill_value=0).reset_index(); w["a"], w["b"] = w["CD4 T cell"], w["CD8 T cell"]; print("images", len(w))
e = pd.read_csv(R / "revision_outputs/panc_primary_pair_table.csv")[["img"]].assign(el=1); w = w.merge(e, how="left", on="img"); L = np.log((w.a + .5) / (w.b + .5)); w["lr"] = L
S = {"T cell images (>=20 T cells)": (w.a + w.b) >= 20, "both present": (w.a > 0) & (w.b > 0), "both >=10": (w.a >= 10) & (w.b >= 10), "75 eligible": w.el == 1, "both present, not eligible": (w.a > 0) & (w.b > 0) & (w.el != 1)}
def ols(y, d): r = sm.OLS(y, sm.add_constant(d.pathology.astype(float))).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.patient)[0]}, use_t=True); q = r.conf_int().iloc[1]; return f"{r.params.iloc[1]:.2f} ({q[0]:.2f},{q[1]:.2f}) p={r.pvalues.iloc[1]:.2g}"
for n, m in S.items():
    d = w[m]; g = d.groupby("pathology"); print(f"{n}: images {g.size().tolist()} patients {g.patient.nunique().tolist()} | median CD4 {g.a.median().tolist()} CD8 {g.b.median().tolist()} | log ratio {ols(d.lr, d)} | log CD4 {ols(np.log1p(d.a), d)} | log CD8 {ols(np.log1p(d.b), d)}")
p = pd.read_csv(A / "revision_outputs/pdac_clinical/pdac_clinical_patient_table.csv"); p["key"] = p.file_number.astype(str).str.extract(r"(\d+)")[0]; print("clinical patients", len(p), "deaths", int(p.died.sum()))
for n, m in S.items():
    d = w[m & (w.pathology == 1)].copy(); d["key"] = d.patient.str.extract(r"(\d+)")[0]; q = d.groupby("key").lr.mean().reset_index().merge(p[["key", "died", "os_months", "n1", "neoadjuvant"]], on="key"); z = (q.lr - q.lr.mean()) / q.lr.std()
    for lab, X in (("unadj", [z]), ("adj N", [z, q.n1])):
        o = pd.concat(X, axis=1).notna().all(axis=1); r = PHReg(q.os_months[o], np.column_stack([x[o] for x in X]), status=q.died[o], ties="efron").fit(); print(f"  OS {n} {lab}: n {o.sum()} deaths {int(q.died[o].sum())} HR {np.exp(r.params[0]):.2f} ({np.exp(r.params[0]-1.96*r.bse[0]):.2f},{np.exp(r.params[0]+1.96*r.bse[0]):.2f}) p={r.pvalues[0]:.3g}")
