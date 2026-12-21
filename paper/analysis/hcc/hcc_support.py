"""Support audit of the public HCC CODEX cohort (Qiu et al. 2024, Nat Cancer; Mendeley km2df7y256, CC BY 4.0). 2026-12-16.
Counts of cells and patients only: no arrangement statistic is computed, so the choice of contrast stays blind to it."""
from pathlib import Path
import numpy as np, pandas as pd
D = Path("data/HCC_CODEX/2023 CODEX HCC article dataset"); K = Path("work/hcc_min.pkl")
if K.exists(): c = pd.read_pickle(K)
else:
    c = pd.read_csv(D / "HCC_cells_clean.csv", usecols=["PatientID", "image_id", "X", "Y", "celltype_major"], dtype={"PatientID": str, "image_id": str, "celltype_major": "category"}); c.to_pickle(K)
c["PatientID"] = c.PatientID.str.replace(r"\.0$", "", regex=True); print("cells", len(c), "patients", c.PatientID.nunique(), "images", c.image_id.nunique(), "images per patient", c.groupby("PatientID").image_id.nunique().value_counts().to_dict())
m = pd.read_csv(D / "HCC_patient_meta.csv", dtype={"PatientID": str}); m["PatientID"] = m.PatientID.str.replace(r"\.0$", "", regex=True); print("meta rows", len(m), "unique", m.PatientID.nunique(), "matched", c.PatientID.drop_duplicates().isin(m.PatientID).sum()); m = m.drop_duplicates("PatientID").set_index("PatientID")
n = c.groupby(["PatientID", "celltype_major"], observed=True).size().unstack(fill_value=0); T = list(n)
def quads(a, b):
    d = c[c.celltype_major.isin([a, b])]; q = d.groupby(["PatientID", "image_id", (d.X // 100).astype(int), (d.Y // 100).astype(int)], observed=True).size(); return (q >= 3).groupby(level=0).sum()
R = []
for i, a in enumerate(T):
    for b in T[i + 1:]: k = (n[a] >= 10) & (n[b] >= 10); q = quads(a, b).reindex(n.index).fillna(0); R.append((a, b, int(k.sum()), int((k & (q >= 8)).sum())))
R = pd.DataFrame(R, columns=["a", "b", "both>=10", "eligible"]).sort_values("eligible", ascending=False); print(R.to_string(index=False)); print("pairs with >=200 eligible", (R.eligible >= 200).sum())
k = (n["CD4_T"] >= 10) & (n["CD8_T"] >= 10) & (quads("CD4_T", "CD8_T").reindex(n.index).fillna(0) >= 8); el = n.index[k]; print("CD4-CD8 eligible", len(el), "median CD4/CD8", n.loc[el, ["CD4_T", "CD8_T"]].median().tolist()); lr = np.log((n.CD4_T + .5) / (n.CD8_T + .5))
for v in ["Recurrence", "VascularTumorEmboli", "LiverCirrhosis", "HepatitisB", "Differentiation", "T", "TNM", "TumorNumber", "Gender", "cohort", "OS01"]: s = m[v].reindex(el); print(v, s.value_counts(dropna=False).to_dict(), "| median log CD4:CD8", lr.reindex(el).groupby(s).median().round(2).to_dict())
