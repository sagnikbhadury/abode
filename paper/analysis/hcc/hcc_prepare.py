"""HCC CODEX cohort (Qiu et al. 2024; Mendeley km2df7y256, CC BY 4.0) in the format of the pancreas and CRC inputs. 18 Dec 2026.
Main pair CD4-CD8 T cells; main contrast vascular tumour emboli (0 no, 1 yes); second contrast liver cirrhosis. Both fixed on 16 Dec before any arrangement result.
Eligibility as in hcc_support.py: at least 10 cells of each type and at least 8 squares of 100 units with at least 3 cells of the pair.
PatientID resembles a hospital number: it is replaced by a random index here, and the key is kept only in work/hcc (local, never published).
Writes data/HCC_CD4_CD8_reindexed.csv and revision_outputs/hcc_primary_pair_table.csv. Prints counts only."""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]; D = Path("data/HCC_CODEX/2023 CODEX HCC article dataset"); L = Path("work/hcc")
c = pd.read_pickle("work/hcc_min.pkl"); c["PatientID"] = c.PatientID.str.replace(r"\.0$", "", regex=True)
c = c[c.celltype_major.isin(["CD4_T", "CD8_T"])].copy(); c["type"] = c.celltype_major.map({"CD4_T": "CD4 T cell", "CD8_T": "CD8 T cell"}).astype(str)
m = pd.read_csv(D / "HCC_patient_meta.csv", dtype={"PatientID": str}); m["PatientID"] = m.PatientID.str.replace(r"\.0$", "", regex=True); m = m.drop_duplicates("PatientID").set_index("PatientID")
n = c.groupby(["PatientID", "image_id", "type"]).size().unstack(fill_value=0)
sq = c.groupby(["PatientID", "image_id", (c.X // 100).astype(int), (c.Y // 100).astype(int)]).size(); sq = (sq >= 3).groupby(level=[0, 1]).sum()
ok = n[(n["CD4 T cell"] >= 10) & (n["CD8 T cell"] >= 10) & (sq.reindex(n.index).fillna(0) >= 8)].reset_index()
ok = ok[ok.PatientID.isin(m.index)]; ok["vte"] = m.VascularTumorEmboli.reindex(ok.PatientID).to_numpy(); ok["cirrhosis"] = m.LiverCirrhosis.reindex(ok.PatientID).to_numpy(); ok = ok.dropna(subset=["vte"])
key = pd.DataFrame({"PatientID": ok.PatientID.drop_duplicates().to_numpy()}); key["patient"] = [f"H{k:03d}" for k in np.random.default_rng(20261218).permutation(len(key)) + 1]
key.to_csv(L / "id_key_local_only.csv", index=False); ok = ok.merge(key, on="PatientID"); ok = ok.sort_values(["patient", "image_id"]); ok["img"] = ok.patient + "_" + ok.groupby("patient").cumcount().map(lambda k: "AB"[k])
im = ok.set_index(["PatientID", "image_id"])
d = c.merge(ok[["PatientID", "image_id", "patient", "img", "vte", "cirrhosis"]], on=["PatientID", "image_id"])
d = d.rename(columns={"vte": "pathology"})[["pathology", "cirrhosis", "patient", "img", "X", "Y", "type"]]; d["pathology"] = d.pathology.astype(int); d["cirrhosis"] = d.cirrhosis.astype(int)
d.sort_values(["patient", "type"]).to_csv(R / "data/HCC_CD4_CD8_reindexed.csv", index=False)
t = ok.assign(pathology=ok.vte.astype(int), cirrhosis=ok.cirrhosis.astype(int), cell_a="CD4 T cell", cell_b="CD8 T cell", count_a=ok["CD4 T cell"], count_b=ok["CD8 T cell"])
t["log_count_ratio"] = np.log(t.count_a / t.count_b); t["n_pair_cells"] = t.count_a + t.count_b
t = t.sort_values("patient")[["patient", "img", "pathology", "cirrhosis", "cell_a", "cell_b", "count_a", "count_b", "n_pair_cells", "log_count_ratio"]]; t.to_csv(R / "revision_outputs/hcc_primary_pair_table.csv", index=False)
print("eligible images", len(t), "patients", t.patient.nunique(), "| VTE no/yes", t.pathology.value_counts().sort_index().tolist(), "| cirrhosis no/yes", t.cirrhosis.value_counts().sort_index().tolist())
print("median CD4, CD8 per image", t.count_a.median(), t.count_b.median(), "| squares of 100 units with a cell, median", int(sq.reindex(im.index).median()))
