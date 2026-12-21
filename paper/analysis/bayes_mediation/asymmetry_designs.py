"""Local copies of the observed design (group, patient, counts; no asymmetry) for the calibration of ASYMMETRY_EXTENSION.md. Paths over 260 characters cannot be read by R on Windows."""
from pathlib import Path
import pandas as pd
A = Path(__file__).resolve().parents[3] / "asymmetry project"; O = Path("work/asym")
p = pd.read_csv(A / "revision_outputs/pancreatic_corrected_pair_table.csv"); p = p[(p.cell_a == "CD4 T cell") & (p.cell_b == "CD8 T cell")]
c = pd.read_csv(A / "legacy_results/CRC_sensitivity_analysis/threshold_30um/decomposition_data.csv"); c = c[c.cell_pair.str.contains("CD163") & c.cell_pair.str.contains("B cell")]; assert c.cell_pair.nunique() == 1; print(c.cell_pair.iloc[0])
for n, d, k in (("panc", p, 102), ("crc", c, 131)):
    d = d[(d.count_a > 0) & (d.count_b > 0)]; assert len(d) == k
    pd.DataFrame(dict(x=d.pathology.astype(int), patient=pd.factorize(d.patient)[0], na=d.count_a.astype(int), nb=d.count_b.astype(int))).to_csv(O / f"design_{n}.csv", index=False)
# 18 Dec 2026: HCC (Qiu et al. 2024), CD4-CD8, vascular tumour emboli; random patient index from analysis/hcc/hcc_prepare.py
h = pd.read_csv(A.parent / "heterogeneity in diversity project/revision_outputs/hcc_primary_pair_table.csv"); assert len(h) == 237
pd.DataFrame(dict(x=h.pathology.astype(int), patient=pd.factorize(h.patient)[0], na=h.count_a.astype(int), nb=h.count_b.astype(int))).to_csv(O / "design_hcc.csv", index=False)
