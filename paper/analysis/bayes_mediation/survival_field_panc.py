"""Overall survival and the two parts of the regional separation in PDAC (19 Dec 2026). Scores from checks_panc_field.R scores (posterior of ABODE).
Same cleaning, Cox models and nodal adjustment as the directional-proximity analysis (clinical_survival_tools). Patient table stays local."""
import sys; sys.dont_write_bytecode = True; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import pandas as pd, clinical_survival_tools as cst
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = Path("work/real")
s = pd.read_csv(D / "panc_field_scores.csv"); s = s[s.x == 1].rename(columns={"abundance_score": "compositional_score"})
s["file_number"] = s.patient.str.split("_").str[1].astype(int).replace(cst.MERGE_PATIENTS)
img = s.groupby("file_number")[["compositional_score", "organization_score", "log_ratio"]].mean()
pat = img.join(cst.clean_metadata([]).set_index("file_number"), how="inner").reset_index(); pat.to_csv(D / "panc_field_patient_table.csv", index=False)
F = {"compositional_score": "Abundance score (regional separation)", "organization_score": "Organization score (regional separation)", "log_ratio": "Log count ratio"}
T = pd.concat([cst.survival_table(pat, "primary", F, "n1", "N"), cst.survival_table(pat[pat.neoadjuvant == 0], "upfront surgery only", F, "n1", "N")])
T.to_csv(R / "revision_outputs/sdsi/field_survival_panc.csv", index=False)
print("PDAC images", len(s), "patients linked", len(pat), "deaths", int(pat.died.sum()), "neoadjuvant", int(pat.neoadjuvant.sum()))
print(T[["analysis", "model", "feature", "n", "events", "hr_per_sd", "ci_low", "ci_high", "p", "ph_p"]].round(3).to_string())
