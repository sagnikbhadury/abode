"""Cohort data analysis with the design selected by cohort_design_study.py.
Written 2026-12-16 BEFORE the 200-replicate design results were read.

Design = outcome:test, read from cohort_design_ranking_200.csv (top row; stops if no design is valid).
  outcome  excess | field | matched
  test     total  : Y ~ X (no mediator model; no pathway split, the organization score is Y)
           linear : Y ~ X + M1 + M2
           inter  : Y ~ X + M1 + M2 + M2^2 + X:M1 + X:M2, X effect at average abundance
Organization = adjusted X coefficient; abundance = total - organization. p: patient-clustered t (clusters-1 df);
intervals: 999 patient bootstraps with Y held fixed (they omit the uncertainty of estimating Y within an image).
Pancreas: CD4-CD8. CRC: every pair eligible in the saved support table, BY q within family.
Survival: same three CRC pairs, covariates and Cox code as run_clinical_linkage.py; Wald p unadjusted.
The XM interaction test is reported for every design but was not part of the selection rule.
Usage: run_chosen_design.py [--design excess:linear] [--shuffle] [--workers 14] [--boot 999]"""
import os, sys, argparse
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT)]
import label_field as lf
from cohort_design_study import excess, matched
RO = ROOT / "revision_outputs"; OUT = RO / "label_field"
FILES = {"panc": "IPMN1_PDAC2_data_cleaned.csv", "crc": "CRC_data_cleaned_corrected.csv"}


def image_y(job):
    xy, a, outcome, seed, shuffle = job; rng = np.random.default_rng(seed)
    if shuffle: a = rng.permutation(a)
    q = np.unique(np.floor(xy / 100), axis=0, return_inverse=True)[1].ravel()
    if outcome == "excess": return excess(a, q, rng)
    if outcome == "matched": return matched(a, q, rng)
    return lf.fit_image(*lf.quadrats(xy[:, 0], xy[:, 1], a), rng, draws=50)


def design(x, m1, m2, test):
    one = np.ones(len(x)); m1, m2 = m1 - m1.mean(), m2 - m2.mean()
    if test == "total": return np.column_stack([one, x])
    if test == "linear": return np.column_stack([one, x, m1, m2])
    xc = x - x.mean(); return np.column_stack([one, x, m1, m2, m2 ** 2 - np.mean(m2 ** 2), xc * m1, xc * m2])


def analyse(t, test, boot, seed=1):
    t = t[np.isfinite(t.Y)]; y, x = t.Y.to_numpy(float), t.pathology.to_numpy(float); m1, m2 = t.log_pair_cells.to_numpy(), t.log_count_ratio.to_numpy()
    cl = pd.factorize(t.patient)[0]
    r = dict(n_images=len(t), n_patients=cl.max() + 1, n0=int((x == 0).sum()), n1=int((x == 1).sum()), mean0=y[x == 0].mean(), mean1=y[x == 1].mean())
    if y.std() < 1e-10 or min(r["n0"], r["n1"]) < 10: return {**r, "note": "not estimable"}, None
    fit = lambda D: sm.OLS(y, D).fit(cov_type="cluster", cov_kwds={"groups": cl}, use_t=True)
    tot, org, full = fit(design(x, m1, m2, "total")), fit(design(x, m1, m2, test)), fit(design(x, m1, m2, "inter"))
    r.update(total=tot.params[1], total_p=tot.pvalues[1], organization=org.params[1], organization_p=org.pvalues[1], abundance=tot.params[1] - org.params[1],
             interaction_p=float(full.f_test(np.eye(7)[5:]).pvalue), slope_ratio_0=full.params[3] - x.mean() * full.params[6], slope_ratio_1=full.params[3] + (1 - x.mean()) * full.params[6])
    rng = np.random.default_rng(seed); idx = [np.flatnonzero(cl == k) for k in range(cl.max() + 1)]; b = []
    for _ in range(boot):
        i = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        if len(set(x[i])) < 2: continue
        c = [np.linalg.lstsq(design(x[i], m1[i], m2[i], k), y[i], rcond=None)[0][1] for k in ("total", test)]; b.append([c[0], c[1], c[0] - c[1]])
    for k, v in zip(("total", "organization", "abundance"), np.quantile(np.array(b), [.025, .975], axis=0).T): r[k + "_lo"], r[k + "_hi"] = v
    # image scores: part of Y predicted by abundance (own-group slopes) and the rest, as in the paper
    D = design(x, m1, m2, test); g = org.params; comp = D[:, 2:] @ g[2:] if test != "total" else np.zeros(len(y))
    s = t.copy(); s["compositional_score"] = comp; s["organization_score"] = y - g[0] - comp
    return r, s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--design"); ap.add_argument("--shuffle", action="store_true"); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--boot", type=int, default=999)
    z = ap.parse_args()
    if not z.design:
        k = pd.read_csv(OUT / "cohort_design_ranking_200.csv")
        if not k.valid.any(): sys.exit("No design met the rule; no data analysis run.")
        z.design = k[k.valid].sort_values("power", ascending=False).design.iloc[0]
    outcome, test = z.design.split(":"); tag = z.design.replace(":", "_") + ("_SHUFFLED" if z.shuffle else ""); print("DESIGN", tag)
    tabs, jobs = [], []
    for nm, f in FILES.items():
        t = pd.read_csv(RO / f"{nm}_primary_pair_table.csv"); t["cohort"] = nm; tabs.append(t)
        c = pd.read_csv(ROOT / "data" / f, usecols=["patient", "img", "X", "Y", "type"]); g = {k: d for k, d in c.groupby(["patient", "img"])}
        for p, i, A, B in zip(t.patient, t.img, t.cell_a, t.cell_b):
            d = g[(p, i)]; d = d[d.type.isin([A, B])]; jobs.append((d[["X", "Y"]].to_numpy(float), (d.type == A).to_numpy(), outcome, [5, len(jobs)], z.shuffle))
    with ProcessPoolExecutor(z.workers) as ex: res = list(ex.map(image_y, jobs, chunksize=8))
    T = pd.concat(tabs, ignore_index=True); T["Y"] = np.nan; rows, scores = [], {}
    for (nm, pair), d in T.groupby(["cohort", "cell_pair"], sort=False):
        if outcome == "field":
            L, E = np.array([res[i][0] for i in d.index]), np.array([res[i][1] for i in d.index]); T.loc[d.index, "Y"] = (lf.pooled_prior(L)[1] * E).sum(1)
        else: T.loc[d.index, "Y"] = [res[i] for i in d.index]
        r, s = analyse(T.loc[d.index], test, z.boot); rows.append(dict(cohort=nm, cell_pair=pair, **r)); scores[(nm, pair)] = s
    R = pd.DataFrame(rows)
    R["negligible"] = R.organization.abs() < 1e-3   # added before the design results: on shuffled labels the field measure is ~1 everywhere and
    # differences of 1e-8 can reach p < 0.05; such rows are reported as no measurable organization difference
    for k in ("total_p", "organization_p", "interaction_p"):
        for nm, i in R.dropna(subset=[k]).groupby("cohort").groups.items(): R.loc[i, k[:-2] + "_q"] = multipletests(R.loc[i, k], method="fdr_by")[1]
    R.to_csv(OUT / f"data_contrasts_{tag}.csv", index=False)
    cols = ["cell_pair", "n_images", "n_patients", "mean0", "mean1", "total", "total_lo", "total_hi", "total_p", "organization", "organization_lo", "organization_hi", "organization_p", "abundance", "abundance_lo", "abundance_hi", "interaction_p", "slope_ratio_0", "slope_ratio_1"]
    print(R[R.cohort == "panc"][cols].T.to_string()); c = R[R.cohort == "crc"].sort_values("organization_p")
    print(c[["cell_pair", "n_images", "n_patients", "organization", "organization_lo", "organization_hi", "organization_p", "organization_q", "total_q", "interaction_p", "interaction_q", "negligible"]].head(12).to_string(index=False))
    print("CRC pairs", len(c), {k: int((c[k] < .05).sum()) for k in ("total_p", "total_q", "organization_p", "organization_q", "interaction_p", "interaction_q")})
    # survival
    import run_clinical_linkage as rc; cst = rc.cst; out = []
    F = {"log_count_ratio": "Log count ratio", "Y": "Organization measure", "compositional_score": "Compositional score", "organization_score": "Organization score"}
    if test == "total": F = {k: v for k, v in F.items() if not k.endswith("score")}
    meta = cst.clean_metadata([]); s = scores[("panc", T[T.cohort == "panc"].cell_pair.iloc[0])]; s = s[s.pathology == 1].copy()
    s["file_number"] = s.patient.str.split("_").str[1].astype(int).replace(cst.MERGE_PATIENTS)
    sets = [("PDAC", "CD4-CD8", rc.patient_level(s, F, "file_number").join(meta.set_index("file_number"), how="inner").reset_index(), "n1")]
    clin = rc.crc_clinical()
    for pair in rc.CRC_PAIRS:
        if scores.get(("crc", pair)) is not None: sets.append(("CRC", pair, rc.patient_level(scores[("crc", pair)], F, "patient").join(clin.set_index("patient"), how="inner").reset_index(), "n2"))
    for co, pair, pat, adj in sets:
        u = rc.safe_table(pat, "primary", F, adj, "N"); u.insert(0, "pair", pair); u.insert(0, "cohort", co); out.append(u)
        if co == "CRC": u = rc.safe_table(pat, "adjusted for CLR/DII group", F, "dii", "group"); u.insert(0, "pair", pair); u.insert(0, "cohort", co); out.append(u)
    S = pd.concat(out, ignore_index=True); S.to_csv(OUT / f"data_survival_{tag}.csv", index=False); print(S.drop(columns=["feature"], errors="ignore").to_string())


if __name__ == "__main__": main()
