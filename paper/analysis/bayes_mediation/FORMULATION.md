# Common formulation, AGREED BY ALL THREE AGENTS (17 Dec 2026); awaiting the user's approval. Normal(mean, SD) throughout.

## 1. Model
Image i of patient j(i). x_i = -1/2 (group 0) or +1/2 (group 1); z1, z2 = standardized M1, M2; q2 = z2^2 - mean(z2^2).
Labels:        L_i(s,f) = p(labels of image i | locations, sigma_s, phi_f), 10 sigma levels x 3 ranges; field and intercept [Normal(0, 2)] integrated out.
Organization:  eta_i = alpha + delta x_i + b1 z1_i + b2 z2_i + b3 q2_i + x_i (th1 z1_i + th2 z2_i)
               log sigma_i ~ Normal( eta_i + omega sqrt(r) u_j(i),  sqrt(omega^2 (1-r) + 0.1^2) ),  u_j ~ Normal(0,1)
               grouped onto the sigma grid by known cut points (lowest interval = no organization); u_j explicit only for patients with repeats.
Range:         phi_i ~ Categorical(w).
Likelihood:    prod_i sum_{s,f} P(level s | eta_i, u_j, omega, r) w_f L_i(s,f). Likelihood scaled to maximum 1 per image, plus a numerical floor of 1e-12. No estimate of O is used as data.
Abundance:     no parametric model: observed (M1,M2) per group, Bayesian-bootstrap weights over patients (one weight per patient, split over the patient's images).

## 2. Priors
alpha Normal(log 0.8, 1); delta Normal(0,0.5); b1,b2 Normal(0,1); b3 Normal(0,0.25); th1,th2 Normal(0,0.5) [0.25 as required sensitivity];
omega half-Normal(0,0.5); r Beta(2,2); w Dirichlet(1,1,1).

## 3. Estimands (O scale)
h(s,f) = mean O of new fields at grid point (s,f) over the square layouts of both groups pooled; uses no labels.
mu(x,m) = sum_{s,f} P(level s | x, m; patient and image variation integrated out) w_f h(s,f).
Total = mean over group 1 abundance of mu(+,M) - mean over group 0 abundance of mu(-,M)   [model quantity, not the raw difference of mean O]
D_org = mean of mu(+,M) - mu(-,M) over the equal mixture of the two groups' abundance distributions: organization difference at equal abundance
D_ab  = mean over x of { mu(x, M~group 1) - mu(x, M~group 0) }: abundance-related difference.   Total = D_org + D_ab exactly (same weights in all terms).
Also report D_org at each group's own abundance.

## 4. Interpretation and wording
"Bayesian mediation-type decomposition, read descriptively". One sentence may say that D_org and D_ab would equal averaged interventional direct and joint
indirect effects if all of the following held: (C0) lesion and abundance are well-defined interventions and abundance precedes organization;
(C1) no confounding of lesion and organization; (C2) no confounding of abundance and organization within lesion; (C3) no confounding of lesion and abundance;
(C4) overlap of abundance between lesions. The same passage must say that C0-C2 cannot be verified in these data, that C3 fails in general among eligible images
because images are selected on their cell counts, and that we therefore do not claim these effects.
Not used: "mediated by", "indirect effect of the lesion", "proportion mediated",
"due to recruitment". The text must not say the model removes the labels shared by M2 and organization.

## 5. Likelihood table (EP and fallback steps as defined in agent_hier/ep_table.py; Pareto k check and automatic switch still to be coded)
EP fit started from Laplace -> importance sampling from the EP Gaussian (1,000 antithetic draws, doubling to 8,000; own seed per image and grid point)
-> accept at effective sample size >= 200 and Pareto k < 0.7 -> otherwise sequential Monte Carlo (1,000 particles, run twice, averaged; 4,000 if they differ by > 0.3).
Report share of fallbacks, smallest ESS, largest replicate difference. Refit real data once with fallback cells shifted by +/-0.5 and report the change in D_org.

## 6. Decision
Call a difference if max{P(D_org>0), P(D_org<0)} > c, c = 0.975, on D_org.
Check on plasmode data, both cohorts, scenarios random, smooth, exclusion, mediated, crossed (null) and change, exclusion change (power).
Null cells: 1,000 datasets (random: 200). Power cells: 300. A confirmation round has no power cells. Fits that fail diagnostics are rerun longer, never dropped, and counted in the report. A cell passes when the one-sided 95% upper bound of its rate is <= 0.08 (at most 65/1,000; 9/200).
Crossed is not an exact null for D_org: compute its true value from the generating parameters and score an error when the central interval of level 2c-1 (95% at c = 0.975) excludes it.
If a cell fails: smallest c in 0.985, 0.99, 0.995 that passes every cell on the same fits, then 1,000 NEW datasets per null cell. If none passes or confirmation fails: report "not valid", make no call.
74 CRC pairs: Benjamini-Yekutieli at 0.05 on p = min{1, 0.05 (1-pd)/(1-c)}; small tail areas from posterior mean and SD, long run near the limit.

## 7. Before any real-data fit
(a) 200 simulation-based calibration datasets on the final tables, data drawn from the priors of section 2. Pass: rank uniformity p > 0.05/12
(chi-square, 10 bins, ranks thinned) for each of the 11 parameters and for D_org computed with fixed image weights, and the 90% intervals of delta and D_org
cover in 168 to 190 of 200 datasets. If it fails, correct the cause and repeat with new seeds; no real-data fit before a pass.
(b) the plasmode check of section 6; (c) a CRC-size run (33 patients).
With the real-data fit: 4 chains x 1,000+; rhat <= 1.01, ESS >= 400, no divergences; abundance overlap; posterior predictive checks; prior sensitivity;
tipping point for unmeasured confounding; the frequentist result side by side. Report how many images reach the likelihood floor at the posterior mean.

## 8. Limits to state
A lesion difference in patch size or exclusion zones is seen only through sigma. Priors' numerical scales, the 0.1 floor and the ESS limit have no published source. No confounders are available.

## Signatures
agent_causal: SIGNED. agent_hier: SIGNED. agent_compute: SIGNED. User: pending. No real data fitted.
User: APPROVED 17 Dec 2026 ("I am fine with this formulation and everything associated with it"), including the 65/1,000 rule. FROZEN: later changes need a dated note here.

## Implementation notes (17 Dec 2026, after approval; nothing above changes)
N1. The model is written with brms (custom family) in model/labelfield_brms.R; model/generated_by_brms.stan is the program brms writes. common.stan is kept only as a check.
N2. Tables: tables.py. ESS >= 99% of the draws is accepted without the Pareto k check (the k check misfires on nearly constant weights; SMC gave the same value to 0.002).
    Grid points more than 15 log units below the image's best point are not refined. Both rules are switched off by exact=True and tested in model/test_tables.py.
N3. Simulation fits: 2 chains, 500 warm-up + 1,000 draws; refit with 4 chains, 1,000 + 2,000, adapt_delta 0.99 if rhat > 1.01, ESS < 400 or any divergence. Counted.
N4. Plasmode seeds are new (2028), not used in the selection (77) or confirmation (2027) stages.


## Dated note, 17 Dec 2026 (written before any calibration rank or coverage was looked at)
N5. Section 7(a) is applied to each cohort size separately: 200 pancreas-sized and 200 colorectal-sized datasets, each with the limits stated there (p > .05/12 for 12 tests; 168 to 190 of 200). Both cohorts must pass. If either fails, the cause is sought and both are repeated with new seeds. A correct program passes one cohort with probability of about .94 and both with about .88 (pipeline review), so a failure alone does not prove an error.
N6. An incomplete batch is not scored. Fits were restarted with fit_simulated_v2.R, which rejects a fit when any chain is lost; the model and priors are unchanged.
N7. The plasmode fields have range 250, a grid value of the fitted model, so the null scenarios favor the model on field shape (exclusion is the only null outside the model family). This is to be stated in the paper.
N8. 17 Dec 2026, 16:12, user decision ("I want the same rule for the diversity work i.e. the field model"), made with 297 of 400 calibration fits done and none scored or looked at.
Section 7(a) and N5 now have three outcomes per cohort. PASS: as before. NARROW: not PASS, but every uniformity p > .0005 and both required coverages within 162-196 of 200; the work
continues, and the paper gives the original criterion, says that it was not met, and names the parameter and the size of the miss. FAIL: anything larger; find the cause and repeat with
new seeds. Same rule as in ASYMMETRY_EXTENSION.md. The false-positive limits of section 6 are unchanged.

N9 (18 Dec 2026, about 11:30; dated note, the frozen text above is unchanged). Third cohort, HCC CODEX (Qiu et al. 2024), CD4-CD8 T cells, main contrast vascular tumour emboli, second contrast liver cirrhosis (both fixed 16 Dec). Decided by the user before any HCC arrangement result was computed:
- squares of 200 units for HCC only (100 for pancreas and CRC), because the likelihood tables cost about 2.6 worker-hours per HCC data set at 100 units (median 455 occupied squares per image); the simulated label field uses a lattice of half the square side, as before;
- the same priors, grid, decision rule and calibration (section 7a, 200 data sets, N8 outcomes) on the HCC layouts;
- no false-positive check on HCC tissue; the paper states that the false-positive control rests on the pancreas and CRC checks;
- the real HCC fit runs only after the HCC calibration is scored and the pancreas/CRC false-positive check is scored.
