# The same model with the signed asymmetry as the feature (17 Dec 2026)
User decision, 17 Dec 2026: the model is applied to both features, regional separation and signed asymmetry; the paper presents one model that runs with either.
Written before any fit of this version to real data. The least-squares results for the same images were already known. FORMULATION.md is unchanged.

SHARED: linear predictor (group x = -1/2, 1/2; z1, z2, centred z2^2; x:z1, x:z2), all priors, between-image SD omega with patient share r,
Bayesian bootstrap of abundance over patients, Delta = Delta_org + Delta_ab, decision P(one sign) > 0.975.
DIFFERENT, level 1 only: the asymmetry Y_i (points) is measured on the image. With y_i = Y_i / 50 (range -2 to 2),
  y_i ~ Normal(mu_i + omega sqrt(r) u_j, sqrt(omega^2 (1 - r) + kappa^2 v_i)),  v_i = 1/N_A + 1/N_B,  kappa ~ Normal+(0, 1).
  v_i is the largest binomial variance of the difference of two coverages on this scale; kappa lets neighbouring cells be dependent. Few cells = little weight.
  alpha ~ Normal(0, 1) in place of Normal(log 0.8, 1). The unit of 50 points gives delta a prior SD of 25 points.
  mu(x, m) is the linear predictor itself times 50; no link, because the mean is already in points.
IMAGES: both types present (102 pancreas; 131 CRC for B-CD163). Sensitivity: >= 10 of each; the 75 images of the field model. All CRC pairs with >= 10 images per group: BY.
CHECKS BEFORE REAL DATA
 (a) Calibration: 200 datasets from the priors per cohort; rank uniformity p > 0.05/11 for 7 b, omega, r, kappa, D_org_fix; 90% intervals of delta and D_org_fix cover in 168-190 of 200.
 (b) Simulated labels on the real tissue (same label model as cohort_design_study.py, new seeds), 500 sets in random, smooth, exclusion, mediated (true Delta_org = 0),
     100 in change, excl_change, crossed. Valid if it calls <= 0.08 in each of the four in both cohorts. crossed is not null for this feature: its true
     Delta_org is computed by simulation and coverage is reported. Same images as the field model (75 / 85). Least squares is run on the same data.
 If (b) fails, the rates are reported and no confirmatory claim is made.

## Dated note, 17 Dec 2026, 16:10 (73 of 400 calibration fits done, none scored or looked at)
User decision: if calibration (a) does not pass, the expectation may be lowered, and this is written clearly in the paper. Applied as follows, per cohort.
 PASS    as defined in (a).
 NARROW  not PASS, but every uniformity p > 0.0005 and both required coverages within 162-196 of 200 (81% to 98%). The work continues. The paper gives the
         original criterion, says that it was not met, names the parameter and the size of the miss, and never calls it passed.
 FAIL    anything larger. This points to an error in the program or the sampler, which a lower expectation cannot repair: find the cause, correct it, repeat with new seeds.
This note covers the asymmetry version only. FORMULATION.md section 7 for the field model is unchanged.

Dated note, 18 Dec 2026 (HCC). The user asked for the same design on the HCC CODEX cohort (CD4-CD8 T cells; vascular tumour emboli, second contrast cirrhosis; FORMULATION.md N9). Calibration on the 237 HCC images (design_hcc.csv) was run and scored once at 10:46: NARROW (90% coverage 167/200 for b[2] and D_org_fix, one below 168; uniformity all above 0.05/11). The false-positive check on HCC tissue uses the same scenarios and counts (500 per null, 100 otherwise; asymmetry_labels.py <w> hcc -> truth_hcc.csv; score_asymmetry.R plas hcc). The real HCC fit (fit_real_asymmetry_hcc.R) is locked until that check is scored.

Dated note, 19 Dec 2026, 11:10. Correction to the note of 18 Dec: the user asked that HCC be calibrated and fitted without its own false-positive check (FORMULATION.md N9 records this for both features). The HCC asymmetry false-positive check is therefore not run, and fit_real_asymmetry_hcc.R is locked only on the HCC calibration (scored NARROW, 18 Dec). The paper states that the false-positive control rests on the pancreas and CRC checks. Copy of the earlier script: labelfield_sim/asym/fit_real_asymmetry_hcc_before_19dec.R.
