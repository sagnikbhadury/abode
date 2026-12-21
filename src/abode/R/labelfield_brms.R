# Bayesian mediation-type decomposition of regional separation, written with brms (custom family) and run with Stan.
# Formulation: ../FORMULATION.md (agreed and approved 17 Dec 2026). Section numbers below refer to that file.
# brms pattern: vignette("brms_customfamilies") and ?brms::stanvar (brms 2.23.0).
#
# log sigma_i ~ Normal(mu_i + omega sqrt(r) u_j, sqrt(omega^2 (1-r) + 0.1^2)); level s_i = interval of the sigma grid that holds it.
# mu_i is an ordinary brms linear predictor. The response has no observed value: image i enters through its likelihood table
# L_i(s, f) = p(labels | sigma_s, phi_f), so the response column y0 is a placeholder (0) that the density ignores.
suppressPackageStartupMessages({library(brms); library(cmdstanr); library(posterior)})

SIGMA <- c(0, .15, .3, .5, .75, 1, 1.5, 2.2, 3.2, 4.5)                        # sigma levels; level 1 = no organization
PHI   <- c(100, 250, 600)                                                    # field ranges
CUT   <- log(c(.075, sqrt(SIGMA[2:9] * SIGMA[3:10])))                        # known cut points: geometric midpoints, below 0.075 = level 1

lf_functions <- "
  // sum_s P(level s | m, sd) v_s, written as v_S + sum_{c<S} Phi((cut_c - m)/sd) (v_c - v_{c+1})
  vector lf_level_mean(vector m, vector sd, row_vector cut, matrix dv, vector vS) {
    int n = num_elements(m); int C = num_elements(cut);
    return vS + rows_dot_product(Phi((rep_matrix(cut, n) - rep_matrix(m, C)) ./ rep_matrix(sd, C)), dv);
  }
  // y is a placeholder. L[f][i, s] = likelihood of image i at (sigma_s, phi_f), largest value of each image = 1 (section 1)
  real labelfield_lpdf(vector y, vector mu, array[] matrix L, row_vector cut, real omega, real r, vector u, vector w, array[] int rid) {
    int n = num_elements(mu); int S = cols(L[1]); int F = size(L);
    vector[n] m = mu; vector[n] sd = rep_vector(sqrt(square(omega) + 0.01), n);
    matrix[n, S] A = rep_matrix(0, n, S);
    for (f in 1:F) A += w[f] * L[f];
    for (i in 1:n) if (rid[i] > 0) {                                  // patients with repeated images: explicit effect
      m[i] += omega * sqrt(r) * u[rid[i]];
      sd[i] = sqrt(square(omega) * (1 - r) + 0.01);
    }
    return sum(log(lf_level_mean(m, sd, cut, A[, 1:(S - 1)] - A[, 2:S], A[, S]) + 1e-12));
  }
"
lf_family <- custom_family("labelfield", dpars = "mu", links = "identity", type = "real", loop = FALSE,
                           vars = c("L", "lcut", "omega", "r", "u", "w", "rid"))
lf_formula <- bf(y0 ~ 0 + Intercept + xc + z1 + z2 + q2 + xc:z1 + xc:z2)        # 0 + Intercept: no centring, so the prior is on alpha itself
COEF <- c("Intercept", "xc", "z1", "z2", "q2", "xc:z1", "xc:z2")              # alpha, delta, b1, b2, b3, th1, th2

lf_prior <- function(sd_th = .5) c(                                           # section 2
  set_prior("normal(log(0.8), 1)", class = "b", coef = "Intercept"),
  set_prior("normal(0, 0.5)",  class = "b", coef = "xc"),
  set_prior("normal(0, 1)",    class = "b", coef = c("z1", "z2")),
  set_prior("normal(0, 0.25)", class = "b", coef = "q2"),
  set_prior(sprintf("normal(0, %s)", sd_th), class = "b", coef = c("xc:z1", "xc:z2")))

lf_params <- "
  real<lower=0> omega;            // between-image SD of log sigma, patient part included; 0.1 is added in the density
  real<lower=0, upper=1> r;       // share of omega^2 that belongs to the patient
  vector[JR] u;                   // standard patient effects, only for patients with repeated images
  simplex[F] w;                   // probabilities of the field ranges
"
lf_hyper <- "
  target += normal_lpdf(omega | 0, 0.5) - normal_lccdf(0 | 0, 0.5);
  target += beta_lpdf(r | 2, 2);
  target += std_normal_lpdf(u);
  target += dirichlet_lpdf(w | rep_vector(1, F));
"
# Section 3. b = (alpha, delta, b1, b2, b3, th1, th2). mu(x, m) integrates over patient and image variation: SD sqrt(omega^2 + 0.1^2).
# W[, g]: abundance weights of group g; Bayesian bootstrap over patients, a patient's weight split over the patient's images.
lf_gq <- "
  real D_total; real D_org; real D_ab; real D_org_at0; real D_org_at1; real D_org_fix;
  {
    matrix[N, 2] W = rep_matrix(0, N, 2); matrix[N, 2] V = rep_matrix(0, N, 2); matrix[N, 2] M; matrix[2, 2] G; matrix[2, 2] H;
    vector[J] e; vector[S] hw = h * w; vector[N] sdm = rep_vector(sqrt(square(omega) + 0.01), N);
    vector[N] base = b[1] + b[3] * X[, 3] + b[4] * X[, 4] + b[5] * X[, 5];
    vector[N] slope = b[2] + b[6] * X[, 3] + b[7] * X[, 4];
    matrix[N, S - 1] dh = rep_matrix((hw[1:(S - 1)] - hw[2:S])', N);
    for (j in 1:J) e[j] = exponential_rng(1);
    for (i in 1:N) { int g = X[i, 2] > 0 ? 2 : 1; W[i, g] = e[pid[i]] / nimg[pid[i]]; V[i, g] = 1; }
    for (g in 1:2) {
      W[, g] /= sum(W[, g]); V[, g] /= sum(V[, g]);
      M[, g] = lf_level_mean(base + (g - 1.5) * slope, sdm, lcut, dh, rep_vector(hw[S], N));
    }
    G = W' * M;                                          // G[a, g] = mean of mu(x = g, M) over the abundance of group a
    H = V' * M;                                          // same with fixed, equal image weights (calibration only, section 7)
    D_org_at0 = G[1, 2] - G[1, 1]; D_org_at1 = G[2, 2] - G[2, 1];
    D_org = 0.5 * (D_org_at0 + D_org_at1);
    D_ab = 0.5 * ((G[2, 1] - G[1, 1]) + (G[2, 2] - G[1, 2]));
    D_total = G[2, 2] - G[1, 1];
    D_org_fix = 0.5 * ((H[1, 2] - H[1, 1]) + (H[2, 2] - H[2, 1]));
  }
"
standardize <- function(v) (v - mean(v)) / sd(v)

# d: one row per image: x (0/1), patient, m1 = log(1 + total), m2 = log count ratio.
# ll: images x 28 log likelihoods in the order of GRID in label_field.py: (0, 100), then sigma 0.15..4.5 each with phi 100, 250, 600.
# h28: label-free mean of O at the same 28 grid points.
lf_data <- function(d, ll, h28) {
  stopifnot(nrow(d) == nrow(ll), ncol(ll) == 28, length(h28) == 28, all(is.finite(ll)), all(d$x %in% 0:1), h28[1] == 1, all(h28 >= 1 & h28 <= 2))
  stopifnot(all(tapply(d$x, d$patient, function(v) length(unique(v))) == 1))      # a patient belongs to one group
  pid <- as.integer(factor(d$patient)); nimg <- tabulate(pid); id <- integer(length(nimg)); id[nimg > 1] <- seq_len(sum(nimg > 1))
  z1 <- standardize(d$m1); z2 <- standardize(d$m2)
  dat <- data.frame(y0 = 0, xc = d$x - .5, z1 = z1, z2 = z2, q2 = z2^2 - mean(z2^2))
  Li <- unname(exp(as.matrix(ll) - apply(ll, 1, max)))
  ix <- function(f) c(1, 1 + f + 3 * (0:8))                                     # sigma = 0 does not depend on phi
  L <- aperm(simplify2array(lapply(1:3, function(f) Li[, ix(f)])), c(3, 1, 2))   # L[f, i, s]
  h <- sapply(1:3, function(f) h28[ix(f)])
  sv <- stanvar(10L, "S", "  int S;") + stanvar(3L, "F", "  int F;") + stanvar(length(nimg), "J", "  int J;") + stanvar(max(id), "JR", "  int JR;") +
    stanvar(array(L, dim(L)), "L", "  array[F] matrix[N, S] L;") + stanvar(CUT, "lcut", "  row_vector[S - 1] lcut;") + stanvar(h, "h", "  matrix[S, F] h;") +
    stanvar(id[pid], "rid", "  array[N] int rid;") + stanvar(pid, "pid", "  array[N] int pid;") + stanvar(as.array(nimg), "nimg", "  array[J] int nimg;") +
    stanvar(scode = lf_functions, block = "functions") + stanvar(scode = lf_params, block = "parameters") +
    stanvar(scode = lf_hyper, block = "model") + stanvar(scode = lf_gq, block = "genquant")
  list(data = dat, stanvars = sv)
}

# One fit through brms (used for real data). Returns a brmsfit; the estimands are draws D_org, D_ab, D_total, D_org_at0, D_org_at1.
lf_fit <- function(d, ll, h28, sd_th = .5, chains = 4, warmup = 1000, iter = 2000, adapt_delta = .95, seed = 1, sample_prior = "no", ...) {
  z <- lf_data(d, ll, h28)
  brm(lf_formula, data = z$data, family = lf_family, prior = lf_prior(sd_th), stanvars = z$stanvars, backend = "cmdstanr", chains = chains,
      warmup = warmup, iter = iter, control = list(adapt_delta = adapt_delta), init = .5, seed = seed, sample_prior = sample_prior, refresh = 0, ...)
}
# Same brms-generated program compiled once and refitted to many data sets (simulation study).
lf_stancode <- function(d, ll, h28, sd_th = .5) { z <- lf_data(d, ll, h28); stancode(lf_formula, data = z$data, family = lf_family, prior = lf_prior(sd_th), stanvars = z$stanvars, backend = "cmdstanr") }
lf_standata <- function(d, ll, h28, sd_th = .5) { z <- lf_data(d, ll, h28); s <- standata(lf_formula, data = z$data, family = lf_family, prior = lf_prior(sd_th), stanvars = z$stanvars); stopifnot(identical(colnames(s$X), COEF)); s }
