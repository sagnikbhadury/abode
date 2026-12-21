# The model of labelfield_brms.R with the signed asymmetry as the feature. See ../ASYMMETRY_EXTENSION.md. Sources the shared formula, priors and helpers.
source(file.path(Sys.getenv("LF_MODEL", "model"), "labelfield_brms.R"))
UNIT <- 50
sa_functions <- "
  real proximity_lpdf(vector y, vector mu, vector v, real omega, real r, real kappa, vector u, array[] int rid) {
    int n = num_elements(y); vector[n] m = mu; vector[n] s2 = square(omega) + square(kappa) * v;
    for (i in 1:n) if (rid[i] > 0) { m[i] += omega * sqrt(r) * u[rid[i]]; s2[i] = square(omega) * (1 - r) + square(kappa) * v[i]; }
    return normal_lpdf(y | m, sqrt(s2));
  }
"
sa_family <- custom_family("proximity", dpars = "mu", links = "identity", type = "real", loop = FALSE, vars = c("v", "omega", "r", "kappa", "u", "rid"))
sa_prior <- function(sd_th = .5) { p <- lf_prior(sd_th); p$prior[p$coef == "Intercept"] <- "normal(0, 1)"; p }
sa_params <- "  real<lower=0> omega; real<lower=0, upper=1> r; real<lower=0> kappa; vector[JR] u;\n"
sa_hyper <- "
  target += normal_lpdf(omega | 0, 0.5) - normal_lccdf(0 | 0, 0.5);
  target += beta_lpdf(r | 2, 2);
  target += normal_lpdf(kappa | 0, 1) - normal_lccdf(0 | 0, 1);
  target += std_normal_lpdf(u);
"
# the estimand block is the shared one; only mu(x, m) is replaced (checked by the two substitutions below)
sa_gq <- sub("M[, g] = lf_level_mean(base + (g - 1.5) * slope, sdm, lcut, dh, rep_vector(hw[S], N));", "M[, g] = 50 * (base + (g - 1.5) * slope);", lf_gq, fixed = TRUE)
sa_gq <- sub("vector[S] hw = h * w; vector[N] sdm = rep_vector(sqrt(square(omega) + 0.01), N);", "", sa_gq, fixed = TRUE)
sa_gq <- sub("    matrix[N, S - 1] dh = rep_matrix((hw[1:(S - 1)] - hw[2:S])', N);\n", "", sa_gq, fixed = TRUE)
stopifnot(!grepl("hw|lf_level_mean|sdm", sa_gq), grepl("50 * (base", sa_gq, fixed = TRUE))
# d: x (0/1), patient, na, nb, y (points)
sa_data <- function(d) {
  stopifnot(all(d$na > 0), all(d$nb > 0), all(abs(d$y) <= 100), all(d$x %in% 0:1), all(tapply(d$x, d$patient, function(v) length(unique(v))) == 1))
  pid <- as.integer(factor(d$patient)); nimg <- tabulate(pid); id <- integer(length(nimg)); id[nimg > 1] <- seq_len(sum(nimg > 1))
  z1 <- standardize(log1p(d$na + d$nb)); z2 <- standardize(log((d$na + .5) / (d$nb + .5)))
  dat <- data.frame(y0 = d$y / UNIT, xc = d$x - .5, z1 = z1, z2 = z2, q2 = z2^2 - mean(z2^2))
  sv <- stanvar(length(nimg), "J", "  int J;") + stanvar(max(id), "JR", "  int JR;") + stanvar(1 / d$na + 1 / d$nb, "v", "  vector[N] v;") +
    stanvar(id[pid], "rid", "  array[N] int rid;") + stanvar(pid, "pid", "  array[N] int pid;") + stanvar(as.array(nimg), "nimg", "  array[J] int nimg;") +
    stanvar(scode = sa_functions, block = "functions") + stanvar(scode = sa_params, block = "parameters") + stanvar(scode = sa_hyper, block = "model") + stanvar(scode = sa_gq, block = "genquant")
  list(data = dat, stanvars = sv)
}
sa_stancode <- function(d, sd_th = .5) { z <- sa_data(d); stancode(lf_formula, data = z$data, family = sa_family, prior = sa_prior(sd_th), stanvars = z$stanvars, backend = "cmdstanr") }
sa_standata <- function(d, sd_th = .5) { z <- sa_data(d); s <- standata(lf_formula, data = z$data, family = sa_family, prior = sa_prior(sd_th), stanvars = z$stanvars); stopifnot(identical(colnames(s$X), COEF)); s }
sa_fit <- function(d, sd_th = .5, chains = 4, warmup = 1000, iter = 2000, adapt_delta = .95, seed = 1, ...) { z <- sa_data(d)
  brm(lf_formula, data = z$data, family = sa_family, prior = sa_prior(sd_th), stanvars = z$stanvars, backend = "cmdstanr", chains = chains, warmup = warmup, iter = iter,
      control = list(adapt_delta = adapt_delta), init = .5, seed = seed, refresh = 0, ...) }
