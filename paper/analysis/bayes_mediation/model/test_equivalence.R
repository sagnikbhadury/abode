# Three independent routes to the same numbers: (1) the brms program, (2) plain R from the formulas in FORMULATION.md, (3) agent_compute/common.stan.
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))); source(file.path(here, "labelfield_brms.R"))
tmp <- file.path(tempdir(), "eq"); dir.create(tmp, FALSE); set.seed(11); I <- 75
d <- data.frame(patient = c(1:32, sample(1:32, 4), 33:66, sample(33:66, 5))); d$x <- as.integer(d$patient > 32); d$m1 <- 5 + .4 * d$x + rnorm(I, 0, .7); d$m2 <- -.2 + .9 * d$x + rnorm(I, 0, .9)
ll <- matrix(0, I, 28); ls <- c(log(.05), rep(log(SIGMA[-1]), each = 3)); for (i in 1:I) ll[i, ] <- -100 - .5 * ((ls - rnorm(1, -.2, .6)) / runif(1, .3, 1.5))^2 * runif(1, .5, 3) + rnorm(28, 0, .2)
d <- d[sample(I), ]; h28 <- c(1, 1 + rep(SIGMA[-1] / 6, each = 3) * rep(c(1, .95, .8), 9)); stopifnot(all(h28 <= 2))
code <- lf_stancode(d, ll, h28); writeLines(code, file.path(here, "generated_by_brms.stan")); sd1 <- lf_standata(d, ll, h28)
m1 <- cmdstan_model(write_stan_file(code, tmp)); f1 <- m1$sample(sd1, chains = 4, parallel_chains = 4, iter_warmup = 1000, iter_sampling = 2000, adapt_delta = .95, init = .5, seed = 3, refresh = 0)
dr <- as_draws_matrix(f1$draws())[sample(8000, 60), ]; V <- function(p, k = NULL) if (is.null(k)) dr[, p] else dr[, sprintf("%s[%d]", p, k)]
# (2) plain R, written with explicit sums over levels and ranges; no telescoping
z1 <- standardize(d$m1); z2 <- standardize(d$m2); q2 <- z2^2 - mean(z2^2); x <- d$x - .5; pid <- as.integer(factor(d$patient)); n <- tabulate(pid); id <- cumsum(n > 1) * (n > 1); rid <- id[pid]
Li <- exp(ll - apply(ll, 1, max)); col <- function(s, f) if (s == 1) 1 else 1 + 3 * (s - 2) + f
lev <- function(s, m, sd) pnorm(c(CUT, Inf)[s], m, sd) - pnorm(c(-Inf, CUT)[s], m, sd)
R <- t(sapply(seq_len(nrow(dr)), function(k) { g <- function(p) as.numeric(dr[k, p]); b <- g(paste0("b[", 1:7, "]")); om <- g("omega"); r <- g("r"); u <- g(sprintf("u[%d]", 1:max(id))); w <- g(sprintf("w[%d]", 1:3))
  eta <- function(x) b[1] + b[2] * x + b[3] * z1 + b[4] * z2 + b[5] * q2 + x * (b[6] * z1 + b[7] * z2); e <- eta(x); lik <- numeric(I)
  for (i in 1:I) { m <- e[i] + if (rid[i] > 0) om * sqrt(r) * u[rid[i]] else 0; s0 <- sqrt(om^2 * (if (rid[i] > 0) 1 - r else 1) + .01); for (s in 1:10) for (f in 1:3) lik[i] <- lik[i] + lev(s, m, s0) * w[f] * Li[i, col(s, f)] }
  lp <- sum(log(lik + 1e-12)) + dnorm(b[1], log(.8), 1, TRUE) + sum(dnorm(b[c(2, 6, 7)], 0, .5, TRUE)) + sum(dnorm(b[3:4], 0, 1, TRUE)) + dnorm(b[5], 0, .25, TRUE) + log(2) + dnorm(om, 0, .5, TRUE) + dbeta(r, 2, 2, log = TRUE) + sum(dnorm(u, log = TRUE)) + log(2)
  mu <- sapply(c(-.5, .5), function(v) { e <- eta(v); o <- numeric(I); for (s in 1:10) for (f in 1:3) o <- o + lev(s, e, sqrt(om^2 + .01)) * w[f] * h28[col(s, f)]; o }); D <- mu[, 2] - mu[, 1]
  c(lp = lp, fix = .5 * mean(D[x < 0]) + .5 * mean(D[x > 0])) }))
# lp__ adds the log Jacobians of the constrained parameters: omega (log), r (logit), w (simplex: product of w up to a constant)
W3 <- dr[, sprintf("w[%d]", 1:3)]; jac <- log(as.numeric(dr[, "omega"])) + log(as.numeric(dr[, "r"])) + log1p(-as.numeric(dr[, "r"])) + rowSums(log(W3))
all <- as_draws_matrix(f1$draws()); dl <- as.numeric(dr[, "lp__"]) - R[, "lp"] - jac
cat("log posterior, brms minus plain R minus Jacobian: must be one constant. mean", format(mean(dl), digits = 6), "spread", format(diff(range(dl)), digits = 3), "; lp__ itself spans", format(diff(range(dr[, "lp__"])), digits = 3), "\nD_org_fix, brms minus plain R: max abs", max(abs(dr[, "D_org_fix"] - R[, "fix"])), "\n")
cat("D_total - (D_org + D_ab): max abs", max(abs(all[, "D_total"] - all[, "D_org"] - all[, "D_ab"])), "\n")
# (3) common.stan on the same data
dd <- d[order(d$patient), ]; L2 <- Li[order(d$patient), ]; ixf <- function(f) c(1, 1 + f + 3 * (0:8)); zz <- cbind(standardize(dd$m1), standardize(dd$m2))
file.copy(file.path(dirname(here), "agent_compute/common.stan"), tmp, TRUE); m3 <- cmdstan_model(file.path(tmp, "common.stan"))
f3 <- m3$sample(list(I = I, J = 66, S = 10, R = 3, patient = as.integer(factor(dd$patient)), x = dd$x, m = unname(zz), L = lapply(1:3, function(f) unname(L2[, ixf(f)])), cut = CUT, h = sapply(1:3, function(f) h28[ixf(f)]), sd_delta = .5, sd_b = 1, sd_th = .5, prior_only = 0), chains = 4, parallel_chains = 4, iter_warmup = 1000, iter_sampling = 2000, adapt_delta = .95, init = .5, seed = 4, refresh = 0)
a <- summarise_draws(f1$draws(c("b", "omega", "r", "w", "D_total", "D_org", "D_ab", "D_org_at0", "D_org_at1")), "mean", "sd", "rhat", "ess_bulk"); b <- summarise_draws(f3$draws(c("alpha", "delta", "b", "b3", "th", "omega", "r", "w", "total", "D_org", "D_ab", "D_org0", "D_org1")), "mean", "sd", "ess_bulk")
a$common <- b$mean; a$z <- (a$mean - b$mean) / sqrt(a$sd^2 / a$ess_bulk + b$sd^2 / b$ess_bulk); print(as.data.frame(a), digits = 3); cat("divergences brms", sum(f1$diagnostic_summary()$num_divergent), "\n")
# the brm() call itself
bf1 <- lf_fit(d, ll, h28, chains = 2, warmup = 500, iter = 1000, cores = 2, seed = 5); print(summary(bf1)); print(summarise_draws(as_draws(bf1, variable = c("D_org", "D_ab", "D_total")), "mean", "sd")); print(prior_summary(bf1))
