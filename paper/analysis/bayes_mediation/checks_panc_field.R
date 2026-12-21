# Checks of the pancreas regional-separation fit, FORMULATION.md section 5 (fallback shift) and section 7 (written 19 Dec 2026).
#   Rscript checks_panc_field.R draws   main fit again with the seed of fit_real_field.R, draws kept (local, private); must reproduce field_bayes.csv
#   Rscript checks_panc_field.R post    abundance overlap, images at the likelihood floor, tipping point, posterior predictive summary (after checks_panc.py ppc)
#   Rscript checks_panc_field.R sens    refits: SMC grid points shifted by +/-0.5; squares of side 50/150/200 where their tables exist
# Results: revision_outputs/sdsi/field_panc_checks.csv. Draws and replicated data stay in work/real.
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths())); source("model/labelfield_brms.R"); mode <- commandArgs(TRUE)[1]
OUT <- "../../revision_outputs/sdsi"; D <- "work"; L <- paste0("l", 1:28); RES <- file.path(OUT, "field_panc_checks.csv")
P <- read.csv(file.path(D, "real/field_panc.csv")); stopifnot(nrow(P) == 75); h0 <- scan(file.path(D, "bayes/h_panc.csv"), quiet = TRUE)
Q <- c("D_total", "D_org", "D_ab", "D_org_at0", "D_org_at1")
prog <- function(d, h) { f <- file.path(D, "real", "field_checks.stan"); writeLines(lf_stancode(d, as.matrix(d[L]), h, .5), f); cmdstan_model(f) }
fit1 <- function(d, h, mod) { s <- lf_standata(d, as.matrix(d[L]), h, .5)          # settings of fit_real_field.R
  go <- function(ad, it) mod$sample(data = s, chains = 4, parallel_chains = 2, iter_warmup = it, iter_sampling = it, adapt_delta = ad, init = .5, seed = 20261218, refresh = 0, show_messages = FALSE, show_exceptions = FALSE)
  chk <- function(f) { stopifnot(f$return_codes() == 0); v <- summarise_draws(f$draws(c(paste0("b[", 1:7, "]"), "omega", "r", "w[1]", "w[2]", "D_org", "D_ab")), "rhat", "ess_bulk", "ess_tail"); c(max(v$rhat), min(v$ess_bulk, v$ess_tail), sum(f$diagnostic_summary("divergences", quiet = TRUE)$num_divergent)) }
  f <- go(.95, 1000); k <- chk(f); if (k[1] > 1.01 || k[2] < 400 || k[3] > 0) { f <- go(.99, 4000); k <- chk(f) }; list(f = f, k = k, s = s) }
summ <- function(name, x, k) do.call(rbind, lapply(Q, function(q) { v <- as.numeric(x[, q]); data.frame(check = name, quantity = q, mean = mean(v), lo = quantile(v, .025)[[1]], hi = quantile(v, .975)[[1]], pd = max(mean(v > 0), mean(v < 0)), rhat = k[1], ess = k[2], div = k[3]) }))
save <- function(R) { if (file.exists(RES)) { o <- read.csv(RES); R <- rbind(o[!o$check %in% R$check, ], R) }; write.csv(R, RES, row.names = FALSE) }
lvl <- function(m, sd, cut, dv, vS) vS + rowSums(pnorm((matrix(cut, length(m), length(cut), byrow = TRUE) - m) / sd) * dv)   # lf_level_mean

if (mode == "draws") {
  z <- fit1(P, h0, prog(P, h0)); x <- z$f$draws(format = "draws_matrix"); keep <- grep("^(b\\[|omega|r$|u\\[|w\\[|D_)", colnames(x))
  write.csv(as.data.frame(x[, keep]), file.path(D, "real/panc_draws.csv"), row.names = FALSE)
  B <- read.csv(file.path(OUT, "field_bayes.csv")); B <- B[B$analysis == "panc main" & B$quantity == "D_org", ]
  cat("reproduced D_org mean", mean(x[, "D_org"]), "stored", B$mean, "| diagnostics", z$k, "\n"); stopifnot(abs(mean(x[, "D_org"]) - B$mean) < 1e-9)
  s <- z$s; set.seed(20261219); id <- sample(nrow(x), 200); X <- s$X; rid <- s$rid                  # 200 draws for the predictive check
  pp <- do.call(rbind, lapply(id, function(t) { b <- as.numeric(x[t, paste0("b[", 1:7, "]")]); om <- x[t, "omega"]; r <- x[t, "r"]; m <- drop(X %*% b); sd <- rep(sqrt(om^2 + .01), nrow(X))
    w <- rid > 0; if (any(w)) { m[w] <- m[w] + om * sqrt(r) * as.numeric(x[t, paste0("u[", rid[w], "]")]); sd[w] <- sqrt(om^2 * (1 - r) + .01) }
    data.frame(draw = t, img = P$img, m = m, sd = sd, w1 = x[t, "w[1]"], w2 = x[t, "w[2]"], w3 = x[t, "w[3]"]) }))
  write.csv(pp, file.path(D, "real/panc_draws_ppc.csv"), row.names = FALSE); cat("predictive-check draws written\n")
}

if (mode == "post") {
  x <- read.csv(file.path(D, "real/panc_draws.csv"), check.names = FALSE); s <- lf_standata(P, as.matrix(P[L]), h0, .5); X <- s$X; R <- list()
  # (1) overlap of abundance: share of each group's images inside the range of the other group, total count (z1) and ratio (z2)
  g <- P$x; for (v in c("m1", "m2")) for (a in 0:1) { o <- P[[v]][g == 1 - a]; R[[length(R) + 1]] <- data.frame(check = "overlap", quantity = sprintf("%s group %d inside range of group %d", v, a, 1 - a), mean = mean(P[[v]][g == a] >= min(o) & P[[v]][g == a] <= max(o)), lo = NA, hi = NA, pd = NA, rhat = NA, ess = NA, div = NA) }
  for (a in 0:1) { o <- P[g == 1 - a, ]; R[[length(R) + 1]] <- data.frame(check = "overlap", quantity = sprintf("group %d inside both ranges of group %d", a, 1 - a), mean = mean(P$m1[g == a] >= min(o$m1) & P$m1[g == a] <= max(o$m1) & P$m2[g == a] >= min(o$m2) & P$m2[g == a] <= max(o$m2)), lo = NA, hi = NA, pd = NA, rhat = NA, ess = NA, div = NA) }
  # (2) images at the likelihood floor at the posterior mean (likelihood of the image below 1e-10 before the 1e-12 floor)
  pm <- colMeans(x); b <- pm[paste0("b[", 1:7, "]")]; om <- pm["omega"]; r <- pm["r"]; w <- pm[paste0("w[", 1:3, "]")]
  m <- drop(X %*% b); sd <- rep(sqrt(om^2 + .01), nrow(X)); k <- s$rid > 0; m[k] <- m[k] + om * sqrt(r) * pm[paste0("u[", s$rid[k], "]")]; sd[k] <- sqrt(om^2 * (1 - r) + .01)
  A <- w[1] * s$L[1, , ] + w[2] * s$L[2, , ] + w[3] * s$L[3, , ]; lik <- lvl(m, sd, s$lcut, A[, 1:9] - A[, 2:10], A[, 10])
  R[[length(R) + 1]] <- data.frame(check = "floor", quantity = "images with likelihood below 1e-10 at the posterior mean", mean = sum(lik < 1e-10), lo = NA, hi = NA, pd = NA, rhat = NA, ess = NA, div = NA)
  # (3) tipping point: an unmeasured factor that differs between the groups shifts the lesion coefficient (log sigma scale) by k toward zero
  Dk <- function(kk) { set.seed(1); pid <- s$pid; nimg <- s$nimg; hw0 <- s$h; sapply(seq_len(nrow(x)), function(t) {
    b <- as.numeric(x[t, paste0("b[", 1:7, "]")]); b[2] <- b[2] + kk; om <- x[t, "omega"]; hw <- drop(hw0 %*% as.numeric(x[t, paste0("w[", 1:3, "]")])); sdm <- sqrt(om^2 + .01)
    base <- b[1] + b[3] * X[, 3] + b[4] * X[, 4] + b[5] * X[, 5]; sl <- b[2] + b[6] * X[, 3] + b[7] * X[, 4]; e <- rexp(max(pid)); W <- sapply(1:2, function(gg) { v <- ifelse((X[, 2] > 0) == (gg == 2), e[pid] / nimg[pid], 0); v / sum(v) })
    M <- sapply(1:2, function(gg) lvl(base + (gg - 1.5) * sl, sdm, s$lcut, matrix(hw[1:9] - hw[2:10], nrow(X), 9, byrow = TRUE), hw[10])); G <- t(W) %*% M; .5 * ((G[1, 2] - G[1, 1]) + (G[2, 2] - G[2, 1])) }) }
  sg <- sign(mean(x[, "D_org"])); dir <- -sign(mean(x[, "b[2]"])); K <- seq(0, 1.5, by = .01); pdk <- NA; m0 <- NA
  for (kk in K) { v <- Dk(dir * kk); p <- mean(sign(v) == sg); if (is.na(pdk) && p <= .975) pdk <- kk; if (is.na(m0) && sign(mean(v)) != sg) m0 <- kk; if (!is.na(pdk) && !is.na(m0)) break }
  v0 <- Dk(0); cat("check: recomputed D_org", mean(v0), "stored", mean(x[, "D_org"]), "\n")
  sdi <- sqrt(mean(x[, "omega"])^2 + .01)
  R[[length(R) + 1]] <- data.frame(check = "tipping", quantity = c("shift of the lesion coefficient at which P(sign) falls to 0.975", "shift at which the posterior mean of D_org reaches zero", "posterior mean of the lesion coefficient b[2]", "between-image SD of log sigma", "posterior mean of b[3] (total count, per SD)"),
                                   mean = c(pdk, m0, mean(x[, "b[2]"]), sdi, mean(x[, "b[3]"])), lo = NA, hi = NA, pd = NA, rhat = NA, ess = NA, div = NA)
  # (4) posterior predictive check of Moran's I of the square residuals (checks_panc.py ppc)
  f <- file.path(D, "real/panc_ppc_rep.csv"); if (file.exists(f)) { ob <- read.csv(file.path(D, "real/panc_ppc_obs.csv")); rp <- as.matrix(read.csv(f, header = FALSE)); stopifnot(all(ob$img == P$img))
    pi <- rowMeans(rp >= ob$obs); st <- function(fn, nm) { tr <- apply(rp, 2, fn); data.frame(check = "ppc", quantity = nm, mean = fn(ob$obs), lo = quantile(tr, .025)[[1]], hi = quantile(tr, .975)[[1]], pd = mean(tr >= fn(ob$obs)), rhat = NA, ess = NA, div = NA) }
    R[[length(R) + 1]] <- rbind(st(function(v) mean(v[g == 0]), "mean Moran I, IPMN"), st(function(v) mean(v[g == 1]), "mean Moran I, PDAC"), st(function(v) sd(v[g == 0]), "SD Moran I, IPMN"), st(function(v) sd(v[g == 1]), "SD Moran I, PDAC"),
      st(function(v) mean(v[g == 1]) - mean(v[g == 0]), "difference in mean Moran I, PDAC minus IPMN"),
      data.frame(check = "ppc", quantity = c("images with predictive p below 0.025", "images with predictive p above 0.975"), mean = c(sum(pi < .025), sum(pi > .975)), lo = NA, hi = NA, pd = NA, rhat = NA, ess = NA, div = NA)) }
  R <- do.call(rbind, R); save(R); print(R[, 1:6], digits = 3)
}

if (mode == "sens") {
  R <- list(); fl <- file.path(D, "real/field_panc_smcflags.csv")
  if (file.exists(fl)) { F <- read.csv(fl); if (nrow(F)) for (sh in c(-.5, .5)) { d <- P; for (i in seq_len(nrow(F))) { j <- match(F$img[i], d$img); d[j, L[F$col[i]]] <- d[j, L[F$col[i]]] + sh }
      z <- fit1(d, h0, prog(d, h0)); R[[length(R) + 1]] <- summ(sprintf("SMC grid points shifted by %+.1f", sh), z$f$draws(Q, format = "draws_matrix"), z$k) } }
  for (sq in c(50, 150, 200)) { f <- file.path(D, sprintf("real/field_panc_sq%d.csv", sq)); if (!file.exists(f)) next
    d <- read.csv(f); stopifnot(all(d$img == P$img)); h <- scan(file.path(D, sprintf("real/h_panc_sq%d.csv", sq)), quiet = TRUE)
    z <- fit1(d, h, prog(d, h)); R[[length(R) + 1]] <- summ(sprintf("squares of side %d", sq), z$f$draws(Q, format = "draws_matrix"), z$k) }
  R <- do.call(rbind, R); save(R); print(R[R$quantity == "D_org", ], digits = 3)
}

if (mode == "trim") {   # refit on the images inside the abundance range shared by both groups (total count and ratio)
  rg <- function(v) c(max(tapply(P[[v]], P$x, min)), min(tapply(P[[v]], P$x, max))); a <- rg("m1"); b <- rg("m2")
  d <- P[P$m1 >= a[1] & P$m1 <= a[2] & P$m2 >= b[1] & P$m2 <= b[2], ]; cat("images kept", nrow(d), "of 75; IPMN", sum(d$x == 0), "PDAC", sum(d$x == 1), "patients", length(unique(d$patient)), "\n")
  z <- fit1(d, h0, prog(d, h0)); R <- summ(sprintf("shared abundance range only (%d images)", nrow(d)), z$f$draws(Q, format = "draws_matrix"), z$k); save(R); print(R, digits = 3)
}

if (mode == "scores") {   # per-image scores for survival (19 Dec 2026): abundance score = mu(x_i, m_i), the expected O given the image's group and abundance;
  # organization score = E(O_i | labels) - mu(x_i, m_i). Both averaged over posterior draws. Written locally only.
  x <- read.csv(file.path(D, "real/panc_draws.csv"), check.names = FALSE); s <- lf_standata(P, as.matrix(P[L]), h0, .5); X <- s$X; N <- nrow(X); set.seed(3); id <- sample(nrow(x), 1000)
  ab <- og <- matrix(0, N, length(id)); hm <- s$h                                     # h[s, f]
  for (k in seq_along(id)) { t <- id[k]; b <- as.numeric(x[t, paste0("b[", 1:7, "]")]); om <- x[t, "omega"]; r <- x[t, "r"]; w <- as.numeric(x[t, paste0("w[", 1:3, "]")])
    eta <- drop(X %*% b); hw <- drop(hm %*% w); sdm <- sqrt(om^2 + .01)
    pl <- function(m, sd) { c <- pnorm((matrix(s$lcut, N, 9, byrow = TRUE) - m) / sd); cbind(c, 1) - cbind(0, c) }   # P(level s), N x 10
    mu <- drop(pl(eta, sdm) %*% hw)
    m <- eta; sd <- rep(sdm, N); j <- s$rid > 0; m[j] <- m[j] + om * sqrt(r) * as.numeric(x[t, paste0("u[", s$rid[j], "]")]); sd[j] <- sqrt(om^2 * (1 - r) + .01)
    pr <- pl(m, sd); num <- 0; den <- 0
    for (f in 1:3) { a <- pr * s$L[f, , ] * w[f]; num <- num + drop(a %*% hm[, f]); den <- den + rowSums(a) }
    ab[, k] <- mu; og[, k] <- num / den - mu }
  out <- data.frame(patient = P$patient, img = P$img, x = P$x, abundance_score = rowMeans(ab), organization_score = rowMeans(og), log_ratio = P$m2)
  write.csv(out, file.path(D, "real/panc_field_scores.csv"), row.names = FALSE); cat("scores for", N, "images; correlation of the two scores", round(cor(out$abundance_score, out$organization_score), 3), "\n")
}
