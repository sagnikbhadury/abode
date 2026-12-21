# Checks of the HCC and CRC main-pair regional-separation fits (19 Dec 2026); the pancreas version is checks_panc_field.R. CO=hcc|crc in the environment.
#   Rscript checks_field.R draws   refit with the seed of the real-data script (must reproduce the stored D_org), keep draws locally, draws for the predictive check
#   Rscript checks_field.R post    abundance overlap, images at the likelihood floor, predictive-check summary (after checks_field.py ppc)
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths())); source("model/labelfield_brms.R"); mode <- commandArgs(TRUE)[1]; CO <- Sys.getenv("CO")
OUT <- "../../revision_outputs/sdsi"; D <- "work"; L <- paste0("l", 1:28); RES <- file.path(OUT, sprintf("field_%s_checks.csv", CO))
P <- read.csv(file.path(D, sprintf("real/field_%s.csv", CO))); if (CO == "crc") P <- P[P$a == "B cells" & P$b == "CD163+ macros", ]
NAME <- c(hcc = "hcc vascular tumour emboli", crc = "crc B cells | CD163+ macros")[CO]; STORE <- c(hcc = "field_bayes_hcc.csv", crc = "field_bayes.csv")[CO]
h0 <- scan(file.path(D, sprintf("bayes/h_%s.csv", CO)), quiet = TRUE); cat(CO, "images", nrow(P), "\n")
lvl <- function(m, sd, cut, dv, vS) vS + rowSums(pnorm((matrix(cut, length(m), length(cut), byrow = TRUE) - m) / sd) * dv)
row <- function(check, quantity, mean, lo = NA, hi = NA, pd = NA) data.frame(check = check, quantity = quantity, mean = mean, lo = lo, hi = hi, pd = pd)
if (mode == "draws") {
  f <- file.path(D, "real", sprintf("field_checks_%s.stan", CO)); writeLines(lf_stancode(P, as.matrix(P[L]), h0, .5), f); mod <- cmdstan_model(f); s <- lf_standata(P, as.matrix(P[L]), h0, .5)
  go <- function(ad, it) mod$sample(data = s, chains = 4, parallel_chains = 2, iter_warmup = it, iter_sampling = it, adapt_delta = ad, init = .5, seed = 20261218, refresh = 0, show_messages = FALSE, show_exceptions = FALSE)
  chk <- function(f) { v <- summarise_draws(f$draws(c(paste0("b[", 1:7, "]"), "omega", "r", "w[1]", "w[2]", "D_org", "D_ab")), "rhat", "ess_bulk", "ess_tail"); c(max(v$rhat), min(v$ess_bulk, v$ess_tail), sum(f$diagnostic_summary("divergences", quiet = TRUE)$num_divergent)) }
  z <- go(.95, 1000); k <- chk(z); if (k[1] > 1.01 || k[2] < 400 || k[3] > 0) { z <- go(.99, 4000); k <- chk(z) }
  x <- z$draws(format = "draws_matrix"); x <- x[, grep("^(b\\[|omega|r$|u\\[|w\\[|D_)", colnames(x))]; write.csv(as.data.frame(x), file.path(D, sprintf("real/%s_draws.csv", CO)), row.names = FALSE)
  B <- read.csv(file.path(OUT, STORE)); B <- B[B$analysis == NAME & B$quantity == "D_org", ]; cat("reproduced D_org", mean(x[, "D_org"]), "stored", B$mean, "| diagnostics", k, "\n"); stopifnot(abs(mean(x[, "D_org"]) - B$mean) < 1e-9)
  set.seed(20261219); id <- sample(nrow(x), 200); X <- s$X; rid <- s$rid
  pp <- do.call(rbind, lapply(id, function(t) { b <- as.numeric(x[t, paste0("b[", 1:7, "]")]); om <- as.numeric(x[t, "omega"]); r <- as.numeric(x[t, "r"]); m <- drop(X %*% b); sd <- rep(sqrt(om^2 + .01), nrow(X))
    w <- rid > 0; if (any(w)) { m[w] <- m[w] + om * sqrt(r) * as.numeric(x[t, paste0("u[", rid[w], "]")]); sd[w] <- sqrt(om^2 * (1 - r) + .01) }
    data.frame(draw = t, img = P$img, m = m, sd = sd, w1 = as.numeric(x[t, "w[1]"]), w2 = as.numeric(x[t, "w[2]"]), w3 = as.numeric(x[t, "w[3]"])) }))
  write.csv(pp, file.path(D, sprintf("real/%s_draws_ppc.csv", CO)), row.names = FALSE); cat("predictive-check draws written\n")
}
if (mode == "post") {
  x <- read.csv(file.path(D, sprintf("real/%s_draws.csv", CO)), check.names = FALSE); s <- lf_standata(P, as.matrix(P[L]), h0, .5); X <- s$X; g <- P$x; R <- list()
  for (v in c("m1", "m2")) for (a in 0:1) { o <- P[[v]][g == 1 - a]; R[[length(R) + 1]] <- row("overlap", sprintf("%s group %d inside range of group %d", v, a, 1 - a), mean(P[[v]][g == a] >= min(o) & P[[v]][g == a] <= max(o))) }
  for (a in 0:1) { o <- P[g == 1 - a, ]; R[[length(R) + 1]] <- row("overlap", sprintf("group %d inside both ranges of group %d", a, 1 - a), mean(P$m1[g == a] >= min(o$m1) & P$m1[g == a] <= max(o$m1) & P$m2[g == a] >= min(o$m2) & P$m2[g == a] <= max(o$m2))) }
  pm <- colMeans(x); b <- pm[paste0("b[", 1:7, "]")]; om <- pm["omega"]; r <- pm["r"]; w <- pm[paste0("w[", 1:3, "]")]
  m <- drop(X %*% b); sd <- rep(sqrt(om^2 + .01), nrow(X)); k <- s$rid > 0; if (any(k)) { m[k] <- m[k] + om * sqrt(r) * pm[paste0("u[", s$rid[k], "]")]; sd[k] <- sqrt(om^2 * (1 - r) + .01) }
  A <- w[1] * s$L[1, , ] + w[2] * s$L[2, , ] + w[3] * s$L[3, , ]; R[[length(R) + 1]] <- row("floor", "images with likelihood below 1e-10 at the posterior mean", sum(lvl(m, sd, s$lcut, A[, 1:9] - A[, 2:10], A[, 10]) < 1e-10))
  f <- file.path(D, sprintf("real/%s_ppc_rep.csv", CO)); if (file.exists(f)) { ob <- read.csv(file.path(D, sprintf("real/%s_ppc_obs.csv", CO))); rp <- as.matrix(read.csv(f, header = FALSE)); stopifnot(all(ob$img == P$img)); pi <- rowMeans(rp >= ob$obs)
    st <- function(fn, nm) { tr <- apply(rp, 2, fn); row("ppc", nm, fn(ob$obs), quantile(tr, .025)[[1]], quantile(tr, .975)[[1]], mean(tr >= fn(ob$obs))) }
    R[[length(R) + 1]] <- rbind(st(function(v) mean(v[g == 0]), "mean Moran I, group 0"), st(function(v) mean(v[g == 1]), "mean Moran I, group 1"), st(function(v) sd(v[g == 0]), "SD Moran I, group 0"), st(function(v) sd(v[g == 1]), "SD Moran I, group 1"),
      st(function(v) mean(v[g == 1]) - mean(v[g == 0]), "difference in mean Moran I, group 1 minus group 0"), row("ppc", c("images with predictive p below 0.025", "images with predictive p above 0.975"), c(sum(pi < .025), sum(pi > .975)))) }
  R <- do.call(rbind, R); write.csv(R, RES, row.names = FALSE); print(R, digits = 3)
}
