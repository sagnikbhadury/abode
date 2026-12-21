# ABODE with the signed asymmetry, real data. Rscript fit_real_asymmetry.R <real|test>   LOCKED until the false-positive check is scored (ASYMMETRY_EXTENSION.md).
# "test" runs the same code on simulated labels (scenario change, replicate 0, pancreas) and writes nothing to the project.
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths())); source("model/asymmetry_brms.R"); mode <- commandArgs(TRUE)[1]; OUT <- "../../revision_outputs/sdsi"
if (mode == "real" && !file.exists(file.path(OUT, "asymmetry_false_positive.csv"))) stop("LOCKED: the false-positive check has not been scored")
D <- "work"
if (mode == "real") { A <- read.csv(file.path(D, "real/asym.csv"), colClasses = c(patient = "character")); A$set75 <- A$set75 == "True" } else { A <- read.csv(file.path(D, "asym/panc_change.csv")); A <- A[A$rep == 0, ]; A$cohort <- "panc"; A$radius <- 30; A$a <- "CD4 T cell"; A$b <- "CD8 T cell"; A$set75 <- TRUE }
M <- cmdstan_model(file.path(D, "asym/stan/asymmetry.stan")); norm <- function(z) { z <- trimws(unlist(strsplit(z, "\n")), "right"); z[z != ""] }; stopifnot(identical(norm(readLines(file.path(D, "asym/stan/asymmetry.stan"))), norm(as.character(sa_stancode(A[A$cohort == "panc" & A$radius == 30, ])))))   # the calibrated program
Q <- c("D_total", "D_org", "D_ab", "D_org_at0", "D_org_at1", "b[2]", "omega", "r", "kappa"); rows <- list()
fit <- function(name, d, main = FALSE, mod = M, sd_th = .5) { s <- sa_standata(d, sd_th); go <- function(ad, it) mod$sample(data = s, chains = 4, parallel_chains = 2, iter_warmup = it, iter_sampling = it, adapt_delta = ad, init = .5, seed = 20261218, refresh = 0, show_messages = FALSE, show_exceptions = FALSE)
  chk <- function(f) { stopifnot(f$return_codes() == 0); v <- summarise_draws(f$draws(c(paste0("b[", 1:7, "]"), "omega", "r", "kappa", "D_org", "D_ab")), "rhat", "ess_bulk", "ess_tail"); c(max(v$rhat), min(v$ess_bulk, v$ess_tail), sum(f$diagnostic_summary("divergences", quiet = TRUE)$num_divergent)) }
  f <- go(.95, 1000); k <- chk(f); if (k[1] > 1.01 || k[2] < 400 || k[3] > 0) { f <- go(.99, 4000); k <- chk(f) }
  x <- f$draws(Q, format = "draws_matrix"); for (q in Q) { v <- as.numeric(x[, q]); rows[[length(rows) + 1]] <<- data.frame(analysis = name, images = nrow(d), patients = length(unique(d$patient)), quantity = q, mean = mean(v), median = median(v), sd = sd(v), lo = quantile(v, .025)[[1]], hi = quantile(v, .975)[[1]], pd = max(mean(v > 0), mean(v < 0)), rhat = k[1], ess = k[2], div = k[3]) }
  if (main) { b <- f$draws(c(paste0("b[", 1:7, "]"), "omega", "kappa"), format = "draws_matrix"); i <- round(seq(1, nrow(b), length.out = 1000)); set.seed(1)          # posterior predictive check: share outside +-100, mean, SD, skewness by group
    yr <- sapply(i, function(h) 50 * rnorm(s$N, as.vector(s$X %*% as.numeric(b[h, 1:7])), sqrt(as.numeric(b[h, "omega"])^2 + as.numeric(b[h, "kappa"])^2 * s$v))); T <- function(y, g) { y <- y[d$x == g]; c(mean = mean(y), sd = sd(y), skew = mean((y - mean(y))^3) / sd(y)^3, outside = mean(abs(y) > 100)) }
    cat("\nPredictive check:", name, "\n"); for (g in 0:1) { o <- T(d$y, g); z <- apply(yr, 2, T, g = g); print(round(rbind(observed = o, predicted = rowMeans(z), p = rowMeans(z >= o)), 3)) } } }
P <- A[A$cohort == "panc", ]; m <- P[P$radius == 30, ]
fit("panc main", m, TRUE)
fit("panc >=10 of each", m[m$na >= 10 & m$nb >= 10, ]); fit("panc regional separation set", m[m$set75, ])
if (mode == "real") { for (r in c(10, 20, 40, 50)) fit(sprintf("panc radius %d", r), P[P$radius == r, ])
  sf <- file.path(D, "asym/stan/asymmetry_th25.stan"); writeLines(sa_stancode(m, .25), sf); fit("panc interaction prior SD 0.25", m, mod = cmdstan_model(sf), sd_th = .25)
  C <- A[A$cohort == "crc" & A$radius == 30, ]; C$pair <- paste(C$a, "|", C$b); n <- table(C$pair, C$x); keep <- rownames(n)[apply(n, 1, min) >= 10]; cat("CRC pairs:", length(keep), "\n"); stopifnot(length(keep) == 118)
  for (p in keep) fit(paste("crc", p), C[C$pair == p, ]) }
R <- do.call(rbind, rows); w <- grepl("^crc", R$analysis) & R$quantity %in% c("D_org", "D_total"); R$p <- NA; R$q <- NA                  # Benjamini-Yekutieli on 2 (1 - pd); tail areas from the posterior mean and SD
if (any(w)) { R$p[w] <- 2 * pnorm(-abs(R$mean[w] / R$sd[w])); for (q in c("D_org", "D_total")) { z <- w & R$quantity == q; R$q[z] <- p.adjust(R$p[z], "BY") } }
if (mode == "real") write.csv(R, file.path(OUT, "asymmetry_bayes.csv"), row.names = FALSE) else print(cbind(R[1:4], round(R[5:13], 3)))
