# ABODE with the regional separation, real data. Rscript fit_real_field.R <real|test>   LOCKED until the false-positive check is scored (FORMULATION.md section 7).
# "test": simulated tables (sbc_panc_0000), nothing written to the project.
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths())); source("model/labelfield_brms.R"); mode <- commandArgs(TRUE)[1]; OUT <- "../../revision_outputs/sdsi"; D <- "work"
if (mode == "real" && !file.exists(file.path(OUT, "field_false_positive.csv"))) stop("LOCKED: the false-positive check has not been scored")
L <- paste0("l", 1:28); h <- sapply(c("panc", "crc"), function(n) scan(file.path(D, "bayes", paste0("h_", n, ".csv")), quiet = TRUE)); Q <- c("D_total", "D_org", "D_ab", "D_org_at0", "D_org_at1", paste0("b[", 1:7, "]"), "omega", "r", "w[1]", "w[2]", "w[3]"); rows <- list()
P <- if (mode == "real") read.csv(file.path(D, "real/field_panc.csv")) else read.csv(file.path(D, "bayes/sbc_panc_0000.csv")); stopifnot(nrow(P) == 75)
prog <- function(sd_th) { f <- file.path(D, "real", sprintf("field_th%g.stan", sd_th)); writeLines(lf_stancode(P, as.matrix(P[L]), h[, "panc"], sd_th), f); cmdstan_model(f) }; M <- prog(.5)
fit <- function(name, d, co, mod = M, sd_th = .5, nc = 4) { s <- lf_standata(d, as.matrix(d[L]), h[, co], sd_th); go <- function(ad, it) mod$sample(data = s, chains = nc, parallel_chains = 2, iter_warmup = it, iter_sampling = it, adapt_delta = ad, init = .5, seed = 20261218, refresh = 0, show_messages = FALSE, show_exceptions = FALSE)
  chk <- function(f) { stopifnot(f$return_codes() == 0); v <- summarise_draws(f$draws(c(paste0("b[", 1:7, "]"), "omega", "r", "w[1]", "w[2]", "D_org", "D_ab")), "rhat", "ess_bulk", "ess_tail"); c(max(v$rhat), min(v$ess_bulk, v$ess_tail), sum(f$diagnostic_summary("divergences", quiet = TRUE)$num_divergent)) }
  f <- go(.95, 1000); k <- chk(f); if (k[1] > 1.01 || k[2] < 400 || k[3] > 0) { f <- go(.99, 4000); k <- chk(f) }
  x <- f$draws(Q, format = "draws_matrix"); for (q in Q) { v <- as.numeric(x[, q]); rows[[length(rows) + 1]] <<- data.frame(analysis = name, images = nrow(d), patients = length(unique(d$patient)), quantity = q, mean = mean(v), median = median(v), sd = sd(v), lo = quantile(v, .025)[[1]], hi = quantile(v, .975)[[1]], pd = max(mean(v > 0), mean(v < 0)), rhat = k[1], ess = k[2], div = k[3]) } }
fit("panc main", P, "panc"); fit("panc interaction prior SD 0.25", P, "panc", prog(.25), .25)
if (mode == "real") { C <- read.csv(file.path(D, "real/field_crc.csv")); for (p in split(C, C$pair)) fit(paste("crc", p$a[1], "|", p$b[1]), p, "crc") }
R <- do.call(rbind, rows); w <- grepl("^crc", R$analysis) & R$quantity == "D_org"; R$p <- NA; R$q <- NA; if (any(w)) { R$p[w] <- 2 * pnorm(-abs(R$mean[w] / R$sd[w])); R$q[w] <- p.adjust(R$p[w], "BY") }
if (mode == "real") write.csv(R, file.path(OUT, "field_bayes.csv"), row.names = FALSE) else print(cbind(R[c(1, 2, 4)], round(R[5:13], 3)))
