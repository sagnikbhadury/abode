# Section 6 of FORMULATION.md. Rscript score_plas_field.R   Stops if any fit is missing. Writes the file that unlocks the real-data fits only when a threshold passes.
D <- "work/bayes"; n <- c(random = 200, smooth = 1000, exclusion = 1000, mediated = 1000, crossed = 1000, change = 300, excl_change = 300); C <- c(.975, .985, .99, .995); o <- list()
for (co in c("panc", "crc")) for (s in names(n)) { f <- file.path(D, "fits_v2", sprintf("plas_%s_%s_%04d.rds", co, s, seq_len(n[[s]]) - 1)); if (!all(file.exists(f))) stop(co, " ", s, ": ", sum(!file.exists(f)), " missing, not scored")
  l <- lapply(f, readRDS); v <- Reduce(intersect, lapply(l, names)); d <- do.call(rbind, lapply(l, `[`, v)); k <- sapply(C, function(c) sum(d[[paste0(if (s == "crossed") "miss_" else "call_", c)]])); names(k) <- paste0("n_", C)
  o[[paste(co, s)]] <- data.frame(cohort = co, scenario = s, N = n[[s]], t(k), check.names = FALSE, mean_est = mean(d$mean), refit = sum(d$refit), bad = sum(d$rhat > 1.01 | d$ess < 400), div = sum(d$div > 0), smc = mean(d$smc)) }
o <- do.call(rbind, o); rownames(o) <- NULL; z <- !o$scenario %in% c("change", "excl_change"); lim <- ifelse(o$scenario == "random", 9, 65)
ok <- sapply(C, function(c) all(o[[paste0("n_", c)]][z] <= lim[z])); print(o); cat("thresholds that pass every null cell:", if (any(ok)) C[ok] else "none", "\n")
cat(if (ok[1]) "PASS at 0.975\n" else if (any(ok)) paste("0.975 fails; confirmation round needed at", C[ok][1], "\n") else "NOT VALID: make no call\n")
write.csv(o, if (ok[1]) "../../revision_outputs/sdsi/field_false_positive.csv" else "../../revision_outputs/sdsi/field_false_positive_NOT_PASSED.csv", row.names = FALSE)
