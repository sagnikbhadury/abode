# Section 7(a) of FORMULATION.md with notes N5, N6. Rscript score_sbc.R   (stops unless all 2 x 200 fits exist by name)
D <- Sys.getenv("LABELFIELD_OUT", "work/bayes")
V <- c(paste0("b[", 1:7, "]"), "omega", "r", "w[1]", "w[2]", "D_org_fix"); out <- list()
CO <- if (length(commandArgs(TRUE))) strsplit(commandArgs(TRUE)[1], ",")[[1]] else c("panc", "crc")   # cohort argument added 18 Dec (hcc)
for (co in CO) {
  f <- file.path(D, "fits_v2", sprintf("sbc_%s_%04d.rds", co, 0:199)); if (!all(file.exists(f))) stop(co, ": ", sum(!file.exists(f)), " fits missing, not scored")
  d <- do.call(rbind, lapply(f, readRDS)); stopifnot(nrow(d) == 200, all(d$ndraws %in% c(2000, 8000)))
  p <- sapply(V, function(v) { k <- d[[paste0("rank.", v)]]; stopifnot(k >= 0, k <= 199); chisq.test(table(factor(k %/% 20, 0:9)))$p.value })
  cv <- sapply(V, function(v) sum(d[[paste0("cov90.", v)]])); need <- cv[c("b[2]", "D_org_fix")]
  out[[co]] <- if (all(p > .05 / 12) && all(need >= 168 & need <= 190)) "PASS" else if (all(p > .0005) && all(need >= 162 & need <= 196)) "NARROW" else "FAIL"   # N8
  cat("\n==", co, "==\n"); print(data.frame(uniformity_p = signif(p, 3), cover90_of_200 = cv, required = V %in% c("b[2]", "D_org_fix")))
  cat("refitted", sum(d$refit), "; still rhat > 1.01 or ESS < 400:", sum(d$rhat > 1.01 | d$ess < 400), "; with divergences:", sum(d$div > 0), "; retried after an error:", sum(d$tries > 1), "\n", "RESULT", co, out[[co]], "\n") }
cat("\nOverall:", if (all(unlist(out) == "PASS")) "PASS" else if (any(unlist(out) == "FAIL")) "FAIL" else "NARROW", "\n")
