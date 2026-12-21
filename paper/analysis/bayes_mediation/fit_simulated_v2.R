# Fit the brms-generated program to every simulated data set that has no result yet. Rscript fit_simulated_v2.R <pattern> <n_expected> <workers>
# Section 6 decision quantity: pd = max{P(D_org > 0), P(D_org < 0)}; crossed is scored by intervals around the true D_org. Section 7a: ranks of the true values.
a <- commandArgs(TRUE); here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))); D <- Sys.getenv("LABELFIELD_OUT", "work/bayes")
# Version 2 (17 Dec 2026, after the pipeline review): every chain must return all its draws; failed data sets are retried in at most 3 passes, after all others; first errors are kept; .rds files appear by rename; exit status 1 when incomplete.
RES <- file.path(D, "fits_v2"); dir.create(RES, FALSE); source(file.path(here, "model/labelfield_brms.R")); library(parallel); W <- as.integer(a[3]); need <- as.integer(a[2]); FAILS <- new.env()
names_ <- function() { f <- list.files(D, paste0("^", a[1], ".*[0-9]\\.csv$")); sub("\\.csv$", "", f) }; todo <- function() { j <- setdiff(names_(), sub("\\.rds$", "", list.files(RES, "[0-9]\\.rds$"))); k <- vapply(j, function(n) as.numeric(get0(n, FAILS, inherits = FALSE, ifnotfound = 0)), 0); j <- j[k < 3]; j[order(k[k < 3])] }
H <- sapply(c("panc", "crc", if (file.exists(file.path(D, "h_hcc.csv"))) "hcc"), function(n) scan(file.path(D, paste0("h_", n, ".csv")), quiet = TRUE)); TD <- read.csv(file.path(D, "true_D.csv")); PAR <- c(paste0("b[", 1:7, "]"), "omega", "r", "w[1]", "w[2]", "w[3]")
rd <- function(n) { d <- read.csv(file.path(D, paste0(n, ".csv"))); list(d = d, ll = as.matrix(d[paste0("l", 1:28)]), h = H[, strsplit(n, "_")[[1]][2]]) }
while (!length(names_())) Sys.sleep(15)
z <- rd(names_()[1]); src <- file.path(D, "labelfield_sim.stan"); writeLines(lf_stancode(z$d, z$ll, z$h), src); EXE <- cmdstan_model(src)$exe_file()
one <- function(n) { o <- NULL; err <- character()
  for (t in 1:3) { o <- tryCatch({ z <- rd(n); s <- lf_standata(z$d, z$ll, z$h); seed <- strtoi(substr(digest::digest(paste(n, t), "md5", serialize = FALSE), 1, 7), 16L) + 1L; tmp <- tempfile("cs"); dir.create(tmp)
    go <- function(ch, wu, it, ad) { f <- cmdstan_model(exe_file = EXE)$sample(s, chains = ch, parallel_chains = 1, iter_warmup = wu, iter_sampling = it, adapt_delta = ad, init = .5, seed = seed, refresh = 0, show_messages = FALSE, show_exceptions = FALSE, output_dir = tmp, diagnostics = NULL)
      if (any(f$return_codes() != 0) || !identical(as.integer(dim(f$draws("D_org"))[1:2]), as.integer(c(it, ch)))) stop("a chain did not finish"); f }
    chk <- function(f) { q <- summarise_draws(f$draws(c(PAR, "D_org", "D_total", "D_ab")), "rhat", "ess_bulk", "ess_tail"); c(rhat = max(q$rhat), ess = min(q$ess_bulk, q$ess_tail), div = sum(f$sampler_diagnostics()[, , "divergent__"])) }
    f <- go(2, 500, 1000, .95); k <- chk(f); refit <- k["rhat"] > 1.01 || k["ess"] < 400 || k["div"] > 0; k1 <- k; if (refit) { f <- go(4, 1000, 2000, .99); k <- chk(f) }
    x <- as_draws_matrix(f$draws(c(PAR, "D_org", "D_ab", "D_total", "D_org_at0", "D_org_at1", "D_org_fix"))); g <- as.numeric(x[, "D_org"]); p <- strsplit(n, "_")[[1]]; tr <- read.csv(file.path(D, paste0(n, ".truth.csv")), check.names = FALSE)
    r <- data.frame(name = n, kind = p[1], cohort = p[2], scenario = if (p[1] == "plas") paste(p[3:(length(p) - 1)], collapse = "_") else "sbc", rep = as.integer(p[length(p)]), mean = mean(g), sd = sd(g), p_pos = mean(g > 0), ab = mean(x[, "D_ab"]), total = mean(x[, "D_total"]),
      pd = max(mean(g > 0), mean(g < 0)), rhat = k[["rhat"]], ess = k[["ess"]], div = k[["div"]], refit = unname(refit), rhat1 = k1[["rhat"]], div1 = k1[["div"]], smc = tr$smc, smc_gap = tr$smc_gap, min_ess_table = tr$min_ess, ep_ok = as.logical(tr$ep_ok), tries = t, ndraws = nrow(x), first_error = if (length(err)) err[1] else NA_character_)
    for (cc in c(.975, .985, .99, .995)) r[[paste0("call_", cc)]] <- r$pd > cc
    td <- TD$D_org[TD$cohort == r$cohort & TD$scenario == r$scenario]
    if (length(td)) for (cc in c(.975, .985, .99, .995)) { q <- quantile(g, c(1 - cc, cc)); r[[paste0("miss_", cc)]] <- td < q[[1]] || td > q[[2]] }
    if (p[1] == "sbc") { v <- c(PAR, "D_org_fix"); m <- nrow(x); i <- round(seq(1, m, length.out = 199)); rk <- sapply(v, function(q) sum(as.numeric(x[i, q]) < tr[[q]])); q90 <- sapply(v, function(q) { e <- quantile(as.numeric(x[, q]), c(.05, .95)); tr[[q]] >= e[[1]] && tr[[q]] <= e[[2]] })
      r <- cbind(r, t(setNames(rk, paste0("rank.", v))), t(setNames(q90, paste0("cov90.", v)))) }
    unlink(tmp, recursive = TRUE); r }, error = function(e) conditionMessage(e)); if (is.data.frame(o)) break; err <- c(err, gsub("[\r\n]+", " ", o)) }
  if (is.data.frame(o)) { q <- file.path(RES, paste0(n, ".rds.tmp")); saveRDS(o, q); file.rename(q, file.path(RES, paste0(n, ".rds"))) } else cat(n, o, "\n", file = file.path(D, "errors.txt"), append = TRUE); if (is.data.frame(o)) NULL else n }
cl <- makeCluster(W); invisible(clusterEvalQ(cl, {library(brms); library(cmdstanr); library(posterior)})); clusterExport(cl, setdiff(ls(globalenv()), "cl"))
idle <- 0; repeat { j <- todo(); if (length(j)) { b <- unlist(parLapplyLB(cl, head(j, 5 * W), one, chunk.size = 1)); for (n in b) assign(n, get0(n, FAILS, inherits = FALSE, ifnotfound = 0) + 1, FAILS); idle <- 0 } else { if (length(names_()) >= need || idle > 60) break; idle <- idle + 1; Sys.sleep(30) } }
stopCluster(cl); got <- length(list.files(RES, paste0("^", a[1], ".*[0-9]\\.rds$"))); bad <- ls(FAILS)[vapply(ls(FAILS), function(n) get(n, FAILS) >= 3, TRUE)]
cat(if (got == need) "done" else "INCOMPLETE, do not score:", a[1], got, "of", need, if (length(bad)) paste("failed:", paste(bad, collapse = " ")), "\n"); if (got != need) quit(status = 1)
