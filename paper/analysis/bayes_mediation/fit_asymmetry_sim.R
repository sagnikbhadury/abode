# Checks (a) and (b) of ASYMMETRY_EXTENSION.md. Rscript fit_asymmetry_sim.R <sbc|plas> <workers> [max per scenario] [cohorts, default panc,crc; hcc added 18 Dec]   Resumable.
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths())); source("model/asymmetry_brms.R"); library(parallel)
a <- commandArgs(TRUE); D <- "work/asym"; O <- file.path(D, "fits"); dir.create(O, FALSE, TRUE); B <- file.path(D, "stan"); dir.create(B, FALSE)
P <- c(paste0("b[", 1:7, "]"), "omega", "r", "kappa"); Q <- c("D_org", "D_ab", "D_total", "D_org_fix")
# cohort designs for calibration: the observed groups, patients and counts of the real analysis sets, not the asymmetry itself
design <- function(co) { d <- read.csv(file.path(D, sprintf("design_%s.csv", co))); stopifnot(nrow(d) == c(panc = 102, crc = 131, hcc = 237)[[co]]); d$y <- 0; d }
draw <- function(co, rep) {                                                 # parameters from the priors, data from the model
  set.seed(51700000 + 1000 * (co == "crc") + 2000 * (co == "hcc") + rep); d <- design(co); s <- sa_standata(d)
  b <- rnorm(7, 0, c(1, .5, 1, 1, .25, .5, .5)); om <- abs(rnorm(1, 0, .5)); r <- rbeta(1, 2, 2); k <- abs(rnorm(1)); u <- rnorm(s$J)
  y <- as.vector(s$X %*% b) + om * sqrt(r) * u[s$pid] + rnorm(s$N, 0, sqrt(om^2 * (1 - r) + k^2 * s$v)); s$Y <- y
  c1 <- b[2] + b[6] * s$X[, 3] + b[7] * s$X[, 4]; t <- c(b, om, r, k, 50 * .5 * (mean(c1[d$x == 0]) + mean(c1[d$x == 1]))); names(t) <- c(P, "D_org_fix"); list(s = s, truth = t) }
ols <- function(d) { X <- cbind(1, d$x, log1p(d$na), log1p(d$nb)); V <- solve(crossprod(X)); b <- V %*% crossprod(X, d$y); e <- as.vector(d$y - X %*% b); g <- rowsum(X * e, d$patient); G <- nrow(g); n <- nrow(X)
  v <- V %*% crossprod(g) %*% V * G / (G - 1) * (n - 1) / (n - 4); c(ols = b[2], ols_p = 2 * pt(-abs(b[2] / sqrt(v[2, 2])), G - 1)) }
run <- function(s, seed, id) { go <- function(ad, it) { f <- M$sample(data = s, chains = 4, parallel_chains = 1, iter_warmup = it, iter_sampling = it, adapt_delta = ad, init = .5, seed = seed, refresh = 0, show_messages = FALSE, show_exceptions = FALSE, output_dir = tempdir(), output_basename = id)
    if (any(f$return_codes() != 0) || !identical(as.integer(dim(f$draws("D_org"))[1:2]), as.integer(c(it, 4)))) stop("a chain did not finish")   # added 17 Dec 16:52
    d <- f$draws(c(P, Q), format = "draws_matrix"); S <- summarise_draws(d[, P], "rhat", "ess_bulk"); r <- list(d = d, rhat = max(S$rhat), ess = min(S$ess_bulk), div = sum(f$diagnostic_summary("divergences", quiet = TRUE)$num_divergent)); unlink(f$output_files()); r }
  z <- go(.95, 1000); z$refit <- z$rhat > 1.01 || z$ess < 400; if (z$refit) { z <- go(.99, 3000); z$refit <- TRUE }; z }
job <- function(j) { f <- file.path(O, sprintf("%s_%s_%s_%04d.rds", j$kind, j$co, j$sc, j$rep)); if (file.exists(f)) return(0)
  if (j$kind == "sbc") { q <- draw(j$co, j$rep); s <- q$s } else { d <- TAB[[paste0(j$co, "_", j$sc)]]; d <- d[d$rep == j$rep, ]; s <- sa_standata(d) }
  for (t in 1:3) { z <- tryCatch(run(s, 7000 + j$rep, sub(".rds", "", basename(f), fixed = TRUE)), error = function(e) if (t == 3) stop(e) else NULL); if (!is.null(z)) break; Sys.sleep(5) }
  d <- z$d; r <- data.frame(j, rhat = z$rhat, ess = z$ess, div = z$div, refit = z$refit, ndraws = nrow(d), tries = t)
  if (j$kind == "sbc") { i <- round(seq(1, nrow(d), length.out = 199)); for (p in names(q$truth)) { r[[paste0("rank.", p)]] <- sum(d[i, p] < q$truth[[p]]); w <- quantile(d[, p], c(.05, .95)); r[[paste0("cov90.", p)]] <- w[1] <= q$truth[[p]] && q$truth[[p]] <= w[2] } }
  else { for (p in Q) { r[[p]] <- mean(d[, p]); w <- quantile(d[, p], c(.025, .975)); r[[paste0(p, ".lo")]] <- w[1]; r[[paste0(p, ".hi")]] <- w[2]; r[[paste0(p, ".pd")]] <- max(mean(d[, p] > 0), mean(d[, p] < 0)) }; r <- cbind(r, t(ols(TAB[[paste0(j$co, "_", j$sc)]][TAB[[paste0(j$co, "_", j$sc)]]$rep == j$rep, ]))) }
  saveRDS(r, f); 1 }
kind <- a[1]; W <- as.integer(a[2]); mx <- if (length(a) > 2 && a[3] != "all") as.integer(a[3]) else Inf; CO <- if (length(a) > 3) strsplit(a[4], ",")[[1]] else c("panc", "crc"); R <- c(random = 500, smooth = 500, exclusion = 500, mediated = 500, crossed = 100, change = 100, excl_change = 100)
if (kind == "sbc") J <- expand.grid(rep = 0:(min(200, mx) - 1), sc = "prior", co = CO, stringsAsFactors = FALSE) else
  J <- do.call(rbind, lapply(names(R), function(s) expand.grid(rep = 0:(min(R[[s]], mx) - 1), sc = s, co = CO, stringsAsFactors = FALSE)))
J$kind <- kind; J <- J[!file.exists(file.path(O, sprintf("%s_%s_%s_%04d.rds", J$kind, J$co, J$sc, J$rep))), ]; cat("to do", nrow(J), "\n")
TAB <- if (kind == "plas") { k <- unique(paste0(J$co, "_", J$sc)); setNames(lapply(k, function(v) read.csv(file.path(D, paste0(v, ".csv")))), k) }
exe <- file.path(B, "asymmetry.exe"); sf <- file.path(B, "asymmetry.stan"); code <- sa_stancode(design("panc")); if (!file.exists(sf) || paste(readLines(sf), collapse = "\n") != sub("\n$", "", code)) writeLines(code, sf); M <- cmdstan_model(sf)
cl <- makeCluster(W, outfile = file.path(D, "workers.log")); clusterExport(cl, c("job", "D", "O", "P", "Q", "TAB", "sf", "design", "draw", "ols", "run")); invisible(clusterEvalQ(cl, { source("model/asymmetry_brms.R"); M <- cmdstan_model(sf); 0 }))
t0 <- Sys.time(); n <- unlist(parLapplyLB(cl, split(J, seq_len(nrow(J))), function(j) tryCatch(job(j), error = function(e) paste(j$co, j$sc, j$rep, conditionMessage(e))), chunk.size = 1)); stopCluster(cl)
cat("fitted", sum(n == 1), "in", format(Sys.time() - t0), "\n"); print(head(n[!n %in% c("0", "1")]))
