# spicyR and SpaceANOVA on the label files written by confirm_design_study.py (2026-12-16). Resumable shards.
# Both tools run end to end with their own group test. Settings:
#   spicyR     (Canete et al. 2022) defaults, condition = group, subject = patient, from A to B.
#   SpaceANOVA (Seal et al. 2024) README settings: g function, Hard_ths 10, homogeneous, perm = TRUE, nPerm = 20; radii 0-150 by 10.
# Usage: Rscript run_r_competitors.R <out_dir> <n_rep> <shard> <n_shards>
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages({library(spicyR); library(SpaceANOVA); library(spatstat); library(dplyr); library(tidyr); library(fda.usc)})
a <- commandArgs(TRUE); out <- a[1]; R <- as.integer(a[2]); k <- as.integer(a[3]); K <- as.integer(a[4]); L <- "work"
SC <- c("random","smooth","exclusion","mediated","crossed","change","excl_change"); f <- file.path(out, sprintf("r_tools_shard%02d.csv", k))
J <- expand.grid(sc = SC, co = c("panc","crc"), rep = 0:(R-1), stringsAsFactors = FALSE); J <- J[(seq_len(nrow(J)) - 1) %% K == k, ]
if (file.exists(f)) { h <- read.csv(f); J <- J[!(paste(J$co, J$sc, J$rep) %in% paste(h$cohort, h$scenario, h$rep)), ] }
XY <- list(panc = read.csv(file.path(L, "panc_coords.csv")), crc = read.csv(file.path(L, "crc_coords.csv")))
spicy1 <- function(d) tryCatch({
  cc <- data.frame(imageID = paste0("i", d$img), cellType = d$type, x = d$x, y = d$y, condition = factor(d$group), subject = paste0("p", d$patient))
  fit <- suppressWarnings(suppressMessages(spicy(cc, condition = "condition", subject = "subject", from = "A", to = "B", imageID = "imageID",
                                                cellType = "cellType", spatialCoords = c("x","y"), verbose = FALSE)))
  t <- topPairs(fit, n = Inf); w <- grep("A__B", rownames(t)); if (!length(w)) w <- 1; as.numeric(t$p.value[w[1]]) }, error = function(e) {message("spicyR: ", conditionMessage(e)); NA_real_})
# The multivariate test of SpaceANOVA 0.1.0 (MFanova.tests) builds its contrast by position: the first n_1 patients are taken as group 1. Rows must be sorted by group.
sa1 <- function(d) tryCatch({
  d <- d[order(d$group), ]; g1 <- d$group[!duplicated(d$patient)]; stopifnot(!is.unsorted(g1))
  s <- data.frame(Group = factor(d$group), ID = factor(d$patient), imageID = factor(d$img), x = d$x, y = d$y, cellType = factor(d$type))
  p <- p_extract(suppressWarnings(suppressMessages(All_in_one(data = s, fixed_r = seq(0, 150, 10), Summary_function = "g", Hard_ths = 10, homogeneous = TRUE,
                 interaction_adjustment = TRUE, perm = TRUE, nPerm = 20, print = FALSE, cores = 1)))); c(p[[1]]["A","B"], p[[2]]["A","B"]) }, error = function(e) {message("SpaceANOVA: ", conditionMessage(e)); c(NA_real_, NA_real_)})
for (i in seq_len(nrow(J))) {
  j <- J[i, ]; b <- file.path(L, sprintf("%s_%s_%03d.bin", j$co, j$sc, j$rep)); d <- XY[[j$co]]
  while (!file.exists(b) || file.size(b) != nrow(d)) Sys.sleep(20)                      # wait for the Python stage
  d$type <- ifelse(readBin(b, "integer", nrow(d), size = 1, signed = FALSE) == 1, "A", "B"); set.seed(9000000 + 14 * j$rep + match(j$sc, SC) + 7 * (j$co == "crc"))
  t0 <- Sys.time(); s <- spicy1(d); t1 <- Sys.time(); u <- sa1(d); t2 <- Sys.time()
  r <- data.frame(cohort = j$co, scenario = j$sc, rep = j$rep, spicyr = s, sa_univ = u[1], sa_mult = u[2], s_spicy = as.numeric(difftime(t1, t0, units = "secs")), s_sa = as.numeric(difftime(t2, t1, units = "secs")))
  write.table(r, f, sep = ",", row.names = FALSE, col.names = !file.exists(f), append = file.exists(f))
}
