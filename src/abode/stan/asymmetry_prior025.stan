// generated with brms 2.23.0
functions {
  
  real proximity_lpdf(vector y, vector mu, vector v, real omega, real r, real kappa, vector u, array[] int rid) {
    int n = num_elements(y); vector[n] m = mu; vector[n] s2 = square(omega) + square(kappa) * v;
    for (i in 1:n) if (rid[i] > 0) { m[i] += omega * sqrt(r) * u[rid[i]]; s2[i] = square(omega) * (1 - r) + square(kappa) * v[i]; }
    return normal_lpdf(y | m, sqrt(s2));
  }

}
data {
  int<lower=1> N;  // total number of observations
  vector[N] Y;  // response variable
  int<lower=1> K;  // number of population-level effects
  matrix[N, K] X;  // population-level design matrix
  int prior_only;  // should the likelihood be ignored?
    int J;
    int JR;
    vector[N] v;
    array[N] int rid;
    array[N] int pid;
    array[J] int nimg;
}
transformed data {
}
parameters {
  vector[K] b;  // regression coefficients
    real<lower=0> omega; real<lower=0, upper=1> r; real<lower=0> kappa; vector[JR] u;

}
transformed parameters {
  // prior contributions to the log posterior
  real lprior = 0;
  lprior += normal_lpdf(b[1] | 0, 1);
  lprior += normal_lpdf(b[2] | 0, 0.5);
  lprior += normal_lpdf(b[3] | 0, 1);
  lprior += normal_lpdf(b[4] | 0, 1);
  lprior += normal_lpdf(b[5] | 0, 0.25);
  lprior += normal_lpdf(b[6] | 0, 0.25);
  lprior += normal_lpdf(b[7] | 0, 0.25);
}
model {
  
  target += normal_lpdf(omega | 0, 0.5) - normal_lccdf(0 | 0, 0.5);
  target += beta_lpdf(r | 2, 2);
  target += normal_lpdf(kappa | 0, 1) - normal_lccdf(0 | 0, 1);
  target += std_normal_lpdf(u);

  // likelihood including constants
  if (!prior_only) {
    // initialize linear predictor term
    vector[N] mu = rep_vector(0.0, N);
    mu += X * b;
    target += proximity_lpdf(Y | mu, v, omega, r, kappa, u, rid);
  }
  // priors including constants
  target += lprior;
}
generated quantities {
  
  real D_total; real D_org; real D_ab; real D_org_at0; real D_org_at1; real D_org_fix;
  {
    matrix[N, 2] W = rep_matrix(0, N, 2); matrix[N, 2] V = rep_matrix(0, N, 2); matrix[N, 2] M; matrix[2, 2] G; matrix[2, 2] H;
    vector[J] e; 
    vector[N] base = b[1] + b[3] * X[, 3] + b[4] * X[, 4] + b[5] * X[, 5];
    vector[N] slope = b[2] + b[6] * X[, 3] + b[7] * X[, 4];
    for (j in 1:J) e[j] = exponential_rng(1);
    for (i in 1:N) { int g = X[i, 2] > 0 ? 2 : 1; W[i, g] = e[pid[i]] / nimg[pid[i]]; V[i, g] = 1; }
    for (g in 1:2) {
      W[, g] /= sum(W[, g]); V[, g] /= sum(V[, g]);
      M[, g] = 50 * (base + (g - 1.5) * slope);
    }
    G = W' * M;                                          // G[a, g] = mean of mu(x = g, M) over the abundance of group a
    H = V' * M;                                          // same with fixed, equal image weights (calibration only, section 7)
    D_org_at0 = G[1, 2] - G[1, 1]; D_org_at1 = G[2, 2] - G[2, 1];
    D_org = 0.5 * (D_org_at0 + D_org_at1);
    D_ab = 0.5 * ((G[2, 1] - G[1, 1]) + (G[2, 2] - G[1, 2]));
    D_total = G[2, 2] - G[1, 1];
    D_org_fix = 0.5 * ((H[1, 2] - H[1, 1]) + (H[2, 2] - H[2, 1]));
  }

}

