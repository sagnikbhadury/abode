// generated with brms 2.23.0
functions {
  
  // sum_s P(level s | m, sd) v_s, written as v_S + sum_{c<S} Phi((cut_c - m)/sd) (v_c - v_{c+1})
  vector lf_level_mean(vector m, vector sd, row_vector cut, matrix dv, vector vS) {
    int n = num_elements(m); int C = num_elements(cut);
    return vS + rows_dot_product(Phi((rep_matrix(cut, n) - rep_matrix(m, C)) ./ rep_matrix(sd, C)), dv);
  }
  // y is a placeholder. L[f][i, s] = likelihood of image i at (sigma_s, phi_f), largest value of each image = 1 (section 1)
  real labelfield_lpdf(vector y, vector mu, array[] matrix L, row_vector cut, real omega, real r, vector u, vector w, array[] int rid) {
    int n = num_elements(mu); int S = cols(L[1]); int F = size(L);
    vector[n] m = mu; vector[n] sd = rep_vector(sqrt(square(omega) + 0.01), n);
    matrix[n, S] A = rep_matrix(0, n, S);
    for (f in 1:F) A += w[f] * L[f];
    for (i in 1:n) if (rid[i] > 0) {                                  // patients with repeated images: explicit effect
      m[i] += omega * sqrt(r) * u[rid[i]];
      sd[i] = sqrt(square(omega) * (1 - r) + 0.01);
    }
    return sum(log(lf_level_mean(m, sd, cut, A[, 1:(S - 1)] - A[, 2:S], A[, S]) + 1e-12));
  }

}
data {
  int<lower=1> N;  // total number of observations
  vector[N] Y;  // response variable
  int<lower=1> K;  // number of population-level effects
  matrix[N, K] X;  // population-level design matrix
  int prior_only;  // should the likelihood be ignored?
    int S;
    int F;
    int J;
    int JR;
    array[F] matrix[N, S] L;
    row_vector[S - 1] lcut;
    matrix[S, F] h;
    array[N] int rid;
    array[N] int pid;
    array[J] int nimg;
}
transformed data {
}
parameters {
  vector[K] b;  // regression coefficients
  
  real<lower=0> omega;            // between-image SD of log sigma, patient part included; 0.1 is added in the density
  real<lower=0, upper=1> r;       // share of omega^2 that belongs to the patient
  vector[JR] u;                   // standard patient effects, only for patients with repeated images
  simplex[F] w;                   // probabilities of the field ranges

}
transformed parameters {
  // prior contributions to the log posterior
  real lprior = 0;
  lprior += normal_lpdf(b[1] | log(0.8), 1);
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
  target += std_normal_lpdf(u);
  target += dirichlet_lpdf(w | rep_vector(1, F));

  // likelihood including constants
  if (!prior_only) {
    // initialize linear predictor term
    vector[N] mu = rep_vector(0.0, N);
    mu += X * b;
    target += labelfield_lpdf(Y | mu, L, lcut, omega, r, u, w, rid);
  }
  // priors including constants
  target += lprior;
}
generated quantities {
  
  real D_total; real D_org; real D_ab; real D_org_at0; real D_org_at1; real D_org_fix;
  {
    matrix[N, 2] W = rep_matrix(0, N, 2); matrix[N, 2] V = rep_matrix(0, N, 2); matrix[N, 2] M; matrix[2, 2] G; matrix[2, 2] H;
    vector[J] e; vector[S] hw = h * w; vector[N] sdm = rep_vector(sqrt(square(omega) + 0.01), N);
    vector[N] base = b[1] + b[3] * X[, 3] + b[4] * X[, 4] + b[5] * X[, 5];
    vector[N] slope = b[2] + b[6] * X[, 3] + b[7] * X[, 4];
    matrix[N, S - 1] dh = rep_matrix((hw[1:(S - 1)] - hw[2:S])', N);
    for (j in 1:J) e[j] = exponential_rng(1);
    for (i in 1:N) { int g = X[i, 2] > 0 ? 2 : 1; W[i, g] = e[pid[i]] / nimg[pid[i]]; V[i, g] = 1; }
    for (g in 1:2) {
      W[, g] /= sum(W[, g]); V[, g] /= sum(V[, g]);
      M[, g] = lf_level_mean(base + (g - 1.5) * slope, sdm, lcut, dh, rep_vector(hw[S], N));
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

