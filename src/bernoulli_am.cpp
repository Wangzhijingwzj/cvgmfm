// Alternating maximization for the Bernoulli model. Each update of a column
// loading, a row loading or a factor score matrix is a logistic regression,
// solved by Newton iterations with step halving.
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

using arma::mat;
using arma::vec;
using arma::uvec;

namespace {
struct Block {
  uvec index;
  vec sign;
};

// Rows of D carry the sign 2 * x - 1 of the response, so the loss of a block
// is the sum of log(1 + exp(-margin)). tail = exp(-|margin|) is kept for the
// gradient and the Hessian.
double evaluate(const mat& D, const vec& beta, vec& margin, vec& tail, vec& tmp) {
  margin = D * beta;
  tail = arma::exp(-arma::abs(margin));
  tmp = arma::log1p(tail);
  double loss = 0.;
  for (arma::uword i = 0; i < D.n_rows; ++i)
    loss += tmp[i] + std::max(-margin[i], 0.);
  return loss;
}

bool solve_block(const mat& full, const Block& data, vec& beta, int limit,
                 double tolerance, double& last_loss) {
  const int n = data.index.n_elem, k = full.n_cols;
  if (n < k) return false;
  mat D = full.rows(data.index);
  D.each_col() %= data.sign;
  if (!D.is_finite()) return false;
  vec current = beta, margin(n), tail(n), tmp(n), residual(n), root_weight(n);
  vec gradient(k), delta(k), trial(k);
  mat weighted(n, k), H(k, k, arma::fill::zeros), upper;
  double loss = evaluate(D, current, margin, tail, tmp);
  for (int it = 1; it <= limit; ++it) {
    // A positive margin at every training entry means complete separation:
    // the maximum likelihood estimate of this block does not exist.
    if (margin.min() > 1e-10 * std::max(1., arma::abs(margin).max()))
      return false;
    for (int i = 0; i < n; ++i) {
      const double den = 1. + tail[i];
      residual[i] = (margin[i] >= 0. ? tail[i] : 1.) / den;
      root_weight[i] = std::sqrt(tail[i]) / den;
    }
    for (int j = 0; j < k; ++j)
      weighted.col(j) = D.col(j) % root_weight;
    H = weighted.t() * weighted;
    gradient = D.t() * residual;
    // Scale the Newton system before the Cholesky factorization.
    vec scales = arma::sqrt(H.diag());
    if (!scales.is_finite() || arma::any(scales == 0.)) return false;
    for (int j = 0; j < k; ++j)
      for (int i = 0; i <= j; ++i) H(i, j) = (H(i, j) / scales[i]) / scales[j];
    if (!arma::chol(upper, arma::symmatu(H))) return false;
    vec scaled_grad = gradient / scales, intermediate;
    if (!arma::solve(intermediate, arma::trimatl(upper.t()), scaled_grad,
                     arma::solve_opts::fast) ||
        !arma::solve(delta, arma::trimatu(upper), intermediate,
                     arma::solve_opts::fast))
      return false;
    delta /= scales;
    double step = 1., next;
    for (;;) {
      trial = current + step * delta;
      next = evaluate(D, trial, margin, tail, tmp);
      if (std::isfinite(next) && next <= loss + 16. * DBL_EPSILON * (1. + loss)) break;
      step *= .5;
      if (step < DBL_EPSILON) return false;
    }
    const double relative = std::abs(next - loss) / (.05 + std::abs(next));
    loss = next;
    current = trial;
    if (relative < tolerance) {
      if (margin.min() > 1e-10 * std::max(1., arma::abs(margin).max()))
        return false;
      last_loss = loss;
      beta = current;
      return true;
    }
  }
  return false;
}
}

// X and mask are p1 x p2 x n arrays, R0 is p1 x k1, C0 is p2 x k2 and F0 is
// k1 x k2 x n. The iterations stop when the relative change in the training
// log-likelihood is at most outer_tol, when an update fails, or when the
// log-likelihood decreases.
// [[Rcpp::export]]
Rcpp::List bernoulli_am(const arma::cube& X, const arma::ucube& mask,
    const arma::mat& R0, const arma::mat& C0, const arma::cube& F0,
    int outer_limit, double outer_tol, int inner_limit, double inner_tol,
    double monotone_tol) {
  // The arguments share memory with the R objects, so the starting value is
  // copied before it is updated.
  mat R = R0, C = C0;
  arma::cube F = F0;
  const int p = R.n_rows, q = C.n_rows, n = F.n_slices;
  const int k = R.n_cols, l = C.n_cols;
  std::vector<Block> rows(p), cols(q), times(n);
  auto make_block = [](const uvec& observed, const vec& response) {
    return Block{observed, 2. * response.elem(observed) - 1.};
  };
  for (int j = 0; j < q; ++j) {
    mat Y(p, n); arma::umat M(p, n);
    for (int t = 0; t < n; ++t) { Y.col(t) = X.slice(t).col(j); M.col(t) = mask.slice(t).col(j); }
    cols[j] = make_block(arma::find(M), arma::vectorise(Y));
  }
  for (int i = 0; i < p; ++i) {
    mat Y(q, n); arma::umat M(q, n);
    for (int t = 0; t < n; ++t) { Y.col(t) = X.slice(t).row(i).t(); M.col(t) = mask.slice(t).row(i).t(); }
    rows[i] = make_block(arma::find(M), arma::vectorise(Y));
  }
  for (int t = 0; t < n; ++t)
    times[t] = make_block(arma::find(mask.slice(t)), arma::vectorise(X.slice(t)));
  int iter = 0;
  bool converged = false, failed = false;
  double prev = NA_REAL, block_loss = 0.;
  for (int m = 1; m <= outer_limit; ++m) {
    Rcpp::checkUserInterrupt();
    mat Dc(p * n, l);
    for (int t = 0; t < n; ++t) Dc.rows(t * p, (t + 1) * p - 1) = R * F.slice(t);
    for (int j = 0; j < q && !failed; ++j) {
      vec beta = C.row(j).t();
      if (solve_block(Dc, cols[j], beta, inner_limit, inner_tol, block_loss)) C.row(j) = beta.t();
      else failed = true;
    }
    if (failed) break;
    mat Dr(q * n, k);
    for (int t = 0; t < n; ++t) Dr.rows(t * q, (t + 1) * q - 1) = C * F.slice(t).t();
    for (int i = 0; i < p && !failed; ++i) {
      vec beta = R.row(i).t();
      if (solve_block(Dr, rows[i], beta, inner_limit, inner_tol, block_loss)) R.row(i) = beta.t();
      else failed = true;
    }
    if (failed) break;
    const mat Df = arma::kron(C, R);
    double ll = 0.;
    for (int t = 0; t < n && !failed; ++t) {
      vec beta = arma::vectorise(F.slice(t));
      if (solve_block(Df, times[t], beta, inner_limit, inner_tol, block_loss)) {
        F.slice(t) = arma::reshape(beta, k, l);
        ll -= block_loss;
      } else failed = true;
    }
    if (failed) break;
    const double change = m == 1 ? NA_REAL : std::abs(ll - prev) / (1. + std::abs(prev));
    ++iter;
    if (!std::isfinite(ll)) break;
    if (m > 1 && ll < prev - monotone_tol * (1. + std::abs(prev))) break;
    if (m > 1 && change <= outer_tol) { converged = true; break; }
    prev = ll;
  }
  return Rcpp::List::create(Rcpp::_["R"] = R, Rcpp::_["C"] = C, Rcpp::_["F"] = F,
    Rcpp::_["iter"] = iter,
    Rcpp::_["converged"] = converged);
}
