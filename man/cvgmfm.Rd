\name{cvgmfm}
\alias{cvgmfm}
\title{Select the Numbers of Factors by Cross-Validation}
\description{
Selects the numbers of row and column factors of a generalized matrix
factor model by cross-validation.
}
\usage{
cvgmfm(X, family = c("gaussian", "poisson", "bernoulli"), K1, K2,
       split = c("entrywise", "fiberwise", "information"), V = 5L,
       sigma2 = NULL, tol = 1e-6, maxit = 300L)
}
\arguments{
  \item{X}{Numeric array of dimension \eqn{n \times p_1 \times p_2}{n x p1 x p2}
    without missing values, where \code{X[i, , ]} is the \eqn{i}th matrix
    observation. The entries are real numbers for \code{"gaussian"},
    nonnegative integers for \code{"poisson"}, and 0 or 1 for
    \code{"bernoulli"}.}
  \item{family}{Distribution of the entries, as in \code{\link{gmfm}}.}
  \item{K1, K2}{Largest candidate numbers of row and column factors. The
    candidates are the rank pairs \code{(k1, k2)} with \code{k1} from 1
    through \code{K1} and \code{k2} from 1 through \code{K2}. \code{K1}
    must not exceed \eqn{p_1}{p1}, and \code{K2} must not exceed
    \eqn{p_2}{p2}.}
  \item{split}{Splitting scheme. \code{"entrywise"} assigns each entry to
    one of the \code{V} folds. \code{"fiberwise"} assigns each fiber
    \code{X[, j, l]} as a whole to one fold. \code{"information"} keeps
    every position and splits each entry into \code{V} independent
    components by data thinning. Information splitting is available for
    \code{"gaussian"} and \code{"poisson"}.}
  \item{V}{Number of folds, an integer of at least 2.}
  \item{sigma2}{Variance of the Gaussian model. It must be supplied
    for information splitting, and it is taken to be one by default under
    the other two schemes. Ignored for the other families.}
  \item{tol}{Positive stopping tolerance of the alternating maximization
    algorithm, applied to the relative change in the training
    log-likelihood.}
  \item{maxit}{Maximum number of iterations of each fit.}
}
\details{
For each rank pair and each fold, the model is fitted to the training data
by alternating maximization as in \code{\link{gmfm}}, and the fit is
assessed by the negative log-likelihood of the validation data. The CV
score of a rank pair is the sum of these negative log-likelihoods over the
folds divided by \eqn{n p_1 p_2}{n p1 p2}. Terms of the log-likelihood that
do not depend on the fitted parameters are omitted. The naive CV criterion
selects the rank pair with the smallest CV score. The penalized CV
criterion selects the rank pair with the smallest sum of the CV score and
the penalty.

Let \eqn{q = 1 - 1/V} denote the training proportion. Under entrywise
splitting and information splitting, the penalty of \code{(k1, k2)} is
\deqn{\frac{p_1 k_1 + p_2 k_2 + n k_1 k_2}{q n p_1 p_2}
  \log\left(\frac{q n p_1 p_2}{n + p_1 + p_2}\right),}{
  (p1 k1 + p2 k2 + n k1 k2) / (q n p1 p2) * log(q n p1 p2 / (n + p1 + p2)),}
and under fiberwise splitting it is
\deqn{(k_1 + k_2) \frac{p_1 + p_2}{q p_1 p_2}
  \log\left(\frac{q p_1 p_2}{p_1 + p_2}\right).}{
  (k1 + k2) (p1 + p2) / (q p1 p2) * log(q p1 p2 / (p1 + p2)).}
The ratio inside each logarithm must exceed one.

Under information splitting, fold \code{v} validates on the \code{v}th
component of every entry and trains on the other \code{V - 1} components.
For the Poisson model, each count is split into \code{V} components by a
multinomial draw with equal probabilities. For the Gaussian model, the
validation tensor of a fold is \code{X} plus centered Gaussian noise,
constructed so that it is independent of the training tensor of that fold.
The entries of the training tensor then have variance \code{sigma2 / q},
and those of the validation tensor have variance \code{sigma2 / (1 - q)}.

The folds and the starting values are drawn from the current random number
stream, so call \code{\link{set.seed}} first for reproducible results. All
folds of a rank pair share one starting value. A fit that stops before the
tolerance is reached is scored as it stands and is reported in
\code{diagnostics}. A rank pair whose validation score is not finite in
some fold has a missing CV score and is not selected. Scores that exceed
the smallest score \eqn{b} by at most
\code{64 * .Machine$double.eps * max(1, abs(b))} are treated as ties. Ties
favor the smaller \code{k1 + k2}, then the smaller \code{k1 * k2}, then the
smaller \code{k1}.
}
\value{
A list with the following entries.
\item{selected}{Integer matrix with columns \code{k1} and \code{k2}. Row
  \code{CV} gives the rank pair selected by the naive CV criterion, and
  row \code{PCV} the rank pair selected by the penalized CV criterion.}
\item{cv}{\code{K1} by \code{K2} matrix of CV scores.}
\item{penalty}{\code{K1} by \code{K2} matrix of penalties.}
\item{diagnostics}{List of two \code{K1} by \code{K2} by \code{V} arrays.
  \code{iter} gives the number of iterations of each fit, and
  \code{converged} indicates whether the tolerance was reached and the
  result was normalized, as in \code{\link{gmfm}}.}
}
\seealso{\code{\link{gmfm}}}
\examples{
set.seed(1)
n <- 15
p1 <- 10
p2 <- 8
R <- matrix(rnorm(p1 * 2), p1, 2)
C <- matrix(rnorm(p2 * 2), p2, 2)
X <- array(0, c(n, p1, p2))
for (i in 1:n) {
  X[i, , ] <- R \%*\% matrix(rnorm(4), 2, 2) \%*\% t(C) + rnorm(p1 * p2)
}
fit <- cvgmfm(X, "gaussian", K1 = 3, K2 = 3)
fit$selected
}
\keyword{models}
