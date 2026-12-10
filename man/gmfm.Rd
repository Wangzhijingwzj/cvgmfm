\name{gmfm}
\alias{gmfm}
\title{Fit a Generalized Matrix Factor Model}
\description{
Fits a generalized matrix factor model with given numbers of row and column
factors by alternating maximization. Missing observations are allowed.
}
\usage{
gmfm(X, k1, k2, family = c("gaussian", "poisson", "bernoulli"),
     tol = 1e-6, maxit = 300L)
}
\arguments{
  \item{X}{Numeric array of dimension \eqn{n \times p_1 \times p_2}{n x p1 x p2},
    where \code{X[i, , ]} is the \eqn{i}th matrix observation. Missing
    entries are coded as \code{NA}, and \code{NaN} is treated as missing
    too. The observed entries are real numbers
    for \code{"gaussian"}, nonnegative integers for \code{"poisson"}, and 0
    or 1 for \code{"bernoulli"}.}
  \item{k1, k2}{Numbers of row and column factors, at most \eqn{p_1}{p1} and
    \eqn{p_2}{p2}.}
  \item{family}{Distribution of the entries. The parameter of an entry is
    its mean for \code{"gaussian"}, where the variance is taken to be one,
    the logarithm of its mean for \code{"poisson"}, and its log odds for
    \code{"bernoulli"}.}
  \item{tol}{Positive stopping tolerance, applied to the relative change in
    the log-likelihood between two iterations.}
  \item{maxit}{Maximum number of iterations.}
}
\details{
The entries of \code{X} are independent. The parameter of entry
\code{X[i, j, l]} is \eqn{r_j^\top F_i c_l}{r_j' F_i c_l}, where
\eqn{r_j^\top}{r_j'} is the \eqn{j}th row of the
\eqn{p_1 \times k_1}{p1 x k1} row loading matrix \eqn{R},
\eqn{c_l^\top}{c_l'} is the \eqn{l}th row of the
\eqn{p_2 \times k_2}{p2 x k2} column loading matrix \eqn{C}, and
\eqn{F_i} is the \eqn{k_1 \times k_2}{k1 x k2} factor score matrix of the
\eqn{i}th observation.

Starting from random values, each iteration updates the column loadings,
the row loadings, and the factor score matrices in turn. Each update
maximizes the log-likelihood of the observed entries with the other
parameters held fixed, which is a least squares problem for the Gaussian
model, a Poisson regression for the Poisson model, and a logistic
regression for the Bernoulli model. The iterations stop when the absolute
change in the log-likelihood, divided by one plus its absolute value at the
previous iteration, is at most \code{tol}.

The result is normalized. If the
normalization cannot be carried out to numerical precision, the parameters
are returned without it and \code{converged} is \code{FALSE}.

The starting values are drawn from the current random number stream, so
call \code{\link{set.seed}} first for reproducible results. If an update
fails, the iterations stop and \code{converged} is \code{FALSE}. An update
fails, for example, when a row, a column, or an observation has fewer
observed entries than coefficients, or when Bernoulli observations are
separated.
}
\value{
A list with the following entries.
\item{R}{\eqn{p_1 \times k_1}{p1 x k1} row loading matrix.}
\item{C}{\eqn{p_2 \times k_2}{p2 x k2} column loading matrix.}
\item{F}{Array of dimension \eqn{n \times k_1 \times k_2}{n x k1 x k2},
  where \code{F[i, , ]} is the factor score matrix of the \eqn{i}th
  observation.}
\item{M}{Array of dimension \eqn{n \times p_1 \times p_2}{n x p1 x p2} of
  fitted parameters, where \code{M[i, , ]} equals
  \code{R \%*\% F[i, , ] \%*\% t(C)}.}
\item{loglik}{Log-likelihood of the observed entries at the fitted
  parameters, without the terms that do not depend on the parameters.}
\item{iter}{Number of iterations.}
\item{converged}{Whether the tolerance was reached and the result was
  normalized.}
}
\seealso{\code{\link{cvgmfm}}}
\examples{
set.seed(1)
n <- 15
p1 <- 10
p2 <- 8
R <- matrix(rnorm(p1 * 2), p1, 2)
C <- matrix(rnorm(p2 * 2), p2, 2)
M <- array(0, c(n, p1, p2))
for (i in 1:n) M[i, , ] <- R \%*\% matrix(rnorm(4), 2, 2) \%*\% t(C)
X <- M + rnorm(n * p1 * p2)
X[sample(length(X), 200)] <- NA
fit <- gmfm(X, k1 = 2, k2 = 2)
fit$converged
mean((fit$M - M)^2)
}
\keyword{models}
