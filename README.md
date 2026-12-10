# cvgmfm

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

`cvgmfm` uses cross-validation to select the numbers of row and column factors in a generalized matrix factor model. The input is a sample of matrices whose entries are Gaussian measurements, Poisson counts, or binary (Bernoulli) observations. For each sample, the package returns the factor dimensions selected by ordinary cross-validation (CV) and by penalized cross-validation (PCV).

## Installation

To install from GitHub, run the following in R. Building the package from source requires a C++ toolchain. The package uses `Rcpp`, `RcppArmadillo`, and the standard R package `stats`.

```r
# install.packages("devtools")
devtools::install_github("Wangzhijingwzj/cvgmfm")
```

## Functions

| Function   | When to use it                                               | What it returns                                              |
| ---------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| `cvgmfm()` | Choose the numbers of row and column factors from a complete data array. | Selected rank pairs, a CV score and penalty for each candidate, and fold-level fitting diagnostics. |
| `gmfm()`   | Fit a model with specified factor dimensions. Missing entries may be coded as `NA`. | Row and column loadings, factor scores for each observation, fitted parameters, and convergence information. |

## Quick start

### 1. Simulate a sample of matrices

In your own data, `X[i, , ]` should contain the matrix for observation `i`. Here we generate 15 Gaussian matrices of size 10 by 8 with two row factors and two column factors. The loadings are shared across observations, and each observation has its own factor scores.

```r
library(cvgmfm)
set.seed(1)

n <- 15
p1 <- 10
p2 <- 8
row_loadings <- matrix(rnorm(p1 * 2), nrow = p1)
col_loadings <- matrix(rnorm(p2 * 2), nrow = p2)
X <- array(0, dim = c(n, p1, p2))

for (i in seq_len(n)) {
  scores <- matrix(rnorm(4), nrow = 2)
  signal <- row_loadings %*% scores %*% t(col_loadings)
  X[i, , ] <- signal + matrix(rnorm(p1 * p2), nrow = p1)
}
```

### 2. Select the numbers of factors

`K1` and `K2` set the largest candidate numbers of row and column factors. This call compares all nine pairs from `(1, 1)` through `(3, 3)` using the default five-fold entrywise split.

```r
cv <- cvgmfm(X, family = "gaussian", K1 = 3, K2 = 3)
cv$selected
#     k1 k2
# CV   2  2
# PCV  2  2
```

For each rank pair, the algorithm fits the training data by alternating maximization. It sums the negative validation log-likelihoods across folds and divides by the number of entries in `X`. CV minimizes this score (`cv$cv`). PCV minimizes `cv$cv + cv$penalty`. In both matrices, rows index the number of row factors and columns index the number of column factors.

### 3. Fit the selected model

```r
k <- cv$selected["PCV", ]
fit <- gmfm(X, k1 = k[["k1"]], k2 = k[["k2"]], family = "gaussian")
dim(fit$F)  # 15 2 2
dim(fit$M)  # 15 10 8
fit$converged
```

`fit$F[i, , ]` contains the factor scores for observation `i`. For Gaussian data, `fit$M[i, , ]` is its fitted mean matrix. For Poisson and Bernoulli data, `fit$M` is on the log-mean and log-odds scales, respectively.

## Choosing a splitting scheme

| `split`                 | What one fold holds out                                      | Supported families           |
| ----------------------- | ------------------------------------------------------------ | ---------------------------- |
| `"entrywise"` (default) | Individual entries `X[i, j, l]`.                             | Gaussian, Poisson, Bernoulli |
| `"fiberwise"`           | An entire fiber `X[, j, l]`, so the same matrix position is held out across all observations. | Gaussian, Poisson, Bernoulli |
| `"information"`         | One component of every entry. The other components form the training data. | Gaussian, Poisson            |

Set `V` to change the number of folds. Gaussian information splitting requires the observation variance `sigma2`. For the simulated data above, the noise variance is one, so use `split = "information", sigma2 = 1`.

Fits that stop early can still contribute to the selected rank pair when their scores are finite. To inspect the fits behind the PCV choice, check the completed iterations and convergence flag for each fold.

```r
cv$diagnostics$iter[k[["k1"]], k[["k2"]], ]
cv$diagnostics$converged[k[["k1"]], k[["k2"]], ]
```

See `?cvgmfm` for the penalty formulas and `?gmfm` for fitting options.

## Bug reports

Please use the repository's Issues tab. A minimal example with the data dimensions, family, splitting scheme, and random seed will help reproduce the problem.

## License

This package is licensed under [GPL-3](https://www.gnu.org/licenses/gpl-3.0).
