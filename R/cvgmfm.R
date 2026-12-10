cvgmfm <- function(X, family = c("gaussian", "poisson", "bernoulli"), K1, K2,
                   split = c("entrywise", "fiberwise", "information"),
                   V = 5L, sigma2 = NULL, tol = 1e-6, maxit = 300L) {
  family <- match.arg(family)
  split <- match.arg(split)
  gmfm_check_data(X, family)
  if (anyNA(X)) stop("X must not contain missing values.")
  if (missing(K1) || missing(K2)) {
    stop("Supply K1 and K2, the largest candidate numbers of row and column factors.")
  }
  K1 <- gmfm_integer(K1, "K1", 1L, dim(X)[2L])
  K2 <- gmfm_integer(K2, "K2", 1L, dim(X)[3L])
  gmfm_check_size(dim(X), K1, K2)
  V <- gmfm_integer(V, "V", 2L)
  if (!gmfm_scalar(tol) || tol <= 0) stop("tol must be positive.")
  maxit <- gmfm_integer(maxit, "maxit")
  if (family == "bernoulli" && split == "information") {
    stop("Information splitting requires the Gaussian or Poisson family.")
  }
  if (family != "gaussian") {
    sigma2 <- 1
  } else if (is.null(sigma2)) {
    if (split == "information") {
      stop("Information splitting of Gaussian data requires sigma2, the known variance.")
    }
    sigma2 <- 1
  } else if (!gmfm_scalar(sigma2) || sigma2 <= 0) {
    stop("sigma2 must be positive.")
  }

  X <- aperm(X, c(2L, 3L, 1L))
  storage.mode(X) <- "double"
  dims <- dim(X)
  penalty <- outer(seq_len(K1), seq_len(K2), gmfm_penalty, dims = dims,
                   q = (V - 1) / V, split = split)
  folds <- gmfm_split(X, family, split, V, sigma2)

  labels <- list(k1 = seq_len(K1), k2 = seq_len(K2), fold = seq_len(V))
  cv <- matrix(NA_real_, K1, K2)
  iter <- array(NA_integer_, c(K1, K2, V), dimnames = labels)
  converged <- array(FALSE, c(K1, K2, V), dimnames = labels)
  for (k2 in seq_len(K2)) {
    for (k1 in seq_len(K1)) {
      # The folds of one rank pair share the starting value.
      init <- gmfm_init(dims, k1, k2)
      loss <- rep(NA_real_, V)
      for (v in seq_len(V)) {
        fold <- folds[[v]]
        fit <- tryCatch(
          gmfm_am(fold$train, fold$mask, k1, k2, family, init,
                  fold$train_sigma2, fold$train_exposure, tol, maxit),
          error = function(e) NULL)
        if (is.null(fit)) next
        loss[v] <- -gmfm_loglik(fold$valid[fold$valid_mask], fit$M[fold$valid_mask],
                                family, fold$valid_sigma2, fold$valid_exposure)
        iter[k1, k2, v] <- fit$iter
        converged[k1, k2, v] <- fit$converged
      }
      if (all(is.finite(loss))) cv[k1, k2] <- sum(loss) / length(X)
    }
  }

  dimnames(cv) <- dimnames(penalty) <- labels[1:2]
  list(selected = rbind(CV = gmfm_select(cv), PCV = gmfm_select(cv + penalty)),
       cv = cv, penalty = penalty,
       diagnostics = list(iter = iter, converged = converged))
}

gmfm <- function(X, k1, k2, family = c("gaussian", "poisson", "bernoulli"),
                 tol = 1e-6, maxit = 300L) {
  family <- match.arg(family)
  gmfm_check_data(X, family)
  if (missing(k1) || missing(k2)) {
    stop("Supply k1 and k2, the numbers of row and column factors.")
  }
  k1 <- gmfm_integer(k1, "k1", 1L, dim(X)[2L])
  k2 <- gmfm_integer(k2, "k2", 1L, dim(X)[3L])
  gmfm_check_size(dim(X), k1, k2)
  if (!gmfm_scalar(tol) || tol <= 0) stop("tol must be positive.")
  maxit <- gmfm_integer(maxit, "maxit")

  X <- aperm(X, c(2L, 3L, 1L))
  storage.mode(X) <- "double"
  mask <- !is.na(X)
  X[!mask] <- 0
  init <- gmfm_init(dim(X), k1, k2)
  fit <- gmfm_am(X, mask, k1, k2, family, init, tol = tol, maxit = maxit)
  list(R = fit$R, C = fit$C, F = aperm(fit$F, c(3L, 1L, 2L)),
       M = aperm(fit$M, c(3L, 1L, 2L)), loglik = fit$loglik,
       iter = fit$iter, converged = fit$converged)
}

# X is an n x p1 x p2 array whose observed entries suit the family.
gmfm_check_data <- function(X, family) {
  if (!is.array(X) || length(dim(X)) != 3L || any(dim(X) < 1L) ||
      !(is.numeric(X) || is.logical(X))) {
    stop("X must be a numeric array of dimension n x p1 x p2.")
  }
  x <- X[!is.na(X)]
  if (!length(x)) stop("X has no observed entries.")
  if (any(!is.finite(x))) stop("The observed entries of X must be finite.")
  if (family == "poisson" && any(x < 0 | x != floor(x))) {
    stop("Poisson observations must be nonnegative integers.")
  }
  if (family == "bernoulli" && any(x != 0 & x != 1)) {
    stop("Bernoulli observations must be 0 or 1.")
  }
  invisible(NULL)
}

# The algorithm indexes its arrays and design matrices with 32-bit integers.
gmfm_check_size <- function(d, k1, k2) {
  if (max(prod(d), prod(d[2:3], k1, k2)) > .Machine$integer.max) {
    stop("The problem is too large: n * p1 * p2 and p1 * p2 * k1 * k2 must not exceed ",
         .Machine$integer.max, ".")
  }
  invisible(NULL)
}

gmfm_scalar <- function(x) {
  is.numeric(x) && !is.complex(x) && is.null(dim(x)) &&
    length(x) == 1L && is.finite(x)
}

gmfm_integer <- function(x, name, lower = 1L, upper = .Machine$integer.max) {
  if (!gmfm_scalar(x) || x < lower || x > upper || x != floor(x)) {
    stop(name, " must be an integer between ", lower, " and ", upper, ".")
  }
  as.integer(x)
}
