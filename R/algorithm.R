# Internal arrays are p1 x p2 x n, so X[, , i] is the ith matrix observation
# and vec(F[, , i]) stacks the columns of the ith factor score matrix.

# Parameter tensor with slices R F_i C'.
gmfm_signal <- function(R, C, F) {
  d <- dim(F)
  M <- array(0, c(nrow(R), nrow(C), d[3L]))
  for (i in seq_len(d[3L])) {
    M[, , i] <- R %*% matrix(F[, , i], d[1L], d[2L]) %*% t(C)
  }
  M
}

# Log-likelihood without the terms that do not depend on the parameter m.
gmfm_loglik <- function(x, m, family, sigma2 = 1, exposure = 1) {
  if (any(!is.finite(x)) || any(!is.finite(m))) return(-Inf)
  if (family == "bernoulli") {
    signed <- ifelse(x == 1, -m, m)
    return(-sum(pmax(signed, 0) + log1p(exp(-abs(signed)))))
  }
  if (family == "gaussian") return(-sum((x - m)^2) / (2 * sigma2))
  mu <- exposure * exp(m)
  if (any(!is.finite(mu))) return(-Inf)
  sum(x * m - mu)
}

# Random start: R with columns of mean square one, small F, and C equal to
# zero. C is updated first, so its starting value is not used.
gmfm_init <- function(dims, k1, k2) {
  R <- matrix(rnorm(dims[1L] * k1), dims[1L], k1)
  R <- sweep(R, 2L, sqrt(colSums(R^2) / dims[1L]), "/")
  F <- array(rnorm(k1 * k2 * dims[3L], sd = 0.1 / sqrt(k1 * k2)),
             c(k1, k2, dims[3L]))
  list(R = R, C = matrix(0, dims[2L], k2), F = F)
}

# Normalization: R'R = p1 I, C'C = p2 I, the averages of F_i F_i' and of
# F_i' F_i diagonal with decreasing diagonal entries, and the first nonzero
# entry of each column of R and C positive.
gmfm_identify <- function(R, C, F) {
  d <- dim(F)
  if (any(!is.finite(R)) || any(!is.finite(C)) || any(!is.finite(F))) {
    stop("The parameter is not finite.")
  }
  p1 <- nrow(R)
  p2 <- nrow(C)
  k1 <- d[1L]
  k2 <- d[2L]
  n <- d[3L]
  sr <- svd(R, nu = k1, nv = k1)
  sc <- svd(C, nu = k2, nv = k2)
  Ar <- diag(sr$d, nrow = k1) %*% t(sr$v)
  Ac <- diag(sc$d, nrow = k2) %*% t(sc$v)
  H <- array(0, d)
  G1 <- matrix(0, k1, k1)
  G2 <- matrix(0, k2, k2)
  for (i in seq_len(n)) {
    Hi <- Ar %*% matrix(F[, , i], k1, k2) %*% t(Ac) / sqrt(p1 * p2)
    H[, , i] <- Hi
    G1 <- G1 + tcrossprod(Hi) / n
    G2 <- G2 + crossprod(Hi) / n
  }
  U <- eigen(G1, symmetric = TRUE)$vectors
  W <- eigen(G2, symmetric = TRUE)$vectors
  first_sign <- function(x) {
    nz <- which(x != 0)
    if (length(nz)) sign(x[nz[1L]]) else 1
  }
  U <- sweep(U, 2L, apply(sqrt(p1) * sr$u %*% U, 2L, first_sign), "*")
  W <- sweep(W, 2L, apply(sqrt(p2) * sc$u %*% W, 2L, first_sign), "*")
  Fn <- array(0, d)
  for (i in seq_len(n)) {
    Fn[, , i] <- t(U) %*% matrix(H[, , i], k1, k2) %*% W
  }
  list(R = sqrt(p1) * sr$u %*% U, C = sqrt(p2) * sc$u %*% W, F = Fn)
}

# Alternating maximization for one rank pair on the entries with mask TRUE.
# The column loadings, the row loadings and the factor score matrices are
# updated in turn. An update that fails ends the iterations, and the current
# parameter is returned with converged = FALSE.
gmfm_am <- function(X, mask, k1, k2, family, init, sigma2 = 1, exposure = 1,
                    tol = 1e-6, maxit = 300L) {
  glm_tol <- 1e-8
  glm_maxit <- 100L
  monotone_tol <- 1e-8
  qr_tol <- 1e-9
  d <- dim(X)
  p1 <- d[1L]
  p2 <- d[2L]
  n <- d[3L]
  R <- init$R
  C <- init$C
  F <- init$F
  converged <- FALSE
  iter <- 0L
  if (family == "bernoulli") {
    fit <- bernoulli_am(X, mask, R, C, F, maxit, tol, glm_maxit, glm_tol,
                        monotone_tol)
    R <- fit$R
    C <- fit$C
    F <- fit$F
    iter <- fit$iter
    converged <- fit$converged
  } else {
    x_train <- X[mask]
    # Positions and responses of each block, in the row order of its design.
    c_idx <- lapply(seq_len(p2), function(l) which(as.vector(mask[, l, ])))
    r_idx <- lapply(seq_len(p1), function(j) which(as.vector(mask[j, , ])))
    f_idx <- lapply(seq_len(n), function(i) which(as.vector(mask[, , i])))
    c_x <- lapply(seq_len(p2), function(l) as.vector(X[, l, ])[c_idx[[l]]])
    r_x <- lapply(seq_len(p1), function(j) as.vector(X[j, , ])[r_idx[[j]]])
    f_x <- lapply(seq_len(n), function(i) as.vector(X[, , i])[f_idx[[i]]])
    poisson_family <- poisson()
    glm_ctl <- glm.control(epsilon = glm_tol, maxit = glm_maxit)
    # One block update: least squares for the Gaussian family and a Poisson
    # regression with offset log(exposure) otherwise. NULL marks a failure.
    solve_block <- function(design, x, beta) {
      if (nrow(design) < ncol(design) || any(!is.finite(design))) return(NULL)
      old_ll <- gmfm_loglik(x, as.vector(design %*% beta), family, sigma2, exposure)
      fit <- tryCatch({
        if (family == "gaussian") {
          lm.fit(x = design, y = x, tol = qr_tol, singular.ok = FALSE)
        } else {
          suppressWarnings(glm.fit(x = design, y = x, start = NULL,
            offset = rep(log(exposure), length(x)), family = poisson_family,
            control = glm_ctl, intercept = FALSE, singular.ok = FALSE))
        }
      }, error = function(e) NULL)
      if (is.null(fit)) return(NULL)
      if (family == "poisson" && !isTRUE(fit$converged)) return(NULL)
      if (fit$rank < ncol(design) || any(!is.finite(fit$coefficients))) return(NULL)
      beta_new <- as.vector(fit$coefficients)
      new_ll <- gmfm_loglik(x, as.vector(design %*% beta_new), family, sigma2, exposure)
      if (!is.finite(new_ll)) return(NULL)
      if (is.finite(old_ll) &&
          new_ll - old_ll < -monotone_tol * (1 + abs(old_ll))) return(NULL)
      beta_new
    }
    previous_ll <- NA_real_
    for (it in seq_len(maxit)) {
      ok <- TRUE
      Dc <- do.call(rbind, lapply(seq_len(n), function(i) {
        R %*% matrix(F[, , i], k1, k2)
      }))
      for (l in seq_len(p2)) {
        beta <- solve_block(Dc[c_idx[[l]], , drop = FALSE], c_x[[l]], C[l, ])
        if (is.null(beta)) {
          ok <- FALSE
          break
        }
        C[l, ] <- beta
      }
      if (ok) {
        Dr <- do.call(rbind, lapply(seq_len(n), function(i) {
          C %*% t(matrix(F[, , i], k1, k2))
        }))
        for (j in seq_len(p1)) {
          beta <- solve_block(Dr[r_idx[[j]], , drop = FALSE], r_x[[j]], R[j, ])
          if (is.null(beta)) {
            ok <- FALSE
            break
          }
          R[j, ] <- beta
        }
      }
      if (ok) {
        Df <- kronecker(C, R)
        for (i in seq_len(n)) {
          beta <- solve_block(Df[f_idx[[i]], , drop = FALSE], f_x[[i]],
                              as.vector(F[, , i]))
          if (is.null(beta)) {
            ok <- FALSE
            break
          }
          F[, , i] <- matrix(beta, k1, k2)
        }
      }
      if (!ok) break
      current_ll <- gmfm_loglik(x_train, gmfm_signal(R, C, F)[mask], family,
                                sigma2, exposure)
      if (!is.finite(current_ll)) break
      iter <- it
      if (is.finite(previous_ll)) {
        if (current_ll < previous_ll - monotone_tol * (1 + abs(previous_ll))) break
        if (abs(current_ll - previous_ll) / (1 + abs(previous_ll)) <= tol) {
          converged <- TRUE
          break
        }
      }
      previous_ll <- current_ll
    }
  }
  M <- gmfm_signal(R, C, F)
  # Keep the normalized parameter only if it gives the same parameter tensor.
  id <- tryCatch(gmfm_identify(R, C, F), error = function(e) NULL)
  Mn <- if (is.null(id)) NULL else gmfm_signal(id$R, id$C, id$F)
  err <- if (is.null(id)) NA_real_ else max(abs(Mn - M))
  if (is.finite(err) && err <= 1e-8 * (1 + max(abs(M)))) {
    R <- id$R
    C <- id$C
    F <- id$F
    M <- Mn
  } else {
    converged <- FALSE
  }
  list(R = R, C = C, F = F, M = M,
       loglik = gmfm_loglik(X[mask], M[mask], family, sigma2, exposure),
       iter = iter, converged = converged)
}

# Penalty of the penalized criterion; q = 1 - 1/V is the training proportion.
gmfm_penalty <- function(k1, k2, dims, q, split) {
  p1 <- as.double(dims[1L])
  p2 <- as.double(dims[2L])
  n <- as.double(dims[3L])
  if (split == "fiberwise") {
    qp <- q * p1 * p2
    if (qp <= p1 + p2) {
      stop("Fiberwise splitting requires (1 - 1/V) * p1 * p2 > p1 + p2.")
    }
    return((k1 + k2) * (p1 + p2) / qp * log(qp / (p1 + p2)))
  }
  qN <- q * prod(dims)
  if (qN <= p1 + p2 + n) {
    stop("The penalty requires (1 - 1/V) * n * p1 * p2 > n + p1 + p2.")
  }
  (p1 * k1 + p2 * k2 + n * k1 * k2) / qN * log(qN / (p1 + p2 + n))
}

# Training and validation data of the V folds.
gmfm_split <- function(X, family, split, V, sigma2) {
  dims <- dim(X)
  N <- length(X)
  q <- (V - 1) / V
  folds <- vector("list", V)
  if (split != "information") {
    if (split == "entrywise") {
      ids <- array(sample.int(V, N, replace = TRUE), dims)
    } else {
      ids <- array(rep(sample.int(V, dims[1L] * dims[2L], replace = TRUE),
                       dims[3L]), dims)
    }
    if (any(tabulate(ids, V) == 0L)) {
      stop("Some validation folds are empty; use a smaller V.")
    }
    for (v in seq_len(V)) {
      valid <- ids == v
      folds[[v]] <- list(train = X, mask = !valid, valid = X, valid_mask = valid,
                         train_sigma2 = sigma2, valid_sigma2 = sigma2,
                         train_exposure = 1, valid_exposure = 1)
    }
    return(folds)
  }
  all <- array(TRUE, dims)
  if (family == "poisson") {
    # Sequential binomial draws give one multinomial split of each count.
    parts <- vector("list", V)
    remaining <- as.vector(X)
    for (v in seq_len(V - 1L)) {
      draw <- rbinom(N, size = remaining, prob = 1 / (V - v + 1))
      parts[[v]] <- array(draw, dims)
      remaining <- remaining - draw
    }
    parts[[V]] <- array(remaining, dims)
    for (v in seq_len(V)) {
      folds[[v]] <- list(train = X - parts[[v]], mask = all, valid = parts[[v]],
                         valid_mask = all, train_sigma2 = 1, valid_sigma2 = 1,
                         train_exposure = q, valid_exposure = 1 - q)
    }
  } else {
    noise <- lapply(seq_len(V), function(v) array(rnorm(N, sd = sqrt(sigma2)), dims))
    noise_mean <- Reduce(`+`, noise) / V
    for (v in seq_len(V)) {
      valid <- X + sqrt(V) * (noise[[v]] - noise_mean)
      folds[[v]] <- list(train = (V * X - valid) / (V - 1), mask = all,
                         valid = valid, valid_mask = all,
                         train_sigma2 = sigma2 / q, valid_sigma2 = sigma2 / (1 - q),
                         train_exposure = 1, valid_exposure = 1)
    }
  }
  folds
}

# Rank pair with the smallest finite score. Ties favor the smaller k1 + k2,
# then the smaller k1 * k2, then the smaller k1.
gmfm_select <- function(score) {
  finite <- which(is.finite(score))
  if (!length(finite)) return(c(k1 = NA_integer_, k2 = NA_integer_))
  best <- min(score[finite])
  tied <- finite[abs(score[finite] - best) <=
                   64 * .Machine$double.eps * max(1, abs(best))]
  k1 <- row(score)[tied]
  k2 <- col(score)[tied]
  w <- order(k1 + k2, k1 * k2, k1)[1L]
  c(k1 = k1[w], k2 = k2[w])
}
