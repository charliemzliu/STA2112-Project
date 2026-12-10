"""Invariant causal prediction (ICP) tests from Peters, Buehlmann & Meinshausen.

Implements Method I (held-out-environment Gaussian F test) and Method II
(fast, approximate pooled-residual mean/variance tests), Section 3.1.

Expected InterventionData interface
----------------------------------
- data.p: number of predictors
- data.E: iterable of environment labels
- data.get_environment(e, S, add_intercept=True) -> (X_e, y_e)
- data.get_complement(e, S, add_intercept=True) -> (X_minus_e, y_minus_e)
- data.get_all(S, add_intercept=True) -> (X_pooled, y_pooled), with intercept in column 0

S consists of zero-based predictor column indices (intercept excluded).
No knowledge of intervention targets or data-generation mechanism is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable

import numpy as np
from scipy import stats
from scipy.linalg import solve


def _subset(data: Any, S: Iterable[int]) -> tuple[int, ...]:
    S = tuple(int(j) for j in S)
    if len(S) != len(set(S)) or any(j < 0 or j >= data.p for j in S):
        raise ValueError("S must contain distinct, zero-based predictor indices.")
    return S


def _environments(data: Any) -> tuple[Any, ...]:
    envs = tuple(data.E)
    if len(envs) < 2:
        raise ValueError("ICP requires at least two environments.")
    return envs


def _ols(X: np.ndarray, y: np.ndarray):
    """OLS with an explicit full-column-rank check."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.shape[0] != y.size:
        raise ValueError("The design matrix and response have different row counts.")
    n, k = X.shape
    if n <= k:
        raise ValueError(f"Need n > number of fitted parameters; got n={n}, k={k}.")
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank != k:
        raise ValueError("OLS design matrix is not full column rank.")
    residuals = y - X @ beta
    mse = float(residuals @ residuals / (n - k))
    if mse <= 0:
        raise ValueError("Estimated noise variance is zero; F/t tests are undefined.")
    return beta, residuals, mse


def method1_pvalue(data: Any, S: Iterable[int]) -> float:
    """Method I: environment-versus-complement prediction F tests.

    For each environment e, fit OLS on its complement, predict in e, and
    test the F statistic in equation (17). Bonferroni-adjust across e.
    Assumes independent Gaussian errors and full rank in each complement.
    """
    S = _subset(data, S)
    envs = _environments(data)
    p_values = []
    for e in envs:
        Xe, ye = data.get_environment(e, S, add_intercept=True)
        Xt, yt = data.get_complement(e, S, add_intercept=True)
        Xe, ye = np.asarray(Xe, dtype=float), np.asarray(ye, dtype=float).reshape(-1)
        Xt, yt = np.asarray(Xt, dtype=float), np.asarray(yt, dtype=float).reshape(-1)
        if len(ye) == 0:
            raise ValueError(f"Environment {e!r} has no observations.")
        try:
            beta, _, sigma2 = _ols(Xt, yt)
        except ValueError as ex:
            raise ValueError(f"Method I cannot fit complement of environment {e!r}: {ex}") from ex

        D = ye - Xe @ beta
        A = Xt.T @ Xt
        # Woodbury: (I + Xe A^{-1} Xe.T)^{-1}
        #           = I - Xe (A + Xe.T Xe)^{-1} Xe.T.
        v = Xe.T @ D
        q = float(D @ D - v @ solve(A + Xe.T @ Xe, v, assume_a="pos"))
        # Only remove negative roundoff error, not a substantively bad value.
        if q < -1e-7 * max(1.0, float(D @ D)):
            raise ArithmeticError("Negative prediction quadratic form (numerical instability).")
        q = max(q, 0.0)
        ne = len(ye)
        df_train = len(yt) - Xt.shape[1]
        statistic = q / (ne * sigma2)
        p_values.append(float(stats.f.sf(statistic, ne, df_train)))

    return float(min(1.0, len(envs) * min(p_values)))


def method2_pvalue(data: Any, S: Iterable[int]) -> float:
    """Method II: pooled OLS, residual mean t tests and variance F tests.

    Follows Section 3.1: Bonferroni across environments separately for
    means and variances, then Bonferroni across these two test families.
    Approximate only: pooled fitted residuals are dependent and coefficient
    estimation uncertainty is ignored by the residual tests.
    """
    S = _subset(data, S)
    envs = _environments(data)
    X, y = data.get_all(S, add_intercept=True)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    beta, residuals, _ = _ols(X, y)
    labels = np.asarray(data.environments)
    if labels.shape != (y.size,):
        raise ValueError("data.environments must contain one label per observation.")

    p_means = []
    p_variances = []
    for e in envs:
        a, b = residuals[labels == e], residuals[labels != e]
        if min(a.size, b.size) < 2:
            raise ValueError(f"Environment {e!r} or its complement has fewer than 2 observations.")
        # Classic pooled-variance two-sample t test, as the null assumes equal variances.
        p_mean = float(stats.ttest_ind(a, b, equal_var=True).pvalue)
        variance_ratio = float(np.var(a, ddof=1) / np.var(b, ddof=1))
        p_var = 2 * min(
            stats.f.cdf(variance_ratio, a.size - 1, b.size - 1),
            stats.f.sf(variance_ratio, a.size - 1, b.size - 1),
        )
        if not (np.isfinite(p_mean) and np.isfinite(p_var)):
            raise ValueError("Residual tests produced a non-finite p-value.")
        p_means.append(p_mean)
        p_variances.append(p_var)

    p_equal_means = min(1.0, len(envs) * min(p_means))
    p_equal_variances = min(1.0, len(envs) * min(p_variances))
    return float(min(1.0, 2.0 * min(p_equal_means, p_equal_variances)))


def pooled_rectangular_ci(data: Any, S: Iterable[int], alpha: float = 0.05) -> dict[int, tuple[float, float]]:
    """Paper's pooled (1-alpha) rectangular, Bonferroni OLS region.

    Returns intervals for coefficients of S only. Coefficients outside S are
    fixed at 0; the intercept is fitted but is not included in the output.
    """
    S = _subset(data, S)
    if not (0 < alpha < 1):
        raise ValueError("alpha must be strictly between 0 and 1.")
    if not S:
        return {}
    X, y = data.get_all(S, add_intercept=True)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.shape[1] != len(S) + 1:
        raise ValueError("get_all(S) must return a design with an intercept in column 0.")
    beta, _, sigma2 = _ols(X, y)
    df = X.shape[0] - X.shape[1]
    # Solve rather than constructing an explicit inverse.
    inv_gram = solve(X.T @ X, np.eye(X.shape[1]), assume_a="pos")
    se = np.sqrt(sigma2 * np.diag(inv_gram)[1:])
    cutoff = stats.t.ppf(1 - alpha / (2 * len(S)), df)
    return {j: (float(b - cutoff * s), float(b + cutoff * s))
            for j, b, s in zip(S, beta[1:], se)}


@dataclass
class ICPResult:
    selected: set[int]
    accepted_sets: list[tuple[int, ...]]
    pvalues: dict[tuple[int, ...], float]
    confidence_regions: dict[tuple[int, ...], dict[int, tuple[float, float]]]
    any_model_accepted: bool
    search_complete: bool = True


def invariant_prediction(
    data: Any,
    *,
    method: str = "I",
    alpha: float = 0.05,
    max_size: int | None = None,
    compute_ci: bool = True,
    early_stop: bool | None = None,
    candidate_sets: Iterable[Iterable[int]] | None = None,
) -> ICPResult:
    """Test candidate subsets and intersect non-rejected sets.

    max_size=None enumerates all 2**p subsets, as in the original paper.
    Restricting max_size can invalidate the coverage guarantee unless the
    true causal set is known to lie in the enumerated candidate family.

    candidate_sets optionally restricts the search to an explicit family of
    subsets (e.g. the surviving sets from an earlier A-ICP iteration). None
    means all subsets up to max_size. An empty family means no tests, not all
    subsets. Coverage requires that the true parent set has not been excluded.
    search_complete refers to the supplied candidate family.

    early_stop defaults to True when compute_ci=False, and False otherwise.
    If enabled, accepting the empty set terminates the search because the
    final intersection is necessarily empty. In that case, accepted_sets
    and pvalues contain only the subsets tested, and search_complete=False
    indicates that some candidates were skipped. Set early_stop=False to
    obtain all accepted sets and p-values (e.g. for A-ICP stability ratios).
    Early stopping is incompatible with complete confidence regions.
    """
    if not (0 < alpha < 1):
        raise ValueError("alpha must be strictly between 0 and 1.")
    tests = {"I": method1_pvalue, "II": method2_pvalue}
    if method not in tests:
        raise ValueError("method must be 'I' or 'II'.")
    if max_size is None:
        max_size = data.p
    if not (0 <= max_size <= data.p):
        raise ValueError("max_size must be between 0 and data.p.")
    if early_stop is None:
        early_stop = not compute_ci
    if early_stop and compute_ci:
        raise ValueError("Set compute_ci=False to enable early stopping.")

    accepted = []
    pvalues = {}
    regions = {}
    if candidate_sets is None:
        candidates = (S for size in range(max_size + 1)
                      for S in combinations(range(data.p), size))
    else:
        unique = set()
        for S in candidate_sets:
            S = tuple(S)
            if any(not isinstance(j, (int, np.integer)) or
                   isinstance(j, (bool, np.bool_)) for j in S):
                raise ValueError("candidate_sets must contain integer indices.")
            S = tuple(sorted(_subset(data, S)))
            if len(S) > max_size:
                raise ValueError("A candidate subset exceeds max_size.")
            unique.add(S)
        candidates = iter(sorted(unique, key=lambda S: (len(S), S)))

    for S in candidates:
        pvalue = tests[method](data, S)
        pvalues[S] = pvalue
        if pvalue >= alpha:
            accepted.append(S)
            if compute_ci:
                regions[S] = pooled_rectangular_ci(data, S, alpha)
            if early_stop and not S and max_size > 0:
                return ICPResult(set(), accepted, pvalues, regions, True,
                                 search_complete=False)

    selected = set.intersection(*(set(S) for S in accepted)) if accepted else set()
    return ICPResult(selected, accepted, pvalues, regions, bool(accepted))


def _lasso_support(X, y, lambda_):
    """Nonzero Lasso coefficients, with standardized predictors."""
    from sklearn.linear_model import Lasso
    from sklearn.preprocessing import StandardScaler

    if not np.isfinite(lambda_) or lambda_ <= 0:
        raise ValueError("lambda_ must be finite and strictly positive.")
    if X.shape[1] == 0:
        return set()
    X_std = StandardScaler().fit_transform(X)
    model = Lasso(alpha=lambda_, fit_intercept=True, max_iter=20000, tol=1e-7)
    model.fit(X_std, y)
    return set(map(int, np.flatnonzero(model.coef_ != 0)))


def lasso_selection(data: Any, *, lambda_: float = 0.1) -> set[int]:
    """Ordinary pooled Lasso support (no significance testing)."""
    X, y = data.get_all(add_intercept=False)
    return _lasso_support(np.asarray(X, dtype=float), np.asarray(y, dtype=float).reshape(-1), lambda_)


def lasso_pvalues(data: Any, *, lambda_: float = 0.1) -> dict[int, float]:
    """Split-sample post-Lasso p-values for pooled regression associations.

    Split each environment into training and inference samples with a fixed
    seed. Fit Lasso on the training half and OLS on its selected variables
    on the independent inference half. Use HC3 standard errors and an
    approximate t reference distribution, not exact selective Lasso tests.
    Unselected variables receive 1 by convention (not a computed p-value).
    Tests refer to the selected regression model, not causal effects.
    """
    X, y = data.get_all(add_intercept=False)
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float).reshape(-1)
    labels = np.asarray(data.environments)
    rng = np.random.default_rng(0)
    train, holdout = [], []
    for e in data.E:
        ids = rng.permutation(np.flatnonzero(labels == e))
        if len(ids) < 2:
            raise ValueError("Split-sample Lasso needs at least two rows per environment.")
        cut = len(ids) // 2
        train.extend(ids[:cut])
        holdout.extend(ids[cut:])

    selected = sorted(_lasso_support(X[train], y[train], lambda_))
    pvalues = dict.fromkeys(range(X.shape[1]), 1.0)
    if not selected:
        return pvalues

    Z = np.column_stack((np.ones(len(holdout)), X[holdout][:, selected]))
    response = y[holdout]
    n, k = Z.shape
    if n <= k or np.linalg.matrix_rank(Z) != k:
        raise ValueError("Inference-half OLS needs n > k and full column rank.")
    Q, R = np.linalg.qr(Z, mode="reduced")
    beta = np.linalg.solve(R, Q.T @ response)
    residuals = response - Z @ beta
    leverage = np.sum(Q**2, axis=1)
    if np.any(1 - leverage <= 1e-12):
        raise ValueError("HC3 is undefined for unit-leverage observations.")
    weights = (residuals / (1 - leverage)) ** 2
    influence = np.linalg.solve(R, Q.T)
    se = np.sqrt((influence**2) @ weights)
    if not np.isfinite(se[1:]).all() or np.any(se[1:] <= 0):
        raise ValueError("Inference-half standard errors are undefined.")
    pvals = 2 * stats.t.sf(np.abs(beta[1:] / se[1:]), df=n-k)
    pvalues.update(zip(selected, map(float, pvals)))
    return pvalues


def lasso_test(data: Any, *, alpha: float = 0.05, lambda_: float = 0.1) -> set[int]:
    """Return non-rejected predictor indices (p-value > alpha)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")
    return {j for j, p in lasso_pvalues(data, lambda_=lambda_).items() if p > alpha}


def lasso_significant(data: Any, *, alpha: float = 0.05, lambda_: float = 0.1) -> set[int]:
    """Return significant predictor indices (p-value <= alpha)."""
    return set(range(data.p)) - lasso_test(data, alpha=alpha, lambda_=lambda_)


def lasso_oracle(
    data: Any,
    *,
    lambdas: Iterable[float] | None = None,
    random_state: int = 0,
    return_details: bool = False,
) -> set[int] | tuple[set[int], float, dict[float, float]]:
    """Oracle-tune pooled Lasso by mean five-fold Jaccard similarity.

    Fits on four folds and compares the selected support to data.Causals.
    Held-out observations are not used to score support recovery; this is
    five-fold subsampling with oracle labels, not predictive CV.
    Default grid spans 0.001 to 1.01 times the full-data zero-support
    penalty threshold (40 logarithmically spaced values).
    Ties favor larger penalties. Refit on all observations after tuning.
    With return_details=True, return (selected, best_lambda, scores),
    where scores maps each candidate penalty to mean Jaccard similarity.
    """
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    X, y = data.get_all(add_intercept=False)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if len(y) < 5:
        raise ValueError("Five-fold tuning requires at least five observations.")
    truth = set(_subset(data, data.Causals))

    if lambdas is None:
        if X.shape[1]:
            X_std = StandardScaler().fit_transform(X)
            lambda_max = float(np.max(np.abs(X_std.T @ (y - y.mean()))) / len(y))
        else:
            lambda_max = 0.0
        if lambda_max == 0:
            lambda_max = 1.0
        grid = lambda_max * np.geomspace(0.001, 1.01, 40)
    else:
        grid = np.asarray(list(lambdas), dtype=float)
    if grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all() or np.any(grid <= 0):
        raise ValueError("lambdas must be a nonempty vector of finite positive penalties.")
    grid = np.unique(grid)

    folds = [train for train, _ in KFold(
        n_splits=5, shuffle=True, random_state=random_state
    ).split(X)]
    scores = {}
    for penalty in grid:
        fold_scores = []
        for train in folds:
            selected = _lasso_support(X[train], y[train], float(penalty))
            union = selected | truth
            fold_scores.append(len(selected & truth) / len(union) if union else 1.0)
        scores[float(penalty)] = float(np.mean(fold_scores))

    best_lambda = max(scores, key=lambda penalty: (scores[penalty], penalty))
    selected = lasso_selection(data, lambda_=best_lambda)
    if return_details:
        return selected, best_lambda, scores
    return selected


def lasso_cv(
    data: Any,
    *,
    lambdas: Iterable[float] | None = None,
    random_state: int = 0,
    return_details: bool = False,
) -> set[int] | tuple[set[int], float, dict[float, float]]:
    """Tune pooled Lasso by mean held-out prediction MSE in five-fold CV.

    Standardize using training rows only in each fold. The default candidate
    grid uses the full-data zero-support penalty threshold, as in lasso_oracle.
    Supply a fixed grid via lambdas to avoid data-dependent grid construction.
    Ties favor larger penalties. Refit on all rows after tuning.
    Does not access data.Causals. With return_details=True, returns
    (selected, best_lambda, scores), where scores maps penalties to mean MSE.
    """
    from sklearn.linear_model import Lasso
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    X, y = data.get_all(add_intercept=False)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if len(y) < 5:
        raise ValueError("Five-fold tuning requires at least five observations.")

    if lambdas is None:
        if X.shape[1]:
            X_std = StandardScaler().fit_transform(X)
            lambda_max = float(np.max(np.abs(X_std.T @ (y - y.mean()))) / len(y))
        else:
            lambda_max = 0.0
        if lambda_max == 0:
            lambda_max = 1.0
        grid = lambda_max * np.geomspace(0.001, 1.01, 40)
    else:
        grid = np.asarray(list(lambdas), dtype=float)
    if grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all() or np.any(grid <= 0):
        raise ValueError("lambdas must be a nonempty vector of finite positive penalties.")
    grid = np.unique(grid)

    losses = {float(penalty): [] for penalty in grid}
    for train, valid in KFold(n_splits=5, shuffle=True, random_state=random_state).split(X):
        if X.shape[1] == 0:
            mse = float(np.mean((y[valid] - y[train].mean()) ** 2))
            for values in losses.values():
                values.append(mse)
            continue
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train])
        X_valid = scaler.transform(X[valid])
        for penalty in losses:
            model = Lasso(alpha=penalty, fit_intercept=True, max_iter=20000, tol=1e-7)
            model.fit(X_train, y[train])
            mse = float(np.mean((y[valid] - model.predict(X_valid)) ** 2))
            losses[penalty].append(mse)

    scores = {penalty: float(np.mean(values)) for penalty, values in losses.items()}
    best_lambda = min(scores, key=lambda penalty: (scores[penalty], -penalty))
    selected = lasso_selection(data, lambda_=best_lambda)
    if return_details:
        return selected, best_lambda, scores
    return selected


# Also accept the originally requested spelling.
lasso_orcale = lasso_oracle
