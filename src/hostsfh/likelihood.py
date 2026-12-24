"""Gaussian likelihood of correlated flux measurements, with held-out bands.

Fluxes keep their sign. Fluxes, covariance and model must share one unit; no
unit is assumed and nothing is converted.
"""
import numpy as np
from scipy.linalg import solve_triangular


def _check_covariance(matrix, what):
    """Refuse a covariance that is not finite, symmetric and positive definite."""
    if not np.isfinite(matrix).all():
        raise ValueError(f"The {what} has values that are not finite")
    variance = np.diag(matrix)
    if np.any(variance <= 0):
        raise ValueError(f"The {what} has a variance that is not positive (element "
                         f"{int(np.argmax(variance <= 0))})")
    # Compared as correlations: a fixed tolerance would depend on the flux unit.
    sigma = np.sqrt(variance)
    correlation = matrix / sigma[:, None] / sigma
    difference = np.abs(correlation - correlation.T)
    if difference.size and difference.max() > 1e-9:
        i, j = np.unravel_index(np.argmax(difference), difference.shape)
        raise ValueError(f"The {what} is not symmetric: elements ({i}, {j}) and ({j}, {i}) are "
                         f"{matrix[i, j]:g} and {matrix[j, i]:g}. Fill both triangles.")
    try:
        np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError:
        raise ValueError(f"The {what} is not positive definite") from None


def _logpdf(value, mean, covariance):
    if not len(value):
        return 0.
    lower = np.linalg.cholesky(covariance)
    r = solve_triangular(lower, value - mean, lower=True, check_finite=False)
    return float(-.5 * (r @ r + len(value) * np.log(2 * np.pi)) - np.log(np.diag(lower)).sum())


def gaussian_logpdf(value, mean, covariance):
    """Log density of a multivariate normal; the covariance must be symmetric."""
    value, mean, covariance = (np.asarray(x, float) for x in (value, mean, covariance))
    if value.ndim != 1 or value.shape != mean.shape or covariance.shape != (len(value),) * 2:
        raise ValueError(f"Value, mean and covariance have shapes {value.shape}, {mean.shape} and "
                         f"{covariance.shape}; expected (n,), (n,) and (n, n)")
    _check_covariance(covariance, "covariance")
    return _logpdf(value, mean, covariance)


def _indices(value, n, what):
    """Integer positions from a list of integers or a boolean mask of length n."""
    index = np.asarray(value)
    if index.size == 0:
        return np.array([], int)
    if index.dtype == bool and index.shape == (n,):
        return np.flatnonzero(index)
    if index.ndim != 1 or not np.issubdtype(index.dtype, np.integer):
        raise ValueError(f"{what} must be a list of integers, or a boolean mask with one entry "
                         f"for each of the {n} measurements; got {value!r}")
    index = index.astype(int)
    if len(set(index.tolist())) != len(index) or np.any((index < 0) | (index >= n)):
        raise ValueError(f"{what} must be different integers from 0 to {n - 1}; got {value!r}")
    return index


class GaussianMeasurement:
    """Correlated measurements of one galaxy and their Gaussian likelihood.

    Parameters
    ----------
    measurement : dict
        ``observed`` (n,) and ``covariance`` (n, n) in one flux unit, and
        ``observable_order``, the n different names of the measurements. Optional:

        ``fit_full_indices``
            Measurements that may be used, as integers or as a boolean mask of
            length n. Default: all. The others may be NaN.
        ``held_indices``
            Measurements to be left out of the fit when ``scope="holdout"``,
            in the same form.
        ``model_sigma_fraction``, ``model_sigma_absolute``
            Extra independent model uncertainty (n,), as a fraction of the model
            flux and in flux units. Default: zero.
    scope : {"full", "holdout"}
        "holdout" fits the measurements that are not held and predicts the held
        ones. "full", the default, fits **all** usable measurements,
        ``held_indices`` included: it is the comparison fit that has seen the
        held data, and it has no held prediction.
    allow_empty_fit : bool
        Accept a measurement that leaves nothing to fit.
    """

    def __init__(self, measurement, scope="full", *, allow_empty_fit=False):
        if scope not in ("full", "holdout"):
            raise ValueError(f"scope must be 'full' or 'holdout', got {scope!r}")
        self.y = np.asarray(measurement["observed"], float)
        self.C = np.asarray(measurement["covariance"], float)
        n = len(self.y)
        if self.y.ndim != 1 or self.C.shape != (n, n):
            raise ValueError(f"observed and covariance have shapes {self.y.shape} and "
                             f"{self.C.shape}; expected (n,) and (n, n)")
        self.order = tuple(measurement["observable_order"])
        if len(self.order) != n or len(set(self.order)) != n:
            raise ValueError(f"observable_order must have {n} different names, got {self.order}")
        full = _indices(measurement.get("fit_full_indices", range(n)), n, "fit_full_indices")
        if not np.isfinite(self.y[full]).all():
            raise ValueError("A measurement selected by fit_full_indices is not finite")
        _check_covariance(self.C[np.ix_(full, full)], "covariance of the usable measurements")
        self.fraction = np.asarray(measurement.get("model_sigma_fraction", np.zeros(n)), float)
        self.absolute = np.asarray(measurement.get("model_sigma_absolute", np.zeros(n)), float)
        for name, sigma in (("model_sigma_fraction", self.fraction),
                            ("model_sigma_absolute", self.absolute)):
            if sigma.shape != (n,) or not np.isfinite(sigma).all() or np.any(sigma < 0):
                raise ValueError(f"{name} must have {n} finite nonnegative values")
        requested = _indices(measurement.get("held_indices", []), n, "held_indices")
        if not np.isin(requested, full).all():
            raise ValueError("held_indices must be among the measurements of fit_full_indices")
        if scope == "holdout" and not len(requested):
            raise ValueError("scope='holdout' needs held_indices")
        self.held = requested if scope == "holdout" else np.array([], int)
        self.fit = full[~np.isin(full, self.held)]
        if not len(self.fit) and not allow_empty_fit:
            raise ValueError("No measurement is left to fit; pass allow_empty_fit=True if this is "
                             "intended")
        self.scope = scope

    def covariance(self, model):
        """Measured covariance plus the independent model uncertainty at ``model`` (n,)."""
        model = np.asarray(model, float)
        if model.shape != self.y.shape or not np.isfinite(model).all():
            raise ValueError(f"The model must have {len(self.y)} finite values, also for "
                             "measurements that are not used")
        return self.C + np.diag(self.absolute**2 + (self.fraction * model)**2)

    def log_likelihood(self, model):
        """Log likelihood of the fitted measurements for the model fluxes (n,)."""
        model = np.asarray(model, float)
        cov = self.covariance(model)
        return _logpdf(self.y[self.fit], model[self.fit], cov[np.ix_(self.fit, self.fit)])

    def held_prediction(self, model):
        """Prediction of the held measurements, given the fitted ones and the model.

        Returns the conditional ``mean`` and ``covariance``, the ``observed``
        values and their ``log_score`` (log density).
        """
        if not len(self.held):
            raise ValueError("This fit used all measurements; pass scope='holdout' to leave "
                             "held_indices out of the fit and predict them")
        model = np.asarray(model, float)
        cov = self.covariance(model)
        cross = cov[np.ix_(self.held, self.fit)]
        solved = np.linalg.solve(cov[np.ix_(self.fit, self.fit)], cross.T)
        mean = model[self.held] + solved.T @ (self.y[self.fit] - model[self.fit])
        conditional_cov = cov[np.ix_(self.held, self.held)] - cross @ solved
        return dict(mean=mean, covariance=conditional_cov, observed=self.y[self.held],
                    log_score=_logpdf(self.y[self.held], mean, conditional_cov))
