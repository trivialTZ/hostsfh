"""Signed-flux Gaussian measurements with conditional correlated holdouts.

Caller supplies consistent flux/covariance units and physical model predictions.
"""
import numpy as np
from scipy.linalg import solve_triangular


def gaussian_logpdf(value, mean, covariance):
    value, mean, covariance = map(np.asarray, (value, mean, covariance))
    if value.shape != mean.shape or covariance.shape != (len(value), len(value)):
        raise ValueError("Gaussian dimensions differ")
    if len(value) == 0:
        return 0.
    lower = np.linalg.cholesky(covariance)
    r = solve_triangular(lower, value-mean, lower=True, check_finite=False)
    return float(-.5*(r@r + len(value)*np.log(2*np.pi)) - np.log(np.diag(lower)).sum())


class GaussianMeasurement:
    """Proper measured covariance plus explicit model-discrepancy assumptions.

    Model-dependent variance includes its normalization/log determinant.
    A fixed discrepancy is an assumption, not a measurement-noise calibration.
    """
    def __init__(self, measurement, scope="full", *, allow_empty_fit=False):
        if scope not in ("full", "holdout"):
            raise ValueError("scope must be full or holdout")
        self.y = np.asarray(measurement["observed"], float)
        self.C = np.asarray(measurement["covariance"], float)
        n = len(self.y)
        if self.y.ndim != 1 or self.C.shape != (n, n):
            raise ValueError("measurement/covariance shape mismatch")
        self.order = tuple(measurement["observable_order"])
        if len(self.order) != n or len(set(self.order)) != n:
            raise ValueError("unique covariance ordering required")
        full = np.asarray(measurement.get("fit_full_indices", list(range(n))), int)
        if full.ndim != 1 or len(set(full)) != len(full) or np.any((full<0)|(full>=n)):
            raise ValueError("invalid available measurement indices")
        active = self.C[np.ix_(full, full)]
        if (not np.isfinite(self.y[full]).all() or not np.isfinite(active).all()
                or not np.allclose(active, active.T, rtol=1e-12, atol=1e-12)):
            raise ValueError("invalid active measured covariance")
        if len(full):
            np.linalg.cholesky(active)
        self.fraction = np.asarray(measurement.get("model_sigma_fraction", np.zeros(n)), float)
        self.absolute = np.asarray(measurement.get("model_sigma_absolute", np.zeros(n)), float)
        if (self.fraction.shape != (n,) or self.absolute.shape != (n,)
                or not np.isfinite(self.fraction).all() or not np.isfinite(self.absolute).all()
                or np.any(self.fraction<0) or np.any(self.absolute<0)):
            raise ValueError("explicit finite nonnegative model-discrepancy scales required")
        requested = np.asarray(measurement.get("held_indices", []), int)
        if (requested.ndim != 1 or len(set(requested)) != len(requested)
                or not set(requested).issubset(set(full))):
            raise ValueError("held indices must be distinct available measurements")
        self.held = requested if scope == "holdout" else np.array([], int)
        if scope == "holdout" and not len(self.held):
            raise ValueError("no actual held measurement supplied")
        self.fit = np.asarray([i for i in full if i not in set(self.held)], int)
        if not len(self.fit) and not allow_empty_fit:
            raise ValueError("an empty likelihood requires explicit synthetic-null opt-in")
        self.scope = scope

    def covariance(self, model):
        model = np.asarray(model, float)
        if model.shape != self.y.shape or not np.isfinite(model).all():
            raise ValueError("finite full prediction vector required")
        return self.C + np.diag(self.absolute**2+(self.fraction*model)**2)

    def log_likelihood(self, model):
        model = np.asarray(model, float)
        cov = self.covariance(model)
        return gaussian_logpdf(self.y[self.fit], model[self.fit], cov[np.ix_(self.fit, self.fit)])

    def held_prediction(self, model):
        if not len(self.held):
            raise ValueError("this fit has no held measurement")
        model = np.asarray(model, float)
        cov = self.covariance(model)
        cross = cov[np.ix_(self.held, self.fit)]
        solved = np.linalg.solve(cov[np.ix_(self.fit, self.fit)], cross.T)
        mean = model[self.held] + solved.T @ (self.y[self.fit]-model[self.fit])
        conditional_cov = cov[np.ix_(self.held, self.held)] - cross @ solved
        return dict(mean=mean, covariance=conditional_cov, observed=self.y[self.held],
                    log_score=gaussian_logpdf(self.y[self.held], mean, conditional_cov))
