"""Weighted posterior moments and full conditional predictive mixtures.

Extracted from the established host product exporter. No sampling or fitting.
"""
import numpy as np
from scipy.special import logsumexp


def normalized_log_weights(log_weight):
    value = np.asarray(log_weight, dtype=np.float64)
    if (value.ndim != 1 or not len(value) or np.isnan(value).any()
            or np.isposinf(value).any() or not np.isfinite(value).any()):
        raise ValueError("Invalid original posterior log weights")
    return value - logsumexp(value)


def weighted_moments(value, log_weight):
    """Mean/SD/weighted quantiles; never remove positive-weight invalid values."""
    value = np.asarray(value, dtype=np.float64)
    log_weight = normalized_log_weights(log_weight)
    if value.shape[0] != len(log_weight):
        raise ValueError("Weighted value rows do not match posterior")
    weight = np.exp(log_weight)
    if not np.isfinite(value[weight > 0]).all():
        raise ValueError("Nonfinite derived value on positive posterior support")
    value = np.where(np.isfinite(value), value, 0.)
    flat = value.reshape(len(value), -1)
    mean = weight @ flat
    centered = flat - mean
    sd = np.sqrt(np.maximum(weight @ (centered * centered), 0.))
    quantiles = np.empty((flat.shape[1], 3))
    for column in range(flat.shape[1]):
        order = np.argsort(flat[:, column], kind="stable")
        position = np.searchsorted(np.cumsum(weight[order]), [.16, .5, .84], side="left")
        quantiles[column] = flat[order[np.minimum(position, len(order) - 1)], column]
    shape = value.shape[1:]
    return dict(mean=mean.reshape(shape), sd=sd.reshape(shape),
                q16_q50_q84=quantiles.reshape(shape + (3,)))


def weighted_covariance(value, log_weight):
    value = np.asarray(value, dtype=np.float64)
    weight = np.exp(normalized_log_weights(log_weight))
    flat = value.reshape(len(value), -1)
    if not np.isfinite(flat[weight > 0]).all():
        raise ValueError("Nonfinite joint functional on positive posterior support")
    flat = np.where(np.isfinite(flat), flat, 0.)
    centered = flat - weight @ flat
    return (centered * weight[:, None]).T @ centered


def held_mixture(means, covariances, log_scores, log_weight):
    """Native full-covariance conditional Gaussian mixture, all source rows."""
    means, covariances, scores = (np.asarray(x, dtype=np.float64)
                                  for x in (means, covariances, log_scores))
    lw = normalized_log_weights(log_weight)
    n, h = means.shape
    if covariances.shape != (n, h, h) or scores.shape != (n,) or len(lw) != n:
        raise ValueError("Held-prediction shape/order mismatch")
    weight, active = np.exp(lw), np.exp(lw) > 0
    # A finite log weight can underflow when exponentiated, yet still dominate
    # a very small predictive density after adding its conditional log score.
    # Moment support and log-density support therefore differ numerically.
    density_support = np.isfinite(lw)
    if (not np.isfinite(means[active]).all() or not np.isfinite(covariances[active]).all()
            or np.isnan(scores[density_support]).any()
            or np.isposinf(scores[density_support]).any()):
        raise ValueError("Invalid conditional prediction on positive posterior support")
    safe_mean = np.where(np.isfinite(means), means, 0.)
    safe_cov = np.where(np.isfinite(covariances), covariances, 0.)
    mean = weight @ safe_mean
    centered = safe_mean - mean
    within = np.einsum("n,nij->ij", weight, safe_cov)
    between = (centered * weight[:, None]).T @ centered
    terms = np.full(n, -np.inf)
    terms[density_support] = lw[density_support] + scores[density_support]
    return dict(predictive_mean=mean, predictive_covariance=within + between,
                within_conditional_covariance=within, between_history_covariance=between,
                joint_log_score_nat=float(logsumexp(terms)), posterior_rows=n,
                density_semantics="Full conditional Gaussian mixture density, not Gaussian density at mixture moments")
