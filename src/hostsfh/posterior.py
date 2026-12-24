"""Weighted moments and quantiles of posterior draws, and held-out predictions."""
import numpy as np
from scipy.special import logsumexp


def normalized_log_weights(log_weight):
    """Log weights whose exponentials add up to 1. ``-inf`` means weight zero."""
    value = np.asarray(log_weight, dtype=np.float64)
    if (value.ndim != 1 or not len(value) or np.isnan(value).any()
            or np.isposinf(value).any() or not np.isfinite(value).any()):
        raise ValueError("Posterior log weights must be a one-dimensional array without NaN or "
                         "+inf and with at least one finite value")
    return value - logsumexp(value)


def weighted_quantiles(values, weight, probs):
    """Quantiles of weighted draws, for each column.

    Parameters
    ----------
    values : array (draw, ...)
        Draws along the first axis. Must be finite wherever the weight is positive.
    weight : array (draw,)
        Linear, nonnegative weights; they need not add up to 1.
    probs : sequence of float
        Probabilities between 0 and 1.

    Returns
    -------
    array (..., prob)
        The smallest drawn value at which the cumulative weight reaches the
        probability: always one of the draws, never an interpolation.
    """
    values = np.asarray(values, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    if weight.ndim != 1 or values.ndim < 1 or len(values) != len(weight):
        raise ValueError(f"Values of shape {values.shape} and weights of shape {weight.shape} "
                         "do not have the same draws")
    if not np.isfinite(weight).all() or np.any(weight < 0) or not weight.any():
        raise ValueError("Weights must be finite and nonnegative, with a positive sum")
    if probs.ndim != 1 or not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("Quantile probabilities must lie between 0 and 1")
    positive = weight > 0
    weight = weight[positive]
    columns = values.reshape(len(values), -1)
    result = np.empty((columns.shape[1], len(probs)))
    for index in range(columns.shape[1]):
        column = columns[positive, index]
        if not np.isfinite(column).all():
            raise ValueError("A draw with positive weight has a value that is not finite")
        order = np.argsort(column)
        cumulative = np.cumsum(weight[order])
        # The tolerance keeps a probability that is met exactly from slipping to
        # the next draw through rounding of the sum.
        rank = np.searchsorted(cumulative / cumulative[-1], probs * (1. - 1e-12))
        result[index] = column[order[rank]]
    return result.reshape(values.shape[1:] + (len(probs),))


def weighted_moments(value, log_weight):
    """Mean, standard deviation and 16/50/84 per cent quantiles of (draw, ...) values.

    A value that is not finite raises an error if its draw has positive weight.
    """
    value = np.asarray(value, dtype=np.float64)
    log_weight = normalized_log_weights(log_weight)
    if value.shape[0] != len(log_weight):
        raise ValueError(f"{value.shape[0]} rows of values for {len(log_weight)} log weights")
    weight = np.exp(log_weight)
    if not np.isfinite(value[weight > 0]).all():
        raise ValueError("A draw with positive weight has a value that is not finite")
    value = np.where(np.isfinite(value), value, 0.)
    flat = value.reshape(len(value), -1)
    mean = weight @ flat
    centered = flat - mean
    sd = np.sqrt(np.maximum(weight @ (centered * centered), 0.))
    quantiles = weighted_quantiles(flat, weight, (.16, .5, .84))
    shape = value.shape[1:]
    return dict(mean=mean.reshape(shape), sd=sd.reshape(shape),
                q16_q50_q84=quantiles.reshape(shape + (3,)))


def weighted_covariance(value, log_weight):
    """Covariance matrix of the flattened columns of (draw, ...) values."""
    value = np.asarray(value, dtype=np.float64)
    weight = np.exp(normalized_log_weights(log_weight))
    flat = value.reshape(len(value), -1)
    if not np.isfinite(flat[weight > 0]).all():
        raise ValueError("A draw with positive weight has a value that is not finite")
    flat = np.where(np.isfinite(flat), flat, 0.)
    centered = flat - weight @ flat
    return (centered * weight[:, None]).T @ centered


def held_mixture(means, covariances, log_scores, log_weight):
    """Posterior prediction of held-out data: a mixture of one Gaussian per draw.

    Parameters
    ----------
    means, covariances, log_scores : arrays (draw, h), (draw, h, h), (draw,)
        Prediction of each draw and its log density at the observed values, as
        given by :meth:`hostsfh.likelihood.GaussianMeasurement.held_prediction`.
    log_weight : array (draw,)
        Log posterior weights.

    Returns
    -------
    dict
        Mean and covariance of the mixture, the parts of the covariance within
        and between draws, and ``joint_log_score_nat``, the log density of the
        mixture itself. That is not the density of a Gaussian with the same moments.
    """
    means, covariances, scores = (np.asarray(x, dtype=np.float64)
                                  for x in (means, covariances, log_scores))
    lw = normalized_log_weights(log_weight)
    n, h = means.shape
    if covariances.shape != (n, h, h) or scores.shape != (n,) or len(lw) != n:
        raise ValueError(f"Held predictions have shapes {means.shape}, {covariances.shape} and "
                         f"{scores.shape} for {len(lw)} log weights")
    weight, active = np.exp(lw), np.exp(lw) > 0
    # A finite log weight can underflow when exponentiated, yet still dominate
    # a very small predictive density after adding its conditional log score.
    # Moment support and log-density support therefore differ numerically.
    density_support = np.isfinite(lw)
    if (not np.isfinite(means[active]).all() or not np.isfinite(covariances[active]).all()
            or np.isnan(scores[density_support]).any()
            or np.isposinf(scores[density_support]).any()):
        raise ValueError("A draw with positive weight has a held prediction that is not finite")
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
                density_semantics="Full conditional Gaussian mixture density, not Gaussian "
                                  "density at mixture moments")
