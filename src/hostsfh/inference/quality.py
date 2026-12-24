"""Does the best model describe the data at all? For ``hostsfh prepare``, ``fit`` and ``export``.

A posterior only says which parameters are better than others. When no model comes near the data,
for example because one flux has the wrong unit, it is narrow and wrong. NumPy and SciPy only.
"""
import numpy as np
from scipy.stats import chi2

from hostsfh import _numpy_model
from hostsfh.posterior import weighted_quantiles

#: The true model has a larger chi-square in one galaxy of 10 000, the best model in still fewer.
SMALLEST_PROBABILITY = 1e-4
CAUSES = ("a wrong unit or magnitude system (AB or Vega), a wrong filter file, a wrong redshift, "
          "or errors that are too small")
# Limits of the prior where hardly any galaxy lies: (lower, upper, unit). At the others a fit often
# ends for good reasons: a passive galaxy has A_V = 0, may be as old as the Universe and formed
# its stars fast; tau and metallicity are poorly known and the templates end there; and narrow
# spectral lines give zero dispersion. In fits of 84 good SYNTHETIC galaxies these other limits
# would have given 31 warnings; those below gave 2, for true values close to the limit.
_SUSPICIOUS_LIMITS = {
    "age": (True, False, "Gyr"), "massformed": (True, True, "in log10 Msun"),
    "Av": (False, True, "mag"), "shared_stellar_velocity_kms": (True, True, "km/s"),
    "shared_stellar_sigma_kms": (False, True, "km/s")}


def compare_photometry(flux, photometry, bands):
    """Compare model fluxes with the fitted bands.

    Parameters
    ----------
    flux : array (band,)
        Model flux in microJy, held bands included.
    photometry : dict
        ``context["likelihood"]["photometry"]``.
    bands : sequence of str

    Returns
    -------
    dict
        ``chi_square`` with the full covariance; ``tail_probability``, the chance that the true
        model has a larger one; ``fits_data``, False if that is below 1e-4; ``worst_band`` and
        ``worst_pull``; and ``bands``, one dictionary per fitted band. A pull is data minus model
        over the total error: measurement, plus the relative error of model and zero point.
    """
    fit = np.asarray(photometry["fit_index"])[np.asarray(photometry["fit_mask"])]
    covariance = _numpy_model.photometry_covariance(flux, photometry)[np.ix_(fit, fit)]
    error, observed = np.sqrt(np.diag(covariance)), np.asarray(photometry["observed"])[fit]
    white, _ = _numpy_model.whiten(observed-flux[fit], covariance)
    chi_square = float(white @ white)
    probability = float(chi2.sf(chi_square, len(fit))) if len(fit) else 1.
    rows = [dict(band=bands[i], observed_ujy=float(y), model_ujy=float(f), error_ujy=float(e),
                 pull=float((y-f)/e))
            for i, y, f, e in zip(fit, observed, flux[fit], error)]
    worst = max(rows, key=lambda row: abs(row["pull"]), default=dict(band=None, pull=None))
    return dict(chi_square=chi_square, fitted_bands=len(fit), tail_probability=probability,
                fits_data=probability >= SMALLEST_PROBABILITY, worst_band=worst["band"],
                worst_pull=worst["pull"], bands=rows)


def limits_reached(theta, log_weight, bounds, names):
    """Suspicious limits of the prior at which the posterior piles up.

    It does so if half of it lies within 3 % of the prior range from the limit, and closer to the
    limit than its own width: the density still rises towards the limit, or is highest there.

    Returns a list of dictionaries with ``parameter``, ``limit`` and ``unit``.
    """
    found, weight = [], np.exp(log_weight)
    for name, values, (low, high) in zip(names, np.transpose(theta), bounds):
        lower, upper, unit = _SUSPICIOUS_LIMITS.get(name.split(":")[-1], (False, False, ""))
        for limit, suspicious in ((low, lower), (high, upper)):
            if suspicious:
                near, middle, far = weighted_quantiles(np.abs(values-limit), weight, (.16, .5, .84))
                if middle < .03*(high-low) and near < .2*(far-near):
                    found.append(dict(parameter=name, limit=float(limit), unit=unit))
    return found


def fit_quality(theta, log_weight, log_likelihood, context, model, family):
    """Check a posterior against its data.

    Returns the result of :func:`compare_photometry` for the row of the highest likelihood, and
    ``at_prior_limit`` from :func:`limits_reached`. Spectra enter the choice of the row only.
    """
    photometry, names = context["likelihood"]["photometry"], model["sampled_parameter_order"]
    bands = [band["band"] for band in (model.get("model") or {}).get("passbands", [])]
    if len(bands) != len(photometry["observed"]):
        bands = [f"number {i+1}" for i in range(len(photometry["observed"]))]
    flux = _numpy_model.photometry(theta[np.argmax(log_likelihood)], context, family)
    return dict(compare_photometry(flux, photometry, bands), at_prior_limit=limits_reached(
        theta, log_weight, context["prior"]["physical_bounds"], names))


def describe_match(quality):
    """The chi-square and the worst band in words."""
    number, count, pull = quality["chi_square"], quality["fitted_bands"], quality["worst_pull"]
    return (f"chi-square {number:.{0 if number >= 100 else 1}f} for {count} "
            f"band{'s' if count != 1 else ''}; worst band {quality['worst_band']}, "
            f"{abs(pull):.1f} sigma {'above' if pull > 0 else 'below'} the model")


def quality_messages(quality, explored=True):
    """What to tell the user about a fit, as pairs (text, whether it is a warning).

    There is no warning before the fit has reached its targets, because the best model may still be
    missing: the points of the exploration are dropped, and the outer shells are filled first.
    """
    if not quality:
        return []
    messages = []
    if quality["fitted_bands"]:
        match = describe_match(quality)
        if not explored:
            return [(f"best model so far: {match}", False)]
        messages.append((f"best model: {match}", False) if quality["fits_data"] else (
            f"the best model does not fit the data: {match}. Do not use the result, however "
            f"small its errors, before you know why. The usual causes are {CAUSES}", True))
    if explored and quality["at_prior_limit"]:
        limits = ", ".join(f"{x['parameter']} at {x['limit']:g} {x['unit']}"
                           for x in quality["at_prior_limit"])
        messages.append((f"the posterior piles up at a limit of the prior: {limits}. Hardly any "
                         "galaxy lies there, and the limit decides the result as much as the data. "
                         "Check units, filters, redshift and errors", True))
    return messages
