"""Galaxy model with one or two stellar populations: parameters or unit cube -> likelihood.

A context describes one galaxy (see :mod:`hostsfh.backends.jax`). Its layout fixes what is
computed, before compilation:

* The columns of ``likelihood["photometry_weights"]`` are the populations ("zones"): one, or an
  inner and an outer one. The weights say which share of a population's light each band sees.
* Without spectra all spectral work is left out.
* Each zone has 5 (``delayed``) or 6 (``continuity4``) parameters, zone after zone. If the prior
  has two more, they are the velocity and the velocity dispersion shared by the zones.

Every function takes a batch of rows, first axis = row, and is compiled once per array shape.
Importing this module switches JAX to 64-bit floats.
"""
from functools import partial

import jax
import jax.numpy as jnp

from . import require_x64
from .science_likelihood import evaluate_likelihood
from .science_prior import transform
from .science_sed import PARAMETER_ORDER, evaluate_zone


def _split(theta, context, family):
    """Zone parameters (row, zone, parameter) and kinematics (row, 2) or None."""
    if family not in PARAMETER_ORDER:
        raise ValueError(f"family must be 'delayed' or 'continuity4', got {family!r}")
    n = len(PARAMETER_ORDER[family])
    zones = context["likelihood"]["photometry_weights"].shape[1]
    if theta.ndim != 2 or theta.shape[1] not in (zones*n, zones*n+2):
        raise ValueError(f"{family} with {zones} zone(s) needs rows of {zones*n} or {zones*n+2} "
                         f"parameters, got shape {theta.shape}")
    kinematics = theta[:, zones*n:] if theta.shape[1] > zones*n else None
    return theta[:, :zones*n].reshape(-1, zones, n), kinematics


@partial(jax.jit, static_argnames=("family",))
def physical_from_theta(theta, context, family):
    """Model photometry, stellar spectra and star-formation histories, before the data enter.

    Returns
    -------
    dict
        ``photometry`` (row, band) in microJy, summed over zones; ``stellar_spectra`` (row,
        zone, wavelength) in erg/s/cm2/A, or None without spectra; ``sfh_mass`` (row, zone,
        age cell) formed mass in Msun; ``valid`` (row,).
    """
    require_x64()
    zone_theta, _ = _split(jnp.asarray(theta, dtype=jnp.float64), context, family)
    rows, zones, n = zone_theta.shape
    with_spectrum = len(context["likelihood"]["spectra"]) > 0
    light = evaluate_zone(zone_theta.reshape(rows*zones, n), context["sed"], family,
                          with_spectrum)
    light = {key: value.reshape((rows, zones)+value.shape[1:]) for key, value in light.items()}
    photometry = jnp.einsum("bzf,fz->bf", light["photometry"],
                            context["likelihood"]["photometry_weights"])
    return dict(photometry=photometry, stellar_spectra=light.get("stellar_spectrum"),
                sfh_mass=light["sfh_mass"], valid=jnp.all(light["valid"], axis=1))


@jax.jit
def likelihood_from_physical(physical, kinematics, likelihood_context):
    """Likelihood of the output of :func:`physical_from_theta`.

    ``kinematics`` (row, 2) holds velocity and dispersion in km/s, or is None without spectra.
    Useful to vary the kinematics while the stellar populations stay the same. The keys of the
    result are those of :func:`hostsfh.backends.jax.science_likelihood.evaluate_likelihood`.
    """
    result = evaluate_likelihood(physical["photometry"], physical["stellar_spectra"],
                                 kinematics, likelihood_context)
    return dict(result, total=jnp.where(physical["valid"], result["total"], -jnp.inf))


@partial(jax.jit, static_argnames=("family",))
def evaluate_theta(theta, context, family):
    """Everything known about parameter rows (row, parameter).

    Returns
    -------
    dict
        The keys of the likelihood (``total``, ``photometry_loglike``, ``spectra_loglike``,
        ``held_mean``, ``held_covariance``, ``held_log_score``), ``photometry`` (row, band) in
        microJy, ``sfh_mass`` (row, zone, age cell) in Msun and ``valid`` (row,). Rows outside
        the prior bounds have ``total`` = -inf and ``valid`` = False.
    """
    require_x64()
    theta = jnp.asarray(theta, dtype=jnp.float64)
    _, kinematics = _split(theta, context, family)
    physical = physical_from_theta(theta, context, family)
    likelihood = likelihood_from_physical(physical, kinematics, context["likelihood"])
    return dict(likelihood, photometry=physical["photometry"], sfh_mass=physical["sfh_mass"],
                valid=physical["valid"])


@partial(jax.jit, static_argnames=("family",))
def evaluate_cube(cube, context, family):
    """:func:`evaluate_theta` for rows of the prior's unit cube."""
    return evaluate_theta(transform(cube, context["prior"], family), context, family)


@partial(jax.jit, static_argnames=("family",))
def loglike_cube(cube, context, family):
    """Log-likelihood (row,) for rows of the prior's unit cube; this is what the sampler calls."""
    return evaluate_cube(cube, context, family)["total"]
