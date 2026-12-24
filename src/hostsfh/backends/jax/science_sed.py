"""Light and mass of one stellar population.

The star-formation history is discrete: the star-formation rate of a cell is that at the
cell's central age, as in BAGPIPES (Carnall et al. 2018). Formed mass per cell is summed over
the age range of each stellar template, templates are interpolated linearly in metallicity,
dimmed by dust, and the absorbed energy returns in the infrared.

All arrays of the context are function arguments, so galaxies whose arrays have equal shapes
share one compiled program. Importing this module switches JAX to 64-bit floats.
"""
from functools import partial
import math

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from . import require_x64
from .science_prior import CONTINUITY_ORDER, DELAYED_ORDER

PARAMETER_ORDER = {"delayed": DELAYED_ORDER, "continuity4": CONTINUITY_ORDER}


def _node_weights(value, nodes):
    """Linear interpolation weights (row, node); constant beyond the end nodes."""
    high = jnp.clip(jnp.searchsorted(nodes, value, side="left"), 1, len(nodes)-1)
    fraction = (value-nodes[high-1])/(nodes[high]-nodes[high-1])
    fraction = jnp.clip(fraction, 0., 1.)[:, None]
    return (jax.nn.one_hot(high-1, len(nodes), dtype=jnp.float64)*(1.-fraction)
            + jax.nn.one_hot(high, len(nodes), dtype=jnp.float64)*fraction)


def _cumulative(mass):
    """Running sum with a leading zero, so that differences give the mass between two cells."""
    return jnp.pad(jnp.cumsum(mass, axis=1), ((0, 0), (1, 0)))


def _star_formation(row, arrays, family):
    """Relative star-formation rate per age cell, log10 formed mass, metallicity and Av."""
    ages = arrays["age_year"]
    if family == "delayed":
        start, log_mass, metallicity, tau, av = row.T
        since_start = jnp.maximum(start[:, None]*1e9-ages[None, :], 0.)
        sfr = since_start*jnp.exp(-since_start/(tau[:, None]*1e9))
    else:
        log_mass, metallicity, av = row[:, :3].T
        # The steps start at the oldest bin; the columns of the mask start at the youngest.
        log_sfr = _cumulative(row[:, 3:6])[:, ::-1]
        sfr = (10.**log_sfr) @ arrays["continuity_mask"].T.astype(jnp.float64)
    return sfr, log_mass, metallicity, av


@partial(jax.jit, static_argnames=("family", "with_spectrum"))
def evaluate_zone(theta, arrays, family, with_spectrum=True):
    """Evaluate parameter rows of one stellar population.

    Parameters
    ----------
    theta : array (row, parameter)
        In the order ``PARAMETER_ORDER[family]``.
    arrays : dict
        ``context["sed"]``.
    family : {"delayed", "continuity4"}
    with_spectrum : bool
        False skips everything that only the spectrum needs.

    Returns
    -------
    dict
        ``photometry`` (row, band) in microJy, stars, gas and dust; ``sfh_mass`` (row, age
        cell) formed mass in Msun; ``ssp_mass`` (row, template age) the same mass summed over
        each template; ``valid`` (row,). With ``with_spectrum`` also ``stellar_spectrum``
        (row, wavelength), observed erg/s/cm2/A without gas lines. Rows outside the prior
        bounds are NaN with ``valid`` False. Milky Way dust is included in the photometry
        matrix but not in the spectrum.
    """
    require_x64()
    if family not in PARAMETER_ORDER:
        raise ValueError(f"family must be 'delayed' or 'continuity4', got {family!r}")
    theta = jnp.asarray(theta, dtype=jnp.float64)
    if theta.ndim != 2 or theta.shape[1] != len(PARAMETER_ORDER[family]):
        raise ValueError(f"{family} needs rows of {len(PARAMETER_ORDER[family])} parameters, "
                         f"got shape {theta.shape}")
    low, high = arrays["parameter_bounds"].T
    valid = (jnp.all((theta >= low) & (theta <= high), axis=1)  # False for NaN
             & (arrays["schema_version"] == 1)
             & (arrays["family_code"] == (0 if family == "delayed" else 1)))
    row = jnp.where(valid[:, None], theta, (low+high)/2.)

    ages, width = arrays["age_year"], arrays["age_width_year"]
    sfr, log_mass, metallicity, av = _star_formation(row, arrays, family)
    valid &= ~jnp.any((ages > arrays["universe_age_year"]) & (sfr > 0.), axis=1)
    total = sfr @ width
    valid &= jnp.isfinite(total) & (total > 0.)
    mass = sfr*(10.**log_mass/total)[:, None]*width
    at_edges = _cumulative(mass)[:, arrays["histogram_edge_index"]]
    ssp_mass = at_edges[:, 1:]-at_edges[:, :-1]

    share = _node_weights(metallicity, arrays["metallicity_nodes"])
    coefficients = (share[:, :, None]*ssp_mass[:, None, :]).reshape(len(row), -1)
    transmission = jnp.exp(-math.log(10.)/2.5*av[:, None]*arrays["attenuation_cont"])
    step = arrays["wavelength_delta_A"]
    trapezoid = (jnp.pad(step, (0, 1))+jnp.pad(step, (1, 0)))/2.
    unit = arrays["solar_luminosity_erg_s"]/arrays["luminosity_flux_denominator"]
    unit = unit*arrays["igm_transmission"]

    def attenuated(templates):
        """Dimmed light per wavelength, and the luminosity that the dust re-emits."""
        light = coefficients @ templates
        dimmed = light*transmission
        return dimmed, (light-dimmed) @ trapezoid

    # Gas absorbs the ionising light of young stars and re-emits it: the nebular templates
    # replace that light in the photometry. The spectra are compared with starlight only.
    young, old = arrays["stellar_young_flat"], arrays["stellar_old_flat"]
    dimmed, absorbed = attenuated(old+jnp.where(arrays["ionizing"], 0., young)
                                  + arrays["nebular_flat"])
    to_band = arrays["photometry_matrix"]*unit
    photometry = (dimmed @ to_band.T
                  + absorbed[:, None]*(to_band @ arrays["dust_emission_template"]))
    valid &= jnp.all(jnp.isfinite(photometry), axis=1) & jnp.all(jnp.isfinite(mass), axis=1)
    result = dict(photometry=photometry, sfh_mass=mass, ssp_mass=ssp_mass)
    if with_spectrum:
        dimmed, absorbed = attenuated(old+young)
        flux = unit*(dimmed+absorbed[:, None]*arrays["dust_emission_template"])
        spectrum = jnp.sum(flux[:, arrays["spectral_index"]]*arrays["spectral_weight"], axis=-1)
        valid &= jnp.all(jnp.isfinite(spectrum), axis=1)
        result["stellar_spectrum"] = spectrum
    result = {key: jnp.where(valid[:, None], value, jnp.nan) for key, value in result.items()}
    return dict(result, valid=valid)
