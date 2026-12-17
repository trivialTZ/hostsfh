"""Dynamic-context FP64 GPU adapter for current native SharedSfhForward.

``evaluate_zone(theta, arrays, family)`` is JIT compiled with only ``family``
static. Every numeric host context is an explicit runtime PyTree argument;
same-shaped hosts reuse the executable without capturing grids in a closure.
Use ``jax.device_put(arrays)`` once per resident host, fixed/padded theta batch
shapes, and ``jax.block_until_ready(result)`` for synchronized timing.

This is the native discrete physical model, not a continuous SFH approximation.
Linear template contractions, prefix sums and photon convolutions reassociate
FP64 operations; numerical parity must be measured against the current native
model. It does not promise bitwise equality or support a different SPS family.
"""
from __future__ import annotations

from functools import partial
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

PARAMETER_ORDER = {
    "delayed": ("delayed:age", "delayed:massformed", "delayed:metallicity",
                "delayed:tau", "dust:Av"),
    "continuity4": ("continuity:massformed", "continuity:metallicity", "dust:Av",
                    "continuity:dsfr1", "continuity:dsfr2", "continuity:dsfr3"),
}


def _node_weights(value, nodes):
    high = jnp.clip(jnp.searchsorted(nodes, value, side="left"), 1, nodes.shape[0] - 1)
    low = high - 1
    fraction = (value - nodes[low]) / (nodes[high] - nodes[low])
    fraction = jnp.where(value <= nodes[0], 0., jnp.where(value >= nodes[-1], 1., fraction))
    return (jax.nn.one_hot(low, nodes.shape[0], dtype=jnp.float64) * (1. - fraction[:, None])
            + jax.nn.one_hot(high, nodes.shape[0], dtype=jnp.float64) * fraction[:, None])


def _trapz(value, delta):
    # Same adjacent-cell trapezoids as native np.trapezoid, before reduction.
    return jnp.sum(delta[None, :] * (value[:, 1:] + value[:, :-1]) / 2., axis=1)


def _full_spectrum(old, birth, transmission, arrays):
    old_dust, birth_dust = old * transmission, birth * transmission
    absorbed = _trapz(old - old_dust, arrays["wavelength_delta_A"])
    absorbed += _trapz(birth - birth_dust, arrays["wavelength_delta_A"])
    luminosity = old_dust + birth_dust
    luminosity += absorbed[:, None] * arrays["dust_emission_template"][None, :]
    flux = luminosity * arrays["igm_transmission"][None, :]
    flux /= arrays["luminosity_flux_denominator"]
    flux *= arrays["solar_luminosity_erg_s"]
    return flux


@partial(jax.jit, static_argnames=("family",))
def evaluate_zone(theta, arrays, family):
    """Evaluate physical rows with current native bounds and discrete SFH.

    Returns zone ``photometry`` [B,F] in microJy with nebular emission and
    fixed MW, ``stellar_spectrum`` [B,N] in observer erg/s/cm2/A before MW,
    ``sfh_mass`` [B,A] on all native fine-age cells (including zero padding),
    ``ssp_mass`` [B,S], ``formed_mass_per_bin`` [B,4] for continuity4 (B,0 for
    delayed), and ``valid`` [B]. Invalid rows return NaNs and valid=False.
    Photometric aperture mixing, spectral MW/response and shared kinematics
    belong to the current likelihood adapter, not this zone calculation.
    """
    if family not in PARAMETER_ORDER:
        raise ValueError("family must be delayed or continuity4")
    theta = jnp.asarray(theta, dtype=jnp.float64)
    if theta.ndim != 2 or theta.shape[1] != len(PARAMETER_ORDER[family]):
        raise ValueError("Wrong physical zone theta shape for current family")
    bounds = arrays["parameter_bounds"]
    valid = jnp.all(jnp.isfinite(theta), axis=1)
    valid &= jnp.all((theta >= bounds[:, 0]) & (theta <= bounds[:, 1]), axis=1)
    valid &= arrays["schema_version"] == 1
    valid &= arrays["family_code"] == (0 if family == "delayed" else 1)
    row = jnp.where(valid[:, None], theta, jnp.mean(bounds, axis=1)[None, :])
    ages = arrays["age_year"]
    if family == "delayed":
        age, log_mass, metallicity, tau, av = (row[:, i] for i in range(5))
        age, tau = age * 1e9, tau * 1e9
        time = age[:, None] - ages[None, :]
        # Native only evaluates positive formation times; safe tails avoid
        # overflow without introducing SFH outside strict native age support.
        time = jnp.where(ages[None, :] < age[:, None], time, 0.)
        raw_sfr = time * jnp.exp(-time / tau[:, None])
    else:
        log_mass, metallicity, av = (row[:, i] for i in range(3))
        ratios = jnp.concatenate((jnp.zeros((row.shape[0], 1), dtype=jnp.float64),
                                  jnp.cumsum(row[:, 3:6], axis=1)), axis=1)[:, ::-1]
        raw_sfr = jnp.matmul(10. ** ratios, arrays["continuity_mask"].T.astype(jnp.float64),
                             precision=jax.lax.Precision.HIGHEST)
    normalization = jnp.sum(raw_sfr * arrays["age_width_year"][None, :], axis=1)
    valid &= jnp.isfinite(normalization) & (normalization > 0.)
    sfr = raw_sfr * (10. ** log_mass / normalization)[:, None]
    mass = sfr * arrays["age_width_year"][None, :]
    valid &= ~jnp.any((ages[None, :] > arrays["universe_age_year"]) & (sfr > 0.), axis=1)
    # Native np.histogram's explicit-edge path uses cumulative histogram
    # values then differences, preserving its finite-precision tiny-cell
    # cancellation behavior rather than a different per-bin mass reduction.
    cumulative = jnp.concatenate((jnp.zeros((row.shape[0], 1), dtype=jnp.float64),
                                  jnp.cumsum(mass, axis=1)), axis=1)
    edges = cumulative[:, arrays["histogram_edge_index"]]
    ssp_mass = edges[:, 1:] - edges[:, :-1]
    bin_mass = jnp.matmul(mass, arrays["continuity_mask"].astype(jnp.float64),
                         precision=jax.lax.Precision.HIGHEST)
    zw = _node_weights(metallicity, arrays["metallicity_nodes"])
    coefficients = (zw[:, :, None] * ssp_mass[:, None, :]).reshape(row.shape[0], -1)
    young = jnp.matmul(coefficients, arrays["stellar_young_flat"], precision=jax.lax.Precision.HIGHEST)
    old = jnp.matmul(coefficients, arrays["stellar_old_flat"], precision=jax.lax.Precision.HIGHEST)
    nebular = jnp.matmul(coefficients, arrays["nebular_flat"], precision=jax.lax.Precision.HIGHEST)
    transmission = 10. ** (-av[:, None] * arrays["attenuation_cont"][None, :] / 2.5)
    # Native eta=1: no additional birth-cloud attenuation. With nebular
    # enabled fesc=0 removes young ionizing starlight before adding Cloudy.
    birth = jnp.where(arrays["ionizing"][None, :], 0., young) + nebular
    complete = _full_spectrum(old, birth, transmission, arrays)
    photometry = jnp.matmul(complete, arrays["photometry_matrix"].T, precision=jax.lax.Precision.HIGHEST)
    # SharedSfhForward.stellar_spectrum disables native.nebular and repeats
    # full-spectrum construction: ionizing stars and stellar-only dust energy
    # must be restored, not obtained by subtracting lines from complete flux.
    stellar_full = _full_spectrum(old, young, transmission, arrays)
    spectrum = jnp.sum(stellar_full[:, arrays["spectral_index"]]
                       * arrays["spectral_weight"][None, :, :], axis=-1)
    valid &= (jnp.all(jnp.isfinite(photometry), axis=1)
              & jnp.all(jnp.isfinite(spectrum), axis=1)
              & jnp.all(jnp.isfinite(mass), axis=1)
              & jnp.all(jnp.isfinite(complete), axis=1))
    outputs = dict(photometry=photometry, stellar_spectrum=spectrum,
                   sfh_mass=mass, ssp_mass=ssp_mass, formed_mass_per_bin=bin_mass)
    return {**{key: jnp.where(valid[:, None], value, jnp.nan)
               for key, value in outputs.items()}, "valid": valid}
