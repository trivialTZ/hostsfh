"""Test material for the JAX likelihood: a NumPy/SciPy model and SYNTHETIC random contexts.

``evaluate`` and its stages come from ``hostsfh._numpy_model``, which shares no code with the
JAX version. ``random_context`` draws arrays with awkward shapes and values. The numbers do
not look like a galaxy; they are chosen so that a wrong index, unit, sign or normalisation in
any stage changes the result.
"""
import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import cholesky_banded, solve_banded
from scipy.special import gammaln
from scipy.stats import t as student_t

from hostsfh._numpy_model import (cube_from_theta, evaluate, photometry_loglike, spectrum_loglike,
                                  spectrum_model, theta_from_cube, zone_light)

__all__ = ["cube_from_theta", "evaluate", "photometry_loglike", "random_context",
           "spectrum_loglike", "spectrum_model", "theta_from_cube", "zone_light"]

C_KMS = 299792.458


def _prior(family, zones, kinematics, max_age_gyr):
    if family == "delayed":
        zone = [(.1, max_age_gyr, 0), (6, 13, 0), (.05, 2.5, 1), (.1, 15, 1), (0, 3, 0)]
    else:
        zone = [(6, 13, 0), (.05, 2.5, 1), (0, 3, 0)]+[(-3, 3, 2)]*3
    rows = zone*zones+([(-500, 500, 0), (0, 400, 0)] if kinematics else [])
    bounds = np.array([r[:2] for r in rows], float)
    kind = np.array([r[2] for r in rows], float)
    interpolation = bounds.copy()
    interpolation[kind == 1] = np.log10(bounds[kind == 1])
    loc_scale, cdf = np.tile([0., 1.], (len(rows), 1)), np.tile([.25, .75], (len(rows), 1))
    loc_scale[kind == 2] = [0., .3]
    cdf[kind == 2] = student_t.cdf([-3, 3], 2, loc=0, scale=.3)
    return (dict(interpolation_bounds=interpolation, physical_bounds=bounds, kind=kind,
                 student_loc_scale=loc_scale, student_cdf_bounds=cdf),
            np.array([r[:2] for r in zone], float))


def _sed(rng, family, zone_bounds, n_bands, model_wave, max_age_gyr, n_wave, n_ssp):
    log_age = np.arange(6, np.log10(max_age_gyr)+9+.04, .02)
    edges = 10**np.concatenate(([log_age[0]-.01], (log_age[1:]+log_age[:-1])/2,
                                [log_age[-1]+.01]))
    edges[0] = 0
    edges = np.minimum(edges, max_age_gyr*1e9)
    age, width = 10**log_age, np.diff(edges)
    ssp_edges = np.concatenate(([0], np.geomspace(2e6, 2e10, n_ssp)))
    if family == "continuity4":
        bins = np.array([0, 30e6, 300e6, 2e9, max_age_gyr*1e9])
        mask = np.column_stack([(age > a) & (age < b) for a, b in zip(bins[:-1], bins[1:])])
    else:
        bins, mask = np.empty(0), np.empty((len(age), 0), bool)
    nodes = np.array([.005, .02, .2, .4, 1., 2.5, 5.])
    wave = np.unique(np.concatenate((np.geomspace(100, 1e6, n_wave//2),
                                     np.linspace(3000, 9000, n_wave-n_wave//2))))
    centre = (ssp_edges[1:]+ssp_edges[:-1])/2e9
    stars = ((centre+1e-3)**-.7)[None, :, None]*np.exp(-456/wave)/(1+(wave/3e4)**3)*1e-4
    stars = stars*(5000/wave)**(1.5*np.exp(-centre)[None, :, None]
                                + .1*np.arange(7)[:, None, None])
    stars = stars*(1+.2*rng.normal(size=stars.shape).clip(-2, 2))
    split = int(np.sum(ssp_edges < 1e7))          # one template is shared by young and old
    young_share = np.where(np.arange(n_ssp) < split, 1., 0.)
    young_share[split-1] = .4
    young = stars*young_share[None, :, None]
    gas = np.abs(rng.normal(size=stars.shape))*.2*young
    dust = np.where(wave > 3e4, (wave/1e6)**2*np.exp(-wave/1e6), 0)
    centres = np.linspace(3500, 9500, max(n_bands, 1))[:n_bands]
    centres[-1:] = 2e5                            # one band sees the dust emission
    matrix = (np.abs(rng.normal(size=(n_bands, len(wave))))
              * np.exp(-.5*((wave/centres[:, None]-1)/.15)**2))
    high = np.clip(np.searchsorted(wave, model_wave), 1, len(wave)-1)
    fraction = (model_wave-wave[high-1])/(wave[high]-wave[high-1])
    return dict(
        schema_version=np.int32(1), family_code=np.int32(family == "continuity4"),
        parameter_bounds=zone_bounds, age_year=age, age_width_year=width,
        universe_age_year=max_age_gyr*1e9,
        histogram_edge_index=np.searchsorted(age, ssp_edges).astype(np.int32),
        bin_edges_year=bins, continuity_mask=mask, wavelength_rest_A=wave,
        metallicity_nodes=nodes, stellar_young_flat=young.reshape(-1, len(wave)),
        stellar_old_flat=(stars-young).reshape(-1, len(wave)),
        nebular_flat=gas.reshape(-1, len(wave)), ionizing=wave < 912,
        attenuation_cont=np.where(wave < 22000, (5500/wave)**.9, .2*(22000/wave)),
        dust_emission_template=dust/trapezoid(dust, wave),
        igm_transmission=np.where(wave < 1216, .7, 1.), wavelength_delta_A=np.diff(wave),
        luminosity_flux_denominator=4*np.pi*(6.7e26)**2*1.05, solar_luminosity_erg_s=3.826e33,
        photometry_matrix=matrix/np.sum(matrix, axis=1, keepdims=True)*1e29,
        spectral_wavelength_rest_A=model_wave,
        # The third, empty column is padding: rows may use fewer entries than the array has.
        spectral_index=np.column_stack((high-1, high, 0*high)).astype(np.int32),
        spectral_weight=np.column_stack((1-fraction, fraction, 0*fraction)))


def _exposure(rng, number, zones, model_wave, n_pixels, n_basis, snr):
    centre = np.linspace(20, len(model_wave)-20, n_pixels).astype(int)
    offset = np.arange(-4, 5)
    profile = np.exp(-.5*(offset/2.)**2)
    x = np.linspace(-1, 1, n_pixels)
    basis = np.column_stack((np.ones(n_pixels), x, 1.5*x**2-.5, (x > .1)-np.mean(x > .1)))
    noise = snr**-2*np.array([1.2, .4, .1])[:, None]*np.ones(n_pixels)
    chol = cholesky_banded(noise, lower=True)
    flux = 1+.3*np.sin(6*x+number)+(.1+1/snr)*rng.normal(size=n_pixels)
    inverse = solve_banded((2, 0), chol, np.eye(n_pixels))
    white, logdet = inverse @ flux, 2*np.sum(np.log(chol[0]))
    a, b = 3., 2.
    constant = (gammaln(a+n_pixels/2)-gammaln(a)+a*np.log(b)
                - .5*(n_pixels*np.log(2*np.pi)+logdet))
    return dict(
        zone_weights=np.array([.6, .25-.1*number])[:zones],
        foreground=np.exp(-500/model_wave),
        response_index=(centre[:, None]+offset).astype(np.int32),
        # Rows need not sum to one: only the shape of the spectrum is fitted.
        response_weight=np.tile(profile/profile.sum()*(1+.05*number), (n_pixels, 1)),
        inverse_chol=inverse, basis_sd=(basis*[10., .2, .1, .2])[:, :n_basis], white_y=white,
        yy=white @ white, noise_a=a, noise_b=b, log_constant=constant,
        pixel_mask=np.ones(n_pixels, bool), pixel_count=np.int32(n_pixels))


def random_context(family="delayed", *, zones=2, spectra=((60, 3),), kinematics=None, n_fit=5,
                   n_held=2, n_unused=1, seed=0, snr=20., n_wave=160, n_model_wave=400,
                   step_kms=60., n_ssp=14, max_age_gyr=13.4):
    """SYNTHETIC context; ``spectra`` lists (pixels, calibration terms) of each spectrum.

    ``kinematics`` says whether the prior has velocity and dispersion; by default it has them
    when there is a spectrum. Unused bands are NaN, so a use of them is noticed.
    """
    rng = np.random.default_rng(seed)
    kinematics = bool(spectra) if kinematics is None else kinematics
    prior, zone_bounds = _prior(family, zones, kinematics, max_age_gyr)
    n_bands = n_fit+n_held+n_unused
    if not spectra:
        n_model_wave = 0
    model_wave = 3300*np.exp(np.arange(n_model_wave)*step_kms/C_KMS)
    sed = _sed(rng, family, zone_bounds, n_bands, model_wave, max_age_gyr, n_wave, n_ssp)
    order = rng.permutation(n_bands)
    fit, held, unused = np.split(order.astype(np.int32), [n_fit, n_fit+n_held])
    radius = int(4*400/step_kms+.5)
    likelihood = dict(
        schema_version=np.int32(1), model_wave=model_wave, dlog=step_kms/C_KMS, speed_kms=C_KMS,
        sigma_max_kms=400., kernel_offsets=np.arange(-radius, radius+1.),
        photometry_weights=rng.uniform(.2, 1, (n_bands, zones)),
        spectra=tuple(_exposure(rng, i, zones, model_wave, pixels, terms, snr)
                      for i, (pixels, terms) in enumerate(spectra)))
    context = dict(sed=sed, prior=prior, likelihood=likelihood)
    # Observed fluxes: the model at the centre of the prior with 10 % scatter.
    theta = theta_from_cube(np.full(len(prior["kind"]), .5), prior)
    size = 5+(family == "continuity4")
    flux = sum(zone_light(theta[z*size:(z+1)*size], sed, family)["photometry"]
               * likelihood["photometry_weights"][:, z] for z in range(zones))
    root = rng.normal(size=(n_bands, n_bands+3))
    scale = np.median(flux) if n_bands else 1.
    observed = flux*(1+.1*rng.normal(size=n_bands))
    covariance = (root @ root.T/(n_bands+3)+np.eye(n_bands))*1e-3*scale**2
    observed[unused] = covariance[unused] = covariance[:, unused] = np.nan
    likelihood["photometry"] = dict(
        observed=observed, covariance=covariance, fraction=np.full(n_bands, .05),
        absolute=np.full(n_bands, .01*scale), fit_index=fit, fit_mask=np.ones(n_fit, bool),
        fit_count=np.int32(n_fit), held_index=held, held_mask=np.ones(n_held, bool),
        held_count=np.int32(n_held))
    return context
