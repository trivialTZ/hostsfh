"""Write a SYNTHETIC galaxy bundle: input for ``hostsfh fit`` whose true history is known.

Nothing here is a real galaxy or a real stellar-population model. The toy templates are
blackbodies with a 4000 A break, a few absorption lines and emission lines. They behave like
galaxies in the ways that matter for a tutorial: young populations are blue and bright, old
ones red and faint, metals and dust redden, dust re-emits what it absorbs. The simulated data
are drawn from the same model that the fit uses, so a fit should recover the truth within its
errors; that tests the code, not the astrophysics.

>>> from hostsfh.synthetic import write_bundle
>>> write_bundle("SYNTHETIC_bundle", family="delayed", zones=1, spectra=0)  # doctest: +SKIP

then ``hostsfh fit --bundle SYNTHETIC_bundle ...``.
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, trapezoid
from scipy.special import expit, gammaln, ndtr

from . import _numpy_model
from .backends.jax.array_bundle import check_context, save_tree
from .backends.jax.science_prior import prior_arrays

C_KMS = 299792.458
_NOTE = "SYNTHETIC toy galaxy made by hostsfh.synthetic; not an observation"

#: Toy filters: name, centre and half width at half maximum (A).
BANDS = (("toy_u", 3600., 300.), ("toy_g", 4800., 700.), ("toy_r", 6300., 600.),
         ("toy_i", 7700., 600.), ("toy_z", 9100., 600.), ("toy_J", 12400., 900.),
         ("toy_K", 21600., 1600.), ("toy_W1", 34000., 3500.))
_INNER_BANDS = ("toy_g", "toy_r", "toy_z")   # also measured in a small central aperture
_BAND_SHAPE = {name+suffix: (centre, half_width) for name, centre, half_width in BANDS
               for suffix in ("", "_inner")}

_TRUTH = {
    ("delayed", 1): (9., 10.7, 1., 2.5, .4),
    ("delayed", 2): (11., 10.5, 1.4, 1., .2, 7., 10.4, .6, 5., .5),
    ("continuity4", 1): (10.7, 1., .4, -.1, -.3, -.2),
    ("continuity4", 2): (10.5, 1.4, .2, -.4, -.6, -.3, 10.4, .6, .5, .2, .1, .1),
}
_TRUE_KINEMATICS = (40., 170.)

_METALLICITY = np.array([.05, .2, .5, 1., 2.5])                  # solar units
_TEMPLATE_EDGES_YEAR = np.concatenate(([0, 3e6], np.geomspace(1e7, 1.4e10, 22)))
_BINS_YEAR = (0., 30e6, 300e6, 3e9)                              # continuity4, plus max age

# Wavelength (A), strength in old metal-rich stars, strength in A stars (peak at 0.4 Gyr).
_ABSORPTION = ((3734, 0, .25), (3750, 0, .3), (3771, 0, .35), (3798, 0, .4), (3835, .15, .45),
               (3889, .05, .45), (3934, .5, .1), (3969, .45, .45), (4102, .05, .45),
               (4227, .2, 0), (4304, .3, 0), (4340, .05, .45), (4383, .25, 0), (4531, .15, 0),
               (4668, .15, 0), (4861, .08, .45), (5175, .35, .03), (5270, .2, .02),
               (5335, .15, .02), (5406, .1, 0), (5892, .25, .03), (6277, .08, 0), (6563, .05, .4))
# Wavelength (A) and luminosity relative to H-beta.
_EMISSION = ((3727, 3.), (4340, .47), (4861, 1.), (4959, .7), (5007, 2.1), (6548, .3),
             (6563, 2.86), (6584, .9), (6717, .5), (6731, .4), (9069, .3), (9531, .7))


def _cosmology(redshift):
    """Age of the Universe (Gyr) and luminosity distance (cm); flat, H0 = 70, Omega_m = 0.3."""
    hubble_gyr = 977.792/70
    age = 2/3*hubble_gyr/np.sqrt(.7)*np.arcsinh(np.sqrt(.7/.3)*(1+redshift)**-1.5)
    distance = quad(lambda z: (.3*(1+z)**3+.7)**-.5, 0, redshift)[0]*C_KMS/70*(1+redshift)
    return age, distance*3.0857e24


def _blackbody(wave, temperature):
    """Blackbody per A with unit integral over wavelength."""
    x = np.minimum(1.4388e8/(wave*temperature), 500.)
    return 15/np.pi**4*x**4/np.expm1(x)/wave


def _templates(wave):
    """Toy starlight and gas light, Lsun/A per formed Msun: (metallicity, age, wavelength)."""
    edges = _TEMPLATE_EDGES_YEAR/1e9
    age = np.maximum((edges[1:]+edges[:-1])/2, 3e-3)[None, :, None]
    metal = _METALLICITY[:, None, None]
    luminosity = .35*(age/10)**-.9
    giants = .55*np.exp(-.7/age)
    light = ((1-giants)*_blackbody(wave, 5900*(age/10)**-.2*metal**-.03)
             + giants*_blackbody(wave, 4300*metal**-.06))
    old = metal**.25/(1+(age/.9)**-1.5)              # strength of metal features, 0 to 1.3
    a_stars = np.exp(-.5*(np.log10(age/.4)/.45)**2)
    light = light*(1-(.08+.3*old)*expit((3990-wave)/12))         # 4000 A break
    light = light*(1-.35*a_stars*expit((3700-wave)/15))          # Balmer break
    for centre, in_old, in_a in _ABSORPTION:
        depth = np.minimum(in_old*old+in_a*a_stars, .9)
        light = light*(1-depth*np.exp(-.5*((wave-centre)/6.)**2))
    stars = luminosity*light
    ionising = trapezoid(np.where(wave < 912, stars, 0), wave)[..., None]
    lines = sum(strength*np.exp(-.5*((wave-centre)/8.)**2)/(8*np.sqrt(2*np.pi))
                for centre, strength in _EMISSION)
    return stars, .015*ionising*lines


def _age_grid(max_age_gyr):
    """Centres and edges (years) of age cells of 0.02 dex; the last cell ends at the maximum."""
    log_age = np.arange(6, np.log10(max_age_gyr)+9, .02)
    edges = 10**np.concatenate((log_age-.01, log_age[-1:]+.01))
    edges[0], edges[-1] = 0., max_age_gyr*1e9
    return 10**log_age, edges


def _sed_arrays(family, bands, redshift, max_age_gyr, distance_cm, zone_bounds, model_wave,
                foreground_av):
    """The ``sed`` section of the context."""
    wave = np.unique(np.concatenate((
        np.geomspace(100, 911.9, 20), np.geomspace(912, 3400, 60), np.arange(3400, 7400, 6.),
        np.geomspace(7400, 5e4, 110), np.geomspace(5e4, 1e7, 50))))
    stars, gas = _templates(wave)
    young = np.arange(stars.shape[1]) < np.searchsorted(_TEMPLATE_EDGES_YEAR, 1e7)
    young = young[None, :, None]
    dust = wave**-1.5*_blackbody(wave, 40.)
    age, edges = _age_grid(max_age_gyr)
    if family == "continuity4":
        bins = np.array(_BINS_YEAR+(max_age_gyr*1e9,))
        mask = np.column_stack([(age > a) & (age < b) for a, b in zip(bins[:-1], bins[1:])])
    else:
        bins, mask = np.empty(0), np.empty((len(age), 0), bool)

    # AB flux of a photon-counting filter: integral(f_lambda T lambda) / (c integral(T/lambda)).
    observed_wave = wave*(1+redshift)
    step = np.diff(observed_wave)
    trapezoid_weight = (np.pad(step, (0, 1))+np.pad(step, (1, 0)))/2
    centre, half_width = np.transpose([_BAND_SHAPE[name] for name in bands])[..., None]
    response = 1/(1+(np.abs(observed_wave-centre)/half_width)**12)
    response[response < 1e-4] = 0
    matrix = response*observed_wave*trapezoid_weight*1e29
    matrix /= 2.99792458e18*np.sum(response/observed_wave*trapezoid_weight, 1, keepdims=True)
    matrix *= 10**(-.4*foreground_av*_dust_curve(observed_wave))

    high = np.clip(np.searchsorted(wave, model_wave), 1, len(wave)-1)
    fraction = (model_wave-wave[high-1])/(wave[high]-wave[high-1])
    return dict(
        schema_version=np.int32(1), family_code=np.int32(family == "continuity4"),
        parameter_bounds=zone_bounds, age_year=age, age_width_year=np.diff(edges),
        universe_age_year=max_age_gyr*1e9,
        histogram_edge_index=np.searchsorted(age, _TEMPLATE_EDGES_YEAR).astype(np.int32),
        bin_edges_year=bins, continuity_mask=mask, wavelength_rest_A=wave,
        wavelength_delta_A=np.diff(wave), metallicity_nodes=_METALLICITY,
        stellar_young_flat=(stars*young).reshape(-1, len(wave)),
        stellar_old_flat=(stars*~young).reshape(-1, len(wave)),
        nebular_flat=(gas*young).reshape(-1, len(wave)), ionizing=wave < 912,
        attenuation_cont=_dust_curve(wave), dust_emission_template=dust/trapezoid(dust, wave),
        igm_transmission=np.where(wave < 912, 0., 1.),
        luminosity_flux_denominator=4*np.pi*distance_cm**2*(1+redshift),
        solar_luminosity_erg_s=3.828e33, photometry_matrix=matrix,
        spectral_index=np.column_stack((high-1, high)).astype(np.int32),
        spectral_weight=np.column_stack((1-fraction, fraction)))


def _dust_curve(wave):
    """Attenuation relative to 5500 A: a power law of slope -0.7."""
    return (wave/5500)**-.7


def _exposure(number, zones, model_wave, redshift, foreground_av):
    """Response of one toy spectrograph: 12 A pixels, Gaussian line spread of 2.5 A (sigma)."""
    low, high = ((3850., 7250.), (4100., 6900.))[number]
    pixel_wave = np.arange(low, high, 12.)
    offset = model_wave*(1+redshift)-pixel_wave[:, None]
    share = (ndtr((offset+6)/2.5)-ndtr((offset-6)/2.5))*model_wave   # model pixels are uniform
    share = np.where(share > 1e-8*share.max(), share, 0.)            # in log wavelength
    first = np.argmax(share > 0, axis=1)
    index = first[:, None]+np.arange(np.max(np.sum(share > 0, axis=1)))
    index = np.minimum(index, len(model_wave)-1)
    weight = np.take_along_axis(share, index, axis=1)
    x = np.linspace(-1, 1, len(pixel_wave))
    basis = np.column_stack((np.ones_like(x), x, 1.5*x**2-.5))
    zone_weights = {1: ((.4,), (.2,)), 2: ((.7, .1), (.05, .4))}[zones][number]
    return pixel_wave, basis, dict(
        zone_weights=np.array(zone_weights),
        foreground=10**(-.4*foreground_av*_dust_curve(model_wave*(1+redshift))),
        response_index=index.astype(np.int32),
        response_weight=weight/weight.sum(1, keepdims=True),
        basis_sd=basis*[10., .1, .05])


def _add_spectrum_data(exposure, flux, error):
    """Store a spectrum with independent errors in the whitened form of the likelihood."""
    a, b, p = 3., 2., len(flux)
    white = flux/error
    constant = (gammaln(a+p/2)-gammaln(a)+a*np.log(b)-p/2*np.log(2*np.pi)
                - p*np.log(error))
    exposure.update(inverse_chol=np.eye(p)/error, white_y=white, yy=white @ white, noise_a=a,
                    noise_b=b, log_constant=constant, pixel_mask=np.ones(p, bool),
                    pixel_count=np.int32(p))


def _true_parameters(truth, family, zones, names, prior):
    """Default truth, with the changes in ``truth``, as an array in the order ``names``."""
    low, high = prior["physical_bounds"].T
    values = dict(zip(names, _TRUTH[family, zones]+_TRUE_KINEMATICS))
    for name, oldest in zip(names, high):
        if name.endswith("delayed:age"):         # the Universe is younger at high redshift
            values[name] = min(values[name], .9*oldest)
    unknown = set(truth or ())-set(names)
    if unknown:
        raise ValueError(f"Unknown parameter(s) in truth: {sorted(unknown)}; "
                         f"this bundle has {names}")
    values.update(truth or {})
    theta = np.array([values[name] for name in names], dtype=float)
    for name, value, a, b in zip(names, theta, low, high):
        if not a < value < b:
            raise ValueError(f"truth[{name!r}] = {value} is outside its prior ({a:g}, {b:g})")
    return theta


def write_bundle(out, *, family="delayed", zones=2, spectra=1, seed=0, truth=None,
                 held_bands=(), redshift=.05, photometry_error=.03, spectrum_snr=30.):
    """Write a SYNTHETIC galaxy with known star-formation history as a ``hostsfh fit`` bundle.

    Parameters
    ----------
    out : str or Path
        New or empty folder.
    family : {"delayed", "continuity4"}
        Form of the star-formation history, of the truth and of the fit.
    zones : {1, 2}
        One population ("global"), or an inner and an outer one. With two zones the bands g, r
        and z are also measured in a central aperture, as ``toy_g_inner`` etc.
    spectra : {0, 1, 2}
        Number of optical spectra (starlight only, no emission lines). Without a spectrum the
        model has no velocity and no velocity dispersion.
    seed : int
        Seed of the simulated measurement errors and of the check rows.
    truth : dict, optional
        True values that replace the defaults, e.g. ``{"delayed:age": 6.0}`` or, with two
        zones, ``{"O:delayed:age": 6.0}``. Units: ages and tau Gyr, masses log10 Msun,
        metallicity solar, Av mag, dsfr dex, velocities km/s.
    held_bands : sequence of str
        Bands left out of the fit, to compare with their prediction.
    redshift : float
        Between 0 and 1; sets distance and age of the Universe (flat, H0 = 70, Omega_m = 0.3).
    photometry_error : float
        Fractional error of every flux. The likelihood allows 1 % more for the model, and the
        simulated fluxes scatter by both.
    spectrum_snr : float
        Signal to noise per 12 A pixel of the first spectrum; the second one has half of it.

    Returns
    -------
    Path
        The folder, with ``context.npz``, ``context.schema.json``, ``MODEL.json``,
        ``REFERENCE.json``, ``native_probes.npz`` (32 rows evaluated with NumPy/SciPy, which
        ``hostsfh fit`` compares with JAX), ``history_grid.npz`` and
        ``SYNTHETIC_truth.json`` (true parameters and masses, the data in plain units).
    """
    if family not in ("delayed", "continuity4"):
        raise ValueError(f"family must be 'delayed' or 'continuity4', got {family!r}")
    if zones not in (1, 2) or spectra not in (0, 1, 2):
        raise ValueError(f"zones must be 1 or 2 and spectra 0, 1 or 2; got {zones}, {spectra}")
    if not (0 < redshift < 1 and photometry_error > 0 and spectrum_snr > 0):
        raise ValueError("Need 0 < redshift < 1, photometry_error > 0 and spectrum_snr > 0")
    bands = [name for name, _, _ in BANDS]
    inner = [name+"_inner" for name in _INNER_BANDS] if zones == 2 else []
    bands = bands+inner
    held_bands = [held_bands] if isinstance(held_bands, str) else list(held_bands)
    if set(held_bands)-set(bands) or len(held_bands) >= len(bands):
        raise ValueError(f"held_bands must be some, not all, of {bands}; got {held_bands}")
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not an empty folder")

    rng = np.random.default_rng(seed)
    max_age_gyr, distance_cm = _cosmology(redshift)
    foreground_av = .1
    prior, names = prior_arrays(family, max_age_gyr, zones=zones, kinematics=spectra > 0)
    n_zone = _numpy_model.N_ZONE_PARAMETERS[family]
    theta = _true_parameters(truth, family, zones, names, prior)

    dlog = 100/C_KMS                                       # model pixels of 100 km/s
    model_wave = np.exp(np.arange(np.log(3750/(1+redshift)), np.log(7400/(1+redshift)), dlog))
    sed = _sed_arrays(family, bands, redshift, max_age_gyr, distance_cm,
                      prior["physical_bounds"][:n_zone], model_wave, foreground_av)
    weights = np.ones((len(bands), zones))
    weights[len(bands)-len(inner):] = (.8, .1)[:zones]     # share of each zone in the aperture
    likelihood = dict(schema_version=np.int32(1), photometry_weights=weights, spectra=())
    if spectra:
        reach = int(4*400/100+.5)
        likelihood.update(model_wave=model_wave, dlog=dlog, speed_kms=C_KMS, sigma_max_kms=400.,
                          kernel_offsets=np.arange(-reach, reach+1.))
    else:
        for name in ("spectral_index", "spectral_weight"):
            del sed[name]
    context = dict(sed=sed, prior=prior, likelihood=likelihood)

    # Simulated photometry: the errors that the likelihood assumes, and nothing else.
    rows = theta[:zones*n_zone].reshape(zones, n_zone)
    light = [_numpy_model.zone_light(row, sed, family) for row in rows]
    true_flux = sum(zone["photometry"]*weights[:, z] for z, zone in enumerate(light))
    error, model_error = photometry_error*true_flux, np.full(len(bands), .01)
    flux = true_flux+np.hypot(error, model_error*true_flux)*rng.normal(size=len(bands))
    held = np.array([bands.index(name) for name in held_bands], dtype=np.int32)
    fit = np.setdiff1d(np.arange(len(bands)), held).astype(np.int32)
    likelihood["photometry"] = dict(
        observed=flux, covariance=np.diag(error**2), fraction=model_error,
        absolute=np.zeros(len(bands)), fit_index=fit, fit_mask=np.ones(len(fit), bool),
        fit_count=np.int32(len(fit)), held_index=held, held_mask=np.ones(len(held), bool),
        held_count=np.int32(len(held)))

    # Simulated spectra: true shape times a smooth calibration error, plus noise.
    spectrum_table = []
    for number in range(spectra):
        pixel_wave, basis, exposure = _exposure(number, zones, model_wave, redshift,
                                                foreground_av)
        shape = _numpy_model.spectrum_model(np.array([zone["stellar"] for zone in light]),
                                            theta[-2:], likelihood, exposure)
        shape = shape/shape.mean()
        true = shape*(basis @ np.concatenate(([1.], rng.normal(size=2)*[.1, .05])))
        noise = (1+number)/spectrum_snr*np.ones(len(true))
        data = true+noise*rng.normal(size=len(true))
        _add_spectrum_data(exposure, data, noise[0])
        likelihood["spectra"] += (exposure,)
        spectrum_table.append(dict(wavelength_observed_A=pixel_wave, flux=data, error=noise,
                                   true_flux=true, zone_weights=exposure["zone_weights"]))
    check_context(context)

    # Check rows: half anywhere in the prior, half close to the truth.
    cube = rng.uniform(.02, .98, (32, len(names)))
    near = _numpy_model.cube_from_theta(theta, prior)+rng.normal(size=(16, len(names)))*.01
    cube[16:] = np.clip(near, .001, .999)
    probe_theta = np.array([_numpy_model.theta_from_cube(row, prior) for row in cube])
    total = np.array([_numpy_model.evaluate(row, context, family)["total"]
                      for row in probe_theta])

    out.mkdir(parents=True, exist_ok=True)
    save_tree(out/"context.npz", context)
    np.savez(out/"native_probes.npz", cube=cube, theta=probe_theta, total=total)
    _, edges = _age_grid(max_age_gyr)
    template_age = np.maximum((_TEMPLATE_EDGES_YEAR[1:]+_TEMPLATE_EDGES_YEAR[:-1])/2, 3e6)
    surviving = np.clip(1-.11*np.log10(template_age/3e6), 0, 1)
    np.savez(out/"history_grid.npz", age_Gyr=sed["age_year"]/1e9, age_lower_Gyr=edges[:-1]/1e9,
             age_upper_Gyr=edges[1:]/1e9, age_width_years=sed["age_width_year"],
             live_frac_grid=np.tile(surviving, (len(_METALLICITY), 1)))

    zone_names = ["global"] if zones == 1 else ["inner", "outer"]
    target = "photometry" if not spectra else f"photometry + {spectra} spectrum(s)"
    passbands = [dict(zip(("band", "centre_A", "half_width_A"), (name,)+_BAND_SHAPE[name]))
                 for name in bands]
    _write_json(out/"MODEL.json", dict(
        note=_NOTE, mode="population_joint", family=family, zones=zone_names,
        sampled_parameter_order=names, likelihood_target=target, held_observables=held_bands,
        imf="", sps="SYNTHETIC toy templates of hostsfh.synthetic",
        model=dict(passbands=passbands, redshift=redshift, flux_unit="microJy")))
    _write_json(out/"REFERENCE.json", dict(
        host=f"SYNTHETIC-{family}-{zones}zone-{spectra}spec-seed{seed}", scope=_NOTE,
        family=family, parameter_order=names, spectral_target=target,
        held_observables=held_bands))
    _write_json(out/"SYNTHETIC_truth.json", dict(
        note=_NOTE, family=family, seed=seed, redshift=redshift, max_age_gyr=max_age_gyr,
        parameters=dict(zip(names, theta)),
        loglike=_numpy_model.evaluate(theta, context, family)["total"],
        zones={name: dict(
            log10_formed_mass=np.log10(zone["mass"].sum()),
            mass_weighted_age_gyr=zone["mass"] @ sed["age_year"]/zone["mass"].sum()/1e9,
            formed_mass_msun=zone["mass"]) for name, zone in zip(zone_names, light)},
        photometry=[dict(row, flux_microjy=flux[i], error_microjy=error[i],
                         true_flux_microjy=true_flux[i], zone_weights=weights[i],
                         used="held" if i in held else "fit")
                    for i, row in enumerate(passbands)],
        spectra=spectrum_table))
    return out


def _write_json(path, value):
    def plain(item):
        if isinstance(item, (np.ndarray, np.generic)):
            return item.tolist()
        raise TypeError(f"Cannot write {type(item).__name__} to JSON")
    Path(path).write_text(json.dumps(value, indent=1, default=plain)+"\n")
