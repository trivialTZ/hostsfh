"""Make the input folder of ``hostsfh fit`` from the photometry of a galaxy.

>>> from hostsfh.prepare import prepare_bundle
>>> prepare_bundle("PHOTOMETRY.json", "BUNDLE", family="delayed")  # doctest: +SKIP

or, in a shell, ``hostsfh prepare PHOTOMETRY.json --out BUNDLE``. This needs BAGPIPES 1.3 or
newer (``python -m pip install bagpipes``, 250 MB); nothing else in hostsfh does. The docs page
"From photometry to a fit" describes the input file.

**The model** is the one of BAGPIPES (Carnall et al. 2018) with these settings:

* Stars: the BC03 templates that come with BAGPIPES (Bruzual & Charlot 2003, 2016 version, MILES
  library), Kroupa (2001) IMF, one metallicity per zone, interpolated between the grid
  points. Solar metallicity is Z = 0.02, the convention of these models.
* Gas: Cloudy templates of continuum and lines for stars younger than 10 Myr, with log U = -3
  and the metallicity of the stars. The gas absorbs all light below 912 A of those stars.
* Dust: Calzetti et al. (2000) attenuation, equal for stars of all ages and for gas. The absorbed
  energy returns as a Draine & Li (2007) spectrum (q_PAH = 2, U_min = 1, gamma = 0.01).
* Absorption by the intergalactic medium (Inoue et al. 2014), distance and age of the Universe
  for flat Lambda-CDM with H0 = 70 km/s/Mpc and Omega_m = 0.3.
* Milky Way extinction: Fitzpatrick (1999), R_V = 3.1, applied inside every filter integral. Give
  fluxes that are *not* corrected for it.
* Filters count photons: the AB flux is int(f_lambda T lambda) / (c int(T / lambda)).

**Star-formation histories** (``family``), one per zone, with these priors:

* ``delayed``: SFR ~ t exp(-t/tau), t = time since the start. Start 0.1 Gyr ago to the age of the
  Universe (uniform), tau 0.1 to 15 Gyr (uniform in log).
* ``continuity4``: constant SFR between ages of 0, 30 Myr, 300 Myr, 3 Gyr and the age of the
  Universe. The log10 ratios of SFRs in adjacent bins follow a Student t with 2 degrees of
  freedom and scale 0.3, cut at +-3 (Leja et al. 2019).
* both: log10 formed mass 6 to 13 (uniform), metallicity 0.05 to 2.5 solar (uniform in log),
  A_V 0 to 3 mag (uniform).

**The likelihood** is a Gaussian in flux, so negative fluxes and upper limits (flux 0 +- sigma)
need no special case. ``systematic_fraction`` times the *model* flux is added in quadrature to
the error of each band; it stands for errors of templates and zero points.

A quick fit is made at once. If even its model misses the data, for example because of a wrong
unit, there is a warning; the long fit with ``hostsfh fit`` would not do better.

**The check.** The templates are taken from BAGPIPES as arrays, and the fit combines them in JAX.
``native_probes.npz`` holds 32 parameter rows whose fluxes BAGPIPES computed itself, from start
to finish. They are compared here with a NumPy version of the array model, and again by
``hostsfh fit`` with the JAX version.
"""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import sys
import textwrap
import warnings

import numpy as np
from scipy.optimize import least_squares

from .. import _numpy_model
from ..backends.jax.array_bundle import ZONE_PARAMETER_COUNT, check_context, save_tree
from ..backends.jax.science_prior import prior_arrays
from ..inference.quality import CAUSES, compare_photometry, describe_match
from ._bagpipes import (BIRTH_CLOUD_YEAR, CONTINUITY_EDGES_MYR, LOG_U, SOLAR_METALLICITY,
                        TESTED_VERSIONS, Bagpipes)
from ._filters import (RV_MILKY_WAY, cell_widths, dim_by_milky_way, fitzpatrick99,
                       pivot_wavelength)
from ._photometry import Photometry, read_photometry

__all__ = ["Photometry", "fitzpatrick99", "main", "prepare_bundle", "read_photometry"]

_AB_CONSTANT = 1e-29 * 2.9979e18        # erg/s/cm2/Hz per microJy, times c in A/s as in BAGPIPES
_PROBES = 32
_MIN_GRID_POINTS = 5
# Tail probability of chi-square below which the quick fit gives a warning. The 1e-4 of the full fit
# is too close: the search can end in a local minimum, and the worst of 600 good SYNTHETIC galaxies
# had 2e-4.
_FAR_FROM_DATA = 1e-8


def prepare_bundle(photometry, out, *, family="delayed", held_bands=(), resolution=300.,
                   templates=None):
    """Write the input folder of ``hostsfh fit`` for one galaxy.

    Parameters
    ----------
    photometry : str, Path or Photometry
        JSON file as described in the docs page "From photometry to a fit", or the result of
        :func:`read_photometry`.
    out : str or Path
        New or empty folder.
    family : {"delayed", "continuity4"}
        Form of the star-formation history.
    held_bands : sequence of str
        Bands that are left out of the fit; the export compares them with their prediction.
    resolution : float
        Resolution of the templates inside the filters. BAGPIPES uses 100, where the flux of a
        young galaxy in one band can be wrong by 6 %; see "Accuracy" in the docs page. File size
        and computing time grow with it.
    templates : object, optional
        Source of templates. Default: the installed BAGPIPES.

    Returns
    -------
    Path
        The folder with ``context.npz``, ``context.schema.json`` (templates, filters, prior and
        data), ``MODEL.json``, ``REFERENCE.json`` (what they mean), ``native_probes.npz`` (32
        rows computed by BAGPIPES), ``history_grid.npz`` (age cells, share of the mass in
        stars still alive) and, if ``photometry`` is a file, a copy of it.

    Warns
    -----
    UserWarning
        If a quick fit finds no model that comes near the data.
    """
    if family not in ZONE_PARAMETER_COUNT:
        raise ValueError(f"family must be 'delayed' or 'continuity4', got {family!r}")
    if not 50 <= resolution <= 5000:
        raise ValueError(f"resolution must lie between 50 and 5000, got {resolution}")
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not an empty folder; choose a new name")
    source = None
    if not isinstance(photometry, Photometry):
        source = Path(photometry)
        photometry = read_photometry(source)
    held = _held_index(photometry, held_bands)
    provider = Bagpipes() if templates is None else templates

    max_age_gyr = provider.max_age_gyr(photometry.redshift)
    if family == "continuity4" and max_age_gyr * 1e3 <= CONTINUITY_EDGES_MYR[-1]:
        raise ValueError(f"continuity4 has a bin that starts at {CONTINUITY_EDGES_MYR[-1]:g} Myr, "
                         f"but at redshift {photometry.redshift} the Universe is only "
                         f"{max_age_gyr:.2f} Gyr old. Use the family 'delayed'")
    prior, names = prior_arrays(family, max_age_gyr, zones=len(photometry.zones))
    count = ZONE_PARAMETER_COUNT[family]
    bounds = prior["physical_bounds"][:count]
    dimmed = [dim_by_milky_way(curve, photometry.ebv_mw) for curve in photometry.curves]
    light = provider.load(photometry.redshift, family, dimmed, bounds.mean(axis=1), resolution)
    filters = _filter_integrals(light, photometry, dimmed)
    context = dict(sed=_sed_arrays(light, filters, family, bounds), prior=prior,
                   likelihood=_likelihood_arrays(photometry, held))
    check_context(context)
    rng = np.random.default_rng(0)
    best, match = _quick_fit(context, family, photometry.bands, rng)
    probes = _probes(context, family, light, filters, best, rng)

    out.mkdir(parents=True, exist_ok=True)
    save_tree(out / "context.npz", context)
    np.savez(out / "native_probes.npz", **probes)
    nodes, ages = _used_templates(light, bounds, family)
    np.savez(out / "history_grid.npz", age_Gyr=light.cell_age_year / 1e9,
             age_lower_Gyr=light.cell_edge_year[:-1] / 1e9,
             age_upper_Gyr=light.cell_edge_year[1:] / 1e9,
             age_width_years=context["sed"]["age_width_year"],
             live_frac_grid=light.surviving[nodes, ages])
    model, reference = _descriptions(photometry, held, family, names, light, provider)
    model["model"]["resolution"] = resolution
    for name, value in (("MODEL.json", model), ("REFERENCE.json", reference)):
        (out / name).write_text(json.dumps(value, indent=1, default=_plain) + "\n")
    if source is not None:
        shutil.copyfile(source, out / "PHOTOMETRY.json")
    if match["tail_probability"] < _FAR_FROM_DATA:
        warnings.warn(f"a quick fit does not reach the data: {describe_match(match)}. 'hostsfh "
                      f"fit' will hardly do better. The usual causes are {CAUSES}", stacklevel=2)
    return out


def _held_index(photometry, held_bands):
    held_bands = [held_bands] if isinstance(held_bands, str) else list(held_bands)
    for name in held_bands:
        if name not in photometry.bands:
            raise ValueError(f"The held band {name!r} is not in the photometry file; it has "
                             f"{', '.join(photometry.bands)}")
    held = np.array([name in held_bands for name in photometry.bands])
    if held.all():
        raise ValueError("At least one band must stay in the fit, but all are held")
    if np.linalg.matrix_rank(photometry.zone_weights[~held]) < len(photometry.zones):
        raise ValueError("Without the held bands no fitted measurement tells the inner zone from "
                         "the outer one")
    return held


def _used_templates(light, bounds, family):
    """Slices of the metallicity nodes and template ages that the prior can reach."""
    low, high = bounds[2 if family == "delayed" else 1]
    nodes = light.metallicity
    first = max(np.searchsorted(nodes, low, side="right") - 1, 0)
    last = min(np.searchsorted(nodes, high, side="left"), len(nodes) - 1)
    oldest = np.searchsorted(light.template_edge_year, light.universe_age_year, side="left")
    return slice(first, last + 1), slice(0, oldest)


def _filter_integrals(light, photometry, dimmed):
    """Weights that turn light at each wavelength into microJy, the way BAGPIPES sums it.

    Returns a dictionary with ``matrix`` (band, wavelength), for observed erg/s/cm2/A; ``lines``
    (band, line), the same for the light of a line, or None; and ``to_flux`` (band,), the factor
    for fluxes that BAGPIPES computes with the dimmed filter curves. That factor is needed because
    BAGPIPES divides by the integral over the curve it was given, but a catalogue flux is
    normalised to the filter curve without Milky Way dust.
    """
    wave, stretch = light.wave_A, 1 + photometry.redshift
    weight = cell_widths(wave) * wave

    def sample(curve):          # on the wavelengths of the templates, then after the redshift
        on_grid = np.interp(wave, *curve.T, left=0, right=0)
        return np.interp(wave * stretch, wave, on_grid, left=0, right=0) * weight

    matrix, lines, to_flux = [], [], []
    for name, curve, dim in zip(photometry.bands, photometry.curves, dimmed):
        response, dimmed_response = sample(curve), sample(dim)
        points = np.count_nonzero(response)
        if points < _MIN_GRID_POINTS:
            raise ValueError(f"The filter of band {name!r} covers only {points} wavelengths of the "
                             "templates, too few for an accurate flux. A higher resolution "
                             "helps")
        scale = pivot_wavelength(curve)**2 / _AB_CONSTANT / response.sum()
        matrix.append(dimmed_response * scale)
        to_flux.append(scale * dimmed_response.sum() * _AB_CONSTANT / pivot_wavelength(dim)**2)
        if light.line_wave_A is not None:
            transmitted = np.interp(light.line_wave_A * stretch, *dim.T, left=0, right=0)
            lines.append(transmitted * light.line_wave_A * scale)
    return dict(matrix=np.array(matrix), lines=np.array(lines) if lines else None,
                to_flux=np.array(to_flux))


def _sed_arrays(light, filters, family, bounds):
    """The ``sed`` section of the context (see ``hostsfh.backends.jax.array_bundle``)."""
    nodes, ages = _used_templates(light, bounds, family)
    edges = light.template_edge_year[:ages.stop + 1]
    split = np.clip((BIRTH_CLOUD_YEAR - edges[:-1]) / np.diff(edges), 0, 1)[None, :, None]
    stars = light.stars[nodes, ages]
    columns = _trim(dict(
        wave=light.wave_A, young=stars * split, old=stars * (1 - split),
        gas=light.gas[nodes, ages] * split, dust=light.dust_curve, emission=light.dust_emission,
        igm=light.igm, matrix=filters["matrix"]))
    if light.line_wave_A is not None:
        columns = _move_lines(columns, light, light.line_light[nodes, ages] * split,
                              filters["lines"])
    if family == "continuity4":
        bins = np.array([*CONTINUITY_EDGES_MYR, light.universe_age_year / 1e6]) * 1e6
    else:
        bins = np.empty(0)
    wave, age = columns["wave"], light.cell_age_year
    mask = [(age > a) & (age < b) for a, b in zip(bins[:-1], bins[1:])]
    flat = {name: columns[name].reshape(-1, len(wave)) for name in ("young", "old", "gas")}
    return dict(
        schema_version=np.int32(1), family_code=np.int32(family == "continuity4"),
        parameter_bounds=bounds, age_year=age, age_width_year=np.diff(light.cell_edge_year),
        universe_age_year=light.universe_age_year,
        histogram_edge_index=np.searchsorted(age, edges).astype(np.int32), bin_edges_year=bins,
        continuity_mask=np.array(mask, bool).reshape(len(mask), len(age)).T,
        wavelength_rest_A=wave, wavelength_delta_A=np.diff(wave),
        metallicity_nodes=light.metallicity[nodes], stellar_young_flat=flat["young"],
        stellar_old_flat=flat["old"], nebular_flat=flat["gas"], ionizing=wave < 912,
        attenuation_cont=columns["dust"], dust_emission_template=columns["emission"],
        igm_transmission=columns["igm"], luminosity_flux_denominator=light.flux_denominator_cm2,
        solar_luminosity_erg_s=light.solar_luminosity_erg_s, photometry_matrix=columns["matrix"])


def _trim(columns):
    """Drop wavelengths at both ends of the grid that cannot change the photometry.

    These lie outside all filters and, in addition, have no light or no attenuation, so that they
    add nothing to the energy absorbed by dust. One such point is kept at each end, because the
    weight of a point in the energy integral depends on its neighbours.
    """
    light = np.any([np.any(columns[name] != 0, axis=(0, 1)) for name in ("young", "old", "gas")],
                   axis=0)
    needed = np.any(columns["matrix"] != 0, axis=0) | (light & (columns["dust"] != 0))
    needed = np.flatnonzero(needed)
    keep = slice(max(needed[0] - 1, 0), needed[-1] + 2)
    return {name: values[..., keep] for name, values in columns.items()}


def _move_lines(columns, light, strength, line_matrix):
    """Let the emission lines enter the filters at their own wavelengths.

    The spectrum holds each line in the nearest wavelength cell. Newer versions of BAGPIPES replace
    that contribution to the photometry by one at the exact wavelength, which matters near the
    edges of a filter; the energy absorbed by dust still comes from the spectrum. All this is
    linear in the line strength, so it can be written as extra wavelength columns behind the true
    grid: for each cell with lines, one column with minus their light, and for each line one
    column with its light. The extra columns repeat the last wavelength of the grid, which gives
    them no weight in the energy integral.
    """
    wave, width = columns["wave"], cell_widths(columns["wave"])
    cell = np.argmin(np.abs(wave[:, None] - light.line_wave_A), axis=0)
    cells = [c for c in np.unique(cell) if np.any(columns["matrix"][:, c] != 0)]
    removed = np.array([-strength[..., cell == c].sum(axis=-1) / width[c] for c in cells])
    seen = np.flatnonzero(np.any(line_matrix != 0, axis=0))
    count = len(cells) + len(seen)
    dark = np.zeros(strength.shape[:2] + (count,))
    extra = dict(
        wave=np.full(count, wave[-1]), young=dark, old=dark, emission=np.zeros(count),
        gas=np.concatenate((np.moveaxis(removed.reshape((-1,) + strength.shape[:2]), 0, -1),
                            strength[..., seen]), axis=-1),
        dust=np.concatenate((columns["dust"][cells], light.line_dust_curve[seen])),
        igm=np.concatenate((columns["igm"][cells], light.line_igm[seen])),
        matrix=np.concatenate((columns["matrix"][:, cells], line_matrix[:, seen]), axis=1))
    return {name: np.concatenate((columns[name], extra[name]), axis=-1) for name in columns}


def _likelihood_arrays(photometry, held):
    """The ``likelihood`` section of the context: the data and which zone they see."""
    fit, held = np.flatnonzero(~held).astype(np.int32), np.flatnonzero(held).astype(np.int32)
    return dict(
        schema_version=np.int32(1), photometry_weights=photometry.zone_weights, spectra=(),
        photometry=dict(
            observed=photometry.flux, covariance=photometry.covariance,
            fraction=photometry.fraction, absolute=np.zeros(len(photometry.bands)),
            fit_index=fit, fit_mask=np.ones(len(fit), bool), fit_count=np.int32(len(fit)),
            held_index=held, held_mask=np.ones(len(held), bool), held_count=np.int32(len(held))))


def _probes(context, family, light, filters, best, rng):
    """32 parameter rows with the log-likelihood of fluxes computed by BAGPIPES.

    Half of the rows lie anywhere in the prior, half close to the row ``best``. Raises ValueError
    if the arrays of the context do not give the same fluxes.
    """
    prior, weights = context["prior"], context["likelihood"]["photometry_weights"]
    cube = rng.uniform(.02, .98, (_PROBES, len(prior["kind"])))
    cube[1::2] = np.clip(best + rng.normal(size=cube[1::2].shape) * .02, .001, .999)
    theta = np.array([light.transform(row, prior) for row in cube])
    total, worst = np.empty(_PROBES), 0.
    for i, row in enumerate(theta):
        zones = row.reshape(weights.shape[1], -1)
        direct = np.array([light.photometry(zone) for zone in zones]) * filters["to_flux"]
        direct = np.sum(direct.T * weights, axis=1)
        total[i] = _numpy_model.photometry_loglike(direct, context["likelihood"]["photometry"])[0]
        arrays = _numpy_model.photometry(row, context, family)
        worst = max(worst, np.max(np.abs(arrays - direct) / np.maximum(direct, direct.max()*1e-6)))
    if not worst < 1e-8:
        raise ValueError(
            "The fluxes from the template arrays and those of BAGPIPES differ, by up to "
            f"{worst:.2g} of the flux. This version of BAGPIPES computes photometry in a way that "
            f"hostsfh does not know. Tested versions: {', '.join(TESTED_VERSIONS)}")
    return dict(cube=cube, theta=theta, total=total, max_relative_flux_difference=worst)


def _quick_fit(context, family, bands, rng, draws=200, starts=6):
    """Look for a model that describes the fitted bands.

    Random rows are scaled to the data. A least-squares search starts from the best of them, and
    from the next ones as long as the match is not good.

    Returns the unit-cube row of the best model, and how it compares with the data (see
    :func:`hostsfh.inference.quality.compare_photometry`).
    """
    prior, block = context["prior"], context["likelihood"]["photometry"]
    fit = block["fit_index"]
    data = block["observed"][fit]
    weight = 1 / (np.diag(block["covariance"])[fit] + (block["fraction"][fit] * data)**2)
    count = ZONE_PARAMETER_COUNT[family]
    mass = np.arange(len(prior["kind"])) % count == (1 if family == "delayed" else 0)
    low, high = prior["physical_bounds"][mass][0]
    rows = []
    for cube in rng.uniform(.02, .98, (draws, len(mass))):
        theta = _numpy_model.theta_from_cube(cube, prior)
        theta[mass] -= theta[mass].max() - 10.
        flux = _numpy_model.photometry(theta, context, family)[fit]
        # The best factor; a tiny one if the data are negative.
        factor = max(np.sum(weight * data * flux) / np.sum(weight * flux**2), 1e-9)
        theta[mass] = np.clip(theta[mass] + np.log10(factor), low + .1, high - .1)
        rows.append((np.sum(weight * (data - factor * flux)**2),
                     *_numpy_model.cube_from_theta(theta, prior)))

    def model(cube):
        return _numpy_model.photometry(_numpy_model.theta_from_cube(cube, prior), context, family)

    def residuals(cube):
        flux = model(cube)
        covariance = _numpy_model.photometry_covariance(flux, block)[np.ix_(fit, fit)]
        return _numpy_model.whiten(data - flux[fit], covariance)[0]

    best = None
    for _, *start in sorted(rows)[:starts]:
        cube = least_squares(residuals, np.clip(start, .002, .998), bounds=(.001, .999),
                             diff_step=1e-4, max_nfev=30).x
        result = cube, compare_photometry(model(cube), block, bands)
        if best is None or result[1]["chi_square"] < best[1]["chi_square"]:
            best = result
        if best[1]["tail_probability"] > .05:
            break
    return best


def _descriptions(photometry, held, family, names, light, provider):
    """Contents of MODEL.json and REFERENCE.json."""
    held_names = [name for name, is_held in zip(photometry.bands, held) if is_held]
    passbands = []
    for i, name in enumerate(photometry.bands):
        pivot = pivot_wavelength(photometry.curves[i])
        passbands.append(dict(
            band=name, filter_file=photometry.filter_files[i], pivot_A=pivot,
            flux_ujy=photometry.flux[i], error_ujy=photometry.error[i],
            given_as=photometry.given_as[i],
            systematic_fraction=photometry.fraction[i], zone_weights=photometry.zone_weights[i],
            milky_way_extinction_mag=photometry.ebv_mw * fitzpatrick99(pivot),
            used="held" if held[i] else "fit"))
    from .. import __version__
    model = dict(
        mode="population_joint", family=family, zones=list(photometry.zones),
        sampled_parameter_order=names, likelihood_target="photometry",
        held_observables=held_names, imf=provider.imf, sps=provider.sps,
        prepared_with=f"hostsfh {__version__}", model=dict(
            passbands=passbands, flux_unit="microJy", redshift=photometry.redshift,
            luminosity_distance_mpc=light.distance_mpc,
            cosmology="flat, H0 = 70 km/s/Mpc, Omega_m = 0.3",
            universe_age_gyr=light.universe_age_year / 1e9, ebv_mw=photometry.ebv_mw,
            milky_way_law=f"Fitzpatrick 1999, R_V = {RV_MILKY_WAY}",
            dust="Calzetti et al. 2000, same for stars of all ages; absorbed energy re-emitted",
            solar_metallicity=SOLAR_METALLICITY, nebular_log_u=LOG_U,
            birth_cloud_gyr=BIRTH_CLOUD_YEAR / 1e9,
            continuity_edges_gyr=[*(edge / 1e3 for edge in CONTINUITY_EDGES_MYR),
                                  light.universe_age_year / 1e9]
            if family == "continuity4" else None))
    reference = dict(
        host=photometry.host, scope="photometry prepared by hostsfh prepare", family=family,
        parameter_order=names, spectral_target="photometry", held_observables=held_names)
    return model, reference


def _plain(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Cannot write {type(value).__name__} to JSON")


def main(argv=None):
    """Run ``hostsfh prepare`` and return its exit status."""
    parser = argparse.ArgumentParser(
        prog="hostsfh prepare", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Make the input folder of 'hostsfh fit' from the photometry of one galaxy.\n"
                    "Needs BAGPIPES: python -m pip install bagpipes (250 MB).",
        epilog=_EXAMPLE)
    parser.add_argument("photometry", metavar="PHOTOMETRY.json", help="input file, see below")
    parser.add_argument("--out", metavar="BUNDLE", required=True, help="new folder")
    parser.add_argument("--family", choices=tuple(ZONE_PARAMETER_COUNT), default="delayed",
                        help="form of the star-formation history (default: %(default)s)")
    parser.add_argument("--held-band", metavar="NAME", action="append", default=[], nargs="+",
                        help="band(s) to leave out of the fit and predict instead")
    parser.add_argument("--resolution", type=float, default=300., metavar="R",
                        help="wavelength resolution of the templates inside the filters "
                             "(default: %(default)g; BAGPIPES itself uses 100)")
    options = parser.parse_args(argv)
    held = [name for group in options.held_band for name in group]

    def show_warning(message, category, filename, lineno, file=None, line=None):
        print(f"hostsfh prepare: warning: {message}", file=sys.stderr)

    with warnings.catch_warnings():
        warnings.showwarning = show_warning
        warnings.simplefilter("always", UserWarning)
        out = prepare_bundle(options.photometry, options.out, family=options.family,
                             held_bands=held, resolution=options.resolution)
    print(_report(out))
    return 0


_EXAMPLE = """\
PHOTOMETRY.json, for example:

  {
    "host": "my galaxy",
    "redshift": 0.05,
    "ebv_mw": 0.03,
    "systematic_fraction": 0.03,
    "bands": [
      {"band": "g", "filter_file": "filters/g.dat", "flux_ujy": 812.0, "error": 9.0},
      {"band": "r", "filter_file": "filters/r.dat", "mag_ab": 15.92, "error": 0.02}
    ]
  }

ebv_mw               Milky Way E(B-V) in mag. The fluxes must not be corrected for it;
                     if they are, give 0
systematic_fraction  optional error of templates and zero points, relative to the flux;
                     0.03 = 3 %. A band can have its own value
filter_file          two columns: wavelength (Angstrom), photon response in any unit.
                     Relative paths start at the folder of PHOTOMETRY.json
flux_ujy or mag_ab   total flux in microJy, or AB magnitude, with error in the same unit.
                     Upper limit: flux_ujy 0 with the 1-sigma error
zone                 optional aperture for a fit of two zones: "inner", and "outer" or
                     "global" (= both together)
"""


def _short(value):
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.3g}"


def _report(out):
    """Text about a finished bundle: what goes into the fit and what to run next."""
    model = json.loads((out / "MODEL.json").read_text())
    reference = json.loads((out / "REFERENCE.json").read_text())
    info, zones = model["model"], model["zones"]
    rows = [("band", "pivot (A)", "flux (uJy)", "error", "extra error", "MW dust (mag)",
             *(f"light of {zone}" for zone in zones), "used")]
    for band in info["passbands"]:
        rows.append((band["band"], f"{band['pivot_A']:.0f}", _short(band["flux_ujy"]),
                     _short(band["error_ujy"]), f"{100 * band['systematic_fraction']:.3g} %",
                     f"{band['milky_way_extinction_mag']:.3f}",
                     *(f"{100 * weight:.3g} %" for weight in band["zone_weights"]), band["used"]))
    widths = [max(len(row[k]) for row in rows) for k in range(len(rows[0]))]
    lines = [f"{reference['host']}: redshift {info['redshift']:g}, distance "
             f"{info['luminosity_distance_mpc']:.4g} Mpc, age of the Universe "
             f"{info['universe_age_gyr']:.2f} Gyr", f"{model['family']} history, "
             f"{len(model['sampled_parameter_order'])} parameters, {model['sps']}", ""]
    for row in rows:
        lines.append("  ".join([row[0].ljust(widths[0]), *(cell.rjust(width) for cell, width in
                                                           zip(row[1:], widths[1:]))]))
    for note in _notes(info):
        lines += ["", *textwrap.wrap("note: " + note, 90)]
    lines += ["", f"Written to {out}. Next, for example:",
              f"  hostsfh fit --bundle {shlex.quote(str(out))} --seed 1 --out FIT"]
    return "\n".join(lines)


def _notes(info):
    """Remarks on inputs that are allowed but are probably a mistake."""
    bands, notes = info["passbands"], []
    precise = [band["band"] for band in bands if np.hypot(
        band["error_ujy"], band["systematic_fraction"] * band["flux_ujy"])
        < .02 * band["flux_ujy"]]
    if precise:
        notes.append(f"the total error of {', '.join(precise)} is below 2 % of the flux. Templates "
                     "and zero points are not that accurate; \"systematic_fraction\": 0.03 in the "
                     "input file adds 3 %.")
    if not any(band["flux_ujy"] > 3 * band["error_ujy"] for band in bands if band["used"] == "fit"):
        notes.append("no fitted band is brighter than 3 times its error. The fit can give little "
                     "more than an upper limit of the mass; the ages will be those of the prior.")
    if all(band["given_as"] == "flux_ujy" and 10 < band["flux_ujy"] < 30
           and band["error_ujy"] < .2 for band in bands):
        notes.append("all fluxes lie between 10 and 30 microJy with errors below 0.2. Are they "
                     "magnitudes? The key for AB magnitudes is \"mag_ab\".")
    for i, one in enumerate(bands):
        for two in bands[:i]:
            if one["pivot_A"] == two["pivot_A"] and one["flux_ujy"] == two["flux_ujy"]:
                notes.append(f"{two['band']} and {one['band']} have the same filter and the same "
                             "flux. If this is one measurement, it counts twice.")
    if info["luminosity_distance_mpc"] < 50:
        notes.append(f"the distance follows from the redshift alone, "
                     f"{info['luminosity_distance_mpc']:.3g} Mpc. So near, the motion of the "
                     "galaxy matters, and the masses can be far off. Is the redshift right?")
    return notes
