"""Star-formation histories from other codes, as :class:`~hostsfh.SFHPosterior`.

==========================  ====================================================
:func:`from_bagpipes`       posterior object of BAGPIPES
:func:`from_prospector`     age bins and bin masses of Prospector
:func:`from_binned_sfr`     any star-formation rate that is constant in age bins
:func:`from_sfr_at_times`   any rate given at cosmic times, e.g. Dense Basis
==========================  ====================================================

None of those codes has to be installed: the functions read attributes and
arrays only. They were checked against BAGPIPES 1.5.1, Prospector 1.4.1 and
Dense Basis 0.1.9. Every function conserves the formed mass of every draw.

The masses are *formed* masses, as :class:`~hostsfh.SFHPosterior` needs.
"Stellar mass" in the tables of these codes usually means the smaller surviving
mass. The result has one zone, because these codes fit one spatial region; use
``from_binned_sfr`` or ``SFHPosterior`` for zones that were fitted together.
"""
import numpy as np

from .sfh import SFHPosterior

# Values of ``imf_type`` in FSPS, the stellar-population code behind Prospector.
FSPS_IMF = {0: "Salpeter 1955", 1: "Chabrier 2003", 2: "Kroupa 2001"}
AGE_UNITS = ("Gyr", "Myr", "yr", "log10 yr")


def from_bagpipes(posterior, *, zone="global", host_id=None, imf="Kroupa 2001"):
    """History from a BAGPIPES posterior.

    Parameters
    ----------
    posterior : bagpipes posterior object
        ``fit.posterior`` after ``fit.fit()``, or the ``fit`` object itself. Read
        are ``samples["sfh"]`` (draw, age cell) in Msun / yr, and ``sfh.age_lhs``
        and ``sfh.age_widths`` in yr.
    zone : str
        Name of the fitted region.
    host_id : str, optional
        Default: the ``ID`` of the fitted galaxy.
    imf : str
        IMF of the stellar models. BAGPIPES does not store it, so it is **not** read
        from the posterior. The default is right for the grids that come with
        BAGPIPES (Carnall et al. 2018); give the name if you installed others.

    Notes
    -----
    BAGPIPES overwrites the last edge of its age grid with the age of the
    Universe today, which is below the edge before it. The last cell then has a
    negative width and never holds stars; it is left out here.

    BAGPIPES draws its samples with equal weights. With a fixed redshift the age
    of the Universe at that redshift is stored as ``max_age_gyr``.
    """
    fitted = getattr(posterior, "posterior", posterior)
    samples, grid = getattr(fitted, "samples", None), getattr(fitted, "sfh", None)
    if (not isinstance(samples, dict) or "sfh" not in samples
            or not hasattr(grid, "age_lhs") or not hasattr(grid, "age_widths")):
        raise ValueError("Not a BAGPIPES posterior: it needs samples['sfh'], sfh.age_lhs and "
                         "sfh.age_widths. Pass fit.posterior after fit.fit().")
    sfr = np.asarray(samples["sfh"], float)
    edges, width = np.asarray(grid.age_lhs, float), np.asarray(grid.age_widths, float)
    if sfr.ndim != 2 or sfr.shape[1:] != width.shape or edges.shape != (len(width) + 1,):
        raise ValueError(f"samples['sfh'] has shape {sfr.shape}, but the age grid has "
                         f"{len(width)} cells and {len(edges)} edges")
    if not np.allclose(np.diff(edges), width, rtol=1e-9):
        raise ValueError("sfh.age_widths are not the differences of sfh.age_lhs")
    keep = width > 0
    if np.any(sfr[:, ~keep] != 0):
        raise ValueError("The history has stars in an age cell of negative width")
    max_age = None
    if "redshift" not in samples and hasattr(grid, "age_of_universe"):
        max_age = float(grid.age_of_universe) * 1e-9
    if host_id is None:
        host_id = getattr(getattr(fitted, "galaxy", None), "ID", "")
    return SFHPosterior((sfr * width)[:, None, keep], edges[:-1][keep] * 1e-9,
                        edges[1:][keep] * 1e-9, np.zeros(len(sfr)), (zone,), host_id, imf,
                        max_age)


def from_prospector(agebins, masses, *, weights=None, zone="global", host_id="", imf="",
                    max_age_gyr=None):
    """History from Prospector age bins and bin masses.

    Parameters
    ----------
    agebins : array (bin, 2) or (draw, bin, 2)
        ``model.params["agebins"]``: lower and upper bound of each bin in
        log10(age / yr). Give one set per draw when the bins depend on the
        sampled parameters (a fitted redshift, or the "flex" and "psb" models).
    masses : array (draw, bin)
        Formed mass in each bin in Msun, linear. For the continuity model that is
        ``logsfr_ratios_to_masses(logmass, logsfr_ratios, agebins)`` of
        ``prospect.models.transforms``, for each row of the chain. If the fit used
        ``mass_units = "mstar"``, its masses are surviving masses; divide by the
        surviving fraction first.
    weights : array (draw,), optional
        ``results["weights"]`` of a nested-sampling run (linear weights). Leave
        out for MCMC chains, whose samples have equal weights.
    zone, host_id : str
    imf : str or int
        Name of the IMF, or the ``imf_type`` of the fit: 0 Salpeter 1955,
        1 Chabrier 2003, 2 Kroupa 2001 (the default of Prospector). Empty means
        unknown.
    max_age_gyr : float, optional
        Age of the Universe at the redshift of the host; mass formed earlier is
        refused.

    Notes
    -----
    Bins that differ between draws are put on one common grid with 200 cells per
    decade of age. The mass of each draw is conserved; a jump of the rate is
    smeared over at most one of these cells.
    """
    bins, mass = np.asarray(agebins, float), np.asarray(masses, float)
    if bins.ndim not in (2, 3) or bins.shape[-1] != 2:
        raise ValueError(f"agebins must have shape (bin, 2) or (draw, bin, 2), got {bins.shape}")
    if mass.ndim != 2 or mass.shape[1] != bins.shape[-2]:
        raise ValueError(f"masses must have shape (draw, bin) with {bins.shape[-2]} bins, got "
                         f"{mass.shape}")
    if bins.ndim == 3 and len(bins) != len(mass):
        raise ValueError(f"agebins has {len(bins)} draws and masses has {len(mass)}")
    if not np.isfinite(bins).all() or not 6 < bins.max() < 11:
        raise ValueError("agebins must be log10(age / yr), so the oldest bound is near 10; got "
                         f"{bins.max():g}")
    age = 10**bins * 1e-9
    if age.ndim == 3 and np.ptp(age, axis=0).max() == 0:
        age = age[0]
    if age.ndim == 3:
        lower, upper, mass = _common_age_cells(age, mass)
    else:
        lower, upper = age.T
    if not isinstance(imf, str):
        if imf not in FSPS_IMF:
            raise ValueError(f"imf must be a name or an FSPS imf_type of {list(FSPS_IMF)}, "
                             f"got {imf!r}")
        imf = FSPS_IMF[imf]
    return SFHPosterior(mass[:, None], lower, upper, _log_weight(weights, len(mass)), (zone,),
                        host_id, imf, max_age_gyr)


def from_binned_sfr(sfr_msun_per_year, age_edges, *, age_unit, weights=None, zones=("global",),
                    host_id="", imf="", max_age_gyr=None):
    """History from a star-formation rate that is constant inside age bins.

    Parameters
    ----------
    sfr_msun_per_year : array (cell,), (draw, cell) or (draw, zone, cell)
        Linear rate in Msun / yr; a single history may be one-dimensional.
    age_edges : array (cell + 1,)
        Edges of the age bins, youngest first. Ages are counted back from the
        epoch at which the galaxy is observed, not from today.
    age_unit : {"Gyr", "Myr", "yr", "log10 yr"}
        Unit of ``age_edges``. There is no default, because a wrong unit is the
        most common mistake.
    weights : array (draw,), optional
        Linear posterior weights; equal if left out.
    zones, host_id, imf, max_age_gyr
        As in :class:`~hostsfh.SFHPosterior`.
    """
    sfr, edges = np.asarray(sfr_msun_per_year, float), np.asarray(age_edges, float)
    if age_unit not in AGE_UNITS:
        raise ValueError(f"age_unit must be one of {', '.join(AGE_UNITS)}; got {age_unit!r}")
    if sfr.ndim == 1:
        sfr = sfr[None]
    if sfr.ndim == 2:
        sfr = sfr[:, None]
    if edges.ndim != 1 or sfr.ndim != 3 or sfr.shape[2] != len(edges) - 1:
        raise ValueError("The rate needs one value for each age bin, one fewer than the edges; "
                         f"got shape {np.shape(sfr_msun_per_year)} for {edges.size} edges")
    if age_unit == "log10 yr":
        edges = 10**edges * 1e-9
    else:
        edges = edges * {"Gyr": 1., "Myr": 1e-3, "yr": 1e-9}[age_unit]
    return SFHPosterior.from_sfr(sfr, age_lower_gyr=edges[:-1], age_upper_gyr=edges[1:],
                                 log_weight=_log_weight(weights, len(sfr)), zones=zones,
                                 host_id=host_id, imf=imf, max_age_gyr=max_age_gyr)


def from_sfr_at_times(sfr_msun_per_year, time_gyr, *, observed_at_gyr=None, weights=None,
                      zone="global", host_id="", imf=""):
    """History from star-formation rates at given cosmic times.

    Parameters
    ----------
    sfr_msun_per_year : array (time,) or (draw, time)
        Linear rate in Msun / yr at each time; straight lines in between.
    time_gyr : array (time,)
        Time since the Big Bang in Gyr, increasing. Not lookback time.
    observed_at_gyr : float, optional
        Age of the Universe when the galaxy is observed. Default: the last time.
    weights : array (draw,), optional
        Linear posterior weights; equal if left out.
    zone, host_id, imf : str

    Notes
    -----
    Each interval between two times becomes one age cell with the exact mass
    under the straight line, but with a constant rate. Use steps that are short
    against the onset of the DTD (40 Myr) where star formation is recent.

    Dense Basis: ``sfh, time = dense_basis.tuple_to_sfh(sfh_tuple, redshift)``
    gives a rate and its times for one draw. The tuples in an atlas belong to spectra
    that were scaled to a common brightness. To get Msun, use ``sfh * fit.norm_fac``
    with the ``SedFit`` object of your galaxy; otherwise masses and supernova rates
    are wrong by that factor. The stellar models use the Chabrier IMF.
    """
    sfr, time = np.atleast_2d(np.asarray(sfr_msun_per_year, float)), np.asarray(time_gyr, float)
    if time.ndim != 1 or len(time) < 2 or sfr.ndim != 2 or sfr.shape[1] != len(time):
        raise ValueError(f"The rate must have shape (draw, time); got {sfr.shape} for times of "
                         f"shape {time.shape}")
    if not np.isfinite(time).all() or time[0] < 0 or np.any(np.diff(time) <= 0):
        raise ValueError("time_gyr must be increasing times since the Big Bang; reverse the "
                         "arrays or convert if yours are lookback times")
    end = float(time[-1] if observed_at_gyr is None else observed_at_gyr)
    if end < time[-1]:
        raise ValueError(f"The history runs to {time[-1]:g} Gyr, after the galaxy was observed at "
                         f"{end:g} Gyr")
    if not np.isfinite(sfr).all() or np.any(sfr < 0):
        raise ValueError("Star-formation rates must be finite and nonnegative")
    mass = .5 * (sfr[:, 1:] + sfr[:, :-1]) * np.diff(time) * 1e9
    age = end - time[::-1]
    return SFHPosterior(mass[:, None, ::-1], age[:-1], age[1:], _log_weight(weights, len(sfr)),
                        (zone,), host_id, imf, end)


def _log_weight(weights, draws):
    if weights is None:
        return np.zeros(draws)
    weights = np.asarray(weights, float)
    if (weights.shape != (draws,) or not np.isfinite(weights).all() or np.any(weights < 0)
            or not weights.any()):
        raise ValueError(f"weights must be {draws} linear, finite and nonnegative numbers with a "
                         "positive sum (not log weights)")
    with np.errstate(divide="ignore"):
        return np.log(weights)


def _common_age_cells(age, mass):
    """Put draws with their own contiguous bins (draw, bin, 2) in Gyr on common cells."""
    if (np.any(age[:, :, 1] <= age[:, :, 0])
            or not np.allclose(age[:, 1:, 0], age[:, :-1, 1], rtol=1e-9, atol=0)):
        raise ValueError("The age bins of each draw must follow each other without gaps, "
                         "youngest first")
    # No draw has an edge below ``first``, except its lower limit.
    first, last, start = age[:, 0, 1].min(), age[:, -1, 1].max(), age[:, 0, 0].min()
    count = int(np.ceil(200 * np.log10(last / first))) + 1
    edges = np.append(start, np.geomspace(first, last, count))
    edges[-1] = last  # Rounding must not cut off the oldest stars.
    out = np.empty((len(mass), count))
    for row, bounds, formed in zip(out, age, mass):
        knots = np.append(bounds[0, 0], bounds[:, 1])
        # Differences of an increasing function; below zero only through rounding.
        row[:] = np.maximum(np.diff(np.interp(edges, knots, np.append(0., np.cumsum(formed)))), 0.)
    return edges[:-1], edges[1:], out
