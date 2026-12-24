"""Prior of the galaxy model: unit cube -> physical parameters.

Every parameter has its own bounded prior: uniform, log-uniform, or a truncated Student t with
two degrees of freedom (the "continuity" prior of Leja et al. 2019 on log10 ratios of
star-formation rates in adjacent age bins).
"""
import numpy as np

from .array_bundle import ZONE_PARAMETER_COUNT

UNIFORM, LOG_UNIFORM, STUDENT_T = 0, 1, 2

# Ages and tau in Gyr, massformed in log10 Msun, metallicity in solar units, Av in magnitudes.
# dsfr1 is log10 of SFR(second-oldest bin) / SFR(oldest bin); dsfr3 belongs to the youngest bin.
DELAYED_ORDER = ("delayed:age", "delayed:massformed", "delayed:metallicity",
                 "delayed:tau", "dust:Av")
CONTINUITY_ORDER = ("continuity:massformed", "continuity:metallicity", "dust:Av",
                    "continuity:dsfr1", "continuity:dsfr2", "continuity:dsfr3")
KINEMATIC_ORDER = ("shared_stellar_velocity_kms", "shared_stellar_sigma_kms")


def prior_arrays(family, max_age_gyr, *, zones=1, kinematics=False):
    """Default prior of a context.

    Parameters
    ----------
    family : {"delayed", "continuity4"}
        Delayed exponential (SFR ~ t exp(-t/tau)) or constant SFR in four age bins.
    max_age_gyr : float
        Age of the Universe at the redshift of the galaxy; upper limit of ``delayed:age``.
    zones : {1, 2}
        Number of stellar populations, each with its own set of parameters.
    kinematics : bool
        Add one velocity (km/s) and one velocity dispersion (km/s), shared by the zones.
        Needed if and only if there is a spectrum.

    Returns
    -------
    arrays : dict of ndarray
        The ``prior`` section of a context.
    names : list of str
        Parameter names in sampling order; two zones carry the prefixes ``I:`` and ``O:``.
    """
    from scipy.stats import t
    if family == "delayed":
        names, zone = DELAYED_ORDER, [(.1, float(max_age_gyr), UNIFORM), (6., 13., UNIFORM),
                                      (.05, 2.5, LOG_UNIFORM), (.1, 15., LOG_UNIFORM),
                                      (0., 3., UNIFORM)]
    elif family == "continuity4":
        names, zone = CONTINUITY_ORDER, ([(6., 13., UNIFORM), (.05, 2.5, LOG_UNIFORM),
                                          (0., 3., UNIFORM)]+[(-3., 3., STUDENT_T)]*3)
    else:
        raise ValueError(f"family must be 'delayed' or 'continuity4', got {family!r}")
    if zones not in (1, 2):
        raise ValueError(f"zones must be 1 or 2, got {zones}")
    if not .1 < max_age_gyr <= 13.8:
        raise ValueError(f"max_age_gyr must lie between 0.1 and 13.8, got {max_age_gyr}")
    names = list(names) if zones == 1 else [p+n for p in ("I:", "O:") for n in names]
    rows = zone*zones
    if kinematics:
        names += KINEMATIC_ORDER
        rows = rows+[(-500., 500., UNIFORM), (0., 400., UNIFORM)]
    bounds = np.array([row[:2] for row in rows])
    kind = np.array([row[2] for row in rows], dtype=np.float64)
    interpolation = bounds.copy()
    interpolation[kind == LOG_UNIFORM] = np.log10(bounds[kind == LOG_UNIFORM])
    # Rows of another kind keep harmless constants, so that no unused branch divides by zero.
    loc_scale, cdf = np.tile([0., 1.], (len(rows), 1)), np.tile([.25, .75], (len(rows), 1))
    loc_scale[kind == STUDENT_T] = (0., .3)
    cdf[kind == STUDENT_T] = t.cdf([-3., 3.], 2., loc=0., scale=.3)
    return dict(interpolation_bounds=interpolation, physical_bounds=bounds, kind=kind,
                student_loc_scale=loc_scale, student_cdf_bounds=cdf), names


def transform(cube, arrays, family):
    """Map unit-cube rows to physical parameters.

    Parameters
    ----------
    cube : array, shape (D,) or (N, D)
        Coordinates in [0, 1]. A row outside this range, or not finite, returns NaN.
    arrays : dict
        ``context["prior"]``.
    family : {"delayed", "continuity4"}

    Returns
    -------
    array of the shape of ``cube``
        Parameters in the units given at the top of this module. Rounding cannot put a
        parameter outside its bounds.
    """
    import jax.numpy as jnp
    from . import require_x64
    require_x64()
    if family not in ZONE_PARAMETER_COUNT:
        raise ValueError(f"family must be 'delayed' or 'continuity4', got {family!r}")
    n, dim = ZONE_PARAMETER_COUNT[family], arrays["kind"].shape[0]
    if dim not in (n, n+2, 2*n, 2*n+2):
        raise ValueError(f"A {family} prior cannot have {dim} parameters")
    u = jnp.asarray(cube, dtype=jnp.float64)
    single = u.ndim == 1
    u = jnp.atleast_2d(u)
    if u.ndim != 2 or u.shape[1] != dim:
        raise ValueError(f"Expected cube rows with {dim} coordinates, got shape "
                         f"{jnp.shape(cube)}")
    a = {key: jnp.asarray(value, dtype=jnp.float64) for key, value in arrays.items()}
    valid = jnp.all(jnp.isfinite(u) & (u >= 0.) & (u <= 1.), axis=1)
    u = jnp.where(valid[:, None], u, .5)
    low, high = a["interpolation_bounds"].T
    linear = low+u*(high-low)
    # Every branch is evaluated for every column, so keep 10**500 out of the unused ones.
    logarithmic = 10.**jnp.where(a["kind"] == LOG_UNIFORM, linear, 0.)
    cdf_low, cdf_high = a["student_cdf_bounds"].T
    p = cdf_low+u*(cdf_high-cdf_low)
    loc, scale = a["student_loc_scale"].T
    student = loc+scale*(2.*p-1.)/jnp.sqrt(2.*p*(1.-p))  # inverse CDF for two degrees of freedom
    theta = jnp.where(a["kind"] == LOG_UNIFORM, logarithmic, linear)
    theta = jnp.where(a["kind"] == STUDENT_T, student, theta)
    theta = jnp.clip(theta, *a["physical_bounds"].T)
    theta = jnp.where(valid[:, None], theta, jnp.nan)
    return theta[0] if single else theta
