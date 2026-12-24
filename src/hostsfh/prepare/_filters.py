"""Filter curves and Milky Way extinction."""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

RV_MILKY_WAY = 3.1
#: Start of the Fitzpatrick (1999) curve (A).
SHORTEST_WAVELENGTH_A = 910.
_MAX_STEP = 1e-3                     # largest relative step of a filter curve after refinement


def fitzpatrick99(wavelength_A, rv=RV_MILKY_WAY):
    """Milky Way extinction A(lambda)/E(B-V) in magnitudes, Fitzpatrick (1999, PASP 111, 63).

    Parameters
    ----------
    wavelength_A : array
        Observed vacuum wavelengths in Angstrom, at least 910.
    rv : float
        A(V)/E(B-V).

    Returns
    -------
    array
        A(lambda) for E(B-V) = 1 mag. Beyond 6 micron, where the published curve ends, the same
        spline runs smoothly to zero.
    """
    wavelength_A = np.asarray(wavelength_A, dtype=float)
    if np.any(wavelength_A < SHORTEST_WAVELENGTH_A):
        raise ValueError("The Milky Way extinction curve starts at "
                         f"{SHORTEST_WAVELENGTH_A:g} A, got {np.min(wavelength_A):g} A")
    x = 1e4 / wavelength_A                                                 # 1/micron
    c2 = -.824 + 4.717 / rv
    c1 = 2.030 - 3.007 * c2

    def ultraviolet(x):
        bump = x**2 / ((x**2 - 4.596**2)**2 + (x * .99)**2)
        far = np.maximum(x - 5.9, 0.)
        return rv + c1 + c2 * x + 3.23 * bump + .41 * (.5392 * far**2 + .05644 * far**3)

    knots = 1e4 / np.array([np.inf, 26500., 12200., 6000., 5470., 4670., 4110., 2700., 2600.])
    values = np.concatenate((
        [0., .26469 * rv / 3.1, .82925 * rv / 3.1,
         -.422809 + 1.00270 * rv + 2.13572e-4 * rv**2,
         -5.13540e-2 + 1.00216 * rv - 7.35778e-5 * rv**2,
         .700127 + 1.00184 * rv - 3.32598e-5 * rv**2,
         1.19456 + 1.01707 * rv - 5.46959e-3 * rv**2 + 7.97809e-4 * rv**3 - 4.45636e-5 * rv**4],
        ultraviolet(knots[-2:])))
    optical = CubicSpline(knots, values, bc_type="natural")
    return np.where(x >= knots[-2], ultraviolet(x), optical(np.minimum(x, knots[-1])))


def read_curve(path):
    """Read a filter file and refine it.

    Parameters
    ----------
    path : str or Path
        Text file with two columns: wavelength in Angstrom, increasing, and photon response in
        any unit. Lines that start with ``#`` are ignored.

    Returns
    -------
    array (N, 2)
        The same piecewise linear curve without zeros at the ends and with steps of at most
        0.1 %, so that wavelength integrals over it are accurate even if the file has few rows.
    """
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(f"{path} is a folder; filter_file must be the file of one filter "
                                "curve")
    if not path.is_file():
        raise FileNotFoundError(f"The filter file {path} does not exist. Relative paths start at "
                                "the folder of the photometry file")
    try:
        curve = np.loadtxt(path, usecols=(0, 1), ndmin=2)
    except (ValueError, IndexError) as error:
        raise ValueError(f"{path} must have two columns of numbers, wavelength in Angstrom and "
                         f"photon response: {error}") from error
    wave, response = curve.T
    if len(curve) < 2 or not np.all(np.isfinite(curve)):
        raise ValueError(f"{path} must have at least two rows of finite numbers")
    if np.any(np.diff(wave) <= 0):
        raise ValueError(f"The wavelengths in {path} must increase from row to row; an "
                         "instantaneous step needs two slightly different wavelengths")
    if np.any(response < 0) or not np.any(response > 0):
        raise ValueError(f"The response in {path} must not be negative, nor zero everywhere; "
                         "replace small negative values by zero")
    used = wave[response > 0]
    if used[0] < SHORTEST_WAVELENGTH_A or used[-1] > 1e8:
        raise ValueError(f"The filter in {path} is open from {used[0]:g} to {used[-1]:g}. The unit "
                         "must be Angstrom (1 nm = 10, 1 micron = 10000), and wavelengths below "
                         f"{SHORTEST_WAVELENGTH_A:g} A are not supported")
    steps = int(np.ceil(np.log(wave[-1] / wave[0]) / _MAX_STEP)) + 1
    fine = np.union1d(wave, np.geomspace(wave[0], wave[-1], steps)[1:-1])
    response = np.interp(fine, wave, response)
    inside = np.flatnonzero(response > 0)
    return np.column_stack((fine, response))[inside[0]:inside[-1] + 1]


def cell_widths(points):
    """Width of the cell around each point, as BAGPIPES defines it for sums over a grid."""
    edges = np.concatenate(([points[0] - (points[1] - points[0]) / 2],
                            (points[1:] + points[:-1]) / 2,
                            [points[-1] + (points[-1] - points[-2]) / 2]))
    return np.diff(edges)


def pivot_wavelength(curve):
    """Pivot wavelength (A) of a photon response: sqrt(int T l dl / int T/l dl)."""
    wave, response = curve.T
    weight = cell_widths(wave) * response
    return np.sqrt(np.sum(weight * wave) / np.sum(weight / wave))


def dim_by_milky_way(curve, ebv):
    """The filter curve times the Milky Way transmission for a colour excess ``ebv`` (mag)."""
    wave, response = curve.T
    if ebv == 0:
        return curve
    return np.column_stack((wave, response * 10**(-.4 * ebv * fitzpatrick99(wave))))
