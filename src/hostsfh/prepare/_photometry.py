"""Read and check the photometry file of ``hostsfh prepare``."""
from dataclasses import dataclass
import difflib
import json
from pathlib import Path

import numpy as np

from ._filters import read_curve

AB_ZERO_POINT_UJY = 23.9                       # AB magnitude of 1 microJy
_KEYS = {"host": "name of the galaxy", "redshift": "redshift of the galaxy",
         "ebv_mw": "Milky Way E(B-V) in mag; 0 if the fluxes are already corrected",
         "bands": "list of measurements"}
_OPTIONAL = ("systematic_fraction", "error_correlation", "note")
_BAND_OPTIONAL = ("zone", "zone_weights", "systematic_fraction", "note")
#: Share of the light of the inner and of the outer zone that an aperture measures.
_APERTURES = {"inner": (1., 0.), "outer": (0., 1.), "global": (1., 1.)}


@dataclass(frozen=True, eq=False)
class Photometry:
    """Checked photometry of one galaxy. F bands, Z zones (1 or 2)."""

    host: str
    redshift: float
    ebv_mw: float
    bands: tuple            #: names (F,)
    curves: tuple           #: photon response of each band: array (N, 2), A and any unit
    filter_files: tuple     #: as written in the file (F,)
    flux: np.ndarray        #: microJy (F,)
    covariance: np.ndarray  #: microJy2 (F, F)
    fraction: np.ndarray    #: extra error relative to the model flux (F,)
    zones: tuple            #: ("global",) or ("inner", "outer")
    zone_weights: np.ndarray  #: share of each zone's light in each measurement (F, Z)
    given_as: tuple         #: "flux_ujy" or "mag_ab", the key in the file (F,)

    @property
    def error(self):
        """Measurement errors in microJy (F,)."""
        return np.sqrt(np.diag(self.covariance))


def read_photometry(path):
    """Read a photometry file; the docs page "From photometry to a fit" explains its keys.

    Returns
    -------
    Photometry

    Raises
    ------
    ValueError
        Names the entry that is wrong, its value and what is expected.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as error:                           # not JSON, or not text at all
        raise ValueError(f"{path} is not a JSON file: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold one JSON object with the keys {', '.join(_KEYS)}")
    try:
        return _photometry(data, path.parent)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _photometry(data, folder):
    _check_keys(data, tuple(_KEYS), _OPTIONAL)
    if not isinstance(data["host"], str) or not data["host"].strip():
        raise ValueError(f"host must be a name in quotes, got {data['host']!r}")
    redshift = _number(data, "redshift", 0., 10., open_low=True)
    ebv = _number(data, "ebv_mw", 0., 10.)
    common_fraction = _number(data, "systematic_fraction", 0., 1., default=0.)
    entries = data["bands"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("bands must be a list with one object per measurement")

    names, files, curves, flux, error, fraction, weights = [], [], [], [], [], [], []
    for number, entry in enumerate(entries, 1):
        name = entry.get("band") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError(f"entry {number} of bands must be an object with a name \"band\"")
        if name in names:
            raise ValueError(f"the band name {name!r} is used twice; two measurements in one "
                             "filter need two names, e.g. 'g_inner' and 'g_global'")
        try:
            values = _band(entry, folder, common_fraction)
        except ValueError as problem:
            raise ValueError(f"band {name!r}: {problem}") from problem
        names.append(name)
        for column, value in zip((files, curves, flux, error, fraction, weights), values):
            column.append(value)

    zones, weights = _zones(weights)
    covariance = np.diag(np.square(error))
    for first, second, value in _correlations(data.get("error_correlation", []), names):
        covariance[first, second] = covariance[second, first] = value * error[first] * error[second]
    if np.min(np.linalg.eigvalsh(covariance / np.outer(error, error))) <= 1e-10:
        raise ValueError("error_correlation describes errors that cannot exist: the correlation "
                         "matrix is not positive definite")
    return Photometry(data["host"].strip(), redshift, ebv, tuple(names), tuple(curves),
                      tuple(files), np.array(flux), covariance, np.array(fraction), zones, weights,
                      tuple("mag_ab" if "mag_ab" in entry else "flux_ujy" for entry in entries))


def _band(entry, folder, common_fraction):
    _check_keys(entry, ("band", "filter_file", "error"),
                ("flux_ujy", "mag_ab") + _BAND_OPTIONAL)
    if ("flux_ujy" in entry) == ("mag_ab" in entry):
        raise ValueError("give either flux_ujy (microJy) or mag_ab (AB magnitude)")
    error = _number(entry, "error", 0., np.inf, open_low=True)
    if "flux_ujy" in entry:
        flux = _number(entry, "flux_ujy", -np.inf, np.inf)
    else:
        magnitude = _number(entry, "mag_ab", -5., 40.)
        flux = 10**(-.4 * (magnitude - AB_ZERO_POINT_UJY))
        error = error * flux * np.log(10.) / 2.5
    if not isinstance(entry["filter_file"], str):
        raise ValueError(f"filter_file must be a path in quotes, got {entry['filter_file']!r}")
    curve = read_curve(Path(folder) / entry["filter_file"])
    zone, weights = entry.get("zone"), entry.get("zone_weights")
    if weights is not None:
        if (zone is not None or not isinstance(weights, list) or len(weights) != 2
                or not all(type(w) in (int, float) and 0 <= w <= 1 for w in weights)
                or sum(weights) == 0):
            raise ValueError("zone_weights replaces zone and holds two numbers from 0 to 1: the "
                             "shares of the inner and of the outer light in this measurement, "
                             f"got {json.dumps(weights)}"
                             + (f" and zone {zone!r}" if zone is not None else ""))
        aperture = tuple(float(w) for w in weights)
    else:
        aperture = "global" if zone is None else zone
        if aperture not in _APERTURES:
            raise ValueError(f"zone must be 'global', 'inner' or 'outer', got {aperture!r}")
    return (entry["filter_file"], curve, flux, error,
            _number(entry, "systematic_fraction", 0., 1., default=common_fraction), aperture)


def _zones(apertures):
    """Zone names and the matrix of zone weights (band, zone)."""
    if all(aperture == "global" for aperture in apertures):
        return ("global",), np.ones((len(apertures), 1))
    weights = np.array([_APERTURES.get(a, a) if isinstance(a, str) else a for a in apertures])
    if np.linalg.matrix_rank(weights) < 2:
        raise ValueError("two zones need measurements that see different shares of the inner and "
                         "the outer light, e.g. zone 'inner' in some bands and 'global' or "
                         "'outer' in others. For a single aperture leave out zone")
    return ("inner", "outer"), weights


def _correlations(entries, names):
    if not isinstance(entries, list):
        raise ValueError("error_correlation must be a list of [band, band, coefficient]")
    seen = set()
    for entry in entries:
        if (not isinstance(entry, list) or len(entry) != 3 or entry[0] == entry[1]
                or entry[0] not in names or entry[1] not in names
                or type(entry[2]) not in (int, float) or not -1 < entry[2] < 1):
            raise ValueError("error_correlation needs entries like [\"g_inner\", \"g_global\", "
                             "0.3]: two different bands of this file and a number between -1 and "
                             f"1; got {json.dumps(entry)}")
        pair = frozenset(entry[:2])
        if pair in seen:
            raise ValueError(f"error_correlation lists {entry[0]} and {entry[1]} twice")
        seen.add(pair)
        yield names.index(entry[0]), names.index(entry[1]), float(entry[2])


def _check_keys(entry, required, optional):
    known = required + optional
    for key in entry:
        if key not in known:
            close = difflib.get_close_matches(key, known, 1)
            raise ValueError(f"unknown key {key!r}" + (f", did you mean {close[0]!r}?" if close
                                                       else f"; known are {', '.join(known)}"))
    for key in required:
        if key not in entry:
            raise ValueError(f"the key {key!r} is missing"
                             + (f" ({_KEYS[key]})" if key in _KEYS else ""))


def _number(entry, key, low, high, *, default=None, open_low=False):
    """A finite number between ``low`` and ``high``; units are the caller's."""
    value = entry.get(key, default)
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    if not low <= value <= high or open_low and value == low:
        limits = f"above {low:g}" if open_low else f"at least {low:g}"
        if np.isfinite(high):
            limits += f" and at most {high:g}"
        raise ValueError(f"{key} must be {limits}, got {value!r}")
    return float(value)
