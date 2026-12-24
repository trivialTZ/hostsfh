"""Age cells of a prepared host, and the integrals of the DTDs over them (NumPy only).

The star-formation rate is constant inside an age cell, so every delay statistic of a history is a
sum over its cells: rate times an integral that depends on the DTD and the cell alone. The
integrals are computed here, once; :mod:`hostsfh.inference.kernel` does the sums for all posterior
rows.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from hostsfh.events import _DelayIntegrals, cell_delay_integrals
from hostsfh.sfh import SFHPosterior

YOUNG_GYR, RECENT_GYR = .5, .3
PHYSICAL_ORDER = ("log10_formed_mass", "log10_surviving_stellar_mass",
                  "mass_weighted_age_Gyr", "recent_formed_fraction_lt0p3Gyr")
FUNCTIONAL_ORDER = ("mean_log10_delay_gyr", "young_fraction_lt0p5Gyr")
_GRID_KEYS = ("age_Gyr", "age_lower_Gyr", "age_upper_Gyr", "age_width_years", "live_frac_grid")


@dataclass(frozen=True, eq=False)
class AgeGrid:
    """Age cells of positive width, and the surviving fraction of each stellar template.

    Attributes
    ----------
    cells, empty_cells : array of int
        Positions of the cells of positive width, and of the others, in the arrays of the context.
    age_gyr, lower_gyr, upper_gyr : array (cell,)
        Central age and bounds of the cells of positive width.
    live_fraction : array (metallicity, template age)
        Mass of the stars that are still alive per formed mass, without white dwarfs, neutron
        stars and black holes.
    """
    cells: np.ndarray
    empty_cells: np.ndarray
    age_gyr: np.ndarray
    lower_gyr: np.ndarray
    upper_gyr: np.ndarray
    live_fraction: np.ndarray

    @property
    def width_gyr(self):
        return self.upper_gyr-self.lower_gyr


def load_age_grid(path, sed):
    """Read ``history_grid.npz`` and check it against the ``sed`` section of the context.

    Ages may differ by a relative 1e-12: grids computed on two machines differ in the last digit.
    """
    with np.load(path, allow_pickle=False) as source:
        missing = [key for key in _GRID_KEYS if key not in source.files]
        if missing:
            raise ValueError(f"{path} lacks the arrays {', '.join(missing)}")
        age, lower, upper, width, live = (source[key] for key in _GRID_KEYS)
    count = len(sed["age_year"])
    if any(x.shape != (count,) for x in (age, lower, upper, width)):
        raise ValueError(f"{path} must have {count} age cells, like the prepared host")
    for name, mine, theirs in (("central ages", age*1e9, sed["age_year"]),
                               ("widths of the age cells", width, sed["age_width_year"])):
        if not np.allclose(mine, theirs, rtol=1e-12, atol=0.):
            raise ValueError(f"{path} does not belong to this host: the {name} differ")
    shape = (len(sed["metallicity_nodes"]), len(sed["histogram_edge_index"])-1)
    if live.shape != shape or not np.isfinite(live).all() or np.any(live < 0):
        raise ValueError(f"live_frac_grid in {path} must hold {shape} nonnegative numbers "
                         f"(metallicity, template age); got shape {live.shape}")
    cells = np.flatnonzero(width > 0)
    if not np.allclose((upper-lower)[cells]*1e9, width[cells], rtol=1e-10, atol=1e-3):
        raise ValueError(f"age_width_years in {path} is not the difference of the age bounds")
    # SFHPosterior checks the order of the cells and removes overlaps of rounding size.
    checked = _empty_history(lower[cells], upper[cells])
    return AgeGrid(cells, np.flatnonzero(~(width > 0)), age[cells], checked.age_lower_gyr,
                   checked.age_upper_gyr, live)


def _empty_history(lower_gyr, upper_gyr):
    return SFHPosterior(np.zeros((1, 1, len(lower_gyr))), lower_gyr, upper_gyr, [0.])


class DelayResponse:
    """A quantity that depends on the delay, to be averaged over the supernovae of a host.

    Made from the JSON file of ``hostsfh export --response``, with ``name``, ``kind``, optional
    ``reference`` and ``unit`` (free text), and

    ``"kind": "logistic"``
        ``young_value``, ``old_value``, ``transition_gyr`` and ``steepness``:
        old + (young - old) / (1 + (t / transition)**steepness);
    ``"kind": "tabulated"``
        ``delay_gyr`` and ``value``, two lists; linear in log(delay) between the entries and
        constant outside them.

    The numbers are used as given; their uncertainty is not propagated.
    """
    _KEYS = {"logistic": ("young_value", "old_value", "transition_gyr", "steepness"),
             "tabulated": ("delay_gyr", "value")}

    def __init__(self, definition):
        kind = definition.get("kind")
        if kind not in self._KEYS:
            raise ValueError(f"response: kind must be 'logistic' or 'tabulated', got {kind!r}")
        needed = ("name", "kind", *self._KEYS[kind])
        missing = [key for key in needed if key not in definition]
        unknown = sorted(set(definition)-{*needed, "reference", "unit"})
        if missing or unknown:
            raise ValueError(f"response: a {kind} response has the keys {', '.join(needed)}; "
                             + (f"missing: {', '.join(missing)}" if missing
                                else f"unknown: {', '.join(unknown)}"))
        self.name = definition["name"]
        if not isinstance(self.name, str) or not self.name or self.name in FUNCTIONAL_ORDER:
            raise ValueError(f"response: name must be a new nonempty text, got {self.name!r}")
        values = [np.asarray(definition[key], float) for key in self._KEYS[kind]]
        if not all(np.isfinite(x).all() for x in values):
            raise ValueError("response: all numbers must be finite")
        self.definition, self.kind, self._values = dict(definition), kind, values
        self.breakpoints_gyr, self.scale = (), np.inf  # scale: in ln(delay), of the function.
        if kind == "logistic":
            if any(x.ndim for x in values) or values[2] <= 0 or not 0 < values[3] <= 1000:
                raise ValueError("response: a logistic response needs four numbers, "
                                 "transition_gyr > 0 and steepness between 0 and 1000")
            self.scale = 1./values[3]
        else:
            t, y = values
            if t.ndim != 1 or len(t) < 2 or y.shape != t.shape or t[0] <= 0 or np.any(
                    np.diff(t) <= 0):
                raise ValueError("response: delay_gyr must be two or more positive increasing "
                                 "numbers, with one value for each")
            self.breakpoints_gyr = tuple(t)

    @classmethod
    def from_file(cls, path):
        definition = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(definition, dict):
            raise ValueError(f"{path} must hold one JSON object")
        return cls(definition)

    def __call__(self, delay_gyr):
        if self.kind == "tabulated":
            t, y = self._values
            return np.interp(np.log(delay_gyr), np.log(t), y)
        young, old, transition, steepness = self._values
        # tanh does not overflow, whatever the steepness.
        share = .5-.5*np.tanh(.5*steepness*np.log(delay_gyr/transition))
        return old+(young-old)*share


def functional_order(response=None):
    """Names of the functions of delay that are averaged, in array order."""
    return FUNCTIONAL_ORDER+((response.name,) if response is not None else ())


def delay_moments(dtd, grid, response=None):
    """Integrals over delay behind the statistics of a history, for one DTD.

    Parameters
    ----------
    dtd : object
        Any DTD, see :class:`hostsfh.dtds.DelayTimeDistribution`.
    grid : AgeGrid
    response : DelayResponse, optional

    Returns
    -------
    array (cell, 2 + K + K*K)
        Integrals of the DTD over each cell, multiplied by 1, by the delay t in Gyr, by each of the
        K functions named by :func:`functional_order`, and by the product of each pair of them.

    Notes
    -----
    Ten-point Gauss-Legendre rule in ln(t). The delay axis is cut at the edges of the cells, at
    0.5 Gyr and where the DTD or the response has a kink; the pieces are at most 0.05 dex long, and
    short compared with a steep response. The relative error is below 1e-13 for all DTDs of
    :mod:`hostsfh.dtds`.
    """
    functions = [np.log10, lambda t: np.where(t < YOUNG_GYR, 1., 0.)]
    kinks, step = (YOUNG_GYR, *dtd.breakpoints_gyr), .05*np.log(10.)
    if response is not None:
        functions.append(response)
        kinks, step = (*kinks, *response.breakpoints_gyr), min(step, response.scale)
    count = len(functions)
    result = np.zeros((len(grid.lower_gyr), 2+count+count**2))

    cuts = np.concatenate((grid.lower_gyr, grid.upper_gyr, kinks))
    cuts = np.log(np.unique(cuts[(cuts >= dtd.min_delay_gyr) & (cuts <= grid.upper_gyr[-1])]))
    if len(cuts) < 2:
        return result  # The DTD starts after the last cell.
    parts = np.ceil(np.diff(cuts)/step).astype(int)
    length = np.repeat(np.diff(cuts)/parts, parts)
    number = np.arange(len(length))-np.repeat(np.cumsum(parts)-parts, parts)
    middle = np.repeat(cuts[:-1], parts)+(number+.5)*length
    cell = np.searchsorted(grid.lower_gyr, np.exp(middle), side="right")-1
    inside = (cell >= 0) & (np.exp(middle) < grid.upper_gyr[cell])  # There can be gaps.
    middle, length, cell = middle[inside], length[inside], cell[inside]

    node, weight = np.polynomial.legendre.leggauss(10)
    delay = np.exp(middle[:, None]+.5*length[:, None]*node)
    measure = .5*length[:, None]*weight*delay*dtd.rate(delay)
    values = [function(delay) for function in functions]
    columns = [np.ones(delay.shape), delay, *values, *(a*b for a in values for b in values)]
    np.add.at(result, cell, np.einsum("pn,kpn->pk", measure, np.array(columns)))
    return result


def delay_arrays(dtds, grid, delay_edges_gyr, response=None):
    """All DTD integrals that an export needs, for D DTDs.

    Returns
    -------
    dict
        ``inside`` (cell, D, bin) and ``outside`` (cell, D), integrals over each cell inside a
        delay bin and outside all bins; ``moments`` (cell, D, 2+K+K*K), see :func:`delay_moments`;
        ``pieces``, the cumulative delay distribution of each DTD as power laws in pieces: a
        dictionary of arrays (D, piece), filled up with pieces without events.
    """
    history = _empty_history(grid.lower_gyr, grid.upper_gyr)
    inside, outside, moments, pieces = [], [], [], []
    for dtd in dtds:
        bins, below, above = cell_delay_integrals(dtd, grid.lower_gyr, grid.upper_gyr,
                                                  delay_edges_gyr)
        inside.append(bins)
        outside.append(below+above)
        moments.append(delay_moments(dtd, grid, response))
        pieces.append(_DelayIntegrals(dtd, history, YOUNG_GYR))
    longest = max(1, *(len(piece.cell) for piece in pieces))
    padded = dict(cell=np.zeros((len(dtds), longest), np.int32),
                  lower=np.ones((len(dtds), longest)),
                  **{name: np.zeros((len(dtds), longest)) for name in ("length", "slope",
                                                                       "weight")})
    for name, array in padded.items():
        for row, piece in zip(array, pieces):
            row[:len(piece.cell)] = getattr(piece, name)
    return dict(inside=np.stack(inside, axis=1), outside=np.stack(outside, axis=1),
                moments=np.stack(moments, axis=1), pieces=padded)
