"""Delay-time distributions (DTDs) of Type Ia supernovae.

A DTD is the supernova rate of a population that formed in one burst, per unit
*formed* stellar mass, as a function of the time since the burst (the delay).
Delays are in Gyr everywhere.

Use :class:`PowerLawDTD` for ``t**-power`` above an onset, :func:`preset` for a
published fit, and :class:`TabulatedDTD` for every other shape: broken power
laws, exponentials, binned DTDs, or a DTD multiplied by the detection
efficiency of a survey. Any other object with the attributes listed in
:class:`DelayTimeDistribution` works as well.
"""
from dataclasses import dataclass
import inspect
from typing import Protocol, runtime_checkable

import numpy as np

MAX_DELAY_GYR = 20.


@runtime_checkable
class DelayTimeDistribution(Protocol):
    """What :func:`hostsfh.convolve` needs from a DTD object.

    Attributes
    ----------
    name : str
        Label used in tables; may be empty.
    min_delay_gyr : float
        Onset. The rate is zero at shorter delays. Must be positive.
    rate_at_1gyr : float or None
        Absolute amplitude in SN / yr / formed Msun: the supernova rate of one
        formed Msun is ``rate_at_1gyr * rate(t)``. None when only the shape is known.
    imf : str
        Initial mass function behind the formed masses of the amplitude.
    reference : str
        Where the numbers come from.
    breakpoints_gyr : tuple of float
        Delays where the rate jumps or has a kink, the onset and the end included.
        The value of ``rate`` exactly at such a delay does not matter.

    An object may also have ``segments()`` (see :meth:`PowerLawDTD.segments`).
    Without it, the summary numbers use a table of ``rate`` with 300 power-law
    pieces per decade, accurate to about 1e-5.
    """
    name: str
    min_delay_gyr: float
    rate_at_1gyr: float | None
    imf: str
    reference: str
    breakpoints_gyr: tuple[float, ...]

    def rate(self, t_gyr): ...

    def integral(self, lower_gyr, upper_gyr): ...

    def to_dict(self): ...


def dtd_integral(lower, upper, power):
    """Integral of ``t**-power`` from ``lower`` to ``upper``, elementwise.

    Empty intervals (``upper <= lower``) give zero. The form is stable for
    powers arbitrarily close to 1. Limits of a nonempty interval must be positive.
    """
    lo, hi = np.broadcast_arrays(np.asarray(lower, float), np.asarray(upper, float))
    out = np.zeros(lo.shape)
    good = hi > lo
    if np.any(lo[good] <= 0):
        raise ValueError("The integral of t**-power needs a positive lower limit")
    ratio = np.log1p((hi[good] - lo[good]) / lo[good])
    exponent = 1. - float(power)
    if exponent == 0:
        out[good] = ratio
    else:
        out[good] = np.exp(exponent * np.log(lo[good])) * np.expm1(exponent * ratio) / exponent
    return out


def _metadata(name, rate_at_1gyr, imf, reference):
    """Plain Python types, so that every DTD can be written to JSON."""
    if rate_at_1gyr is not None:
        rate_at_1gyr = float(rate_at_1gyr)
        # One formed Msun makes of order 1e-3 supernovae in 1e10 yr.
        if not 0 < rate_at_1gyr < 1e-9:
            raise ValueError("rate_at_1gyr is in SN per year per formed Msun, typically "
                             f"1e-13 to 1e-12; got {rate_at_1gyr:g}")
    return str(name), rate_at_1gyr, str(imf), str(reference)


def _check_falling(name, power):
    """Refuse the sign of a published slope, which would give a rising rate without notice."""
    if power < 0:
        raise ValueError(f"{name} is {power:g}, a rate that rises with the delay. A published "
                         f"slope of {power:g} is written {name}={-power:g}. For a rate that "
                         "does rise use TabulatedDTD, in JSON \"kind\": \"tabulated\"")


def _filled(**values):
    """Drop metadata that was not given."""
    return {key: value for key, value in values.items() if value not in (None, "")}


@dataclass(frozen=True)
class PowerLawDTD:
    """DTD proportional to ``t**-power`` for delays above ``min_delay_gyr``.

    Parameters
    ----------
    power : float
        Positive for a falling DTD: a published slope of -1.07 is ``power=1.07``.
        Zero is a flat DTD; negative values are refused.
    min_delay_gyr : float
        Onset in Gyr; the rate is zero below it.
    name : str
        Label used in tables and files.
    rate_at_1gyr : float, optional
        Amplitude in SN / yr / formed Msun at a delay of 1 Gyr. For an onset
        above 1 Gyr it is the extrapolated value of the power law.
    imf, reference : str
        Mass convention of the amplitude, and the source of the numbers.
    """
    power: float
    min_delay_gyr: float
    name: str = ""
    rate_at_1gyr: float | None = None
    imf: str = ""
    reference: str = ""

    def __post_init__(self):
        power, onset = float(self.power), float(self.min_delay_gyr)
        if not np.isfinite(power):
            raise ValueError(f"The DTD power must be finite, got {power}")
        _check_falling("power", power)
        if not 0 < onset < MAX_DELAY_GYR:
            raise ValueError(f"min_delay_gyr must be positive and below {MAX_DELAY_GYR:g}; "
                             f"got {onset:g}. The unit is Gyr (40 Myr = 0.04).")
        metadata = _metadata(self.name, self.rate_at_1gyr, self.imf, self.reference)
        for key, value in zip(("power", "min_delay_gyr", "name", "rate_at_1gyr", "imf",
                               "reference"), (power, onset, *metadata)):
            object.__setattr__(self, key, value)

    @property
    def label(self):
        """``name``, or the two numbers when no name was given."""
        return self.name or f"t^{0. - self.power:g} from {self.min_delay_gyr:g} Gyr"

    @property
    def breakpoints_gyr(self):
        return (self.min_delay_gyr,)

    def rate(self, t_gyr):
        """Rate relative to the power law at 1 Gyr; zero below the onset."""
        t = np.asarray(t_gyr, float)
        out = np.zeros(t.shape)
        on = t >= self.min_delay_gyr
        out[on] = np.exp(-self.power * np.log(t[on]))
        return out

    def integral(self, lower_gyr, upper_gyr):
        """Exact integral of :meth:`rate`, in Gyr; zero for empty intervals."""
        return dtd_integral(np.maximum(lower_gyr, self.min_delay_gyr), upper_gyr, self.power)

    def segments(self):
        """Power-law pieces ``(edges, power, rate at the lower edge)``.

        With M pieces the arrays have M+1, M and M elements. In piece k the rate
        is ``rate[k] * (t / edges[k])**-power[k]``.
        """
        onset = self.min_delay_gyr
        return np.array([onset, np.inf]), np.array([self.power]), self.rate([onset])

    def to_dict(self):
        """JSON form, read back by :func:`dtd_from_dict`."""
        return dict(kind="power_law", power=self.power, min_delay_gyr=self.min_delay_gyr,
                    **_filled(name=self.name, rate_at_1gyr=self.rate_at_1gyr,
                              imf=self.imf, reference=self.reference))


class TabulatedDTD:
    """DTD given at nodes, a power law between neighbouring nodes.

    Parameters
    ----------
    delay_gyr : array (node,)
        Delays in increasing order. The rate is zero outside the first and last
        node. Write the same delay twice to make a step.
    rate : array (node,)
        Relative rate at the nodes, nonnegative. Between two nodes it is either
        positive at both ends or zero at both ends; make a drop to zero a step.
    name, rate_at_1gyr, imf, reference
        As in :class:`PowerLawDTD`. ``rate_at_1gyr`` multiplies the table, so it
        is accepted only when the table is in units of its own value at 1 Gyr.

    Integrals are exact for this piecewise form, for any age cells and delay
    bins. A smooth function sampled at 200 logarithmic nodes between 0.04 and
    14 Gyr is typically reproduced to a few parts in 1e4 or better.

    Examples
    --------
    A power law seen by a survey that finds 40 per cent of the supernovae with
    delays above 1 Gyr and all others::

        t = [0.04, 1., 1., 14.]
        TabulatedDTD(t, [0.04**-1.07, 1., 0.4, 0.4 * 14.**-1.07], name="DTD x efficiency")

    The same with any efficiency function, without steps::

        TabulatedDTD.from_function(lambda t: t**-1.07 * efficiency(t),
                                   np.geomspace(0.04, 14., 200))
    """

    def __init__(self, delay_gyr, rate, name="", rate_at_1gyr=None, imf="", reference=""):
        t = np.array(delay_gyr, float)
        r = np.array(rate, float)
        if t.ndim != 1 or len(t) < 2 or r.shape != t.shape:
            raise ValueError("A tabulated DTD needs two or more delays and one rate for each; "
                             f"got shapes {t.shape} and {r.shape}")
        if not np.isfinite(t).all() or t[0] <= 0 or np.any(np.diff(t) < 0) or t[-1] <= t[0]:
            raise ValueError("Tabulated delays must be positive, finite and in increasing order")
        if t[0] >= MAX_DELAY_GYR:
            raise ValueError(f"Tabulated delays start at {t[0]:g}; the unit is Gyr (40 Myr = 0.04)")
        if not np.isfinite(r).all() or np.any(r < 0):
            raise ValueError("Tabulated DTD rates must be finite and nonnegative")
        wide = np.diff(t) > 0
        bad = np.flatnonzero(wide & ((r[:-1] > 0) != (r[1:] > 0)))
        if len(bad):
            k = bad[0]
            raise ValueError(f"The rate goes from {r[k]:g} at {t[k]:g} Gyr to {r[k+1]:g} at "
                             f"{t[k+1]:g} Gyr. A power law cannot reach zero: repeat a delay to "
                             "make a step, or use a small positive rate.")
        if not np.any(wide & (r[:-1] > 0)):
            raise ValueError("The tabulated DTD is zero everywhere")
        # Zero-width pieces (steps) carry nothing and are dropped here.
        start, stop = np.flatnonzero(wide), np.flatnonzero(wide) + 1
        self._edges = np.append(t[start], t[-1])
        self._rate = r[start]
        live = self._rate > 0
        self._power = np.zeros(len(start))
        self._power[live] = (-np.log(r[stop][live] / r[start][live])
                             / np.log(t[stop][live] / t[start][live]))
        pieces = _piece(self._edges[:-1], self._edges[1:], self._power, self._rate)
        # Summed from the long-delay end, where a falling DTD is small.
        self._tail = np.append(np.cumsum(pieces[::-1])[::-1], 0.)
        self.delay_gyr, self.rate_nodes = t, r
        for array in (t, r, self._edges, self._rate, self._power, self._tail):
            array.setflags(write=False)
        self.min_delay_gyr = float(t[0])
        self.breakpoints_gyr = tuple(float(x) for x in self._edges)
        self.name, self.rate_at_1gyr, self.imf, self.reference = _metadata(
            name, rate_at_1gyr, imf, reference)
        if self.rate_at_1gyr is not None and abs(self.rate(1.) - 1.) > 1e-3:
            raise ValueError("rate_at_1gyr needs a table in units of its value at 1 Gyr, but the "
                             f"table is {float(self.rate(1.)):g} there. Divide the rates by the "
                             "value at 1 Gyr and give that value as rate_at_1gyr.")

    @property
    def label(self):
        return self.name or f"table from {self.min_delay_gyr:g} to {self.breakpoints_gyr[-1]:g} Gyr"

    def __repr__(self):
        return f"TabulatedDTD({self.label!r}, {len(self.delay_gyr)} nodes)"

    def __eq__(self, other):
        return isinstance(other, TabulatedDTD) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash((self.name, self.delay_gyr.tobytes(), self.rate_nodes.tobytes()))

    def rate(self, t_gyr):
        """Relative rate at the given delays; at a step, the value after it."""
        t = np.asarray(t_gyr, float)
        inside = (t >= self._edges[0]) & (t <= self._edges[-1])
        k = np.clip(np.searchsorted(self._edges, t, side="right") - 1, 0, len(self._power) - 1)
        out = np.zeros(t.shape)
        k = k[inside]
        out[inside] = self._rate[k] * np.exp(-self._power[k] * np.log(t[inside] / self._edges[k]))
        return out

    def integral(self, lower_gyr, upper_gyr):
        """Exact integral of :meth:`rate`, in Gyr; zero for empty intervals."""
        lo, hi = np.broadcast_arrays(np.asarray(lower_gyr, float), np.asarray(upper_gyr, float))
        lo = np.clip(lo, self._edges[0], self._edges[-1])
        hi = np.clip(hi, self._edges[0], self._edges[-1])
        out = np.zeros(lo.shape)
        good = hi > lo
        lo, hi = lo[good], hi[good]
        last = len(self._power) - 1
        first_piece = np.clip(np.searchsorted(self._edges, lo, side="right") - 1, 0, last)
        last_piece = np.clip(np.searchsorted(self._edges, hi, side="left") - 1, 0, last)
        split = last_piece > first_piece
        value = self._partial(first_piece, lo, np.where(split, self._edges[first_piece + 1], hi))
        value += np.where(split, self._tail[first_piece + 1] - self._tail[last_piece]
                          + self._partial(last_piece, self._edges[last_piece], hi), 0.)
        out[good] = value
        return out

    def _partial(self, k, lower, upper):
        rate = self._rate[k] * np.exp(-self._power[k] * np.log(lower / self._edges[k]))
        return _piece(lower, upper, self._power[k], rate)

    def segments(self):
        """Power-law pieces; see :meth:`PowerLawDTD.segments`."""
        return self._edges, self._power, self._rate

    def to_dict(self):
        """JSON form, read back by :func:`dtd_from_dict`."""
        return dict(kind="tabulated", delay_gyr=self.delay_gyr.tolist(),
                    rate=self.rate_nodes.tolist(),
                    **_filled(name=self.name, rate_at_1gyr=self.rate_at_1gyr,
                              imf=self.imf, reference=self.reference))

    @classmethod
    def from_function(cls, function, delay_gyr, **metadata):
        """Sample ``function(delay in Gyr)`` at ``delay_gyr`` and join the samples.

        Put a node on every kink of the function. A function with a jump must be
        tabulated by hand, with the delay of the jump written twice.
        """
        t = np.asarray(delay_gyr, float)
        return cls(t, np.broadcast_to(np.asarray(function(t), float), t.shape), **metadata)

    @classmethod
    def broken_power_law(cls, early_power, late_power, break_gyr, min_delay_gyr,
                         max_delay_gyr=MAX_DELAY_GYR, **metadata):
        """Two power laws that meet at ``break_gyr`` (e.g. Heringer et al. 2019, eq. 1).

        In units of the value at 1 Gyr. As in :class:`PowerLawDTD`, a falling part
        has a positive power. ``early_power`` may be negative, for a rate that rises
        up to the break; ``late_power`` may not.
        """
        _check_falling("late_power", float(late_power))
        t = np.array([min_delay_gyr, break_gyr, max_delay_gyr], float)
        if not 0 < t[0] < t[1] < t[2]:
            raise ValueError("A broken power law needs 0 < min_delay_gyr < break_gyr < "
                             f"max_delay_gyr; got {t.tolist()}")
        power = np.array([early_power, early_power, late_power], float)
        at_1gyr = t[1]**(late_power if t[1] < 1 else early_power)
        return cls(t, (t / t[1])**-power / at_1gyr, **metadata)

    @classmethod
    def plateau(cls, plateau_end_gyr, power, min_delay_gyr, max_delay_gyr=MAX_DELAY_GYR,
                **metadata):
        """Constant up to ``plateau_end_gyr``, then ``t**-power`` (Dubay et al. 2024)."""
        _check_falling("power", float(power))
        return cls.broken_power_law(0., power, plateau_end_gyr, min_delay_gyr, max_delay_gyr,
                                    **metadata)

    @classmethod
    def exponential(cls, timescale_gyr, min_delay_gyr, max_delay_gyr=MAX_DELAY_GYR, **metadata):
        """``exp(-t / timescale_gyr)`` in units of its value at 1 Gyr.

        Tabulated at 300 nodes; the table follows the function to 3e-5 for a
        timescale of 3 Gyr, and in proportion to 1/timescale otherwise.
        """
        tau = float(timescale_gyr)
        if not tau > 0 or not 0 < min_delay_gyr < max_delay_gyr:
            raise ValueError("An exponential DTD needs a positive timescale and "
                             "0 < min_delay_gyr < max_delay_gyr")
        # Past 100 timescales nothing is left, and the function would underflow.
        end = min(max_delay_gyr, min_delay_gyr + 100. * tau)
        # Equal steps in sqrt(t) make the interpolation error the same everywhere.
        t = np.linspace(np.sqrt(min_delay_gyr), np.sqrt(end), 300)**2
        t[0], t[-1] = min_delay_gyr, end
        return cls(t, np.exp((1. - t) / tau), **metadata)

    @classmethod
    def binned(cls, delay_edges_gyr, rate, **metadata):
        """Constant rate in each delay bin (e.g. Maoz, Mannucci & Brandt 2012).

        The first edge is the onset. A published first bin that starts at zero
        delay needs a positive onset here, and a rate that you rescale if the
        number of supernovae in that bin has to stay the same.
        """
        edges, rate = np.asarray(delay_edges_gyr, float), np.asarray(rate, float)
        if edges.ndim != 1 or rate.shape != (len(edges) - 1,):
            raise ValueError("A binned DTD needs one rate per bin (one fewer than the edges)")
        return cls(np.repeat(edges, 2)[1:-1], np.repeat(rate, 2), **metadata)


def _growth(y):
    """(exp(y) - 1) / y, equal to 1 at y = 0."""
    y = np.asarray(y, float)
    return np.divide(np.expm1(y), y, out=np.ones(y.shape), where=y != 0)


def _piece(lower, upper, power, rate_at_lower):
    """Integral of ``rate_at_lower * (t / lower)**-power`` over [lower, upper]."""
    length = np.log1p((upper - lower) / lower)
    return rate_at_lower * lower * length * _growth((1. - power) * length)


_CONSTRUCTORS = {
    "power_law": PowerLawDTD,
    "tabulated": TabulatedDTD,
    "broken_power_law": TabulatedDTD.broken_power_law,
    "plateau": TabulatedDTD.plateau,
    "exponential": TabulatedDTD.exponential,
    "binned": TabulatedDTD.binned,
}


def dtd_from_dict(value):
    """Build a DTD from its JSON form.

    ``{"power": 1.07, "min_delay_gyr": 0.04}`` is a power law,
    ``{"preset": "maoz-graur-2017"}`` a published fit. Otherwise ``kind`` is
    "power_law", "tabulated", "broken_power_law", "plateau", "exponential" or
    "binned", and the other keys are the arguments of that constructor.
    """
    if not isinstance(value, dict):
        raise ValueError(f"A DTD must be a JSON object, got {value!r}")
    options = dict(value)
    kind = options.pop("kind", "preset" if "preset" in options else "power_law")
    if kind == "preset":
        name = options.pop("preset", None)
        if name is None or options:
            raise ValueError(f"A preset DTD has the single key 'preset'; got {value!r}")
        return preset(name)
    if kind not in _CONSTRUCTORS:
        raise ValueError(f"Unknown DTD kind {kind!r}; use one of "
                         f"{', '.join(('preset', *_CONSTRUCTORS))}")
    build = _CONSTRUCTORS[kind]
    parameters = {name: p for name, p in inspect.signature(build).parameters.items()
                  if p.kind is not p.VAR_KEYWORD}
    known = [*parameters, *(key for key in ("name", "rate_at_1gyr", "imf", "reference")
                            if key not in parameters)]
    unknown = [key for key in options if key not in known]
    missing = [key for key, p in parameters.items() if p.default is p.empty and key not in options]
    if unknown or missing:
        raise ValueError(f"DTD of kind {kind!r}: unknown keys {unknown}, missing keys {missing}; "
                         f"the keys are {known}")
    try:
        return build(**options)
    except TypeError as error:
        raise ValueError(f"DTD of kind {kind!r} has a value of the wrong type: {error}") from error


# Every number below was read in the paper named in the same entry, or the note
# says where it comes from. Amplitudes are per formed Msun. Errors are (minus, plus)
# as printed; the papers give the slope, -power, so there the two sides are swapped.
_PRESETS = {
    "maoz-graur-2017": dict(
        power=1.07, power_err=(0.09, 0.08), min_delay_gyr=0.04, rate_at_1gyr=0.21e-12,
        rate_at_1gyr_err=(0.02e-12, 0.02e-12), sn_per_msun=1.3e-3, sn_per_msun_err=(0.1e-3, 0.1e-3),
        imf="Kroupa 2001", environment="field, from volumetric rates at z < 2.3",
        reference="Maoz & Graur 2017, ApJ 848, 25", doi="10.3847/1538-4357/aa8b6e",
        note="Onset fixed. Rate at 1 Gyr as quoted by Freundlich & Maoz 2021 "
             "(doi:10.1093/mnras/stab493)."),
    "maoz-graur-2017-field": dict(
        power=1.13, power_err=(0.06, 0.06), min_delay_gyr=0.04, rate_at_1gyr=0.257e-12,
        rate_at_1gyr_err=(0.048e-12, 0.048e-12), sn_per_msun=1.6e-3,
        sn_per_msun_err=(0.3e-3, 0.3e-3), imf="Kroupa 2001",
        environment="field, mean of several methods",
        reference="Maoz & Graur 2017, ApJ 848, 25", doi="10.3847/1538-4357/aa8b6e",
        note="The paper prints the number of supernovae per formed Msun; the rate at 1 Gyr is "
             "computed from it here, for delays of 0.04 to 13.7 Gyr and the central slope."),
    "wiseman-2021": dict(
        power=1.13, power_err=(0.04, 0.06), min_delay_gyr=0.04, rate_at_1gyr=2.11e-13,
        rate_at_1gyr_err=(0.12e-13, 0.05e-13), sn_per_msun=0.9e-3,
        sn_per_msun_err=(0.7e-3, 4.0e-3), imf="Chabrier 2003",
        environment="field, rate per galaxy at 0.2 < z < 0.6",
        reference="Wiseman et al. 2021, MNRAS 506, 3330", doi="10.1093/mnras/stab1943",
        note="Onset fixed. rate_per_year uses the rate at 1 Gyr. Integrated over 0.04 to 13.7 Gyr "
             "it gives 1.3e-3 supernovae per formed Msun; the paper prints 0.9e-3, with an error "
             "that includes this value."),
    "heringer-2019": dict(
        power=1.34, power_err=(0.19, 0.17), min_delay_gyr=0.1, rate_at_1gyr=10**-12.15,
        rate_at_1gyr_err=(10**-12.15 - 10**-12.28, 10**-12.05 - 10**-12.15), sn_per_msun=4e-3,
        sn_per_msun_err=(1e-3, 2e-3), imf="Kroupa 2001",
        environment="field, rate against galaxy colour",
        reference="Heringer et al. 2019, ApJ 882, 52", doi="10.3847/1538-4357/ab32dd",
        note="Onset fixed at 0.1 Gyr, not fitted. For an onset of 0.04 Gyr the paper finds "
             "a power of 1.25 and log10(rate at 1 Gyr) = -12.24."),
    "freundlich-maoz-2021": dict(
        power=1.09, power_err=(0.15, 0.12), min_delay_gyr=0.04, rate_at_1gyr=0.41e-12,
        rate_at_1gyr_err=(0.10e-12, 0.12e-12), sn_per_msun=3.1e-3,
        sn_per_msun_err=(1.0e-3, 1.1e-3), imf="Kroupa 2001", environment="galaxy clusters",
        reference="Freundlich & Maoz 2021, MNRAS 502, 5882", doi="10.1093/mnras/stab493",
        note="Onset fixed. rate_per_year uses the rate at 1 Gyr. Integrated over 0.04 to 13.7 Gyr "
             "it gives 2.5e-3 supernovae per formed Msun; the paper prints 3.1e-3, with an error "
             "that includes this value."),
    "chen-2021": dict(
        power=1.41, power_err=(0.32, 0.33), min_delay_gyr=0.12, min_delay_gyr_err=(0.083, 0.142),
        imf="Kroupa 2002", environment="hosts with spatially resolved histories",
        reference="Chen, Hu & Wang 2021, ApJ 922, 15", doi="10.3847/1538-4357/ac178d",
        note="Onset fitted. Shape only."),
    "castrillo-2021": dict(
        power=1.1, power_err=(0.3, 0.3), min_delay_gyr=0.05, min_delay_gyr_err=(0.035, 0.1),
        imf="Salpeter 1955", environment="nearby hosts with spatially resolved histories",
        reference="Castrillo et al. 2021, MNRAS 501, 3122", doi="10.1093/mnras/staa3876",
        note="Onset fitted. Shape only. The errors are 50 per cent intervals."),
}


def presets():
    """Published power-law DTDs: name -> dictionary of numbers and their source.

    Keys: ``power``, ``min_delay_gyr``, ``rate_at_1gyr`` (SN / yr / formed Msun),
    ``sn_per_msun`` (supernovae per formed Msun within a Hubble time, as printed),
    their ``*_err`` pairs (minus, plus) as printed, ``imf``, ``environment``,
    ``reference``, ``doi`` and ``note``. A key that the paper does not give is absent.
    """
    return {name: dict(entry) for name, entry in _PRESETS.items()}


def preset(name):
    """The published DTD ``name`` (see :func:`presets`) as a :class:`PowerLawDTD`."""
    if name not in _PRESETS:
        raise ValueError(f"Unknown DTD preset {name!r}; the presets are {', '.join(_PRESETS)}")
    entry = _PRESETS[name]
    return PowerLawDTD(entry["power"], entry["min_delay_gyr"], name=name,
                       rate_at_1gyr=entry.get("rate_at_1gyr"), imf=entry["imf"],
                       reference=f"{entry['reference']}, doi:{entry['doi']}")
