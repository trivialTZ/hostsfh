"""Delay distributions of supernovae from star-formation histories and DTDs.

The rate of supernovae with delay ``t`` in a galaxy is the star-formation rate
at age ``t`` times the DTD at ``t``. It is integrated exactly over age cells and
delay bins; the star-formation rate is constant inside a cell.
"""
from dataclasses import dataclass
import re
import warnings

import numpy as np
from scipy.special import logsumexp

from .dtds import (DelayTimeDistribution, PowerLawDTD, TabulatedDTD, _piece,
                   dtd_integral)  # noqa: F401 (dtd_integral is imported from here elsewhere)
from .posterior import weighted_quantiles
from .sfh import MAX_AGE_GYR, SFHPosterior

CONDITIONINGS = ("host", "event")


def cell_delay_integrals(dtd, age_lower_gyr, age_upper_gyr, delay_edges_gyr):
    """Integrals of a DTD over age cells and delay bins.

    Parameters
    ----------
    dtd : object
        Any DTD, see :class:`hostsfh.dtds.DelayTimeDistribution`.
    age_lower_gyr, age_upper_gyr : array (cell,)
    delay_edges_gyr : array (bin + 1,)

    Returns
    -------
    inside : array (cell, bin)
        Integral over the part of the cell inside the bin.
    below, above : array (cell,)
        Integrals over the parts of the cell before the first and after the last edge.

    Multiplied by a star-formation rate in Msun / Gyr these are relative event
    rates; with ``rate_at_1gyr`` of the DTD they are supernovae per year.
    """
    edges = _delay_edges(delay_edges_gyr)
    lo, hi = np.asarray(age_lower_gyr, float), np.asarray(age_upper_gyr, float)
    inside = dtd.integral(np.maximum(lo[:, None], edges[:-1]), np.minimum(hi[:, None], edges[1:]))
    below = dtd.integral(lo, np.minimum(hi, edges[0]))
    above = dtd.integral(np.maximum(lo, edges[-1]), hi)
    if not all(np.isfinite(x).all() and np.all(x >= 0) for x in (inside, below, above)):
        raise ValueError(f"DTD {dtd_label(dtd)!r} has integrals that are negative or not finite")
    return inside, below, above


def bins_sharing_one_age_cell(inside):
    """Groups of delay bins that take all their events from the same age cell.

    ``inside`` is the first result of :func:`cell_delay_integrals`. Within such a
    group the split between the bins is the assumed DTD times a constant
    star-formation rate; it carries no information about the galaxy.
    """
    used = inside > 1e-9 * inside.sum(axis=0)  # Ignore slivers of rounding size.
    cell_of_bin = np.where(used.sum(axis=0) == 1, used.argmax(axis=0), -1)
    groups = [np.flatnonzero(cell_of_bin == cell).tolist()
              for cell in np.unique(cell_of_bin[cell_of_bin >= 0])]
    return [group for group in groups if len(group) > 1]


def few_draws_message(ess, ess_unweighted, draws):
    """Text of a warning if averages rest on few posterior draws, else None.

    ``ess`` holds the effective number of draws of each average, ``ess_unweighted``
    is the number before weighting by the event rate, ``draws`` how many there are.

    Few means below 100. Someone who gives 100 draws or fewer has chosen to do so,
    and hears of it only if less than half of them count. A loss of more than
    two thirds through the event rate is always reported: a few heavy draws then decide the
    average, and still heavier ones may be missing.
    """
    ess = np.min(ess, initial=np.inf, where=np.isfinite(ess)) * (1. + 1e-9)  # Rounding.
    if ess >= max(100 if draws > 100 else draws / 2, 0.3 * ess_unweighted):
        return None
    cause = " after weighting by the event rate" if ess < ess_unweighted / 2 else ""
    return (f"the effective number of posterior draws is only {draw_count(ess)} of {draws}{cause}, "
            "so the medians and their errors are rough; use a longer fit or more draws")


def draw_count(value):
    """Effective number of draws as text: whole, with one decimal below 10."""
    return f"{value:.0f}" if value >= 9.95 else f"{value:.1f}"


def dtd_label(dtd):
    """Text that names a DTD in tables and messages."""
    return getattr(dtd, "label", "") or dtd.name or type(dtd).__name__


def history_kernels(mass, lower, upper, width_years, edges, powers, floors):
    """Array version of :func:`convolve` for power-law DTDs.

    ``mass`` is (history, cell) in Msun, ``lower`` and ``upper`` in Gyr,
    ``width_years`` their difference in years. Returns the bin probabilities
    (history, DTD, bin), the relative event rate inside the grid and the
    fraction of events outside it, both (history, DTD).
    """
    mass, lo, hi, width = (np.asarray(x, float) for x in (mass, lower, upper, width_years))
    powers, floors = np.asarray(powers, float), np.asarray(floors, float)
    if mass.ndim != 2 or any(x.shape != (mass.shape[1],) for x in (lo, hi, width)):
        raise ValueError("Formed mass must be (history, cell), with one age range per cell")
    if not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError("Formed mass must be finite and nonnegative")
    if (not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo < 0)
            or np.any(hi <= lo) or np.any(lo[1:] < hi[:-1] - 1e-12)):
        raise ValueError("Age cells must have positive width, in increasing order without overlap")
    if not np.allclose((hi - lo) * 1e9, width, rtol=1e-10, atol=1e-3):
        raise ValueError("width_years does not agree with the age bounds in Gyr")
    if powers.ndim != 1 or not len(powers) or floors.shape != powers.shape:
        raise ValueError("One delay floor is needed for each DTD power")
    dtds = [PowerLawDTD(p, f) for p, f in zip(powers, floors)]
    q, rate, _, fraction = _event_arrays(mass / (hi - lo), lo, hi, edges, dtds)
    return q, rate, fraction


def _event_arrays(sfr, lower, upper, edges, dtds):
    """Q, rate inside, rate outside and fraction outside for SFRs (history, cell)."""
    n, bins = len(sfr), len(edges) - 1
    q = np.full((n, len(dtds), bins), np.nan)
    rate, outside = np.zeros((n, len(dtds))), np.zeros((n, len(dtds)))
    for d, dtd in enumerate(dtds):
        inside, below, above = cell_delay_integrals(dtd, lower, upper, edges)
        raw = sfr @ inside
        rate[:, d], outside[:, d] = raw.sum(axis=1), sfr @ (below + above)
        some = rate[:, d] > 0
        if some.all():
            q[:, d] = raw / rate[:, d, None]
        else:
            q[some, d] = raw[some] / rate[some, d, None]
    total = rate + outside
    fraction = np.divide(outside, total, out=np.full(total.shape, np.nan), where=total > 0)
    return q, rate, outside, fraction


@dataclass(frozen=True, eq=False)
class EventKernels:
    """Delay distributions of every posterior draw; the result of :func:`convolve`.

    Attributes
    ----------
    probability : array (draw, zone, DTD, bin)
        Probability of each delay bin, given an event inside the grid. NaN where
        a draw has no events there.
    relative_event_weight : array (draw, zone, DTD)
        Event rate inside the grid, in units of ``rate_at_1gyr`` of the DTD times
        1 Msun. Comparable between draws and zones, not between DTDs.
    outside_grid_fraction : array (draw, zone, DTD)
        Fraction of the events with delays outside the grid. NaN without any event.
    delay_edges_gyr : array (bin + 1,)
    log_weight : array (draw,)
        Normalized log posterior weights.
    zones, dtds, host_id
        Labels of the axes, and of the host.
    outside_event_weight : array (draw, zone, DTD)
        Event rate outside the grid, in the unit of ``relative_event_weight``.
    sfh : SFHPosterior
        The history the kernels were made from. Summary numbers are computed
        from it, exactly and for all delays, not from the binned probabilities.

    Notes
    -----
    Averages over the posterior need a choice, ``conditioning``:

    ``"event"``
        Draws are weighted by posterior weight times event rate: E[R Q] / E[R].
        This is the answer for a galaxy that is in the sample *because* a
        supernova was seen in it, with a star-formation history fitted under an
        ordinary galaxy prior. Each zone is averaged for a supernova in that zone.
    ``"host"``
        Draws are weighted by posterior weight alone: E[Q]. For galaxies that were
        chosen without regard to supernovae, or when the posterior already
        contains the supernova rate.

    For a sample of supernovae, average the "event" results of the hosts with the
    same weight for every supernova; weighting them by the rates again would count
    the rates twice. If a survey misses supernovae depending on their delay,
    multiply the DTD by the efficiency (see :class:`hostsfh.dtds.TabulatedDTD`).
    """
    probability: np.ndarray
    relative_event_weight: np.ndarray
    outside_grid_fraction: np.ndarray
    delay_edges_gyr: np.ndarray
    log_weight: np.ndarray
    zones: tuple[str, ...]
    dtds: tuple[DelayTimeDistribution, ...]
    host_id: str
    outside_event_weight: np.ndarray | None = None
    sfh: SFHPosterior | None = None

    def mean(self, *, conditioning, on_undefined="raise"):
        """Posterior mean of the bin probabilities, array (zone, DTD, bin).

        ``conditioning`` is "event" or "host", see the class notes. The result is
        conditional on a delay inside the grid, also in the weights of "event";
        check :meth:`outside_fraction`.

        A zone and DTD without events inside the grid have no mean: under "host"
        when any draw of positive weight has none, under "event" when no draw has
        any. ``on_undefined="raise"`` stops there, "nan" returns NaN for that zone
        and DTD and the mean of the others.
        """
        weight = self._draw_weights(conditioning, on_undefined)
        out = np.full(self.probability.shape[1:], np.nan)
        for z, d in np.argwhere(np.isfinite(weight).all(axis=0)):
            used = weight[:, z, d] > 0
            out[z, d] = weight[used, z, d] @ self.probability[used, z, d]
        if self.outside_event_weight is not None:
            outside = self.outside_fraction(conditioning=conditioning)
            outside[np.isnan(out[:, :, 0])] = np.nan
            if np.any(outside > .05):
                z, d = np.unravel_index(np.nanargmax(outside), outside.shape)
                warnings.warn(f"{100 * outside[z, d]:.0f} per cent of the events of zone "
                              f"{self.zones[z]!r}, DTD {dtd_label(self.dtds[d])!r} have delays "
                              "outside the delay grid; the mean describes only the others",
                              stacklevel=2)
        return out

    def outside_fraction(self, *, conditioning):
        """Fraction of events outside the delay grid, array (zone, DTD).

        "event" gives E[R_outside] / E[R_inside + R_outside], "host" the posterior
        mean of the fraction of each draw. NaN if undefined (no events at all).
        """
        _check_conditioning(conditioning)
        if conditioning == "host":
            weight = np.exp(self.log_weight)
            used = weight > 0
            return np.tensordot(weight[used], self.outside_grid_fraction[used], 1)
        outside = self._need_outside()
        weight = np.exp(self.log_weight)
        lost = np.tensordot(weight, outside, 1)
        total = lost + np.tensordot(weight, self.relative_event_weight, 1)
        return np.divide(lost, total, out=np.full(total.shape, np.nan), where=total > 0)

    def ess(self, *, conditioning):
        """Effective number of draws behind :meth:`mean`, array (zone, DTD).

        1 / sum(w**2) of the normalized weights. Under "event" a posterior that is
        broad in total mass can leave few effective draws.
        """
        weight = self._draw_weights(conditioning, "nan")
        return 1. / np.sum(weight**2, axis=0)

    def per_draw(self, *, young_gyr=.5):
        """Exact delay statistics of every draw, over all delays.

        Returns a dictionary of arrays (draw, zone, DTD): ``median_delay_gyr``,
        ``mean_delay_gyr``, ``mean_log10_delay`` (log10 of Gyr) and
        ``young_fraction`` (delays below ``young_gyr``). NaN without events.
        """
        sfh = self._need_sfh()
        n, zones, cells = sfh.formed_mass.shape
        sfr = sfh.sfr_msun_per_gyr.reshape(n * zones, cells)
        out = {name: np.empty((n, zones, len(self.dtds))) for name in _STATISTICS}
        for d, dtd in enumerate(self.dtds):
            for name, value in _DelayIntegrals(dtd, sfh, young_gyr).statistics(sfr).items():
                out[name][:, :, d] = value.reshape(n, zones)
        return out

    def summary(self, *, conditioning, young_gyr=.5, probs=(.16, .5, .84), on_undefined="raise"):
        """Summary numbers for each zone and DTD, as a list of dictionaries.

        They are computed from the star-formation history over **all** delays, with
        exact integrals, so they depend neither on the delay grid nor on bin centres.

        Two different spreads are given. ``delay_quantiles_gyr`` are quantiles of
        the posterior-averaged delay distribution: where a single supernova falls.
        Keys that end in ``_draws`` are quantiles over the posterior draws of the
        value of each draw: how well the number is known for this galaxy, at a
        fixed DTD. The uncertainty of the DTD itself is in neither
        (see :func:`marginalize_dtd`).

        Parameters
        ----------
        conditioning : {"event", "host"}
            See the class notes. "event" uses the event rate at all delays here.
        young_gyr : float
            Limit for ``young_fraction``.
        probs : sequence of float
            Probabilities of the quantiles, between 0 and 1.
        on_undefined : {"raise", "nan"}
            As in :meth:`mean`.

        Returns
        -------
        list of dict
            ``zone``, ``dtd``, ``conditioning``, ``young_gyr``, ``probs``;
            ``median_delay_gyr``, ``mean_delay_gyr``, ``mean_log10_delay``,
            ``young_fraction`` of the averaged distribution, and the four with
            ``_draws``; ``delay_quantiles_gyr``; ``outside_grid_fraction``;
            ``ess``, the effective number of draws, and ``ess_unweighted``
            without the event weight; ``bins_sharing_one_age_cell``, groups of
            output bins whose relative sizes come from the DTD alone. With an
            absolute DTD amplitude also ``rate_per_year`` (supernovae per year in
            the rest frame of the galaxy) and ``rate_per_year_draws``. Draws without
            events have the rate zero, so these two are never undefined.
        """
        sfh = self._need_sfh()
        probs = [float(p) for p in probs]
        if not probs or not all(0 < p < 1 for p in probs):
            raise ValueError(f"probs must lie between 0 and 1, got {probs}")
        weight = self._draw_weights(conditioning, on_undefined, all_delays=True)
        draws = self.per_draw(young_gyr=young_gyr)
        total = self.relative_event_weight + self._need_outside()
        rate_weight = self._rate_weights(conditioning)
        outside = self.outside_fraction(conditioning=conditioning)
        with np.errstate(invalid="ignore"):
            ess = 1. / np.sum(weight**2, axis=0)
        ess_unweighted = float(1. / np.sum(np.exp(2. * self.log_weight)))
        few = few_draws_message(ess, ess_unweighted, len(self.log_weight))
        if few:
            warnings.warn(few, stacklevel=2)
        sfr = sfh.sfr_msun_per_gyr
        rows = {}
        for d, dtd in enumerate(self.dtds):
            integrals = _DelayIntegrals(dtd, sfh, young_gyr)
            shared = bins_sharing_one_age_cell(cell_delay_integrals(
                dtd, sfh.age_lower_gyr, sfh.age_upper_gyr, self.delay_edges_gyr)[0])
            _warn_imf(sfh, dtd)
            for z, zone in enumerate(self.zones):
                row = dict(zone=zone, dtd=dtd_label(dtd), conditioning=conditioning,
                           young_gyr=float(young_gyr), probs=probs)
                w = weight[:, z, d]
                defined = bool(np.isfinite(w).all())
                used = w > 0
                if defined:
                    # The averaged distribution is that of a single effective history:
                    # the weighted mean of the histories, each per unit of its event rate.
                    mixture = ((w[used] / total[used, z, d]) @ sfr[used, z])[None]
                    values = integrals.statistics(mixture)
                    quantiles = [float(q) for q in integrals.quantiles(mixture, probs)[0]]
                for name in _STATISTICS:
                    row[name] = float(values[name][0]) if defined else np.nan
                    row[name + "_draws"] = _quantile_list(draws[name][:, z, d], w, probs, defined)
                row["delay_quantiles_gyr"] = quantiles if defined else [np.nan] * len(probs)
                if dtd.rate_at_1gyr is not None:
                    rate, rate_w = dtd.rate_at_1gyr * total[:, z, d], rate_weight[:, z, d]
                    row["rate_per_year"] = float(rate_w @ rate)
                    row["rate_per_year_draws"] = _quantile_list(rate, rate_w, probs, True)
                row.update(outside_grid_fraction=float(outside[z, d]), ess=float(ess[z, d]),
                           ess_unweighted=ess_unweighted, bins_sharing_one_age_cell=shared)
                rows[z, d] = row
        return [rows[key] for key in sorted(rows)]

    def zone_probability(self):
        """Prior probability that the supernova belongs to each zone, from the rates.

        Returns a dictionary zone -> array (DTD,) with E[R_zone] / E[sum of R], over
        all delays. A zone called "global" is left out; the others must not overlap.
        The observed position of the supernova is **not** used. When it is known,
        it is the better evidence.
        """
        parts = [z for z, zone in enumerate(self.zones) if zone != "global"]
        if len(parts) < 2:
            raise ValueError("zone_probability needs two or more zones besides 'global'; "
                             f"these kernels have {self.zones}")
        rate = self.relative_event_weight + self._need_outside()
        mean = np.tensordot(np.exp(self.log_weight), rate[:, parts], 1)
        total = mean.sum(axis=0)
        share = np.divide(mean, total, out=np.full(mean.shape, np.nan), where=total > 0)
        return {self.zones[z]: share[k] for k, z in enumerate(parts)}

    def rate_per_year(self, *, conditioning):
        """Posterior mean supernova rate, array (zone, DTD).

        Supernovae per year in the rest frame of the galaxy; divide by 1 + z for
        the observed rate. All delays count, also those outside the grid. Under
        "event" the draws are weighted once more by their rate. A draw without
        events counts with the rate zero. NaN for a DTD without ``rate_at_1gyr``.
        Formed masses and DTD amplitude must use the same initial mass function.
        """
        weight = self._rate_weights(conditioning)
        if all(dtd.rate_at_1gyr is None for dtd in self.dtds):
            raise ValueError("No DTD has an absolute amplitude; set rate_at_1gyr, or use a "
                             "published one from hostsfh.presets()")
        amplitude = np.array([np.nan if dtd.rate_at_1gyr is None else dtd.rate_at_1gyr
                              for dtd in self.dtds])
        if self.sfh is not None:
            for dtd in self.dtds:
                _warn_imf(self.sfh, dtd)
        rate = self.relative_event_weight + self._need_outside()
        return amplitude * np.sum(weight * rate, axis=0)

    def _draw_weights(self, conditioning, on_undefined, all_delays=False):
        """Normalized weights (draw, zone, DTD); NaN for undefined zones and DTDs."""
        _check_conditioning(conditioning)
        if on_undefined not in ("raise", "nan"):
            raise ValueError(f"on_undefined must be 'raise' or 'nan', got {on_undefined!r}")
        rate = self.relative_event_weight
        if all_delays:
            rate = rate + self._need_outside()
        empty = ~(rate > 0)
        if conditioning == "host":
            prior = np.exp(self.log_weight)
            bad = empty & (prior > 0)[:, None, None]
            weight = np.where(empty, 0., prior[:, None, None])
            undefined = bad.any(axis=0)
        else:
            joint = np.full(rate.shape, -np.inf)
            np.log(rate, out=joint, where=~empty)
            joint += self.log_weight[:, None, None]
            norm = logsumexp(joint, axis=0)
            undefined = ~np.isfinite(norm)
            bad = empty
            weight = np.exp(joint - np.where(undefined, 0., norm))
        if undefined.any():
            if on_undefined == "raise":
                raise ValueError(self._undefined_message(conditioning, undefined, bad, all_delays))
            weight[:, undefined] = np.nan
        return weight

    def _rate_weights(self, conditioning):
        """Weights (draw, zone, DTD) for the mean rate, which exists even if delays do not."""
        prior = np.exp(self.log_weight)[:, None, None]
        if conditioning == "host":
            return np.broadcast_to(prior, self.relative_event_weight.shape)
        weight = self._draw_weights(conditioning, "nan", all_delays=True)
        return np.where(np.isnan(weight), prior, weight)  # Then all rates are zero.

    def _undefined_message(self, conditioning, undefined, bad, all_delays):
        z, d = np.argwhere(undefined)[0]
        where = "" if all_delays else " inside the delay grid"
        count, first = bad[:, z, d].sum(), int(np.argmax(bad[:, z, d]))
        message = (f"zone {self.zones[z]!r}, DTD {dtd_label(self.dtds[d])!r}: {count} of "
                   f"{len(bad)} draws have no events{where} (the first is draw {first}), so the "
                   f"{conditioning!r} average is undefined")
        if undefined.sum() > 1:
            message += f"; {undefined.sum() - 1} more zone/DTD pairs have the same problem"
        return message + ". on_undefined='nan' gives NaN there and keeps the others."

    def _need_outside(self):
        if self.outside_event_weight is None:
            raise ValueError("These kernels do not hold the event rate outside the delay grid; "
                             "compute them again with hostsfh.convolve")
        return self.outside_event_weight

    def _need_sfh(self):
        if self.sfh is None:
            raise ValueError("Summary numbers need the star-formation history. Use the result of "
                             "hostsfh.convolve, or pass sfh= to hostsfh.io.load_kernels.")
        return self.sfh


_STATISTICS = ("median_delay_gyr", "mean_delay_gyr", "mean_log10_delay", "young_fraction")


class _DelayIntegrals:
    """Exact delay statistics for one DTD and one set of age cells.

    Every DTD here is a power law in pieces, so the delay distribution of a
    history is a power law in each overlap of an age cell with a DTD piece. All
    integrals and the inverse of the cumulative distribution are closed forms.
    """

    def __init__(self, dtd, sfh, young_gyr):
        if not 0 < young_gyr < np.inf:
            raise ValueError(f"young_gyr must be a positive age in Gyr, got {young_gyr!r}")
        lo, hi = sfh.age_lower_gyr, sfh.age_upper_gyr
        edges, power, rate = _segments(dtd, hi[-1])
        cuts = np.unique(np.concatenate((lo, hi, edges[np.isfinite(edges)])))
        a, b = cuts[:-1], cuts[1:]
        middle = .5 * (a + b)
        cell = np.searchsorted(lo, middle, side="right") - 1
        piece = np.searchsorted(edges, middle, side="right") - 1
        keep = (cell >= 0) & (middle < hi[cell]) & (piece >= 0) & (piece < len(power))
        keep &= rate[np.minimum(piece, len(power) - 1)] > 0
        a, b, cell, piece = a[keep], b[keep], cell[keep], piece[keep]
        self.lower, self.cell, power = a, cell, power[piece]
        at_lower = rate[piece] * np.exp(-power * np.log(a / edges[piece]))
        self.length = np.log1p((b - a) / a)
        self.slope = (1. - power) * self.length
        self.weight = _piece(a, b, power, at_lower)
        self.delay = _piece(a, b, power - 1., at_lower * a)
        self.log10_delay = (np.log(a) * self.weight + at_lower * a * self.length**2
                            * _first_moment(self.slope)) / np.log(10.)
        self.young = _piece(a, np.clip(young_gyr, a, b), power, at_lower)

    def statistics(self, sfr, median=True):
        """Dictionary of arrays (history,) for star-formation rates (history, cell)."""
        out = {name: np.full(len(sfr), np.nan) for name in _STATISTICS}
        if not len(self.cell):
            return out
        block = max(1, 4_000_000 // len(self.cell))
        for start in range(0, len(sfr), block):
            part = slice(start, start + block)
            rate = sfr[part][:, self.cell]
            total = rate @ self.weight
            some = total > 0
            for name, integral in (("mean_delay_gyr", self.delay),
                                   ("mean_log10_delay", self.log10_delay),
                                   ("young_fraction", self.young)):
                out[name][part] = np.divide(rate @ integral, total, where=some,
                                            out=np.full(len(total), np.nan))
            if median:
                out["median_delay_gyr"][part] = self._invert(rate, (.5,))[:, 0]
        return out

    def quantiles(self, sfr, probs):
        """Delay quantiles (history, prob) in Gyr."""
        return self._invert(sfr[:, self.cell], probs)

    def _invert(self, rate, probs):
        cumulative = np.cumsum(rate * self.weight, axis=1)
        total = cumulative[:, -1]
        rows = np.flatnonzero(total > 0)
        out = np.full((len(rate), len(probs)), np.nan)
        for j, prob in enumerate(probs):
            target = prob * total[rows]
            k = np.sum(cumulative[rows] < target[:, None], axis=1)
            before = np.where(k > 0, cumulative[rows, k - 1], 0.)
            share = (target - before) / (cumulative[rows, k] - before)
            out[rows, j] = self.lower[k] * np.exp(self.length[k] * _inverse_growth(
                np.clip(share, 0., 1.), self.slope[k]))
        return out


def _segments(dtd, oldest_gyr):
    if hasattr(dtd, "segments"):
        return dtd.segments()
    # An object with only ``rate``: 300 power-law pieces per decade of delay.
    start = dtd.min_delay_gyr
    end = max(oldest_gyr, start * 1.01)
    nodes = np.geomspace(start, end, int(300 * np.log10(end / start)) + 10)
    jumps = np.unique([start, end, *(x for x in dtd.breakpoints_gyr if start < x < end)])
    nodes = nodes[~np.isclose(nodes[:, None], jumps, rtol=1e-6, atol=0.).any(axis=1)]
    # The rate may jump at a breakpoint, and which value it has exactly there is a
    # matter of < or <= in its code: take the values just before and just after.
    delay = np.concatenate((jumps[1:], nodes, jumps[:-1]))
    rate = dtd.rate(np.concatenate((jumps[1:] * (1. - 1e-9), nodes, jumps[:-1] * (1. + 1e-9))))
    order = np.argsort(delay, kind="stable")
    delay, rate = delay[order], np.asarray(rate, float)[order]
    lost = np.flatnonzero((np.diff(delay) > 0) & ((rate[1:] > 0) != (rate[:-1] > 0)))
    if len(lost):
        k = lost[0]
        raise ValueError(f"The rate of DTD {dtd_label(dtd)!r} goes from {rate[k]:g} at "
                         f"{delay[k]:g} Gyr to {rate[k+1]:g} at {delay[k+1]:g} Gyr. Add the delay "
                         "where it jumps to breakpoints_gyr")
    return TabulatedDTD(delay, rate).segments()


def _first_moment(y):
    """Integral of s exp(y s) for s from 0 to 1."""
    y = np.asarray(y, float)
    small = np.abs(y) < 1.
    out = np.zeros(y.shape)
    term = np.ones(np.count_nonzero(small))
    for k in range(20):  # sum of y**k / (k! (k + 2))
        out[small] += term / (k + 2)
        term = term * y[small] / (k + 1)
    big = y[~small]
    out[~small] = (np.exp(big) * (big - 1.) + 1.) / big**2
    return out


def _inverse_growth(share, y):
    """s for which the integral of exp(y s') from 0 to s is ``share`` of the whole."""
    out = np.array(share, float)
    small = np.abs(y) < 1.
    use = small & (y != 0)
    out[use] = np.log1p(share[use] * np.expm1(y[use])) / y[use]
    big = ~small & (share > 0) & (share < 1)
    # log(1 - share + share * exp(y)), without overflow and without cancellation.
    out[big] = np.logaddexp(np.log1p(-share[big]), np.log(share[big]) + y[big]) / y[big]
    return np.clip(out, 0., 1.)


def _quantile_list(values, weight, probs, defined):
    if not defined:
        return [np.nan] * len(probs)
    return [float(x) for x in weighted_quantiles(values, weight, probs)]


def _warn_imf(sfh, dtd):
    """Warn if the first words of the two IMF labels differ, e.g. Kroupa and Salpeter."""
    words = [re.search(r"[^\W\d_]+", text) for text in (sfh.imf, dtd.imf)]
    if (dtd.rate_at_1gyr is not None and all(words)
            and words[0][0].casefold() != words[1][0].casefold()):
        warnings.warn(f"The formed masses use the IMF {sfh.imf!r}, but the amplitude of DTD "
                      f"{dtd_label(dtd)!r} is per Msun of {dtd.imf!r}; convert the masses before "
                      "using absolute supernova rates", stacklevel=3)


def _check_conditioning(value):
    if value not in CONDITIONINGS:
        raise ValueError(f"conditioning must be 'event' or 'host', got {value!r}")


def _delay_edges(value):
    edges = np.array(value, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or edges[0] <= 0
            or np.any(np.diff(edges) <= 0)):
        raise ValueError("delay_edges_gyr must be two or more positive increasing numbers, in Gyr")
    if edges[0] >= MAX_AGE_GYR:
        raise ValueError(f"delay_edges_gyr starts at {edges[0]:g}; the unit is Gyr (40 Myr = 0.04)")
    return edges


def _check_dtds(dtds):
    if isinstance(dtds, DelayTimeDistribution):
        dtds = (dtds,)
    dtds = tuple(dtds)
    if not dtds:
        raise ValueError("Give at least one DTD")
    for dtd in dtds:
        if not isinstance(dtd, DelayTimeDistribution):
            raise ValueError(f"{dtd!r} is not a DTD; use PowerLawDTD, TabulatedDTD or "
                             "hostsfh.preset(name), or build one from a dictionary with "
                             "hostsfh.dtd_from_dict")
    return dtds


def convolve(sfh: SFHPosterior, *, delay_edges_gyr, dtds):
    """Delay distribution of the supernovae of a galaxy, for every posterior draw.

    Parameters
    ----------
    sfh : SFHPosterior
        Star-formation histories; ages are delays (see :class:`SFHPosterior`).
    delay_edges_gyr : array (bin + 1,)
        Edges of the output bins. Bins finer than the age cells of ``sfh`` add
        nothing about the galaxy, see ``bins_sharing_one_age_cell`` in
        :meth:`EventKernels.summary`.
    dtds : sequence of DTDs
        For example ``[preset("maoz-graur-2017"), PowerLawDTD(1.34, 0.1)]``.

    Returns
    -------
    EventKernels
    """
    dtds = _check_dtds(dtds)
    edges = _delay_edges(delay_edges_gyr)
    n, z, c = sfh.formed_mass.shape
    q, rate, outside, fraction = _event_arrays(
        sfh.sfr_msun_per_gyr.reshape(n * z, c), sfh.age_lower_gyr, sfh.age_upper_gyr, edges, dtds)
    shape = (n, z, len(dtds))
    return EventKernels(q.reshape(shape + (-1,)), rate.reshape(shape), fraction.reshape(shape),
                        edges, sfh.log_weight, sfh.zones, dtds, sfh.host_id,
                        outside.reshape(shape), sfh)


@dataclass(frozen=True, eq=False)
class MarginalKernel:
    """Delay distribution averaged over uncertain DTDs; see :func:`marginalize_dtd`.

    Attributes
    ----------
    probability : array (zone, bin)
        Bin probabilities averaged over the posterior draws and the DTDs.
    sfh_variance, dtd_variance : array (zone, bin)
        Variance between the posterior draws at a fixed DTD, averaged over the
        DTDs; and variance between the DTDs. They add up to the total variance.
    probability_per_dtd : array (DTD, zone, bin)
        Posterior mean for each DTD.
    statistics : dict
        ``mean_delay_gyr``, ``mean_log10_delay`` and ``young_fraction`` over all
        delays, each a dictionary of arrays (zone,): ``mean``, ``sfh_sd``, ``dtd_sd``.
    outside_grid_fraction : array (zone,)
    dtd_weight : array (DTD,)
        Normalized weights of the DTDs.
    delay_edges_gyr, zones, conditioning
        As given.
    """
    probability: np.ndarray
    sfh_variance: np.ndarray
    dtd_variance: np.ndarray
    probability_per_dtd: np.ndarray
    statistics: dict
    outside_grid_fraction: np.ndarray
    dtd_weight: np.ndarray
    delay_edges_gyr: np.ndarray
    zones: tuple[str, ...]
    conditioning: str


def marginalize_dtd(sfh, dtds, weights=None, *, delay_edges_gyr, conditioning, young_gyr=.5):
    """Average the delay distribution over DTDs with given weights.

    For each DTD the posterior mean is taken as in :meth:`EventKernels.mean`. The
    means are then averaged with ``weights``, the probabilities of the DTDs
    (equal if None). DTDs are not weighted by the event rate of this one galaxy,
    because the DTD is common to all galaxies.

    Examples
    --------
    Draws from a published slope with its error, and an assumed range of onsets::

        rng = np.random.default_rng(1)
        dtds = [PowerLawDTD(p, t) for p, t in zip(rng.normal(1.07, 0.09, 300),
                                                  10**rng.uniform(-1.5, -1.0, 300))]
        result = marginalize_dtd(sfh, dtds, delay_edges_gyr=edges, conditioning="event")
        result.statistics["mean_log10_delay"]   # mean, SFH part and DTD part of the error
    """
    dtds = _check_dtds(dtds)
    weights = np.ones(len(dtds)) if weights is None else np.asarray(weights, float)
    if (weights.shape != (len(dtds),) or not np.isfinite(weights).all() or np.any(weights < 0)
            or not weights.any()):
        raise ValueError(f"weights must be {len(dtds)} finite nonnegative numbers, one per DTD, "
                         "with a positive sum")
    weights = weights / weights.sum()
    names = _STATISTICS[1:]
    sfr = sfh.sfr_msun_per_gyr
    bins, scalars, outside, ess = [], [], [], []
    for dtd in dtds:
        kernels = convolve(sfh, delay_edges_gyr=delay_edges_gyr, dtds=(dtd,))
        weight = kernels._draw_weights(conditioning, "raise")[:, :, 0]
        bins.append(_mean_and_variance(kernels.probability[:, :, 0], weight))
        values = _DelayIntegrals(dtd, sfh, young_gyr).statistics(
            sfr.reshape(-1, sfr.shape[2]), median=False)
        values = np.stack([values[name].reshape(sfr.shape[:2]) for name in names], axis=2)
        weight = kernels._draw_weights(conditioning, "raise", all_delays=True)[:, :, 0]
        scalars.append(_mean_and_variance(values, weight))
        ess.append(1. / np.sum(weight**2, axis=0))
        outside.append(kernels.outside_fraction(conditioning=conditioning)[:, 0])

    few = few_draws_message(ess, 1. / np.sum(np.exp(2. * sfh.log_weight)), len(sfr))
    if few:
        warnings.warn(few, stacklevel=2)

    def combine(parts):
        mean, variance = (np.array(x) for x in zip(*parts))
        centre = np.tensordot(weights, mean, 1)
        return (mean, centre, np.tensordot(weights, variance, 1),
                np.tensordot(weights, (mean - centre)**2, 1))

    per_dtd, mean, sfh_variance, dtd_variance = combine(bins)
    _, value, sfh_part, dtd_part = combine(scalars)
    statistics = {name: dict(mean=value[:, k], sfh_sd=np.sqrt(sfh_part[:, k]),
                             dtd_sd=np.sqrt(dtd_part[:, k])) for k, name in enumerate(names)}
    return MarginalKernel(mean, sfh_variance, dtd_variance, per_dtd, statistics,
                          np.tensordot(weights, np.array(outside), 1), weights,
                          kernels.delay_edges_gyr, sfh.zones, conditioning)


def _mean_and_variance(values, weight):
    """Weighted moments over draws of (draw, zone, k) values, weights (draw, zone)."""
    values = np.where(weight[:, :, None] > 0, values, 0.)
    mean = np.einsum("nz,nzk->zk", weight, values)
    return mean, np.einsum("nz,nzk->zk", weight, (values - mean)**2)
