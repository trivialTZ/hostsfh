"""Exact SFH × power-law DTD integration with explicit conditioning."""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ._event_reference import dtd_integral, posterior_summary
from ._event_reference import history_kernels as _history_kernels
from .sfh import SFHPosterior


def history_kernels(mass, lower, upper, width_years, edges, powers, floors):
    """Native low-level API: Q, relative event measure, outside-grid fraction.

    Q is a probability *mass* per delay bin. DTD amplitudes are arbitrary;
    the relative event measures cannot be compared across different powers.
    """
    edges, powers, floors = (np.asarray(x, dtype=float) for x in (edges, powers, floors))
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(edges <= 0) or np.any(np.diff(edges) <= 0)):
        raise ValueError("Positive increasing finite delay edges in Gyr required")
    if (powers.ndim != 1 or not len(powers) or floors.shape != powers.shape
            or not np.isfinite(powers).all() or not np.isfinite(floors).all()
            or np.any(floors <= 0)):
        raise ValueError("Matching finite DTD powers and positive delay floors required")
    return _history_kernels(mass, lower, upper, width_years, edges, powers, floors)


@dataclass(frozen=True)
class PowerLawDTD:
    """DTD proportional to delay**(-power) above min_delay_gyr."""
    power: float
    min_delay_gyr: float
    name: str = ""

    def __post_init__(self):
        if (not np.isfinite(self.power) or not np.isfinite(self.min_delay_gyr)
                or self.min_delay_gyr <= 0):
            raise ValueError("Finite power and positive delay floor required")


@dataclass(frozen=True)
class EventKernels:
    """Conditional delay distributions: arrays ordered draw, zone, DTD, bin."""
    probability: np.ndarray
    relative_event_weight: np.ndarray
    outside_grid_fraction: np.ndarray
    delay_edges_gyr: np.ndarray
    log_weight: np.ndarray
    zones: tuple[str, ...]
    dtds: tuple[PowerLawDTD, ...]
    host_id: str

    def mean(self, *, conditioning):
        """Return (zone, DTD, bin) probabilities with a declared convention.

        ``host`` is E[Q] using the original host posterior weights.
        ``event`` is E[R Q]/E[R], conditional on an event in the supplied
        delay grid. R is the relative event measure inside that grid.
        A zero-rate positive-weight history makes host conditioning undefined;
        it has zero contribution under event conditioning.
        """
        q, rate = self.probability, self.relative_event_weight
        if conditioning == "host":
            weights = np.exp(self.log_weight)
            if not np.isfinite(q[weights > 0]).all():
                raise ValueError("Positive host posterior weight has zero in-grid event rate")
            return np.einsum("n,nzdb->zdb", weights, np.nan_to_num(q, nan=0.))
        if conditioning == "event":
            log_rate = np.full(rate.shape, -np.inf)
            np.log(rate, out=log_rate, where=rate > 0)
            joint = self.log_weight[:, None, None] + log_rate
            norm = logsumexp(joint, axis=0)
            if not np.isfinite(norm).all():
                raise ValueError("No event support inside the delay grid for a zone/DTD")
            weights = np.exp(joint - norm[None])
            return np.einsum("nzd,nzdb->zdb", weights, np.nan_to_num(q, nan=0.))
        raise ValueError("conditioning must be explicitly 'host' or 'event'")


def convolve(sfh: SFHPosterior, *, delay_edges_gyr, dtds):
    """Integrate cell-constant SFHs exactly across delay-bin intersections.

    The age grid is retained. No interpolation, model/seed pooling, or
    identification of a stellar population with the SN site is performed.
    """
    dtds = tuple(dtds)
    if not dtds or any(not isinstance(d, PowerLawDTD) for d in dtds):
        raise ValueError("Supply at least one PowerLawDTD")
    n, z, c = sfh.formed_mass.shape
    q, rate, outside = history_kernels(
        sfh.formed_mass.reshape(n*z, c), sfh.age_lower_gyr, sfh.age_upper_gyr,
        sfh.width_years, delay_edges_gyr,
        [d.power for d in dtds], [d.min_delay_gyr for d in dtds])
    return EventKernels(q.reshape(n, z, len(dtds), -1),
                        rate.reshape(n, z, len(dtds)),
                        outside.reshape(n, z, len(dtds)),
                        np.array(delay_edges_gyr, float, copy=True),
                        sfh.log_weight, sfh.zones, dtds, sfh.host_id)
