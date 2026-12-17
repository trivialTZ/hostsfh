"""Explicit formed-mass posterior on native lookback-age cells."""
from dataclasses import dataclass

import numpy as np

from .posterior import normalized_log_weights


@dataclass(frozen=True)
class SFHPosterior:
    """Paired SFH draws in Msun, with lookback cell edges in Gyr.

    Parameters
    ----------
    formed_mass : array (draw, zone, cell)
        Mass *formed* within each age cell, not surviving stellar mass.
    age_lower_gyr, age_upper_gyr : array (cell,)
        Native cell bounds. Gaps are allowed; overlapping cells are not.
    log_weight : array (draw,)
        Original posterior log weights; normalized on construction.
    zones : tuple of str
        Zone names in array order. Spatial meaning is supplied by the caller.
    host_id : str
        Original host identifier, retained without renaming.

    A two-zone draw must keep its inner and outer rows paired. This class
    cannot establish that either zone represents the SN explosion site.
    """

    formed_mass: np.ndarray
    age_lower_gyr: np.ndarray
    age_upper_gyr: np.ndarray
    log_weight: np.ndarray
    zones: tuple[str, ...] = ("global",)
    host_id: str = ""

    def __post_init__(self):
        mass = np.array(self.formed_mass, dtype=float, copy=True)
        lo = np.array(self.age_lower_gyr, dtype=float, copy=True)
        hi = np.array(self.age_upper_gyr, dtype=float, copy=True)
        lw = normalized_log_weights(self.log_weight).copy()
        zones = tuple(self.zones)
        if mass.ndim != 3 or not all(mass.shape):
            raise ValueError("formed_mass must have nonempty (draw, zone, cell) axes")
        if lo.shape != (mass.shape[2],) or hi.shape != lo.shape:
            raise ValueError("Native age-cell bounds must match the mass cell axis")
        if not np.isfinite(mass).all() or np.any(mass < 0):
            raise ValueError("Formed mass must be finite and nonnegative")
        if (not np.isfinite(lo).all() or not np.isfinite(hi).all()
                or np.any(lo < 0) or np.any(hi <= lo)
                or np.any(lo[1:] < hi[:-1])):
            raise ValueError("Ordered nonoverlapping positive-width age cells required")
        if lw.shape != (mass.shape[0],):
            raise ValueError("One original posterior log weight per paired draw required")
        if (len(zones) != mass.shape[1] or len(set(zones)) != len(zones)
                or any(not isinstance(z, str) or not z for z in zones)):
            raise ValueError("Distinct named zones must match the mass zone axis")
        for name, value in (("formed_mass", mass), ("age_lower_gyr", lo),
                            ("age_upper_gyr", hi), ("log_weight", lw)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "zones", zones)

    @classmethod
    def from_sfr(cls, sfr_msun_per_year, *, age_lower_gyr, age_upper_gyr,
                 log_weight, zones=("global",), host_id=""):
        """Convert a cell-constant SFR in Msun/year to formed mass explicitly."""
        lo, hi = np.asarray(age_lower_gyr), np.asarray(age_upper_gyr)
        mass = np.asarray(sfr_msun_per_year) * ((hi - lo) * 1e9)
        return cls(mass, lo, hi, log_weight, zones, host_id)

    @property
    def width_years(self):
        return (self.age_upper_gyr - self.age_lower_gyr) * 1e9

    def with_global(self):
        """Add a global zone by summing disjoint populations before convolution.

        Call only when the supplied zones partition the galaxy. Overlapping
        apertures are measurements, not disjoint stellar populations.
        """
        if "global" in self.zones:
            raise ValueError("A global zone already exists; do not count it twice")
        mass = np.concatenate((self.formed_mass,
                               self.formed_mass.sum(axis=1, keepdims=True)), axis=1)
        return SFHPosterior(mass, self.age_lower_gyr, self.age_upper_gyr,
                            self.log_weight, self.zones + ("global",), self.host_id)
