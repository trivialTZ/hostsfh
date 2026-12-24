"""Host star-formation histories: posterior draws of formed mass in age cells."""
from dataclasses import dataclass

import numpy as np

from .posterior import normalized_log_weights

MAX_AGE_GYR = 20.  # Above any stellar age; larger numbers are in another unit.


@dataclass(frozen=True, eq=False)
class SFHPosterior:
    """Posterior draws of a host's star-formation history.

    Ages are counted back from the epoch at which the host is observed (its
    redshift), which is also the epoch of the supernova. The age of a star is
    therefore its delay time. Histories tabulated in cosmic time, or in lookback
    time from today, must be shifted first.

    Parameters
    ----------
    formed_mass : array (draw, zone, cell)
        Stellar mass *formed* in each age cell, in Msun: the integral of the
        star-formation rate, before mass loss. Not the surviving mass.
    age_lower_gyr, age_upper_gyr : array (cell,)
        Bounds of the age cells in Gyr, in increasing order. The star-formation
        rate is constant inside a cell. Gaps are allowed, overlaps are not
        (overlaps of rounding size are removed).
    log_weight : array (draw,)
        Log posterior weight of each draw, up to a constant; zeros for equal weights.
    zones : tuple of str
        Names of the zones of the galaxy, in array order. A draw keeps its zones
        together, so their covariance is preserved.
    host_id : str
        Identifier of the host. Integers are stored as text; use ``""`` if unknown.
    imf : str
        Initial mass function behind the formed masses, e.g. ``"Kroupa 2001"``.
        It must be the one of the DTD amplitude when supernova rates are computed.
    max_age_gyr : float, optional
        Age of the Universe at the redshift of the host (see
        :func:`universe_age_gyr`). Formed mass in a cell that starts later than
        this is refused.

    Notes
    -----
    Objects are compared by identity with ``==``; use :meth:`equals` for the
    content. A zone is a part of the galaxy, not the place of the supernova.
    """

    formed_mass: np.ndarray
    age_lower_gyr: np.ndarray
    age_upper_gyr: np.ndarray
    log_weight: np.ndarray
    zones: tuple[str, ...] = ("global",)
    host_id: str = ""
    imf: str = ""
    max_age_gyr: float | None = None

    def __post_init__(self):
        mass = np.array(self.formed_mass, dtype=float, copy=True)
        if mass.ndim != 3 or not all(mass.shape):
            raise ValueError("formed_mass must have nonempty axes (draw, zone, age cell); got "
                             f"shape {mass.shape}. One galaxy without zones: mass[:, None, :]")
        lo, hi = _age_cells(self.age_lower_gyr, self.age_upper_gyr, mass.shape[2])
        bad = ~(np.isfinite(mass) & (mass >= 0))
        if bad.any():
            draw, zone, cell = np.argwhere(bad)[0]
            raise ValueError(f"Formed mass must be finite and nonnegative; {bad.sum()} values are "
                             f"not, the first is {mass[draw, zone, cell]} at draw {draw}, "
                             f"zone {zone}, cell {cell}")
        lw = normalized_log_weights(self.log_weight)
        if lw.shape != (mass.shape[0],):
            raise ValueError(f"log_weight has {len(lw)} values for {mass.shape[0]} draws")
        zones = (self.zones,) if isinstance(self.zones, str) else tuple(self.zones)
        if (len(zones) != mass.shape[1] or len(set(zones)) != len(zones)
                or any(not isinstance(z, str) or not z for z in zones)):
            raise ValueError(f"zones must be {mass.shape[1]} different names, one for each entry "
                             f"of the zone axis; got {zones}")
        max_age = self.max_age_gyr
        if max_age is not None:
            max_age = float(max_age)
            if not 0 < max_age <= MAX_AGE_GYR:
                raise ValueError(f"max_age_gyr must be an age in Gyr, got {max_age:g}")
            late = np.flatnonzero((lo >= max_age) & (mass > 0).any(axis=(0, 1)))
            if len(late):
                raise ValueError(f"Mass was formed {lo[late[0]]:g} to {hi[late[0]]:g} Gyr before "
                                 f"the host epoch, but the Universe was {max_age:g} Gyr old. Ages "
                                 "must be counted back from the redshift of the host.")
        for name, value in (("formed_mass", mass), ("age_lower_gyr", lo),
                            ("age_upper_gyr", hi), ("log_weight", lw)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        for name, value in (("zones", tuple(str(z) for z in zones)), ("imf", str(self.imf)),
                            ("host_id", _host_id(self.host_id)), ("max_age_gyr", max_age)):
            object.__setattr__(self, name, value)

    @classmethod
    def from_sfr(cls, sfr_msun_per_year, *, age_lower_gyr, age_upper_gyr,
                 log_weight, zones=("global",), host_id="", imf="", max_age_gyr=None):
        """Build from a star-formation rate that is constant inside each cell.

        ``sfr_msun_per_year`` has the axes (draw, zone, cell) and is linear, in
        Msun / yr. A rate given at time nodes, or its logarithm, must be
        converted first.
        """
        sfr = np.asarray(sfr_msun_per_year, float)
        lo, hi = np.asarray(age_lower_gyr, float), np.asarray(age_upper_gyr, float)
        if lo.ndim != 1 or lo.shape != hi.shape or sfr.ndim != 3 or sfr.shape[2] != len(lo):
            raise ValueError("The star-formation rate must have the axes (draw, zone, age cell) "
                             f"with one value for every cell; got shape {sfr.shape} for age "
                             f"bounds of shape {lo.shape} and {hi.shape}")
        return cls(sfr * ((hi - lo) * 1e9), lo, hi, log_weight, zones, host_id, imf, max_age_gyr)

    @property
    def width_years(self):
        """Width of the age cells in years."""
        return (self.age_upper_gyr - self.age_lower_gyr) * 1e9

    @property
    def sfr_msun_per_gyr(self):
        """Star-formation rate (draw, zone, cell) in Msun / Gyr."""
        return self.formed_mass / (self.age_upper_gyr - self.age_lower_gyr)

    def with_global(self):
        """Add the zone "global": the sum of the formed masses of all zones.

        Only for zones that divide the galaxy into parts without overlap. The sum
        is made draw by draw, before any delay distribution is computed.
        """
        if "global" in self.zones:
            raise ValueError("A global zone already exists; do not count it twice")
        mass = np.concatenate((self.formed_mass,
                               self.formed_mass.sum(axis=1, keepdims=True)), axis=1)
        return SFHPosterior(mass, self.age_lower_gyr, self.age_upper_gyr, self.log_weight,
                            self.zones + ("global",), self.host_id, self.imf, self.max_age_gyr)

    def equals(self, other, rtol=1e-12):
        """True if ``other`` holds the same draws, cells, weights and labels.

        Numbers may differ by the relative tolerance ``rtol``; log weights, which
        are normalized again on loading, by the same amount in absolute terms.
        """
        if not isinstance(other, SFHPosterior):
            return False
        if any(getattr(self, name) != getattr(other, name)
               for name in ("zones", "host_id", "imf", "max_age_gyr")):
            return False
        return all(a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol)
                   for a, b, atol in ((self.formed_mass, other.formed_mass, 0.),
                                      (self.age_lower_gyr, other.age_lower_gyr, 0.),
                                      (self.age_upper_gyr, other.age_upper_gyr, 0.),
                                      (self.log_weight, other.log_weight, rtol)))


def _age_cells(lower, upper, count):
    """Checked copies of the cell bounds, without overlaps of rounding size."""
    lo, hi = np.array(lower, dtype=float, copy=True), np.array(upper, dtype=float, copy=True)
    if lo.shape != (count,) or hi.shape != (count,):
        raise ValueError(f"formed_mass has {count} age cells, but age_lower_gyr and age_upper_gyr "
                         f"have shapes {lo.shape} and {hi.shape}")
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo < 0):
        raise ValueError("Age bounds must be finite and nonnegative, in Gyr")
    if hi.max() > MAX_AGE_GYR:
        unit = "years" if hi.max() > 1e5 else "Myr"
        raise ValueError(f"Ages must be in Gyr; the largest is {hi.max():g}, which looks like "
                         f"{unit}. Convert the age bounds before building the SFHPosterior.")
    width = hi - lo
    if np.any(width <= 0):
        cell = int(np.argmax(width <= 0))
        raise ValueError(f"Age cell {cell} has no positive width: {lo[cell]:g} to {hi[cell]:g} Gyr")
    overlap = hi[:-1] - lo[1:]
    # Edges computed as centre + half width and lower edge + width differ by rounding.
    allowed = 1e-9 * np.minimum(width[:-1], width[1:])
    if np.any(overlap > allowed):
        cell = int(np.argmax(overlap > allowed))
        raise ValueError(f"Age cells must be in increasing order without overlap; cell {cell} ends "
                         f"at {hi[cell]:.12g} Gyr and cell {cell + 1} starts at "
                         f"{lo[cell + 1]:.12g} Gyr")
    hi[:-1] = np.minimum(hi[:-1], lo[1:])
    return lo, hi


def _host_id(value):
    if isinstance(value, str) or (isinstance(value, (int, np.integer))
                                  and not isinstance(value, bool)):
        return str(value)
    raise ValueError(f"host_id must be text or an integer, got {value!r}; use '' if it is unknown")


def universe_age_gyr(redshift, *, hubble=70., omega_m=0.3):
    """Age of a flat universe with a cosmological constant, in Gyr.

    ``hubble`` is H0 in km/s/Mpc. Radiation is left out (below 0.1 per cent at
    z < 1). Useful as ``max_age_gyr``; use the cosmology of the SFH fit, because
    published values of H0 change the age by several per cent.
    """
    z = np.asarray(redshift, float)
    if np.any(z < 0) or not hubble > 0 or not 0 < omega_m < 1:
        raise ValueError("The age of the Universe needs redshift >= 0, hubble > 0 and "
                         "0 < omega_m < 1")
    omega_l = 1. - omega_m
    age = (977.7922216807891 / hubble * 2. / (3. * np.sqrt(omega_l))
           * np.arcsinh(np.sqrt(omega_l / omega_m) * (1. + z)**-1.5))
    return float(age) if age.ndim == 0 else age
