"""Native event/grid helpers shared by streaming posterior export.

Extracted from the executed current-science product exporter; no model
approximation or posterior reweighting is introduced here.
"""
import json
from pathlib import Path
import numpy as np
from hostsfh.posterior import (normalized_log_weights, weighted_moments,
    weighted_covariance, held_mixture)

ZONE_ORDER = ("inner", "outer", "global")
FUNCTIONAL_ORDER = ("mean_log10_delay_gyr", "young_fraction_lt0p5Gyr", "frozen_A_mean_x1")
PHYSICAL_ORDER = ("log10_formed_mass", "log10_surviving_stellar_mass",
                  "mass_weighted_age_Gyr", "recent_formed_fraction_lt0p3Gyr")

def _clean(value):
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return "-inf" if np.isneginf(value) else None
    return value

def _write_json(path, value):
    Path(path).write_text(json.dumps(_clean(value), indent=2, allow_nan=False) + "\n")

def validate_likelihood_rows(current, original, active):
    """Reuse the frozen pointwise target tolerance; do not reuse changed weights."""
    current, original, active = np.asarray(current), np.asarray(original), np.asarray(active, bool)
    if current.shape != original.shape or current.shape != active.shape:
        raise ValueError("Original/current likelihood row dimensions differ")
    if not np.isfinite(original[active]).all() or not np.isfinite(current[active]).all():
        raise ValueError("Nonfinite original/current likelihood on positive posterior support")
    difference = np.abs(current[active] - original[active])
    tolerance = 1e-6 + 1e-10 * np.abs(original[active])
    if np.any(difference > tolerance):
        raise ValueError("Posterior/current target mismatch exceeds frozen pointwise likelihood tolerance")
    return float(difference.max(initial=0.))

class EventOperator:
    """Cache the native exact constant-SFR cell integrals, without changing DTDs."""

    def __init__(self, lower, upper, width_years, edges, powers, floors):
        from hostsfh.events import dtd_integral, history_kernels
        self.lower, self.upper, self.width = (np.asarray(x, dtype=np.float64)
                                              for x in (lower, upper, width_years))
        self.edges, self.powers, self.floors = (np.asarray(x, dtype=np.float64)
                                               for x in (edges, powers, floors))
        # Reuse the native shape/unit/support validation on one empty history.
        history_kernels(np.zeros((1, len(self.lower))), self.lower, self.upper,
                        self.width, self.edges, self.powers, self.floors)
        if (self.powers.shape != (2,) or self.floors.shape != (2,)
                or not np.isfinite(self.powers).all() or not np.isfinite(self.floors).all()
                or np.any(self.floors <= 0) or not np.isfinite(self.edges).all()
                or np.any(self.edges <= 0) or np.any(self.width <= 0)):
            raise ValueError("Both existing finite positive-support DTD axes required")
        self.integrals, self.outside = [], []
        for power, floor in zip(self.powers, self.floors):
            lower = np.maximum(np.maximum(self.lower[:, None], self.edges[:-1]), floor)
            upper = np.minimum(self.upper[:, None], self.edges[1:])
            self.integrals.append(dtd_integral(lower, upper, power))
            self.outside.append(dtd_integral(np.maximum(self.lower, floor),
                                             np.minimum(self.upper, self.edges[0]), power)
                + dtd_integral(np.maximum(np.maximum(self.lower, floor), self.edges[-1]),
                               self.upper, power))

    def evaluate(self, mass):
        mass = np.asarray(mass, dtype=np.float64)
        if mass.ndim != 2 or mass.shape[1] != len(self.width):
            raise ValueError("Native event history dimensions differ")
        if not np.isfinite(mass).all() or np.any(mass < 0):
            raise ValueError("Invalid formed-mass event history")
        sfr = mass / (self.width / 1e9)[None, :]
        q = np.full((len(mass), 2, len(self.edges) - 1), np.nan)
        event, tail = np.zeros((len(mass), 2)), np.zeros((len(mass), 2))
        for d, (integral, outside_integral) in enumerate(zip(self.integrals, self.outside)):
            raw = sfr @ integral
            total, outside = raw.sum(axis=1), sfr @ outside_integral
            valid = total > 0
            q[valid, d] = raw[valid] / total[valid, None]
            event[:, d] = total
            tail[:, d] = np.divide(outside, total + outside,
                                   out=np.zeros_like(total), where=(total + outside) > 0)
        return q, event, tail

def _load_grid(path, sed):
    with np.load(path, allow_pickle=False) as source:
        grid = {k: source[k].copy() for k in source.files}
    required = ("age_Gyr", "age_lower_Gyr", "age_upper_Gyr", "age_width_years", "live_frac_grid")
    if any(k not in grid for k in required):
        raise ValueError("Native history_grid.npz missing age edges or live fractions")
    if (not np.array_equal(grid["age_Gyr"] * 1e9, sed["age_year"])
            and not np.allclose(grid["age_Gyr"] * 1e9, sed["age_year"], rtol=2e-16, atol=0)):
        raise ValueError("Native history age centers do not align with exported SFH")
    if not np.array_equal(grid["age_width_years"], sed["age_width_year"]):
        raise ValueError("Native history widths do not align with exported SFH")
    count = len(sed["age_year"])
    if any(np.shape(grid[k]) != (count,) for k in required[:-1]):
        raise ValueError("Native history grid does not cover all original age cells")
    live = grid["live_frac_grid"]
    if (live.shape != (len(sed["metallicity_nodes"]), len(sed["histogram_edge_index"]) - 1)
            or not np.isfinite(live).all() or np.any(live < 0)):
        raise ValueError("Native SSP live-fraction grid is incompatible")
    selected = np.flatnonzero(grid["age_width_years"] > 0)
    excluded = np.flatnonzero(grid["age_width_years"] <= 0)
    return grid, selected, excluded

def _surviving_mass(full_mass, theta, sed, grid, family):
    n = 5 if family == "delayed" else 6
    metal_column = 2 if family == "delayed" else 1
    metallicity = np.stack((theta[:, metal_column], theta[:, n + metal_column]), axis=1)
    nodes = sed["metallicity_nodes"]
    high = np.clip(np.searchsorted(nodes, metallicity, side="left"), 1, len(nodes) - 1)
    low = high - 1
    fraction = (metallicity - nodes[low]) / (nodes[high] - nodes[low])
    fraction = np.where(metallicity <= nodes[0], 0., np.where(metallicity >= nodes[-1], 1., fraction))
    live = grid["live_frac_grid"][low] * (1. - fraction[..., None])
    live += grid["live_frac_grid"][high] * fraction[..., None]
    cumulative = np.concatenate((np.zeros(full_mass.shape[:2] + (1,)),
                                  np.cumsum(full_mass, axis=2)), axis=2)
    bins = cumulative[:, :, sed["histogram_edge_index"]]
    ssp = np.diff(bins, axis=2)
    return np.sum(live * ssp, axis=2)

def _physical_values(full_mass, theta, sed, grid, selected, family):
    mass = full_mass[:, :, selected]
    global_mass = mass.sum(axis=1)
    three = np.concatenate((mass, global_mass[:, None, :]), axis=1)
    total = three.sum(axis=2)
    surviving = _surviving_mass(full_mass, theta, sed, grid, family)
    surviving = np.concatenate((surviving, surviving.sum(axis=1)[:, None]), axis=1)
    mwa = np.sum(three * grid["age_Gyr"][selected][None, None, :], axis=2) / total
    recent = three[:, :, sed["age_year"][selected] < .3e9].sum(axis=2) / total
    values = np.stack((np.log10(total), np.log10(surviving), mwa, recent), axis=-1)
    return three, values
