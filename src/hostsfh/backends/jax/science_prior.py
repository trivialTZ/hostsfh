"""Exact-prior JAX adapter for the native two-zone science population model.

Export reads only model metadata and uses SciPy once for native truncated-t
CDF constants. ``transform(cube, arrays, family)`` has numeric runtime arrays
and no BAGPIPES dependency. Family is a static JIT argument. This module does
not profile masses, couple zones or change the physical prior.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np

VERSION = "SCIENCE_SPATIAL_NATIVE_PRIOR_JAX_20261013_V1"
DELAYED_ORDER = ("delayed:age", "delayed:massformed", "delayed:metallicity",
                 "delayed:tau", "dust:Av")
CONTINUITY_ORDER = ("continuity:massformed", "continuity:metallicity", "dust:Av",
                    "continuity:dsfr1", "continuity:dsfr2", "continuity:dsfr3")
KINEMATIC_ORDER = ("shared_stellar_velocity_kms", "shared_stellar_sigma_kms")


def _zone_definition(zone, family):
    order = DELAYED_ORDER if family == "delayed" else CONTINUITY_ORDER
    definition = zone.prior_definition
    if (zone.family != family or tuple(zone.order) != order
            or tuple(definition["parameter_order"]) != order):
        raise ValueError("Native zone family/parameter ordering differs")
    specs = deepcopy(definition["specs"])
    hyper = deepcopy(definition["hyper_parameters"])
    if specs != list(map(list, zone.specs)) or len(specs) != len(order) or len(hyper) != len(order):
        raise ValueError("Native zone prior metadata and active specs differ")
    expected = ([[None, None, "uniform"], [6., 13., "uniform"],
                 [.05, 2.5, "log_10"], [.1, 15., "log_10"], [0., 3., "uniform"]]
                if family == "delayed" else
                [[6., 13., "uniform"], [.05, 2.5, "log_10"], [0., 3., "uniform"]]
                + [[-3., 3., "student_t"] for _ in range(3)])
    for i, (spec, wanted, settings) in enumerate(zip(specs, expected, hyper)):
        if (len(spec) != 3 or not np.isfinite(spec[:2]).all() or spec[0] >= spec[1]
                or spec[2] != wanted[2]):
            raise ValueError("Native prior requires finite ordered supported bounds")
        if family == "delayed" and i == 0:
            cosmic = float(zone.universe_age_gyr)
            if (not np.isfinite(cosmic) or spec[0] != .1
                    or not .1 < spec[1] <= min(13.8, cosmic)+.001):
                raise ValueError("Delayed age support differs from the native cosmic-age prior")
        elif list(spec) != wanted:
            raise ValueError("Frozen native science prior changed")
        if spec[2] == "student_t":
            if (set(settings) != {"df", "loc", "scale"}
                    or any(float(settings[k]) != value for k, value in
                           (("df", 2.), ("loc", 0.), ("scale", .3)))):
                raise ValueError("Continuity prior requires native df2/loc0/scale0.3")
        elif settings != {}:
            raise ValueError("Unexpected native uniform/log10 hyperparameters")
    edges = definition.get("bin_edges_myr")
    if family == "continuity4":
        edges = np.asarray(edges, dtype=np.float64)
        if (edges.shape != (5,) or not np.isfinite(edges).all()
                or np.any(np.diff(edges) <= 0)):
            raise ValueError("Native continuity4 bin metadata requires increasing five edges")
        edges = edges.tolist()
    elif edges is not None:
        raise ValueError("Delayed model must not carry continuity bin metadata")
    return dict(parameter_order=list(order), specs=specs, hyper_parameters=hyper,
                bin_edges_myr=edges)


def export_prior(model):
    """Return ``{'arrays': numeric pytree, 'metadata': JSON-compatible dict}``.

    Native sampled order is inner then outer then velocity/sigma: delayed has
    12 coordinates (five per zone), continuity4 has 14 (six per zone). Each
    zone is independent and retains its own actual exported age/bin metadata.
    """
    from scipy.stats import t

    family = model.inner.family
    if family not in ("delayed", "continuity4"):
        raise ValueError("Only native delayed and continuity4 science families supported")
    inner = _zone_definition(model.inner, family)
    outer = _zone_definition(model.outer, family)
    n = len(inner["parameter_order"])
    order = (["I:"+x for x in inner["parameter_order"]]
             + ["O:"+x for x in outer["parameter_order"]] + list(KINEMATIC_ORDER))
    if model.nphysical != n or tuple(model.order) != tuple(order):
        raise ValueError("Two-zone sampled ordering differs from the native source")
    kinematic = [[-500., 500., "uniform"], [0., 400., "uniform"]]
    if list(map(list, model.base.forward.kinematic_prior)) != kinematic:
        raise ValueError("Shared native kinematic prior changed")
    specs = inner["specs"]+outer["specs"]+kinematic
    hyper = inner["hyper_parameters"]+outer["hyper_parameters"]+[{}, {}]
    bounds = np.asarray([s[:2] for s in specs], dtype=np.float64)
    interpolation = bounds.copy()
    kind = np.asarray([{"uniform": 0., "log_10": 1., "student_t": 2.}[s[2]]
                       for s in specs], dtype=np.float64)
    interpolation[kind == 1.] = np.log10(bounds[kind == 1.])
    # Safe constants for unused non-t columns keep all traced branches finite.
    loc_scale = np.tile([0., 1.], (len(specs), 1)).astype(np.float64)
    cdf = np.tile([.25, .75], (len(specs), 1)).astype(np.float64)
    for i, settings in enumerate(hyper):
        if kind[i] == 2.:
            loc_scale[i] = [settings["loc"], settings["scale"]]
            cdf[i] = t.cdf(bounds[i], settings["df"], loc=settings["loc"],
                           scale=settings["scale"])
            if not 0. < cdf[i, 0] < cdf[i, 1] < 1.:
                raise ValueError("Truncated Student-t CDF bounds require interior support")
    arrays = dict(interpolation_bounds=interpolation, physical_bounds=bounds,
                  kind=kind, student_loc_scale=loc_scale, student_cdf_bounds=cdf)
    return dict(arrays=arrays, metadata=dict(version=VERSION, family=family,
        n_dim=len(order), nphysical=n, sampled_parameter_order=order,
        inner=inner, outer=outer, shared_kinematics=kinematic,
        student_inverse="Analytic df2 inverse with native SciPy CDF endpoints",
        mass_semantics="Original sampled log10 formed Msun; no profiling",
        zone_prior_relation="Independent native inner and outer priors"))


def transform(cube, arrays, family):
    """Map [D] or [N,D] valid cubes to native physical sampled coordinates.

    Use ``jax.jit(transform, static_argnames=('family',))``. Prior constants
    remain runtime arguments; this graph makes no SciPy/model call. Invalid
    cube rows return NaNs, while the CPU native transform raises. No clipping
    of cube endpoints or bounded Student-t values is applied.
    """
    import jax
    import jax.numpy as jnp

    if not jax.config.x64_enabled:
        raise RuntimeError("Enable JAX float64 before science prior transformation")
    if family not in ("delayed", "continuity4"):
        raise ValueError("family must be delayed or continuity4")
    dim = 12 if family == "delayed" else 14
    u = jnp.asarray(cube, dtype=jnp.float64)
    scalar = u.ndim == 1
    if scalar:
        u = u[None, :]
    if u.ndim != 2 or u.shape[1] != dim:
        raise ValueError(f"Expected native {family} cube [N,{dim}] or [{dim}]")
    a = {key: jnp.asarray(value, dtype=jnp.float64) for key, value in arrays.items()}
    if (a["interpolation_bounds"].shape != (dim, 2) or a["kind"].shape != (dim,)
            or a["student_loc_scale"].shape != (dim, 2)
            or a["student_cdf_bounds"].shape != (dim, 2)):
        raise ValueError("Prior array shapes differ from the selected native family")
    valid = jnp.all(jnp.isfinite(u) & (u >= 0.) & (u <= 1.), axis=1)
    u = jnp.where(valid[:, None], u, .5)
    bounds = a["interpolation_bounds"]
    linear = bounds[:, 0]+u*(bounds[:, 1]-bounds[:, 0])
    # Non-log columns must not exponentiate e.g. velocity=500 in unused arms.
    logarithmic = 10.**jnp.where(a["kind"] == 1., linear, 0.)
    cdf = a["student_cdf_bounds"]
    probability = cdf[:, 0]+u*(cdf[:, 1]-cdf[:, 0])
    loc_scale = a["student_loc_scale"]
    student = (loc_scale[:, 0]+loc_scale[:, 1]*(2.*probability-1.)
               / jnp.sqrt(2.*probability*(1.-probability)))
    theta = jnp.where(a["kind"] == 1., logarithmic, linear)
    theta = jnp.where(a["kind"] == 2., student, theta)
    theta = jnp.where(valid[:, None], theta, jnp.nan)
    return theta[0] if scalar else theta
