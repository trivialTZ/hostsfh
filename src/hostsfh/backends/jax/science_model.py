"""Composable GPU stages for the existing two-zone science model.

All host arrays are runtime inputs. Both intrinsic populations use one shared
template bank, with separate physical parameter rows. Kinematic proposals can
reuse physical outputs, provided the caller keeps each cache aligned with its
exact physical state. This module performs no sampling or posterior reuse.
"""
from functools import partial
import jax
import jax.numpy as jnp
from .science_sed import evaluate_zone
from .science_prior import transform
from .science_likelihood import evaluate_likelihood


@partial(jax.jit, static_argnames=("family",))
def physical_from_theta(theta, context, family):
    theta = jnp.asarray(theta, dtype=jnp.float64)
    n = 5 if family == "delayed" else 6
    if theta.ndim != 2 or theta.shape[1] != 2*n+2:
        raise ValueError("Expected the complete native two-zone parameter batch")
    batch = theta.shape[0]
    both = jnp.concatenate((theta[:, :n], theta[:, n:2*n]), axis=0)
    zone = evaluate_zone(both, context["sed"], family)
    weights = context["likelihood"]["photometry_weights"]
    phot = zone["photometry"][:batch]*weights[None, :, 0]
    phot += zone["photometry"][batch:]*weights[None, :, 1]
    return dict(photometry=phot,
                stellar_spectra=jnp.stack((zone["stellar_spectrum"][:batch],
                                          zone["stellar_spectrum"][batch:]), axis=1),
                sfh_mass=jnp.stack((zone["sfh_mass"][:batch],zone["sfh_mass"][batch:]), axis=1),
                valid=zone["valid"][:batch] & zone["valid"][batch:])


@jax.jit
def likelihood_from_physical(physical, kinematics, likelihood_context):
    result = evaluate_likelihood(physical["photometry"], physical["stellar_spectra"],
                                 kinematics, likelihood_context)
    result = dict(result)
    result["total"] = jnp.where(physical["valid"], result["total"], -jnp.inf)
    return result


@partial(jax.jit, static_argnames=("family",))
def evaluate_theta(theta, context, family):
    physical = physical_from_theta(theta, context, family)
    likelihood = likelihood_from_physical(physical, theta[:, -2:], context["likelihood"])
    return dict(**likelihood, prediction=jnp.concatenate((physical["photometry"],
                  likelihood["spectra_loglike"]), axis=1),
                sfh_mass=physical["sfh_mass"], valid=physical["valid"])


@partial(jax.jit, static_argnames=("family",))
def evaluate_cube(cube, context, family):
    theta = transform(cube, context["prior"], family)
    return evaluate_theta(theta, context, family)


@partial(jax.jit, static_argnames=("family",))
def loglike_cube(cube, context, family):
    """Pure on-device callback; experimental particle inference is separate."""
    return evaluate_cube(cube, context, family)["total"]
