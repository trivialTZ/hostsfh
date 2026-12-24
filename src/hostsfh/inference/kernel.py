"""Compiled part of ``hostsfh export``: histories and delay statistics of posterior rows (JAX).

The histories of all rows together would fill many gigabytes. Each batch of rows is therefore
turned into histories, which are used and dropped again: a few numbers per row are returned, and
the averages over all rows of the long arrays (formed mass per age cell, probability per delay
bin) are collected in ``sums``, which stay on the device.

Axes: row, zone, D = DTD, cell = age cell, bin = delay bin. With two zones in the fit, the zone axis
has a third entry, the sum of both.
"""
from functools import partial

import jax
import jax.numpy as jnp

from hostsfh.backends.jax.science_model import evaluate_theta
from hostsfh.backends.jax.science_sed import PARAMETER_ORDER, _cumulative, _node_weights

from .products import RECENT_GYR


def empty_sums(zones, dtds, bins, cells):
    """Sums over no rows, see :func:`process`."""
    def state(*shape, covariance):
        return dict(weight=jnp.zeros(shape[:-1]), mean=jnp.zeros(shape),
                    squares=jnp.zeros(shape+shape[-1:] if covariance else shape))
    return dict(mass=state(zones, cells, covariance=False),
                host=state(zones, dtds, bins, covariance=True),
                event=state(zones, dtds, bins, covariance=True),
                host_mixture=jnp.zeros((zones, dtds, cells)))


def add_rows(state, values, weight):
    """Add rows to a weighted mean and a weighted sum of squared deviations.

    ``weight`` is (row, ...) and ``values`` (row, ..., k); each entry of the axes ``...`` has
    weights of its own. ``squares`` is (..., k, k) for a covariance or (..., k) for variances
    alone. Deviations are taken from the mean of the batch and corrected for the shift between
    the two means, so nothing is lost when the mean is much larger than the scatter.
    """
    batch = jnp.sum(weight, axis=0)
    mean = jnp.einsum("b...,b...k->...k", weight, values)
    mean = mean/jnp.where(batch > 0., batch, 1.)[..., None]
    total = state["weight"]+batch
    share = batch/jnp.where(total > 0., total, 1.)
    shift, deviation = mean-state["mean"], values-mean
    between = state["weight"]*share
    if state["squares"].ndim > state["mean"].ndim:
        squares = jnp.einsum("b...,b...i,b...j->...ij", weight, deviation, deviation)
        squares += shift[..., :, None]*shift[..., None, :]*between[..., None, None]
    else:
        squares = jnp.einsum("b...,b...k->...k", weight, deviation**2)
        squares += shift**2*between[..., None]
    return dict(weight=total, mean=state["mean"]+shift*share[..., None],
                squares=state["squares"]+squares)


def _with_total(values):
    """Append the sum of the zones, unless there is only one zone."""
    if values.shape[1] == 1:
        return values
    return jnp.concatenate((values, jnp.sum(values, axis=1, keepdims=True)), axis=1)


def physical_numbers(mass_all_cells, theta, context, grid, family):
    """Numbers named by ``products.PHYSICAL_ORDER``, array (row, zone, 4)."""
    rows, zones, _ = mass_all_cells.shape
    names, sed = PARAMETER_ORDER[family], context["sed"]
    column = [name.endswith("metallicity") for name in names].index(True)
    metallicity = theta[:, :zones*len(names)].reshape(rows*zones, len(names))[:, column]
    share = _node_weights(metallicity, sed["metallicity_nodes"])
    at_edges = _cumulative(mass_all_cells.reshape(rows*zones, -1))[:, sed["histogram_edge_index"]]
    surviving = jnp.sum((share @ grid["live_fraction"])*jnp.diff(at_edges, axis=1), axis=1)
    surviving = _with_total(surviving.reshape(rows, zones))
    mass = _with_total(mass_all_cells[:, :, grid["cells"]])
    total = jnp.sum(mass, axis=2)
    recent = jnp.where(grid["age_gyr"] < RECENT_GYR, 1., 0.)
    return jnp.stack((jnp.log10(total), jnp.log10(surviving), mass @ grid["age_gyr"]/total,
                      mass @ recent/total), axis=-1)


def median_delay(sfr, pieces):
    """Median delay in Gyr (row, zone, D) of the supernovae of each history; NaN without any."""
    def one_dtd(piece):
        events = sfr[:, :, piece["cell"]]*piece["weight"]
        cumulative = jnp.cumsum(events, axis=2)
        total = cumulative[:, :, -1:]
        k = jnp.sum(cumulative < .5*total, axis=2, keepdims=True)
        k = jnp.minimum(k, events.shape[2]-1)
        before = jnp.where(k > 0, jnp.take_along_axis(cumulative, jnp.maximum(k-1, 0), 2), 0.)
        size = jnp.take_along_axis(cumulative, k, 2)-before
        share = jnp.clip((.5*total-before)/jnp.where(size > 0., size, 1.), 0., 1.)
        median = piece["lower"][k]*jnp.exp(piece["length"][k]*_position(share, piece["slope"][k]))
        return jnp.where(total > 0., median, jnp.nan)[:, :, 0]
    return jnp.moveaxis(jax.lax.map(one_dtd, pieces), 0, 2)


def _position(share, y):
    """Position s in 0...1 at which the integral of exp(y s) has reached ``share`` of the whole."""
    small = jnp.abs(y) < 1.
    safe = jnp.where(y == 0., 1., y)
    near_flat = jnp.where(y == 0., share, jnp.log1p(share*jnp.expm1(jnp.where(small, y, 0.)))/safe)
    steep = jnp.logaddexp(jnp.log1p(-share), jnp.log(share)+y)/safe
    return jnp.clip(jnp.where(small, near_flat, steep), 0., 1.)


@partial(jax.jit, static_argnames=("family",))
def process(theta, log_weight, context, grid, delays, sums, family):
    """Evaluate a batch of posterior rows.

    Parameters
    ----------
    theta : array (row, parameter)
    log_weight : array (row,)
        Normalized log posterior weights; -inf for rows that only fill up the batch.
    context : dict
        The prepared host.
    grid : dict
        ``cells``, ``empty_cells``, ``age_gyr``, ``width_gyr`` and ``live_fraction`` of
        :class:`hostsfh.inference.products.AgeGrid`.
    delays : dict
        From :func:`hostsfh.inference.products.delay_arrays`.
    sums : dict
        ``mass``: moments of the formed mass per age cell. ``host`` and ``event``: moments of the
        delay-bin probabilities of each row, weighted by the posterior weight alone, or times the
        event rate inside the bins. ``host_mixture`` (zone, D, cell): star-formation rates, each
        history divided by its own event rate, summed with the posterior weights.

    Returns
    -------
    sums, rows : dict
        ``rows`` holds arrays (row, ...). ``inside`` and ``outside`` are relative event rates.
        Averages over delay are NaN for a history without events.
    """
    model = evaluate_theta(theta, context, family)
    formed = jnp.where(model["valid"][:, None, None], model["sfh_mass"], 0.)
    mass = _with_total(formed[:, :, grid["cells"]])
    sfr = mass/grid["width_gyr"]

    in_bins = jnp.einsum("bza,adj->bzdj", sfr, delays["inside"])
    inside = jnp.sum(in_bins, axis=3)
    outside = jnp.einsum("bza,ad->bzd", sfr, delays["outside"])
    probability = in_bins/jnp.where(inside > 0., inside, 1.)[..., None]
    moments = jnp.einsum("bza,adm->bzdm", sfr, delays["moments"])
    moments = moments[..., 1:]/moments[..., :1]  # NaN without events
    functions = moments[..., 1:]
    log_delay, log_delay_squared = functions[..., 0], functions[..., -1]

    weight = jnp.exp(log_weight)
    each = weight[:, None, None]
    total = inside+outside
    per_event = jnp.where(total > 0., each/jnp.where(total > 0., total, 1.), 0.)
    sums = dict(
        mass=add_rows(sums["mass"], mass, jnp.broadcast_to(weight[:, None], mass.shape[:2])),
        host=add_rows(sums["host"], probability, jnp.where(inside > 0., each, 0.)),
        event=add_rows(sums["event"], probability, each*inside),
        host_mixture=sums["host_mixture"]+jnp.einsum("bzd,bza->zda", per_event, sfr))
    rows = dict(
        physical=physical_numbers(formed, theta, context, grid, family),
        inside=inside, outside=outside, mean_delay=moments[..., 0],
        median_delay=median_delay(sfr, delays["pieces"]), functional=functions[..., :-1],
        delay_sd=jnp.sqrt(jnp.maximum(log_delay_squared-log_delay**2, 0.)),
        log_likelihood=model["total"], held_mean=model["held_mean"],
        held_covariance=model["held_covariance"], held_score=model["held_log_score"],
        valid=model["valid"] & ~jnp.any(formed[:, :, grid["empty_cells"]] != 0., axis=(1, 2)))
    return sums, rows
