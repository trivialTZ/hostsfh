"""Histories and supernova delay times of a finished fit (``hostsfh export``).

Every weighted row of ``posterior.npz`` is used. The histories are rebuilt from the parameters in
batches and never stored, so memory does not grow with their number of age cells. The numbers are
the same as from

    kernels = hostsfh.convolve(load_fit_sfh(fit).with_global(), ...)
    kernels.mean(...), kernels.summary(...)

for both averages over the posterior, "event" and "host"; see :class:`hostsfh.EventKernels` for
their meaning. In the arrays of ``EVENT_SUMMARY.npz`` the names of the first kind start with
``event_weighted_``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import warnings

import numpy as np

import hostsfh
from hostsfh.events import (
    CONDITIONINGS, EventKernels, convolve, dtd_label, few_draws_message, _check_dtds, _delay_edges)
from hostsfh.io import _move_into_place, _new_target, _temporary
from hostsfh.posterior import (held_mixture, weighted_covariance, weighted_moments,
                               weighted_quantiles)
from hostsfh.sfh import SFHPosterior
from ._files import json_ready, write_json
from .load import check_likelihood, open_fit, read_posterior, zone_names
from .products import (PHYSICAL_ORDER, YOUNG_GYR, DelayResponse, delay_arrays, functional_order,
                       load_age_grid)
from .quality import fit_quality, quality_messages

PROBS = (.16, .5, .84)
_PREFIX = {"host": "", "event": "event_weighted_"}
NOTES = dict(
    event="Averages for a galaxy that was selected because a supernova was seen in it: histories "
          "are weighted by posterior weight times event rate. In EVENT_SUMMARY.npz: the arrays "
          "whose names start with event_weighted_",
    host="Averages for a galaxy that was selected without regard to supernovae: histories are "
         "weighted by posterior weight alone",
    zones="'global' is the sum of the other zones, made row by row before the delay distribution",
    bins="mean_Q is the probability of each delay bin given a delay inside the bins",
    functionals="All other delay statistics cover all delays, also those outside the bins",
    uncertainty="_draws and between_history: how well the number is known for this galaxy. "
                "delay_quantiles_gyr and total: where a single supernova falls. The uncertainty of "
                "the DTD is in neither",
    undefined="NaN (null in JSON) where rows of positive weight have no supernovae, so that the "
              "'host' average of the delay does not exist. rate_per_year always exists: such rows "
              "have the rate 0",
    physical="log10 of the formed mass and of the mass in stars that are still alive, without "
             "white dwarfs, neutron stars and black holes (Msun), mass-weighted age (Gyr), "
             "fraction of the mass formed in age cells centred below 0.3 Gyr",
    parameters="Sampled parameters under the posterior weight alone. age and tau in Gyr, "
               "massformed in log10 Msun, metallicity in solar units (Z = 0.02 in 'hostsfh "
               "prepare'), Av in mag, dsfr in dex (ratio of the star-formation rates of adjacent "
               "age bins), velocities in km/s",
    quality="The model of highest likelihood against the fitted bands, in microJy. pull = "
            "(observed - model) / error; the error includes the relative error of the model",
    held="Bands left out of the fit. difference_sigma = (observed - predictive_mean) / "
         "predictive_sd; the latter includes the error of the measurement")


@dataclass(frozen=True, eq=False)
class _Setup:
    """What is averaged: axes and labels of all results."""
    zones: tuple
    dtds: tuple
    edges: np.ndarray
    grid: object
    delays: dict
    functionals: tuple
    log_weight: np.ndarray
    held: dict
    host_id: str
    imf: str


def export_fit(fit, out, *, delay_edges_gyr, dtds, response=None, bundle=None, family=None,
               chunk=128, memory_cap_bytes=64*1024**2, report=None, **paths):
    """Write the histories and delay distributions of a finished fit to a new folder.

    Parameters
    ----------
    fit : str or Path
        Folder written by ``hostsfh fit``.
    out : str or Path
        New folder. It appears when everything has been written; a failed export leaves nothing.
    delay_edges_gyr : array (bin + 1,)
        Edges of the delay bins in Gyr.
    dtds : sequence of DTDs
        As for :func:`hostsfh.convolve`.
    response : dict or hostsfh.inference.products.DelayResponse, optional
        One more function of delay to average, see that class for the keys.
    bundle : str or Path, optional
        Folder of the prepared host, if it has moved since the fit.
    family : {"delayed", "continuity4"}, optional
        Refuse a fit of the other family.
    chunk : int
        Posterior rows per batch.
    memory_cap_bytes : int
        Arrays with one entry per row that are larger than this are kept on disk while working.
    report : callable, optional
        Receives one line of text per progress update.
    **paths
        Single files, see :func:`hostsfh.inference.load.open_fit`.

    Returns
    -------
    dict
        The content of ``SUMMARY.json``.
    """
    started = time.perf_counter()
    if chunk < 1 or memory_cap_bytes < 0:
        raise ValueError(f"chunk must be 1 or larger and memory_cap_bytes 0 or larger, got "
                         f"{chunk} and {memory_cap_bytes}")
    out = _new_target(out)
    edges, dtds = _delay_edges(delay_edges_gyr), _check_dtds(dtds)
    if isinstance(response, dict):
        response = DelayResponse(response)
    files = open_fit(fit, bundle=bundle, family=family, **paths)
    posterior = read_posterior(files)
    setup, context = _prepare(files, posterior, edges, dtds, response)
    quality = fit_quality(*posterior, context, files.model, files.family)
    for text, is_warning in quality_messages(
            quality, files.result.get("native_numerical_targets_reached")):
        if is_warning:
            warnings.warn(text, stacklevel=2)
    from . import kernel  # noqa: F401 (loads JAX, which can take long; counted as set-up)
    timing = dict(setup_seconds=time.perf_counter()-started)
    # Everything is written to a folder beside ``out`` and renamed at the end.
    temporary = _temporary(out)
    temporary.mkdir()
    try:
        rows = _row_arrays(temporary/"working", setup, memory_cap_bytes)
        sums, difference = _stream(files, posterior, context, setup, rows, chunk, timing,
                                   report or (lambda text: None))
        begin = time.perf_counter()
        arrays, table, probability = delay_results(setup, sums, rows)
        summary = _summary(files, setup, posterior[0], rows, table, probability, quality)
        summary["posterior"]["largest_likelihood_difference"] = difference
        timing["average_seconds"] = time.perf_counter()-begin
        begin = time.perf_counter()
        _write_arrays(temporary, setup, sums, rows, arrays, summary["held"])
        write_json(temporary/"METADATA.json", _metadata(files, setup, response))
        del rows  # Closes the working files.
        shutil.rmtree(temporary/"working", ignore_errors=True)
        timing.update(save_seconds=time.perf_counter()-begin,
                      total_seconds=time.perf_counter()-started)
        summary = json_ready(dict(summary, timing=timing))
        write_json(temporary/"SUMMARY.json", summary)
        _move_into_place(temporary, out)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return summary


def _prepare(files, posterior, edges, dtds, response):
    """Load the prepared host, check it against the fit, and compute all DTD integrals."""
    from hostsfh.backends.jax.array_bundle import check_context, load_tree
    context = load_tree(files.context)
    layout, n_dim = check_context(context), posterior[0].shape[1]
    if (layout["family"], layout["n_dim"]) != (files.family, n_dim):
        raise ValueError(f"{files.context} is for {layout['family']} with {layout['n_dim']} "
                         f"parameters, the fit for {files.family} with {n_dim}")
    zones = zone_names(files, layout["zones"])
    grid = load_age_grid(files.history_grid, context["sed"])
    return _Setup(
        zones=zones+(("global",) if len(zones) > 1 else ()), dtds=dtds, edges=edges, grid=grid,
        delays=delay_arrays(dtds, grid, edges, response), functionals=functional_order(response),
        log_weight=posterior[1], held=_held_bands(files, context["likelihood"]["photometry"]),
        host_id=files.host_id, imf=str(files.model.get("imf") or "")), context


def _held_bands(files, photometry):
    """Names of the fitted and of the held bands, and the data of the latter."""
    if not np.all(photometry["fit_mask"]) or not np.all(photometry["held_mask"]):
        raise ValueError(f"{files.context} has empty photometry slots; export needs the prepared "
                         "host without them")
    bands = [band["band"] for band in (files.model.get("model") or {}).get("passbands", [])]
    if len(bands) != len(photometry["observed"]):
        raise ValueError(f"MODEL.json lists {len(bands)} passbands, the prepared host has "
                         f"{len(photometry['observed'])}")
    order = [bands[i] for i in photometry["held_index"]]
    if list(files.model.get("held_observables") or []) != order:
        raise ValueError(f"held_observables in MODEL.json is "
                         f"{files.model.get('held_observables')}, but the prepared host leaves "
                         f"out {order}")
    return dict(order=order, observed=np.asarray(photometry["observed"])[photometry["held_index"]],
                fitted=[bands[i] for i in photometry["fit_index"]])


def _row_arrays(folder, setup, memory_cap_bytes):
    """Arrays with one entry per posterior row, in memory or, if large, in files of ``folder``."""
    held, pairs = len(setup.held["order"]), (len(setup.zones), len(setup.dtds))
    shapes = dict(physical=(pairs[0], len(PHYSICAL_ORDER)),
                  functional=(*pairs, len(setup.functionals)), held_mean=(held,),
                  held_covariance=(held, held), held_score=())
    for name in ("inside", "outside", "mean_delay", "median_delay", "delay_sd"):
        shapes[name] = pairs
    arrays = {}
    for name, shape in shapes.items():
        shape = (len(setup.log_weight), *shape)
        size = 8*np.prod(shape)
        if size <= memory_cap_bytes or not size:
            arrays[name] = np.empty(shape)
        else:
            folder.mkdir(exist_ok=True)
            arrays[name] = np.lib.format.open_memmap(folder/f"{name}.npy", mode="w+", dtype=float,
                                                     shape=shape)
    return arrays


def _stream(files, posterior, context, setup, rows, chunk, timing, report):
    """Send all rows through the compiled step.

    Fills ``rows`` and ``timing``; returns the sums of :func:`hostsfh.inference.kernel.process`
    and the largest difference between recomputed and recorded ln L.
    """
    import jax
    import jax.numpy as jnp
    from .kernel import empty_sums, process
    begin = time.perf_counter()
    theta, all_log_weight, log_likelihood = posterior
    n, weight, chunk = len(theta), np.exp(all_log_weight), min(chunk, len(theta))
    grid = {name: getattr(setup.grid, name) for name in ("cells", "empty_cells", "age_gyr",
                                                         "width_gyr", "live_fraction")}
    # Of the products of two functions only the first, log10(delay) squared, is needed per row.
    delays = dict(setup.delays, moments=setup.delays["moments"][:, :, :3+len(setup.functionals)])
    context, grid, delays = jax.device_put((context, grid, delays))
    sums = empty_sums(len(setup.zones), len(setup.dtds), len(setup.edges)-1, len(grid["cells"]))
    step = process.lower(jnp.asarray(theta[:chunk]), jnp.zeros(chunk), context, grid, delays,
                         sums, files.family).compile()
    timing["compile_seconds"] = time.perf_counter()-begin
    begin = last = time.perf_counter()
    largest = 0.
    for start in range(0, n, chunk):
        stop = min(start+chunk, n)
        # The last batch is filled up with copies of the last row that have no weight.
        index = np.minimum(np.arange(start, start+chunk), n-1)
        log_weight = np.where(np.arange(start, start+chunk) < n, all_log_weight[index], -np.inf)
        sums, batch = step(jnp.asarray(theta[index]), jnp.asarray(log_weight), context, grid,
                           delays, sums)
        batch = {name: np.asarray(value)[:stop-start] for name, value in batch.items()}
        largest = max(largest, check_likelihood(batch["log_likelihood"],
                                                log_likelihood[start:stop], weight[start:stop],
                                                files.context))
        good = batch["valid"] & np.isfinite(batch["physical"]).all(axis=(1, 2))
        if not good[weight[start:stop] > 0].all():
            raise ValueError(f"some of the rows {start} to {stop-1} of {files.posterior} have "
                             "positive weight but no valid star-formation history")
        for name, array in rows.items():
            array[start:stop] = batch[name]
        if time.perf_counter()-last > 10.:
            last = time.perf_counter()
            report(f"{stop} of {n} posterior rows after {last-begin:.0f} s")
    sums = jax.device_get(sums)
    timing["stream_seconds"] = time.perf_counter()-begin
    return sums, largest


def delay_results(setup, sums, rows):
    """Average the delay statistics over the posterior, in both ways.

    Returns
    -------
    arrays : dict
        Content of ``EVENT_SUMMARY.npz``.
    table : dict
        For "event" and "host", a list over zones of lists over DTDs of dictionaries with the keys
        of :meth:`hostsfh.EventKernels.summary`.
    zone_probability : dict or None
        See :meth:`hostsfh.EventKernels.zone_probability`.
    """
    # The event rates decide the weights; EventKernels holds the rules for both averages.
    inside, outside = np.asarray(rows["inside"]), np.asarray(rows["outside"])
    total = inside+outside
    fraction = np.divide(outside, total, out=np.full(total.shape, np.nan), where=total > 0)
    rates = EventKernels(np.empty((*inside.shape, 0)), inside, fraction, setup.edges,
                         setup.log_weight, setup.zones, setup.dtds, setup.host_id, outside)
    # The averaged delay distribution is that of one effective history (Msun per cell).
    mixtures = dict(host=sums["host_mixture"]*setup.grid.width_gyr,
                    event=np.repeat(sums["mass"]["mean"][:, None], len(setup.dtds), axis=1))
    arrays, table = _joint_covariances(setup, rows, rates), {}
    for conditioning, prefix in _PREFIX.items():
        weight = rates._draw_weights(conditioning, "nan", all_delays=True)
        with np.errstate(invalid="ignore"):
            ess = 1./np.sum(weight**2, axis=0)
        results = dict(zip(("mean_Q", "mean_Q_history_covariance"),
                           _bin_moments(sums[conditioning], rates, conditioning)),
                       outside_grid_fraction=rates.outside_fraction(conditioning=conditioning),
                       ESS=ess, **_functional_moments(setup, rows, weight, mixtures[conditioning]))
        arrays.update({f"{prefix}{zone}_{name}": value[z] for name, value in results.items()
                       for z, zone in enumerate(setup.zones)})
        table[conditioning] = [[
            dict(_table_row(setup, rows, total, z, d, mixtures[conditioning][z, d],
                            weight[:, z, d], conditioning),
                 conditioning=conditioning, ess=ess[z, d],
                 outside_grid_fraction=results["outside_grid_fraction"][z, d])
            for d in range(len(setup.dtds))] for z in range(len(setup.zones))]
    _warn(rates, ess, arrays["posterior_ESS"])
    probability = rates.zone_probability() if len(setup.zones) > 1 else None
    return arrays, table, probability


def _bin_moments(state, rates, conditioning):
    """Mean and covariance of the bin probabilities, NaN where the average is undefined."""
    norm = state["weight"][..., None, None]
    mean, covariance = np.array(state["mean"]), state["squares"]/np.where(norm > 0, norm, 1.)
    undefined = np.isnan(rates._draw_weights(conditioning, "nan")).any(axis=0)
    mean[undefined], covariance[undefined] = np.nan, np.nan
    return mean, covariance


def _functional_moments(setup, rows, weight, mixture):
    """Moments of the functions of delay, arrays (zone, D, ...).

    The total covariance is that of the delays of single supernovae; the part between histories
    is the uncertainty of the means. Both are NaN where the average is undefined.
    """
    zones, dtds, count = len(setup.zones), len(setup.dtds), len(setup.functionals)
    square = (zones, dtds, count, count)
    mean, quantiles = np.full(square[:3], np.nan), np.full((*square[:3], len(PROBS)), np.nan)
    between, total = np.full(square, np.nan), np.full(square, np.nan)
    for z, d in np.argwhere(np.isfinite(weight).all(axis=0)):
        used = weight[:, z, d] > 0
        w, values = weight[used, z, d], rows["functional"][used, z, d]
        mean[z, d] = w @ values
        quantiles[z, d] = weighted_quantiles(values, w, PROBS)
        deviation = values-mean[z, d]
        between[z, d] = (deviation*w[:, None]).T @ deviation
        integrals = mixture[z, d]/setup.grid.width_gyr @ setup.delays["moments"][:, d]
        total[z, d] = (integrals[2+count:].reshape(count, count)/integrals[0]
                       - np.outer(mean[z, d], mean[z, d]))
    return dict(functional_mean=mean, functional_q16_q50_q84=quantiles,
                functional_within_event_covariance=total-between,
                functional_between_history_covariance=between, functional_total_covariance=total)


def _table_row(setup, rows, total, z, d, mixture, weight, conditioning):
    """Summary of one zone and DTD, with the keys of :meth:`hostsfh.EventKernels.summary`."""
    defined, dtd = bool(np.isfinite(weight).all()), setup.dtds[d]
    history = SFHPosterior((mixture if defined else 0.*mixture)[None, None], setup.grid.lower_gyr,
                           setup.grid.upper_gyr, [0.], (setup.zones[z],), setup.host_id, setup.imf)
    # One history, the average: its own statistics are those of the averaged distribution.
    row = convolve(history, delay_edges_gyr=setup.edges, dtds=[dtd]).summary(
        conditioning="host", young_gyr=YOUNG_GYR, probs=PROBS, on_undefined="nan")[0]
    per_row = dict(median_delay_gyr=rows["median_delay"][:, z, d],
                   mean_delay_gyr=rows["mean_delay"][:, z, d],
                   mean_log10_delay=rows["functional"][:, z, d, 0],
                   young_fraction=rows["functional"][:, z, d, 1])
    if len(setup.functionals) > 2:
        name, values, used = setup.functionals[2], rows["functional"][:, z, d, 2], weight > 0
        row[name] = weight[used] @ values[used] if defined else np.nan
        per_row[name] = values
    for name, values in per_row.items():
        row[name+"_draws"] = (weighted_quantiles(values, weight, PROBS) if defined
                              else np.full(len(PROBS), np.nan))
    prior = np.exp(setup.log_weight)
    if dtd.rate_at_1gyr is not None:
        # Rows without supernovae have no delay, but they do have a rate: zero.
        rate = dtd.rate_at_1gyr*total[:, z, d]
        rate_weight = weight if conditioning == "event" and defined else prior
        row.update(rate_per_year=rate_weight @ rate,
                   rate_per_year_draws=weighted_quantiles(rate, rate_weight, PROBS))
    row.update(ess_unweighted=1./np.sum(prior**2),
               draws_without_events=int(np.sum((total[:, z, d] == 0) & (prior > 0))))
    return row


def _joint_covariances(setup, rows, rates):
    """Posterior covariances across zones and DTDs, under the posterior weight alone."""
    n, zones, dtds, count = rows["functional"].shape
    undefined = np.isnan(rates._draw_weights("host", "nan", all_delays=True)).any(axis=0)
    values = np.where(undefined[:, :, None], 0., rows["functional"])
    joint = weighted_covariance(values, setup.log_weight)
    blank = np.repeat(undefined.ravel(), count)
    joint[blank], joint[:, blank] = np.nan, np.nan
    size = dtds*count
    blocks = {f"{zone}_between_history_cross_DTD_covariance":
              joint[z*size:(z+1)*size, z*size:(z+1)*size] for z, zone in enumerate(setup.zones)}
    return dict(blocks, joint_event_functional_covariance=joint,
                joint_physical_covariance=weighted_covariance(rows["physical"], setup.log_weight),
                posterior_ESS=np.array(1./np.sum(np.exp(2.*setup.log_weight))))


def _warn(rates, event_ess, unweighted):
    """Point out averages that do not exist or rest on few rows."""
    used = (np.exp(rates.log_weight) > 0)[:, None, None]
    none_inside = used & ~(rates.relative_event_weight > 0)
    none_at_all = none_inside & ~(rates.outside_event_weight > 0)
    for z, d in np.argwhere(none_inside.any(axis=0)):
        empty, where, what = none_at_all, "at all", "the 'host' averages of the delay are"
        if not none_at_all[:, z, d].any():
            empty, where, what = none_inside, "in the delay bins", "the 'host' mean of the bins is"
        warnings.warn(f"zone {rates.zones[z]!r}, DTD {dtd_label(rates.dtds[d])!r}: "
                      f"{empty[:, z, d].sum()} posterior rows have no supernovae {where}, so "
                      f"{what} undefined there; the 'event' averages are not affected",
                      stacklevel=4)
    text = few_draws_message(event_ess, unweighted, len(rates.log_weight))
    if text:
        warnings.warn(text, stacklevel=4)


def _summary(files, setup, theta, rows, table, probability, quality):
    """Content of ``SUMMARY.json``, without the timing."""
    result, log_weight = files.result, setup.log_weight
    physical = weighted_moments(rows["physical"], log_weight)
    parameters = weighted_moments(theta, log_weight)
    held = None
    if setup.held["order"]:
        held = held_mixture(rows["held_mean"], rows["held_covariance"], rows["held_score"],
                            log_weight)
        sd = np.sqrt(np.diag(held["predictive_covariance"]))
        held = dict(held, **setup.held, predictive_sd=sd,
                    difference_sigma=(setup.held["observed"]-held["predictive_mean"])/sd)
    return dict(
        version=hostsfh.__version__, host=files.host_id or None, family=files.family,
        seed=files.status["settings"].get("seed"), zone_order=setup.zones,
        dtds=[dtd.to_dict() for dtd in setup.dtds], delay_edges_gyr=setup.edges,
        posterior=dict(
            rows=len(log_weight), weight_ESS=1./np.sum(np.exp(2.*log_weight)),
            targets_reached=result.get("native_numerical_targets_reached"),
            **{name: result.get(name) for name in ("explored", "n_like", "n_eff",
                                                   "log_evidence")}),
        quality=quality,
        parameters={name: {key: values[k] for key, values in parameters.items()}
                    for k, name in enumerate(files.model["sampled_parameter_order"])},
        zones={zone: dict(
            physical={name: {key: values[z, k] for key, values in physical.items()}
                      for k, name in enumerate(PHYSICAL_ORDER)},
            delay_times={conditioning: table[conditioning][z] for conditioning in CONDITIONINGS})
            for z, zone in enumerate(setup.zones)},
        zone_probability=probability, held=held, notes=NOTES,
        folders=dict(fit=files.folder.resolve(), bundle=files.context.resolve().parent),
        environment={name: importlib.metadata.version(name) for name in ("numpy", "scipy",
                                                                        "jax")})


def _metadata(files, setup, response):
    """Content of ``METADATA.json``: all inputs and the definitions of the arrays."""
    return dict(
        model=files.model, reference=files.reference, fit_status=files.status,
        zone_order=setup.zones, dtds=[dtd.to_dict() for dtd in setup.dtds],
        delay_edges_gyr=setup.edges, physical_order=PHYSICAL_ORDER,
        functional_order=setup.functionals,
        response=response.definition if response is not None else None, notes=NOTES,
        rows="Row n of every array named ..._per_history belongs to row n of posterior.npz",
        histories="hostsfh.inference.load_fit_sfh(fit) returns the history of every row")


def _write_arrays(folder, setup, sums, rows, arrays, held):
    """Write the NPZ files, uncompressed: random digits do not get smaller, only slower."""
    grid, log_weight, mass = setup.grid, setup.log_weight, sums["mass"]
    labels = dict(zone_order=np.array(setup.zones),
                  dtd_labels=np.array([dtd_label(dtd) for dtd in setup.dtds]),
                  functional_order=np.array(setup.functionals))
    with np.errstate(divide="ignore"):
        log_rates = {name: np.log(rows[key]) for name, key in (
            ("log_relative_event_weight_per_history", "inside"),
            ("log_outside_event_weight_per_history", "outside"))}
    np.savez(folder/"FUNCTIONALS_PER_HISTORY.npz", original_row_count=np.array(len(log_weight)),
             log_weight=log_weight, physical_per_history=rows["physical"],
             functional_per_history=rows["functional"],
             log10_delay_sd_per_history=rows["delay_sd"],
             mean_delay_gyr_per_history=rows["mean_delay"],
             median_delay_gyr_per_history=rows["median_delay"], **log_rates, **labels,
             physical_order=np.array(PHYSICAL_ORDER))
    np.savez(folder/"SFH_SUMMARY.npz", age_Gyr=grid.age_gyr, age_lower_Gyr=grid.lower_gyr,
             age_upper_Gyr=grid.upper_gyr, age_width_years=grid.width_gyr*1e9,
             original_age_cell=grid.cells, excluded_zero_padding_cells=grid.empty_cells,
             mean_formed_mass_per_age_cell=mass["mean"],
             sd_formed_mass_per_age_cell=np.sqrt(mass["squares"]/mass["weight"][:, None]),
             zone_order=labels["zone_order"])
    np.savez(folder/"EVENT_SUMMARY.npz", delay_edges_gyr=setup.edges,
             u_log10_delay_gyr=.5*np.log10(setup.edges[:-1]*setup.edges[1:]), **labels, **arrays)
    if held:
        np.savez(folder/"HELD_PREDICTIONS.npz", original_row_count=np.array(len(log_weight)),
                 log_weight=log_weight, mean=rows["held_mean"], covariance=rows["held_covariance"],
                 log_score=rows["held_score"], **{key: np.asarray(held[key]) for key in (
                     "order", "observed", "predictive_mean", "predictive_covariance",
                     "joint_log_score_nat")})


# --- command line -----------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        prog="hostsfh export", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Write the star-formation histories and the supernova delay times of a fit.",
        epilog="""\
EVENTS is the JSON file of 'hostsfh events' ('hostsfh events --help' shows one). Both averages
over the posterior are always written: "event" for a galaxy in which a supernova was seen,
"host" for one chosen without regard to supernovae. "conditioning" in EVENTS, if given, only
chooses the table that is printed. The sum of two zones is always added, as "global".

files written:
  SUMMARY.json                 masses, ages and delay times of each zone, fitted parameters, best
                               model and pull of every band, prediction of bands left out
  EVENT_SUMMARY.npz            delay bins, moments and covariances of both averages
  SFH_SUMMARY.npz              mean and scatter of the formed mass in every age cell
  FUNCTIONALS_PER_HISTORY.npz  numbers and event rates of every posterior row
  HELD_PREDICTIONS.npz         predicted flux of bands left out of the fit, if any
  METADATA.json                model, settings of the fit, definitions

exit codes: 0 done (also with a warning that the fit stopped early or does not match the data),
2 wrong input, 1 crash""")
    files = parser.add_argument_group("input and output")
    files.add_argument("--fit", metavar="DIR", help="folder written by 'hostsfh fit'")
    files.add_argument("--events", metavar="EVENTS", required=True,
                       help="JSON file with delay_edges_gyr (Gyr) and dtds")
    files.add_argument("--out", metavar="DIR", required=True, help="new folder for the results")
    files.add_argument("--bundle", metavar="DIR",
                       help="folder of the prepared host (default: where it was for the fit)")
    files.add_argument("--response", metavar="FILE", help="JSON file with one more function of "
                       "delay to average, for example an expected light-curve width: name, kind "
                       "\"tabulated\", delay_gyr and value (two lists), or kind \"logistic\", "
                       "young_value, old_value, transition_gyr, steepness")
    single = parser.add_argument_group("single files that are not in these folders")
    single.add_argument("--status", metavar="FILE", help="status.json of the fit")
    single.add_argument("--posterior", metavar="FILE", help="posterior.npz of the fit")
    single.add_argument("--model", metavar="FILE", help="MODEL.json; must equal the fit's copy")
    single.add_argument("--reference", metavar="FILE",
                        help="REFERENCE.json; must equal the fit's copy")
    single.add_argument("--context", metavar="FILE", help="context.npz of the prepared host")
    single.add_argument("--history-grid", metavar="FILE",
                        help="history_grid.npz of the prepared host (default: beside the context)")
    other = parser.add_argument_group("other")
    other.add_argument("--family", choices=("delayed", "continuity4"),
                       help="stop unless the fit is of this family (default: accept both)")
    other.add_argument("--chunk", type=int, default=128, metavar="N",
                       help="posterior rows per batch (default: %(default)s)")
    other.add_argument("--memory-cap-bytes", type=int, default=64*1024**2, metavar="BYTES",
                       help="keep larger arrays on disk while working (default: %(default)s)")
    other.add_argument("--json", action="store_true",
                       help="print the content of SUMMARY.json on one line instead of the tables")
    other.add_argument("--quiet", action="store_true", help="no progress lines; warnings stay")
    return parser


def _held_table(held):
    """One line per band that was left out of the fit."""
    def number(flux):
        return f"{flux:.0f}" if abs(flux) >= 1000 else f"{flux:.3g}"

    rows = [("left out of the fit", "measured", "predicted", "+-", "difference")]
    rows += [(band, *map(number, fluxes), f"{difference:+.1f} sigma")
             for band, difference, *fluxes in zip(*(held[name] for name in (
                 "order", "difference_sigma", "observed", "predictive_mean", "predictive_sd")))]
    widths = [max(map(len, column)) for column in zip(*rows)]
    return "\n".join("  ".join([row[0].ljust(widths[0]), *map(str.rjust, row[1:], widths[1:])])
                     for row in rows)+("\nfluxes in microJy; +- includes the error of the "
                                       "measurement")


def main(argv=None):
    """Run ``hostsfh export``; return the exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.fit is None and args.status is None:
        parser.error("give the fit with --fit DIR")

    def say(text):
        print("hostsfh export: "+text, file=sys.stderr, flush=True)

    shown = set()

    def show_warning(message, category, filename, lineno, file=None, line=None):
        if str(message) not in shown:
            shown.add(str(message))
            say(f"warning: {message}")

    from hostsfh.cli import events_table, read_events_config
    config = read_events_config(args.events, conditioning_required=False)
    conditionings = (config["conditioning"],) if config["conditioning"] else CONDITIONINGS[::-1]
    response = DelayResponse.from_file(args.response) if args.response is not None else None
    fit = args.fit if args.fit is not None else Path(args.status).parent
    paths = {name: getattr(args, name) for name in ("status", "posterior", "model", "reference",
                                                    "context", "history_grid")}
    with warnings.catch_warnings():
        warnings.showwarning = show_warning
        warnings.simplefilter("always", UserWarning)
        summary = export_fit(
            fit, args.out, delay_edges_gyr=config["delay_edges_gyr"], dtds=config["dtds"],
            response=response, bundle=args.bundle, chunk=args.chunk, family=args.family,
            memory_cap_bytes=args.memory_cap_bytes, report=None if args.quiet else say, **paths)
    if args.json:
        print(json.dumps(dict(summary, out=os.path.abspath(args.out))), flush=True)
        return 0
    for conditioning in conditionings:
        table = [row for zone in summary["zones"].values()
                 for row in zone["delay_times"][conditioning]]
        print(events_table(table, summary["host"] or "", summary["posterior"]["rows"],
                           list(summary["delay_edges_gyr"]),
                           legend=conditioning == conditionings[-1])+"\n")
    for text, is_warning in quality_messages(
            summary["quality"], summary["posterior"]["targets_reached"]):
        if not is_warning:
            print(text+"\n")
    if summary["held"]:
        print(_held_table(summary["held"])+"\n")
    print(f"Written to {args.out}: SUMMARY.json (these numbers and more) and the arrays; "
          "'hostsfh export --help'\nlists the files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
