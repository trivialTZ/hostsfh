"""All-row, bounded-history-memory current-science posterior products.

The original native posterior.npz is read-only. There are no dense N x age or
N x delay-Q caches. GPU weighted block merges accumulate exact discrete SFH
and native DTD moments; only small per-row functionals/held predictions are
retained for weighted quantiles and reconstruction. Numerical reassociation
requires comparison to the existing dense exporter, not bitwise equivalence.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import struct
import time
import zipfile

import numpy as np
from scipy.special import logsumexp, expit

from .products import (EventOperator, PHYSICAL_ORDER, FUNCTIONAL_ORDER,
    ZONE_ORDER, _clean, _write_json, _load_grid, normalized_log_weights,
    validate_likelihood_rows)

VERSION = "HOSTSFH_ALL_ROW_STREAMING_PRODUCTS_20261015_V1"

from .support import validate_packaged_sampler_status, validate_recorded_posterior
from hostsfh.backends.jax import backend_directory


class PosteriorBank:
    """Read-only memmaps inside the native sampler's uncompressed numeric NPZ.

    All four members share one open source file descriptor: atomic replacement
    by a later sampler export cannot mix old/new arrays within this exporter.
    A compressed/Fortran/object archive is rejected instead of loading it all.
    """
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.stream = self.path.open("rb")
        self.archive = zipfile.ZipFile(self.stream)
        self.arrays = {}
        for key in ("cube", "theta", "log_weight", "log_likelihood"):
            info = self.archive.getinfo(key+".npy")
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Streaming requires the native ZIP_STORED posterior archive")
            with self.archive.open(info) as member:
                version = np.lib.format.read_magic(member)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(member)
                else:
                    raise ValueError("Native numeric NPY header version1/2 required")
                header_size = member.tell()
            if fortran or dtype.hasobject or dtype.kind != "f" or dtype.itemsize != 8:
                raise ValueError("Native posterior requires C-order numeric FP64 members")
            self.stream.seek(info.header_offset)
            local = self.stream.read(30)
            if local[:4] != b"PK\x03\x04":
                raise ValueError("Invalid native posterior ZIP local header")
            name_size, extra_size = struct.unpack_from("<HH", local, 26)
            offset = info.header_offset+30+name_size+extra_size+header_size
            self.arrays[key] = np.memmap(self.stream, dtype=dtype, mode="r", offset=offset,
                                        shape=shape, order="C")
        theta = self.arrays["theta"]
        if (theta.ndim != 2 or len(theta) < 1 or self.arrays["cube"].shape != theta.shape
                or any(self.arrays[k].shape != (len(theta),) for k in ("log_weight", "log_likelihood"))):
            raise ValueError("Original posterior row dimensions differ")

    def close(self):
        for value in self.arrays.values():
            value._mmap.close()
        self.archive.close()
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def exact_weighted_quantiles(values, weight):
    """Exact native stable-sort scalar quantiles, one column in RAM at a time."""
    shape = values.shape[1:]
    result = np.empty(shape+(3,))
    for index in np.ndindex(shape):
        column = np.array(values[(slice(None),)+index], dtype=np.float64)
        if not np.isfinite(column[weight > 0]).all():
            raise ValueError("Nonfinite functional on positive original posterior support")
        column[~np.isfinite(column)] = 0.
        order = np.argsort(column, kind="stable")
        ranks = np.searchsorted(np.cumsum(weight[order]), [.16, .5, .84], side="left")
        result[index] = column[order[np.minimum(ranks, len(order)-1)]]
    return result


def event_arrays(operator, grid, selected, excluded, axes):
    u, theta = axes["u_log10_delay_gyr"], axes["frozen_DWT_A_width_theta"]
    feature = theta[0]+(theta[1]-theta[0])*expit(np.exp(theta[3])*(theta[2]-np.log(10.)*u))
    return dict(selected=np.asarray(selected, np.int32), excluded=np.asarray(excluded, np.int32),
        width_Gyr=np.asarray(grid["age_width_years"][selected]/1e9, np.float64),
        age_Gyr=np.asarray(grid["age_Gyr"][selected], np.float64),
        live_frac_grid=np.asarray(grid["live_frac_grid"], np.float64),
        integral=np.asarray(operator.integrals, np.float64),
        outside_integral=np.asarray(operator.outside, np.float64),
        u=np.asarray(u, np.float64),
        features=np.column_stack((u, u < np.log10(.5), feature)).astype(np.float64))


def initial_carry(age_count, delay_count, held_count):
    import jax.numpy as jnp
    zeros = lambda shape: jnp.zeros(shape, dtype=jnp.float64)
    return dict(weight=zeros(()), mass_mean=zeros((3, age_count)), mass_m2=zeros((3, age_count)),
        q_mean=zeros((3, 2, delay_count)), q_m2=zeros((3, 2, delay_count, delay_count)),
        physical_mean=zeros((12,)), physical_m2=zeros((12, 12)),
        event_mean=zeros((18,)), event_m2=zeros((18, 18)),
        delay_sd_mean=zeros((6,)), delay_sd_m2=zeros((6,)),
        within_event=zeros((3, 2, 3, 3)), outside_mean=zeros((3, 2)),
        held_mean=zeros((held_count,)), held_m2=zeros((held_count, held_count)),
        held_within=zeros((held_count, held_count)), held_log_score=jnp.asarray(-jnp.inf))


def make_kernels(evaluate_theta, family):
    """Only source function/family are captured; all numeric contexts are inputs."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp as jlogsumexp

    def node_weights(value, nodes):
        high = jnp.clip(jnp.searchsorted(nodes, value, side="left"), 1, len(nodes)-1)
        low = high-1
        fraction = (value-nodes[low])/(nodes[high]-nodes[low])
        fraction = jnp.where(value <= nodes[0], 0., jnp.where(value >= nodes[-1], 1., fraction))
        return (jax.nn.one_hot(low, len(nodes), dtype=jnp.float64)*(1.-fraction[..., None])
                + jax.nn.one_hot(high, len(nodes), dtype=jnp.float64)*fraction[..., None])

    def derive(rows, context, bank):
        source = evaluate_theta(rows, context, family)
        full = source["sfh_mass"]
        physical_valid = source["valid"]
        full_safe = jnp.where(physical_valid[:, None, None], full, 0.)
        zones = full_safe[:, :, bank["selected"]]
        mass = jnp.concatenate((zones, jnp.sum(zones, axis=1)[:, None, :]), axis=1)
        total = jnp.sum(mass, axis=2)
        n = 5 if family == "delayed" else 6
        metal_index = 2 if family == "delayed" else 1
        metal = jnp.stack((rows[:, metal_index], rows[:, n+metal_index]), axis=1)
        zw = node_weights(metal, context["sed"]["metallicity_nodes"])
        live = jnp.einsum("bzk,ks->bzs", zw, bank["live_frac_grid"])
        cumulative = jnp.concatenate((jnp.zeros(full_safe.shape[:2]+(1,), dtype=jnp.float64),
                                      jnp.cumsum(full_safe, axis=2)), axis=2)
        ssp = jnp.diff(cumulative[:, :, context["sed"]["histogram_edge_index"]], axis=2)
        surviving = jnp.sum(ssp*live, axis=2)
        surviving = jnp.concatenate((surviving, jnp.sum(surviving, axis=1)[:, None]), axis=1)
        denominator = jnp.where(total > 0., total, 1.)
        mwa = jnp.sum(mass*bank["age_Gyr"][None, None, :], axis=2)/denominator
        recent = jnp.sum(jnp.where(bank["age_Gyr"][None, None, :] < .3, mass, 0.), axis=2)/denominator
        physical = jnp.stack((jnp.log10(total), jnp.log10(surviving), mwa, recent), axis=-1)
        sfr = mass/bank["width_Gyr"][None, None, :]
        raw = jnp.einsum("bza,daj->bzdj", sfr, bank["integral"], precision=jax.lax.Precision.HIGHEST)
        rate = jnp.sum(raw, axis=3)
        q = raw/jnp.where(rate > 0., rate, 1.)[..., None]
        q = jnp.where(rate[..., None] > 0., q, jnp.nan)
        outside = jnp.einsum("bza,da->bzd", sfr, bank["outside_integral"], precision=jax.lax.Precision.HIGHEST)
        tail = outside/jnp.where(rate+outside > 0., rate+outside, 1.)
        functional = jnp.einsum("bzdj,jk->bzdk", q, bank["features"], precision=jax.lax.Precision.HIGHEST)
        second = jnp.einsum("bzdj,jk,jl->bzdkl", q, bank["features"], bank["features"])
        within = second-functional[..., :, None]*functional[..., None, :]
        delay_sd = jnp.sqrt(jnp.maximum(q@(bank["u"]**2)-(q@bank["u"])**2, 0.))
        valid_event = physical_valid & jnp.all(jnp.isfinite(q), axis=(1, 2, 3))
        valid_physical = physical_valid & jnp.all(jnp.isfinite(physical), axis=(1, 2))
        valid_held = (jnp.all(jnp.isfinite(source["held_mean"]), axis=1)
            & jnp.all(jnp.isfinite(source["held_covariance"]), axis=(1, 2))
            & jnp.isfinite(source["held_log_score"]))
        padding_bad = jnp.any(full_safe[:, :, bank["excluded"]] != 0., axis=(1, 2))
        return dict(mass=mass, Q=q, physical=physical, event=functional,
            within_event=within, delay_sd=delay_sd, outside=tail,
            total=source["total"], held_mean=source["held_mean"],
            held_covariance=source["held_covariance"], held_score=source["held_log_score"],
            valid_event=valid_event, valid_physical=valid_physical, valid_held=valid_held,
            padding_bad=padding_bad)

    def merge_diag(old_mean, old_m2, values, weight, old_weight, chunk_weight):
        divisor = jnp.where(chunk_weight > 0., chunk_weight, 1.)
        scale = weight.reshape((len(weight),)+(1,)*(values.ndim-1))
        mean = jnp.sum(scale*values, axis=0)/divisor
        center = values-mean
        m2 = jnp.sum(scale*center*center, axis=0)
        total = old_weight+chunk_weight
        ratio = chunk_weight/jnp.where(total > 0., total, 1.)
        delta = mean-old_mean
        return old_mean+ratio*delta, old_m2+m2+delta*delta*(old_weight*ratio)

    def merge_cov(old_mean, old_m2, values, weight, old_weight, chunk_weight):
        divisor = jnp.where(chunk_weight > 0., chunk_weight, 1.)
        scale = weight.reshape((len(weight),)+(1,)*(values.ndim-1))
        mean = jnp.sum(scale*values, axis=0)/divisor
        center = values-mean
        # Batch/group matrix contraction never materializes B x J x J.
        m2 = jnp.einsum("b,b...i,b...j->...ij", weight, center, center)
        total = old_weight+chunk_weight
        ratio = chunk_weight/jnp.where(total > 0., total, 1.)
        delta = mean-old_mean
        return old_mean+ratio*delta, old_m2+m2+delta[..., :, None]*delta[..., None, :]*(old_weight*ratio)

    def step(rows, log_weight, context, bank, carry):
        data = derive(rows, context, bank)
        weight = jnp.exp(log_weight)
        active = weight > 0.
        safe = lambda value: jnp.where((active & jnp.all(jnp.isfinite(value),
            axis=tuple(range(1, value.ndim)))).reshape((len(weight),)+(1,)*(value.ndim-1)), value, 0.)
        cw, ow = jnp.sum(weight), carry["weight"]
        new = dict(carry)
        new["mass_mean"], new["mass_m2"] = merge_diag(carry["mass_mean"], carry["mass_m2"], safe(data["mass"]), weight, ow, cw)
        new["q_mean"], new["q_m2"] = merge_cov(carry["q_mean"], carry["q_m2"], safe(data["Q"]), weight, ow, cw)
        new["physical_mean"], new["physical_m2"] = merge_cov(carry["physical_mean"], carry["physical_m2"], safe(data["physical"]).reshape(len(rows), 12), weight, ow, cw)
        new["event_mean"], new["event_m2"] = merge_cov(carry["event_mean"], carry["event_m2"], safe(data["event"]).reshape(len(rows), 18), weight, ow, cw)
        new["delay_sd_mean"], new["delay_sd_m2"] = merge_diag(carry["delay_sd_mean"], carry["delay_sd_m2"], safe(data["delay_sd"]).reshape(len(rows), 6), weight, ow, cw)
        new["held_mean"], new["held_m2"] = merge_cov(carry["held_mean"], carry["held_m2"], safe(data["held_mean"]), weight, ow, cw)
        new["within_event"] = carry["within_event"]+jnp.einsum("b,bzdij->zdij", weight, safe(data["within_event"]))
        new["outside_mean"] = carry["outside_mean"]+jnp.einsum("b,bzd->zd", weight, safe(data["outside"]))
        new["held_within"] = carry["held_within"]+jnp.einsum("b,bij->ij", weight, safe(data["held_covariance"]))
        # ALL log weights participate, including finite log weights whose exp
        # underflows. This is the native mixture-density log-sum definition.
        terms = jnp.where(jnp.isfinite(log_weight) & jnp.isfinite(data["held_score"]),
                          log_weight+data["held_score"], -jnp.inf)
        new["held_log_score"] = jnp.logaddexp(carry["held_log_score"], jlogsumexp(terms))
        new["weight"] = ow+cw
        small = {key:data[key] for key in ("physical", "event", "delay_sd", "total",
            "held_mean", "held_covariance", "held_score", "valid_event", "valid_physical", "valid_held", "padding_bad")}
        small["invalid_held_density"] = (jnp.isfinite(log_weight)
            & (jnp.isnan(data["held_score"]) | jnp.isposinf(data["held_score"])))
        return new, small
    return jax.jit(step), jax.jit(derive)


def export_stream(args):
    from .history_storage import (allocate_array, release_pages, savez_streamed, remove_work_arrays)
    source_status_preflight = json.loads(Path(args.status).read_text())
    validate_packaged_sampler_status(source_status_preflight)
    validate_recorded_posterior(source_status_preflight, args.posterior)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started, status, work = time.perf_counter(), dict(version=VERSION, phase="loading", completed=False), []
    try:
        paths = {k:str(Path(getattr(args, k)).resolve()) for k in
            ("posterior", "context", "model", "reference", "history_grid", "event_axes", "status")}
        model, reference, source_status = (json.loads(Path(paths[k]).read_text()) for k in ("model", "reference", "status"))
        settings = source_status["settings"]
        if (settings["family"] != args.family or reference["family"] != args.family
                or model["mode"] != "spatial_population_joint"
                or Path(settings["context"]).resolve() != Path(paths["context"])):
            raise ValueError("Sampler/current product family, spatial target or context differs")
        for key, supplied in (("model", model), ("reference", reference)):
            if json.loads(Path(settings[key]).read_text()) != supplied:
                raise ValueError("Sampler/native product metadata differs: "+key)
        validate_packaged_sampler_status(source_status)
        validate_recorded_posterior(source_status, paths["posterior"])
        runtime = backend_directory()
        paths["runtime_code"] = str(runtime)
        import jax
        jax.config.update("jax_enable_x64", True)
        from hostsfh.backends.jax.array_bundle import load_tree
        from hostsfh.backends.jax import science_model
        order = reference["parameter_order"]
        if list(model["sampled_parameter_order"]) != list(order):
            raise ValueError("Physical coordinate ordering differs from native reference")
        context = load_tree(paths["context"])
        grid, selected, excluded = _load_grid(paths["history_grid"], context["sed"])
        with np.load(paths["event_axes"], allow_pickle=False) as source:
            axes = {k:source[k].copy() for k in source.files}
        required_axes = ("delay_edges_gyr", "u_log10_delay_gyr", "dtd_power", "dtd_floor_gyr", "frozen_DWT_A_width_theta")
        if any(k not in axes for k in required_axes):
            raise ValueError("Original native EVENT_AXES fields missing")
        operator = EventOperator(grid["age_lower_Gyr"][selected], grid["age_upper_Gyr"][selected],
            grid["age_width_years"][selected], axes["delay_edges_gyr"], axes["dtd_power"], axes["dtd_floor_gyr"])
        bank = event_arrays(operator, grid, selected, excluded, axes)
        phot = context["likelihood"]["photometry"]
        if not phot["fit_mask"].all() or not phot["held_mask"].all():
            raise ValueError("Native unpadded measurement context required")
        h, j = int(phot["held_count"]), len(axes["u_log10_delay_gyr"])
        device_context, device_bank = jax.device_put(context), jax.device_put(bank)
        step, reconstruct = make_kernels(science_model.evaluate_theta, args.family)
        with PosteriorBank(paths["posterior"]) as original:
            theta, raw_lw, logl = (original.arrays[k] for k in ("theta", "log_weight", "log_likelihood"))
            n = len(theta)
            if theta.shape[1] != len(order):
                raise ValueError("Native posterior physical dimensions differ")
            lw = normalized_log_weights(raw_lw)
            weight = np.exp(lw)
            allocated = {}
            for name, shape in (("physical", (n, 3, 4)), ("event_functional", (n, 3, 2, 3)),
                ("delay_sd", (n, 3, 2)), ("held_mean", (n, h)), ("held_covariance", (n, h, h)), ("held_score", (n,))):
                value, storage = allocate_array(out, name, shape, args.memory_cap_bytes, force_disk=int(np.prod(shape)) > 0)
                allocated[name] = value
                work.append(value)
                status.setdefault("storage", {})[name] = storage
            carry = initial_carry(len(selected), j, h)
            warm_rows = np.repeat(np.asarray(theta[:1]), args.chunk, axis=0)
            warm_lw = np.full(args.chunk, -np.inf)
            begin = time.perf_counter()
            warm_carry, warm_data = step(warm_rows, warm_lw, device_context, device_bank, carry)
            jax.block_until_ready((warm_carry, warm_data))
            status["compile_warm_seconds"] = time.perf_counter()-begin
            del warm_carry, warm_data
            status.update(phase="streaming", original_rows=n, dense_history_rows=0, dense_Q_rows=0)
            _write_json(out/"STATUS.json", status)
            begin = time.perf_counter()
            max_difference, valid_rows, last_release = 0., 0, 0
            for start in range(0, n, args.chunk):
                stop = min(start+args.chunk, n)
                rows = np.array(theta[start:stop])
                if not np.isfinite(rows).all():
                    raise ValueError("Original posterior contains nonfinite physical coordinates")
                batch_lw = np.full(args.chunk, -np.inf)
                batch_lw[:stop-start] = lw[start:stop]
                if len(rows) < args.chunk:
                    rows = np.concatenate((rows, np.repeat(rows[-1:], args.chunk-len(rows), axis=0)))
                carry, device_data = step(rows, batch_lw, device_context, device_bank, carry)
                # Carry, including full-Q covariance, stays GPU-resident.
                data = {k:np.asarray(v)[:stop-start] for k,v in jax.device_get(device_data).items()}
                active = weight[start:stop] > 0
                if data["invalid_held_density"].any():
                    raise ValueError("Invalid held density on finite original log-weight support")
                if (not data["valid_physical"][active].all() or not data["valid_event"][active].all()
                        or not data["valid_held"][active].all() or data["padding_bad"][active].any()):
                    raise ValueError("Positive original posterior support has invalid history/held prediction, zero events or nonzero padding")
                max_difference = max(max_difference, validate_likelihood_rows(data["total"], logl[start:stop], active))
                valid_rows += int(np.isfinite(data["total"]).sum())
                for target, key in (("physical", "physical"), ("event_functional", "event"),
                    ("delay_sd", "delay_sd"), ("held_mean", "held_mean"),
                    ("held_covariance", "held_covariance"), ("held_score", "held_score")):
                    allocated[target][start:stop] = data[key]
                # Bound dirty pages without synchronizing six files per GPU
                # batch. At default128/8192 this flushes every64 batches.
                if stop-last_release >= args.flush_rows or stop == n:
                    for value in work:
                        release_pages(value)
                    for value in original.arrays.values():
                        release_pages(value, flush=False)
                    last_release = stop
            carry = jax.device_get(carry)
            total_weight = float(carry["weight"])
            if not np.isfinite(total_weight) or total_weight <= 0:
                raise ValueError("Empty or invalid original posterior weighted support")
            status.update(stream_seconds=time.perf_counter()-begin, accumulated_weight=total_weight,
                valid_original_rows=valid_rows, max_abs_recomputed_loglikelihood_difference_positive_weight=max_difference,
                phase="quantiles")
            _write_json(out/"STATUS.json", status)
            begin = time.perf_counter()
            physical_quantiles = exact_weighted_quantiles(allocated["physical"], weight)
            event_quantiles = exact_weighted_quantiles(allocated["event_functional"], weight)
            delay_quantiles = exact_weighted_quantiles(allocated["delay_sd"], weight)
            status["quantile_seconds"] = time.perf_counter()-begin
            physical_mean = carry["physical_mean"].reshape(3, 4)
            physical_cov = carry["physical_m2"]/total_weight
            physical_sd = np.sqrt(np.maximum(np.diag(physical_cov).reshape(3, 4), 0.))
            event_mean = carry["event_mean"].reshape(3, 2, 3)
            joint_event_cov = carry["event_m2"]/total_weight
            delay_mean = carry["delay_sd_mean"].reshape(3, 2)
            delay_sd = np.sqrt(np.maximum(carry["delay_sd_m2"]/total_weight, 0.)).reshape(3, 2)
            q_mean, q_cov = carry["q_mean"], carry["q_m2"]/total_weight
            within = carry["within_event"]/total_weight
            outside = carry["outside_mean"]/total_weight
            zones, event_save = {}, {}
            features = bank["features"]
            for z, name in enumerate(ZONE_ORDER):
                block = joint_event_cov[z*6:(z+1)*6, z*6:(z+1)*6]
                between = np.stack((block[:3, :3], block[3:, 3:]))
                total = np.einsum("dj,ja,jb->dab", q_mean[z], features, features)-np.einsum("da,db->dab", event_mean[z], event_mean[z])
                closure = float(np.max(np.abs(total-within[z]-between)))
                if not np.allclose(total, within[z]+between, rtol=1e-10, atol=1e-12):
                    raise AssertionError("Native within/between event covariance closure")
                zones[name] = dict(physical={quantity:dict(mean=physical_mean[z, k], sd=physical_sd[z, k],
                    q16_q50_q84=physical_quantiles[z, k]) for k,quantity in enumerate(PHYSICAL_ORDER)},
                    event=dict(mean_Q=q_mean[z], functional_order=FUNCTIONAL_ORDER,
                        functional_mean=event_mean[z], functional_sd_between_history=np.sqrt(np.maximum(np.diagonal(between, axis1=-2, axis2=-1), 0.)),
                        functional_q16_q50_q84=event_quantiles[z],
                        event_log10_delay_distribution_sd=dict(mean=delay_mean[z], sd=delay_sd[z], q16_q50_q84=delay_quantiles[z]),
                        posterior_mixture_log10_delay_sd=np.sqrt(np.maximum(total[:, 0, 0], 0.)),
                        weighted_outside_grid_event_fraction=outside[z], covariance_closure_max=closure))
                event_save.update({name+"_"+key:value for key,value in dict(mean_Q=q_mean[z],
                    functional_mean=event_mean[z], functional_q16_q50_q84=event_quantiles[z],
                    functional_within_event_covariance=within[z], functional_between_history_covariance=between,
                    functional_total_covariance=total, between_history_cross_DTD_covariance=block,
                    mean_Q_history_covariance=q_cov[z], covariance_closure_max=np.array(closure)).items()})
            bands = [x["band"] for x in model["model"]["passbands"]]
            if len(bands) != len(phot["observed"]):
                raise ValueError("Native photometric labels differ from context")
            fit_order = [bands[int(i)] for i in phot["fit_index"]]
            held_order = [bands[int(i)] for i in phot["held_index"]]
            if list(model["held_observables"]) != held_order:
                raise ValueError("Held-observation ordering differs from native target")
            held_within, held_between = carry["held_within"]/total_weight, carry["held_m2"]/total_weight
            held = dict(predictive_mean=carry["held_mean"], predictive_covariance=held_within+held_between,
                within_conditional_covariance=held_within, between_history_covariance=held_between,
                joint_log_score_nat=float(carry["held_log_score"]), posterior_rows=n,
                observed=phot["observed"][phot["held_index"]], order=held_order,
                weight_scope="ALL original posterior rows/log weights; no history-storage compression",
                density_semantics="Full conditional Gaussian mixture density, not Gaussian density at mixture moments")
            native_target = bool(source_status.get("native_numerical_targets_reached", False))
            materialization = dict(total_omitted_posterior_probability=0., omitted_log_probability="-inf",
                tolerance=0., maximum_Q_probability_error_bound=0., all_original_parameters_and_weights_preserved=True,
                streamed_all_original_rows=True, dense_history_rows=0, dense_Q_rows=0,
                semantics="No dense history/Q cache; ALL weighted rows derived in chunks, small functionals retained, each full history/Q reconstructible")
            summary = dict(version=VERSION, host=reference["host"], family=args.family, seed=settings["seed"],
                paths=paths, parameter_order=order, fit_photometry_order=fit_order, held_photometry_order=held_order,
                posterior=dict(rows=n, materialized_rows=0, functional_rows=n, weight_ESS=float(np.exp(-logsumexp(2*lw))),
                    native_numerical_targets_reached=native_target, explored=source_status.get("explored"),
                    n_like=source_status.get("n_like"), n_eff=source_status.get("n_eff"), consistency_status="requires_review"),
                history_materialization=materialization, axes={k:axes[k] for k in required_axes}, zone_order=ZONE_ORDER,
                zones=zones, held=held, joint_covariance_order="zone-major, then DTD-major, then functional order; paired I/O retained",
                joint_event_functional_covariance=joint_event_cov, joint_physical_covariance=physical_cov,
                event_semantics="Normalize each original paired history times each existing DTD, then posterior average; Q entries are probability masses",
                global_semantics="Sum inner and outer formed mass BEFORE DTD weighting/normalization; no aperture weighting",
                event_rate_semantics="Relative DTD normalization only; separate arbitrary power amplitudes, not absolute SN rates",
                physical_units=dict(formed_mass="Msun", surviving_stellar_mass="Msun", age="Gyr", SFH_width="year", log_mass="log10(Msun)", Q="bin probability mass"),
                SN_site_product_available=False, SN_site_scope="No SN-site population selected; original model geometry retained",
                scientific_scope=("Conditional posterior products; native numerical success does not certify posterior consistency or calibrated SN predictions" if native_target
                    else "Exploratory conditional products from unfinished native-target archive; not a completed posterior"),
                frozen_response_scope="Existing frozen DWT_A mapping is a diagnostic functional, not a new SN fit",
                source_spatial_response=model.get("spatial_response"),
                timing={k:v for k,v in status.items() if k.endswith("seconds")},
                environment={k:importlib.metadata.version(k) for k in ("numpy", "scipy", "jax")})
            _write_json(out/"HISTORY_MATERIALIZATION.json", materialization)
            _write_json(out/"METADATA.json", dict(model=model, reference=reference, original_sampling_status=source_status,
                parameter_order=order, zone_order=ZONE_ORDER, physical_order=PHYSICAL_ORDER,
                functional_order=FUNCTIONAL_ORDER, paths=paths, row_mapping="Identity original posterior row 0..N-1",
                posterior_source_size_bytes=original.path.stat().st_size, dense_history_materialized=False))
            shutil.copyfile(paths["history_grid"], out/"history_grid.npz")
            shutil.copyfile(paths["event_axes"], out/"EVENT_AXES.npz")
            _write_json(out/"RECONSTRUCTION.json", dict(version=VERSION, all_original_rows_preserved_in=paths["posterior"],
                source_runtime=paths["runtime_code"], context=paths["context"], grid=str(out/"history_grid.npz"),
                axes=str(out/"EVENT_AXES.npz"), parameter_order=order, family=args.family,
                recipe=["Read any original posterior.theta row(s) without altering weights/order.",
                    "Load hostsfh.backends.jax.array_bundle context; load grid/axes and construct EventOperator/event_arrays as in this module.",
                    "make_kernels(hostsfh.backends.jax.science_model.evaluate_theta, family) returns (stream_step, reconstruct).",
                    "Call reconstruct(theta_rows, device_context, device_event_arrays); mass is inner/outer/global on positive-width native age cells, Q is per-row/zone/DTD/bin.",
                    "Original cube/theta/log_likelihood/log_weight remain unchanged in the source archive; no new prior, DTD or SN-site mixture."],
                reconstruction_outputs=["mass", "Q", "physical", "event", "delay_sd", "outside", "held_mean", "held_covariance", "held_score"],
                numeric_semantics="Same discrete SFH and native cell integrals; GPU sum reassociation, verified separately from coverage"))
            save_start = time.perf_counter()
            savez_streamed(out/"FUNCTIONALS_PER_HISTORY.npz", original_row_count=np.array(n), log_weight=lw,
                physical_per_history=allocated["physical"], functional_per_history=allocated["event_functional"],
                log10_delay_sd_per_history=allocated["delay_sd"])
            savez_streamed(out/"SFH_SUMMARY.npz", age_Gyr=grid["age_Gyr"][selected],
                age_lower_Gyr=grid["age_lower_Gyr"][selected], age_upper_Gyr=grid["age_upper_Gyr"][selected],
                age_width_years=grid["age_width_years"][selected], original_age_cell=selected,
                excluded_zero_padding_cells=excluded, mean_formed_mass_per_age_cell=carry["mass_mean"],
                sd_formed_mass_per_age_cell=np.sqrt(np.maximum(carry["mass_m2"]/total_weight, 0.)))
            savez_streamed(out/"EVENT_SUMMARY.npz", **event_save, **{k:axes[k] for k in required_axes},
                joint_event_functional_covariance=joint_event_cov, joint_physical_covariance=physical_cov,
                posterior_ESS=np.array(summary["posterior"]["weight_ESS"]))
            savez_streamed(out/"HELD_PREDICTIONS.npz", original_row_count=np.array(n), log_weight=lw,
                mean=allocated["held_mean"], covariance=allocated["held_covariance"], log_score=allocated["held_score"],
                observed=held["observed"], predictive_mean=held["predictive_mean"],
                predictive_covariance=held["predictive_covariance"], joint_log_score_nat=np.array(held["joint_log_score_nat"]))
            status["save_seconds"] = time.perf_counter()-save_start
            summary["timing"].update(save_seconds=status["save_seconds"], total_seconds=time.perf_counter()-started)
            _write_json(out/"SUMMARY.json", summary)
            remove_work_arrays(*work)
            status.update(completed=True, phase="completed", work_arrays_removed=True,
                row_mapping="Identity all original rows", dense_mass_or_Q_caches_created=False,
                gpu_carry_logical_bytes=sum(np.asarray(v).nbytes for v in carry.values()))
            return summary
    except Exception as error:
        status.update(phase="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["total_seconds"] = time.perf_counter()-started
        _write_json(out/"STATUS.json", status)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("posterior", "context", "model", "reference", "history-grid", "event-axes", "status", "out"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--family", choices=("delayed", "continuity4"), required=True)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--memory-cap-bytes", type=int, default=64*1024**2)
    parser.add_argument("--flush-rows", type=int, default=8192)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.chunk < 1 or args.memory_cap_bytes < 1 or args.flush_rows < args.chunk:
        parser.error("Positive chunk/memory cap required")
    result = export_stream(args)
    print(json.dumps(_clean({k:result[k] for k in ("host", "family", "seed", "posterior", "timing")})), flush=True)


if __name__ == "__main__":
    main()
