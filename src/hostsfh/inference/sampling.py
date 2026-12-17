"""Complete native Nautilus inference around the current science GPU target.

Samples the unchanged prior unit cube with an identity prior. Physical theta
is obtained only through science_prior.transform. Native Nautilus proposals,
exploration and weighted posterior extraction are retained; no experimental
particle sampler or saved posterior supplies new samples.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
from pathlib import Path
import shutil
import signal
import threading
import time
import traceback

import numpy as np
from scipy.special import logsumexp

VERSION = "HOSTSFH_NATIVE_NAUTILUS_INFERENCE_20261015_V1"

from .support import PACKAGED_SAMPLER, PACKAGED_BACKEND
from hostsfh.backends.jax import BACKEND_REVISION, backend_directory
BATCH = 128


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return "-inf" if np.isneginf(value) else None
    return value


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(clean(data), indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


class SamplingDeadline(BaseException):
    pass


class SamplingCallCap(BaseException):
    pass


@contextmanager
def sampling_deadline(seconds):
    """Native-call signals can be delayed; allocation guard remains external."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Sampling deadline requires the process main thread")
    if not hasattr(signal, "setitimer") or signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError("Available POSIX main-thread timer required")
    previous = signal.getsignal(signal.SIGALRM)
    def alarm(signum, frame):
        raise SamplingDeadline("Declared sampling deadline")
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, previous)


def identity_prior(cube):
    return np.asarray(cube, dtype=np.float64)


def nullable_float(value):
    return None if value is None else float(value)


def native_live_fraction(sampler):
    # Native1.0.6 returns None once exploration ends. The configured threshold
    # remains .01; no post-exploration achieved live fraction is defined.
    value = sampler.f_live
    return nullable_float(value)


def constructor(config):
    dimension = 12 if config["family"] == "delayed" else 14
    return dict(n_dim=dimension, n_live=config["n_live"], n_networks=config["n_networks"],
        n_batch=BATCH, n_update=config["n_live"], n_like_new_bound=10*config["n_live"],
        n_points_min=dimension+50, enlarge_per_dim=1.1, split_threshold=100.,
        neural_network_kwargs={}, vectorized=True, pass_dict=False)


def validate_checkpoint(path, kwargs):
    import h5py
    with h5py.File(path, "r") as source:
        attrs = source["sampler"].attrs
        for key in ("n_dim", "n_live", "n_networks", "n_batch", "n_update", "n_like_new_bound",
                    "n_points_min", "enlarge_per_dim", "split_threshold", "vectorized", "pass_dict"):
            if attrs[key] != kwargs[key]:
                raise ValueError("Checkpoint constructor differs: "+key)
        if any(key.startswith("neural_network_") for key in attrs):
            raise ValueError("Checkpoint contains undeclared neural-network kwargs")


def run_sampling(config, sampler_factory, evaluator, theta_transform, backend_metadata):
    """Dependency seam for offline adapter tests; evaluator returns exact N LLs."""
    out = Path(config["out"])
    begin = time.monotonic()
    checkpoint = out/"checkpoint.hdf5"
    kwargs = constructor(config)
    saved_config = out/"config.json"
    if config["resume"]:
        if not checkpoint.is_file() or not saved_config.is_file():
            raise ValueError("Resume requires this output's checkpoint and original config")
        old = json.loads(saved_config.read_text())
        for name in ("family", "context", "model", "reference", "runtime_code", "seed", "n_live", "n_eff",
                     "n_networks", "f_live", "discard_exploration"):
            if old[name] != config[name]:
                raise ValueError("Resume configuration differs: "+name)
        for name in ("package_sampler", "runtime_revision", "native_setup_parity"):
            if old.get(name) != config.get(name):
                raise ValueError("Resume packaged target differs: "+name)
        for name, original in (("MODEL.json", config["model"]), ("REFERENCE.json", config["reference"])):
            if json.loads((out/name).read_text()) != json.loads(Path(original).read_text()):
                raise ValueError("Resume source metadata changed: "+name)
        validate_checkpoint(checkpoint, kwargs)
        if not (out/"status.json").is_file():
            raise ValueError("Resume requires saved attempt accounting; never renew an unknown budget")
        previous = json.loads((out/"status.json").read_text())
        attempts = list(previous.get("attempts", []))
    else:
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(saved_config, config)
        shutil.copyfile(config["model"], out/"MODEL.json")
        shutil.copyfile(config["reference"], out/"REFERENCE.json")
        attempts = []
        previous = {}
    sampling_before = 0.
    for saved in attempts:
        elapsed = saved.get("sampling_wall_seconds")
        if elapsed is None:
            if (saved.get("sampling_started")
                    or saved.get("evaluation", {}).get("requested_rows", 0)):
                raise ValueError("Prior sampling attempt lacks elapsed time; refusing an unknown remaining budget")
            elapsed = 0.
        if not np.isfinite(elapsed) or elapsed < 0.:
            raise ValueError("Prior sampling attempt has invalid elapsed time")
        sampling_before += float(elapsed)
    sampling_limit = max(0., float(config["timeout_seconds"])-sampling_before)
    charged_before = sum(int(a.get("charged_requested_rows", a.get("actual_new_requested_rows", 0)))
                         for a in attempts)
    setup_charge = int(backend_metadata.get("setup_charged_likelihood_rows", 0))
    attempt = dict(index=len(attempts)+1, maximum_cumulative_likelihood_calls=config["max_calls"],
                   prior_attempts_charged_rows=charged_before, charged_requested_rows=setup_charge,
                   setup_charged_likelihood_rows=setup_charge,
                   main_entry_setup_seconds=backend_metadata.get("main_entry_setup_seconds"),
                   sampling_wall_seconds=None, posterior_export_wall_seconds=None,
                   sampling_started=False,
                   prior_attempts_sampling_wall_seconds=sampling_before,
                   maximum_cumulative_sampling_seconds=float(config["timeout_seconds"]),
                   sampling_timeout_seconds=sampling_limit, resume=config["resume"])
    attempts.append(attempt)
    timing = dict(likelihood_wall_seconds=0., add_bound_wall_seconds=0.,
        sample_shell_wall_seconds=0., checkpoint_wall_seconds=0., posterior_export_wall_seconds=0.)
    evaluation = dict(requested_rows=0, padded_gpu_rows=0, negative_infinity_rows=0, batches=0)
    state = dict(label="CURRENT_SCIENCE_REAL_GPU_NAUTILUS_INFERENCE", version=VERSION,
        stage="initializing", success=False, native_numerical_targets_reached=False,
        posterior_available=False, attempts=attempts, settings=config, constructor=kwargs,
        backend=backend_metadata, sampling_coordinates="Native prior unit cube, identity sampler prior",
        posterior_scope="All native retained weighted rows; no equal-weight resampling",
        scientific_scope="Numerical targets do not certify modal coverage or comparative SFH accuracy",
        checkpoint_scope="Atomic completed-boundary checkpoint; interrupted live object is discarded")
    sampler = None
    initial_n_like = 0
    sampling_start = None
    post_start = None

    def progress(stage, **values):
        if sampling_start is not None and (stage == "sampling" or (stage == "failed" and post_start is None)):
            attempt["sampling_wall_seconds"] = time.monotonic()-sampling_start
        if post_start is not None:
            attempt["posterior_export_wall_seconds"] = (timing["posterior_export_wall_seconds"]
                if stage == "complete" else time.monotonic()-post_start)
        attempt.update(timing=dict(timing), evaluation=dict(evaluation),
                       main_entry_wall_seconds=backend_metadata.get("main_entry_setup_seconds", 0.)
                           +time.monotonic()-begin)
        state.update(stage=stage, elapsed_wall_seconds=time.monotonic()-begin,
                     timing=dict(timing), evaluation=dict(evaluation),
                     cumulative_timing={key: sum(a.get("timing", {}).get(key, 0.) for a in attempts)
                                        for key in timing},
                     cumulative_charged_likelihood_rows=charged_before+attempt["charged_requested_rows"],
                     maximum_cumulative_sampling_seconds=float(config["timeout_seconds"]),
                     cumulative_sampling_wall_seconds=sampling_before+(attempt["sampling_wall_seconds"] or 0.),
                     remaining_sampling_seconds=max(0., float(config["timeout_seconds"])
                         -sampling_before-(attempt["sampling_wall_seconds"] or 0.)),
                     main_entry_wall_seconds=attempt["main_entry_wall_seconds"], **values)
        atomic_json(out/"status.json", state)

    def write_checkpoint():
        start = time.monotonic()
        temporary = out/"checkpoint.tmp.hdf5"
        sampler.write(str(temporary), overwrite=True)
        temporary.replace(checkpoint)
        timing["checkpoint_wall_seconds"] += time.monotonic()-start

    def likelihood(cube):
        cube = np.ascontiguousarray(cube, dtype=np.float64)
        if cube.ndim != 2 or cube.shape[1] != kwargs["n_dim"]:
            raise ValueError("Native vectorized likelihood requires [N,dimension] cube")
        # Strict cumulative requested-row cap, including continuation. Stop
        # before evaluating a batch that cannot fit; its partial sampler state
        # is discarded in favor of the last completed checkpoint.
        if charged_before+attempt["charged_requested_rows"]+len(cube) > config["max_calls"]:
            raise SamplingCallCap("Declared cumulative exact likelihood call cap")
        # Charge dispatched rows conservatively, including an interrupted GPU
        # request; completed rows below are reported separately. Rollback never
        # grants back the work already spent since the checkpoint.
        attempt["charged_requested_rows"] += len(cube)
        start = time.monotonic()
        try:
            value = np.asarray(evaluator(cube), dtype=np.float64)
        finally:
            timing["likelihood_wall_seconds"] += time.monotonic()-start
        if value.shape != (len(cube),) or np.any(np.isnan(value) | np.isposinf(value)):
            raise FloatingPointError("Exact likelihood must return N finite or -inf values")
        evaluation["requested_rows"] += len(cube)
        evaluation["padded_gpu_rows"] += BATCH*((len(cube)+BATCH-1)//BATCH)
        evaluation["negative_infinity_rows"] += int(np.isneginf(value).sum())
        evaluation["batches"] += (len(cube)+BATCH-1)//BATCH
        return value

    def make_sampler(resume):
        value = sampler_factory(identity_prior, likelihood, **kwargs, seed=config["seed"],
            pool=None, filepath=str(checkpoint) if resume else None, resume=resume)
        value.filepath = None  # Explicit >=60s atomic writes, no per-bound I/O.
        if value.explored:
            value.discard_exploration = True
        return value

    def target_reached():
        return bool(sampler.explored and sampler.discard_exploration
                    and np.all(sampler.shell_n >= 1) and sampler.n_eff >= config["n_eff"])

    if sampling_limit <= 0.:
        # No sampler is constructed and no checkpoint/posterior is rewritten.
        # Preserve the last attempt's available products and numerical result.
        attempt.update(sampling_wall_seconds=0., sampling_returned=False,
                       sampling_skipped=True, checkpoint=str(checkpoint) if checkpoint.exists() else None)
        retained = {key:previous[key] for key in ("posterior_available", "posterior", "posterior_rows",
            "weight_ESS", "n_like", "n_eff", "f_live", "explored", "discard_exploration",
            "log_evidence", "n_bounds", "native_numerical_targets_reached") if key in previous}
        progress("sampling_budget_exhausted", success=False, sampling_skipped=True,
                 numerical_stop_reason="sampling_wall_cap", sampling_wall_seconds=0.,
                 checkpoint=attempt["checkpoint"], **retained)
        return state

    try:
        sampler = make_sampler(config["resume"])
        initial_n_like = int(sampler.n_like)
        attempt["initial_n_like"] = initial_n_like
        for name in ("add_bound", "sample_shell"):
            original = getattr(sampler, name)
            def measured(*args, _original=original, _name=name, **kw):
                start = time.monotonic()
                try: return _original(*args, **kw)
                finally: timing[_name+"_wall_seconds"] += time.monotonic()-start
            setattr(sampler, name, measured)
        # Native1.0.6 run() initializes UnitCube AND its iteration counters;
        # write() requires all of these, while resume reads bound_0. A zero
        # work run executes native initialization without any likelihood call.
        # Calling add_bound() alone leaves n_update_iter/n_like_iter absent.
        if not sampler.bounds:
            sampler.run(f_live=config["f_live"], n_eff=config["n_eff"],
                        n_like_max=0, timeout=0., discard_exploration=True, verbose=False)
        write_checkpoint()  # Also preserves a resumable initial state.
        sampling_start = time.monotonic()
        attempt["sampling_started"] = True
        last_checkpoint = sampling_start
        done = target_reached()
        stop = "native_targets" if done else None
        progress("sampling", initial_n_like=initial_n_like)
        interrupted = False
        try:
            with sampling_deadline(sampling_limit):
                while not done:
                    remaining_calls = (config["max_calls"]-charged_before
                                       -attempt["charged_requested_rows"])
                    complete_batches = remaining_calls//BATCH
                    if complete_batches < 1:
                        stop = "likelihood_call_cap"
                        break
                    # Native1.0.6 sample_shell collects exactly n_batch NEW
                    # rows even when it also transfers cached rows. With no
                    # likelihood pool, vectorized callback size is 128. Its
                    # native counter may lag charged work after rollback, so
                    # limit THIS call by the remaining charged whole batches.
                    effective_native_cap = int(sampler.n_like)+complete_batches*BATCH
                    state["effective_native_n_like_max"] = effective_native_cap
                    remaining = sampling_limit-(time.monotonic()-sampling_start)
                    if remaining <= 0:
                        stop = "sampling_wall_cap"
                        break
                    done = bool(sampler.run(f_live=config["f_live"], n_eff=config["n_eff"],
                        n_like_max=effective_native_cap, timeout=min(30., remaining),
                        discard_exploration=True, verbose=False))
                    if time.monotonic()-last_checkpoint >= 60.:
                        write_checkpoint()
                        last_checkpoint = time.monotonic()
                    progress("sampling", n_like=int(sampler.n_like), n_eff=float(sampler.n_eff),
                             explored=bool(sampler.explored), f_live=native_live_fraction(sampler),
                             n_bounds=len(sampler.bounds))
        except (SamplingDeadline, SamplingCallCap) as error:
            interrupted = True
            stop = "sampling_wall_cap" if isinstance(error, SamplingDeadline) else "likelihood_call_cap"
            sampler = make_sampler(True)  # Discard potentially partially mutated object.
            state["interrupted_state_discarded"] = True
        if not interrupted:
            write_checkpoint()
        done = bool(done and target_reached())
        if stop is None: stop = "native_targets" if done else "likelihood_call_cap"
        sampling_seconds = time.monotonic()-sampling_start
        attempt["sampling_wall_seconds"] = sampling_seconds
        summary = dict(n_like=int(sampler.n_like), n_eff=float(sampler.n_eff),
            f_live=native_live_fraction(sampler),
            explored=bool(sampler.explored), discard_exploration=bool(sampler.discard_exploration),
            log_evidence=nullable_float(sampler.log_z), n_bounds=len(sampler.bounds),
            numerical_stop_reason=stop, native_numerical_targets_reached=done,
            sampling_wall_seconds=sampling_seconds,
            timing_scope="Bound/shell timers may overlap; likelihood timing includes transfers/sync; never add to full wall time")
        post_start = time.monotonic()
        # Raw arrays also retain exploration rows. Immediately after native
        # exploration is discarded there can be zero retained posterior rows;
        # this is a bounded diagnostic state, not a malformed posterior.
        if sampler.points and np.sum(sampler.shell_n) > 0:
            cube, log_weight, log_likelihood = sampler.posterior(equal_weight=False)
            cube, log_weight, log_likelihood = map(np.asarray, (cube, log_weight, log_likelihood))
            if (cube.ndim != 2 or cube.shape[1] != kwargs["n_dim"]
                    or log_weight.shape != (len(cube),) or log_likelihood.shape != (len(cube),)
                    or np.isnan(log_weight).any() or not np.isfinite(logsumexp(log_weight))):
                raise ValueError("Native posterior row/weight consistency failure")
            log_weight = log_weight-logsumexp(log_weight)
            theta = np.asarray(theta_transform(cube), dtype=np.float64)
            if theta.shape != cube.shape or not np.isfinite(theta).all():
                raise ValueError("Physical prior export returned invalid theta")
            temporary = out/"posterior.tmp.npz"
            np.savez(temporary, cube=cube, theta=theta, log_likelihood=log_likelihood,
                     log_weight=log_weight)
            temporary.replace(out/"posterior.npz")
            summary.update(posterior_available=True, posterior_rows=len(cube),
                weight_ESS=float(np.exp(-logsumexp(2.*log_weight))),
                posterior=str(out/"posterior.npz"))
        timing["posterior_export_wall_seconds"] = time.monotonic()-post_start
        attempt.update(summary, actual_new_requested_rows=evaluation["requested_rows"],
            sampling_returned=True, checkpoint=str(checkpoint))
        progress("complete", success=True, **summary)
        return state
    except BaseException:
        progress("failed", exception=traceback.format_exc(),
                 checkpoint=str(checkpoint) if checkpoint.exists() else None)
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("context", "model", "reference", "out"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--native-probes", help="Default: context directory/native_probes.npz; first attempt checks saved native rows")
    parser.add_argument("--family", choices=("delayed", "continuity4"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-live", "--nlive", dest="n_live", type=int, default=256)
    parser.add_argument("--n-eff", dest="n_eff", type=float, default=1000.)
    parser.add_argument("--n-networks", type=int, default=2)
    parser.add_argument("--maxcalls", type=int, default=2500000)
    parser.add_argument("--timeout", type=float, default=900.)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    return parser


def main(argv=None):
    main_entry = time.monotonic()
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.n_live < 2 or args.n_eff <= 0 or args.n_networks < 0 or args.maxcalls < BATCH
            or not np.isfinite(args.n_eff) or not np.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("Positive finite native settings required")
    runtime = backend_directory()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nautilus import Sampler
    from hostsfh.backends.jax.array_bundle import load_tree
    from hostsfh.backends.jax.science_model import loglike_cube
    from hostsfh.backends.jax.science_prior import transform
    version = importlib.metadata.version("nautilus-sampler")
    if version != "1.0.6":
        raise RuntimeError("This native checkpoint adapter requires Nautilus1.0.6")
    devices = [dict(platform=d.platform, kind=d.device_kind) for d in jax.devices()]
    if args.require_gpu and any(d["platform"] != "gpu" for d in devices):
        raise RuntimeError("An allocated GPU is required")
    paths = {name: str(Path(getattr(args, name)).resolve()) for name in ("context", "model", "reference", "out")}
    reference = json.loads(Path(paths["reference"]).read_text())
    model = json.loads(Path(paths["model"]).read_text())
    if reference["family"] != args.family or model["mode"] != "spatial_population_joint":
        raise ValueError("Current export reference/model family or mode differs")
    n_dim = 12 if args.family == "delayed" else 14
    if (len(model["sampled_parameter_order"]) != n_dim
            or model["sampled_parameter_order"] != reference["parameter_order"]
            or model["likelihood_target"] != reference["spectral_target"]):
        raise ValueError("Full native spatial sampled order required")
    setup = time.monotonic()
    context = jax.device_put(load_tree(paths["context"]))
    jax.block_until_ready(context)
    begin = time.monotonic()
    executable = loglike_cube.lower(jnp.full((BATCH, n_dim), .5, jnp.float64), context, args.family).compile()
    compile_seconds = time.monotonic()-begin

    def evaluate(cubes):
        parts = []
        for first in range(0, len(cubes), BATCH):
            rows = cubes[first:first+BATCH]
            padded = np.full((BATCH, n_dim), .5, dtype=np.float64)
            padded[:len(rows)] = rows
            values = np.asarray(jax.device_get(executable(jnp.asarray(padded), context)))
            parts.append(values[:len(rows)])
        return np.concatenate(parts) if parts else np.empty(0)

    prior_fn = jax.jit(transform, static_argnames=("family",))
    def physical(cubes):
        rows = []
        for first in range(0, len(cubes), BATCH):
            selected = cubes[first:first+BATCH]
            padded = np.full((BATCH, n_dim), .5, dtype=np.float64)
            padded[:len(selected)] = selected
            rows.append(np.asarray(jax.device_get(prior_fn(padded, context["prior"], args.family)))[:len(selected)])
        return np.concatenate(rows) if rows else np.empty((0, n_dim))

    setup_parity = None
    if not args.resume:
        probes_path = Path(args.native_probes).resolve() if args.native_probes else Path(paths["context"]).parent/"native_probes.npz"
        with np.load(probes_path, allow_pickle=False) as source:
            cubes = source["cube"].copy()
            expected_ll, expected_theta = source["total"].copy(), source["theta"].copy()
        if cubes.shape != (32, n_dim) or expected_ll.shape != (32,) or expected_theta.shape != cubes.shape:
            raise ValueError("One bounded saved-native32-row setup comparison required")
        begin = time.monotonic()
        actual_ll, actual_theta = evaluate(cubes), physical(cubes)
        finite = np.isfinite(expected_ll)
        passed = (np.array_equal(np.isfinite(actual_ll), finite)
                  and not np.any(np.isnan(actual_ll) | np.isposinf(actual_ll))
                  and np.all(np.abs(actual_ll[finite]-expected_ll[finite])
                             <= 1e-6+1e-10*np.abs(expected_ll[finite]))
                  and np.all(np.isfinite(actual_theta))
                  and np.max(np.abs(actual_theta-expected_theta)) <= 1e-10)
        setup_parity = dict(source=str(probes_path), rows=32, padded_gpu_rows=128,
            passed=bool(passed), native_finite_rows=int(finite.sum()),
            max_absolute_loglike_error=float(np.max(np.abs(actual_ll[finite]-expected_ll[finite]))) if finite.any() else None,
            max_absolute_prior_error=float(np.max(np.abs(actual_theta-expected_theta))),
            wall_seconds=time.monotonic()-begin)
        if not passed:
            failure = Path(paths["out"])
            failure.mkdir(parents=True, exist_ok=False)
            atomic_json(failure/"status.json", dict(stage="failed_setup_parity",success=False,
                native_numerical_targets_reached=False, setup_parity=setup_parity))
            raise FloatingPointError("Current individual-context setup differs from native probes")

    native_setup_parity = setup_parity
    if args.resume:
        previous_config = json.loads((Path(paths["out"])/"config.json").read_text())
        native_setup_parity = previous_config.get("native_setup_parity")
        if (not isinstance(native_setup_parity, dict)
                or native_setup_parity.get("passed") is not True
                or native_setup_parity.get("rows") != 32):
            raise ValueError("Resume requires original packaged native setup comparison")
    config = dict(**paths, runtime_code=str(runtime), runtime_revision=BACKEND_REVISION,
        package_sampler=PACKAGED_SAMPLER, native_setup_parity=native_setup_parity,
        family=args.family, seed=args.seed,
        n_live=args.n_live, n_eff=args.n_eff, n_networks=args.n_networks, n_batch=BATCH,
        max_calls=args.maxcalls, timeout_seconds=args.timeout, f_live=.01,
        discard_exploration=True, resume=args.resume, scope=reference["scope"],
        sampled_parameter_order=model["sampled_parameter_order"])
    backend = dict(nautilus_version=version, jax_version=jax.__version__, devices=devices,
        input_setup_wall_seconds=time.monotonic()-setup, compile_wall_seconds=compile_seconds,
        main_entry_setup_seconds=time.monotonic()-main_entry,
        wall_scope="Main entry includes argument parsing, imports, context I/O/upload, compilation, sampling and posterior export; excludes Python/module startup",
        setup_parity=setup_parity, setup_charged_likelihood_rows=32 if setup_parity else 0,
        likelihood_backend=PACKAGED_BACKEND,
        scope=reference["scope"], host=reference.get("host"), spectral_target=reference["spectral_target"])
    run_sampling(config, Sampler, evaluate, physical, backend)


if __name__ == "__main__":
    main()
