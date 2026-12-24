"""Sample the posterior of one prepared host with Nautilus (``hostsfh fit``).

Nautilus draws points in the unit cube of the prior that is stored in the numeric context, and
``science_prior.transform`` turns them into physical parameters. Every weighted posterior row is
written out; nothing is resampled to equal weight.

The output folder holds

``config.json``
    settings of the first attempt;
``status.json``
    settings, budgets, timing and result of every attempt, updated while the fit runs, and how
    well the best model describes every band;
``checkpoint.hdf5``
    state of the sampler, used by ``--resume``;
``posterior.npz``
    ``cube``, ``theta``, ``log_likelihood`` and ``log_weight`` of all rows, plus the scalars
    ``n_like``, ``rows`` and ``explored`` that tell which state of the sampler they belong to;
``MODEL.json``, ``REFERENCE.json``
    copies of the descriptions that came with the prepared host.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import shlex
import signal
import sys
import threading
import time
import traceback

import numpy as np
from scipy.special import logsumexp

import hostsfh.backends.jax as backend
from ._files import file_sha256, json_ready, read_json, write_json
from .support import PACKAGED_BACKEND, PACKAGED_SAMPLER

VERSION = "HOSTSFH_NAUTILUS_FIT_V2"
NAUTILUS_VERSION = "1.0.6"
FAMILIES = ("delayed", "continuity4")
MODES = ("spatial_population_joint", "population_joint")
BUNDLE_FILES = dict(context="context.npz", model="MODEL.json", reference="REFERENCE.json",
                    native_probes="native_probes.npz")
REFERENCE_ROWS, MIN_FINITE_REFERENCE_ROWS = 32, 16
MIN_LIVE_POINTS, RECOMMENDED_LIVE_POINTS = 50, 500
# With 1, the default of Nautilus, the 95 per cent intervals of the median delay and of the young
# fraction of SYNTHETIC hosts (continuity4) held the truth in only 89 to 92 per cent of the cases;
# see validation/calibration.py.
POINTS_PER_SHELL = 4000
# Building one bound can take tens of seconds, and it can start just before the time limit.
GRACE_SECONDS, GRACE_FRACTION = 60., .05
EXIT_REACHED, EXIT_EARLY, EXIT_NO_POSTERIOR, EXIT_INTERRUPTED = 0, 3, 4, 130
# Option that lifts the limit at which a fit has stopped; the second pair is from version 0.1.
LIMIT_OPTIONS = {"time_limit": "--timeout", "call_limit": "--maxcalls",
                 "sampling_wall_cap": "--timeout", "likelihood_call_cap": "--maxcalls"}
# Settings that shape the bounds or the random numbers; the value is what version 0.1 used
# before it recorded the setting.
LOCKED_SETTINGS = dict(family=None, n_dim=None, seed=None, n_live=None, n_networks=None,
                       n_batch=128, workers=0, f_live=None, discard_exploration=None)
POSTERIOR_FIELDS = ("posterior_rows", "weight_ESS", "posterior_phase", "n_like", "n_eff",
                    "n_shell", "explored", "discard_exploration", "log_evidence",
                    "native_numerical_targets_reached")
ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS")


class SamplingDeadline(BaseException):
    """The hard time guard fired; the sampler may be in the middle of an update."""


class SamplingInterrupted(BaseException):
    """Ctrl-C. Not a KeyboardInterrupt, because scikit-learn swallows that during training."""


class SamplingCallCap(BaseException):
    """The next batch would exceed the allowed number of likelihood calls."""


class StopSignals:
    """Turn Ctrl-C and a hard time limit into exceptions that are safe to raise.

    A signal that arrives during a likelihood call waits until that call has returned: an
    exception inside a JAX call leaves the batch running, and on a CPU the process can then hang
    when Python exits. It waits for ``patience`` seconds at most: a later signal is raised at
    once, and the timer repeats, so a stuck likelihood call cannot block the stop for ever.

    Parameters
    ----------
    seconds : float
        Time after which :class:`SamplingDeadline` is raised. Outside the main thread, on systems
        without ``setitimer``, or when another timer is running, there is no hard limit and only
        the normal time limit of the sampler applies.
    """
    patience, repeat_seconds = 5., 30.

    def __init__(self, seconds):
        self.seconds, self.in_likelihood = seconds, False
        self.requested, self.requested_at = None, None
        self.timer, self.handlers = False, {}

    def __enter__(self):
        if threading.current_thread() is not threading.main_thread():
            return self
        self._handle(signal.SIGINT, SamplingInterrupted)
        if hasattr(signal, "setitimer") and not signal.getitimer(signal.ITIMER_REAL)[0]:
            self._handle(signal.SIGALRM, SamplingDeadline)
            self.timer = True
            signal.setitimer(signal.ITIMER_REAL, self.seconds, self.repeat_seconds)
        return self

    def __exit__(self, *_):
        if self.timer:
            signal.setitimer(signal.ITIMER_REAL, 0.)
        for number, handler in self.handlers.items():
            signal.signal(number, signal.SIG_DFL if handler is None else handler)

    def _handle(self, number, error):
        self.handlers[number] = signal.signal(number, lambda *_: self._stop(error()))

    def _stop(self, error):
        now = time.monotonic()
        if self.requested is None:
            self.requested, self.requested_at = error, now
        if not self.in_likelihood or now-self.requested_at > self.patience:
            raise self.requested

    def check(self):
        """Raise a signal that was held back, or that was lost inside a library callback."""
        if self.requested is not None:
            raise self.requested

    @contextmanager
    def likelihood_call(self):
        self.check()
        self.in_likelihood = True
        try:
            yield
        finally:
            self.in_likelihood = False
        self.check()


def _start_worker():
    # Ctrl-C reaches the whole process group; only the main process should act on it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Set here too for a pool made in a thread.

    def follow_parent():
        # Idle workers would otherwise outlive a main process that was killed.
        multiprocessing.parent_process().join()
        os._exit(1)

    threading.Thread(target=follow_parent, daemon=True).start()


class WorkerPool:
    """Spawned processes that train the networks and draw the points of Nautilus.

    The processes are always spawned: Python 3.12 forks by default on Linux, which can deadlock
    once JAX has started its threads. Each of them uses one BLAS thread. They never import JAX,
    so they take no GPU memory. When a process dies, the sampler gets an error instead of waiting
    for ever.
    """

    def __init__(self, size):
        self.size = size  # Nautilus asks for this; an attribute "_processes" would mislead it.
        others = multiprocessing.active_children()
        self._executor = ProcessPoolExecutor(
            size, mp_context=multiprocessing.get_context("spawn"), initializer=_start_worker)
        saved = {name: os.environ.get(name) for name in ONE_THREAD}
        os.environ.update(dict.fromkeys(ONE_THREAD, "1"))
        # Processes inherit an ignored signal. A Ctrl-C while they start would print a traceback
        # from each of them.
        in_main = threading.current_thread() is threading.main_thread()
        handler = signal.signal(signal.SIGINT, signal.SIG_IGN) if in_main else None
        try:
            for _ in range(size):  # Start them all now, while this environment is set.
                self._executor.submit(os.getpid)
        finally:
            if in_main:
                signal.signal(signal.SIGINT, signal.SIG_DFL if handler is None else handler)
            for name, value in saved.items():
                if value is None:
                    del os.environ[name]
                else:
                    os.environ[name] = value
        self.processes = [p for p in multiprocessing.active_children() if p not in others]

    def map(self, function, items):
        try:
            return list(self._executor.map(function, items))
        except BrokenProcessPool as error:
            raise RuntimeError(
                "a worker process of the sampler died. The usual causes are too little memory, "
                "and a script that calls run_sampling outside `if __name__ == '__main__':`"
            ) from error

    def close(self):
        # Do not wait for a network that is still being trained.
        for process in self.processes:
            process.terminate()
        self._executor.shutdown(wait=True, cancel_futures=True)


@contextmanager
def worker_pool(size):
    """Yield the ``pool`` argument of Nautilus: likelihood calls stay in this process."""
    if not size:
        yield None
        return
    pool = WorkerPool(size)
    try:
        yield (None, pool)
    finally:
        pool.close()


def identity_prior(cube):
    return np.asarray(cube, dtype=np.float64)


def nullable_float(value):
    return None if value is None else float(value)


def likelihood_tolerance(expected):
    """Allowed difference in ln L between two correct evaluations of the same row."""
    return 1e-6+1e-10*np.abs(expected)


def constructor(config):
    """Return the arguments of ``nautilus.Sampler`` that define the algorithm."""
    dimension, n_live = config["n_dim"], config["n_live"]
    return dict(n_dim=dimension, n_live=n_live, n_networks=config["n_networks"],
                n_batch=config["n_batch"], n_update=n_live, n_like_new_bound=10*n_live,
                n_points_min=dimension+50, enlarge_per_dim=1.1, split_threshold=100.,
                neural_network_kwargs={}, vectorized=True, pass_dict=False)


def resume_advice(out, reason=None):
    """Tell how to continue the fit in ``out`` that has stopped for ``reason``."""
    text = f"Continue with: hostsfh fit --resume --out {shlex.quote(str(out))}"
    if reason not in LIMIT_OPTIONS:
        return text
    return (f"{text} {LIMIT_OPTIONS[reason]} N, where N is the new limit for all attempts "
            "together")


def check_settings(config):
    """Refuse settings that cannot work, before anything is written."""
    n_live, n_dim = config["n_live"], config.get("n_dim", 0)
    if n_live < max(MIN_LIVE_POINTS, n_dim+1):
        raise ValueError(f"n_live is {n_live}; at least {max(MIN_LIVE_POINTS, n_dim+1)} live "
                         "points are needed (1000 for results)")
    for name in ("n_batch", "n_shell"):
        if config[name] < 1:
            raise ValueError(f"{name} is {config[name]}; at least 1 is needed")
    if config["n_networks"] < 0 or config["workers"] < 0:
        raise ValueError("n_networks and workers must be 0 or larger")
    for name in ("n_eff", "timeout_seconds"):
        if not 0. < config[name] < np.inf:
            raise ValueError(f"{name} is {config[name]}; it must be positive and finite")
    if config["max_calls"] < config["n_batch"]:
        raise ValueError(f"max_calls is {config['max_calls']}, less than one batch of "
                         f"{config['n_batch']} likelihood calls")


def check_folder(out, resume):
    """Refuse an output folder that would lose a fit, or that has none to resume."""
    out = Path(out)
    if resume:
        missing = [name for name in ("checkpoint.hdf5", "config.json", "status.json")
                   if not (out/name).is_file()]
        if missing:
            raise FileNotFoundError(f"nothing to resume in {out}: {', '.join(missing)} missing")
    elif out.exists():
        if not out.is_dir():
            raise FileExistsError(f"{out} is a file, not a folder")
        # A checkpoint is written before the first sampling step. Without one, these files are
        # what a fit that failed at the start has left, and nothing is lost.
        setup = {"config.json", "status.json", "MODEL.json", "REFERENCE.json"}
        found = sorted(p.name for p in out.iterdir())
        kept = [name for name in found if name not in setup and ".tmp" not in name]
        if kept:
            raise FileExistsError(f"{out} already holds {', '.join(kept[:4])}. Continue that fit "
                                  "with --resume, or choose another --out folder")


def check_checkpoint(path, kwargs):
    """Compare the settings that Nautilus stored in its checkpoint with the present ones."""
    import h5py
    with h5py.File(path, "r") as source:
        saved = source["sampler"].attrs
        for name, value in kwargs.items():
            if name != "neural_network_kwargs" and saved[name] != value:
                raise ValueError(f"{path} was made with {name}={saved[name]}, not {value}")
        if any(name.startswith("neural_network_") for name in saved):
            raise ValueError(f"{path} was made with changed neural-network settings")


def check_resume(config, kwargs):
    """Refuse to continue a fit whose data, model or random numbers would change.

    Files are compared by content, so the prepared host, the fit and the package may have moved.
    ``n_eff``, ``n_shell``, ``max_calls`` and ``timeout_seconds`` may change: they only decide when
    to stop.
    """
    out = Path(config["out"])
    first = read_json(out/"config.json")
    for name, default in LOCKED_SETTINGS.items():
        saved = first.get(name, default)
        if saved is not None and saved != config[name]:
            raise ValueError(f"the fit in {out} was started with {name}={saved}, not "
                             f"{config[name]}. This cannot change on resume; start a new fit in "
                             "another folder")
    if first.get("package_sampler") != config.get("package_sampler"):
        raise ValueError(f"the fit in {out} was not made by this sampler")
    if first.get("runtime_revision") not in backend.COMPATIBLE_REVISIONS:
        raise ValueError(f"the fit in {out} used likelihood revision "
                         f"{first.get('runtime_revision')}; this version can continue "
                         f"{', '.join(backend.COMPATIBLE_REVISIONS)}")
    saved, digest = (c.get("inputs", {}).get("context_sha256") for c in (first, config))
    if saved and digest and saved != digest:
        raise ValueError(f"{config['context']} is not the file this fit was started with (its "
                         "content differs). Start a new fit in another folder")
    for name, path in (("MODEL.json", config["model"]), ("REFERENCE.json", config["reference"])):
        if (out/name).read_bytes() != Path(path).read_bytes() and (
                read_json(out/name) != read_json(path)):
            raise ValueError(f"{path} differs from {out/name}, the copy made when the fit was "
                             "started. Start a new fit in another folder")
    check_checkpoint(out/"checkpoint.hdf5", kwargs)


def spent_seconds(attempts):
    """Return the sampling time that earlier attempts have used, in seconds."""
    total = 0.
    for attempt in attempts:
        elapsed = attempt.get("sampling_wall_seconds")
        if elapsed is None and attempt.get("sampling_started"):
            raise ValueError("status.json does not say how long an earlier attempt sampled, so "
                             "the remaining time is unknown")
        if elapsed is not None and not 0. <= elapsed < np.inf:
            raise ValueError(f"status.json holds an invalid sampling time: {elapsed}")
        total += elapsed or 0.
    return total


def last_posterior(out, status):
    """Describe the ``posterior.npz`` that an earlier attempt has left, or return None."""
    source = status.get("last_exported_posterior")
    if not source and status.get("posterior_available"):
        source = status  # Version 0.1 had no such block.
    path = Path(out)/"posterior.npz"
    if not source or not path.is_file():
        return None
    names = (*POSTERIOR_FIELDS, "attempt", "quality")
    return dict({name: source[name] for name in names if name in source}, posterior=str(path))


class _Attempt:
    """One run of the sampler: its budgets, its files and its record in ``status.json``."""

    def __init__(self, config, evaluator, backend_metadata, report, check):
        self.config, self.evaluator, self.report, self.check = config, evaluator, report, check
        self.out, self.begin = Path(config["out"]), time.monotonic()
        self.kwargs = constructor(config)
        self.n_batch = config["n_batch"]
        previous = {}
        if config["resume"]:
            check_resume(config, self.kwargs)
            previous = read_json(self.out/"status.json")
        attempts = list(previous.get("attempts", []))
        self.seconds_before = spent_seconds(attempts)
        self.seconds_allowed = max(0., config["timeout_seconds"]-self.seconds_before)
        self.rows_before = sum(int(a.get("charged_requested_rows", 0)) for a in attempts)
        self.setup_seconds = backend_metadata.get("main_entry_setup_seconds") or 0.
        setup_rows = int(backend_metadata.get("setup_charged_likelihood_rows", 0))
        self.record = dict(
            index=len(attempts)+1, resume=config["resume"], n_eff_target=config["n_eff"],
            maximum_cumulative_likelihood_calls=config["max_calls"],
            prior_attempts_charged_rows=self.rows_before,
            setup_charged_likelihood_rows=setup_rows, charged_requested_rows=setup_rows,
            maximum_cumulative_sampling_seconds=float(config["timeout_seconds"]),
            prior_attempts_sampling_wall_seconds=self.seconds_before,
            sampling_timeout_seconds=self.seconds_allowed,
            sampling_started=False, sampling_wall_seconds=None,
            posterior_export_wall_seconds=None,
            main_entry_setup_seconds=backend_metadata.get("main_entry_setup_seconds"))
        attempts.append(self.record)
        self.timing = dict.fromkeys(
            ("likelihood_wall_seconds", "add_bound_wall_seconds", "sample_shell_wall_seconds",
             "checkpoint_wall_seconds", "posterior_export_wall_seconds"), 0.)
        self.evaluation = dict(requested_rows=0, padded_rows=0, negative_infinity_rows=0,
                               batches=0)
        self.state = dict(
            label="HOSTSFH_NAUTILUS_FIT", version=VERSION, stage="initializing", success=False,
            native_numerical_targets_reached=False, posterior_available=False,
            last_exported_posterior=last_posterior(self.out, previous),
            inputs=config.get("inputs", {}), workers=config["workers"],
            attempts=attempts, settings=config, constructor=self.kwargs, backend=backend_metadata,
            sampling_coordinates="Unit cube of the prior stored in the context",
            posterior_scope="All weighted rows that Nautilus kept; not resampled to equal weight",
            scientific_scope="Reaching the numerical targets does not prove that every mode was "
                             "found; compare with a second run that has more live points",
            checkpoint_scope="State after the last finished step")
        self.sampler = self.stops = self.started = self.finished = self.quality = None
        self.saved_n_like = None

    # --- files ---------------------------------------------------------------------------------
    def write_status(self, stage, **values):
        config, record = self.config, self.record
        if self.started is not None:
            end = time.monotonic() if self.finished is None else self.finished
            record["sampling_wall_seconds"] = end-self.started
        used = self.seconds_before+(record["sampling_wall_seconds"] or 0.)
        elapsed = time.monotonic()-self.begin
        record.update(timing=dict(self.timing), evaluation=dict(self.evaluation),
                      main_entry_wall_seconds=self.setup_seconds+elapsed)
        self.state.update(
            stage=stage, elapsed_wall_seconds=elapsed, timing=dict(self.timing),
            evaluation=dict(self.evaluation),
            cumulative_timing={name: sum(a.get("timing", {}).get(name, 0.)
                                         for a in self.state["attempts"]) for name in self.timing},
            cumulative_charged_likelihood_rows=self.rows_before+record["charged_requested_rows"],
            maximum_cumulative_sampling_seconds=float(config["timeout_seconds"]),
            cumulative_sampling_wall_seconds=used,
            remaining_sampling_seconds=max(0., config["timeout_seconds"]-used),
            main_entry_wall_seconds=record["main_entry_wall_seconds"],
            checkpoint_n_like=self.saved_n_like, **values)
        write_json(self.out/"status.json", self.state)

    def write_checkpoint(self):
        if self.saved_n_like == int(self.sampler.n_like):
            return
        start = time.monotonic()
        temporary = self.out/"checkpoint.tmp.hdf5"
        try:
            self.sampler.write(str(temporary), overwrite=True)
            temporary.replace(self.out/"checkpoint.hdf5")
        finally:
            temporary.unlink(missing_ok=True)
        self.saved_n_like = int(self.sampler.n_like)
        self.timing["checkpoint_wall_seconds"] += time.monotonic()-start

    def write_posterior(self, theta_transform):
        """Write all rows that Nautilus keeps; return their description, empty without rows."""
        sampler = self.sampler
        # The exploration rows are dropped when exploration ends, so a stop at that moment leaves
        # no rows. Nor is there a posterior when no point has a finite likelihood.
        if not np.sum(sampler.shell_n) or not self.any_finite():
            return {}
        cube, log_weight, log_likelihood = map(np.asarray, sampler.posterior(equal_weight=False))
        rows, n_dim = len(cube), self.kwargs["n_dim"]
        if (cube.shape != (rows, n_dim) or log_weight.shape != (rows,)
                or log_likelihood.shape != (rows,) or not np.isfinite(logsumexp(log_weight))):
            raise ValueError("Nautilus returned a posterior with inconsistent rows or weights")
        log_weight = log_weight-logsumexp(log_weight)
        theta = np.asarray(theta_transform(cube), dtype=np.float64)
        if theta.shape != cube.shape or not np.isfinite(theta).all():
            raise ValueError("the prior transform returned invalid physical parameters")
        temporary = self.out/"posterior.tmp.npz"
        try:
            np.savez(temporary, cube=cube, theta=theta, log_likelihood=log_likelihood,
                     log_weight=log_weight, n_like=np.array(int(sampler.n_like)),
                     rows=np.array(rows), explored=np.array(bool(sampler.explored)))
            temporary.replace(self.out/"posterior.npz")
        finally:
            temporary.unlink(missing_ok=True)
        self.quality = self.check(theta, log_weight, log_likelihood) if self.check else None
        return dict(posterior=str(self.out/"posterior.npz"), posterior_rows=rows,
                    weight_ESS=float(np.exp(-logsumexp(2.*log_weight))),
                    posterior_phase="sampling" if sampler.explored else "exploration")

    # --- sampler -------------------------------------------------------------------------------
    def make_sampler(self, factory, pool, resume):
        sampler = factory(identity_prior, self.likelihood, **self.kwargs, seed=self.config["seed"],
                          pool=pool, filepath=str(self.out/"checkpoint.hdf5") if resume else None,
                          resume=resume)
        sampler.filepath = None  # write_checkpoint() decides when to write.
        if sampler.explored:
            sampler.discard_exploration = True
        for name in ("add_bound", "sample_shell"):
            setattr(sampler, name, self._timed(getattr(sampler, name), name+"_wall_seconds"))
        self.sampler = sampler

    def _timed(self, function, name):
        def timed(*args, **kwargs):
            start = time.monotonic()
            try:
                return function(*args, **kwargs)
            finally:
                self.timing[name] += time.monotonic()-start
        return timed

    def likelihood(self, cube):
        """Evaluate one batch; every row that is sent out counts, also when it is lost later."""
        cube = np.ascontiguousarray(cube, dtype=np.float64)
        if len(cube) > self.calls_left():
            raise SamplingCallCap
        self.record["charged_requested_rows"] += len(cube)
        start = time.monotonic()
        try:
            with self.stops.likelihood_call():
                value = np.asarray(self.evaluator(cube), dtype=np.float64)
        finally:
            self.timing["likelihood_wall_seconds"] += time.monotonic()-start
        if value.shape != (len(cube),) or np.any(np.isnan(value) | np.isposinf(value)):
            raise FloatingPointError("the likelihood must return one finite number or -inf per row")
        batches = -(-len(cube)//self.n_batch)
        self.evaluation["requested_rows"] += len(cube)
        self.evaluation["padded_rows"] += batches*self.n_batch
        self.evaluation["negative_infinity_rows"] += int(np.isneginf(value).sum())
        self.evaluation["batches"] += batches
        return value

    def calls_left(self):
        return self.config["max_calls"]-self.rows_before-self.record["charged_requested_rows"]

    def any_finite(self):
        return any(np.isfinite(values).any() for values in self.sampler.log_l)

    def targets_reached(self):
        """True if the effective sample size is reached and every shell has enough points.

        Nautilus spends its points where it has already found posterior mass. The tails of a
        posterior can lie in a small part of a large outer shell. If the first points there miss
        them, nothing sends more, and the posterior comes out too narrow; a large effective sample
        size does not show it. ``n_shell`` points in every shell prevent that.
        """
        sampler = self.sampler
        return bool(sampler.explored and sampler.discard_exploration
                    and np.all(sampler.shell_n >= self.config["n_shell"])
                    and sampler.n_eff >= self.config["n_eff"])

    def check_saved_rows(self):
        """Recompute some rows of the checkpoint: they must come from the present likelihood."""
        saved = np.concatenate(self.sampler.log_l) if self.sampler.log_l else np.empty(0)
        finite = np.flatnonzero(np.isfinite(saved))
        if not len(finite):
            return
        rows = finite[np.linspace(0, len(finite)-1, min(len(finite), self.n_batch)).astype(int)]
        self.record["setup_charged_likelihood_rows"] += len(rows)
        self.record["charged_requested_rows"] += len(rows)
        now = np.asarray(self.evaluator(np.concatenate(self.sampler.points)[rows]))
        difference = np.abs(now-saved[rows])
        if not np.all(difference <= likelihood_tolerance(saved[rows])):
            raise ValueError(
                f"the likelihood of rows saved in {self.out/'checkpoint.hdf5'} has changed by up "
                f"to {np.max(difference):.3g}: the prepared data are not those the fit was "
                "started with. Start a new fit in another folder")

    def numbers(self):
        """Return the present state of the sampler for ``status.json``.

        ``n_eff`` and ``log_evidence`` are None until exploration has finished. Before that they
        describe only the part of the prior seen so far, and a large ``n_eff`` means nothing; the
        values are kept under ``while_exploring``.
        """
        sampler, explored = self.sampler, bool(self.sampler.explored)
        estimate = dict(n_eff=nullable_float(sampler.n_eff),
                        log_evidence=nullable_float(sampler.log_z))
        return dict(n_like=int(sampler.n_like), n_bounds=len(sampler.bounds), explored=explored,
                    discard_exploration=bool(sampler.discard_exploration),
                    f_live=nullable_float(sampler.f_live),
                    while_exploring=None if explored else estimate,
                    **(estimate if explored else dict.fromkeys(estimate)))

    def progress_line(self):
        now = self.numbers()
        text = (f"{self.record['sampling_wall_seconds']:6.0f} s  {now['n_like']} likelihood calls  "
                f"{now['n_bounds']} bounds  ")
        if not now["explored"]:
            return text+f"exploring: live fraction {now['f_live']:.3f}, done at 0.01"
        filled = np.sum(self.sampler.shell_n >= self.config["n_shell"])
        return text+(f"sampling: effective sample size {now['n_eff']:.0f} of "
                     f"{self.config['n_eff']:g}, {filled} of {len(self.sampler.shell_n)} shells "
                     "filled")

    def sample(self):
        """Run Nautilus until the targets or a limit are reached; return the reason to stop.

        Nautilus is called for some seconds at a time, which changes no random number. It looks at
        its own time limit between steps, so the normal stop happens there, with a whole sampler.
        """
        next_checkpoint = self.started
        while not self.targets_reached():
            batches = self.calls_left()//self.n_batch
            if batches < 1:
                return "call_limit"
            now = time.monotonic()
            elapsed = now-self.started
            remaining = self.seconds_allowed-elapsed
            if remaining <= 0.:
                return "time_limit"
            chunk = min(30., max(5., elapsed/4.))
            # Spend at most a few per cent of the time on writing, but always save before a step
            # that can run into the hard limit.
            if now >= next_checkpoint or remaining <= 2.*chunk:
                self.write_checkpoint()
                done = time.monotonic()
                next_checkpoint = done+20.*(done-now)
            self.sampler.run(f_live=self.config["f_live"], n_shell=self.config["n_shell"],
                             n_eff=self.config["n_eff"],
                             n_like_max=int(self.sampler.n_like)+batches*self.n_batch,
                             timeout=min(chunk, remaining), discard_exploration=True,
                             verbose=False)
            self.write_status("sampling", **self.numbers())
            self.report(self.progress_line())
            if self.sampler.n_like >= 10*self.config["n_live"] and not self.any_finite():
                return "no_finite_likelihood"
        return "targets_reached"


def run_sampling(config, sampler_factory, evaluator, theta_transform, backend_metadata,
                 report=None, check=None):
    """Sample one posterior and keep its files up to date.

    Parameters
    ----------
    config : dict
        ``out``, ``context``, ``model``, ``reference`` (paths), ``family``, ``n_dim``, ``seed``,
        ``n_live``, ``n_eff``, ``n_networks``, ``f_live``, ``discard_exploration`` (True),
        ``max_calls``, ``timeout_seconds``, ``resume``. Optional: ``n_batch`` (128), ``n_shell``
        (least number of points in every shell of the sampler, 4000), ``workers`` (number of
        processes for the bounds, 0) and ``inputs`` (content hash of the context).
        ``max_calls`` and ``timeout_seconds`` count all attempts of a fit together. A script that
        sets ``workers`` must call this function under ``if __name__ == "__main__":``.
    sampler_factory : callable
        ``nautilus.Sampler``, or a stand-in with the same interface.
    evaluator : callable
        Takes an array (rows, n_dim) of unit-cube points; returns ln L per row, finite or -inf.
    theta_transform : callable
        Takes the same array; returns the physical parameters, same shape.
    backend_metadata : dict
        Provenance that is copied to ``status.json``.
    report : callable, optional
        Receives one line of text per progress update.
    check : callable, optional
        Takes ``theta``, ``log_weight`` and ``log_likelihood`` of the finished posterior; returns
        a dictionary that ``status.json`` keeps as ``last_exported_posterior["quality"]``.

    Returns
    -------
    dict
        The content of ``status.json``. ``stage`` is "complete" (targets reached),
        "stopped_early" (a posterior exists, the targets were not reached), "no_posterior", or
        "sampling_budget_exhausted" (earlier attempts had used up the time; nothing was done).

    Raises
    ------
    ValueError, OSError
        Wrong settings or inputs; nothing was sampled. Errors during sampling are raised as they
        are, or as RuntimeError if they would look like one of these two.
    KeyboardInterrupt
        On Ctrl-C, after the state has been saved for ``--resume``.
    """
    config = {"n_batch": 128, "n_shell": POINTS_PER_SHELL, "workers": 0, **config}
    out = Path(config["out"])
    check_settings(config)
    check_folder(out, config["resume"])
    attempt = _Attempt(config, evaluator, backend_metadata, report or (lambda text: None), check)
    if not config["resume"]:
        model, reference = (Path(config[name]).read_bytes() for name in ("model", "reference"))
        out.mkdir(parents=True, exist_ok=True)
        write_json(out/"config.json", config)
        (out/"MODEL.json").write_bytes(model)
        (out/"REFERENCE.json").write_bytes(reference)
    elif attempt.seconds_allowed <= 0.:
        return _nothing_left(attempt)

    with worker_pool(config["workers"]) as pool:
        attempt.make_sampler(sampler_factory, pool, config["resume"])
        if config["resume"]:
            attempt.check_saved_rows()
        try:
            return _run_attempt(attempt, sampler_factory, pool, theta_transform)
        except BaseException as error:
            interrupted = isinstance(error, (SamplingInterrupted, KeyboardInterrupt))
            attempt.write_status("interrupted" if interrupted else "failed",
                                 exception=None if interrupted else traceback.format_exc())
            if interrupted:
                raise KeyboardInterrupt(f"stopped by the user; the state is saved in {out}, "
                                        "continue with --resume") from None
            if isinstance(error, (ValueError, OSError)):
                raise RuntimeError(f"sampling failed: {error}") from error
            raise


def _nothing_left(attempt):
    """Record a resume that had no time left; the state describes the posterior on disk."""
    last = dict(attempt.state["last_exported_posterior"] or {})
    for name in ("attempt", "quality"):  # They stay in last_exported_posterior.
        last.pop(name, None)
    reached = bool(last.get("native_numerical_targets_reached")
                   and last["n_eff"] >= attempt.config["n_eff"]
                   and last.get("n_shell", 1) >= attempt.config["n_shell"])
    kept = dict(last, posterior_available=bool(last), native_numerical_targets_reached=reached,
                success=reached)
    attempt.record.update(sampling_skipped=True, sampling_returned=False)
    attempt.write_status("sampling_budget_exhausted", sampling_skipped=True,
                         numerical_stop_reason="targets_reached" if reached else "time_limit",
                         **kept)
    return attempt.state


def _run_attempt(attempt, sampler_factory, pool, theta_transform):
    if not attempt.sampler.bounds:
        # Nautilus sets up its first bound and its counters inside run(); without them the state
        # cannot be written. This call evaluates no likelihood.
        attempt.sampler.run(f_live=attempt.config["f_live"], n_shell=attempt.config["n_shell"],
                            n_eff=attempt.config["n_eff"], n_like_max=0, timeout=0.,
                            discard_exploration=True, verbose=False)
    if not attempt.config["resume"]:
        attempt.write_checkpoint()
    else:
        attempt.saved_n_like = int(attempt.sampler.n_like)
    attempt.record.update(initial_n_like=int(attempt.sampler.n_like), sampling_started=True)
    attempt.started = time.monotonic()
    attempt.write_status("sampling")
    try:
        limit = attempt.seconds_allowed
        with StopSignals(limit+max(GRACE_SECONDS, GRACE_FRACTION*limit)) as attempt.stops:
            reason = attempt.sample()
        attempt.write_checkpoint()
    except (SamplingDeadline, SamplingCallCap) as error:
        reason = "time_limit" if isinstance(error, SamplingDeadline) else "call_limit"
        # The sampler may be half-way through an update, so go back to the last saved state.
        attempt.make_sampler(sampler_factory, pool, resume=True)
        attempt.state["interrupted_state_discarded"] = True
    attempt.finished = time.monotonic()
    reached = attempt.targets_reached()
    results = dict(attempt.numbers(), n_shell=attempt.config["n_shell"],
                   numerical_stop_reason=reason,
                   native_numerical_targets_reached=reached, success=reached)
    attempt.write_status("writing_posterior", **results)
    posterior = attempt.write_posterior(theta_transform)
    attempt.timing["posterior_export_wall_seconds"] = time.monotonic()-attempt.finished
    if posterior:
        results.update(posterior, posterior_available=True)
        results["last_exported_posterior"] = dict(
            posterior=posterior["posterior"], attempt=attempt.record["index"],
            quality=attempt.quality,
            **{name: results[name] for name in POSTERIOR_FIELDS})
    attempt.record.update(
        {name: value for name, value in results.items() if name != "last_exported_posterior"},
        posterior_export_wall_seconds=attempt.timing["posterior_export_wall_seconds"],
        actual_new_requested_rows=attempt.evaluation["requested_rows"], sampling_returned=True)
    attempt.write_status("complete" if reached else "stopped_early" if posterior
                         else "no_posterior", **results)
    return attempt.state


def compare_reference_rows(path, evaluate, transform, n_dim):
    """Compare the likelihood with the rows saved when the host was prepared.

    ``native_probes.npz`` holds 32 points of the unit cube with their physical parameters and
    ln L, computed by the code that prepared the host and not by JAX.
    """
    with np.load(path, allow_pickle=False) as source:
        missing = {"cube", "theta", "total"}-set(source.files)
        if missing:
            raise ValueError(f"{path} lacks the arrays {', '.join(sorted(missing))}")
        cube, theta, total = source["cube"], source["theta"], source["total"]
    if (cube.shape != (REFERENCE_ROWS, n_dim) or theta.shape != cube.shape
            or total.shape != (REFERENCE_ROWS,)):
        raise ValueError(f"{path} must hold {REFERENCE_ROWS} rows of {n_dim} parameters; cube has "
                         f"shape {cube.shape}, theta {theta.shape}, total {total.shape}")
    finite = np.isfinite(total)
    if finite.sum() < MIN_FINITE_REFERENCE_ROWS:
        raise ValueError(f"only {finite.sum()} of the {REFERENCE_ROWS} rows in {path} have a "
                         f"finite likelihood; at least {MIN_FINITE_REFERENCE_ROWS} are needed to "
                         "check the data. The model or the prior of this host looks wrong")
    begin = time.monotonic()
    actual, actual_theta = evaluate(cube), transform(cube)
    same = np.array_equal(np.isfinite(actual), finite) and not np.isnan(actual).any()
    error = np.abs(actual[finite]-total[finite])
    prior_error = float(np.max(np.abs(actual_theta-theta)))
    passed = bool(same and np.all(error <= likelihood_tolerance(total[finite]))
                  and prior_error <= 1e-10)
    if not passed:
        raise ValueError(
            f"the likelihood does not reproduce the reference rows in {path}: ln L differs by up "
            f"to {np.max(error):.3g} (allowed: 1e-6), physical parameters by up to "
            f"{prior_error:.3g} (allowed: 1e-10)"
            + ("" if same else ", and different rows are finite")
            + ". context.npz and native_probes.npz do not belong together, or the backend is "
            "not correct on this machine")
    return dict(source=str(path), rows=REFERENCE_ROWS, passed=passed,
                native_finite_rows=int(finite.sum()),
                max_absolute_loglike_error=float(np.max(error)),
                max_absolute_prior_error=prior_error, wall_seconds=time.monotonic()-begin)


def in_batches(function, n_batch, n_dim):
    """Send any number of rows through a function compiled for exactly ``n_batch`` rows."""
    def evaluate(rows):
        parts = []
        for first in range(0, len(rows), n_batch):
            part = rows[first:first+n_batch]
            padded = np.full((n_batch, n_dim), .5)
            padded[:len(part)] = part
            parts.append(np.asarray(function(padded))[:len(part)])
        return np.concatenate(parts)
    return evaluate


def build_parser():
    parser = argparse.ArgumentParser(
        prog="hostsfh fit", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Sample the star-formation history of one prepared host with Nautilus.",
        epilog="With --resume, every setting that is not given is taken from the fit folder.\n\n"
               "exit codes:\n"
               "    0  the targets were reached\n"
               "    3  stopped early; posterior.npz exists but is not a finished result\n"
               "    4  stopped without a posterior\n"
               "  130  stopped by Ctrl-C; --resume continues\n"
               "    2  wrong command or input\n"
               "    1  crash\n\n"
               "A model that does not fit the data gives a warning and no other exit code. In the\n"
               "JSON line on standard output it is \"quality\": {\"fits_data\": false, ...}.")
    files = parser.add_argument_group("input and output")
    files.add_argument("--bundle", metavar="DIR", help="folder of the prepared host, with "
                       "context.npz, MODEL.json, REFERENCE.json and native_probes.npz")
    files.add_argument("--context", metavar="FILE", help="context.npz, if it is not in --bundle")
    files.add_argument("--model", metavar="FILE",
                       help="MODEL.json, if it is not beside the context")
    files.add_argument("--reference", metavar="FILE",
                       help="REFERENCE.json, if it is not beside the context")
    files.add_argument("--native-probes", metavar="FILE", help="native_probes.npz with the "
                       "reference rows of the likelihood, if it is not beside the context")
    files.add_argument("--out", metavar="DIR", required=True, help="folder for this fit; one "
                       "folder per host, family and seed")
    files.add_argument("--resume", action="store_true", help="continue the fit in --out")
    model = parser.add_argument_group("model")
    model.add_argument("--family", choices=FAMILIES, help="form of the star-formation history "
                       "(default: the one in REFERENCE.json)")
    model.add_argument("--seed", type=int, help="random seed; needed for a new fit")
    sampler = parser.add_argument_group("sampler")
    sampler.add_argument("--n-live", "--nlive", dest="n_live", type=int, default=1000, metavar="N",
                         help="number of live points; fewer than about 500 can give a posterior "
                         "that is too narrow (default: %(default)s)")
    sampler.add_argument("--n-networks", type=int, default=2, metavar="N",
                         help="neural networks per bound (default: %(default)s)")
    sampler.add_argument("--n-batch", type=int, default=128, metavar="N", help="likelihood rows "
                         "evaluated per call (default: %(default)s)")
    sampler.add_argument("--workers", type=int, default=4, metavar="N", help="processes that build "
                         "the bounds; 0 for none (default: %(default)s)")
    stop = parser.add_argument_group("when to stop")
    stop.add_argument("--n-eff", type=float, default=1000., metavar="N",
                      help="effective sample size to reach (default: %(default)g)")
    stop.add_argument("--n-shell", type=int, default=POINTS_PER_SHELL, metavar="N",
                      help="least number of points in every shell of the sampler; with few, the "
                      "tails of the posterior can be missed (default: %(default)s)")
    stop.add_argument("--timeout", type=float, default=3600., metavar="SECONDS",
                      help="sampling time of all attempts of this fit together, in seconds "
                      "(default: %(default)g); one unfinished step can add a minute")
    stop.add_argument("--maxcalls", type=int, default=2500000, metavar="N", help="likelihood "
                      "calls of all attempts of this fit together (default: %(default)s)")
    other = parser.add_argument_group("other")
    other.add_argument("--allow-unfinished", action="store_true",
                       help="return 0 instead of 3 when the fit stopped early")
    other.add_argument("--require-gpu", action="store_true", help="stop if JAX has no GPU")
    other.add_argument("--quiet", action="store_true", help="no progress lines; warnings stay")
    return parser


def parse_arguments(argv):
    """Parse the command line; return the arguments and the settings recorded for a resume."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.resume:
        if args.seed is None:
            parser.error("--seed is needed for a new fit")
        return args, {}
    check_folder(args.out, resume=True)
    recorded = {**read_json(Path(args.out)/"config.json"),
                **read_json(Path(args.out)/"status.json").get("settings", {})}
    defaults = dict(maxcalls="max_calls", timeout="timeout_seconds",
                    **{name: name for name in ("family", "seed", "n_live", "n_networks", "n_eff",
                                             "n_shell")})
    parser.set_defaults(n_batch=recorded.get("n_batch", 128), workers=recorded.get("workers", 0),
                        **{name: recorded[key] for name, key in defaults.items()
                           if key in recorded})
    return parser.parse_args(argv), recorded


def input_paths(args, recorded):
    """Return the absolute path of each input file; files not given come from the bundle."""
    context = args.context or (None if args.bundle else recorded.get("context"))
    if context is None and args.bundle is None:
        raise ValueError("give the prepared host with --bundle DIR")
    bundle = Path(args.bundle) if args.bundle else Path(context).parent
    # A resumed fit can do without the originals of these files.
    copies = {} if not args.resume else dict(
        model=Path(args.out)/"MODEL.json", reference=Path(args.out)/"REFERENCE.json",
        native_probes=Path((recorded.get("native_setup_parity") or {}).get("source") or ""))
    paths = {}
    for name, filename in BUNDLE_FILES.items():
        given = context if name == "context" else getattr(args, name)
        path = Path(given) if given else bundle/filename
        if not given and not path.is_file() and name in copies and copies[name].is_file():
            path = copies[name]
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. A prepared host folder holds "
                                    f"{', '.join(BUNDLE_FILES.values())}")
        paths[name] = path.resolve()
    schema = paths["context"].with_suffix(".schema.json")
    if not schema.is_file():
        raise FileNotFoundError(f"{schema} is missing; it belongs to {paths['context'].name}")
    return paths


def check_descriptions(model, reference, family):
    """Check that MODEL.json and REFERENCE.json describe one model; return its family."""
    family = family or reference.get("family")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose one of {', '.join(FAMILIES)}")
    if reference.get("family") != family:
        raise ValueError(f"the host was prepared for family {reference.get('family')!r}, "
                         f"not {family!r}")
    if model.get("mode") not in MODES:
        raise ValueError(f"MODEL.json has mode {model.get('mode')!r}; expected one of "
                         f"{', '.join(MODES)}")
    order = model.get("sampled_parameter_order")
    if not order or order != reference.get("parameter_order"):
        raise ValueError("MODEL.json and REFERENCE.json list different parameters")
    if model.get("likelihood_target") != reference.get("spectral_target"):
        raise ValueError("MODEL.json and REFERENCE.json describe different likelihoods: "
                         f"{model.get('likelihood_target')!r} and "
                         f"{reference.get('spectral_target')!r}")
    return family


def describe_result(state):
    """Return the exit code, the result line for stdout and the closing text for stderr.

    How well the model fits is in ``result["quality"]``; the texts for that are made by
    :func:`hostsfh.inference.quality.quality_messages`.
    """
    config, reached = state["settings"], state["native_numerical_targets_reached"]
    posterior = state.get("last_exported_posterior") or {}
    code = EXIT_REACHED if reached else EXIT_EARLY if posterior else EXIT_NO_POSTERIOR
    quality = {name: value for name, value in (posterior.get("quality") or {}).items()
               if name != "bands"}
    result = dict(stage=state["stage"], targets_reached=reached,
                  stop_reason=state["numerical_stop_reason"], explored=state.get("explored"),
                  n_eff=state.get("n_eff"), log_evidence=state.get("log_evidence"),
                  n_like=state.get("n_like"),
                  sampling_seconds=state["cumulative_sampling_wall_seconds"],
                  posterior=posterior.get("posterior"),
                  posterior_rows=posterior.get("posterior_rows"), quality=quality or None,
                  out=config["out"])
    if reached:
        return code, result, (f"finished: effective sample size {state['n_eff']:.0f}, ln evidence "
                              f"{state['log_evidence']:.3f}, {state['n_like']} likelihood calls, "
                              f"{result['sampling_seconds']:.0f} s")
    if result["stop_reason"] == "no_finite_likelihood":
        return code, result, (f"warning: none of {state['n_like']} points has a finite "
                              "likelihood. The data, the model or the prior of this host is wrong")
    limit = (f"{config['timeout_seconds']:g} s" if result["stop_reason"] == "time_limit"
             else f"{config['max_calls']} likelihood calls")
    text = f"warning: stopped at the limit of {limit}, before the targets were reached. "
    if not posterior:
        text += "There is no posterior yet. "
    elif not posterior.get("explored"):
        text += ("The prior was not explored to the end: posterior.npz can miss the best region, "
                 "whatever its effective sample size. ")
    elif posterior["n_eff"] < config["n_eff"]:
        text += (f"posterior.npz has an effective sample size of {posterior['n_eff']:.0f} of "
                 f"{config['n_eff']:g}. ")
    else:
        text += (f"Some shells of the sampler have fewer than {config['n_shell']} points, so the "
                 "tails of posterior.npz can be too short. ")
    return code, result, text+resume_advice(config["out"], result["stop_reason"])


def say(text):
    print("hostsfh fit: "+text, file=sys.stderr, flush=True)


def main(argv=None):
    """Run ``hostsfh fit``; return the exit code."""
    try:
        return _fit(argv)
    except KeyboardInterrupt as error:
        say(str(error) or "stopped by the user before sampling")
        return EXIT_INTERRUPTED


def _fit(argv):
    entry = time.monotonic()
    args, recorded = parse_arguments(argv)
    report = (lambda text: None) if args.quiet else say
    settings = dict(seed=args.seed, n_live=args.n_live, n_eff=args.n_eff,
                    n_shell=args.n_shell, n_networks=args.n_networks, n_batch=args.n_batch,
                    workers=args.workers, max_calls=args.maxcalls, timeout_seconds=args.timeout,
                    f_live=.01, discard_exploration=True, resume=args.resume)
    check_settings(settings)
    check_folder(args.out, args.resume)
    paths = input_paths(args, recorded)
    model, reference = read_json(paths["model"]), read_json(paths["reference"])
    family = check_descriptions(model, reference, args.family)
    if args.n_live < RECOMMENDED_LIVE_POINTS:
        say(f"warning: --n-live {args.n_live} is good for a quick look only. With few live points "
            "the posterior can be too narrow or miss the best region, and two seeds can agree on "
            "the same wrong answer. Use 1000 for results")

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nautilus import Sampler
    from hostsfh.backends.jax.array_bundle import load_tree
    from hostsfh.backends.jax.science_model import loglike_cube
    from hostsfh.backends.jax.science_prior import transform
    from .quality import fit_quality, quality_messages  # Not at the top: the workers skip it.
    version = importlib.metadata.version("nautilus-sampler")
    if version != NAUTILUS_VERSION:
        raise ValueError(f"nautilus-sampler {NAUTILUS_VERSION} is needed, {version} is installed. "
                         f"Run: pip install nautilus-sampler=={NAUTILUS_VERSION}")
    devices = [dict(platform=d.platform, kind=d.device_kind) for d in jax.devices()]
    platform = devices[0]["platform"]
    if args.require_gpu and platform != "gpu":
        raise ValueError(f"--require-gpu: JAX found no GPU, only {platform}. Install the JAX "
                         "build for your GPU, or run where a GPU is visible")

    setup = time.monotonic()
    inputs = dict(context_sha256=file_sha256(paths["context"]),
                  context_bytes=paths["context"].stat().st_size)
    arrays = load_tree(paths["context"])
    n_dim = len(arrays["prior"]["kind"])
    order = model["sampled_parameter_order"]
    if len(order) != n_dim:
        raise ValueError(f"MODEL.json lists {len(order)} parameters, but the prior in "
                         f"{paths['context']} has {n_dim}")
    context = jax.device_put(arrays)
    begin = time.monotonic()
    shape = (args.n_batch, n_dim)
    compiled = loglike_cube.lower(jnp.full(shape, .5, jnp.float64), context, family).compile()
    prior = jax.jit(transform, static_argnames=("family",))
    evaluate = in_batches(lambda cube: compiled(jnp.asarray(cube), context), *shape)
    physical = in_batches(lambda cube: prior(jnp.asarray(cube), context["prior"], family), *shape)
    compile_seconds = time.monotonic()-begin
    parity = compare_reference_rows(paths["native_probes"], evaluate, physical, n_dim)

    config = dict(
        settings, family=family, n_dim=n_dim, sampled_parameter_order=order,
        out=str(Path(args.out).resolve()),
        **{name: str(paths[name]) for name in ("context", "model", "reference")},
        inputs=inputs, scope=reference.get("scope"), package_sampler=PACKAGED_SAMPLER,
        runtime_revision=backend.BACKEND_REVISION, runtime_code=str(backend.backend_directory()),
        native_setup_parity=parity)
    metadata = dict(
        nautilus_version=version, jax_version=jax.__version__, devices=devices,
        likelihood_backend=PACKAGED_BACKEND, host=reference.get("host"),
        scope=reference.get("scope"), spectral_target=reference.get("spectral_target"),
        setup_parity=parity, setup_charged_likelihood_rows=REFERENCE_ROWS,
        input_setup_wall_seconds=time.monotonic()-setup, compile_wall_seconds=compile_seconds,
        main_entry_setup_seconds=time.monotonic()-entry,
        wall_scope="From the parsed command to the written posterior; without Python's start-up")
    report(f"{reference.get('host') or 'host'}: {family}, {n_dim} parameters, {args.n_live} live "
           f"points, {args.workers} workers, on {platform}; ready after "
           f"{metadata['main_entry_setup_seconds']:.0f} s")
    state = run_sampling(
        config, Sampler, evaluate, physical, metadata, report,
        lambda *posterior: fit_quality(*posterior, arrays, model, family))
    code, result, text = describe_result(state)
    if code != EXIT_REACHED or not args.quiet:
        say(text)
    finished = (state["last_exported_posterior"] or {}).get("native_numerical_targets_reached")
    for text, is_warning in quality_messages(result["quality"], finished):
        if is_warning or not args.quiet:
            say(("warning: " if is_warning else "")+text)
    if code == EXIT_EARLY and args.allow_unfinished:
        code = 0
    print(json.dumps(json_ready(dict(result, exit_code=code))), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
