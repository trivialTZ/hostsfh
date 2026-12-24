"""Tests of ``hostsfh fit`` on SYNTHETIC targets.

The normal tests use a small stand-in for Nautilus. ``HOSTSFH_SLOW_TESTS=1`` adds tests with the
real sampler, its worker processes and the JAX likelihood (some minutes).
"""
import contextlib
import importlib.util
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np

from scipy.stats import chi2, multivariate_normal

from hostsfh import _numpy_model
from hostsfh.inference import quality, sampling
from hostsfh.inference._files import file_sha256, json_ready, read_json, write_json
from hostsfh.inference.sampling import run_sampling

SLOW = os.environ.get("HOSTSFH_SLOW_TESTS") == "1"
INFERENCE = all(importlib.util.find_spec(name) for name in ("jax", "nautilus"))
WIDTH = .05


def gaussian(cube):
    """SYNTHETIC target: a Gaussian in the middle of the unit cube."""
    return -.5*np.sum(((cube-.5)/WIDTH)**2, axis=1)


def log_evidence(n_dim):
    return n_dim*np.log(WIDTH*np.sqrt(2.*np.pi))


def double(cube):
    return 2.*cube


class FakeSampler:
    """SYNTHETIC stand-in for ``nautilus.Sampler`` 1.0.6 with one shell and no networks.

    It follows the rules that matter here: limits are looked at between batches, exploration rows
    are dropped when exploration ends, and a restored sampler continues the same random numbers.
    The effective sample size is the number of rows.
    """
    explore_batches = 2

    def __init__(self, prior, likelihood, *, filepath=None, resume=False, pool=None, seed=0,
                 **settings):
        self.likelihood, self.settings, self.seed, self.pool = likelihood, settings, seed, pool
        self.filepath, self.bounds = filepath, []
        self.n_like, self.explored, self.discard_exploration, self.dropped = 0, False, False, 0
        self.points, self.log_l = [], []
        if resume:
            with h5py.File(filepath, "r") as source:
                saved = source["sampler"]
                self.n_like, self.dropped = int(saved.attrs["n_like"]), int(saved.attrs["dropped"])
                self.explored = bool(saved.attrs["explored"])
                self.bounds = [0]
                self.points, self.log_l = [saved["points"][:]], [saved["log_l"][:]]

    @property
    def shell_n(self):
        return np.array([len(p)-self.dropped for p in self.points], int)

    @property
    def n_eff(self):
        return float(self.shell_n.sum())

    @property
    def log_z(self):
        return -1. if self.n_eff else None

    @property
    def f_live(self):
        return None if self.explored else 1.

    def add_bound(self):
        self.bounds = [0]
        self.points, self.log_l = [np.empty((0, self.settings["n_dim"]))], [np.empty(0)]
        return True

    def sample_shell(self):
        shape = self.settings["n_batch"], self.settings["n_dim"]
        return np.random.default_rng([self.seed, self.n_like]).random(shape)

    def write(self, path, overwrite=False):
        assert self.bounds, "the real sampler cannot write a state without a bound"
        with h5py.File(path, "w") as target:
            group = target.create_group("sampler")
            for name, value in self.settings.items():
                if name != "neural_network_kwargs":
                    group.attrs[name] = value
            for name in ("n_like", "explored", "dropped"):
                group.attrs[name] = getattr(self, name)
            group["points"], group["log_l"] = self.points[0], self.log_l[0]

    def run(self, *, f_live, n_shell, n_eff, n_like_max, timeout, discard_exploration, verbose):
        if not self.bounds:
            self.add_bound()
        start, n_eff = time.monotonic(), max(n_eff, n_shell)
        while (self.n_like < n_like_max and time.monotonic()-start < timeout
               and not (self.explored and self.n_eff >= n_eff)):
            points = self.sample_shell()
            values = self.likelihood(points)
            self.points[0] = np.concatenate((self.points[0], points))
            self.log_l[0] = np.concatenate((self.log_l[0], values))
            self.n_like += len(points)
            if not self.explored and self.n_like >= self.explore_batches*len(points):
                self.explored = self.discard_exploration = True
                self.dropped = len(self.points[0])
        return self.explored and self.n_eff >= n_eff

    def posterior(self, equal_weight=False):
        assert not equal_weight
        cube, values = self.points[0][self.dropped:], self.log_l[0][self.dropped:]
        return cube, np.full(len(cube), -np.log(len(cube))), values


class NeverExplored(FakeSampler):
    explore_batches = 10**9


class IgnoresCallLimit(NeverExplored):
    def run(self, **settings):
        if settings["n_like_max"]:
            settings["n_like_max"] += 10**6
        return super().run(**settings)


class SyntheticClock:
    """A clock that only moves when told to, so that no test waits."""

    def __init__(self):
        self.seconds = 0.

    def __call__(self):
        return self.seconds

    def costs(self, seconds, evaluator=gaussian):
        """Return the evaluator with a price in seconds per batch."""
        def evaluate(cube):
            self.seconds += seconds
            return evaluator(cube)
        return evaluate


class TemporaryFit(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def config(self, **changes):
        """Settings of a small SYNTHETIC fit; writes the two description files."""
        source = self.root/"host"
        source.mkdir(exist_ok=True)
        for name in ("MODEL.json", "REFERENCE.json"):
            (source/name).write_text(json.dumps(dict(name=name)))
        config = dict(
            out=str(self.root/"fit"), context=str(source/"context.npz"),
            model=str(source/"MODEL.json"), reference=str(source/"REFERENCE.json"),
            package_sampler=sampling.PACKAGED_SAMPLER,
            runtime_revision=sampling.backend.BACKEND_REVISION, family="delayed", n_dim=12,
            seed=11, n_live=256, n_eff=128., n_shell=1, n_networks=2, f_live=.01,
            discard_exploration=True, max_calls=10**6, timeout_seconds=30., resume=False)
        return {**config, **changes}

    def fit(self, sampler=FakeSampler, evaluator=gaussian, **changes):
        return run_sampling(self.config(**changes), sampler, evaluator, double, {})

    def status(self):
        return read_json(self.root/"fit/status.json")

    def use_clock(self):
        clock = SyntheticClock()
        patcher = patch.object(sampling.time, "monotonic", clock)
        patcher.start()
        self.addCleanup(patcher.stop)
        return clock


class ResultTests(TemporaryFit):
    def test_finished_fit(self):
        state = self.fit(inputs=dict(context_sha256="a"*64))
        self.assertEqual((state["stage"], state["success"]), ("complete", True))
        self.assertTrue(state["native_numerical_targets_reached"])
        self.assertEqual((state["n_like"], state["posterior_rows"]), (384, 128))
        with np.load(self.root/"fit/posterior.npz", allow_pickle=False) as saved:
            self.assertEqual(saved["cube"].shape, (128, 12))
            np.testing.assert_array_equal(saved["theta"], 2.*saved["cube"])
            np.testing.assert_array_equal(saved["log_likelihood"], gaussian(saved["cube"]))
            self.assertAlmostEqual(np.exp(saved["log_weight"]).sum(), 1.)
            self.assertEqual((int(saved["n_like"]), int(saved["rows"])), (384, 128))
            self.assertTrue(saved["explored"])
        self.assertEqual(self.status(), json_ready(state))
        self.assertEqual(state["inputs"], dict(context_sha256="a"*64))
        self.assertEqual(state["workers"], 0)
        self.assertNotIn("GPU", json.dumps(json_ready(state)).upper())
        self.assertEqual(sorted(p.name for p in (self.root/"fit").iterdir()),
                         ["MODEL.json", "REFERENCE.json", "checkpoint.hdf5", "config.json",
                          "posterior.npz", "status.json"])

    def test_any_dimension_and_batch_size(self):
        for n_dim, n_batch in ((5, 128), (10, 64), (14, 500)):
            state = self.fit(n_dim=n_dim, n_batch=n_batch, out=str(self.root/f"fit{n_dim}"))
            self.assertEqual(state["constructor"]["n_points_min"], n_dim+50)
            self.assertEqual(state["evaluation"]["batches"], state["n_like"]/n_batch)
            with np.load(state["posterior"]) as saved:
                self.assertEqual(saved["cube"].shape[1], n_dim)

    def test_every_shell_gets_enough_points(self):
        # Nautilus alone stops at the effective sample size, however few points a shell has. Then
        # the tails of a posterior can be missed (validation/calibration.py).
        self.assertEqual(self.fit()["posterior_rows"], 128)
        early = self.fit(n_shell=1000, max_calls=1024, resume=True)
        self.assertEqual((early["stage"], early["n_eff"]), ("stopped_early", 640.))
        self.assertIn("fewer than 1000 points", sampling.describe_result(early)[2])
        state = self.fit(n_shell=1000, resume=True)
        self.assertEqual((state["stage"], state["posterior_rows"]), ("complete", 1024))
        config = self.config(out=str(self.root/"standard"))
        del config["n_shell"]
        state = run_sampling(config, FakeSampler, gaussian, double, {})
        self.assertEqual((state["settings"]["n_shell"], state["posterior_rows"]), (4000, 4096))
        with self.assertRaisesRegex(ValueError, "n_shell is 0"):
            self.fit(n_shell=0, out=str(self.root/"none"))

    def test_unexplored_fit_reports_no_sample_size_or_evidence(self):
        state = self.fit(NeverExplored, max_calls=1280)
        self.assertEqual((state["stage"], state["success"]), ("stopped_early", False))
        self.assertIsNone(state["n_eff"])
        self.assertIsNone(state["log_evidence"])
        self.assertEqual(state["while_exploring"]["n_eff"], 1280.)
        self.assertEqual(state["posterior_phase"], "exploration")
        code, result, text = sampling.describe_result(state)
        self.assertEqual((code, result["targets_reached"]), (3, False))
        self.assertIn("not explored to the end", text)

    def test_no_finite_likelihood_stops_early(self):
        nothing = self.use_clock().costs(1., lambda cube: np.full(len(cube), -np.inf))
        state = self.fit(NeverExplored, nothing, n_live=50, timeout_seconds=1e6)
        self.assertEqual(state["numerical_stop_reason"], "no_finite_likelihood")
        self.assertEqual((state["stage"], state["posterior_available"]), ("no_posterior", False))
        self.assertLess(state["n_like"], 10**6)
        self.assertEqual(sampling.describe_result(state)[0], 4)

    def test_nan_likelihood_is_an_error(self):
        with self.assertRaisesRegex(FloatingPointError, "finite number or -inf"):
            self.fit(evaluator=lambda cube: np.full(len(cube), np.nan))
        self.assertEqual(self.status()["stage"], "failed")
        self.assertEqual(self.status()["cumulative_charged_likelihood_rows"], 128)
        self.assertTrue((self.root/"fit/checkpoint.hdf5").is_file())

    def test_crash_does_not_look_like_a_wrong_input(self):
        with self.assertRaisesRegex(RuntimeError, "sampling failed: inside"):
            self.fit(evaluator=Mock(side_effect=ValueError("inside")))


class SettingsTests(TemporaryFit):
    def test_too_few_live_points_leave_no_folder(self):
        for n_live, n_dim in ((2, 12), (49, 12), (60, 60)):
            with self.assertRaisesRegex(ValueError, "live points are needed"):
                self.fit(n_live=n_live, n_dim=n_dim)
        for changes in (dict(n_eff=0.), dict(timeout_seconds=np.nan), dict(max_calls=127),
                        dict(n_batch=0), dict(workers=-1)):
            with self.assertRaises(ValueError):
                self.fit(**changes)
        self.assertFalse((self.root/"fit").exists())

    def test_folder_of_a_failed_start_can_be_used_again(self):
        with self.assertRaisesRegex(ValueError, "no sampler"):
            self.fit(Mock(side_effect=ValueError("no sampler")))
        self.assertTrue((self.root/"fit/config.json").is_file())
        self.assertEqual(self.fit()["stage"], "complete")

    def test_folder_with_only_a_failed_check_can_be_used_again(self):
        (self.root/"fit").mkdir()
        write_json(self.root/"fit/status.json", dict(stage="failed_setup_parity"))
        self.assertEqual(self.fit()["stage"], "complete")

    def test_finished_fit_is_not_overwritten(self):
        self.fit()
        before = (self.root/"fit/posterior.npz").read_bytes()
        with self.assertRaisesRegex(FileExistsError, "--resume"):
            self.fit()
        self.assertEqual((self.root/"fit/posterior.npz").read_bytes(), before)

    def test_resume_without_a_fit(self):
        with self.assertRaisesRegex(FileNotFoundError, "nothing to resume"):
            self.fit(resume=True)


class LimitTests(TemporaryFit):
    """Time and call limits, on a clock that only moves with the likelihood."""

    def hard_limits(self):
        limits, original = [], sampling.StopSignals

        def record(seconds):
            limits.append(seconds)
            return original(seconds)
        patcher = patch.object(sampling, "StopSignals", record)
        patcher.start()
        self.addCleanup(patcher.stop)
        return limits

    def test_normal_stop_keeps_every_row(self):
        clock, limits = self.use_clock(), self.hard_limits()
        state = self.fit(NeverExplored, clock.costs(1.), timeout_seconds=10.)
        self.assertEqual(state["numerical_stop_reason"], "time_limit")
        self.assertNotIn("interrupted_state_discarded", state)
        self.assertEqual(state["n_like"], 10*128)
        self.assertEqual(state["cumulative_charged_likelihood_rows"], 10*128)
        self.assertTrue(state["posterior_available"])
        self.assertEqual(limits, [70.])

    def test_hard_limit_grows_with_the_time_limit(self):
        limits = self.hard_limits()
        self.fit(timeout_seconds=3600.)
        self.assertEqual(limits, [3780.])

    def test_short_steps_add_up(self):
        clock, evaluator = self.use_clock(), None
        evaluator = clock.costs(4.)
        rows = [self.fit(NeverExplored, evaluator, timeout_seconds=6.)["n_like"]]
        for step in range(2, 5):
            state = self.fit(NeverExplored, evaluator, timeout_seconds=6.*step, resume=True)
            rows.append(state["n_like"])
        self.assertEqual(rows, sorted(set(rows)))
        self.assertEqual(sum(a["evaluation"]["requested_rows"] for a in state["attempts"]),
                         state["n_like"])

    def test_hard_stop_loses_only_the_last_steps(self):
        clock = self.use_clock()

        def stuck(cube):
            clock.seconds += 1.
            if clock.seconds > 95.:
                raise sampling.SamplingDeadline
            return gaussian(cube)
        state = self.fit(NeverExplored, stuck, timeout_seconds=100.)
        self.assertTrue(state["interrupted_state_discarded"])
        self.assertEqual(state["numerical_stop_reason"], "time_limit")
        self.assertTrue(state["posterior_available"])
        self.assertGreater(state["n_like"], 60*128)
        self.assertEqual(state["cumulative_charged_likelihood_rows"], 96*128)

    def test_time_of_a_failed_attempt_counts(self):
        clock = self.use_clock()

        def failing(cube):
            raise FloatingPointError("SYNTHETIC failure")
        with self.assertRaises(FloatingPointError):
            self.fit(evaluator=clock.costs(4., failing), timeout_seconds=10.)
        self.assertEqual(self.status()["remaining_sampling_seconds"], 6.)
        state = self.fit(evaluator=clock.costs(1.), timeout_seconds=10., resume=True)
        self.assertEqual(state["attempts"][1]["sampling_timeout_seconds"], 6.)
        self.assertEqual(state["cumulative_sampling_wall_seconds"], 7.)
        self.assertEqual(state["cumulative_charged_likelihood_rows"], 4*128)

    def test_call_limit_is_strict_for_any_batch_size(self):
        for n_batch in (128, 300):
            out = str(self.root/f"fit{n_batch}")
            state = self.fit(NeverExplored, n_batch=n_batch, max_calls=1000, out=out)
            self.assertEqual(state["n_like"], 1000//n_batch*n_batch)
            self.assertEqual(state["numerical_stop_reason"], "call_limit")

    def test_lost_rows_still_count(self):
        # The stand-in runs past its call limit, so its state is dropped.
        state = self.fit(IgnoresCallLimit, max_calls=128)
        self.assertEqual((state["n_like"], state["stage"]), (0, "no_posterior"))
        self.assertEqual(state["cumulative_charged_likelihood_rows"], 128)
        state = self.fit(IgnoresCallLimit, max_calls=256, resume=True)
        self.assertEqual(state["cumulative_charged_likelihood_rows"], 256)

    def test_spent_time_changes_no_product(self):
        clock = self.use_clock()
        self.fit(evaluator=clock.costs(5.), timeout_seconds=15.)
        files = {name: (self.root/"fit"/name).read_bytes()
                 for name in ("checkpoint.hdf5", "posterior.npz")}
        unused = Mock(side_effect=AssertionError("no sampler is needed"))
        state = self.fit(unused, timeout_seconds=15., resume=True)
        self.assertEqual(state["stage"], "sampling_budget_exhausted")
        self.assertTrue(state["posterior_available"])
        self.assertEqual(state["numerical_stop_reason"], "targets_reached")
        self.assertEqual(sampling.describe_result(state)[0], 0)
        state = self.fit(unused, timeout_seconds=15., n_eff=500., resume=True)
        code, _, text = sampling.describe_result(state)
        self.assertEqual(code, 3)
        self.assertIn("effective sample size of 128 of 500", text)
        self.assertIn("--timeout", text)
        for name, content in files.items():
            self.assertEqual((self.root/"fit"/name).read_bytes(), content)

    def test_spent_time_after_an_interrupted_second_attempt(self):
        clock = self.use_clock()
        first = self.fit(evaluator=clock.costs(1.), timeout_seconds=20.)

        def interrupted(cube):
            clock.seconds += 30.
            raise sampling.SamplingInterrupted
        with patch.object(sampling._Attempt, "check_saved_rows"):
            with self.assertRaises(KeyboardInterrupt):
                self.fit(evaluator=interrupted, n_eff=500., timeout_seconds=20., resume=True)
        shutil.move(self.root/"fit", self.root/"moved")
        state = self.fit(Mock(), timeout_seconds=20., resume=True, out=str(self.root/"moved"))
        self.assertEqual(state["stage"], "sampling_budget_exhausted")
        self.assertEqual(state["posterior"], str(self.root/"moved/posterior.npz"))
        self.assertEqual((state["n_eff"], state["n_like"]), (first["n_eff"], first["n_like"]))
        code, result, text = sampling.describe_result(state)
        self.assertEqual((code, result["targets_reached"]), (0, True))
        self.assertIn("finished", text)

    def test_spent_time_without_a_posterior(self):
        clock = self.use_clock()

        def failing(cube):
            raise FloatingPointError("SYNTHETIC failure")
        with self.assertRaises(FloatingPointError):
            self.fit(evaluator=clock.costs(40., failing))
        state = self.fit(Mock(), resume=True)
        code, _, text = sampling.describe_result(state)
        self.assertEqual((code, state["posterior_available"]), (4, False))
        self.assertIn("There is no posterior yet", text)


class ResumeTests(TemporaryFit):
    def test_more_samples_from_a_finished_fit(self):
        first = self.fit(n_eff=128.)
        state = self.fit(n_eff=512., resume=True)
        self.assertEqual((state["stage"], state["n_eff"]), ("complete", 512.))
        self.assertEqual(state["n_like"], first["n_like"]+384)
        self.assertEqual([a["n_eff_target"] for a in state["attempts"]], [128., 512.])

    def test_resumed_rows_equal_an_uninterrupted_fit(self):
        self.fit(n_eff=128.)
        parts = self.fit(n_eff=512., resume=True)
        whole = self.fit(n_eff=512., out=str(self.root/"whole"))
        with np.load(parts["posterior"]) as a, np.load(whole["posterior"]) as b:
            np.testing.assert_array_equal(a["cube"], b["cube"])

    def test_settings_that_change_the_random_numbers_are_locked(self):
        self.fit()
        for name, value in dict(seed=12, n_live=300, n_networks=1, n_batch=64, workers=2,
                                family="continuity4").items():
            with self.assertRaisesRegex(ValueError, f"started with {name}="):
                self.fit(resume=True, **{name: value})
        self.assertEqual(self.status()["stage"], "complete")

    def test_changed_context_is_refused(self):
        self.fit(inputs=dict(context_sha256="a"))
        with self.assertRaisesRegex(ValueError, "content differs"):
            self.fit(inputs=dict(context_sha256="b"), resume=True)

    def test_changed_likelihood_is_refused_without_a_recorded_hash(self):
        self.fit()
        with self.assertRaisesRegex(ValueError, "has changed by up to"):
            self.fit(evaluator=lambda cube: 1.3*gaussian(cube), n_eff=512., resume=True)
        # The refused attempt has not touched the record of the finished one.
        self.assertEqual(self.status()["stage"], "complete")
        self.assertEqual(len(self.status()["attempts"]), 1)

    def test_changed_description_is_refused(self):
        self.fit()
        config = self.config(resume=True, n_eff=512.)
        Path(config["model"]).write_text('{"name": "another model"}')
        with self.assertRaisesRegex(ValueError, "differs from .*fit/MODEL.json"):
            run_sampling(config, FakeSampler, gaussian, double, {})

    def test_fit_and_host_may_move(self):
        self.fit(runtime_code="/first/place")
        moved = self.root/"moved"
        moved.mkdir()
        for name in ("fit", "host"):
            shutil.move(self.root/name, moved/name)
        config = self.config(resume=True, n_eff=512., runtime_code="/other/place",
                             out=str(moved/"fit"), context=str(moved/"host/context.npz"),
                             model=str(moved/"host/MODEL.json"),
                             reference=str(moved/"fit/REFERENCE.json"))
        state = run_sampling(config, FakeSampler, gaussian, double, {})
        self.assertEqual(state["stage"], "complete")
        self.assertEqual(state["posterior"], str(moved/"fit/posterior.npz"))

    def test_likelihood_revision(self):
        self.fit()
        path = self.root/"fit/config.json"
        write_json(path, dict(read_json(path), runtime_revision="SYNTHETIC_OTHER_REVISION"))
        with self.assertRaisesRegex(ValueError, "likelihood revision SYNTHETIC_OTHER_REVISION"):
            self.fit(resume=True)

    def test_fit_of_version_0_1_can_continue(self):
        self.fit()
        path = self.root/"fit/config.json"
        old = read_json(path)
        for name in ("n_batch", "workers", "n_dim"):
            del old[name]
        write_json(path, dict(old, runtime_revision="HOSTSFH_NATIVE_DISCRETE_JAX_20261015_V1"))
        self.assertEqual(self.fit(n_eff=512., resume=True)["n_eff"], 512.)

    def test_failed_attempt_keeps_the_link_to_the_last_posterior(self):
        first = self.fit(NeverExplored, max_calls=1280)
        written = (self.root/"fit/posterior.npz").read_bytes()
        calls = []

        def failing(cube):
            calls.append(len(cube))
            if len(calls) > 1:  # The first call checks the saved rows.
                self.assertIsNotNone(self.status()["last_exported_posterior"])
                raise FloatingPointError("SYNTHETIC failure")
            return gaussian(cube)
        with self.assertRaises(FloatingPointError):
            self.fit(NeverExplored, failing, max_calls=5000, resume=True)
        state = self.status()
        self.assertEqual((state["stage"], state["posterior_available"]), ("failed", False))
        last = state["last_exported_posterior"]
        self.assertEqual((last["posterior"], last["posterior_rows"], last["n_like"]),
                         (first["posterior"], 1280, 1280))
        self.assertEqual((self.root/"fit/posterior.npz").read_bytes(), written)

    def test_stop_right_after_exploration_keeps_the_earlier_posterior(self):
        class Explores(FakeSampler):
            explore_batches = 20
        self.fit(Explores, max_calls=1280)
        # 20 batches, plus the 128 rows that the resume recomputes.
        state = self.fit(Explores, max_calls=21*128, resume=True)
        self.assertEqual((state["explored"], state["n_eff"]), (True, 0.))
        self.assertEqual((state["stage"], state["posterior_available"]), ("no_posterior", False))
        self.assertEqual(state["last_exported_posterior"]["n_like"], 1280)
        self.assertFalse(state["last_exported_posterior"]["explored"])
        code, result, text = sampling.describe_result(state)
        self.assertEqual((code, result["posterior_rows"]), (3, 1280))
        self.assertIn("not explored to the end", text)


class SignalTests(TemporaryFit):
    def test_signal_waits_for_the_likelihood_call(self):
        order = []
        with self.assertRaises(sampling.SamplingInterrupted):
            with sampling.StopSignals(60.) as stops:
                with stops.likelihood_call():
                    os.kill(os.getpid(), signal.SIGINT)
                    time.sleep(.01)
                    order.append("batch finished")
                order.append("not reached")
        self.assertEqual(order, ["batch finished"])

    def test_stuck_likelihood_call_is_left_after_a_while(self):
        with patch.multiple(sampling.StopSignals, patience=.05, repeat_seconds=.1):
            start = time.monotonic()
            with self.assertRaises(sampling.SamplingDeadline):
                with sampling.StopSignals(.01) as stops, stops.likelihood_call():
                    time.sleep(10.)
        self.assertLess(time.monotonic()-start, 5.)

    def test_signal_lost_in_a_callback_is_raised_at_the_next_call(self):
        with sampling.StopSignals(60.) as stops:
            with contextlib.suppress(sampling.SamplingInterrupted):
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(1.)
            with self.assertRaises(sampling.SamplingInterrupted):
                with stops.likelihood_call():
                    self.fail("a requested stop must not start another batch")

    def test_handlers_and_timer_are_restored(self):
        before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGALRM)
        with sampling.StopSignals(60.):
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 0.)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0.)
        self.assertEqual((signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGALRM)),
                         before)

    def test_fit_outside_the_main_thread(self):
        states = []
        thread = threading.Thread(target=lambda: states.append(self.fit()))
        thread.start()
        thread.join()
        self.assertEqual(states[0]["stage"], "complete")

    def test_ctrl_c_during_training(self):
        class Trains(NeverExplored):
            def sample_shell(self):
                if self.n_like == 1280:
                    try:  # scikit-learn does this around the training of a network.
                        os.kill(os.getpid(), signal.SIGINT)
                        time.sleep(1.)
                    except KeyboardInterrupt:
                        pass
                return super().sample_shell()
        start = time.monotonic()
        with self.assertRaisesRegex(KeyboardInterrupt, "--resume"):
            self.fit(Trains)
        self.assertLess(time.monotonic()-start, .9)
        self.assertEqual(self.status()["stage"], "interrupted")
        self.assertEqual(self.fit(resume=True)["stage"], "complete")


class WorkerPoolTests(unittest.TestCase):
    def test_workers(self):
        before = os.environ.get("OMP_NUM_THREADS")
        with sampling.worker_pool(2) as (likelihood_pool, pool):
            self.assertIsNone(likelihood_pool)
            self.assertEqual(pool.size, 2)
            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), before)
            self.assertEqual(pool.map(os.getenv, ["OMP_NUM_THREADS"]*4), ["1"]*4)
            self.assertEqual([type(p).__name__ for p in pool.processes], ["SpawnProcess"]*2)
            with self.assertRaisesRegex(RuntimeError, "worker process of the sampler died"):
                pool.map(os._exit, [1, 1])
        self.assertEqual(multiprocessing.active_children(), [])

    def test_ctrl_c_while_the_workers_start(self):
        """The signal reaches them before their first line of Python; they must not see it."""
        before = signal.getsignal(signal.SIGINT)
        with sampling.worker_pool(2) as (_, pool):
            self.assertIs(signal.getsignal(signal.SIGINT), before)
            for _ in range(20):
                for process in pool.processes:
                    os.kill(process.pid, signal.SIGINT)
                time.sleep(.02)
            self.assertEqual(pool.map(abs, [-1, -2]), [1, 2])

    def test_workers_stop_after_an_error(self):
        start = time.monotonic()
        with self.assertRaisesRegex(KeyError, "SYNTHETIC"):
            with sampling.worker_pool(1) as (_, pool):
                pool._executor.submit(time.sleep, 60.)
                raise KeyError("SYNTHETIC")
        self.assertEqual(multiprocessing.active_children(), [])
        self.assertLess(time.monotonic()-start, 30.)

    def test_no_workers(self):
        with sampling.worker_pool(0) as pool:
            self.assertIsNone(pool)


class QualityTests(unittest.TestCase):
    """Does the best model describe the data, and does the prior cut the posterior off?"""

    def photometry(self, **changes):
        """SYNTHETIC fluxes with correlated errors and one held band."""
        errors = np.array([3., 5., 2., 4.])
        correlation = np.eye(4)
        correlation[0, 1] = correlation[1, 0] = .8
        return {**dict(
            observed=np.array([103., 95., 50., 1e4]), absolute=np.array([0., 0., 1., 0.]),
            covariance=correlation*np.outer(errors, errors), fraction=np.full(4, .02),
            fit_index=np.array([0, 1, 2]), fit_mask=np.ones(3, bool)), **changes}

    def compare(self, flux=(100., 100., 50., 1.), **changes):
        return quality.compare_photometry(np.array(flux), self.photometry(**changes), "abcd")

    def test_chi_square_with_correlated_errors(self):
        result = self.compare()
        covariance = [[13., 12., 0.], [12., 29., 0.], [0., 0., 6.]]
        density = multivariate_normal([100., 100., 50.], covariance)
        expected = 2.*(density.logpdf([100., 100., 50.])-density.logpdf([103., 95., 50.]))
        self.assertAlmostEqual(result["chi_square"], expected)
        self.assertAlmostEqual(result["tail_probability"], chi2.sf(expected, 3))
        self.assertEqual((result["fitted_bands"], result["fits_data"]), (3, True))
        self.assertEqual([band["band"] for band in result["bands"]], ["a", "b", "c"])
        self.assertAlmostEqual(result["bands"][1]["pull"], -5./np.sqrt(29.))
        self.assertAlmostEqual(result["bands"][1]["error_ujy"], np.sqrt(29.))
        self.assertEqual((result["worst_band"], result["worst_pull"]),
                         ("b", result["bands"][1]["pull"]))

    def test_messages(self):
        good = dict(self.compare(), at_prior_limit=[])
        (text, is_warning), = quality.quality_messages(good)
        self.assertRegex(text, "^best model: chi-square 4.1 for 3 bands; worst band b, 0.9 sigma "
                         "below the model$")
        self.assertFalse(is_warning)
        bad = dict(self.compare(flux=(100., 100., 80., 1.)), at_prior_limit=[
            dict(parameter="delayed:age", limit=.1, unit="Gyr")])
        (misfit, first), (limit, second) = quality.quality_messages(bad)
        self.assertTrue(first and second)
        for words in ("does not fit the data: chi-square 1", "band c, ", "AB or Vega", "filter",
                      "redshift", "errors that are too small"):
            self.assertIn(words, misfit)
        self.assertIn("limit of the prior: delayed:age at 0.1 Gyr", limit)
        # Before the end of the exploration the best model can still be far away.
        (text, is_warning), = quality.quality_messages(bad, explored=False)
        self.assertEqual((text[:18], is_warning), ("best model so far:", False))
        self.assertEqual(quality.quality_messages(None), [])

    def test_fit_without_photometry(self):
        result = self.compare(fit_mask=np.zeros(3, bool))
        self.assertEqual((result["fitted_bands"], result["fits_data"], result["worst_band"]),
                         (0, True, None))
        self.assertEqual(quality.quality_messages(dict(result, at_prior_limit=[])), [])

    def limits(self, name, low, high, values):
        found = quality.limits_reached(np.array(values)[:, None], np.zeros(len(values)),
                                       [(low, high)], [name])
        return [(row["parameter"], row["limit"]) for row in found]

    def test_limits_of_the_prior(self):
        rng = np.random.default_rng(3)
        normal, half = rng.normal(size=4000), np.abs(rng.normal(size=4000))
        age, mass = ("I:delayed:age", .1, 12.8), ("continuity:massformed", 6., 13.)
        dust = "dust:Av", 0., 3.
        self.assertEqual(self.limits(*age, .1+.02*half), [("I:delayed:age", .1)])
        self.assertEqual(self.limits(*mass, 13.-.1*half), [("continuity:massformed", 13.)])
        self.assertEqual(self.limits(*mass, 6.+.1*half), [("continuity:massformed", 6.)])
        self.assertEqual(self.limits(*dust, 3.-.05*half), [("dust:Av", 3.)])
        # A young or a heavy galaxy whose posterior ends before the limit.
        self.assertEqual(self.limits(*age, .15+.01*normal), [])
        self.assertEqual(self.limits(*mass, 12.8+.05*normal), [])
        # Nothing known about the age; and limits where good fits often end.
        self.assertEqual(self.limits(*age, rng.uniform(.1, 12.8, 4000)), [])
        self.assertEqual(self.limits(*age, 12.8-.2*half), [])
        self.assertEqual(self.limits(*dust, .02*half), [])
        self.assertEqual(self.limits("delayed:tau", .1, 15., .1+.01*half), [])
        self.assertEqual(self.limits("delayed:metallicity", .05, 2.5, 2.5-.01*half), [])


class ReferenceRowTests(unittest.TestCase):
    """The 32 rows that tie the JAX likelihood to the prepared host."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"native_probes.npz"
        cube = np.random.default_rng(0).random((32, 5))
        self.arrays = dict(cube=cube, theta=2.*cube, total=gaussian(cube))

    def compare(self, evaluate=gaussian, **changes):
        np.savez(self.path, **{**self.arrays, **changes})
        return sampling.compare_reference_rows(self.path, evaluate, double, 5)

    def test_same_likelihood(self):
        result = self.compare()
        self.assertTrue(result["passed"])
        self.assertEqual((result["rows"], result["native_finite_rows"]), (32, 32))

    def test_rows_without_a_finite_value_prove_nothing(self):
        nothing = np.full(32, -np.inf)
        with self.assertRaisesRegex(ValueError, "only 0 of the 32 rows"):
            self.compare(lambda cube: nothing, total=nothing)

    def test_other_likelihood(self):
        with self.assertRaisesRegex(ValueError, "does not reproduce the reference rows"):
            self.compare(lambda cube: gaussian(cube)+1e-3)
        partly = self.arrays["total"].copy()
        partly[:3] = -np.inf
        with self.assertRaisesRegex(ValueError, "different rows are finite"):
            self.compare(total=partly)

    def test_wrong_shape(self):
        with self.assertRaisesRegex(ValueError, "must hold 32 rows of 5 parameters"):
            self.compare(cube=self.arrays["cube"][:, :4])


class CommandTests(TemporaryFit):
    def test_defaults(self):
        args = sampling.build_parser().parse_args(["--bundle", "b", "--out", "o", "--seed", "1"])
        self.assertEqual((args.n_live, args.n_eff, args.n_networks, args.n_batch, args.workers),
                         (1000, 1000., 2, 128, 4))
        self.assertEqual((args.timeout, args.maxcalls, args.n_shell), (3600., 2500000, 4000))

    def test_help(self):
        parser = sampling.build_parser()
        self.assertTrue(parser.format_help().startswith("usage: hostsfh fit "))
        for action in parser._actions:
            self.assertTrue(action.help, action.option_strings)
        for words in ("in seconds", "exit codes", "default: 1000", "default: 3600",
                      "130 stopped by Ctrl-C", '"fits_data": false'):
            self.assertIn(words, " ".join(parser.format_help().split()))

    def test_batches_have_the_compiled_shape(self):
        shapes = []

        def compiled(cube):
            shapes.append(cube.shape)
            return gaussian(cube)
        cube = np.random.default_rng(1).random((150, 5))
        np.testing.assert_array_equal(sampling.in_batches(compiled, 64, 5)(cube), gaussian(cube))
        self.assertEqual(shapes, [(64, 5)]*3)

    def bundle(self):
        self.config()
        host = self.root/"host"
        for name in ("context.npz", "context.schema.json", "native_probes.npz"):
            (host/name).touch()
        return host

    def paths(self, *arguments):
        return sampling.input_paths(*sampling.parse_arguments(arguments))

    def test_input_files(self):
        host, fit = self.bundle(), self.root/"fit"
        new = ("--out", str(fit), "--seed", "1")
        expected = {name: host/file for name, file in sampling.BUNDLE_FILES.items()}
        self.assertEqual(self.paths("--bundle", str(host), *new), expected)
        self.assertEqual(self.paths("--context", str(host/"context.npz"), *new), expected)
        with self.assertRaisesRegex(ValueError, "--bundle DIR"):
            self.paths(*new)
        (host/"native_probes.npz").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "native_probes.npz is missing"):
            self.paths("--bundle", str(host), *new)

    def test_resume_takes_everything_from_the_fit_folder(self):
        host, fit = self.bundle(), self.root/"fit"
        self.fit(n_live=300, n_eff=200., timeout_seconds=50.)
        args, _ = sampling.parse_arguments(["--resume", "--out", str(fit), "--n-eff", "900"])
        self.assertEqual((args.seed, args.family, args.n_live, args.n_batch, args.workers),
                         (11, "delayed", 300, 128, 0))
        self.assertEqual((args.n_eff, args.timeout, args.maxcalls), (900., 50., 10**6))
        (host/"MODEL.json").unlink()
        paths = self.paths("--resume", "--out", str(fit))
        self.assertEqual((paths["context"], paths["model"], paths["reference"]),
                         (host/"context.npz", fit/"MODEL.json", host/"REFERENCE.json"))

    def test_advice_for_a_stopped_fit(self):
        self.assertEqual(sampling.resume_advice("fits/my host"),
                         "Continue with: hostsfh fit --resume --out 'fits/my host'")
        for reason, option in (("time_limit", "--timeout N,"), ("call_limit", "--maxcalls N,"),
                               ("sampling_wall_cap", "--timeout N,")):  # The last from 0.1.
            self.assertIn(f"--out fit {option}", sampling.resume_advice("fit", reason))

    def test_descriptions(self):
        model = dict(mode="population_joint", sampled_parameter_order=["a", "b"],
                     likelihood_target="t")
        reference = dict(family="delayed", parameter_order=["a", "b"], spectral_target="t")
        self.assertEqual(sampling.check_descriptions(model, reference, None), "delayed")
        sampling.check_descriptions(dict(model, mode="spatial_population_joint"), reference, None)
        for bad_model, bad_reference, family, words in (
                (model, reference, "continuity4", "prepared for family 'delayed'"),
                (dict(model, mode="x"), reference, None, "mode 'x'"),
                (model, dict(reference, parameter_order=["b", "a"]), None, "different parameters"),
                (model, dict(reference, spectral_target="u"), None, "different likelihoods"),
                (model, dict(reference, family="x"), None, "unknown family 'x'")):
            with self.assertRaisesRegex(ValueError, words):
                sampling.check_descriptions(bad_model, bad_reference, family)


class FileTests(TemporaryFit):
    def test_json(self):
        path = self.root/"a.json"
        write_json(path, dict(array=np.arange(2.), bad=[np.nan, np.inf, -np.inf], path=path,
                              flag=np.bool_(True), number=np.float32(.5)))
        self.assertEqual(read_json(path), dict(array=[0., 1.], bad=[None, "inf", "-inf"],
                                               path=str(path), flag=True, number=.5))
        with self.assertRaises(TypeError):
            write_json(path, dict(bad=object()))
        self.assertEqual(read_json(path)["number"], .5)
        self.assertEqual([p.name for p in self.root.iterdir()], ["a.json"])
        path.write_text("{")
        with self.assertRaisesRegex(ValueError, "a.json is not valid JSON"):
            read_json(path)

    def test_hash(self):
        (self.root/"empty").touch()
        self.assertEqual(file_sha256(self.root/"empty")[:16], "e3b0c44298fc1c14")


@unittest.skipUnless(INFERENCE, "needs JAX and Nautilus")
class EndToEndTests(TemporaryFit):
    """The whole command with JAX and Nautilus on a SYNTHETIC host of one zone, no spectrum."""

    def command(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = sampling.main(["--out", str(self.root/"fit"), *arguments])
        self.assertEqual(out.getvalue().count("\n"), 1)
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_fit_resume_and_changed_data(self):
        from hostsfh.backends.jax.array_bundle import load_tree, save_tree
        from hostsfh.synthetic import write_bundle
        context = write_bundle(self.root/"SYNTHETIC_host", zones=1, spectra=0)/"context.npz"
        code, result, text = self.command(
            "--bundle", str(context.parent), "--seed", "1", "--n-live", "60", "--maxcalls", "1500",
            "--workers", "0")
        self.assertEqual((code, result["exit_code"], result["stage"]), (3, 3, "stopped_early"))
        self.assertIn("--n-live 60 is good for a quick look only", text)
        self.assertIn("--resume", text)
        status = self.status()
        self.assertEqual(status["settings"]["n_dim"], 5)
        self.assertEqual(status["inputs"]["context_sha256"], file_sha256(context))
        self.assertEqual(status["settings"]["native_setup_parity"]["native_finite_rows"], 32)
        with np.load(result["posterior"]) as saved:
            self.assertEqual(saved["theta"].shape, (result["posterior_rows"], 5))

        code, longer, text = self.command("--resume", "--maxcalls", "3000", "--allow-unfinished",
                                          "--quiet")
        self.assertEqual((code, longer["stage"]), (0, "stopped_early"))
        self.assertGreater(longer["n_like"], result["n_like"])
        self.assertEqual(text.count("\n"), 1+1)  # few live points; stopped early

        tree = load_tree(context)
        tree["likelihood"]["photometry"]["observed"] = 1.3*np.asarray(
            tree["likelihood"]["photometry"]["observed"])
        save_tree(context, tree)
        with self.assertRaisesRegex(ValueError, "does not reproduce the reference rows"):
            self.command("--resume", "--maxcalls", "4000")
        self.assertEqual(len(self.status()["attempts"]), 2)


@unittest.skipUnless(INFERENCE, "needs JAX and Nautilus")
class DataAndModelTests(TemporaryFit):
    """What ``hostsfh fit`` says about good and about wrong data of SYNTHETIC galaxies.

    The stand-in sampler draws near the best model, so that the command takes seconds.
    """

    def host(self, change=None, **options):
        """A SYNTHETIC host whose photometry ``change(observed, covariance)`` has modified."""
        from hostsfh.backends.jax.array_bundle import load_tree, save_tree
        from hostsfh.synthetic import write_bundle
        host = write_bundle(self.root/"SYNTHETIC_host", **{"zones": 1, "spectra": 0, **options})
        truth = read_json(host/"SYNTHETIC_truth.json")
        context = load_tree(host/"context.npz")
        theta = np.array(list(truth["parameters"].values()))
        self.centre = _numpy_model.cube_from_theta(theta, context["prior"])
        if change is not None:
            block = context["likelihood"]["photometry"]
            change(block["observed"], block["covariance"])
            save_tree(host/"context.npz", context)
            with np.load(host/"native_probes.npz") as rows:
                cube, theta = rows["cube"], rows["theta"]
            total = [_numpy_model.evaluate(row, context, truth["family"])["total"]
                     for row in theta]
            np.savez(host/"native_probes.npz", cube=cube, theta=theta, total=total)
        return host

    def command(self, host, *arguments, sampler=FakeSampler):
        centre = self.centre

        class Near(sampler):
            def sample_shell(self):
                return np.clip(centre+.02*(super().sample_shell()-.5), .001, .999)
        out, err = io.StringIO(), io.StringIO()
        with (patch("nautilus.Sampler", Near), contextlib.redirect_stdout(out),
              contextlib.redirect_stderr(err)):
            code = sampling.main(["--bundle", str(host), "--out", str(self.root/"fit"), "--seed",
                                  "1", "--n-eff", "1000", "--workers", "0", *arguments])
        return code, json.loads(out.getvalue() or "null"), err.getvalue().splitlines()

    def test_good_data(self):
        for options in (dict(), dict(zones=2, spectra=1, family="continuity4",
                                     held_bands=["toy_K"])):
            code, result, lines = self.command(self.host(**options))
            bands = 8 if not options else 10
            self.assertEqual((code, result["quality"]["fits_data"]), (0, True))
            self.assertRegex(lines[-1], f"^hostsfh fit: best model: chi-square [0-9.]+ for {bands} "
                             "bands; worst band toy_")
            self.assertNotIn("warning", "".join(lines))
            self.assertEqual(result["quality"]["at_prior_limit"], [])
            self.assertEqual(result["stop_reason"], "targets_reached")
            # status.json also has the model flux and the pull of every band.
            saved = self.status()["last_exported_posterior"]["quality"]
            self.assertEqual(len(saved["bands"]), bands)
            for band in saved["bands"]:
                self.assertAlmostEqual(band["pull"]*band["error_ujy"],
                                       band["observed_ujy"]-band["model_ujy"], places=6)
            self.assertAlmostEqual(sum(band["pull"]**2 for band in saved["bands"]),
                                   saved["chi_square"])
            shutil.rmtree(self.root/"fit")
            shutil.rmtree(self.root/"SYNTHETIC_host")

    def check_bad(self, change, worst):
        code, result, lines = self.command(self.host(change), "--quiet")
        self.assertEqual((code, len(lines)), (0, 1))
        self.assertIn("hostsfh fit: warning: the best model does not fit the data", lines[0])
        self.assertFalse(result["quality"]["fits_data"])
        self.assertLess(result["quality"]["tail_probability"], 1e-20)
        if worst:
            self.assertEqual(result["quality"]["worst_band"], worst)

    def test_vega_magnitude_taken_for_ab(self):
        def change(flux, covariance):
            flux[7] *= 10**(.4*2.699)
            covariance[7, 7] *= 10**(.8*2.699)
        self.check_bad(change, "toy_W1")

    def test_magnitudes_taken_for_fluxes(self):
        def change(flux, covariance):
            flux[:] = 23.9-2.5*np.log10(flux)
            covariance[:] = np.eye(len(flux))*.02**2
        self.check_bad(change, None)

    def test_ctrl_c(self):
        class Interrupted(NeverExplored):
            def sample_shell(self):
                if self.n_like == 1280:
                    os.kill(os.getpid(), signal.SIGINT)
                return super().sample_shell()
        host = self.host()
        code, result, lines = self.command(host, "--quiet", sampler=Interrupted)
        self.assertEqual((code, result, len(lines)), (130, None, 1))
        self.assertIn("stopped by the user; the state is saved", lines[0])
        self.assertIn("--resume", lines[0])
        shutil.rmtree(self.root/"fit")
        with patch.object(sampling, "input_paths", Mock(side_effect=KeyboardInterrupt)):
            code, _, lines = self.command(host)
        self.assertEqual((code, lines), (130, ["hostsfh fit: stopped by the user before sampling"]))


def slow_gaussian(cube):
    time.sleep(.02)
    return gaussian(cube)


@unittest.skipUnless(SLOW, "set HOSTSFH_SLOW_TESTS=1 for tests with the real sampler")
class RealSamplerTests(TemporaryFit):
    """SYNTHETIC 12-dimensional Gaussian, real Nautilus, real clock."""

    def real(self, evaluator=gaussian, **changes):
        from nautilus import Sampler
        state = self.fit(Sampler, evaluator, **{"n_eff": 1000., "timeout_seconds": 300., **changes})
        self.assertEqual(multiprocessing.active_children(), [])
        return state

    def assert_nothing_lost(self, state):
        self.assertNotIn("interrupted_state_discarded", state)
        self.assertEqual(sum(a["evaluation"]["requested_rows"] for a in state["attempts"]),
                         state["n_like"])

    def test_wall_stop_keeps_its_rows(self):
        for seconds, workers in ((8., 0), (12., 2)):
            state = self.real(slow_gaussian, n_live=1000, timeout_seconds=seconds, workers=workers,
                              out=str(self.root/f"fit{workers}"))
            self.assertEqual(state["numerical_stop_reason"], "time_limit")
            self.assert_nothing_lost(state)
            self.assertGreater(state["posterior_rows"], 0)

    def test_chain_of_short_steps_finishes(self):
        for step in range(1, 12):
            state = self.real(timeout_seconds=5.*step, resume=step > 1)
            self.assert_nothing_lost(state)
            if state["stage"] == "complete":
                break
        self.assertGreater(step, 1)
        self.assertLess(abs(state["log_evidence"]-log_evidence(12)), .2)

    def test_evidence_does_not_depend_on_the_batch_size(self):
        for n_batch in (128, 512):
            state = self.real(n_batch=n_batch, workers=2, out=str(self.root/f"fit{n_batch}"))
            self.assertLess(abs(state["log_evidence"]-log_evidence(12)), .2)

    def test_same_seed_and_workers_give_the_same_rows(self):
        for workers in (0, 2):
            rows = []
            for run in range(2):
                state = self.real(workers=workers, max_calls=15000,
                                  out=str(self.root/f"fit{workers}{run}"))
                with np.load(state["posterior"]) as saved:
                    rows.append(saved["cube"])
            np.testing.assert_array_equal(*rows)

    def test_ctrl_c_during_network_training(self):
        main = threading.main_thread().ident
        for workers, name in ((0, "_backprop"), (2, "train")):
            sent = []

            def watch():
                while not sent:
                    frame, names = sys._current_frames()[main], set()
                    while frame is not None:
                        names.add(frame.f_code.co_name)
                        frame = frame.f_back
                    if name in names:
                        sent.append(time.monotonic())
                        os.kill(os.getpid(), signal.SIGINT)
                    time.sleep(.0005)
            thread = threading.Thread(target=watch, daemon=True)
            thread.start()
            out = str(self.root/f"fit{workers}")
            with self.assertRaises(KeyboardInterrupt):
                self.real(workers=workers, out=out)
            self.assertLess(time.monotonic()-sent[0], 3.)
            thread.join()
            self.assertEqual(multiprocessing.active_children(), [])
            state = self.real(workers=workers, out=out, n_eff=200., resume=True)
            self.assertEqual(state["stage"], "complete")

    def test_workers_end_after_a_hard_stop_and_an_error(self):
        def stop_at(rows, error):
            def evaluate(cube):
                evaluate.rows += len(cube)
                if evaluate.rows > rows:
                    raise error
                return gaussian(cube)
            evaluate.rows = 0
            return evaluate
        state = self.real(stop_at(5000, sampling.SamplingDeadline()), workers=2)
        self.assertTrue(state["interrupted_state_discarded"])
        with self.assertRaisesRegex(MemoryError, "SYNTHETIC"):
            self.real(stop_at(5000, MemoryError("SYNTHETIC")), workers=2,
                      out=str(self.root/"error"))
        self.assertEqual(multiprocessing.active_children(), [])


@unittest.skipUnless(SLOW and INFERENCE, "set HOSTSFH_SLOW_TESTS=1 for whole processes")
class ProcessTests(TemporaryFit):
    """``hostsfh fit`` as its own process on SYNTHETIC hosts, with JAX on the CPU."""

    def setUp(self):
        super().setUp()
        # What pip installs as the command "hostsfh".
        self.script = self.root/"hostsfh"
        self.script.write_text("import sys\nfrom hostsfh.cli import main\n"
                               "if __name__ == '__main__':\n    sys.exit(main())\n")

    def host(self, zones, spectra):
        from hostsfh.synthetic import write_bundle
        return write_bundle(self.root/f"SYNTHETIC_{zones}_{spectra}", zones=zones, spectra=spectra)

    def start(self, host, *arguments, launcher=None):
        return subprocess.Popen(
            [sys.executable, *(launcher or [str(self.script)]), "fit", "--bundle", str(host),
             "--out", str(self.root/"fit"), "--seed", "1", *arguments],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)

    def assert_group_is_gone(self, process):
        time.sleep(1.)
        with self.assertRaises(ProcessLookupError):
            os.killpg(process.pid, 0)

    def test_process_ends_after_the_time_limit(self):
        host = self.host(zones=2, spectra=1)
        for launcher in ([str(self.script)], ["-m", "hostsfh"]):
            process = self.start(host, "--timeout", "8", launcher=launcher)
            out, err = process.communicate(timeout=90)
            self.assertIn("warning: stopped at the limit of 8 s", err)
            result = json.loads(out)
            self.assertEqual(result["exit_code"], 3)
            self.assertGreater(result["posterior_rows"], 0)
            if launcher == [str(self.script)]:
                self.assertEqual(process.returncode, 3)
            self.assert_group_is_gone(process)
            shutil.rmtree(self.root/"fit")

    def test_ctrl_c_in_the_terminal(self):
        process = self.start(self.host(zones=2, spectra=1))
        self.assertIn("ready after", process.stderr.readline())
        self.assertIn("exploring", process.stderr.readline())
        time.sleep(1.)
        sent = time.monotonic()
        os.killpg(process.pid, signal.SIGINT)
        _, err = process.communicate(timeout=30)
        self.assertLess(time.monotonic()-sent, 5.)
        self.assertEqual(process.returncode, 130)
        self.assertIn("continue with --resume", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(self.status()["stage"], "interrupted")
        self.assert_group_is_gone(process)

    def test_true_values_are_recovered(self):
        host = self.host(zones=1, spectra=0)
        process = self.start(host)
        out, err = process.communicate(timeout=300)
        result = json.loads(out)
        self.assertEqual((process.returncode, result["targets_reached"]), (0, True))
        self.assertTrue(result["quality"]["fits_data"])
        self.assertNotIn("warning", err)
        truth = read_json(host/"SYNTHETIC_truth.json")["parameters"]
        order = read_json(host/"MODEL.json")["sampled_parameter_order"]
        with np.load(self.root/"fit/posterior.npz") as saved:
            theta, weight = saved["theta"], np.exp(saved["log_weight"])
        mean = weight@theta
        width = np.sqrt(weight@(theta-mean)**2)
        for name, value, error in zip(order, mean, width):
            self.assertLess(abs(value-truth[name]), 4.*error, name)


if __name__ == "__main__":
    unittest.main()
