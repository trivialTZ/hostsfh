"""Tests of ``hostsfh export`` and ``load_fit_sfh`` on SYNTHETIC galaxies.

The posteriors are made here, with NumPy: parameter rows scattered around the truth of a SYNTHETIC
bundle, with weights from their likelihood. The expected numbers come from the NumPy model of
``tests/reference_model.py`` and from the public functions of the NumPy core.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

import numpy as np
from scipy.integrate import quad
from scipy.stats import chi2

import hostsfh
from hostsfh.backends.jax import BACKEND_REVISION, COMPATIBLE_REVISIONS
from hostsfh.backends.jax.array_bundle import load_tree, save_tree
from hostsfh.inference import products
from hostsfh.inference._files import file_sha256, read_json, write_json
from hostsfh.inference.load import _pick_rows
from hostsfh.inference.support import PACKAGED_BACKEND, PACKAGED_SAMPLER, check_fit_status
from hostsfh.posterior import (held_mixture, weighted_covariance, weighted_moments,
                               weighted_quantiles)
from hostsfh.synthetic import write_bundle
import reference_model as reference

HAVE_JAX = importlib.util.find_spec("jax") is not None
needs_jax = unittest.skipUnless(HAVE_JAX, "JAX is not installed")
if HAVE_JAX:
    from hostsfh.inference import export, export_fit, load_fit_sfh

EDGES = [.06, .1, .3, 1., 3., 5., 10., 12.]  # 0.5 Gyr is not an edge, and events fall outside.
STEEP = hostsfh.PowerLawDTD(1.34, .1, "steep")
TABLE = hostsfh.TabulatedDTD([.05, .4, .4, 2., 14.], [5., 2., 1., .6, .01], name="table")
DTDS = [hostsfh.preset("maoz-graur-2017"), STEEP, TABLE]
LOGISTIC = dict(name="width", kind="logistic", young_value=1., old_value=-1., transition_gyr=1.5,
                steepness=2.)


def write_fit(folder, rows=40, seed=1, change=None, **options):
    """Write a SYNTHETIC bundle and a fit of it; return the NumPy model of every row as well.

    ``change`` is a function that modifies the photometry before the fit.
    """
    bundle = write_bundle(folder/"bundle", **options)
    context = load_tree(bundle/"context.npz")
    if change is not None:
        change(context["likelihood"]["photometry"])
        save_tree(bundle/"context.npz", context)
    truth = read_json(bundle/"SYNTHETIC_truth.json")
    centre = reference.cube_from_theta(np.array(list(truth["parameters"].values())),
                                       context["prior"])
    cube = centre+.04*np.random.default_rng(seed).normal(size=(rows, len(centre)))
    cube = np.clip(cube, .001, .999)
    theta = np.array([reference.theta_from_cube(row, context["prior"]) for row in cube])
    model = [reference.evaluate(row, context, truth["family"]) for row in theta]
    log_likelihood = np.array([row["total"] for row in model])
    # Weights over a few natural logs, one row without weight, not normalized.
    log_weight = 3.*(log_likelihood-log_likelihood.max())/np.ptp(log_likelihood)
    log_weight[5] = -np.inf
    fit = folder/"fit"
    fit.mkdir()
    np.savez(fit/"posterior.npz", cube=cube, theta=theta, log_likelihood=log_likelihood,
             log_weight=log_weight, n_like=np.array(999), rows=np.array(rows))
    for name in ("MODEL.json", "REFERENCE.json"):
        shutil.copy(bundle/name, fit/name)
    write_json(fit/"status.json", dict(
        settings=dict(package_sampler=PACKAGED_SAMPLER, runtime_revision=BACKEND_REVISION,
                      runtime_code="/another/installation", family=truth["family"], seed=seed,
                      n_eff=20., context=str(bundle/"context.npz"),
                      native_setup_parity=dict(passed=True, rows=32)),
        backend=dict(likelihood_backend=PACKAGED_BACKEND),
        inputs=dict(context_sha256=file_sha256(bundle/"context.npz")),
        last_exported_posterior=dict(
            posterior_rows=rows, n_like=999, n_eff=25., explored=True, log_evidence=-3.,
            native_numerical_targets_reached=True)))
    return model, log_weight


def vega_for_ab(photometry):
    """The mistake of 2.7 mag in the last band, toy_W1."""
    photometry["observed"][7] *= 10**(.4*2.699)
    photometry["covariance"][7, 7] *= 10**(.8*2.699)


def change_status(fit, **values):
    status = read_json(fit/"status.json")
    for name, value in values.items():
        part = status["last_exported_posterior"] if name in status[
            "last_exported_posterior"] else status["settings"]
        part[name] = value
    write_json(fit/"status.json", status)


def arrays(path):
    with np.load(path, allow_pickle=False) as source:
        return {name: source[name] for name in source.files}


def quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


class Folder(unittest.TestCase):
    """One temporary folder per class, with a SYNTHETIC fit in ``root/fit``."""
    options = dict(family="delayed", zones=1, spectra=0)

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.model, cls.log_weight = write_fit(cls.root, **cls.options)

    def copy(self, name):
        """A second copy of the bundle and the fit in another folder."""
        for part in ("bundle", "fit"):
            shutil.copytree(self.root/part, self.root/name/part)
        return self.root/name

    def run_command(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = export.main([str(a) for a in arguments])
        return code, out.getvalue(), err.getvalue()

    def events_file(self):
        config = self.root/"both.json"
        write_json(config, dict(delay_edges_gyr=EDGES, dtds=[STEEP.to_dict()]))
        return config


@needs_jax
class ExportEqualsNumpy(Folder):
    """Two zones, a spectrum, two held bands, three DTDs with a jump, a response function."""
    options = dict(family="continuity4", zones=2, spectra=1, held_bands=["toy_J", "toy_g_inner"])
    dtds, zones = DTDS, ("inner", "outer", "global")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.out = cls.root/"out"
        cls.summary = quiet(export_fit, cls.root/"fit", cls.out, delay_edges_gyr=EDGES,
                            dtds=cls.dtds, response=LOGISTIC, chunk=16)
        cls.events = arrays(cls.out/"EVENT_SUMMARY.npz")
        cls.rows = arrays(cls.out/"FUNCTIONALS_PER_HISTORY.npz")
        sfh = load_fit_sfh(cls.root/"fit")
        cls.sfh = sfh.with_global() if len(sfh.zones) > 1 else sfh
        cls.kernels = hostsfh.convolve(cls.sfh, delay_edges_gyr=EDGES, dtds=cls.dtds)
        cls.used = np.isfinite(cls.log_weight)

    def test_histories_come_from_the_parameters(self):
        self.assertEqual(self.sfh.zones, self.zones)
        mass = np.array([row["sfh_mass"] for row in self.model])[self.used]
        parts = len(mass[0])
        np.testing.assert_allclose(self.sfh.formed_mass[:, :parts], mass, rtol=1e-10, atol=1e-3)
        np.testing.assert_allclose(self.sfh.log_weight, self.log_weight[self.used]
                                   - np.logaddexp.reduce(self.log_weight), atol=1e-12)
        self.assertEqual(self.sfh.host_id, read_json(self.root/"fit/REFERENCE.json")["host"])
        table = arrays(self.out/"SFH_SUMMARY.npz")
        moments = weighted_moments(self.sfh.formed_mass, self.sfh.log_weight)
        np.testing.assert_allclose(table["mean_formed_mass_per_age_cell"], moments["mean"],
                                   rtol=1e-11)
        np.testing.assert_allclose(table["sd_formed_mass_per_age_cell"], moments["sd"],
                                   rtol=1e-10, atol=1e-3)

    def test_mean_delay_bins_of_both_averages(self):
        weight = np.exp(self.sfh.log_weight)
        for conditioning, prefix in (("host", ""), ("event", "event_weighted_")):
            mean = quiet(self.kernels.mean, conditioning=conditioning)
            outside = self.kernels.outside_fraction(conditioning=conditioning)
            for z, zone in enumerate(self.zones):
                name = prefix+zone
                np.testing.assert_allclose(self.events[name+"_mean_Q"], mean[z], atol=1e-13)
                np.testing.assert_allclose(self.events[name+"_outside_grid_fraction"],
                                           outside[z], atol=1e-13)
                for d in range(len(self.dtds)):
                    w = weight*(self.kernels.relative_event_weight[:, z, d]
                                if conditioning == "event" else 1.)
                    np.testing.assert_allclose(
                        self.events[name+"_mean_Q_history_covariance"][d],
                        weighted_covariance(self.kernels.probability[:, z, d], np.log(w)),
                        atol=1e-13)
        np.testing.assert_allclose(np.exp(self.rows["log_relative_event_weight_per_history"])[
            self.used], self.kernels.relative_event_weight, rtol=1e-12)
        np.testing.assert_allclose(np.exp(self.rows["log_outside_event_weight_per_history"])[
            self.used], self.kernels.outside_event_weight, rtol=1e-11)

    def test_summary_has_the_numbers_of_the_core(self):
        for conditioning in ("event", "host"):
            expected = quiet(self.kernels.summary, conditioning=conditioning)
            actual = [row for zone in self.zones
                      for row in self.summary["zones"][zone]["delay_times"][conditioning]]
            self.assertEqual(len(actual), len(expected))
            for mine, core in zip(actual, expected):
                self.assertEqual(mine["draws_without_events"], 0)
                self.assertGreaterEqual(set(mine), set(core))
                for key, value in core.items():
                    message = f"{conditioning} {core['zone']} {core['dtd']} {key}"
                    if isinstance(value, float) or key.endswith(("_draws", "_gyr")):
                        np.testing.assert_allclose(mine[key], value, rtol=1e-10, err_msg=message)
                    else:
                        self.assertEqual(mine[key], value, message)
        if len(self.zones) > 1:
            share = self.kernels.zone_probability()
            for zone in ("inner", "outer"):
                np.testing.assert_allclose(self.summary["zone_probability"][zone], share[zone])
        self.assertEqual(self.summary, read_json(self.out/"SUMMARY.json"))

    def test_functions_of_delay(self):
        """Every row, the averages and the covariances against sums over a very fine grid."""
        edges = np.unique(np.concatenate((
            np.geomspace(.04, self.sfh.age_upper_gyr[-1], 6000), self.sfh.age_lower_gyr[1:],
            [.05, .1, .4, .5, 2.])))
        edges = edges[edges >= .04]
        fine = hostsfh.convolve(self.sfh, delay_edges_gyr=edges, dtds=self.dtds)
        centre = np.sqrt(edges[1:]*edges[:-1])
        values = np.array([np.log10(centre), centre < .5, -1.+2./(1.+(centre/1.5)**2)]).T
        mean = fine.probability @ values
        np.testing.assert_allclose(self.rows["functional_per_history"][self.used], mean, atol=3e-7)
        for conditioning, prefix in (("host", ""), ("event", "event_weighted_")):
            q = fine.mean(conditioning=conditioning)
            for z, zone in enumerate(self.zones):
                name = prefix+zone+"_functional_"
                total = np.einsum("dj,ja,jb->dab", q[z], values, values)
                expected = q[z] @ values
                total -= np.einsum("da,db->dab", expected, expected)
                np.testing.assert_allclose(self.events[name+"mean"], expected, atol=3e-7)
                np.testing.assert_allclose(self.events[name+"total_covariance"], total, atol=2e-6)
                for d in range(len(self.dtds)):
                    w = self.sfh.log_weight+(np.log(fine.relative_event_weight[:, z, d])
                                             if conditioning == "event" else 0.)
                    between = weighted_covariance(mean[:, z, d], w)
                    np.testing.assert_allclose(self.events[name+"between_history_covariance"][d],
                                               between, atol=1e-7)
                    np.testing.assert_allclose(
                        self.events[name+"within_event_covariance"][d]+between, total[d],
                        atol=2e-6)
        joint = weighted_covariance(self.rows["functional_per_history"], self.log_weight)
        np.testing.assert_allclose(self.events["joint_event_functional_covariance"], joint,
                                   atol=1e-14)

    def test_physical_numbers(self):
        grid = arrays(self.root/"bundle/history_grid.npz")
        sed = load_tree(self.root/"bundle/context.npz")["sed"]
        theta = arrays(self.root/"fit/posterior.npz")["theta"]
        expected = []
        for row, model in zip(theta, self.model):
            mass, names = model["sfh_mass"], read_json(self.root/"fit/MODEL.json")[
                "sampled_parameter_order"]
            metallicity = [value for name, value in zip(names, row) if "metallicity" in name]
            surviving = []
            for zone, z_sun in zip(mass, metallicity):
                live = [np.interp(z_sun, sed["metallicity_nodes"], column)
                        for column in grid["live_frac_grid"].T]
                per_template = np.add.reduceat(zone, sed["histogram_edge_index"][:-1])
                surviving.append(per_template @ live)
            if len(mass) > 1:
                mass = np.vstack((mass, mass.sum(axis=0)))
                surviving.append(sum(surviving))
            formed = mass.sum(axis=1)
            expected.append(np.column_stack((
                np.log10(formed), np.log10(surviving), mass @ grid["age_Gyr"]/formed,
                mass[:, grid["age_Gyr"] < .3].sum(axis=1)/formed)))
        np.testing.assert_allclose(self.rows["physical_per_history"], expected, rtol=1e-10)
        moments = weighted_moments(np.array(expected), self.log_weight)
        for z, zone in enumerate(self.zones):
            for k, name in enumerate(products.PHYSICAL_ORDER):
                for key in ("mean", "sd", "q16_q50_q84"):
                    np.testing.assert_allclose(self.summary["zones"][zone]["physical"][name][key],
                                               moments[key][z, k], rtol=1e-8, atol=1e-12)

    def test_held_bands(self):
        if "held_bands" not in self.options:
            self.assertIsNone(self.summary["held"])
            self.assertFalse((self.out/"HELD_PREDICTIONS.npz").exists())
            return
        held = self.summary["held"]
        np.testing.assert_allclose(held["difference_sigma"], np.divide(
            np.subtract(held["observed"], held["predictive_mean"]), held["predictive_sd"]))
        expected = held_mixture(*(np.array([row[name] for row in self.model]) for name in (
            "held_mean", "held_covariance", "held_log_score")), self.log_weight)
        table = arrays(self.out/"HELD_PREDICTIONS.npz")
        self.assertEqual(table["order"].tolist(), self.options["held_bands"])
        for name in ("predictive_mean", "predictive_covariance", "joint_log_score_nat"):
            np.testing.assert_allclose(table[name], expected[name], rtol=1e-9)
            np.testing.assert_allclose(self.summary["held"][name], expected[name], rtol=1e-9)


    def test_sampled_parameters(self):
        theta = arrays(self.root/"fit/posterior.npz")["theta"]
        moments = weighted_moments(theta, self.log_weight)
        names = read_json(self.root/"fit/MODEL.json")["sampled_parameter_order"]
        self.assertEqual(list(self.summary["parameters"]), names)
        for k, name in enumerate(names):
            for key, values in moments.items():
                np.testing.assert_allclose(self.summary["parameters"][name][key], values[k])

    def test_best_model(self):
        best = np.argmax([row["total"] for row in self.model])
        truth = read_json(self.root/"bundle/SYNTHETIC_truth.json")["photometry"]
        fitted = [i for i, band in enumerate(truth) if band["used"] == "fit"]
        quality, flux = self.summary["quality"], self.model[best]["photometry"][fitted]
        observed = np.array([truth[i]["flux_microjy"] for i in fitted])
        error = np.hypot([truth[i]["error_microjy"] for i in fitted], .01*flux)
        self.assertEqual([band["band"] for band in quality["bands"]],
                         [truth[i]["band"] for i in fitted])
        for key, expected in (("model_ujy", flux), ("observed_ujy", observed),
                              ("error_ujy", error), ("pull", (observed-flux)/error)):
            np.testing.assert_allclose([band[key] for band in quality["bands"]], expected)
        self.assertAlmostEqual(quality["chi_square"], np.sum(((observed-flux)/error)**2))
        # The rows of the test are only roughly near the truth, so either answer is possible.
        self.assertEqual(quality["fits_data"], chi2.sf(quality["chi_square"], len(fitted)) > 1e-4)


@needs_jax
class ExportEqualsNumpyOneZone(ExportEqualsNumpy):
    """One zone, photometry only, one DTD."""
    options, dtds, zones = dict(family="delayed", zones=1, spectra=0), [TABLE], ("global",)


@needs_jax
class AveragesAndDefinitions(Folder):
    def export(self, name, fit=None, **options):
        options = {"delay_edges_gyr": EDGES, "dtds": [STEEP], **options}
        return quiet(export_fit, fit or self.root/"fit", self.root/name, **options)

    def test_young_fraction_does_not_depend_on_the_bins(self):
        """With whole bins counted by their centre these two gave different answers."""
        coarse = self.export("coarse", delay_edges_gyr=[.1, .3, 1., 14.])
        fine = self.export("fine", delay_edges_gyr=np.geomspace(.1, 14., 300))
        for a, b in zip(coarse["zones"]["global"]["delay_times"]["host"],
                        fine["zones"]["global"]["delay_times"]["host"]):
            for name in ("young_fraction", "mean_log10_delay", "median_delay_gyr"):
                self.assertAlmostEqual(a[name], b[name], places=12)

    def test_rows_without_supernovae_spoil_only_the_host_average(self):
        """An onset later than the first stars of some rows: they make no supernovae."""
        oldest = arrays(self.root/"fit/posterior.npz")["theta"][:, 0]
        late = hostsfh.PowerLawDTD(1., float(np.median(oldest)), "late")
        with self.assertWarnsRegex(UserWarning, "'late': 20 .* have no supernovae at all"):
            summary = export_fit(self.root/"fit", self.root/"late", delay_edges_gyr=EDGES,
                                 dtds=[late, STEEP])
        times = summary["zones"]["global"]["delay_times"]
        self.assertIsNone(times["host"][0]["median_delay_gyr"])
        self.assertEqual(times["host"][0]["draws_without_events"], 20)
        for conditioning in ("event", "host"):  # late has no absolute rate.
            self.assertNotIn("rate_per_year", times[conditioning][0])
        table = arrays(self.root/"late/EVENT_SUMMARY.npz")
        self.assertTrue(np.isnan(table["global_mean_Q"][0]).all())
        self.assertTrue(np.isnan(table["joint_event_functional_covariance"][:2]).all())
        alone = self.export("steep")["zones"]["global"]["delay_times"]
        for conditioning in ("event", "host"):  # The other DTD is not affected.
            for name in ("median_delay_gyr", "young_fraction_draws", "ess"):
                np.testing.assert_allclose(times[conditioning][1][name],
                                           alone[conditioning][0][name], rtol=1e-12)
        kernels = hostsfh.convolve(load_fit_sfh(self.root/"fit"), delay_edges_gyr=EDGES,
                                   dtds=[late])
        np.testing.assert_allclose(table["event_weighted_global_mean_Q"][0],
                                   kernels.mean(conditioning="event")[0, 0], atol=1e-13)
        with self.assertWarnsRegex(UserWarning, "effective number of posterior draws"):
            expected = kernels.summary(conditioning="event")[0]
        self.assertAlmostEqual(times["event"][0]["median_delay_gyr"], expected["median_delay_gyr"])

    def test_mean_rate_counts_rows_without_supernovae_as_zero(self):
        fit = arrays(self.root/"fit/posterior.npz")
        weight = np.exp(fit["log_weight"]-fit["log_weight"].max())
        for onset, empty in ((float(np.median(fit["theta"][:, 0])), 20), (13.7, 39)):
            dtd = hostsfh.PowerLawDTD(1., onset, "late", rate_at_1gyr=1e-13)
            mass = np.array([row["sfh_mass"][0] for row in self.model])
            grid = arrays(self.root/"bundle/history_grid.npz")
            lower, upper = grid["age_lower_Gyr"], grid["age_upper_Gyr"]
            rate = 1e-13*mass/(upper-lower) @ dtd.integral(lower, upper)
            self.assertEqual(np.sum((rate == 0) & (weight > 0)), empty)
            summary = self.export(f"rate{empty}", dtds=[dtd])["zones"]["global"]["delay_times"]
            for conditioning, w in (("host", weight), ("event", weight*rate if rate.any()
                                                       else weight)):
                row = summary[conditioning][0]
                np.testing.assert_allclose(row["rate_per_year"], w @ rate/w.sum(), rtol=1e-9)
                np.testing.assert_allclose(row["rate_per_year_draws"], weighted_quantiles(
                    rate, w, (.16, .5, .84)), rtol=1e-9)
            self.assertIsNone(summary["host"][0]["median_delay_gyr"])

    def test_events_only_outside_the_bins_leave_the_other_numbers(self):
        """No events in the bins, but some later: only the mean of the bins has no value."""
        with self.assertWarnsRegex(UserWarning, "in the delay bins, so the 'host' mean of"):
            summary = export_fit(self.root/"fit", self.root/"early", delay_edges_gyr=[.05, .08],
                                 dtds=[STEEP])
        table = arrays(self.root/"early/EVENT_SUMMARY.npz")
        self.assertTrue(np.isnan(table["global_mean_Q"]).all())
        self.assertTrue(np.isnan(table["event_weighted_global_mean_Q"]).all())
        expected = self.export("usual_bins")["zones"]["global"]["delay_times"]["host"][0]
        row = summary["zones"]["global"]["delay_times"]["host"][0]
        self.assertAlmostEqual(row["median_delay_gyr"], expected["median_delay_gyr"], places=12)
        self.assertAlmostEqual(row["outside_grid_fraction"], 1.)

    def test_batches_and_storage_do_not_change_the_numbers(self):
        self.export("plain")
        self.export("large_batch", chunk=16384)
        self.export("odd_batch", chunk=7, memory_cap_bytes=1)
        for name in ("EVENT_SUMMARY", "FUNCTIONALS_PER_HISTORY", "SFH_SUMMARY"):
            expected = arrays(self.root/f"plain/{name}.npz")
            for other in ("large_batch", "odd_batch"):
                actual = arrays(self.root/f"{other}/{name}.npz")
                self.assertEqual(set(actual), set(expected))
                for key, value in expected.items():
                    if value.dtype.kind == "f":
                        np.testing.assert_allclose(actual[key], value, rtol=1e-8, atol=1e-13,
                                                   err_msg=key)
        with zipfile.ZipFile(self.root/"plain/FUNCTIONALS_PER_HISTORY.npz") as archive:
            self.assertEqual({item.compress_type for item in archive.infolist()},
                             {zipfile.ZIP_STORED})  # Compression took longer than the export.
        self.assertEqual(sorted(p.name for p in (self.root/"odd_batch").iterdir()),
                         ["EVENT_SUMMARY.npz", "FUNCTIONALS_PER_HISTORY.npz", "METADATA.json",
                          "SFH_SUMMARY.npz", "SUMMARY.json"])

    def test_max_draws_is_a_fair_subsample(self):
        everything = load_fit_sfh(self.root/"fit")
        some = load_fit_sfh(self.root/"fit", max_draws=20)
        self.assertLessEqual(len(some.log_weight), 20)
        for row in some.formed_mass:
            # Batches of another size are compiled anew and may differ in the last bit.
            same = np.isclose(row, everything.formed_mass, rtol=1e-12, atol=0)
            self.assertTrue(np.any(np.all(same, axis=(1, 2))))
        weight = np.random.default_rng(0).exponential(size=3000)
        rows, log_weight = _pick_rows(np.log(weight/weight.sum()), 1000)
        value = np.sin(np.arange(3000))
        self.assertAlmostEqual(np.exp(log_weight) @ value[rows]/1000,
                               weight @ value/weight.sum(), delta=.02)
        self.assertEqual(np.exp(log_weight).sum(), 1000)
        with self.assertRaisesRegex(ValueError, "max_draws"):
            load_fit_sfh(self.root/"fit", max_draws=0)


@needs_jax
class FilesOfAFit(Folder):
    """Fits and bundles that have moved, changed, or did not finish."""
    options = dict(family="delayed", zones=1, spectra=0, held_bands=["toy_J"])

    def export(self, folder, out="out", **options):
        return export_fit(folder/"fit", folder/out, delay_edges_gyr=EDGES, dtds=[STEEP], **options)

    def test_moved_fit_and_bundle(self):
        folder = self.copy("moved")
        change_status(folder/"fit", context="/gone/context.npz")
        with self.assertRaisesRegex(FileNotFoundError, "/gone/context.npz.*--bundle"):
            self.export(folder)
        moved = self.export(folder, bundle=folder/"bundle")
        self.assertEqual(moved["zones"], self.export(self.root, "original")["zones"])
        sfh = load_fit_sfh(folder/"fit", bundle=folder/"bundle", max_draws=5)
        self.assertEqual(sfh.zones, ("global",))

    def test_changed_data_are_refused(self):
        folder = self.copy("changed")
        context = load_tree(folder/"bundle/context.npz")
        context["likelihood"]["photometry"]["observed"][0] *= 1.01
        save_tree(folder/"bundle/context.npz", context)
        with self.assertRaisesRegex(ValueError, "content has changed"):
            self.export(folder, bundle=folder/"bundle")
        # Version 0.1 recorded no hash: the likelihood of the rows finds the change.
        status = read_json(folder/"fit/status.json")
        write_json(folder/"fit/status.json", dict(status, inputs={}))
        for function in (self.export, lambda _, bundle: load_fit_sfh(folder/"fit", bundle=bundle)):
            with self.assertRaisesRegex(ValueError, "39 of 39 checked posterior rows"):
                function(folder, bundle=folder/"bundle")
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["bundle", "fit"])
        # Nothing is left behind, so the same command works once the input is right.
        self.export(folder, bundle=self.root/"bundle")
        with self.assertRaisesRegex(FileExistsError, "out exists"):
            self.export(folder, bundle=self.root/"bundle")

    def test_wrong_descriptions_are_refused_before_any_work(self):
        folder = self.copy("descriptions")
        model, held = read_json(folder/"fit/MODEL.json"), "held_observables in MODEL.json"
        write_json(folder/"fit/MODEL.json", dict(model, held_observables=[]))
        with self.assertRaisesRegex(ValueError, held):
            self.export(folder)
        write_json(folder/"fit/MODEL.json", model)
        with self.assertRaisesRegex(ValueError, "of family 'delayed', not 'continuity4'"):
            self.export(folder, family="continuity4")
        write_json(folder/"other.json", dict(model, imf="another"))
        with self.assertRaisesRegex(ValueError, "other.json differs"):
            self.export(folder, model=folder/"other.json")
        with np.load(folder/"fit/posterior.npz") as source:
            half = {name: source[name][:20] for name in ("cube", "theta", "log_weight",
                                                         "log_likelihood")}
        np.savez(folder/"fit/posterior.npz", **half)
        with self.assertRaisesRegex(ValueError, "20 rows and is not the posterior described"):
            self.export(folder)
        self.assertFalse((folder/"out").exists())

    def test_fit_of_version_0_1_without_host_name(self):
        folder = self.copy("old")
        reference_json = read_json(folder/"fit/REFERENCE.json")
        del reference_json["host"]
        write_json(folder/"fit/REFERENCE.json", reference_json)
        status = read_json(folder/"fit/status.json")
        result = status.pop("last_exported_posterior")
        status["settings"]["runtime_revision"] = COMPATIBLE_REVISIONS[0]
        write_json(folder/"fit/status.json", dict(status, **result, posterior_available=True,
                                                  inputs={}))
        self.assertIsNone(self.export(folder)["host"])
        status["settings"]["runtime_revision"] = "ANOTHER_LIKELIHOOD"
        with self.assertRaisesRegex(ValueError, "revision 'ANOTHER_LIKELIHOOD'"):
            check_fit_status(status)
        status["settings"]["package_sampler"] = "another.sampler"
        with self.assertRaisesRegex(ValueError, "not written by 'hostsfh fit'"):
            check_fit_status(status)


@needs_jax
class CommandLine(Folder):
    def test_tables_and_files(self):
        config = self.root/"events.json"
        write_json(config, dict(delay_edges_gyr=EDGES, dtds=[STEEP.to_dict(), TABLE.to_dict()],
                                conditioning="event"))
        response = self.root/"response.json"
        write_json(response, dict(name="width", kind="tabulated", delay_gyr=[.1, 1., 10.],
                                  value=[1., .5, -1.], reference="SYNTHETIC"))
        code, out, err = self.run_command("--fit", self.root/"fit", "--events", config, "--out",
                                          self.root/"cli", "--response", response)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("SYNTHETIC-delayed-1zone", out)
        self.assertIn("a galaxy selected by its supernova", out)
        self.assertNotIn("without regard to supernovae", out)
        summary = read_json(self.root/"cli/SUMMARY.json")
        self.assertIn("width", summary["zones"]["global"]["delay_times"]["host"][1])
        self.assertEqual(hostsfh.dtd_from_dict(summary["dtds"][1]), TABLE)
        self.assertEqual(read_json(self.root/"cli/METADATA.json")["response"]["name"], "width")

    def test_single_files(self):
        fit, bundle = self.root/"fit", self.root/"bundle"
        code, out, _ = self.run_command(
            "--status", fit/"status.json", "--posterior", fit/"posterior.npz", "--context",
            bundle/"context.npz", "--model", bundle/"MODEL.json", "--reference",
            bundle/"REFERENCE.json", "--history-grid", bundle/"history_grid.npz", "--family",
            "delayed", "--json", "--events", self.events_file(), "--out", self.root/"single")
        self.assertEqual((code, json.loads(out)["family"]), (0, "delayed"))

    def test_json_line_has_the_results(self):
        code, out, _ = self.run_command("--fit", self.root/"fit", "--events", self.events_file(),
                                        "--out", self.root/"json", "--json")
        self.assertEqual((code, out.count("\n")), (0, 1))
        line = json.loads(out)
        self.assertEqual(line.pop("out"), str(self.root/"json"))
        self.assertEqual(line, read_json(self.root/"json/SUMMARY.json"))
        zone = line["zones"]["global"]
        self.assertGreater(zone["delay_times"]["event"][0]["median_delay_gyr"], .1)
        self.assertIn("log10_formed_mass", zone["physical"])
        self.assertIn("without white dwarfs", line["notes"]["physical"])

    def test_unfinished_fit_gives_a_warning(self):
        for explored, reason, texts in (
                (False, "time_limit", ("before the prior was explored", "--timeout N, where N")),
                (True, "call_limit", ("effective sample size of 3, below its target of 20",
                                      "--maxcalls N, where N")),
                (True, "sampling_wall_cap", ("--timeout N, where N",)),  # from version 0.1
                (True, None, ("effective sample size of 3",))):
            folder = self.copy(f"unfinished{explored}{reason}")
            change_status(folder/"fit", explored=explored, n_eff=3.,
                          native_numerical_targets_reached=False)
            write_json(folder/"fit/status.json", dict(read_json(folder/"fit/status.json"),
                                                      numerical_stop_reason=reason))
            code, out, err = self.run_command("--fit", folder/"fit", "--events",
                                              self.events_file(), "--out", folder/"out")
            self.assertEqual(code, 0)
            self.assertEqual(err.count("hostsfh export: warning"), 1)
            self.assertIn("hostsfh fit --resume --out", err)
            self.assertEqual("where N" in err, reason is not None)
            for text in texts:
                self.assertIn(text, err)
            self.assertIn("\nbest model so far: ", out)
            summary = read_json(folder/"out/SUMMARY.json")
            self.assertFalse(summary["posterior"]["targets_reached"])

    def test_help_describes_every_option(self):
        parser = export.build_parser()
        self.assertTrue(parser.format_usage().startswith("usage: hostsfh export "))
        for action in parser._actions:
            self.assertTrue(action.help, action.dest)


@needs_jax
class WrongUnit(Folder):
    """A Vega magnitude taken for AB in W1; two bands left out of the fit."""
    options = dict(family="delayed", zones=1, spectra=0, held_bands=["toy_r", "toy_K"],
                   change=vega_for_ab)

    def test_warning_and_table_of_held_bands(self):
        code, out, err = self.run_command("--fit", self.root/"fit", "--events",
                                          self.events_file(), "--out", self.root/"wrong")
        self.assertEqual((code, err.count("\n")), (0, 1))
        self.assertRegex(err, "^hostsfh export: warning: the best model does not fit the data: "
                         "chi-square [0-9]+ for 6 bands; worst band toy_W1, [0-9.]+ sigma above "
                         "the model")
        self.assertNotIn("best model:", out)
        summary = read_json(self.root/"wrong/SUMMARY.json")
        self.assertFalse(summary["quality"]["fits_data"])
        self.assertEqual(summary["quality"]["worst_band"], "toy_W1")
        for band, difference in zip(("toy_r", "toy_K"), summary["held"]["difference_sigma"]):
            self.assertRegex(out, f"\n{band} .* [+-][0-9.]+ sigma\n")
            self.assertIn(f"{difference:+.1f} sigma", out)


class Namespace(unittest.TestCase):
    def test_import_does_not_load_jax(self):
        code = ("import sys, hostsfh.inference as i; from hostsfh.inference.load import open_fit; "
                "i.load_fit_sfh; i.export_fit; print('jax' in sys.modules)")
        output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                check=True).stdout
        self.assertEqual(output.strip(), "False")


class IntegralsOverAgeCells(unittest.TestCase):
    """The quadrature against ``scipy.integrate.quad``; no JAX involved."""

    def grid(self, lower, upper):
        middle = .5*(np.array(lower)+upper)
        return products.AgeGrid(np.arange(len(lower)), np.empty(0, int), middle, np.array(lower),
                                np.array(upper), np.ones((1, 1)))

    def test_moments(self):
        lower, upper = [0., .1, .45, 3.], [.1, .45, 2.9, 13.8]  # wide cells and a gap
        tabulated = dict(name="table", kind="tabulated", delay_gyr=[.2, .7, 5.], value=[3., 1., 2.])
        for dtd in (STEEP, TABLE, hostsfh.PowerLawDTD(1., .04)):
            for definition in (dict(LOGISTIC, steepness=40.), tabulated):
                response = products.DelayResponse(definition)
                actual = products.delay_moments(dtd, self.grid(lower, upper), response)
                functions = [lambda t: 1., lambda t: t, np.log10, lambda t: float(t < .5),
                             response]
                functions += [lambda t, a=a, b=b: a(t)*b(t) for a in functions[2:]
                              for b in functions[2:]]
                kinks = sorted({*dtd.breakpoints_gyr, *response.breakpoints_gyr, .5, 1.5, 1.4, 1.6,
                                *lower[1:], *upper})
                for cell, (a, b) in enumerate(zip(lower, upper)):
                    cuts = [a, *[x for x in kinks if a < x < b], b]
                    for k, function in enumerate(functions):
                        expected = sum(quad(lambda t: float(dtd.rate(t)*function(t)), x, y,
                                            epsabs=1e-13, epsrel=1e-12)[0]
                                       for x, y in zip(cuts, cuts[1:]) if x > 0 or y > .05)
                        self.assertAlmostEqual(actual[cell, k], expected, delta=2e-10,
                                               msg=f"{dtd} {response.kind} {cell} {k}")

    def test_onset_after_the_last_cell(self):
        grid = self.grid([0., .1], [.1, .3])
        late = hostsfh.PowerLawDTD(1., 1.)
        self.assertFalse(products.delay_moments(late, grid).any())
        self.assertEqual(products.delay_arrays([late], grid, EDGES)["pieces"]["weight"].sum(), 0.)

    def test_response_file_is_checked(self):
        for change, message in ((dict(kind="cubic"), "kind must be"), (dict(slope=1.), "unknown"),
                                (dict(steepness=-1.), "steepness"),
                                (dict(name="mean_log10_delay_gyr"), "name")):
            with self.assertRaisesRegex(ValueError, message):
                products.DelayResponse({**LOGISTIC, **change})
        with self.assertRaisesRegex(ValueError, "missing: value"):
            products.DelayResponse(dict(name="x", kind="tabulated", delay_gyr=[1., 2.]))


class AgeGrids(Folder):
    def test_rounding_is_accepted_and_real_differences_are_not(self):
        sed = load_tree(self.root/"bundle/context.npz")["sed"]
        grid = arrays(self.root/"bundle/history_grid.npz")
        path = self.root/"grid.npz"
        for name in ("age_Gyr", "age_width_years"):
            np.savez(path, **dict(grid, **{name: grid[name]*(1.+4e-14)}))
            products.load_age_grid(path, sed)
            np.savez(path, **dict(grid, **{name: grid[name]*(1.+1e-6)}))
            with self.assertRaisesRegex(ValueError, "does not belong to this host"):
                products.load_age_grid(path, sed)
        np.savez(path, **dict(grid, live_frac_grid=grid["live_frac_grid"][:, :-1]))
        with self.assertRaisesRegex(ValueError, "live_frac_grid"):
            products.load_age_grid(path, sed)

    def test_cells_without_width_are_left_out(self):
        """Some grids end with a cell of negative width that never holds any mass."""
        sed = load_tree(self.root/"bundle/context.npz")["sed"]
        grid = arrays(self.root/"bundle/history_grid.npz")
        extended = {name: np.append(grid[name], value) for name, value in (
            ("age_Gyr", 14.), ("age_lower_Gyr", 13.9), ("age_upper_Gyr", 13.8),
            ("age_width_years", -1e8))}
        np.savez(self.root/"longer.npz", live_frac_grid=grid["live_frac_grid"], **extended)
        sed = dict(sed, age_year=extended["age_Gyr"]*1e9,
                   age_width_year=extended["age_width_years"])
        result = products.load_age_grid(self.root/"longer.npz", sed)
        self.assertEqual(result.empty_cells.tolist(), [len(grid["age_Gyr"])])
        np.testing.assert_allclose(result.upper_gyr, grid["age_upper_Gyr"])


if __name__ == "__main__":
    unittest.main()
