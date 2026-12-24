"""Tests of the JAX likelihood against an independent NumPy/SciPy model (SYNTHETIC data)."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import stdtr
from scipy.stats import t as student_t

from hostsfh import synthetic
from hostsfh.backends.jax.array_bundle import check_context, load_tree, save_tree
from hostsfh.backends.jax.science_prior import prior_arrays
import reference_model as reference

HAVE_JAX = importlib.util.find_spec("jax") is not None
needs_jax = unittest.skipUnless(HAVE_JAX, "JAX is not installed")
FAMILIES = ("delayed", "continuity4")

if HAVE_JAX:
    import jax
    from hostsfh.backends.jax import science_likelihood, science_model
    from hostsfh.backends.jax.science_prior import transform


def random_rows(context, count, seed=0):
    """Unit-cube rows and the matching parameters from the NumPy prior."""
    cube = np.random.default_rng(seed).uniform(.02, .98, (count, len(context["prior"]["kind"])))
    return cube, np.array([reference.theta_from_cube(row, context["prior"]) for row in cube])


def flip_spectrum(context):
    """The same context with the sign of its spectrum reversed."""
    exposure = context["likelihood"]["spectra"][0]
    exposure = dict(exposure, white_y=-exposure["white_y"])
    return dict(context, likelihood=dict(context["likelihood"], spectra=(exposure,)))


@needs_jax
class EveryStageAgreesWithNumpy(unittest.TestCase):
    """Each stage of the likelihood, both families, all supported layouts."""

    def check(self, family, rows=6, **options):
        context = reference.random_context(family, **options)
        cube, theta = random_rows(context, rows)
        np.testing.assert_allclose(transform(cube, context["prior"], family), theta,
                                   rtol=1e-12, atol=1e-10)
        expected = [reference.evaluate(row, context, family) for row in theta]
        actual = jax.device_get(science_model.evaluate_theta(theta, context, family))

        def compare(name, value, **tolerance):
            np.testing.assert_allclose(value, np.array([row[name] for row in expected]),
                                       err_msg=name, **tolerance)

        compare("sfh_mass", actual["sfh_mass"], rtol=1e-11, atol=1e-3)
        compare("photometry", actual["photometry"], rtol=1e-11)
        compare("photometry_loglike", actual["photometry_loglike"], atol=1e-8)
        compare("held_mean", actual["held_mean"], rtol=1e-10)
        scale = np.max(np.abs(actual["held_covariance"]), initial=0)
        compare("held_covariance", actual["held_covariance"], atol=1e-10*scale)
        compare("held_log_score", actual["held_log_score"], atol=1e-8)
        compare("spectra_loglike", actual["spectra_loglike"], atol=1e-7)
        compare("total", actual["total"], atol=1e-7)
        self.assertTrue(np.all(actual["valid"]))
        compare("total", science_model.loglike_cube(cube, context, family), atol=1e-7)
        return context, theta, expected

    def test_two_zones_two_spectra(self):
        for family in FAMILIES:
            with self.subTest(family):
                context, theta, expected = self.check(family, spectra=((60, 3), (50, 4)))
                physical = science_model.physical_from_theta(theta, context, family)
                np.testing.assert_allclose(physical["stellar_spectra"],
                                           [row["stellar"] for row in expected], rtol=1e-11)

    def test_two_zones_one_spectrum_without_held_bands(self):
        self.check("delayed", n_held=0, seed=3)

    def test_two_zones_photometry_only_with_unused_kinematic_parameters(self):
        self.check("continuity4", spectra=(), kinematics=True, seed=4)

    def test_one_zone_one_spectrum(self):
        self.check("continuity4", zones=1, seed=6)

    def test_photometry_only(self):
        self.check("delayed", zones=1, spectra=(), seed=7)
        self.check("delayed", zones=2, spectra=(), seed=8)

    def test_spectrum_too_noisy_to_fix_the_sign_of_its_amplitude(self):
        context, theta, expected = self.check("delayed", snr=.12, seed=5)
        # The positive-amplitude factor 2P matters here: compare with a flipped spectrum.
        flipped = flip_spectrum(context)
        total = [reference.evaluate(row, flipped, "delayed")["total"] for row in theta]
        change = np.abs(total-np.array([row["total"] for row in expected]))
        self.assertGreater(change.min(), .1)
        np.testing.assert_allclose(science_model.evaluate_theta(theta, flipped, "delayed")["total"],
                                   total, atol=1e-7)

    def test_empty_slots_change_nothing(self):
        context = reference.random_context(seed=9)
        _, theta = random_rows(context, 3)
        likelihood = context["likelihood"]
        phot, exposure = dict(likelihood["photometry"]), dict(likelihood["spectra"][0])
        for name in ("fit", "held"):
            phot[name+"_index"] = np.append(phot[name+"_index"], 0)
            phot[name+"_mask"] = np.append(phot[name+"_mask"], False)
        for name in ("response_index", "response_weight", "basis_sd", "white_y", "pixel_mask"):
            value = exposure[name]
            exposure[name] = np.concatenate((value, np.zeros_like(value[:2])))
        inverse = np.eye(len(exposure["white_y"]))
        inverse[:-2, :-2] = exposure["inverse_chol"]
        padded = dict(likelihood, photometry=phot,
                      spectra=(dict(exposure, inverse_chol=inverse),))
        expected = science_model.evaluate_theta(theta, context, "delayed")
        actual = science_model.evaluate_theta(theta, dict(context, likelihood=padded), "delayed")
        for name in ("total", "spectra_loglike", "photometry_loglike", "held_log_score"):
            np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=1e-10)
        np.testing.assert_allclose(actual["held_mean"][:, :2], expected["held_mean"], rtol=1e-12)
        np.testing.assert_allclose(actual["held_covariance"][:, :2, :2],
                                   expected["held_covariance"], rtol=1e-10)


@needs_jax
class SpectrumResponse(unittest.TestCase):
    """Velocity dispersion, velocity shift and line-spread function against SciPy."""

    @classmethod
    def setUpClass(cls):
        context = reference.random_context(n_model_wave=1500, step_kms=25., spectra=((90, 3),))
        cls.likelihood = context["likelihood"]
        rng = np.random.default_rng(1)
        steps = rng.normal(size=(4, 2, len(cls.likelihood["model_wave"])))
        cls.stellar = np.exp(np.cumsum(steps, axis=2)*.02)

    def test_dispersion_and_velocity(self):
        exposure = self.likelihood["spectra"][0]
        kinematics = np.array([[0., 0.], [130., 1.], [-500., 150.], [500., 400.]])
        expected = [reference.spectrum_model(s, k, self.likelihood, exposure)
                    for s, k in zip(self.stellar, kinematics)]
        response = jax.jit(science_likelihood._response)
        actual = response(self.stellar, kinematics, self.likelihood, exposure)
        np.testing.assert_allclose(actual, expected, rtol=1e-12)

    def test_shift_beyond_the_ends_of_the_grid(self):
        wave, dlog = self.likelihood["model_wave"], self.likelihood["dlog"]
        speed = self.likelihood["speed_kms"]
        velocity = np.array([0., 3*25., -90000., 45000.])
        spectrum = self.stellar[:, 0]
        expected = [np.interp(wave*np.exp(-v/speed), wave, s) for v, s in zip(velocity, spectrum)]
        actual = science_likelihood._shift(spectrum, velocity, speed, dlog)
        np.testing.assert_allclose(actual, expected, rtol=1e-11)

    def test_broadening_equals_scipy_for_small_and_large_batches(self):
        offsets = self.likelihood["kernel_offsets"]
        broaden = jax.jit(science_likelihood._broaden)
        sigma = np.array([0., 1., 150., 400.])/25.
        spectrum = self.stellar[:, 0]
        expected = np.array([gaussian_filter1d(s, w, mode="nearest", truncate=4.) if w else s
                             for s, w in zip(spectrum, sigma)])
        np.testing.assert_allclose(broaden(np.tile(spectrum, (32, 1)), np.tile(sigma, 32),
                                           offsets), np.tile(expected, (32, 1)), rtol=1e-13)
        for i in range(4):
            np.testing.assert_allclose(broaden(spectrum[i:i+1], sigma[i:i+1], offsets)[0],
                                       expected[i], rtol=1e-13)

    def test_program_contains_no_convolution(self):
        # XLA convolutions with one kernel per row are a hundred times slower on a CPU.
        context = reference.random_context()
        program = science_model.loglike_cube.lower(np.full((8, 12), .5), context, "delayed")
        self.assertIn("fft", program.as_text())
        self.assertNotIn("convolution", program.as_text())


@needs_jax
class PriorAndInvalidRows(unittest.TestCase):
    def test_prior_agrees_with_scipy_and_stays_inside_its_bounds(self):
        for family in FAMILIES:
            prior, names = prior_arrays(family, 12.1, zones=2, kinematics=True)
            n = len(names)
            edge = [0., np.nextafter(0., 1.), 1e-12, .5, 1-1e-12, np.nextafter(1., 0.), 1.]
            cube = np.concatenate((np.random.default_rng(2).random((200, n)),
                                   np.tile(edge, (n, 1)).T))
            theta = np.asarray(transform(cube, prior, family))
            expected = [reference.theta_from_cube(row, prior) for row in cube]
            np.testing.assert_allclose(theta, expected, rtol=1e-12, atol=2e-10)
            low, high = prior["physical_bounds"].T
            self.assertTrue(np.all((theta >= low) & (theta <= high)))
            np.testing.assert_allclose(
                [reference.cube_from_theta(row, prior) for row in theta], cube, atol=1e-10)
            np.testing.assert_array_equal(transform(cube[0], prior, family), theta[0])

    def test_every_corner_of_the_prior_has_a_finite_likelihood(self):
        for family in FAMILIES:
            context = reference.random_context(family, spectra=(), zones=1)
            n = len(context["prior"]["kind"])
            cube = np.full((2*n, n), .5)
            cube[range(n), range(n)], cube[range(n, 2*n), range(n)] = 0., 1.
            loglike = np.asarray(science_model.loglike_cube(cube, context, family))
            self.assertTrue(np.all(np.isfinite(loglike)), (family, loglike))

    def test_invalid_rows_are_minus_infinity_and_leave_the_others_alone(self):
        context = reference.random_context()
        cube, theta = random_rows(context, 7)
        good = np.asarray(science_model.evaluate_theta(theta, context, "delayed")["total"])
        bad = ((0, np.nan), (2, .04), (4, -1e-9), (10, np.nan), (11, -1.), (11, 400.001))
        for row, (column, value) in enumerate(bad, start=1):
            theta[row, column] = value
        total = np.asarray(science_model.evaluate_theta(theta, context, "delayed")["total"])
        self.assertEqual(total[0], good[0])
        np.testing.assert_array_equal(total[1:], -np.inf)
        cube[1, 3], cube[2, 0] = -.01, np.nan
        total = np.asarray(science_model.loglike_cube(cube, context, "delayed"))
        np.testing.assert_array_equal(np.isfinite(total), [True, False, False]+[True]*4)

    def test_wrong_number_of_parameters_is_explained(self):
        context = reference.random_context(zones=1, spectra=())
        with self.assertRaisesRegex(ValueError, "1 zone.*5 or 7"):
            science_model.evaluate_theta(np.ones((2, 12)), context, "delayed")
        with self.assertRaisesRegex(ValueError, "5 coordinates"):
            transform(np.ones((2, 12)), context["prior"], "delayed")

    def test_32_bit_jax_is_refused(self):
        context = reference.random_context(zones=1, spectra=())
        cube, theta = random_rows(context, 3)
        jax.config.update("jax_enable_x64", False)
        try:
            for call in (lambda: science_model.evaluate_theta(theta, context, "delayed"),
                         lambda: science_model.physical_from_theta(theta, context, "delayed"),
                         lambda: science_model.loglike_cube(cube, context, "delayed")):
                with self.assertRaisesRegex(RuntimeError, "64-bit"):
                    call()
        finally:
            jax.config.update("jax_enable_x64", True)


@needs_jax
class StudentCdf(unittest.TestCase):
    def test_agrees_with_scipy_in_the_tails_and_near_zero(self):
        points = np.array([-100., -10., -2., -1., -1e-6, 0., 1e-8, .3, 1., 2., 5., 10., 1e300])
        for df in (2., 6., 62., 849.):
            actual = science_likelihood._student_cdf(points, df)
            np.testing.assert_allclose(actual, stdtr(df, points), rtol=3e-11, atol=0)

    def test_shortcut_is_used_only_where_the_result_rounds_to_one(self):
        points = np.geomspace(1e-4, 1e4, 81)
        for df in (1.01, 2., 12., 849., 1e5):
            bound = np.asarray(science_likelihood._log_upper_tail_bound(points, df))
            tail = student_t.sf(points, df)
            self.assertTrue(np.all(np.log(tail[tail > 0]) <= bound[tail > 0]+2e-10))
        far = np.linspace(260., 410., 16)
        self.assertLess(np.max(science_likelihood._log_upper_tail_bound(far, 849.)),
                        science_likelihood._ROUNDS_TO_ONE)
        np.testing.assert_array_equal(science_likelihood._student_cdf(far, 849.), 1.)
        self.assertTrue(np.all(np.isposinf(
            science_likelihood._log_upper_tail_bound(np.array([-1., 0., np.nan]), 849.))))


class SyntheticBundles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.out = Path(self.folder.name)/"SYNTHETIC"

    def test_files_describe_the_same_galaxy(self):
        out = synthetic.write_bundle(self.out, family="continuity4", zones=2, spectra=1,
                                     held_bands=["toy_i"], truth={"O:dust:Av": .7})
        model, reference_file, truth = (json.loads((out/name).read_text()) for name in
                                        ("MODEL.json", "REFERENCE.json", "SYNTHETIC_truth.json"))
        context = load_tree(out/"context.npz")
        layout = check_context(context)
        self.assertEqual(layout, dict(family="continuity4", zones=2, n_dim=14, kinematics=True,
                                      bands=11, spectra=1))
        self.assertEqual(model["mode"], "population_joint")
        self.assertEqual(model["zones"], ["inner", "outer"])
        self.assertEqual(model["sampled_parameter_order"], reference_file["parameter_order"])
        self.assertEqual(model["likelihood_target"], reference_file["spectral_target"])
        self.assertEqual(len(model["model"]["passbands"]), 11)
        self.assertEqual(reference_file["held_observables"], ["toy_i"])
        self.assertIn("SYNTHETIC", reference_file["host"])
        self.assertEqual(truth["parameters"]["O:dust:Av"], .7)
        names = model["sampled_parameter_order"]
        theta = np.array([truth["parameters"][name] for name in names])
        self.assertAlmostEqual(reference.evaluate(theta, context, "continuity4")["total"],
                               truth["loglike"], places=9)
        with np.load(out/"history_grid.npz") as grid:
            width = (grid["age_upper_Gyr"]-grid["age_lower_Gyr"])*1e9
            np.testing.assert_allclose(width, context["sed"]["age_width_year"], rtol=1e-12)
            self.assertEqual(grid["live_frac_grid"].shape, (5, 23))
        for zone, mass in zip(("inner", "outer"), (theta[0], theta[6])):
            self.assertAlmostEqual(np.sum(truth["zones"][zone]["formed_mass_msun"])/10**mass, 1)
        with np.load(out/"native_probes.npz") as probes:
            self.assertEqual(probes["cube"].shape, (32, 14))
            self.assertTrue(np.all(np.isfinite(probes["total"])))
            # Half of the rows are near the truth; no random prior row fits as well.
            self.assertGreater(truth["loglike"], probes["total"][:16].max()+10)
            self.assertGreater(probes["total"][16:].max(), probes["total"][:16].max())

    def test_photometry_only_bundle_has_no_spectral_arrays(self):
        context = load_tree(synthetic.write_bundle(self.out, zones=1, spectra=0)/"context.npz")
        self.assertEqual(check_context(context)["n_dim"], 5)
        self.assertNotIn("model_wave", context["likelihood"])
        self.assertNotIn("spectral_index", context["sed"])

    def test_toy_templates_look_like_galaxies(self):
        wave = np.arange(3000., 9000., 5.)
        stars, _ = synthetic._templates(wave)
        colour = -2.5*np.log10(stars[..., wave == 4800]/stars[..., wave == 6300])[..., 0]
        self.assertTrue(np.all(np.diff(colour[3]) > 0))      # older is redder ...
        self.assertTrue(np.all(np.diff(colour[:, -1]) > 0))  # ... and so is metal-rich
        brightness = stars[3][:, wave == 5500][:, 0]
        self.assertTrue(np.all(np.diff(brightness[1:]) < 0))
        jump = stars[3][:, wave == 4060]/stars[3][:, wave == 3910]
        self.assertGreater(jump[-1], 1.6)
        self.assertLess(jump[0], 1.1)

    def test_same_seed_same_bundle_and_mistakes_are_named(self):
        first = synthetic.write_bundle(self.out/"a", zones=1, seed=5)
        second = synthetic.write_bundle(self.out/"b", zones=1, seed=5)
        for name in ("REFERENCE.json", "SYNTHETIC_truth.json"):
            self.assertEqual((first/name).read_text(), (second/name).read_text())
        for options, message in ((dict(truth={"age": 3}), "age"), (dict(zones=3), "zones"),
                                 (dict(truth={"delayed:age": 14.}, zones=1), "delayed:age"),
                                 (dict(held_bands=["g"]), "held_bands"),
                                 (dict(family="exponential"), "family")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                synthetic.write_bundle(self.out/"c", **options)
        with self.assertRaises(FileExistsError):
            synthetic.write_bundle(first)

    @needs_jax
    def test_saved_rows_agree_with_jax(self):
        for i, (family, zones, spectra) in enumerate((("delayed", 1, 0), ("delayed", 2, 1),
                                                      ("continuity4", 1, 2))):
            with self.subTest(family=family, zones=zones, spectra=spectra):
                out = synthetic.write_bundle(self.out/str(i), family=family, zones=zones,
                                             spectra=spectra, held_bands=["toy_z"], seed=i)
                context = load_tree(out/"context.npz")
                with np.load(out/"native_probes.npz") as probes:
                    cube, theta, total = (probes[k] for k in ("cube", "theta", "total"))
                np.testing.assert_allclose(transform(cube, context["prior"], family), theta,
                                           rtol=0, atol=1e-10)
                loglike = np.asarray(science_model.loglike_cube(cube, context, family))
                np.testing.assert_allclose(loglike, total, rtol=1e-10, atol=1e-6)


class NumericTreeFiles(unittest.TestCase):
    """``context.npz`` plus its schema: numbers only, no pickle."""

    def test_round_trip_and_refusal_of_objects(self):
        tree = dict(sed=dict(age=np.array([.1, 1.])), likelihood=(np.array([True, False]),))
        with tempfile.TemporaryDirectory() as directory:
            save_tree(Path(directory)/"context.npz", tree)
            actual = load_tree(Path(directory)/"context.npz")
            np.testing.assert_array_equal(actual["sed"]["age"], tree["sed"]["age"])
            np.testing.assert_array_equal(actual["likelihood"][0], [True, False])
            self.assertIsInstance(actual["likelihood"], tuple)
            with self.assertRaises(TypeError):
                save_tree(Path(directory)/"bad.npz", dict(executable=object()))

    def test_file_name_must_end_in_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("context", "host.a"):
                with self.assertRaisesRegex(ValueError, "npz"):
                    save_tree(Path(directory)/name, dict(x=1.))
                with self.assertRaisesRegex(ValueError, "npz"):
                    load_tree(Path(directory)/name)
            self.assertEqual(list(Path(directory).iterdir()), [])


class ContextCheck(unittest.TestCase):
    def test_layouts(self):
        for family, zones, spectra, kinematics, n_dim in (
                ("delayed", 1, (), False, 5), ("delayed", 2, (), True, 12),
                ("continuity4", 1, ((30, 3),), True, 8), ("continuity4", 2, (), False, 12)):
            context = reference.random_context(family, zones=zones, spectra=spectra,
                                               kinematics=kinematics)
            layout = check_context(context)
            self.assertEqual((layout["family"], layout["zones"], layout["n_dim"],
                              layout["kinematics"]), (family, zones, n_dim, kinematics))

    def test_the_wrong_array_is_named(self):
        def broken(section, name, value):
            context = reference.random_context()
            context[section][name] = value
            return context

        wave = reference.random_context()["likelihood"]["model_wave"]
        for context, message in (
                (broken("sed", "ionizing", np.zeros(3, bool)), "sed/ionizing"),
                (broken("likelihood", "photometry_weights", np.ones((8, 1))), "parameters"),
                (broken("likelihood", "model_wave", np.linspace(3300, 3500, len(wave))), "log"),
                (broken("sed", "histogram_edge_index", np.arange(15)*20), "histogram_edge_index"),
                (broken("likelihood", "kernel_offsets", np.arange(-5, 6.)), "kernel_offsets"),
                (broken("prior", "kind", np.zeros(10)), "velocity")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                check_context(context)


if __name__ == "__main__":
    unittest.main(verbosity=2)
