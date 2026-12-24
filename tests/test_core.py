"""Histories, event kernels, files and likelihood on small SYNTHETIC inputs. Offline."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_normal

from hostsfh import (EventKernels, PowerLawDTD, SFHPosterior, TabulatedDTD, convolve,
                     marginalize_dtd, preset, universe_age_gyr)
from hostsfh.events import bins_sharing_one_age_cell, cell_delay_integrals, history_kernels
from hostsfh.io import load_kernels, load_sfh, save_kernels, save_sfh
from hostsfh.likelihood import GaussianMeasurement, gaussian_logpdf
from hostsfh.posterior import held_mixture, weighted_moments, weighted_quantiles


def integrate(function, cuts):
    """Adaptive quadrature between neighbouring cuts, independent of the package."""
    return sum(quad(function, a, b, epsabs=0, epsrel=1e-12)[0] for a, b in zip(cuts, cuts[1:]))


class Histories(unittest.TestCase):
    def test_sfr_conversion_has_years_not_gyr_factor(self):
        sfh = SFHPosterior.from_sfr([[[2.]]], age_lower_gyr=[.1], age_upper_gyr=[.6],
                                    log_weight=[0.])
        self.assertEqual(sfh.formed_mass[0, 0, 0], 1e9)
        self.assertEqual(sfh.sfr_msun_per_gyr[0, 0, 0], 2e9)

    def test_one_sfr_per_draw_is_not_copied_to_all_ages(self):
        with self.assertRaisesRegex(ValueError, "one value for every cell"):
            SFHPosterior.from_sfr(np.ones((2, 1, 1)), age_lower_gyr=[0., 1., 2.],
                                  age_upper_gyr=[1., 2., 3.], log_weight=[0., 0.])

    def test_ages_in_years_or_myr_are_refused(self):
        edges = np.array([0., .1, 1., 13.])
        for factor, unit in ((1e9, "years"), (1e3, "Myr")):
            with self.subTest(unit), self.assertRaisesRegex(ValueError, "looks like " + unit):
                SFHPosterior(np.ones((1, 1, 3)), edges[:-1]*factor, edges[1:]*factor, [0.])

    def test_rounding_of_cell_edges_is_accepted_and_a_real_overlap_is_not(self):
        centre = np.linspace(6., 10.1, 42)
        half = .5*(centre[1] - centre[0])
        lower, upper = 10**(centre - half - 9), 10**(centre + half - 9)
        self.assertGreater((upper[:-1] - lower[1:]).max(), 0.)
        mass = np.arange(1., 43.)[None, None]
        shared = np.append(lower, upper[-1])
        grid = dict(delay_edges_gyr=[.04, .5, 13.], dtds=[PowerLawDTD(1.1, .04)])
        q = convolve(SFHPosterior(mass, lower, upper, [0.]), **grid).probability
        same = convolve(SFHPosterior(mass, shared[:-1], shared[1:], [0.]), **grid).probability
        np.testing.assert_allclose(q, same, rtol=1e-12)
        upper[3] *= 1.01
        with self.assertRaisesRegex(ValueError, "cell 3 ends at"):
            SFHPosterior(mass, lower, upper, [0.])

    def test_mass_older_than_the_universe_is_refused(self):
        self.assertAlmostEqual(universe_age_gyr(0.), 13.467, places=3)
        self.assertAlmostEqual(universe_age_gyr(.5), 8.426, places=3)
        cells = ([0., 1., 10.], [1., 10., 13.], [0.])
        limit = universe_age_gyr(.5)
        SFHPosterior([[[1., 1., 0.]]], *cells, max_age_gyr=limit)
        with self.assertRaisesRegex(ValueError, "Universe was 8.4"):
            SFHPosterior([[[1., 1., 1.]]], *cells, max_age_gyr=limit)

    def test_host_id_is_text(self):
        def build(host_id):
            return SFHPosterior([[[1.]]], [.1], [1.], [0.], host_id=host_id).host_id
        self.assertEqual(build(np.int64(7)), "7")
        self.assertIs(type(build(np.str_("a"))), str)
        for bad in (None, b"a", 1.5, ["a"]):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "host_id"):
                build(bad)

    def test_comparison_and_labels(self):
        sfh = SFHPosterior([[[1.], [2.]]], [.1], [1.], [0.], ("a", "b"), "SYNTHETIC",
                           "Kroupa 2001", 13.)
        twin = SFHPosterior(sfh.formed_mass, [.1], [1.], [3.], ("a", "b"), "SYNTHETIC",
                            "Kroupa 2001", 13.)
        self.assertIs(sfh == twin, False)
        self.assertTrue(sfh.equals(twin))
        self.assertIn(sfh, {sfh})
        self.assertFalse(sfh.equals(sfh.with_global()))
        self.assertEqual((sfh.with_global().imf, sfh.with_global().max_age_gyr),
                         ("Kroupa 2001", 13.))
        changed = SFHPosterior(sfh.formed_mass*(1 + 1e-6), [.1], [1.], [0.], ("a", "b"),
                               "SYNTHETIC", "Kroupa 2001", 13.)
        self.assertFalse(sfh.equals(changed))
        self.assertTrue(sfh.equals(changed, rtol=1e-5))


class Kernels(unittest.TestCase):
    def test_constant_sfr_inverse_delay_exact_across_cell_boundaries(self):
        # One constant-SFR population; an event edge cuts through a native cell.
        q, _, tail = history_kernels([[.3, .6]], [.1, .4], [.4, 1.],
                                     [3e8, 6e8], [.1, .25, 1.], [1.], [.1])
        np.testing.assert_allclose(q[0, 0], np.log([2.5, 4.]) / np.log(10.), atol=1e-14)
        np.testing.assert_array_equal(tail, 0.)

    def test_power_near_one_is_stable(self):
        args = ([[1.]], [.04], [10.], [9.96e9], [.04, .5, 10.])
        q1 = history_kernels(*args, [1.], [.04])[0]
        q2 = history_kernels(*args, [1.+1e-10], [.04])[0]
        np.testing.assert_allclose(q1, q2, atol=1e-9)

    def test_cell_integrals_against_quadrature(self):
        # The onset, one delay edge and one cell edge fall inside other intervals.
        dtd = PowerLawDTD(1.3, .07)
        lower, upper, edges = np.array([0., .2, 3.]), np.array([.2, 2., 12.]), [.1, .5, 6.]
        inside, below, above = cell_delay_integrals(dtd, lower, upper, edges)

        def expected(a, b, c, d):
            a, b = max(a, c, .07), min(b, d)
            return quad(lambda t: t**-1.3, a, b)[0] if b > a else 0.
        for c, (a, b) in enumerate(zip(lower, upper)):
            np.testing.assert_allclose(inside[c], [expected(a, b, .1, .5), expected(a, b, .5, 6.)],
                                       rtol=1e-10)
            self.assertAlmostEqual(below[c], expected(a, b, 0., .1), places=10)
            self.assertAlmostEqual(above[c], expected(a, b, 6., 99.), places=10)

    def test_global_mass_sum_precedes_event_normalization(self):
        sfh = SFHPosterior([[[1., 0.], [0., 10.]]], [.1, 1.], [1., 10.], [0.],
                           ("inner", "outer")).with_global()
        result = convolve(sfh, delay_edges_gyr=[.1, 1., 10.], dtds=[PowerLawDTD(1., .1)])
        # SFRs match, despite different masses. Exact 1/t integrals match.
        np.testing.assert_allclose(result.probability[0, -1, 0], [.5, .5])
        other = SFHPosterior([[[1., 0.], [0., 1.]]], [.1, 1.], [1., 10.], [0.],
                             ("inner", "outer")).with_global()
        result2 = convolve(other, delay_edges_gyr=[.1, 1., 10.], dtds=[PowerLawDTD(1., .1)])
        np.testing.assert_allclose(result2.probability[0, -1, 0], [10/11, 1/11])

    def test_wrong_units_and_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            SFHPosterior([[[1., 1.]]], [.1, .5], [1., 2.], [0.])
        with self.assertRaises(ValueError):
            history_kernels([[1.]], [.1], [1.], [.9], [.1, 1.], [1.], [.1])
        with self.assertRaises(ValueError):
            history_kernels([[1.]], [.1], [1.], [9e8], [.1, 1.], [np.nan], [.1])
        sfh = SFHPosterior([[[1.]]], [.1], [1.], [0.])
        with self.assertRaisesRegex(ValueError, "unit is Gyr"):
            convolve(sfh, delay_edges_gyr=[40., 1000.], dtds=[PowerLawDTD(1., .04)])
        with self.assertRaisesRegex(ValueError, "not a DTD"):
            convolve(sfh, delay_edges_gyr=[.1, 1.], dtds=[dict(power=1.)])

    def test_kernels_can_be_compared(self):
        sfh = SFHPosterior([[[1.]]], [.1], [1.], [0.])
        a, b = (convolve(sfh, delay_edges_gyr=[.1, 1.], dtds=[PowerLawDTD(1., .1)]) for _ in "ab")
        self.assertIs(a == b, False)
        self.assertIn(a, [b, a])


class Averages(unittest.TestCase):
    def test_host_and_event_conditioning_differ(self):
        sfh = SFHPosterior([[[1., 0.]], [[0., 1.]]], [.1, 1.], [1., 10.],
                           np.log([.5, .5]))
        result = convolve(sfh, delay_edges_gyr=[.1, 1., 10.], dtds=[PowerLawDTD(1., .1)])
        np.testing.assert_allclose(result.mean(conditioning="host")[0, 0], [.5, .5])
        np.testing.assert_allclose(result.mean(conditioning="event")[0, 0], [10/11, 1/11])
        with self.assertRaises(TypeError):
            result.mean()
        with self.assertRaisesRegex(ValueError, "'event' or 'host'"):
            result.mean(conditioning="galaxy")

    def test_event_average_is_right_for_galaxies_that_hosted_a_supernova(self):
        """Exact enumeration of a finite SYNTHETIC universe.

        Six star-formation histories with prior frequencies pi, and four possible
        data sets with P(D | H). Supernovae pick galaxies in proportion to
        pi(H) R(H). The posterior P(H | D) comes from the prior pi, without the
        rate. Averaged over the data sets that supernova hosts produce, the
        estimate must give back the true delay distribution of the supernovae.
        """
        rng = np.random.default_rng(0)
        mass = rng.dirichlet(np.ones(3), 6) * 10**rng.uniform(9, 11, 6)[:, None]
        prior = rng.dirichlet(np.ones(6))
        likelihood = rng.dirichlet(np.ones(4), 6)

        def kernels(weight):
            return convolve(SFHPosterior(mass[:, None], [0., .5, 3.], [.5, 3., 12.],
                                         np.log(weight)),
                            delay_edges_gyr=[.04, .5, 3., 12.], dtds=[PowerLawDTD(1.1, .04)])
        rate = kernels(prior).relative_event_weight[:, 0, 0]
        q = kernels(prior).probability[:, 0, 0]
        truth = (prior * rate) @ q / (prior @ rate)
        data_of_sn_hosts = (prior * rate) @ likelihood / (prior @ rate)

        def estimate(conditioning):
            return sum(p * kernels(prior * likelihood[:, k]).mean(conditioning=conditioning)[0, 0]
                       for k, p in enumerate(data_of_sn_hosts))
        np.testing.assert_allclose(estimate("event"), truth, atol=1e-14)
        self.assertGreater(np.abs(estimate("host") - truth).max(), .05)
        # Galaxies chosen without regard to supernovae: "host" is the right one.
        plain = sum(p * kernels(prior * likelihood[:, k]).mean(conditioning="host")[0, 0]
                    for k, p in enumerate(prior @ likelihood))
        np.testing.assert_allclose(plain, prior @ q, atol=1e-14)

    def test_zero_rate_retained_and_host_average_fails_explicitly(self):
        sfh = SFHPosterior([[[0.]], [[1.]]], [.1], [1.], np.log([.5, .5]))
        result = convolve(sfh, delay_edges_gyr=[.1, 1.], dtds=[PowerLawDTD(1., .1)])
        self.assertTrue(np.isnan(result.probability[0]).all())
        self.assertTrue(np.isnan(result.outside_grid_fraction[0]).all())
        with self.assertRaises(ValueError):
            result.mean(conditioning="host")
        np.testing.assert_allclose(result.mean(conditioning="event"), 1.)

    def test_one_empty_zone_or_dtd_does_not_block_the_others(self):
        mass = np.ones((50, 2, 2))
        mass[17, 1] = 0.
        sfh = SFHPosterior(mass, [0., 1.], [1., 10.], np.zeros(50),
                           ("inner", "outer")).with_global()
        kernels = convolve(sfh, delay_edges_gyr=[.04, 1., 10.],
                           dtds=[PowerLawDTD(1., .04, name="A")])
        with self.assertRaisesRegex(ValueError, "zone 'outer', DTD 'A': 1 of 50.*draw 17"):
            kernels.mean(conditioning="host")
        mean = kernels.mean(conditioning="host", on_undefined="nan")
        self.assertTrue(np.isnan(mean[1]).all())
        np.testing.assert_allclose(mean[[0, 2]].sum(axis=2), 1.)
        self.assertTrue(np.isfinite(kernels.mean(conditioning="event")).all())
        rows = kernels.summary(conditioning="host", on_undefined="nan")
        self.assertEqual([np.isfinite(row["median_delay_gyr"]) for row in rows],
                         [True, False, True])
        # Stars younger than the onset of the second DTD.
        young = SFHPosterior([[[1.]]], [0.], [.08], [0.])
        kernels = convolve(young, delay_edges_gyr=[.04, 1.],
                           dtds=[PowerLawDTD(1., .04), PowerLawDTD(1.34, .1, name="late")])
        for conditioning in ("host", "event"):
            with self.assertRaisesRegex(ValueError, "'late'"):
                kernels.mean(conditioning=conditioning)
            mean = kernels.mean(conditioning=conditioning, on_undefined="nan")
            np.testing.assert_array_equal(mean[0, :, 0], [1., np.nan])
            self.assertTrue(np.isnan(kernels.outside_fraction(conditioning=conditioning)[0, 1]))

    def test_outside_fraction_follows_the_conditioning(self):
        # Draw 0 is inside the grid, draw 1 entirely beyond it.
        sfh = SFHPosterior([[[1., 0.]], [[0., 50.]]], [.1, 2.], [2., 10.], [0., 0.])
        kernels = convolve(sfh, delay_edges_gyr=[.1, 2.], dtds=[PowerLawDTD(1., .1)])
        inside, outside = np.log(20.)/1.9, 50.*np.log(5.)/8.
        np.testing.assert_allclose(kernels.outside_event_weight[:, 0, 0], [0., outside])
        np.testing.assert_allclose(kernels.outside_fraction(conditioning="event"),
                                   outside/(inside + outside))
        np.testing.assert_allclose(kernels.outside_fraction(conditioning="host"), .5)
        with self.assertWarnsRegex(UserWarning, "outside the delay grid"):
            np.testing.assert_allclose(kernels.mean(conditioning="event"), 1.)
        q, _, tail = history_kernels([[1.]], [.1], [10.], [9.9e9], [1., 10.], [1.], [.1])
        np.testing.assert_allclose(q, 1.)
        np.testing.assert_allclose(tail, .5)

    def test_effective_sample_size(self):
        sfh = SFHPosterior([[[1.]], [[3.]]], [.1], [1.], [0., 0.])
        kernels = convolve(sfh, delay_edges_gyr=[.1, 1.], dtds=[PowerLawDTD(1., .1)])
        np.testing.assert_allclose(kernels.ess(conditioning="host"), 2.)
        np.testing.assert_allclose(kernels.ess(conditioning="event"), 16./10.)
        heavy = SFHPosterior(10.**np.arange(0, 100)[:, None, None], [.1], [1.], np.zeros(100))
        kernels = convolve(heavy, delay_edges_gyr=[.1, 1.], dtds=[PowerLawDTD(1., .1)])
        with self.assertWarnsRegex(UserWarning, "only 1.2 of 100 after weighting by the event"):
            kernels.summary(conditioning="event")

    def test_few_effective_draws_are_reported_whatever_the_cause(self):
        def warned(log_weight, mass=None, conditioning="host"):
            n = len(log_weight)
            mass = np.ones(n) if mass is None else mass
            sfh = SFHPosterior(np.reshape(mass, (n, 1, 1)), [.1], [1.], log_weight)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                convolve(sfh, delay_edges_gyr=[.1, 1.],
                         dtds=[PowerLawDTD(1., .1)]).summary(conditioning=conditioning)
                marginalize_dtd(sfh, [PowerLawDTD(1., .1)], delay_edges_gyr=[.1, 1.],
                                conditioning=conditioning)
            first, *second = (str(warning.message) for warning in caught) if caught else [""]
            self.assertEqual(second, [first]*bool(first))  # Both functions say the same.
            return first
        one = np.full(500, -40.)  # One draw has all the posterior weight.
        one[250] = 0.
        for conditioning in ("host", "event"):
            text = warned(one, conditioning=conditioning)
            self.assertRegex(text, "only 1.0 of 500, so the medians")
        half = np.where(np.arange(2000) < 90, 0., -40.)
        self.assertRegex(warned(half), "only 90 of 2000, so")
        self.assertRegex(warned([0., -9., -9., -9.]), "only 1.0 of 4, so")
        # 20,000 equal draws lose all but 1,000 to the event rate: many, but worth a word.
        mass = np.where(np.arange(20000) < 1000, 1e6, 1.)
        self.assertRegex(warned(np.zeros(20000), mass, "event"), "only 100. of 20000 after weight")
        # No false alarm: enough draws, or a small example made on purpose.
        self.assertEqual(warned(np.where(np.arange(2000) < 110, 0., -40.)), "")
        for n in (1, 2, 3, 20, 100, 101):
            self.assertEqual(warned(np.zeros(n)), "")
        self.assertEqual(warned(np.zeros(2), [1., 1e9], "event"), "")
        self.assertEqual(warned(np.zeros(4), [1., 2., 3., 4.], "event"), "")


class Summaries(unittest.TestCase):
    def test_constant_sfr_closed_forms(self):
        """Constant SFR for T and t**-1 above tmin: the delay is log-uniform."""
        tmin, age = .04, 12.
        edges = np.r_[0., .03, .3, 1.7, 6., age]  # Cells do not matter for a constant SFR.
        sfh = SFHPosterior(np.diff(edges)[None, None], edges[:-1], edges[1:], [0.])
        # A coarse delay grid must not matter either.
        kernels = convolve(sfh, delay_edges_gyr=[tmin, 5., age], dtds=[PowerLawDTD(1., tmin)])
        row, = kernels.summary(conditioning="event", probs=(.1, .5, .9))
        span = np.log(age/tmin)
        self.assertAlmostEqual(row["median_delay_gyr"], np.sqrt(tmin*age), places=13)
        self.assertAlmostEqual(row["mean_delay_gyr"], (age - tmin)/span, places=13)
        self.assertAlmostEqual(row["mean_log10_delay"], .5*np.log10(tmin*age), places=13)
        self.assertAlmostEqual(row["young_fraction"], np.log(.5/tmin)/span, places=13)
        np.testing.assert_allclose(row["delay_quantiles_gyr"],
                                   tmin*(age/tmin)**np.array([.1, .5, .9]), rtol=1e-13)
        for name in ("median_delay_gyr", "young_fraction"):
            np.testing.assert_allclose(row[name + "_draws"], row[name], rtol=1e-12)
        self.assertNotIn("rate_per_year", row)

    def test_every_number_against_quadrature(self):
        lower, upper = np.array([0., .3, 2., 8.]), np.array([.3, 1.5, 8., 13.])  # with a gap
        sfr = np.array([[1., 2., .5, 3.], [4., 0., 1., .1], [0., .2, 2., 9.]])
        prior = np.array([.2, .5, .3])
        sfh = SFHPosterior((sfr*(upper - lower))[:, None], lower, upper, np.log(prior))
        table = TabulatedDTD([.05, .4, .4, 3., 13.], [2., 1., 3., .5, .01], name="table")
        shapes = ((PowerLawDTD(1.34, .1), lambda t: t**-1.34*(t >= .1)),
                  (table, lambda t: float(table.rate(t))))
        kernels = convolve(sfh, delay_edges_gyr=[.04, 1., 13.], dtds=[d for d, _ in shapes])
        cuts = np.unique(np.r_[.05, .1, .4, .5, 3., lower[1:], upper])
        for conditioning in ("host", "event"):
            rows = kernels.summary(conditioning=conditioning)
            for d, (dtd, shape) in enumerate(shapes):
                def density(t, n):
                    cell = np.searchsorted(lower, t, side="right") - 1
                    return sfr[n, cell]*shape(t) if t < upper[cell] else 0.
                total = np.array([integrate(lambda t: density(t, n), cuts) for n in range(3)])
                weight = prior if conditioning == "host" else prior*total/(prior @ total)

                def average(function, stop=13.):
                    points = np.append(cuts[cuts < stop], stop)
                    return np.array([integrate(lambda t: function(t)*density(t, n), points)
                                     for n in range(3)])/total
                row = rows[d]
                self.assertEqual(row["zone"], "global")
                for key, function, stop in (("mean_delay_gyr", lambda t: t, 13.),
                                            ("mean_log10_delay", np.log10, 13.),
                                            ("young_fraction", lambda t: 1., .5)):
                    each = average(function, stop)
                    self.assertAlmostEqual(row[key], weight @ each, places=10, msg=key)
                    np.testing.assert_allclose(kernels.per_draw()[key][:, 0, d], each, rtol=1e-9)
                for p, q in zip((.16, .5, .84), row["delay_quantiles_gyr"]):
                    self.assertAlmostEqual(weight @ average(lambda t: 1., q), p, places=10)
                self.assertEqual(row["median_delay_gyr"], row["delay_quantiles_gyr"][1])
                for n, median in enumerate(kernels.per_draw()["median_delay_gyr"][:, 0, d]):
                    self.assertAlmostEqual(average(lambda t: 1., median)[n], .5, places=10)

    def test_two_spreads_are_not_the_same(self):
        # Two draws, all stars young or all old: each draw is sharp, the average is not.
        sfh = SFHPosterior([[[1., 0.]], [[0., 1.]]], [.1, 9.], [.11, 9.1], [0., 0.])
        row, = convolve(sfh, delay_edges_gyr=[.1, 1., 10.],
                        dtds=[PowerLawDTD(1., .04)]).summary(conditioning="host")
        self.assertLess(row["median_delay_gyr_draws"][0], .11)
        self.assertGreater(row["median_delay_gyr_draws"][2], 9.)
        self.assertAlmostEqual(row["young_fraction"], .5)
        np.testing.assert_allclose(row["young_fraction_draws"], [0., 0., 1.])

    def test_supernovae_per_year(self):
        dtd = PowerLawDTD(1.07, .04, rate_at_1gyr=.21e-12, imf="Kroupa 2001")
        # 1 Msun / yr for 10 Gyr. Most delays are outside this grid but still count.
        sfh = SFHPosterior([[[1e10]]], [0.], [10.], [0.], imf="kroupa2001")
        kernels = convolve(sfh, delay_edges_gyr=[.04, 1.], dtds=[dtd, PowerLawDTD(1., .1)])
        expected = .21e-12*1e9*quad(lambda t: t**-1.07, .04, 10., epsrel=1e-12)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rate = kernels.rate_per_year(conditioning="host")
        self.assertAlmostEqual(rate[0, 0]/expected, 1., places=10)
        self.assertTrue(np.isnan(rate[0, 1]))
        rows = kernels.summary(conditioning="event")
        self.assertAlmostEqual(rows[0]["rate_per_year"]/expected, 1., places=10)
        self.assertNotIn("rate_per_year", rows[1])
        other = SFHPosterior([[[1e10]]], [0.], [10.], [0.], imf="Salpeter 1955")
        with self.assertWarnsRegex(UserWarning, "Salpeter 1955"):
            convolve(other, delay_edges_gyr=[.04, 10.], dtds=[dtd]).rate_per_year(
                conditioning="host")
        with self.assertRaisesRegex(ValueError, "rate_at_1gyr"):
            convolve(sfh, delay_edges_gyr=[.04, 10.], dtds=[PowerLawDTD(1., .1)]).rate_per_year(
                conditioning="host")

    def test_rate_counts_draws_without_supernovae_as_zero(self):
        # Four equal draws of 3 Msun; in the first all stars are younger than the onset.
        dtd = PowerLawDTD(1.07, .04, rate_at_1gyr=.21e-12)
        mass = np.ones((4, 2, 3))
        mass[0, 0], mass[:, 1] = [1., 0., 0.], [1., 0., 0.]
        sfh = SFHPosterior(mass, [0., .03, 1.], [.03, 1., 12.], np.zeros(4), ("some", "none"))
        kernels = convolve(sfh, delay_edges_gyr=[.04, 13.], dtds=[dtd])
        one = .21e-12*1e9*(quad(lambda t: t**-1.07, .04, 1.)[0]/.97
                           + quad(lambda t: t**-1.07, 1., 12.)[0]/11.)*1e-9
        with self.assertRaisesRegex(ValueError, "'some'.*1 of 4 draws have no events"):
            kernels.summary(conditioning="host")
        for conditioning, mean, draws in (("host", .75*one, [0., one, one]),
                                          ("event", one, [one, one, one])):
            rate = kernels.rate_per_year(conditioning=conditioning)
            np.testing.assert_allclose(rate[:, 0], [mean, 0.], rtol=1e-12)
            some, none = kernels.summary(conditioning=conditioning, on_undefined="nan")
            self.assertAlmostEqual(some["rate_per_year"]/mean, 1., places=12)
            np.testing.assert_allclose(some["rate_per_year_draws"], draws, rtol=1e-12)
            self.assertEqual((none["rate_per_year"], none["rate_per_year_draws"]),
                             (0., [0., 0., 0.]))
            self.assertTrue(np.isnan(none["median_delay_gyr"]))
            self.assertEqual(np.isnan(some["median_delay_gyr"]), conditioning == "host")

    def test_zone_probability_uses_all_delays_and_leaves_out_global(self):
        sfh = SFHPosterior([[[1., 0.], [0., 9.]]], [.1, 1.], [1., 10.], [0.],
                           ("inner", "outer")).with_global()
        kernels = convolve(sfh, delay_edges_gyr=[.1, 2.], dtds=[PowerLawDTD(1., .1)])
        share = kernels.zone_probability()
        self.assertEqual(list(share), ["inner", "outer"])
        inner = np.log(10.)/.9
        np.testing.assert_allclose(share["inner"], inner/(inner + np.log(10.)))
        np.testing.assert_allclose(share["inner"] + share["outer"], 1.)
        single = convolve(SFHPosterior([[[1.]]], [.1], [1.], [0.]), delay_edges_gyr=[.1, 1.],
                          dtds=[PowerLawDTD(1., .1)])
        with self.assertRaisesRegex(ValueError, "two or more zones"):
            single.zone_probability()

    def test_bins_inside_one_age_cell_are_reported(self):
        edges = [.04, .1, .5, 1., 3., 10., 13.8]
        dtd = PowerLawDTD(1., .04)
        rng = np.random.default_rng(0)
        sfh = SFHPosterior(rng.random((20, 1, 2)), [0., 1.], [1., 13.8], np.zeros(20))
        kernels = convolve(sfh, delay_edges_gyr=edges, dtds=[dtd])
        groups = kernels.summary(conditioning="event")[0]["bins_sharing_one_age_cell"]
        self.assertEqual(groups, [[0, 1, 2], [3, 4, 5]])
        for group in groups:  # The split inside a group is the same for every galaxy.
            split = kernels.probability[:, 0, 0, group]
            split = split/split.sum(axis=1, keepdims=True)
            self.assertLess(np.ptp(split, axis=0).max(), 1e-14)

        def shared(cells):
            cells = np.array(cells)
            return bins_sharing_one_age_cell(
                cell_delay_integrals(dtd, cells[:-1], cells[1:], edges)[0])
        self.assertEqual(shared([0., .1, .5, 1., 3., 10., 13.8]), [])
        # A cell edge that misses a bin edge by rounding does not hide the group.
        self.assertEqual(shared([0., 1. + 1e-15, 13.8]), [[0, 1, 2], [3, 4, 5]])

    def test_average_over_uncertain_dtds(self):
        rng = np.random.default_rng(3)
        sfh = SFHPosterior(rng.gamma(3., 1., (40, 2, 4)), [0., .3, 1., 5.], [.3, 1., 5., 13.],
                           rng.normal(0., .3, 40), ("inner", "outer"))
        edges = [.04, .5, 3., 13.]
        one, two = PowerLawDTD(1.07, .04), PowerLawDTD(1.34, .1)
        for conditioning in ("event", "host"):
            kernels = convolve(sfh, delay_edges_gyr=edges, dtds=[one, two])
            mean = kernels.mean(conditioning=conditioning)
            same = marginalize_dtd(sfh, [one, one], delay_edges_gyr=edges,
                                   conditioning=conditioning)
            np.testing.assert_allclose(same.probability, mean[:, 0], rtol=1e-13)
            np.testing.assert_allclose(same.dtd_variance, 0., atol=1e-30)
            result = marginalize_dtd(sfh, [one, two], [3., 1.], delay_edges_gyr=edges,
                                     conditioning=conditioning)
            np.testing.assert_allclose(result.probability, .75*mean[:, 0] + .25*mean[:, 1])
            np.testing.assert_allclose(result.dtd_variance,
                                       .75*.25*(mean[:, 0] - mean[:, 1])**2)
            # Total variance of the mixture over draws and DTDs, computed directly.
            weight = np.exp(kernels.log_weight)[:, None, None]
            if conditioning == "event":
                weight = weight*kernels.relative_event_weight
            weight = weight/weight.sum(axis=0)*np.array([.75, .25])
            weight = np.broadcast_to(weight, (40, 2, 2))
            spread = (kernels.probability - result.probability[None, :, None])**2
            np.testing.assert_allclose(result.sfh_variance + result.dtd_variance,
                                       np.einsum("nzd,nzdb->zb", weight, spread), rtol=1e-12)
            rows = kernels.summary(conditioning=conditioning)
            young = np.array([[rows[2*z + d]["young_fraction"] for d in (0, 1)] for z in (0, 1)])
            np.testing.assert_allclose(result.statistics["young_fraction"]["mean"],
                                       young @ [.75, .25])
            np.testing.assert_allclose(result.statistics["young_fraction"]["dtd_sd"],
                                       np.sqrt(.1875)*np.abs(young[:, 0] - young[:, 1]))
        with self.assertRaisesRegex(ValueError, "weights"):
            marginalize_dtd(sfh, [one, two], [1.], delay_edges_gyr=edges, conditioning="event")


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.sfh = SFHPosterior([[[1., 2.], [2., 1.]], [[3., 1.], [4., 0.]]], [.1, 1.], [1., 9.],
                                np.log([.1, .9]), ("inner", "outer"), np.int64(12),
                                "Kroupa 2001", 13.)
        self.kernels = convolve(self.sfh, delay_edges_gyr=[.1, 1., 9.],
                                dtds=[PowerLawDTD(np.int64(1), .04, name="A"),
                                      PowerLawDTD(np.float32(1.5), .1),
                                      TabulatedDTD([.1, 1., 9.], [1., 1., .1])])

    def test_history_round_trip(self):
        path = self.root / "sfh.npz"
        save_sfh(path, self.sfh)
        self.assertTrue(load_sfh(path).equals(self.sfh))
        with self.assertRaises(FileExistsError):
            save_sfh(path, self.sfh)
        self.assertEqual([p.name for p in self.root.iterdir()], ["sfh.npz"])

    def test_first_version_of_the_history_file_still_loads(self):
        path = self.root / "old.npz"
        content = dict(schema_version=np.array(1), formed_mass_msun=np.ones((1, 1, 2)),
                       age_lower_gyr=[.1, 1.], age_upper_gyr=[1., 9.], log_weight=[0.],
                       zones=np.array(["global"]), host_id=np.array("SYNTHETIC"))
        np.savez(path, **content)
        loaded = load_sfh(path)
        self.assertEqual((loaded.host_id, loaded.imf, loaded.max_age_gyr), ("SYNTHETIC", "", None))
        for key, value, message in (("host_id", np.array(["SYNTHETIC"]), "host_id"),
                                    ("host_id", np.array(b"SYNTHETIC"), "host_id"),
                                    ("zones", np.array("global"), "zones"),
                                    ("schema_version", np.array(9), "schema_version")):
            np.savez(path, **{**content, key: value})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                load_sfh(path)
        del content["age_upper_gyr"]
        np.savez(path, **content)
        with self.assertRaisesRegex(ValueError, "lacks the arrays age_upper_gyr"):
            load_sfh(path)
        path.write_bytes(b"not an archive")
        with self.assertRaisesRegex(ValueError, "not an NPZ file written by hostsfh.io.save_sfh"):
            load_sfh(path)
        with path.open("wb") as stream:
            np.save(stream, np.ones(3))
        with self.assertRaisesRegex(ValueError, "not an NPZ file written by hostsfh.io.save_sfh"):
            load_sfh(path)

    def test_nobody_is_told_to_load_a_file_unsafely(self):
        save_sfh(self.root / "sfh.npz", self.sfh)
        content = (self.root / "sfh.npz").read_bytes()
        np.savez(self.root / "objects.npz", formed_mass_msun=np.array([dict(a=1)], dtype=object))
        (self.root / "text.npz").write_text('{"delay_edges_gyr": [0.04, 13]}')
        (self.root / "cut.npz").write_bytes(content[:len(content)//2])
        middle = content.index(b"PK", 10) - 40  # In the compressed data of the first array.
        (self.root / "damaged.npz").write_bytes(
            content[:middle] + bytes(40 - 4) + content[middle + 36:])
        for name, message in (("text.npz", "not an NPZ file"), ("cut.npz", "incomplete"),
                              ("objects.npz", "Python objects"), ("damaged.npz", "damaged")):
            with self.subTest(name), self.assertRaisesRegex(ValueError, message) as caught:
                load_sfh(self.root / name)
            self.assertIn(name, str(caught.exception))
            self.assertNotIn("allow_pickle", str(caught.exception))

    @unittest.skipIf(os.name != "posix" or os.geteuid() == 0, "needs a folder without permission")
    def test_read_only_folder_is_named(self):
        locked = self.root / "locked"
        locked.mkdir(mode=0o555)
        for write in (lambda: save_sfh(locked / "x", self.sfh),
                      lambda: save_kernels(locked / "x", self.kernels, conditioning="event",
                                           source="SYNTHETIC")):
            with self.assertRaisesRegex(PermissionError, "locked is read-only") as caught:
                write()
            self.assertEqual(caught.exception.filename, str(locked / "x"))

    def test_kernel_round_trip_gives_both_averages(self):
        out = self.root / "a" / "kernels"
        meta = save_kernels(out, self.kernels, conditioning="host", source="SYNTHETIC")
        self.assertEqual(meta, json.loads((out / "METADATA.json").read_text()))
        self.assertEqual(meta["host_id"], "12")
        self.assertEqual([row["dtd"] for row in meta["summary"][:3]],
                         ["A", "t^-1.5 from 0.1 Gyr", "table from 0.1 to 9 Gyr"])
        loaded = load_kernels(out)
        self.assertIsInstance(loaded, EventKernels)
        self.assertEqual(loaded.dtds, self.kernels.dtds)
        for conditioning in ("host", "event"):
            np.testing.assert_array_equal(loaded.mean(conditioning=conditioning),
                                          self.kernels.mean(conditioning=conditioning))
            np.testing.assert_array_equal(loaded.outside_fraction(conditioning=conditioning),
                                          self.kernels.outside_fraction(conditioning=conditioning))
        with self.assertRaisesRegex(ValueError, "sfh="):
            loaded.summary(conditioning="event")
        self.assertEqual(load_kernels(out, self.sfh).summary(conditioning="host"),
                         meta["summary"])
        with self.assertRaisesRegex(ValueError, "not the source"):
            load_kernels(out, self.sfh.with_global())

    def test_kernels_refuse_the_history_of_another_galaxy(self):
        """Two galaxies without a name and with equal weights look alike except in their rates."""
        cells = ([0., .5, 5.], [.5, 5., 13.], np.zeros(3))
        old = SFHPosterior(np.tile([0., 1., 9.], (3, 1, 1)), *cells)
        dtds = [preset("maoz-graur-2017")]
        kernels = convolve(old, delay_edges_gyr=[.04, .5, 13.], dtds=dtds)
        save_kernels(self.root / "k", kernels, conditioning="event", source="SYNTHETIC")
        self.assertEqual(load_kernels(self.root / "k", old).summary(conditioning="event"),
                         kernels.summary(conditioning="event"))
        for other in (np.tile([9., 1., 0.], (3, 1, 1)), 2.*old.formed_mass):
            with self.assertRaisesRegex(ValueError, "gives other event rates than the stored"):
                load_kernels(self.root / "k", SFHPosterior(other, *cells))
        # Draws without any supernova do not stand in the way.
        young = SFHPosterior(np.tile([1., 0., 0.], (3, 1, 1)), [0., .03, 5.], [.03, 5., 13.],
                             np.zeros(3))
        save_kernels(self.root / "y", convolve(young, delay_edges_gyr=[.04, 6.], dtds=dtds),
                     conditioning="event", source="SYNTHETIC", on_undefined="nan")
        load_kernels(self.root / "y", young)
        with np.load(self.root / "y" / "KERNELS.npz") as source:
            arrays = {key: source[key] for key in source.files}
        arrays["outside_grid_fraction"] = np.nan_to_num(arrays["outside_grid_fraction"])
        np.savez(self.root / "y" / "KERNELS.npz", **arrays)  # As version 0.1 wrote it.
        load_kernels(self.root / "y", young)

    def test_failed_write_leaves_nothing_behind(self):
        out = self.root / "kernels"
        with mock.patch("hostsfh.io.np.savez", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_kernels(out, self.kernels, conditioning="event", source="SYNTHETIC")
        with mock.patch("hostsfh.io.np.savez_compressed", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_sfh(self.root / "sfh.npz", self.sfh)
        self.assertEqual(list(self.root.iterdir()), [])
        save_kernels(out, self.kernels, conditioning="event", source="SYNTHETIC")
        with self.assertRaises(FileExistsError):
            save_kernels(out, self.kernels, conditioning="event", source="SYNTHETIC")

    def test_undefined_zone_is_null_in_json(self):
        sfh = SFHPosterior([[[1.], [0.]]], [.1], [1.], [0.], ("inner", "outer"))
        kernels = convolve(sfh, delay_edges_gyr=[.1, 1.], dtds=[PowerLawDTD(1., .1)])
        with self.assertRaisesRegex(ValueError, "'outer'"):
            save_kernels(self.root / "k", kernels, conditioning="event", source="SYNTHETIC")
        save_kernels(self.root / "k", kernels, conditioning="event", source="SYNTHETIC",
                     on_undefined="nan")
        rows = json.loads((self.root / "k" / "METADATA.json").read_text())["summary"]
        self.assertAlmostEqual(rows[0]["median_delay_gyr"], np.sqrt(.1))
        self.assertIsNone(rows[1]["median_delay_gyr"])


class Quantiles(unittest.TestCase):
    def test_even_number_of_equal_draws_gives_the_lower_middle_one(self):
        for n in (2, 4, 10, 12, 22, 10000):
            for weight in (np.ones(n), np.full(n, 1/n), np.exp(np.full(n, -np.log(n)))):
                self.assertEqual(weighted_quantiles(np.arange(n), weight, [.5])[0], n//2 - 1)
        moments = weighted_moments(np.arange(10.), np.zeros(10))
        self.assertEqual(moments["q16_q50_q84"].tolist(), [1., 4., 8.])

    def test_shape_zero_weights_and_invalid_values(self):
        values = np.arange(24.).reshape(4, 3, 2)
        values[2] = np.nan
        result = weighted_quantiles(values, [1., 1., 0., 2.], [0., .5, 1.])
        self.assertEqual(result.shape, (3, 2, 3))
        np.testing.assert_array_equal(result[0, 0], [0., 6., 18.])
        with self.assertRaisesRegex(ValueError, "not finite"):
            weighted_quantiles(values, np.ones(4), [.5])
        with self.assertRaisesRegex(ValueError, "same draws"):
            weighted_quantiles(values, np.ones(3), [.5])


class Measurements(unittest.TestCase):
    good = np.array([[4., 1., .5], [1., 2., -.3], [.5, -.3, 1.]])

    def measurement(self, **options):
        return dict(dict(observed=[1., -2., .5], covariance=self.good,
                         observable_order=["g", "r", "i"]), **options)

    def test_one_sided_covariance_is_refused_in_every_unit(self):
        for unit in (1e-19, 1e-17, 1e-6, 1., 1e5):
            y = np.array([1., -2., .5])*unit
            covariance = self.good*unit**2
            expected = multivariate_normal(np.zeros(3), self.good).logpdf(y/unit)
            self.assertAlmostEqual(gaussian_logpdf(y, np.zeros(3), covariance),
                                   expected - 3*np.log(unit), places=9)
            GaussianMeasurement(self.measurement(observed=y, covariance=covariance))
            for half in (np.triu(covariance), np.tril(covariance)):
                with self.subTest(unit=unit), self.assertRaisesRegex(ValueError, "not symmetric"):
                    gaussian_logpdf(y, np.zeros(3), half)
                with self.assertRaisesRegex(ValueError, "not symmetric"):
                    GaussianMeasurement(self.measurement(observed=y, covariance=half))
        # Rounding in a product J S J^T is not an asymmetry.
        rng = np.random.default_rng(1)
        for _ in range(200):
            j = rng.normal(size=(6, 6))
            covariance = (j*10**rng.uniform(-3, 3, 6)) @ j.T*1e10
            gaussian_logpdf(np.zeros(6), np.zeros(6), covariance)
        with self.assertRaisesRegex(ValueError, "not positive definite"):
            gaussian_logpdf(np.zeros(2), np.zeros(2), np.array([[1., 2.], [2., 1.]]))

    def test_masks_and_indices(self):
        mask = GaussianMeasurement(self.measurement(fit_full_indices=[True, False, True],
                                                    held_indices=np.array([False, False, True])),
                                   scope="holdout")
        self.assertEqual((mask.fit.tolist(), mask.held.tolist()), ([0], [2]))
        for name in ("fit_full_indices", "held_indices"):
            for bad in ([.9, 1.2], [True, False], [0, 0], [3], ["g"]):
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, name):
                    GaussianMeasurement(self.measurement(**{name: bad}), scope="holdout")

    def test_full_scope_fits_the_held_data_too(self):
        full = GaussianMeasurement(self.measurement(held_indices=[1]))
        self.assertEqual(full.fit.tolist(), [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "scope='holdout'"):
            full.held_prediction([0., 0., 0.])
        held = GaussianMeasurement(self.measurement(held_indices=[1]), scope="holdout")
        model = np.array([.3, .2, .1])
        score = held.held_prediction(model)["log_score"]
        self.assertAlmostEqual(held.log_likelihood(model) + score, full.log_likelihood(model),
                               places=12)

    def test_negative_flux_and_correlated_holdout_schur_complement(self):
        model = GaussianMeasurement(dict(observed=[-1., 2.], covariance=[[1., .5], [.5, 1.]],
                                         observable_order=["g", "r"], held_indices=[1]),
                                    scope="holdout")
        predicted = model.held_prediction([0., 0.])
        self.assertEqual(model.y[0], -1.)
        np.testing.assert_allclose(predicted["mean"], [-.5])
        np.testing.assert_allclose(predicted["covariance"], [[.75]])

    def test_predictive_covariance_retains_between_history_variance(self):
        result = held_mixture([[-2.], [2.]], [[[1.]], [[1.]]], [-4., -4.], np.log([.5, .5]))
        np.testing.assert_allclose(result["predictive_mean"], 0.)
        np.testing.assert_allclose(result["predictive_covariance"], [[5.]])
        self.assertAlmostEqual(result["joint_log_score_nat"], -4.)

    def test_log_density_retains_weights_that_underflow_for_moments(self):
        result = held_mixture([[0.], [1.]], [[[1.]], [[1.]]], [-2000., 0.], [0., -1000.])
        self.assertAlmostEqual(result["joint_log_score_nat"], -1000.)


if __name__ == "__main__":
    unittest.main()
