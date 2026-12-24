"""Importers on small SYNTHETIC inputs with the layout of the other codes. Offline."""
from types import SimpleNamespace
import unittest

import numpy as np

from hostsfh import PowerLawDTD, SFHPosterior, convolve, universe_age_gyr
from hostsfh.importers import (from_bagpipes, from_binned_sfr, from_prospector,
                               from_sfr_at_times)

TODAY = universe_age_gyr(0.)


def bagpipes_posterior(draws=5, redshift=0., last_cell=0.):
    """SYNTHETIC object with the attributes of ``bagpipes`` 1.x ``fit.posterior``.

    Centres every 0.0025 dex from 1 Myr on, edges half way in log age, except the
    first (zero) and the last (the age of the Universe today, below its neighbour).
    """
    log_age = np.arange(6., np.log10(TODAY) + 9. + .005, .0025)
    edges = np.empty(len(log_age) + 1)
    edges[1:-1] = 10**(.5 * (log_age[1:] + log_age[:-1]))
    edges[0], edges[-1] = 0., TODAY * 1e9
    now = universe_age_gyr(redshift) * 1e9
    rng = np.random.default_rng(2)
    sfr = rng.exponential(3., (draws, len(log_age))) * (10**log_age < now)
    sfr[:, -1] = last_cell
    widths = np.diff(edges)
    formed = (sfr * widths).sum(axis=1)
    grid = SimpleNamespace(ages=10**log_age, age_lhs=edges, age_widths=widths,
                           age_of_universe=now)
    return SimpleNamespace(samples={"sfh": sfr, "formed_mass": np.log10(formed)}, sfh=grid,
                           galaxy=SimpleNamespace(ID="SYNTHETIC_7")), formed


class Bagpipes(unittest.TestCase):
    def test_mass_is_conserved_with_the_negative_last_cell(self):
        for redshift in (0., .3):
            posterior, formed = bagpipes_posterior(redshift=redshift)
            grid = posterior.sfh
            self.assertLess(grid.age_widths[-1], 0.)
            with self.assertRaisesRegex(ValueError, "no positive width"):
                SFHPosterior.from_sfr(posterior.samples["sfh"][:, None],
                                      age_lower_gyr=grid.age_lhs[:-1] * 1e-9,
                                      age_upper_gyr=grid.age_lhs[1:] * 1e-9, log_weight=np.zeros(5))
            sfh = from_bagpipes(posterior)
            np.testing.assert_allclose(sfh.formed_mass.sum(axis=(1, 2)), formed, rtol=1e-12)
            self.assertEqual(sfh.formed_mass.shape, (5, 1, len(grid.ages) - 1))
            self.assertAlmostEqual(sfh.max_age_gyr, universe_age_gyr(redshift), places=12)

    def test_cells_keep_their_rate_and_age(self):
        posterior, _ = bagpipes_posterior()
        sfh = from_bagpipes(SimpleNamespace(posterior=posterior))  # the fit object
        cell = 1200  # centre 10**(6 + 1200 * 0.0025) yr = 1 Gyr
        self.assertLess(sfh.age_lower_gyr[cell], 1.)
        self.assertGreater(sfh.age_upper_gyr[cell], 1.)
        np.testing.assert_allclose(sfh.sfr_msun_per_gyr[:, 0, cell] * 1e-9,
                                   posterior.samples["sfh"][:, cell], rtol=1e-12)
        self.assertEqual((sfh.host_id, sfh.imf, sfh.zones),
                         ("SYNTHETIC_7", "Kroupa 2001", ("global",)))
        np.testing.assert_allclose(np.exp(sfh.log_weight), .2)

    def test_fitted_redshift_has_no_single_age_of_the_universe(self):
        posterior, _ = bagpipes_posterior(redshift=.3)
        posterior.samples["redshift"] = np.linspace(.1, .5, 5)
        self.assertIsNone(from_bagpipes(posterior).max_age_gyr)

    def test_wrong_input_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Pass fit.posterior"):
            from_bagpipes(SimpleNamespace(samples={}))
        with self.assertRaisesRegex(ValueError, "negative width"):
            from_bagpipes(bagpipes_posterior(last_cell=1.)[0])
        posterior, _ = bagpipes_posterior()
        posterior.samples["sfh"] = posterior.samples["sfh"].T
        with self.assertRaisesRegex(ValueError, "age grid has"):
            from_bagpipes(posterior)


class Prospector(unittest.TestCase):
    # log10(age / yr); the first bin starts at 1 yr, as in the templates of Prospector.
    BINS = np.array([[0., 7.4772], [7.4772, 8.], [8., 8.5], [8.5, 9.], [9., 9.5], [9.5, 10.1]])
    MASS = np.random.default_rng(3).lognormal(21., 1., (40, 6))

    def test_bins_in_log_years_and_masses(self):
        weights = np.append(np.arange(1., 40.), 0.)
        sfh = from_prospector(self.BINS, self.MASS, weights=weights, imf=1, host_id=12)
        np.testing.assert_array_equal(sfh.formed_mass[:, 0], self.MASS)
        np.testing.assert_allclose(sfh.age_upper_gyr, 10**self.BINS[:, 1] / 1e9, rtol=1e-14)
        np.testing.assert_allclose(np.exp(sfh.log_weight), weights / weights.sum(), rtol=1e-12)
        self.assertEqual((sfh.imf, sfh.host_id), ("Chabrier 2003", "12"))
        self.assertEqual(from_prospector(self.BINS, self.MASS).imf, "")

    def test_bins_that_differ_between_draws(self):
        rng = np.random.default_rng(4)
        inner = np.sort(rng.uniform(7.3, 10., (40, 5)), axis=1)
        edges = np.column_stack((np.zeros(40), inner, np.full(40, 10.1)))
        bins = np.stack((edges[:, :-1], edges[:, 1:]), axis=2)
        sfh = from_prospector(bins, self.MASS)
        np.testing.assert_allclose(sfh.formed_mass.sum(axis=(1, 2)), self.MASS.sum(axis=1),
                                   rtol=1e-12)
        grid = dict(delay_edges_gyr=[.04, .1, .5, 1., 3., 12.6], dtds=[PowerLawDTD(1.07, .04)])
        joint = convolve(sfh, **grid)
        for draw in range(0, 40, 7):
            own = convolve(SFHPosterior(self.MASS[draw][None, None], 10**edges[draw, :-1] / 1e9,
                                        10**edges[draw, 1:] / 1e9, [0.]), **grid)
            np.testing.assert_allclose(joint.probability[draw], own.probability[0], atol=1e-3)
            np.testing.assert_allclose(joint.relative_event_weight[draw],
                                       own.relative_event_weight[0], rtol=2e-3)

    def test_same_bins_for_every_draw_are_kept(self):
        sfh = from_prospector(np.repeat(self.BINS[None], 40, axis=0), self.MASS)
        self.assertEqual(sfh.formed_mass.shape, (40, 1, 6))

    def test_wrong_input_is_refused(self):
        for bins, mass, options, message in (
                (10**self.BINS, self.MASS, {}, "log10"),
                (self.BINS - 9., self.MASS, {}, "log10"),
                (self.BINS.T, self.MASS, {}, "agebins must have shape"),
                (self.BINS, self.MASS.T, {}, "with 6 bins"),
                (self.BINS, self.MASS, dict(weights=np.full(40, -1.)), "not log weights"),
                (self.BINS, self.MASS, dict(weights=np.ones(39)), "40 linear"),
                (self.BINS, self.MASS, dict(imf=5), "imf_type"),
                (self.BINS, self.MASS, dict(max_age_gyr=3.), "Universe was 3 Gyr old")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                from_prospector(bins, mass, **options)


class RatesInBinsAndAtTimes(unittest.TestCase):
    def test_every_age_unit_gives_the_same_history(self):
        gyr = np.array([.001, .1, 1., 10.])
        for unit, edges in (("Gyr", gyr), ("Myr", gyr * 1e3), ("yr", gyr * 1e9),
                            ("log10 yr", np.log10(gyr) + 9.)):
            with self.subTest(unit):
                sfh = from_binned_sfr([2., 3., 4.], edges, age_unit=unit)
                np.testing.assert_allclose(sfh.formed_mass[0, 0],
                                           np.array([2., 3., 4.]) * np.diff(gyr) * 1e9, rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "looks like years"):
            from_binned_sfr([2., 3., 4.], gyr * 1e9, age_unit="Gyr")
        with self.assertRaisesRegex(ValueError, "age_unit must be one of"):
            from_binned_sfr([2., 3., 4.], gyr, age_unit="years")
        with self.assertRaisesRegex(ValueError, "one fewer than the edges"):
            from_binned_sfr(np.ones((3, 4)), gyr, age_unit="Gyr")

    def test_zones_stay_paired(self):
        sfh = from_binned_sfr(np.ones((2, 3, 1)), [0., 1.], age_unit="Gyr", zones=("a", "b", "c"))
        self.assertEqual(sfh.formed_mass.shape, (2, 3, 1))

    def test_cosmic_time_is_turned_into_age(self):
        time = np.array([0., 3., 9., 9.1, 9.2])
        sfr = np.array([[0., 0., 0., 0., 2.], [1., 1., 1., 1., 1.]])
        sfh = from_sfr_at_times(sfr, time)
        # The rise during the last 0.1 Gyr belongs to the youngest cell: 0.5 * 2 * 1e8.
        np.testing.assert_allclose(sfh.formed_mass[0, 0], [1e8, 0., 0., 0.], rtol=1e-12)
        np.testing.assert_allclose(sfh.age_upper_gyr, [.1, .2, 6.2, 9.2], rtol=1e-12)
        np.testing.assert_allclose(sfh.formed_mass.sum(axis=(1, 2)), [1e8, 9.2e9], rtol=1e-12)
        later = from_sfr_at_times(sfr, time, observed_at_gyr=10.2)
        np.testing.assert_allclose(later.age_lower_gyr, sfh.age_lower_gyr + 1., rtol=1e-12)
        self.assertEqual(later.max_age_gyr, 10.2)

    def test_wrong_times_are_refused(self):
        for time, options, message in (([3., 2., 1.], {}, "increasing times"),
                                       ([1., 2.], {}, "shape"),
                                       ([1e9, 2e9, 3e9], {}, "looks like years"),
                                       ([1., 2., 3.], dict(observed_at_gyr=2.5),
                                        "after the galaxy")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                from_sfr_at_times([1., 1., 1.], time, **options)


if __name__ == "__main__":
    unittest.main()
