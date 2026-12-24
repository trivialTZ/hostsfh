"""Delay-time distributions: closed forms, published values, JSON. Offline."""
import json
import unittest

import numpy as np
from scipy.integrate import quad

from hostsfh import (PowerLawDTD, SFHPosterior, TabulatedDTD, convolve, dtd_from_dict, preset,
                     presets)
from hostsfh.dtds import DelayTimeDistribution, dtd_integral


# power: integral of t**-power from 0.04 to 13.7, computed with mpmath at 50 digits.
REFERENCE = {
    -10.0: 290090531378.34955, 0.0: 13.66, 0.99: 5.819571883372523,
    0.999999: 5.836269902510512, 1.0: 5.83627165770228, 1.0000000001: 5.8362716578778,
    1.07: 6.001975527038155, 1.34: 7.578682347600056, 3.0: 312.49733603282004,
    10.0: 423855251736.111, 30.0: 1.1963610179150386e+39,
}


def constant_sfr(age_gyr):
    return SFHPosterior([[[1.]]], [0.], [age_gyr], [0.])


class PowerLaws(unittest.TestCase):
    def test_integrals_against_high_precision_values(self):
        for power, expected in REFERENCE.items():
            with self.subTest(power=power):
                self.assertAlmostEqual(float(dtd_integral(.04, 13.7, power))/expected, 1.,
                                       places=13)

    def test_empty_and_invalid_intervals(self):
        np.testing.assert_array_equal(dtd_integral([1., 2., 0.], [1., 1., 0.], 1.), 0.)
        with self.assertRaisesRegex(ValueError, "positive lower limit"):
            dtd_integral(0., 1., .5)
        dtd = PowerLawDTD(1.1, .04)
        self.assertEqual(float(dtd.integral(0., .04)), 0.)
        self.assertEqual(float(dtd.integral(0., 1.)), float(dtd_integral(.04, 1., 1.1)))
        np.testing.assert_allclose(dtd.rate([.03999, .04, 1.]), [0., .04**-1.1, 1.], rtol=1e-14)

    def test_values_are_checked_and_stored_as_plain_numbers(self):
        dtd = PowerLawDTD(np.int64(1), np.float32(.5), name=np.str_("x"),
                          rate_at_1gyr=np.float64(2e-13))
        self.assertEqual(json.loads(json.dumps(dtd.to_dict()))["power"], 1.)
        self.assertEqual((type(dtd.power), type(dtd.name)), (float, str))
        for options, message in ((dict(power=np.nan, min_delay_gyr=.1), "power"),
                                 (dict(power=1., min_delay_gyr=0.), "min_delay_gyr"),
                                 (dict(power=1., min_delay_gyr=40.), "unit is Gyr"),
                                 (dict(power=1., min_delay_gyr=.1, rate_at_1gyr=.21),
                                  "SN per year")):
            with self.subTest(options), self.assertRaisesRegex(ValueError, message):
                PowerLawDTD(**options)


    def test_sign_of_a_published_slope_is_refused(self):
        """A slope of -1.07 copied with its sign used to give a rising law without a word."""
        for value, message in (
                (dict(power=-1.07, min_delay_gyr=.04), "power is -1.07.*written power=1.07"),
                (dict(kind="plateau", plateau_end_gyr=.3, power=-1.1, min_delay_gyr=.04),
                 "power is -1.1.*written power=1.1"),
                (dict(kind="broken_power_law", early_power=-.5, late_power=-1.5, break_gyr=1.,
                      min_delay_gyr=.04), "late_power is -1.5.*written late_power=1.5")):
            with self.subTest(value), self.assertRaisesRegex(ValueError, message):
                dtd_from_dict(value)
        self.assertEqual(PowerLawDTD(0., .04).label, "t^0 from 0.04 Gyr")
        self.assertAlmostEqual(float(PowerLawDTD(0., .04).integral(0., 1.04)), 1.)
        # A rise up to the break, then a decline, can only be meant.
        rising = TabulatedDTD.broken_power_law(-1., 1.1, .5, .04)
        self.assertLess(float(rising.rate(.1)), float(rising.rate(.5)))


class Tables(unittest.TestCase):
    def test_power_law_written_as_a_table(self):
        power = PowerLawDTD(1.34, .1)
        nodes = np.array([.1, .15, 1., 7., 20.])
        table = TabulatedDTD(nodes, nodes**-1.34)
        rng = np.random.default_rng(0)
        lower = rng.uniform(0., 13., 500)
        upper = lower + 10**rng.uniform(-6., 1., 500)
        upper = np.minimum(upper, 20.)
        np.testing.assert_allclose(table.integral(lower, upper), power.integral(lower, upper),
                                   rtol=1e-13)
        np.testing.assert_allclose(table.rate(lower), power.rate(lower), rtol=1e-13)
        grid = dict(delay_edges_gyr=[.04, .3, 2., 12.])
        a, b = (convolve(constant_sfr(12.), dtds=[d], **grid).summary(conditioning="event")[0]
                for d in (power, table))
        for key in ("median_delay_gyr", "mean_delay_gyr", "mean_log10_delay", "young_fraction"):
            self.assertAlmostEqual(a[key], b[key], places=12)

    def test_steps_zero_pieces_and_quadrature(self):
        dtd = TabulatedDTD([.05, .4, .4, 1., 1., 2., 2., 9.], [2., 2., 5., .5, 0., 0., 1., .1])
        np.testing.assert_array_equal(dtd.rate([.01, .05, .4, 1.5, 2., 9.5]),
                                      [0., 2., 5., 0., 1., 0.])
        self.assertEqual(dtd.breakpoints_gyr, (.05, .4, 1., 2., 9.))
        for lower, upper in ((0., 20.), (.1, .2), (.3, .5), (.7, 1.6), (1.2, 1.8), (.06, 8.),
                             (9., 12.)):
            cuts = [x for x in (.05, .4, 1., 2., 9.) if lower < x < upper]
            points = [lower, *cuts, upper]
            expected = sum(quad(lambda t: float(dtd.rate(t)), a, b, epsrel=1e-12)[0]
                           for a, b in zip(points, points[1:]))
            self.assertAlmostEqual(float(dtd.integral(lower, upper)), expected, places=10)
        row, = convolve(constant_sfr(12.), delay_edges_gyr=[.05, 9.],
                        dtds=[dtd]).summary(conditioning="event")
        cuts = [.05, .4, 1., 2., 9.]
        mean = sum(quad(lambda t: t*float(dtd.rate(t)), a, b, epsrel=1e-12)[0]
                   for a, b in zip(cuts, cuts[1:]))/float(dtd.integral(0., 12.))
        self.assertAlmostEqual(row["mean_delay_gyr"], mean, places=10)
        self.assertAlmostEqual(float(dtd.integral(0., row["median_delay_gyr"])),
                               .5*float(dtd.integral(0., 12.)), places=12)

    def test_dtd_times_survey_efficiency(self):
        # Efficiency 1 below 1 Gyr and 0.4 above; the example of the class docstring.
        dtd = TabulatedDTD([.04, 1., 1., 14.], [.04**-1.07, 1., .4, .4*14.**-1.07])
        base = PowerLawDTD(1.07, .04)
        q = convolve(constant_sfr(13.), delay_edges_gyr=[.04, 1., 13.], dtds=[base, dtd])
        young, old = q.probability[0, 0, 0]
        np.testing.assert_allclose(q.probability[0, 0, 1],
                                   np.array([young, .4*old])/(young + .4*old))
        smooth = TabulatedDTD.from_function(lambda t: t**-1.07*(.4 + .6/(1. + t)),
                                            np.geomspace(.04, 14., 200))
        exact = quad(lambda t: t**-1.07*(.4 + .6/(1. + t)), .04, 14.)[0]
        self.assertLess(abs(float(smooth.integral(0., 20.))/exact - 1.), 1e-4)

    def test_medians_published_by_dubay_2024(self):
        """Table of DTDs in Dubay et al. 2024 (doi:10.3847/1538-4357/ad61df).

        Medians for an onset of 0.04 Gyr and delays up to 13.2 Gyr. The plateau
        form is tested against quadrature of its printed formula, which gives
        medians 0.07 and 0.05 Gyr below the two in the table.
        """
        cases = ((PowerLawDTD(1.4, .04), .18), (PowerLawDTD(1.1, .04), .48),
                 (TabulatedDTD.exponential(1.5, .04), 1.08),
                 (TabulatedDTD.exponential(3., .04), 2.08))
        for dtd, published in cases:
            row, = convolve(constant_sfr(13.2), delay_edges_gyr=[.04, 13.2],
                            dtds=[dtd]).summary(conditioning="event")
            self.assertAlmostEqual(row["median_delay_gyr"], published, delta=.005)
        plateau = TabulatedDTD.plateau(.3, 1.1, .04)
        median = convolve(constant_sfr(13.2), delay_edges_gyr=[.04, 13.2],
                          dtds=[plateau]).summary(conditioning="event")[0]["median_delay_gyr"]

        def shape(t):
            return 1. if t < .3 else (t/.3)**-1.1
        below = quad(shape, .04, .3)[0] + quad(shape, .3, median)[0]
        self.assertAlmostEqual(below, quad(shape, median, 13.2)[0], places=9)

    def test_forms_are_in_units_of_the_value_at_1_gyr(self):
        for dtd, shape in (
                (TabulatedDTD.broken_power_law(.5, 1.5, .4, .04),
                 lambda t: (t/.4)**-(.5 if t < .4 else 1.5)),
                (TabulatedDTD.broken_power_law(.5, 1.5, 3., .04),
                 lambda t: (t/3.)**-(.5 if t < 3. else 1.5)),
                (TabulatedDTD.plateau(2., 1.1, .04), lambda t: 1. if t < 2. else (t/2.)**-1.1),
                (TabulatedDTD.exponential(2., .04), lambda t: np.exp(-t/2.))):
            for t in (.05, .39, .41, 1., 2.9, 3.1, 12.):
                self.assertAlmostEqual(float(dtd.rate(t))/(shape(t)/shape(1.)), 1., places=3)
            self.assertAlmostEqual(float(dtd.rate(1.)), 1., places=3)
        TabulatedDTD.exponential(2., .04, rate_at_1gyr=2e-13)
        with self.assertRaisesRegex(ValueError, "value at 1 Gyr"):
            TabulatedDTD([.04, 10.], [3e-13, 1e-13], rate_at_1gyr=2e-13)
        self.assertEqual(TabulatedDTD.binned([.04, .4, 2.4, 14.], [140., 25., 2.]).rate(
            [.04, .39, .4, 2., 2.4, 14.]).round(9).tolist(), [140., 140., 25., 25., 2., 2.])

    def test_invalid_tables(self):
        for t, r, message in (([.1, 1.], [1.], "one rate for each"),
                              ([.1, .05], [1., 1.], "increasing order"),
                              ([0., 1.], [1., 1.], "positive"),
                              ([.1, 1.], [1., -1.], "nonnegative"),
                              ([.1, 1.], [1., 0.], "make a step"),
                              ([.1, 1.], [0., 0.], "zero everywhere"),
                              ([40., 100.], [1., 1.], "unit is Gyr")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                TabulatedDTD(t, r)


class Presets(unittest.TestCase):
    def test_amplitude_and_slope_give_the_printed_number_of_supernovae(self):
        """Integral over 13.7 Gyr against the printed number per formed Msun."""
        checked = 0
        for name, entry in presets().items():
            dtd = preset(name)
            self.assertEqual((dtd.power, dtd.min_delay_gyr),
                             (entry["power"], entry["min_delay_gyr"]))
            self.assertTrue(entry["doi"].startswith("10."))
            if "sn_per_msun" in entry:
                number = 1e9*dtd.rate_at_1gyr*float(dtd.integral(0., 13.7))
                minus, plus = entry["sn_per_msun_err"]
                self.assertTrue(-minus < number - entry["sn_per_msun"] < plus, (name, number))
                checked += 1
        self.assertEqual(checked, 5)

    def test_notes_explain_a_printed_number_that_does_not_follow_from_the_amplitude(self):
        explained = []
        for name, entry in presets().items():
            if "sn_per_msun" not in entry:
                continue
            number = 1e12*entry["rate_at_1gyr"]*float(preset(name).integral(0., 13.7))
            printed = 1e3*entry["sn_per_msun"]
            if abs(number/printed - 1.) > .1:
                explained.append(name)
                self.assertIn(f"gives {number:.1f}e-3 supernovae", entry["note"])
                self.assertIn(f"prints {printed:.1f}e-3", entry["note"])
        self.assertEqual(explained, ["wiseman-2021", "freundlich-maoz-2021"])

    def test_names(self):
        self.assertEqual(preset("maoz-graur-2017").power, 1.07)
        with self.assertRaisesRegex(ValueError, "wiseman-2021"):
            preset("maoz")
        presets()["maoz-graur-2017"]["power"] = 9.
        self.assertEqual(presets()["maoz-graur-2017"]["power"], 1.07)


class JsonForm(unittest.TestCase):
    def test_round_trip(self):
        for dtd in (PowerLawDTD(1.07, .04),
                    PowerLawDTD(1.07, .04, "x", 2e-13, "Kroupa 2001", "ref"),
                    preset("heringer-2019"),
                    TabulatedDTD([.1, 1., 1., 9.], [2., 1., .5, .1], "steps"),
                    TabulatedDTD.exponential(3., .04, name="exponential", rate_at_1gyr=1e-13)):
            again = dtd_from_dict(json.loads(json.dumps(dtd.to_dict())))
            self.assertEqual(again, dtd)
            self.assertEqual(hash(again), hash(dtd))
            self.assertIsInstance(again, DelayTimeDistribution)

    def test_short_forms(self):
        self.assertEqual(dtd_from_dict(dict(power=1, min_delay_gyr=.04, name="a")),
                         PowerLawDTD(1., .04, "a"))
        self.assertEqual(dtd_from_dict(dict(preset="chen-2021")), preset("chen-2021"))
        self.assertEqual(dtd_from_dict(dict(kind="plateau", plateau_end_gyr=.3, power=1.1,
                                            min_delay_gyr=.04, name="p")),
                         TabulatedDTD.plateau(.3, 1.1, .04, name="p"))

    def test_mistakes_are_named(self):
        for value, message in ((dict(power=1.), "missing keys .'min_delay_gyr'"),
                               (dict(power=1., min_delay_gyr=.1, floor=.1), "unknown keys"),
                               (dict(kind="gaussian"), "Unknown DTD kind"),
                               (dict(preset="chen-2021", power=2.), "single key"),
                               (dict(power=None, min_delay_gyr=.1), "wrong type"),
                               ("chen-2021", "JSON object")):
            with self.subTest(value), self.assertRaisesRegex(ValueError, message):
                dtd_from_dict(value)


class OtherObjects(unittest.TestCase):
    def test_any_object_with_the_protocol_works(self):
        """A DTD class written by a user, without ``segments``, that ends at 9 Gyr."""
        class Exponential:
            name, imf, reference = "mine", "", ""
            min_delay_gyr, rate_at_1gyr, breakpoints_gyr = .05, None, (.05, 9.)

            def rate(self, t_gyr):
                t = np.asarray(t_gyr, float)
                return np.where((t >= .05) & (t < 9.), np.exp(-t/2.), 0.)

            def integral(self, lower_gyr, upper_gyr):
                lower, upper = np.maximum(lower_gyr, .05), np.minimum(upper_gyr, 9.)
                return np.where(upper > lower, 2.*(np.exp(-lower/2.) - np.exp(-upper/2.)), 0.)

            def to_dict(self):
                return dict(kind="mine")
        kernels = convolve(constant_sfr(12.), delay_edges_gyr=[.05, 1., 12.], dtds=[Exponential()])
        row, = kernels.summary(conditioning="event")
        a, b = np.exp(-.025), np.exp(-4.5)
        np.testing.assert_allclose(kernels.probability[0, 0, 0, 0], (a - np.exp(-.5))/(a - b))
        self.assertEqual(row["dtd"], "mine")
        self.assertAlmostEqual(row["median_delay_gyr"], -2.*np.log(.5*(a + b)), delta=1e-4)
        self.assertAlmostEqual(row["mean_delay_gyr"], (2.05*a - 11.*b)/(a - b), delta=1e-4)

    def test_value_exactly_at_the_onset_and_at_the_end_does_not_matter(self):
        """1/t from 0.06 to 6 Gyr with every choice of < and <=; also an end at the oldest age."""
        class Inverse:
            name, imf, reference = "inverse", "", ""
            min_delay_gyr, rate_at_1gyr = .06, None

            def __init__(self, strict_onset, strict_end, end=6., breakpoints=None):
                self.strict_onset, self.strict_end, self.end = strict_onset, strict_end, end
                self.breakpoints_gyr = (.06, end) if breakpoints is None else breakpoints

            def rate(self, t_gyr):
                t = np.asarray(t_gyr, float)
                on = t > .06 if self.strict_onset else t >= .06
                on = on & (t < self.end if self.strict_end else t <= self.end)
                return np.where(on, 1./t, 0.)

            def integral(self, lower_gyr, upper_gyr):
                lower, upper = (np.clip(x, .06, self.end) for x in (lower_gyr, upper_gyr))
                return np.where(upper > lower, np.log(upper/lower), 0.)

            def to_dict(self):
                return dict(kind="inverse")

        def summary(dtd):
            return convolve(constant_sfr(12.), delay_edges_gyr=[.05, 1., 12.],
                            dtds=[dtd]).summary(conditioning="event")[0]
        for strict_onset in (False, True):
            for strict_end in (False, True):
                for end in (6., 12.):
                    with self.subTest(strict_onset=strict_onset, strict_end=strict_end, end=end):
                        row = summary(Inverse(strict_onset, strict_end, end))
                        self.assertAlmostEqual(row["median_delay_gyr"], np.sqrt(.06*end), places=7)
                        self.assertAlmostEqual(row["mean_delay_gyr"],
                                               (end - .06)/np.log(end/.06), places=7)
        with self.assertRaisesRegex(ValueError, "'inverse' goes from 0.16.*Add the delay where it "
                                                "jumps to breakpoints_gyr"):
            summary(Inverse(False, False, breakpoints=(.06,)))


if __name__ == "__main__":
    unittest.main()
