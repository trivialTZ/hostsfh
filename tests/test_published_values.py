"""The package against numbers printed in papers, and against scipy.integrate.quad.

``examples/published_checks.py`` holds the published numbers and the calculation
with hostsfh. The integrals are repeated here with adaptive quadrature and
without any hostsfh code. Everything is in a flat universe with H0 = 70 km/s/Mpc
and Omega_m = 0.3, with star formation from redshift 20 on. Offline.
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

SOURCE = Path(__file__).parents[1] / "examples" / "published_checks.py"
spec = importlib.util.spec_from_file_location("published_checks", SOURCE)
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)

HUBBLE_TIME = 977.7922216807891 / 70.


def age(redshift):
    """Age of the Universe in Gyr by integrating dz / ((1 + z) E(z))."""
    return HUBBLE_TIME * quad(lambda a: np.sqrt(a / (.3 + .7 * a**3)), 0., 1. / (1. + redshift),
                              epsrel=1e-11)[0]


def redshift_at(time):
    return brentq(lambda z: age(z) - time, -.1, 40., xtol=1e-10)


class Reference:
    """Supernova rate per unit log(delay) at one redshift, without hostsfh."""

    def __init__(self, name, redshift, power, onset):
        now, first = age(redshift), age(20.)
        grid = np.linspace(0., now - first, 400)
        formation_redshift = CubicSpline(grid, [redshift_at(now - t) for t in grid])
        sfr = checks.COSMIC_SFR[name]
        self.low, self.high = np.log(onset), np.log(now - first)
        self.density = lambda x: (sfr(formation_redshift(np.exp(x)))
                                  * np.exp((1. - power) * x))

    def integral(self, high=None):
        """Msun / Mpc^3 / yr * Gyr**(1 - power)."""
        return quad(self.density, self.low, self.high if high is None else high,
                    epsrel=1e-7, limit=500)[0]

    def median(self):
        half = .5 * self.integral()
        return np.exp(brentq(lambda x: self.integral(x) - half, self.low, self.high, xtol=1e-6))


class PublishedDelays(unittest.TestCase):
    def test_medians_equal_the_published_values(self):
        for row in checks.delay_checks():
            with self.subTest(row["cosmic_sfr"], z2=row["z2"], power=row["power"]):
                self.assertLess(abs(row["computed"] - row["published"]), .5 * row["last_digit"])

    def test_medians_equal_adaptive_quadrature(self):
        for name, power, onset, z in (("Behroozi+2013", 1.07, .04, 0.),
                                      ("Madau & Dickinson 2014", 1.07, .04, 0.),
                                      ("Behroozi+2013", 1., .3, 1.)):
            with self.subTest(name, z=z):
                self.assertAlmostEqual(checks.median_delay(name, z, power, onset),
                                       Reference(name, z, power, onset).median(), delta=.002)


class VolumetricRates(unittest.TestCase):
    def test_rates_equal_adaptive_quadrature(self):
        dtd = checks.preset("maoz-graur-2017")
        for z in (0., .55, 2.25):
            # (Msun / yr / Mpc^3) x Gyr x (1e9 yr / Gyr) x (SN / yr / Msun)
            expected = Reference("Madau & Fragos 2017", z, 1.07, .04).integral() * 1e9 * .21e-12
            with self.subTest(z=z):
                self.assertAlmostEqual(checks.volumetric_rate(z, dtd) / expected, 1., delta=1e-4)

    def test_measured_rates_are_predicted_without_a_free_parameter(self):
        rates = checks.rate_checks()
        self.assertEqual(len(rates["redshift"]), 21)
        # The best fit of the paper has chi^2 = 7 for the same rates.
        self.assertLess(rates["chi2"], 9.)
        self.assertLess(np.abs(rates["pull"]).max(), 1.5)

    def test_error_bars_combine_statistical_and_systematic_parts(self):
        rates = checks.rate_checks()
        self.assertAlmostEqual(rates["error_up"][1], 1e-4 * np.hypot(.112, .015), delta=1e-12)
        self.assertAlmostEqual(rates["error_down"][1], 1e-4 * .083, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
