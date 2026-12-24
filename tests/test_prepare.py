"""Tests of ``hostsfh prepare``. All galaxies, filters and templates are SYNTHETIC.

BAGPIPES is not needed: a small stand-in computes toy fluxes from start to finish, one galaxy at a
time, and the arrays that prepare_bundle writes must reproduce them. If BAGPIPES is installed,
the last class runs the same comparison with the real one.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import multivariate_normal

from hostsfh import _numpy_model, prepare
from hostsfh.backends.jax.array_bundle import load_tree
from hostsfh.prepare import _filters
from hostsfh.prepare._bagpipes import Templates

EXAMPLE = Path(__file__).parents[1]/"examples/prepare_photometry/SYNTHETIC_photometry.json"
HAVE_JAX = importlib.util.find_spec("jax") is not None
HAVE_BAGPIPES = importlib.util.find_spec("bagpipes") is not None
C_A = 2.9979e18                                   # speed of light in A/s, as rounded in BAGPIPES


class ToyPackage:
    """Stand-in for BAGPIPES: smooth random templates and a literal forward model."""

    imf, sps = "none (toy templates)", "SYNTHETIC toy templates"
    lines = np.array([1215., 3727., 5007., 6563.])

    def __init__(self, exact_lines, flux_error=0.):
        self.exact_lines, self.flux_error = exact_lines, flux_error

    def max_age_gyr(self, redshift):
        return 13.4/(1+redshift)**1.3

    def load(self, redshift, family, curves, example, resolution):
        self.redshift, self.family, self.curves = redshift, family, curves
        rng = np.random.default_rng(2)
        wave = self.wave = 10.*np.exp(np.arange(0, np.log(1e6), .5/resolution))
        self.nodes = np.array([.005, .02, .3, 1., 2.5, 5.])
        self.edges = np.array([0, 4e6, 8e6, 1.3e7, 1e8, 6e8, 3e9, 7e9, 1.34e10])
        shape = (len(self.nodes), len(self.edges)-1)
        slope, level = rng.uniform(-2.5, -.5, shape), rng.uniform(.5, 2, shape)
        self.stars = level[..., None]*1e-3*(wave/5000)**slope[..., None]
        self.stars[..., (wave < 60) | (wave > 5e5)] = 0
        self.strength = rng.uniform(1, 3, shape+(4,))
        self.strength[:, 3:] = 0                              # gas shines for young stars only
        self.gas = self.strength.sum(-1)[..., None]*1e-4*np.where(wave > 912, 1, 0)
        self.cell = np.array([np.argmin(np.abs(wave-line)) for line in self.lines])
        self.width = np.array([(wave[i+1]-wave[i-1])/2 for i in self.cell])
        for number, (i, width) in enumerate(zip(self.cell, self.width)):
            self.gas[..., i] += self.strength[..., number]/width
        self.age_edges = np.concatenate(([0], np.geomspace(1.1e6, 1.36e10, 90)))
        self.ages = np.concatenate(([1e6], np.sqrt(self.age_edges[1:-1]*self.age_edges[2:])))
        bump = np.exp(-.5*(np.log(wave/1e6)/.5)**2)
        self.dust_light = bump/trapezoid(bump, wave)
        self.denominator = 4*np.pi*(3e26*redshift/.05)**2*(1+redshift)
        extra = {} if not self.exact_lines else dict(
            line_wave_A=self.lines, line_light=self.strength,
            line_dust_curve=self.dust_curve(self.lines), line_igm=self.igm(self.lines))
        return Templates(
            wave_A=wave, metallicity=self.nodes, template_edge_year=self.edges, stars=self.stars,
            gas=self.gas, dust_curve=self.dust_curve(wave), dust_emission=self.dust_light,
            igm=self.igm(wave), surviving=np.full(shape, .6), cell_age_year=self.ages,
            cell_edge_year=self.age_edges, universe_age_year=self.max_age_gyr(redshift)*1e9,
            distance_mpc=4283*redshift, flux_denominator_cm2=self.denominator,
            solar_luminosity_erg_s=3.8e33, photometry=self.photometry,
            transform=_numpy_model.theta_from_cube, **extra)

    @staticmethod
    def dust_curve(wave):
        return np.where(wave < 31000, (wave/5500)**-.8, 0)

    @staticmethod
    def igm(wave):
        return np.where(wave < 1216, .7, 1.)

    def formed(self, theta):
        """Msun in each cell of the history."""
        age, width = self.ages, np.diff(self.age_edges)
        if self.family == "delayed":
            start, mass, metallicity, tau, av = theta
            since = np.maximum(start*1e9-age, 0)
            rate = since*np.exp(-since/tau/1e9)
        else:
            mass, metallicity, av, *steps = theta
            bins = [0, 3e7, 3e8, 3e9, self.max_age_gyr(self.redshift)*1e9]
            level = 10**np.cumsum([0, *steps])[::-1]
            rate = sum(np.where((age > a) & (age < b), value, 0)
                       for a, b, value in zip(bins[:-1], bins[1:], level))
        return rate*width*10**mass/np.sum(rate*width), metallicity, av

    def photometry(self, theta):
        mass, metallicity, av = self.formed(theta)
        per_age = np.histogram(self.ages, bins=self.edges, weights=mass)[0]
        share = np.array([np.interp(metallicity, self.nodes, unit) for unit in np.eye(6)])
        weight = share[:, None]*per_age
        young = np.array([1, 1, (1e7-8e6)/5e6, 0, 0, 0, 0, 0])      # part younger than 10 Myr
        in_cloud = np.einsum("ms,msw->w", weight*young, self.stars)
        light = (np.einsum("ms,msw->w", weight*(1-young), self.stars)
                 + np.where(self.wave < 912, 0, in_cloud)
                 + np.einsum("ms,msw->w", weight*young, self.gas))
        dimmed = light*10**(-.4*av*self.dust_curve(self.wave))
        dimmed += trapezoid(light-dimmed, self.wave)*self.dust_light
        spectrum = dimmed*self.igm(self.wave)*3.8e33/self.denominator
        line_light = np.einsum("ms,msl->l", weight*young, self.strength)*3.8e33/self.denominator
        flux = []
        for curve in self.curves:
            on_grid = np.interp(self.wave, *curve.T, left=0, right=0)
            step = np.gradient(self.wave)
            response = np.interp(self.wave*(1+self.redshift), self.wave, on_grid)*step*self.wave
            total = np.sum(spectrum*response)
            if self.exact_lines:
                for light, wave, i, width in zip(line_light, self.lines, self.cell, self.width):
                    in_cell = (light/width*10**(-.4*av*self.dust_curve(self.wave[i]))
                               * self.igm(self.wave[i]))
                    alone = light*10**(-.4*av*self.dust_curve(wave))*self.igm(wave)
                    total += (alone*wave*np.interp(wave*(1+self.redshift), *curve.T, 0, 0)
                              - in_cell*response[i])
            pivot = _filters.pivot_wavelength(curve)
            flux.append(total/response.sum()*pivot**2/(1e-29*C_A))
        return np.array(flux)*(1+self.flux_error)


class SyntheticFiles(unittest.TestCase):
    """A folder with filters and photometry files."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, low, high in (("uv", 1500, 2200), ("g", 4000, 5400), ("r", 5600, 7000),
                                ("ir", 30000, 40000)):
            np.savetxt(self.folder/f"{name}.dat", [[low, .4], [high, .5]])

    def write(self, bands=None, **changes):
        if bands is None:
            bands = [dict(band=name, filter_file=f"{name}.dat", flux_ujy=flux, error=.05*flux)
                     for name, flux in (("uv", 90.), ("g", 400.), ("r", 700.), ("ir", 900.))]
        data = dict(host="SYNTHETIC", redshift=.08, ebv_mw=.1, bands=bands)
        path = self.folder/"SYNTHETIC_photometry.json"
        path.write_text(json.dumps({**data, **changes}))
        return path

    def two_zones(self):
        bands = [dict(band=f"{name}_{zone}", filter_file=f"{name}.dat", zone=zone, error=9.,
                      flux_ujy=flux*(1 if zone == "global" else .4))
                 for name, flux in (("uv", 90.), ("g", 400.), ("r", 700.))
                 for zone in ("inner", "global")]
        bands[0].pop("zone")
        bands[0]["zone_weights"] = [.8, .1]
        return self.write(bands)


class ArraysReproduceTheSourcePackage(SyntheticFiles):
    def check(self, photometry, family, exact_lines, **options):
        toy = ToyPackage(exact_lines)
        with warnings.catch_warnings():               # that these data do not fit the toy templates
            warnings.simplefilter("ignore", UserWarning)
            out = prepare.prepare_bundle(photometry, self.folder/"bundle", family=family,
                                         templates=toy, **options)
        context, probes = load_tree(out/"context.npz"), np.load(out/"native_probes.npz")
        self.assertLess(probes["max_relative_flux_difference"], 1e-10)
        self.assertEqual(probes["cube"].shape, (32, len(context["prior"]["kind"])))

        # ln L from the toy fluxes. The toy package divides by the integral over the filter curve
        # that it was given, which has Milky Way dust in it; the data are divided by the other.
        data = prepare.read_photometry(photometry)
        in_fit = np.array([name not in options.get("held_bands", ()) for name in data.bands])
        zones = len(data.zones)
        for theta, total in zip(probes["theta"], probes["total"]):
            flux = sum(toy.photometry(row)*weight for row, weight in
                       zip(theta.reshape(zones, -1), data.zone_weights.T))
            flux *= np.array([self.ab_norm(toy, dim)/self.ab_norm(toy, curve)
                              for dim, curve in zip(toy.curves, data.curves)])
            sigma = np.hypot(data.error, data.fraction*flux)[in_fit]
            density = multivariate_normal(
                np.zeros(in_fit.sum()), data.covariance[np.ix_(in_fit, in_fit)]
                / np.outer(sigma, sigma)*(1-np.eye(in_fit.sum()))+np.eye(in_fit.sum()))
            expected = density.logpdf((data.flux-flux)[in_fit]/sigma)-np.log(sigma).sum()
            self.assertAlmostEqual(total, expected, delta=1e-9*abs(expected))
        if HAVE_JAX:
            from hostsfh.backends.jax.science_model import loglike_cube
            np.testing.assert_allclose(loglike_cube(probes["cube"], context, family),
                                       probes["total"], rtol=1e-10)
        return out, context, probes

    @staticmethod
    def ab_norm(toy, curve):
        """Number by which the toy package divides a flux integral."""
        response = np.interp(toy.wave*(1+toy.redshift), toy.wave,
                             np.interp(toy.wave, *curve.T, left=0, right=0))
        return (np.sum(response*np.gradient(toy.wave)*toy.wave)
                / _filters.pivot_wavelength(curve)**2)

    def test_delayed(self):
        out, context, probes = self.check(self.write(systematic_fraction=.02), "delayed", True)
        # Only what the prior can reach is stored.
        np.testing.assert_array_equal(context["sed"]["metallicity_nodes"], [.02, .3, 1., 2.5])
        # Half of the rows are near the data, so they are far more likely than random ones.
        self.assertGreater(np.median(probes["total"][1::2]), np.median(probes["total"][::2]))
        model, reference = (json.loads((out/name).read_text())
                            for name in ("MODEL.json", "REFERENCE.json"))
        self.assertEqual(model["mode"], "population_joint")
        self.assertEqual(model["zones"], ["global"])
        self.assertEqual(model["model"]["solar_metallicity"], .02)
        self.assertEqual([band["band"] for band in model["model"]["passbands"]],
                         ["uv", "g", "r", "ir"])
        self.assertEqual(model["sampled_parameter_order"], reference["parameter_order"])
        self.assertEqual(model["likelihood_target"], reference["spectral_target"])
        self.assertEqual((out/"PHOTOMETRY.json").read_text(), self.write(
            systematic_fraction=.02).read_text())

    def test_continuity_without_exact_lines(self):
        self.check(self.write(), "continuity4", False)

    def test_two_zones_with_correlated_errors(self):
        path = self.two_zones()
        data = json.loads(path.read_text())
        data["error_correlation"] = [["g_inner", "g_global", .4]]
        path.write_text(json.dumps(data))
        out, context, _ = self.check(path, "delayed", True)
        np.testing.assert_array_equal(context["likelihood"]["photometry_weights"],
                                      [[.8, .1], [1, 1], [1, 0], [1, 1], [1, 0], [1, 1]])
        self.assertEqual(json.loads((out/"MODEL.json").read_text())["zones"], ["inner", "outer"])

    def test_high_redshift_drops_templates_older_than_the_universe(self):
        # The line at 1215 A falls into the uv filter, so the gas between the galaxies counts too.
        out, context, _ = self.check(self.write(redshift=.7), "continuity4", True)
        grid = np.load(out/"history_grid.npz")
        self.assertEqual(grid["live_frac_grid"].shape, (4, 7))       # 6.7 Gyr: the last is gone
        self.assertEqual(len(context["sed"]["histogram_edge_index"]), 8)
        np.testing.assert_array_equal(grid["age_width_years"], context["sed"]["age_width_year"])

    def test_held_band(self):
        out, context, _ = self.check(self.write(), "delayed", False, held_bands=["r"])
        block = context["likelihood"]["photometry"]
        self.assertEqual(block["held_index"].tolist(), [2])
        self.assertEqual(block["fit_index"].tolist(), [0, 1, 3])
        for name in ("MODEL.json", "REFERENCE.json"):
            self.assertEqual(json.loads((out/name).read_text())["held_observables"], ["r"])

    def test_wavelengths_without_influence_are_dropped(self):
        optical = [dict(band="g", filter_file="g.dat", flux_ujy=1., error=.1)]
        _, context, _ = self.check(self.write(optical), "delayed", False)
        wave = context["sed"]["wavelength_rest_A"]
        self.assertTrue(55 < wave[0] < 60 and 31000 < wave[-1] < 31200)

    def test_no_emission_line_in_any_filter(self):
        infrared = [dict(band="ir", filter_file="ir.dat", flux_ujy=0., error=2.)]
        _, context, _ = self.check(self.write(infrared), "delayed", True)
        self.assertTrue(np.all(np.diff(context["sed"]["wavelength_rest_A"]) > 0))

    def test_a_package_with_other_fluxes_is_refused(self):
        with self.assertRaisesRegex(ValueError, "differ, by up to 1e-06"):
            prepare.prepare_bundle(self.write(), self.folder/"bundle",
                                   templates=ToyPackage(False, flux_error=1e-6))
        self.assertFalse((self.folder/"bundle").exists())


class FluxScale(SyntheticFiles):
    """Independent of any stellar model: spectra whose AB magnitude is known."""

    def matrix(self, ebv):
        data = prepare.read_photometry(self.write(ebv_mw=ebv))
        dimmed = [_filters.dim_by_milky_way(curve, ebv) for curve in data.curves]
        light = ToyPackage(False).load(data.redshift, "delayed", dimmed, None, 1000.)
        return light.wave_A*(1+data.redshift), prepare._filter_integrals(
            light, data, dimmed)["matrix"]

    def test_flat_spectrum_has_the_same_flux_in_every_band(self):
        wave, matrix = self.matrix(0.)
        one_microjansky = 1e-29*2.99792458e18/wave**2                 # erg/s/cm2/A
        np.testing.assert_allclose(matrix @ one_microjansky, 1., rtol=3e-3)

    def test_milky_way_dust_inside_the_filter(self):
        observed, matrix = self.matrix(.3)
        spectrum = 1e-29*2.99792458e18/observed**2*(observed/5000)
        for band, (low, high) in zip(matrix, ((1500, 2200), (4000, 5400), (5600, 7000))):
            x = np.linspace(low, high, 20001)
            response = np.interp(x, [low, high], [.4, .5])
            dust = 10**(-.4*.3*prepare.fitzpatrick99(x))
            expected = (trapezoid(response*dust*x/5000/x, x)/trapezoid(response/x, x))
            self.assertAlmostEqual(band @ spectrum/expected, 1, delta=3e-3)

    def test_fitzpatrick_curve(self):
        # From the function fitzpatrick99 of the Python package "extinction" 0.4.
        wave = [1500, 2175, 2700, 3600, 4400, 5500, 8000, 12500, 22000, 34000]
        expected = [8.067775, 9.535237, 6.264838, 4.789601, 4.0587, 3.031166, 1.715344, .796112,
                    .338283, .195233]
        np.testing.assert_allclose(prepare.fitzpatrick99(wave), expected, atol=1e-6)
        self.assertTrue(0 < prepare.fitzpatrick99(2.2e5) < .03)
        with self.assertRaisesRegex(ValueError, "starts at 910 A, got 800 A"):
            prepare.fitzpatrick99([800., 5000.])


class PhotometryFile(SyntheticFiles):
    def test_units_signs_and_extra_errors(self):
        data = prepare.read_photometry(self.write([
            dict(band="mag", filter_file="g.dat", mag_ab=21.4, error=.1),
            dict(band="limit", filter_file="uv.dat", flux_ujy=0, error=3, systematic_fraction=.1),
            dict(band="negative", filter_file="r.dat", flux_ujy=-2.5, error=2)],
            systematic_fraction=.04))
        np.testing.assert_allclose(data.flux, [10., 0., -2.5])
        np.testing.assert_allclose(data.error, [10*.1*np.log(10)/2.5, 3, 2])
        np.testing.assert_array_equal(data.fraction, [.04, .1, .04])
        self.assertEqual(data.zones, ("global",))
        np.testing.assert_array_equal(data.zone_weights, np.ones((3, 1)))

    def test_example_file_is_valid(self):
        data = prepare.read_photometry(EXAMPLE)
        self.assertEqual(len(data.bands), 10)
        pivots = [_filters.pivot_wavelength(curve) for curve in data.curves]
        self.assertTrue(np.all(np.diff(pivots) > 0))

    def test_errors_name_the_entry(self):
        def band(**changes):
            entry = dict(band="g", filter_file="g.dat", flux_ujy=1., error=.1)
            entry.update(changes)
            return [{key: value for key, value in entry.items() if value is not None}]

        two = band()+band(band="r", filter_file="r.dat")
        cases = [
            (dict(redshift=0), "redshift must be above 0"),
            (dict(redshift="0.1"), "redshift must be a finite number, got '0.1'"),
            (dict(ebv_mw=None), "ebv_mw must be a finite number"),
            (dict(bands=[]), "bands must be a list"),
            (dict(red_shift=.1), "unknown key 'red_shift', did you mean 'redshift'"),
            (dict(bands=band(flux_ujy=None)), "band 'g': give either flux_ujy .* or mag_ab"),
            (dict(bands=band(mag_ab=20.)), "band 'g': give either"),
            (dict(bands=band(flux_ujy=None, mag_ab=99)), "mag_ab must be at least -5"),
            (dict(bands=band(error=0)), "band 'g': error must be above 0, got 0"),
            (dict(bands=band(error=float("nan"))), "error must be a finite number"),
            (dict(bands=band(flux=1.)), "unknown key 'flux', did you mean 'flux_ujy'"),
            (dict(bands=band(zone="core")), "zone must be 'global', 'inner' or 'outer'"),
            (dict(bands=band(zone="inner")), "two zones need measurements"),
            (dict(bands=band(zone_weights=[1.2, 0])), "two numbers from 0 to 1"),
            (dict(bands=band()+band()), "'g' is used twice"),
            (dict(bands=two, error_correlation=[["g", "i", .5]]), "two different bands"),
            (dict(bands=two, error_correlation=[["g", "r", 1]]), "between -1 and 1"),
        ]
        for changes, message in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                prepare.read_photometry(self.write(**changes))
        with self.assertRaisesRegex(FileNotFoundError, "missing.dat does not exist"):
            prepare.read_photometry(self.write(band(filter_file="missing.dat")))
        with self.assertRaisesRegex(IsADirectoryError, "is a folder; filter_file must be"):
            prepare.read_photometry(self.write(band(filter_file=".")))
        (self.folder/"broken.json").write_text("{")
        with self.assertRaisesRegex(ValueError, "broken.json is not a JSON file"):
            prepare.read_photometry(self.folder/"broken.json")
        impossible = [["uv", "g", .9], ["g", "r", .9], ["uv", "r", -.9]]
        with self.assertRaisesRegex(ValueError, "not positive definite"):
            prepare.read_photometry(self.write(error_correlation=impossible))

    def test_filter_files(self):
        def curve(*rows):
            np.savetxt(self.folder/"test.dat", rows)
            return _filters.read_curve(self.folder/"test.dat")

        box = curve([3999, 0], [4000, 1], [5000, 1], [5001, 0])
        self.assertTrue(np.all(box[:, 1] > 0))
        self.assertLess(np.max(np.diff(np.log(box[:, 0]))), 1.001e-3)
        # Pivot wavelength of a box: sqrt((b^2-a^2)/2 / ln(b/a)).
        self.assertAlmostEqual(_filters.pivot_wavelength(box)/np.sqrt(4.5e6/np.log(1.25)), 1,
                               delta=1e-4)
        for rows, message in ((([5000, 1], [4000, 1]), "must increase"),
                              (([4000, 1], [5000, -.1]), "must not be negative"),
                              (([4000, 0], [5000, 0]), "nor zero everywhere"),
                              (([400, 1], [500, 1]), "unit must be Angstrom"),
                              (([4000], [5000]), "two columns")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                curve(*rows)


class Command(SyntheticFiles):
    def run_main(self, *arguments, templates=None):
        out, self.errors = io.StringIO(), io.StringIO()
        with (mock.patch.object(prepare, "Bagpipes", lambda: templates or ToyPackage(True)),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(self.errors)):
            status = prepare.main([str(argument) for argument in arguments])
        return status, out.getvalue()

    def galaxy(self, error=.03, bands=("uv", "g", "r", "i", "z", "h", "ir"), **changes):
        """Entries of a SYNTHETIC galaxy that has the light of the toy templates."""
        for name, low, high in (("i", 7000, 8200), ("z", 8300, 9300), ("h", 15000, 18000)):
            np.savetxt(self.folder/f"{name}.dat", [[low, .4], [high, .5]])
        curves = [_filters.read_curve(self.folder/f"{name}.dat") for name in bands]
        toy = ToyPackage(True)
        toy.load(.08, "delayed", curves, None, 300.)
        flux = toy.photometry([8., 10.5, .8, 2., .4])
        noise = np.random.default_rng(1).normal(size=len(flux))*error
        return [dict(band=name, filter_file=f"{name}.dat", flux_ujy=f*(1+e), error=error*f)
                for name, f, e in zip(bands, flux, noise)]

    def quick_fit(self, bands, **options):
        status, text = self.run_main(self.write(bands, ebv_mw=0., **options), "--out",
                                     tempfile.mkdtemp(dir=self.folder))
        self.assertEqual(status, 0)
        return text, self.errors.getvalue()

    def test_warning_before_the_fit(self):
        """The three mistakes of a user: magnitude system, magnitudes as fluxes, filter in nm."""
        text, errors = self.quick_fit(self.galaxy())
        self.assertEqual(errors, "")
        self.assertNotIn("note:", text)

        vega, magnitudes, nanometres = self.galaxy(), self.galaxy(), self.galaxy()
        for key in ("flux_ujy", "error"):
            vega[-1][key] *= 10**(.4*2.699)
        for band in magnitudes:
            band.update(flux_ujy=23.9-2.5*np.log10(band["flux_ujy"]), error=.02)
        curve = np.loadtxt(self.folder/"h.dat")
        np.savetxt(self.folder/"h_nm.dat", curve*[.1, 1.])
        nanometres[5]["filter_file"] = "h_nm.dat"
        for bands, worst in ((vega, "ir"), (magnitudes, ""), (nanometres, "h")):
            text, errors = self.quick_fit(bands)
            self.assertRegex(errors, "^hostsfh prepare: warning: a quick fit does not reach the "
                             f"data: chi-square [0-9]+ for 7 bands; worst band {worst}")
            self.assertEqual("mag_ab" in text, bands is magnitudes)

    def test_notes_about_probable_mistakes(self):
        band = dict(band="g", filter_file="g.dat", flux_ujy=400., error=20.)
        cases = [
            ([dict(band, flux_ujy=-3.)], {}, "no fitted band is brighter than 3 times its error"),
            ([band, dict(band, band="g2")], {}, "g and g2 have the same filter and the same flux"),
            ([band], dict(redshift=1e-5), "Is the redshift right?"),
            ([dict(band, flux_ujy=17.2, error=.1)], {}, 'The key for AB magnitudes is "mag_ab"')]
        for bands, options, words in cases:
            text = " ".join(self.quick_fit(bands, **options)[0].split())
            self.assertIn(words, text)
        # The same flux given as a magnitude, and one flux in two different filters, are fine.
        magnitude = dict(band="g", filter_file="g.dat", mag_ab=20.8, error=.005)
        for bands in ([magnitude], [band, dict(band, band="r", filter_file="r.dat")]):
            text = self.quick_fit(bands, systematic_fraction=.03)[0]
            self.assertNotIn("note:", text)

    def test_report_and_next_step(self):
        out = self.folder/"new bundle"
        status, text = self.run_main(self.write(), "--out", out, "--held-band", "uv", "ir")
        self.assertEqual(status, 0)
        self.assertIn(f"hostsfh fit --bundle '{out}' --seed", text)
        used = {line.split()[0]: line.split()[-1] for line in text.splitlines()
                if line.split()[-1:] in (["fit"], ["held"])}
        self.assertEqual(used, dict(uv="held", g="fit", r="fit", ir="held"))
        self.assertNotIn("note:", text)                                  # the errors are 5 %

    def test_note_about_tiny_errors(self):
        bands = [dict(band="g", filter_file="g.dat", mag_ab=18., error=.002)]
        _, text = self.run_main(self.write(bands), "--out", self.folder/"b", "--resolution", 100)
        self.assertRegex(text, "note: the total error of g is below 2 %")

    def test_refusals(self):
        def refused(path, message, *options, error=ValueError, out=self.folder/"b"):
            with self.subTest(message), self.assertRaisesRegex(error, message):
                self.run_main(path, "--out", out, *options)
            self.assertFalse((self.folder/"b").exists())

        path = self.write()
        refused(path, "not an empty folder", error=FileExistsError, out=self.folder)
        refused(path, "'z' is not in the photometry file", "--held-band", "z")
        refused(path, "At least one band", "--held-band", "uv", "g", "r", "ir")
        refused(path, "between 50 and 5000", "--resolution", 10)
        refused(self.write(redshift=3.), "Use the family 'delayed'", "--family", "continuity4")
        refused(self.two_zones(), "Without the held bands", "--held-band", "uv_inner", "g_inner",
                "r_inner")

    def test_without_bagpipes(self):
        with (mock.patch.dict(sys.modules, bagpipes=None),
              self.assertRaises(ModuleNotFoundError) as caught):
            prepare.main([str(self.write()), "--out", str(self.folder/"b")])
        self.assertEqual(caught.exception.name, "bagpipes")


@unittest.skipUnless(HAVE_BAGPIPES, "BAGPIPES is not installed")
class RealBagpipes(unittest.TestCase):
    """The SYNTHETIC example galaxy with the installed BAGPIPES."""

    def test_example(self):
        import bagpipes
        settings = {name: getattr(bagpipes.config, name, None) for name in
                    ("R_phot", "R_other", "max_redshift", "cache_grids")}
        truth = json.loads((EXAMPLE.parent/"SYNTHETIC_truth.json").read_text())["parameters"]
        with tempfile.TemporaryDirectory() as folder:
            for family in ("delayed", "continuity4"):
                out = prepare.prepare_bundle(EXAMPLE, Path(folder)/family, family=family)
                context = load_tree(out/"context.npz")
                probes = np.load(out/"native_probes.npz")
                self.assertLess(probes["max_relative_flux_difference"], 1e-10)
                if HAVE_JAX:
                    from hostsfh.backends.jax.science_model import loglike_cube
                    np.testing.assert_allclose(loglike_cube(probes["cube"], context, family),
                                               probes["total"], rtol=1e-10)
                if family == "delayed":
                    # The example was made with a fine integral over a BAGPIPES spectrum.
                    flux = _numpy_model.photometry(list(truth.values()), context, family)
                    block = context["likelihood"]["photometry"]
                    pull = (block["observed"]-flux)/np.sqrt(
                        np.diag(block["covariance"])+(block["fraction"]*flux)**2)
                    self.assertLess(np.sum(pull**2), 20)                 # 10 bands
        self.assertEqual(settings, {name: getattr(bagpipes.config, name, None)
                                    for name in settings})


if __name__ == "__main__":
    unittest.main()
