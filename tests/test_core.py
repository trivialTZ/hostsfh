"""SYNTHETIC analytical science contracts; offline and small."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hostsfh import SFHPosterior, PowerLawDTD, convolve
from hostsfh.events import history_kernels
from hostsfh.io import load_sfh, save_sfh
from hostsfh.likelihood import GaussianMeasurement
from hostsfh.posterior import held_mixture


class EventScience(unittest.TestCase):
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

    def test_sfr_conversion_has_years_not_gyr_factor(self):
        sfh = SFHPosterior.from_sfr([[[2.]]], age_lower_gyr=[.1], age_upper_gyr=[.6],
                                   log_weight=[0.])
        self.assertEqual(sfh.formed_mass[0, 0, 0], 1e9)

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

    def test_host_and_occurrence_conditioning_differ(self):
        sfh = SFHPosterior([[[1., 0.]], [[0., 1.]]], [.1, 1.], [1., 10.],
                           np.log([.5, .5]))
        result = convolve(sfh, delay_edges_gyr=[.1, 1., 10.], dtds=[PowerLawDTD(1., .1)])
        np.testing.assert_allclose(result.mean(conditioning="host")[0, 0], [.5, .5])
        np.testing.assert_allclose(result.mean(conditioning="event")[0, 0], [10/11, 1/11])
        with self.assertRaises(TypeError):
            result.mean()

    def test_zero_rate_retained_and_host_average_fails_explicitly(self):
        sfh = SFHPosterior([[[0.]], [[1.]]], [.1], [1.], np.log([.5, .5]))
        result = convolve(sfh, delay_edges_gyr=[.1, 1.], dtds=[PowerLawDTD(1., .1)])
        self.assertTrue(np.isnan(result.probability[0]).all())
        with self.assertRaises(ValueError):
            result.mean(conditioning="host")
        np.testing.assert_allclose(result.mean(conditioning="event"), 1.)

    def test_outside_grid_is_reported(self):
        q, _, tail = history_kernels([[1.]], [.1], [10.], [9.9e9], [1., 10.], [1.], [.1])
        np.testing.assert_allclose(q, 1.)
        np.testing.assert_allclose(tail, .5)

    def test_overlapping_cells_wrong_units_and_invalid_dtd_rejected(self):
        with self.assertRaises(ValueError):
            SFHPosterior([[[1., 1.]]], [.1, .5], [1., 2.], [0.])
        with self.assertRaises(ValueError):
            history_kernels([[1.]], [.1], [1.], [.9], [.1, 1.], [1.], [.1])
        with self.assertRaises(ValueError):
            history_kernels([[1.]], [.1], [1.], [9e8], [.1, 1.], [np.nan], [.1])

    def test_sfh_interchange_preserves_original_weights_and_pairing(self):
        sfh = SFHPosterior([[[1.], [2.]], [[3.], [4.]]], [.1], [1.],
                           np.log([.1, .9]), ("inner", "outer"), "SYNTHETIC")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sfh.npz"
            save_sfh(path, sfh)
            loaded = load_sfh(path)
            np.testing.assert_array_equal(loaded.formed_mass, sfh.formed_mass)
            np.testing.assert_allclose(loaded.log_weight, sfh.log_weight)
            self.assertEqual(loaded.zones, sfh.zones)


class HeldoutScience(unittest.TestCase):
    def test_negative_flux_and_correlated_holdout_schur_complement(self):
        model = GaussianMeasurement(dict(observed=[-1., 2.], covariance=[[1., .5], [.5, 1.]],
                                         observable_order=["g", "r"], held_indices=[1]), scope="holdout")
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
