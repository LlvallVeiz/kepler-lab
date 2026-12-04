import math
import unittest

from kepler_lab.kepler import (eccentric_to_true, mean_to_true, solve_kepler,
                               true_to_eccentric, true_to_mean, wrap_to_pi)


class TestKeplerSolver(unittest.TestCase):
    def test_circular_e_zero(self):
        for M in (0.0, 0.5, 1.0, 3.0, 6.0):
            self.assertAlmostEqual(solve_kepler(M, 0.0), M % (2 * math.pi),
                                   places=12)

    def test_m_zero_gives_e_zero(self):
        for e in (0.0, 0.1, 0.5, 0.9):
            self.assertAlmostEqual(solve_kepler(0.0, e), 0.0, places=12)

    def test_residual_small(self):
        cases = [(0.3, 0.1), (1.0, 0.5), (2.5, 0.7), (0.1, 0.9),
                 (3.0, 0.9), (5.5, 0.9), (4.0, 0.3), (6.0, 0.99)]
        for M, e in cases:
            E = solve_kepler(M, e)
            residual = abs(wrap_to_pi(E - e * math.sin(E) - M))
            self.assertLess(residual, 1e-10, f"M={M} e={e} residual={residual}")

    def test_invalid_eccentricity_raises(self):
        with self.assertRaises(ValueError):
            solve_kepler(1.0, 1.0)
        with self.assertRaises(ValueError):
            solve_kepler(1.0, -0.1)
        with self.assertRaises(ValueError):
            solve_kepler(1.0, 1.5)


class TestAnomalies(unittest.TestCase):
    def test_true_eccentric_round_trip(self):
        for e in (0.0, 0.2, 0.6, 0.9):
            for nu_deg in (0, 30, 90, 179, 200, 270, 359):
                nu = math.radians(nu_deg)
                E = true_to_eccentric(nu, e)
                nu2 = eccentric_to_true(E, e)
                self.assertAlmostEqual(abs(wrap_to_pi(nu2 - nu)), 0.0,
                                       places=9)

    def test_eccentric_true_round_trip(self):
        for e in (0.1, 0.5):
            for E_deg in (10, 100, 190, 350):
                E = math.radians(E_deg)
                nu = eccentric_to_true(E, e)
                E2 = true_to_eccentric(nu, e)
                self.assertAlmostEqual(abs(wrap_to_pi(E2 - E)), 0.0, places=9)

    def test_mean_true_round_trip(self):
        for e in (0.0, 0.4, 0.8):
            for M_deg in (15, 120, 300):
                M = math.radians(M_deg)
                nu = mean_to_true(M, e)
                M2 = true_to_mean(nu, e)
                self.assertAlmostEqual(abs(wrap_to_pi(M2 - M)), 0.0, places=9)

    def test_perigee_apogee(self):
        # At perigee/apogee all anomalies coincide (0 and pi).
        self.assertAlmostEqual(eccentric_to_true(0.0, 0.5), 0.0, places=12)
        self.assertAlmostEqual(eccentric_to_true(math.pi, 0.5), math.pi,
                               places=12)


if __name__ == "__main__":
    unittest.main()
