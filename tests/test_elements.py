import math
import unittest

import numpy as np

from kepler_lab.constants import MU_EARTH
from kepler_lab.elements import (OrbitalElements, angular_momentum_magnitude,
                                 elements_to_state, orbital_period,
                                 specific_energy, state_to_elements)
from kepler_lab.kepler import wrap_to_pi


def angle_diff(a, b):
    return abs(wrap_to_pi(a - b))


class TestElementsRoundTrip(unittest.TestCase):
    def test_round_trip_nondegenerate(self):
        el = OrbitalElements(a=10000.0, e=0.2, i=math.radians(40.0),
                             raan=math.radians(80.0), argp=math.radians(30.0),
                             nu=math.radians(120.0))
        r, v = elements_to_state(el)
        el2 = state_to_elements(r, v)
        self.assertAlmostEqual(el2.a, el.a, places=6)
        self.assertAlmostEqual(el2.e, el.e, places=9)
        self.assertAlmostEqual(el2.i, el.i, places=9)
        self.assertLess(angle_diff(el2.raan, el.raan), 1e-9)
        self.assertLess(angle_diff(el2.argp, el.argp), 1e-9)
        self.assertLess(angle_diff(el2.nu, el.nu), 1e-9)

    def test_round_trip_state_vector(self):
        # State -> elements -> state must reproduce the state.
        r0 = np.array([7000.0, 1000.0, 2000.0])
        v0 = np.array([-1.0, 7.0, 2.5])
        el = state_to_elements(r0, v0)
        r1, v1 = elements_to_state(el)
        np.testing.assert_allclose(r1, r0, atol=1e-6)
        np.testing.assert_allclose(v1, v0, atol=1e-9)

    def test_circular_equatorial(self):
        el = OrbitalElements(a=7000.0, e=0.0, i=0.0, raan=0.0, argp=0.0,
                             nu=math.radians(45.0))
        r, v = elements_to_state(el)
        el2 = state_to_elements(r, v)
        self.assertAlmostEqual(el2.a, 7000.0, places=6)
        self.assertLess(el2.e, 1e-8)
        self.assertAlmostEqual(el2.i, 0.0, places=9)
        self.assertLess(angle_diff(el2.nu, math.radians(45.0)), 1e-9)

    def test_radius_at_perigee_apogee(self):
        el = OrbitalElements(a=10000.0, e=0.3, i=0.2, raan=0.0, argp=0.0,
                             nu=0.0)
        r, _ = elements_to_state(el)
        self.assertAlmostEqual(np.linalg.norm(r), 10000.0 * (1 - 0.3),
                               places=6)
        el_ap = OrbitalElements(a=10000.0, e=0.3, i=0.2, raan=0.0, argp=0.0,
                                nu=math.pi)
        r_ap, _ = elements_to_state(el_ap)
        self.assertAlmostEqual(np.linalg.norm(r_ap), 10000.0 * (1 + 0.3),
                               places=6)

    def test_vis_viva(self):
        # v^2 = mu (2/r - 1/a)
        el = OrbitalElements(a=12000.0, e=0.4, i=0.5, raan=1.0, argp=0.3,
                             nu=2.0)
        r, v = elements_to_state(el)
        r_mag = np.linalg.norm(r)
        expected_v2 = MU_EARTH * (2.0 / r_mag - 1.0 / el.a)
        self.assertAlmostEqual(float(np.dot(v, v)), expected_v2, places=6)


class TestHelpers(unittest.TestCase):
    def test_iss_period(self):
        # ISS-like a = 6793 km -> period ~5550-5580 s (~92.7 min).
        T = orbital_period(6793.0)
        self.assertGreater(T, 5500.0)
        self.assertLess(T, 5620.0)

    def test_geo_period_is_sidereal_day(self):
        T = orbital_period(42164.0)
        self.assertAlmostEqual(T, 86164.0, delta=60.0)

    def test_energy_and_angular_momentum(self):
        el = OrbitalElements(a=9000.0, e=0.1, i=0.3, raan=0.0, argp=0.0,
                             nu=1.0)
        r, v = elements_to_state(el)
        energy = np.dot(v, v) / 2 - MU_EARTH / np.linalg.norm(r)
        self.assertAlmostEqual(energy, specific_energy(el.a), places=9)
        h = np.linalg.norm(np.cross(r, v))
        self.assertAlmostEqual(h, angular_momentum_magnitude(el.a, el.e),
                               places=6)

    def test_invalid_elements_raise(self):
        with self.assertRaises(ValueError):
            OrbitalElements(a=-100.0, e=0.1, i=0, raan=0, argp=0, nu=0)
        with self.assertRaises(ValueError):
            OrbitalElements(a=7000.0, e=1.0, i=0, raan=0, argp=0, nu=0)


if __name__ == "__main__":
    unittest.main()
