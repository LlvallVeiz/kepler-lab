import math
import unittest
from datetime import datetime, timezone

import numpy as np

from kepler_lab.constants import MU_EARTH, R_EARTH
from kepler_lab.elements import OrbitalElements, orbital_period
from kepler_lab.propagate import (beta_angle_deg, eclipse_fraction_circular,
                                  gmst_deg, ground_track, is_eclipsed,
                                  j2_secular_rates, propagate,
                                  sun_direction_eci)


def iss_elements():
    return OrbitalElements(a=6793.0, e=0.0005, i=math.radians(51.6),
                           raan=math.radians(40.0), argp=math.radians(10.0),
                           nu=math.radians(20.0))


class TestPropagation(unittest.TestCase):
    def test_energy_angular_momentum_conserved(self):
        el = OrbitalElements(a=10000.0, e=0.25, i=0.6, raan=0.7, argp=0.4,
                             nu=0.3)
        T = orbital_period(el.a)
        times = np.linspace(0, T, 51)
        res = propagate(el, times, use_j2=False)
        energies = []
        hs = []
        for r, v in zip(res.r_eci, res.v_eci):
            energies.append(np.dot(v, v) / 2 - MU_EARTH / np.linalg.norm(r))
            hs.append(np.cross(r, v))
        energies = np.array(energies)
        self.assertLess(np.max(np.abs(energies - energies[0])), 1e-9)
        hs = np.array(hs)
        self.assertLess(np.max(np.abs(hs - hs[0])), 1e-6)

    def test_returns_to_start_after_one_period(self):
        el = iss_elements()
        T = orbital_period(el.a)
        res = propagate(el, [0.0, T], use_j2=False)
        np.testing.assert_allclose(res.r_eci[1], res.r_eci[0], atol=1e-4)

    def test_radius_bounded(self):
        el = OrbitalElements(a=15000.0, e=0.5, i=0.2, raan=0.0, argp=0.0,
                             nu=0.0)
        res = propagate(el, np.linspace(0, orbital_period(el.a), 200))
        radii = np.linalg.norm(res.r_eci, axis=1)
        self.assertGreaterEqual(radii.min(), el.a * (1 - el.e) - 1e-6)
        self.assertLessEqual(radii.max(), el.a * (1 + el.e) + 1e-6)


class TestJ2(unittest.TestCase):
    def test_raan_dot_negative_prograde(self):
        raan_dot, _, _ = j2_secular_rates(6793.0, 0.0005, math.radians(51.6))
        self.assertLess(raan_dot, 0.0)

    def test_iss_raan_dot_magnitude(self):
        # ISS nodal regression ~ -5 deg/day.
        raan_dot, _, _ = j2_secular_rates(6793.0, 0.0005, math.radians(51.6))
        deg_per_day = math.degrees(raan_dot) * 86400.0
        self.assertLess(deg_per_day, -4.5)
        self.assertGreater(deg_per_day, -5.5)

    def test_sun_synchronous(self):
        # a = 6878 km (~500 km alt), i = 97.4 deg -> RAAN_dot ~ +0.9856 deg/day
        # (Earth's mean motion around the Sun).
        raan_dot, _, _ = j2_secular_rates(6878.0, 0.0, math.radians(97.4))
        deg_per_day = math.degrees(raan_dot) * 86400.0
        self.assertAlmostEqual(deg_per_day, 0.9856, delta=0.05)

    def test_j2_propagation_moves_raan(self):
        el = iss_elements()
        res = propagate(el, [0.0, 86400.0], use_j2=True)
        draan_deg = math.degrees(res.elements[1].raan - res.elements[0].raan)
        self.assertLess(draan_deg, -4.5)
        self.assertGreater(draan_deg, -5.5)
        # a, e, i constant under secular J2.
        self.assertEqual(res.elements[1].a, el.a)
        self.assertEqual(res.elements[1].e, el.e)
        self.assertEqual(res.elements[1].i, el.i)


class TestGMSTAndGroundTrack(unittest.TestCase):
    def test_gmst_at_j2000(self):
        dt = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        self.assertAlmostEqual(gmst_deg(dt), 280.46061837, places=6)

    def test_gmst_increases_about_361_deg_per_day(self):
        dt1 = datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
        dt2 = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)
        advance = (gmst_deg(dt2) - gmst_deg(dt1)) % 360.0
        # 360.9856 mod 360 = 0.9856 deg extra per solar day.
        self.assertAlmostEqual(advance, 0.98564736629, places=6)

    def test_groundtrack_latitude_bounded_by_inclination(self):
        el = iss_elements()
        start = datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
        _, lats, lons, _ = ground_track(el, start, 11100.0, 60.0)
        self.assertLessEqual(np.max(np.abs(lats)), 51.6 + 1e-6)
        self.assertTrue(np.all(lons >= -180.0))
        self.assertTrue(np.all(lons < 180.0))

    def test_equatorial_groundtrack_latitude_zero(self):
        el = OrbitalElements(a=7000.0, e=0.0, i=0.0, raan=0.0, argp=0.0,
                             nu=0.0)
        start = datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
        _, lats, _, _ = ground_track(el, start, 3600.0, 120.0)
        np.testing.assert_allclose(lats, 0.0, atol=1e-9)


class TestEclipse(unittest.TestCase):
    def test_anti_sun_satellite_eclipsed(self):
        sun = np.array([1.0, 0.0, 0.0])
        r = np.array([-6778.0, 0.0, 0.0])  # directly behind Earth
        self.assertTrue(is_eclipsed(r, sun))

    def test_sun_side_satellite_not_eclipsed(self):
        sun = np.array([1.0, 0.0, 0.0])
        r = np.array([6778.0, 0.0, 0.0])
        self.assertFalse(is_eclipsed(r, sun))

    def test_offset_beyond_earth_radius_not_eclipsed(self):
        sun = np.array([1.0, 0.0, 0.0])
        r = np.array([-6778.0, R_EARTH + 100.0, 0.0])
        self.assertFalse(is_eclipsed(r, sun))

    def test_eclipse_fraction_beta_zero_leo(self):
        # r = 6778 km, beta = 0 -> fraction ~0.39.
        frac = eclipse_fraction_circular(6778.0, 0.0)
        self.assertGreater(frac, 0.37)
        self.assertLess(frac, 0.40)

    def test_eclipse_fraction_zero_for_high_beta(self):
        # beta = 80 deg: orbit plane nearly perpendicular to Sun -> no eclipse.
        self.assertEqual(eclipse_fraction_circular(6778.0, 80.0), 0.0)

    def test_eclipse_fraction_geo_small(self):
        frac = eclipse_fraction_circular(42164.0, 0.0)
        # GEO max eclipse ~72 min of 1436 min sidereal day ~ 0.05.
        self.assertGreater(frac, 0.04)
        self.assertLess(frac, 0.06)

    def test_beta_angle(self):
        h = np.array([0.0, 0.0, 1.0])
        sun_in_plane = np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(beta_angle_deg(h, sun_in_plane), 0.0, places=9)
        sun_normal = np.array([0.0, 0.0, 1.0])
        self.assertAlmostEqual(beta_angle_deg(h, sun_normal), 90.0, places=9)

    def test_sun_direction_is_unit(self):
        dt = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
        s = sun_direction_eci(dt)
        self.assertAlmostEqual(np.linalg.norm(s), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
