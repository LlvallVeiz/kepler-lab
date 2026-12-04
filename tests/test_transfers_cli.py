import io
import math
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

from kepler_lab.cli import main
from kepler_lab.constants import R_EARTH, R_GEO
from kepler_lab.transfers import circular_speed, hohmann, hohmann_altitudes

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestHohmann(unittest.TestCase):
    def test_leo300_to_geo(self):
        res = hohmann(R_EARTH + 300.0, R_GEO)
        self.assertGreater(res.dv_total, 3.8)
        self.assertLess(res.dv_total, 4.0)
        # Transfer time ~5.3 h.
        self.assertGreater(res.transfer_time_h, 5.0)
        self.assertLess(res.transfer_time_h, 5.6)

    def test_same_radius_zero_dv(self):
        res = hohmann(7000.0, 7000.0)
        self.assertAlmostEqual(res.dv1, 0.0, places=12)
        self.assertAlmostEqual(res.dv2, 0.0, places=12)
        self.assertAlmostEqual(res.dv_total, 0.0, places=12)

    def test_altitudes_helper_matches_radii(self):
        a = hohmann_altitudes(300.0, 35785.863)
        b = hohmann(R_EARTH + 300.0, R_EARTH + 35785.863)
        self.assertAlmostEqual(a.dv_total, b.dv_total, places=12)

    def test_descending_transfer(self):
        up = hohmann(6678.137, 42164.0)
        down = hohmann(42164.0, 6678.137)
        self.assertAlmostEqual(up.dv_total, down.dv_total, places=9)

    def test_circular_speed_leo(self):
        # 300 km circular speed ~7.73 km/s.
        v = circular_speed(R_EARTH + 300.0)
        self.assertGreater(v, 7.6)
        self.assertLess(v, 7.8)

    def test_transfer_ellipse_semimajor(self):
        res = hohmann(7000.0, 14000.0)
        self.assertAlmostEqual(res.a_transfer, 10500.0, places=9)
        # Transfer time = half the transfer-ellipse period.
        expected = math.pi * math.sqrt(10500.0 ** 3 / 398600.4418)
        self.assertAlmostEqual(res.transfer_time_s, expected, places=6)


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        self.assertEqual(code, 0)
        return buf.getvalue()

    def test_cli_hohmann(self):
        out = self.run_cli(["hohmann", "--alt1", "300", "--alt2", "35785.863"])
        self.assertIn("dv_total", out)
        self.assertIn("transfer_time", out)

    def test_cli_propagate(self):
        out = self.run_cli(["propagate", "--a", "6793", "--e", "0.0005",
                            "--i-deg", "51.6", "--duration", "600",
                            "--step", "300"])
        self.assertIn("period", out)

    def test_cli_propagate_json_j2(self):
        out = self.run_cli(["propagate", "--a", "6793", "--e", "0.0005",
                            "--i-deg", "51.6", "--duration", "300",
                            "--step", "300", "--j2", "--json"])
        self.assertIn('"samples"', out)
        self.assertIn('"j2": true', out)

    def test_cli_elements_round_trip(self):
        out = self.run_cli(["elements", "to-state", "--a", "6793",
                            "--e", "0.01", "--i-deg", "51.6",
                            "--raan-deg", "40", "--argp-deg", "10",
                            "--nu-deg", "20"])
        self.assertIn("r_eci", out)
        out2 = self.run_cli(["elements", "to-elements",
                             "--r", "7000", "0", "0", "--v", "0", "7.546", "0"])
        self.assertIn("a    =", out2)

    def test_cli_groundtrack_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gt.csv")
            out = self.run_cli(["groundtrack", "--a", "6793", "--e", "0.0005",
                                "--i-deg", "51.6", "--duration", "600",
                                "--step", "300", "--csv", path])
            self.assertIn("wrote", out)
            with open(path) as fh:
                lines = fh.read().strip().splitlines()
            self.assertEqual(lines[0], "utc,lat_deg,lon_deg")
            self.assertEqual(len(lines), 4)  # header + 3 samples

    def test_cli_plot_writes_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_cli(["plot", "--a", "6793", "--e", "0.0005",
                          "--i-deg", "51.6", "--duration", "1200",
                          "--step", "120", "--outdir", tmp])
            for name in ("orbit.png", "groundtrack.png"):
                path = os.path.join(tmp, name)
                self.assertTrue(os.path.exists(path), name)
                self.assertGreater(os.path.getsize(path), 1000)

    def test_module_invocation_help(self):
        proc = subprocess.run([sys.executable, "-m", "kepler_lab", "--help"],
                              cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=60)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("propagate", proc.stdout)
        self.assertIn("hohmann", proc.stdout)


if __name__ == "__main__":
    unittest.main()
