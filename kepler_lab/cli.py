"""Command-line interface for kepler_lab.

Usage:
    python -m kepler_lab propagate --a 6793 --e 0.0005 --i-deg 51.6 \
        --duration 5550 --step 300 [--j2] [--json]
    python -m kepler_lab elements to-state --a 6793 --e 0.01 \
        --i-deg 51.6 --raan-deg 40 --argp-deg 10 --nu-deg 20
    python -m kepler_lab elements to-elements --r 7000 0 0 --v 0 7.5 1.0
    python -m kepler_lab hohmann --alt1 300 --alt2 35786
    python -m kepler_lab groundtrack --a 6793 --e 0.0005 --i-deg 51.6 \
        --start 2026-12-04T00:00:00Z --duration 11100 --step 300 [--csv out.csv]
    python -m kepler_lab plot --a 6793 --e 0.0005 --i-deg 51.6 \
        --start 2026-12-04T00:00:00Z --duration 11100 --step 60 --outdir /tmp

Angles on the CLI are in degrees; internally everything is radians.
"""

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np

from .constants import R_EARTH
from .elements import OrbitalElements, elements_to_state, state_to_elements
from .propagate import ground_track, propagate
from .transfers import hohmann, hohmann_altitudes


def _add_elements_args(parser):
    parser.add_argument("--a", type=float, required=True,
                        help="semi-major axis [km]")
    parser.add_argument("--e", type=float, default=0.0,
                        help="eccentricity [-] (default 0)")
    parser.add_argument("--i-deg", type=float, default=0.0,
                        help="inclination [deg] (default 0)")
    parser.add_argument("--raan-deg", type=float, default=0.0,
                        help="RAAN [deg] (default 0)")
    parser.add_argument("--argp-deg", type=float, default=0.0,
                        help="argument of perigee [deg] (default 0)")
    parser.add_argument("--nu-deg", type=float, default=0.0,
                        help="true anomaly [deg] (default 0)")


def _elements_from_args(args) -> OrbitalElements:
    return OrbitalElements(
        a=args.a, e=args.e,
        i=math.radians(args.i_deg), raan=math.radians(args.raan_deg),
        argp=math.radians(args.argp_deg), nu=math.radians(args.nu_deg))


def _parse_datetime(text: str) -> datetime:
    """Parse an ISO-8601 datetime; trailing Z means UTC."""
    cleaned = text.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


# ----------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------

def cmd_propagate(args) -> int:
    el = _elements_from_args(args)
    times = np.arange(0.0, args.duration + 0.5 * args.step, args.step)
    result = propagate(el, times, use_j2=args.j2)
    if args.json:
        rows = []
        for k, t in enumerate(result.times_s):
            e = result.elements[k]
            rows.append({
                "t_s": float(t),
                "r_km": [float(x) for x in result.r_eci[k]],
                "v_km_s": [float(x) for x in result.v_eci[k]],
                "nu_deg": math.degrees(e.nu),
                "raan_deg": math.degrees(e.raan),
                "argp_deg": math.degrees(e.argp),
            })
        print(json.dumps({"period_s": el.period, "j2": args.j2,
                          "samples": rows}, indent=2))
    else:
        print(f"period = {el.period:.1f} s ({el.period / 60:.2f} min), "
              f"J2 = {'on' if args.j2 else 'off'}")
        print(f"{'t[s]':>9} {'x[km]':>11} {'y[km]':>11} {'z[km]':>11} "
              f"{'|r|[km]':>10} {'nu[deg]':>9}")
        for k, t in enumerate(result.times_s):
            r = result.r_eci[k]
            print(f"{t:9.0f} {r[0]:11.1f} {r[1]:11.1f} {r[2]:11.1f} "
                  f"{np.linalg.norm(r):10.1f} "
                  f"{math.degrees(result.elements[k].nu):9.2f}")
    return 0


def cmd_elements_to_state(args) -> int:
    el = _elements_from_args(args)
    r, v = elements_to_state(el)
    print("r_eci [km]   = " + " ".join(f"{x:.6f}" for x in r))
    print("v_eci [km/s] = " + " ".join(f"{x:.6f}" for x in v))
    print(f"|r| = {np.linalg.norm(r):.3f} km, |v| = {np.linalg.norm(v):.6f} km/s, "
          f"period = {el.period:.1f} s")
    return 0


def cmd_elements_to_elements(args) -> int:
    el = state_to_elements(np.array(args.r), np.array(args.v))
    d = el.as_degrees()
    print(f"a    = {d['a_km']:.6f} km")
    print(f"e    = {d['e']:.8f}")
    print(f"i    = {d['i_deg']:.6f} deg")
    print(f"RAAN = {d['raan_deg']:.6f} deg")
    print(f"argp = {d['argp_deg']:.6f} deg")
    print(f"nu   = {d['nu_deg']:.6f} deg")
    print(f"period = {el.period:.1f} s")
    return 0


def cmd_hohmann(args) -> int:
    if args.r1 is not None and args.r2 is not None:
        res = hohmann(args.r1, args.r2)
    else:
        alt2 = args.alt2 if args.alt2 is not None else (42164.0 - R_EARTH)
        res = hohmann_altitudes(args.alt1, alt2)
    print(f"r1 = {res.r1:.1f} km (alt {res.r1 - R_EARTH:.1f} km)")
    print(f"r2 = {res.r2:.1f} km (alt {res.r2 - R_EARTH:.1f} km)")
    print(f"a_transfer = {res.a_transfer:.1f} km")
    print(f"dv1 = {res.dv1:.4f} km/s")
    print(f"dv2 = {res.dv2:.4f} km/s")
    print(f"dv_total = {res.dv_total:.4f} km/s")
    print(f"transfer_time = {res.transfer_time_s:.0f} s "
          f"({res.transfer_time_h:.2f} h)")
    return 0


def cmd_groundtrack(args) -> int:
    el = _elements_from_args(args)
    start = _parse_datetime(args.start)
    dts, lats, lons, _ = ground_track(el, start, args.duration, args.step,
                                      use_j2=args.j2)
    rows = [(dt.isoformat(), float(lat), float(lon))
            for dt, lat, lon in zip(dts, lats, lons)]
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["utc", "lat_deg", "lon_deg"])
            writer.writerows(rows)
        print(f"wrote {len(rows)} samples to {args.csv}")
    else:
        print(f"{'UTC':>26} {'lat[deg]':>10} {'lon[deg]':>10}")
        for iso, lat, lon in rows:
            print(f"{iso:>26} {lat:10.3f} {lon:10.3f}")
    return 0


def cmd_plot(args) -> int:
    from .plotting import plot_groundtrack, plot_orbit

    el = _elements_from_args(args)
    start = _parse_datetime(args.start)
    dts, lats, lons, r_eci = ground_track(el, start, args.duration, args.step,
                                          use_j2=args.j2)
    os.makedirs(args.outdir, exist_ok=True)
    orbit_path = os.path.join(args.outdir, "orbit.png")
    gt_path = os.path.join(args.outdir, "groundtrack.png")
    plot_orbit(r_eci, orbit_path,
               title=f"Orbit a={el.a:.0f} km e={el.e:g} i={math.degrees(el.i):.1f} deg")
    plot_groundtrack(lons, lats, gt_path,
                     title=f"Ground track from {dts[0].isoformat()}")
    print(f"wrote {orbit_path}")
    print(f"wrote {gt_path}")
    return 0


# ----------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kepler_lab",
        description="Kepler Lab: two-body orbital mechanics toolkit "
                    "(Kepler solver, elements/state, J2, ground tracks, "
                    "eclipse, Hohmann transfers).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("propagate", help="propagate an orbit over time")
    _add_elements_args(p)
    p.add_argument("--duration", type=float, default=5400.0,
                   help="propagation duration [s] (default 5400)")
    p.add_argument("--step", type=float, default=300.0,
                   help="output step [s] (default 300)")
    p.add_argument("--j2", action="store_true",
                   help="include J2 secular rates")
    p.add_argument("--json", action="store_true", help="output JSON")
    p.set_defaults(func=cmd_propagate)

    p = sub.add_parser("elements", help="convert elements <-> state vector")
    esub = p.add_subparsers(dest="mode", required=True)
    q = esub.add_parser("to-state", help="orbital elements -> ECI state")
    _add_elements_args(q)
    q.set_defaults(func=cmd_elements_to_state)
    q = esub.add_parser("to-elements", help="ECI state -> orbital elements")
    q.add_argument("--r", type=float, nargs=3, required=True,
                   metavar=("X", "Y", "Z"), help="ECI position [km]")
    q.add_argument("--v", type=float, nargs=3, required=True,
                   metavar=("VX", "VY", "VZ"), help="ECI velocity [km/s]")
    q.set_defaults(func=cmd_elements_to_elements)

    p = sub.add_parser("hohmann", help="Hohmann transfer between circular orbits")
    p.add_argument("--r1", type=float, default=None,
                   help="initial orbit radius [km] (use with --r2)")
    p.add_argument("--r2", type=float, default=None,
                   help="final orbit radius [km] (use with --r1)")
    p.add_argument("--alt1", type=float, default=300.0,
                   help="initial altitude [km] (default 300)")
    p.add_argument("--alt2", type=float, default=None,
                   help="final altitude [km] (default: GEO, 35785.863)")
    p.set_defaults(func=cmd_hohmann)

    p = sub.add_parser("groundtrack", help="lat/lon ground track samples")
    _add_elements_args(p)
    p.add_argument("--start", default="2026-12-04T00:00:00Z",
                   help="start datetime ISO-8601 UTC")
    p.add_argument("--duration", type=float, default=11100.0,
                   help="duration [s] (default 11100, ~2 orbits)")
    p.add_argument("--step", type=float, default=300.0,
                   help="sample step [s] (default 300)")
    p.add_argument("--j2", action="store_true", help="include J2 secular rates")
    p.add_argument("--csv", default=None, help="write CSV to this path")
    p.set_defaults(func=cmd_groundtrack)

    p = sub.add_parser("plot", help="write orbit.png and groundtrack.png")
    _add_elements_args(p)
    p.add_argument("--start", default="2026-12-04T00:00:00Z",
                   help="start datetime ISO-8601 UTC")
    p.add_argument("--duration", type=float, default=11100.0,
                   help="duration [s] (default 11100)")
    p.add_argument("--step", type=float, default=60.0,
                   help="sample step [s] (default 60)")
    p.add_argument("--j2", action="store_true", help="include J2 secular rates")
    p.add_argument("--outdir", default=".", help="output directory (default .)")
    p.set_defaults(func=cmd_plot)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
