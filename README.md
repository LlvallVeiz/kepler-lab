# Kepler Lab

A from-scratch two-body orbital-mechanics toolkit in Python: Kepler's
equation solver, orbital-elements ↔ ECI state-vector conversion,
two-body and J2-secular propagation, ground tracks, eclipse analysis,
and Hohmann transfers — with a CLI and matplotlib plots.

No orbital-mechanics library is used; every formula is implemented
directly from the classical astrodynamics references (Vallado,
*Fundamentals of Astrodynamics and Applications*). Only `numpy` and
`matplotlib` are required.

## Features

- **Kepler solver** — Newton–Raphson for elliptic orbits (`0 ≤ e < 1`),
  initial guess `E = M + e·sin(M)` (or `π` for `e ≥ 0.8`), tolerance
  `1e-12`, explicit errors for invalid eccentricity / non-convergence.
- **Anomaly conversions** — mean ↔ eccentric ↔ true anomaly via
  quadrant-safe `atan2` half-angle formulas.
- **Elements ↔ state** — classical elements `(a, e, i, Ω, ω, ν)` to ECI
  `(r, v)` through the perifocal frame, and back via angular-momentum,
  node and eccentricity vectors. Circular/equatorial degeneracies use
  documented conventions (argument of latitude / longitude of perigee /
  true longitude).
- **Propagation** — two-body (linear mean-anomaly advance) plus optional
  first-order **J2 secular rates** for Ω, ω and M.
- **Earth rotation & ground tracks** — GMST from UTC, ECI→ECEF rotation,
  geocentric latitude/longitude samples and CSV export.
- **Eclipse** — cylindrical-shadow test, beta angle, eclipse fraction for
  circular orbits, and a low-precision Sun-direction model.
- **Hohmann transfers** — Δv₁, Δv₂, total Δv, transfer-ellipse
  semi-major axis and time of flight between circular coplanar orbits.
- **Plots** — ECI orbit projections (X–Y and X–Z with Earth circle) and
  longitude/latitude ground-track plots (Agg backend, PNG output).
- **CLI** — `propagate`, `elements`, `hohmann`, `groundtrack`, `plot`.

## Constants

| Constant | Value | Meaning |
|---|---|---|
| `MU_EARTH` | 398600.4418 km³/s² | Earth gravitational parameter (WGS-84 / Vallado) |
| `R_EARTH` | 6378.137 km | Earth equatorial radius (WGS-84) |
| `J2` | 1.08263e-3 | Second zonal harmonic (oblateness) |
| `R_GEO` | 42164 km | Geostationary orbit radius |

## Formulas

**Kepler's equation:** `M = E − e·sin(E)`, solved by Newton–Raphson
`E ← E − (E − e·sinE − M)/(1 − e·cosE)`.

**Elements → state:** with `p = a(1−e²)` and `r = p/(1 + e·cosν)`,

```
r_pf = r [cosν, sinν, 0]
v_pf = √(μ/p) [−sinν, e + cosν, 0]
r_eci = Q r_pf,  v_eci = Q v_pf,   Q = Rz(Ω) Rx(i) Rz(ω)
```

**Period / energy / angular momentum:** `T = 2π√(a³/μ)`,
`ε = −μ/(2a)`, `h = √(μp)`.

**J2 secular rates** (`a, e, i` constant):

```
Ω̇ = −1.5 ·J2 (Re/p)² n cos(i)
ω̇ =  0.75·J2 (Re/p)² n (5cos²(i) − 1)
Ṁ =  n + 0.75·J2 (Re/p)² √(1−e²) n (3cos²(i) − 1)
```

**GMST:** `GMST = 280.46061837 + 360.98564736629·d (mod 360)` degrees,
`d` = days since J2000.0 (2000-01-01 12:00; TT approximated by UTC — a
documented ~0.27°-level approximation, fine for ground tracks).

**Eclipse (cylindrical shadow):** eclipsed iff `r·s < 0` and the
perpendicular distance from the Earth–Sun line is `< Re`. For a circular
orbit with beta angle `sinβ = ĥ·ŝ`, the eclipse fraction is
`(1/π)·arccos(√(1−(Re/r)²)/cosβ)`, or 0 when
`cosβ ≤ √(1−(Re/r)²)` (satellite never enters the shadow).

**Hohmann transfer:** `a_t = (r1+r2)/2`,
`v_t1 = √(μ(2/r1 − 2/(r1+r2)))`, `v_t2 = √(μ(2/r2 − 2/(r1+r2)))`,
`Δv1 = |v_t1 − √(μ/r1)|`, `Δv2 = |√(μ/r2) − v_t2|`,
`t = π√(a_t³/μ)`.

## Install & run

```bash
pip install -r requirements.txt
python -m kepler_lab --help
```

### Examples (verified output)

Hohmann transfer, 300 km LEO → GEO:

```bash
$ python -m kepler_lab hohmann --alt1 300 --alt2 35785.863
r1 = 6678.1 km (alt 300.0 km)
r2 = 42164.0 km (alt 35785.9 km)
a_transfer = 24421.1 km
dv1 = 2.4257 km/s
dv2 = 1.4668 km/s
dv_total = 3.8926 km/s
transfer_time = 18990 s (5.28 h)
```

ISS-like orbit (`a = 6793 km, e = 0.0005, i = 51.6°`): period
**5571.9 s (92.87 min)**, J2 nodal regression **−4.96°/day**,
perigee precession **+3.71°/day**.

```bash
$ python -m kepler_lab propagate --a 6793 --e 0.0005 --i-deg 51.6 \
    --raan-deg 40 --argp-deg 10 --nu-deg 20 --duration 900 --step 300
period = 5571.9 s (92.87 min), J2 = off
     t[s]       x[km]       y[km]       z[km]    |r|[km]   nu[deg]
        0      3149.0      5395.1      2660.6     6789.8     20.00
      300      1326.7      5293.7      4040.5     6790.4     39.40
      600      -646.2      4591.6      4961.9     6791.2     58.80
      900     -2545.8      3368.6      5320.4     6792.3     78.19
```

Elements → state for the same orbit:

```bash
$ python -m kepler_lab elements to-state --a 6793 --e 0.0005 --i-deg 51.6 \
    --raan-deg 40 --argp-deg 10 --nu-deg 20
r_eci [km]   = 3148.983326 5395.071563 2660.564106
v_eci [km/s] = -5.584719 0.696024 5.201898
|r| = 6789.808 km, |v| = 7.663764 km/s, period = 5571.9 s
```

Ground track + plots:

```bash
python -m kepler_lab groundtrack --a 6793 --e 0.0005 --i-deg 51.6 \
    --start 2026-12-04T00:00:00Z --duration 11143 --step 300 --csv track.csv
python -m kepler_lab plot --a 6793 --e 0.0005 --i-deg 51.6 \
    --raan-deg 40 --argp-deg 10 --nu-deg 20 \
    --start 2026-12-04T00:00:00Z --duration 11143 --step 60 --outdir /tmp
# writes orbit.png and groundtrack.png
```

### Library use

```python
import math
from kepler_lab import (OrbitalElements, elements_to_state, propagate,
                        hohmann_altitudes, j2_secular_rates)

iss = OrbitalElements(a=6793.0, e=0.0005, i=math.radians(51.6),
                      raan=math.radians(40.0), argp=math.radians(10.0),
                      nu=math.radians(20.0))
print(iss.period)                       # 5571.9 s
r, v = elements_to_state(iss)
result = propagate(iss, [0, 3600, 7200], use_j2=True)
print(hohmann_altitudes(300.0, 35785.863).dv_total)   # 3.8926 km/s
```

### Reference numbers

| Case | Result |
|---|---|
| ISS-like period (a = 6793 km) | 5571.9 s ≈ 92.87 min |
| ISS J2 nodal regression | −4.96 °/day |
| Sun-synchronous check (a = 6878 km, i = 97.4°) | Ω̇ = +0.9855 °/day (≈ Earth's mean motion 0.9856 °/day) |
| LEO 300 km → GEO Hohmann | Δv = 3.89 km/s, 5.28 h |
| Eclipse fraction, r = 6778 km, β = 0 | 0.390 (≈ 35 min per 92 min orbit) |
| Eclipse fraction, GEO, β = 0 | 0.048 (≈ 70 min max eclipse) |
| GMST at J2000.0 | 280.4606° |
| Kepler solve, M = 1 rad, e = 0.5 | E = 1.498701 rad |

## Project structure

```
kepler_lab/
  constants.py   MU_EARTH, R_EARTH, J2, R_GEO
  kepler.py      Kepler solver + anomaly conversions
  elements.py    OrbitalElements, elements <-> state, period/energy/h
  propagate.py   two-body + J2 propagation, GMST, ground track, eclipse, Sun
  transfers.py   Hohmann transfers
  plotting.py    orbit + ground-track PNG plots (Agg)
  cli.py         argparse CLI (propagate/elements/hohmann/groundtrack/plot)
tests/           unittest suite (49 tests)
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers: Kepler-solver residuals (including `e = 0.9` and
`e = 0.99`), anomaly round-trips, elements↔state round-trips (including
circular-equatorial degeneracy), energy/angular-momentum conservation
over a full period, ISS and GEO periods, J2 sign/magnitude and the
sun-synchronous inclination, GMST at J2000.0, ground-track latitude
bounds, cylindrical-shadow eclipse cases and fractions, Hohmann
LEO→GEO Δv and the `r1 = r2 ⇒ Δv = 0` case, and CLI smoke tests for
every subcommand.

## Assumptions & limits

- Two-body gravity plus first-order secular J2 only — no drag, third-body,
  solar-radiation pressure, or short-periodic J2 terms.
- Elliptic orbits only (`0 ≤ e < 1`); parabolic/hyperbolic states raise
  `ValueError`.
- Spherical-Earth geocentric latitude for ground tracks; GMST uses the
  UTC≈TT approximation noted above; Sun direction is a ~0.01°-accuracy
  low-precision model.
- Eclipse uses the cylindrical shadow (no penumbra/umbra cone geometry).

## References

- Vallado, D. A., *Fundamentals of Astrodynamics and Applications*,
  4th ed. — elements/state conversion, J2 secular rates, GMST formula.
- Meeus, J., *Astronomical Algorithms* — low-precision solar coordinates.
- WGS-84 — `mu`, equatorial radius and `J2` values.
