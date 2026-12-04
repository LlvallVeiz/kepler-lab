"""Two-body propagation, J2 secular rates, GMST, ground tracks, eclipse.

Two-body propagation advances mean anomaly linearly:

    n = sqrt(mu / a^3),   M(t) = M0 + n * t

and solves Kepler's equation at each step. With J2 secular terms
(first-order averaged oblateness effects; a, e, i stay constant):

    p = a (1 - e^2)
    RAAN_dot  = -1.5  J2 (Re/p)^2 n cos(i)
    omega_dot =  0.75 J2 (Re/p)^2 n (5 cos^2(i) - 1)
    M_dot     =  n + 0.75 J2 (Re/p)^2 sqrt(1-e^2) n (3 cos^2(i) - 1)

(Vallado, Fundamentals of Astrodynamics, secular J2 rates.)

GMST uses the standard low-precision formula

    GMST_deg = 280.46061837 + 360.98564736629 * d   (mod 360)

with d = days since J2000.0 (2000-01-01 12:00 TT, approximated here
by UTC; the TT-UTC offset ~64 s shifts GMST by ~0.27 deg, acceptable
for ground-track visualisation but documented as an approximation).

Eclipse uses the cylindrical shadow model: the satellite is eclipsed
when it is on the anti-sun side of Earth (r . s < 0) and its
perpendicular distance from the Earth-Sun line is less than Re.
The eclipse fraction for a circular orbit uses the beta angle
(angle between the orbit plane and the Sun direction,
sin(beta) = h_hat . s_hat):

    fraction = (1/pi) arccos( sqrt(1 - (Re/r)^2) / cos(beta) )

valid while |beta| < beta* = asin(Re/r) complement condition
cos(beta) > sqrt(1 - (Re/r)^2); otherwise the fraction is 0
(the orbit plane is tilted enough that the satellite never enters
the shadow cylinder).
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from .constants import J2, MU_EARTH, R_EARTH
from .elements import OrbitalElements, elements_to_state, mean_motion
from .kepler import eccentric_to_true, solve_kepler, true_to_mean, wrap_to_2pi

J2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# ----------------------------------------------------------------------
# J2 secular rates
# ----------------------------------------------------------------------

def j2_secular_rates(a: float, e: float, i: float,
                     mu: float = MU_EARTH) -> tuple:
    """J2 secular rates (raan_dot, argp_dot, mean_anomaly_dot) [rad/s].

    a, e, i are constant under the secular (averaged) J2 model.
    """
    n = mean_motion(a, mu)
    p = a * (1.0 - e ** 2)
    factor = J2 * (R_EARTH / p) ** 2 * n
    cos_i = math.cos(i)
    raan_dot = -1.5 * factor * cos_i
    argp_dot = 0.75 * factor * (5.0 * cos_i ** 2 - 1.0)
    m_dot = n + 0.75 * factor * math.sqrt(1.0 - e ** 2) * (3.0 * cos_i ** 2 - 1.0)
    return raan_dot, argp_dot, m_dot


# ----------------------------------------------------------------------
# Propagation
# ----------------------------------------------------------------------

@dataclass
class PropagationResult:
    """Time series produced by :func:`propagate`."""

    times_s: np.ndarray          # seconds since epoch, shape (N,)
    elements: list               # list[OrbitalElements], length N
    r_eci: np.ndarray            # ECI positions [km], shape (N, 3)
    v_eci: np.ndarray            # ECI velocities [km/s], shape (N, 3)


def propagate(el0: OrbitalElements, times_s, use_j2: bool = False,
              mu: float = MU_EARTH) -> PropagationResult:
    """Propagate orbital elements over the given time offsets [s].

    Two-body by default; with use_j2=True the secular J2 rates for
    RAAN, argument of perigee and mean anomaly are applied.
    """
    times = np.asarray(times_s, dtype=float)
    M0 = true_to_mean(el0.nu, el0.e)

    if use_j2:
        raan_dot, argp_dot, m_dot = j2_secular_rates(el0.a, el0.e, el0.i, mu)
    else:
        raan_dot = argp_dot = 0.0
        m_dot = mean_motion(el0.a, mu)

    elements = []
    r_all = np.empty((len(times), 3))
    v_all = np.empty((len(times), 3))
    for k, t in enumerate(times):
        M = M0 + m_dot * t
        E = solve_kepler(M, el0.e)
        nu = eccentric_to_true(E, el0.e)
        el = OrbitalElements(
            a=el0.a, e=el0.e, i=el0.i,
            raan=wrap_to_2pi(el0.raan + raan_dot * t),
            argp=wrap_to_2pi(el0.argp + argp_dot * t),
            nu=nu)
        r, v = elements_to_state(el, mu)
        elements.append(el)
        r_all[k] = r
        v_all[k] = v

    return PropagationResult(times_s=times, elements=elements,
                             r_eci=r_all, v_eci=v_all)


# ----------------------------------------------------------------------
# GMST, ECI -> ECEF, ground track
# ----------------------------------------------------------------------

def _as_utc(dt: datetime) -> datetime:
    """Treat naive datetimes as UTC; convert aware ones to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def gmst_deg(dt: datetime) -> float:
    """Greenwich Mean Sidereal Time [deg] in [0, 360).

    GMST = 280.46061837 + 360.98564736629 * d (mod 360), where d is
    days since J2000.0 (2000-01-01 12:00, TT approximated by UTC).
    """
    d = (_as_utc(dt) - J2000).total_seconds() / 86400.0
    return (280.46061837 + 360.98564736629 * d) % 360.0


def eci_to_ecef(r_eci, gmst_degrees: float) -> np.ndarray:
    """Rotate ECI position(s) to ECEF by GMST about the Z axis.

    Accepts shape (3,) or (N, 3); returns the same shape.
    """
    theta = math.radians(gmst_degrees)
    c, s = math.cos(theta), math.sin(theta)
    # Rotation by -theta about Z (Earth rotates eastward under ECI).
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    r = np.asarray(r_eci, dtype=float)
    if r.ndim == 1:
        return R @ r
    return r @ R.T


def ecef_to_latlon(r_ecef):
    """Geocentric latitude/longitude [deg] from ECEF position(s).

    lat = asin(z / r), lon = atan2(y, x) in [-180, 180).
    Accepts shape (3,) -> (lat, lon) floats, or (N, 3) -> arrays.
    """
    r = np.asarray(r_ecef, dtype=float)
    if r.ndim == 1:
        r_mag = np.linalg.norm(r)
        lat = math.degrees(math.asin(max(-1.0, min(1.0, r[2] / r_mag))))
        lon = math.degrees(math.atan2(r[1], r[0]))
        return lat, lon
    r_mag = np.linalg.norm(r, axis=1)
    lat = np.degrees(np.arcsin(np.clip(r[:, 2] / r_mag, -1.0, 1.0)))
    lon = np.degrees(np.arctan2(r[:, 1], r[:, 0]))
    return lat, lon


def ground_track(el0: OrbitalElements, start: datetime,
                 duration_s: float, step_s: float, use_j2: bool = False):
    """Ground track samples: (times [datetime], lat_deg, lon_deg, r_eci).

    Propagates the orbit and converts each ECI position to ECEF with
    the GMST at that instant.
    """
    times_s = np.arange(0.0, duration_s + 0.5 * step_s, step_s)
    result = propagate(el0, times_s, use_j2=use_j2)
    start = _as_utc(start)
    datetimes = [start + timedelta(seconds=float(t)) for t in times_s]
    lats = np.empty(len(times_s))
    lons = np.empty(len(times_s))
    for k, dt in enumerate(datetimes):
        r_ecef = eci_to_ecef(result.r_eci[k], gmst_deg(dt))
        lats[k], lons[k] = ecef_to_latlon(r_ecef)
    return datetimes, lats, lons, result.r_eci


# ----------------------------------------------------------------------
# Sun direction (low precision) and eclipse
# ----------------------------------------------------------------------

def sun_direction_eci(dt: datetime) -> np.ndarray:
    """Approximate unit vector toward the Sun in ECI (J2000-ish frame).

    Low-precision solar coordinates (Meeus): mean longitude and mean
    anomaly of the Sun, ecliptic longitude corrected by the equation
    of centre, then rotated by the obliquity of the ecliptic.
    Accuracy ~0.01 deg — plenty for eclipse/ground-track work.
    """
    d = (_as_utc(dt) - J2000).total_seconds() / 86400.0
    L = math.radians((280.460 + 0.9856474 * d) % 360.0)   # mean longitude
    g = math.radians((357.528 + 0.9856003 * d) % 360.0)   # mean anomaly
    lam = L + math.radians(1.915) * math.sin(g) + math.radians(0.020) * math.sin(2 * g)
    eps = math.radians(23.439 - 0.0000004 * d)             # obliquity
    sun = np.array([math.cos(lam),
                    math.cos(eps) * math.sin(lam),
                    math.sin(eps) * math.sin(lam)])
    return sun / np.linalg.norm(sun)


def is_eclipsed(r_vec, sun_dir, r_earth: float = R_EARTH) -> bool:
    """Cylindrical-shadow eclipse test.

    Eclipsed iff the satellite is on the anti-sun side (r . s < 0)
    and its perpendicular distance from the Earth-Sun line is < Re.
    """
    r = np.asarray(r_vec, dtype=float)
    s = np.asarray(sun_dir, dtype=float)
    s = s / np.linalg.norm(s)
    proj = float(np.dot(r, s))
    if proj >= 0:
        return False
    perp = r - proj * s
    return float(np.linalg.norm(perp)) < r_earth


def beta_angle_deg(h_vec, sun_dir) -> float:
    """Beta angle [deg]: sin(beta) = h_hat . s_hat (orbit normal vs Sun)."""
    h = np.asarray(h_vec, dtype=float)
    s = np.asarray(sun_dir, dtype=float)
    h_hat = h / np.linalg.norm(h)
    s_hat = s / np.linalg.norm(s)
    return math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(h_hat, s_hat))))))


def eclipse_fraction_circular(r_mag: float, beta_deg: float,
                              r_earth: float = R_EARTH) -> float:
    """Fraction of a circular orbit spent in eclipse (cylindrical shadow).

    fraction = (1/pi) * arccos( sqrt(1 - (Re/r)^2) / cos(beta) )

    Returns 0 when cos(beta) <= sqrt(1 - (Re/r)^2), i.e. the orbit
    plane is tilted far enough from the Sun direction that the
    satellite never enters the shadow cylinder.
    """
    if r_mag <= r_earth:
        raise ValueError("orbit radius must exceed Earth radius")
    ratio = r_earth / r_mag
    threshold = math.sqrt(1.0 - ratio ** 2)
    cos_beta = math.cos(math.radians(beta_deg))
    if cos_beta <= threshold:
        return 0.0
    arg = max(-1.0, min(1.0, threshold / cos_beta))
    return math.acos(arg) / math.pi
