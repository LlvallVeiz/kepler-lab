"""Conversion between classical orbital elements and ECI state vectors.

Classical (Keplerian) elements used here:
    a     semi-major axis [km]
    e     eccentricity [-]
    i     inclination [rad]
    raan  right ascension of ascending node, Omega [rad]
    argp  argument of perigee, omega [rad]
    nu    true anomaly [rad]

Elements -> state (Vallado, Fundamentals of Astrodynamics):
    p = a(1 - e^2)                       semi-latus rectum
    r = p / (1 + e cos nu)               radius
    r_pf = r [cos nu, sin nu, 0]         perifocal position
    v_pf = sqrt(mu/p) [-sin nu, e + cos nu, 0]
    r_eci = Q r_pf,  v_eci = Q v_pf
    Q = Rz(Omega) Rx(i) Rz(omega)       (active rotations; equivalent
                                          to Vallado's R3(-Omega)R1(-i)R3(-omega)
                                          in passive-matrix notation)

State -> elements:
    h = r x v                            specific angular momentum
    n = k x h = [-h_y, h_x, 0]           node vector (toward ascending node)
    e_vec = (v x h)/mu - r/|r|           eccentricity vector (toward perigee)
    energy = v^2/2 - mu/r,  a = -mu/(2 energy)

Degenerate-case conventions (documented, deterministic):
    * Circular orbit (e < 1e-8): argp = 0 and nu is replaced by the
      argument of latitude u measured from the ascending node.
    * Equatorial orbit (i < 1e-8 rad): raan = 0 and argp is the
      longitude of perigee measured from the ECI x-axis.
    * Circular + equatorial: raan = argp = 0, nu is true longitude
      measured from the ECI x-axis.
"""

import math
from dataclasses import dataclass

import numpy as np

from .constants import MU_EARTH
from .kepler import wrap_to_2pi

_EPS = 1e-8


@dataclass
class OrbitalElements:
    """Classical orbital elements (angles in radians, a in km)."""

    a: float
    e: float
    i: float
    raan: float
    argp: float
    nu: float

    def __post_init__(self):
        if self.a <= 0:
            raise ValueError(f"semi-major axis must be > 0, got {self.a}")
        if not (0.0 <= self.e < 1.0):
            raise ValueError(f"eccentricity must satisfy 0 <= e < 1, got {self.e}")

    @property
    def p(self) -> float:
        """Semi-latus rectum p = a(1 - e^2) [km]."""
        return self.a * (1.0 - self.e ** 2)

    @property
    def period(self) -> float:
        """Orbital period [s]."""
        return orbital_period(self.a)

    @property
    def mean_motion(self) -> float:
        """Mean motion n = sqrt(mu/a^3) [rad/s]."""
        return mean_motion(self.a)

    def as_degrees(self) -> dict:
        """Elements as a dict with angles converted to degrees."""
        return {
            "a_km": self.a,
            "e": self.e,
            "i_deg": math.degrees(self.i),
            "raan_deg": math.degrees(wrap_to_2pi(self.raan)),
            "argp_deg": math.degrees(wrap_to_2pi(self.argp)),
            "nu_deg": math.degrees(wrap_to_2pi(self.nu)),
        }


def mean_motion(a: float, mu: float = MU_EARTH) -> float:
    """Mean motion n = sqrt(mu / a^3) [rad/s]."""
    return math.sqrt(mu / a ** 3)


def orbital_period(a: float, mu: float = MU_EARTH) -> float:
    """Orbital period T = 2*pi*sqrt(a^3/mu) [s]."""
    return 2.0 * math.pi * math.sqrt(a ** 3 / mu)


def specific_energy(a: float, mu: float = MU_EARTH) -> float:
    """Specific orbital energy eps = -mu/(2a) [km^2/s^2]."""
    return -mu / (2.0 * a)


def angular_momentum_magnitude(a: float, e: float,
                               mu: float = MU_EARTH) -> float:
    """Specific angular momentum magnitude h = sqrt(mu * p) [km^2/s]."""
    return math.sqrt(mu * a * (1.0 - e ** 2))


def _rz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def perifocal_to_eci_matrix(raan: float, i: float, argp: float) -> np.ndarray:
    """Rotation Q = Rz(raan) Rx(i) Rz(argp), perifocal -> ECI."""
    return _rz(raan) @ _rx(i) @ _rz(argp)


def elements_to_state(el: OrbitalElements, mu: float = MU_EARTH):
    """Convert orbital elements to ECI state vectors.

    Returns (r_vec [km], v_vec [km/s]) as numpy arrays of shape (3,).
    """
    p = el.p
    cos_nu, sin_nu = math.cos(el.nu), math.sin(el.nu)
    r_mag = p / (1.0 + el.e * cos_nu)

    r_pf = r_mag * np.array([cos_nu, sin_nu, 0.0])
    v_pf = math.sqrt(mu / p) * np.array([-sin_nu, el.e + cos_nu, 0.0])

    Q = perifocal_to_eci_matrix(el.raan, el.i, el.argp)
    return Q @ r_pf, Q @ v_pf


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    """Angle [rad] in [0, pi] between two vectors."""
    cosang = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return math.acos(max(-1.0, min(1.0, cosang)))


def state_to_elements(r_vec, v_vec, mu: float = MU_EARTH) -> OrbitalElements:
    """Convert ECI state vectors to classical orbital elements.

    Parameters: r_vec [km], v_vec [km/s] (array-like, shape (3,)).
    Raises ValueError for parabolic/hyperbolic states (energy >= 0).
    """
    r = np.asarray(r_vec, dtype=float)
    v = np.asarray(v_vec, dtype=float)
    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)
    if r_mag == 0:
        raise ValueError("position vector must be non-zero")

    h_vec = np.cross(r, v)
    h_mag = np.linalg.norm(h_vec)
    if h_mag == 0:
        raise ValueError("degenerate state: r and v are parallel")

    # Node vector n = k x h points toward the ascending node.
    n_vec = np.array([-h_vec[1], h_vec[0], 0.0])
    n_mag = np.linalg.norm(n_vec)

    e_vec = np.cross(v, h_vec) / mu - r / r_mag
    e = float(np.linalg.norm(e_vec))

    energy = v_mag ** 2 / 2.0 - mu / r_mag
    if energy >= 0:
        raise ValueError("state is parabolic/hyperbolic (energy >= 0)")
    a = -mu / (2.0 * energy)

    i = math.acos(max(-1.0, min(1.0, h_vec[2] / h_mag)))

    equatorial = i < _EPS or n_mag < _EPS
    circular = e < _EPS

    # Right ascension of ascending node.
    if equatorial:
        raan = 0.0
    else:
        raan = _angle_between(np.array([1.0, 0.0, 0.0]), n_vec)
        if n_vec[1] < 0:
            raan = 2.0 * math.pi - raan

    # Argument of perigee.
    if circular:
        argp = 0.0
    elif equatorial:
        # Longitude of perigee from the ECI x-axis.
        argp = _angle_between(np.array([1.0, 0.0, 0.0]), e_vec)
        if e_vec[1] < 0:
            argp = 2.0 * math.pi - argp
    else:
        argp = _angle_between(n_vec, e_vec)
        if e_vec[2] < 0:
            argp = 2.0 * math.pi - argp

    # True anomaly (or its degenerate replacements, see module docstring).
    if circular and equatorial:
        nu = _angle_between(np.array([1.0, 0.0, 0.0]), r)
        if r[1] < 0:
            nu = 2.0 * math.pi - nu
    elif circular:
        nu = _angle_between(n_vec, r)  # argument of latitude
        if r[2] < 0:
            nu = 2.0 * math.pi - nu
    else:
        nu = _angle_between(e_vec, r)
        if float(np.dot(r, v)) < 0:
            nu = 2.0 * math.pi - nu

    return OrbitalElements(a=float(a), e=e, i=float(i),
                           raan=float(raan), argp=float(argp), nu=float(nu))
