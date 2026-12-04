"""Kepler's equation solver and anomaly conversions.

Kepler's equation (elliptic orbits, 0 <= e < 1):

    M = E - e * sin(E)

where M is mean anomaly, E eccentric anomaly, e eccentricity.
Solved for E given M with Newton-Raphson:

    E_{k+1} = E_k - (E_k - e*sin(E_k) - M) / (1 - e*cos(E_k))

Anomaly conversions use the half-angle relations:

    tan(nu/2) = sqrt((1+e)/(1-e)) * tan(E/2)

implemented with atan2 for quadrant safety.
"""

import math

TWO_PI = 2.0 * math.pi


def wrap_to_2pi(angle: float) -> float:
    """Wrap an angle [rad] into [0, 2*pi)."""
    return angle % TWO_PI


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle [rad] into [-pi, pi)."""
    return (angle + math.pi) % TWO_PI - math.pi


def solve_kepler(mean_anomaly: float, eccentricity: float,
                 tol: float = 1e-12, max_iter: int = 100) -> float:
    """Solve Kepler's equation M = E - e*sin(E) for E.

    Parameters
    ----------
    mean_anomaly : float
        Mean anomaly M [rad]. Any real value; wrapped to [0, 2*pi).
    eccentricity : float
        Eccentricity e, must satisfy 0 <= e < 1 (elliptic orbits).
    tol : float
        Convergence tolerance on |E - e*sin(E) - M| [rad].
    max_iter : int
        Maximum Newton-Raphson iterations.

    Returns
    -------
    float
        Eccentric anomaly E [rad] in [0, 2*pi).

    Raises
    ------
    ValueError
        If e is outside [0, 1).
    RuntimeError
        If Newton-Raphson fails to converge within max_iter steps.
    """
    e = eccentricity
    if not (0.0 <= e < 1.0):
        raise ValueError(f"eccentricity must satisfy 0 <= e < 1, got {e}")
    if e == 0.0:
        return wrap_to_2pi(mean_anomaly)

    M = wrap_to_2pi(mean_anomaly)

    # Initial guess: E = M + e*sin(M) works well for low/moderate e;
    # for high eccentricity start at pi (Vallado's recommendation),
    # which keeps the Newton step well behaved near perigee.
    if e < 0.8:
        E = M + e * math.sin(M)
    else:
        E = math.pi

    for _ in range(max_iter):
        f = E - e * math.sin(E) - M
        if abs(f) < tol:
            return wrap_to_2pi(E)
        fp = 1.0 - e * math.cos(E)
        E = E - f / fp

    # Final check after the last update.
    if abs(E - e * math.sin(E) - M) < tol:
        return wrap_to_2pi(E)
    raise RuntimeError(
        f"Kepler solver did not converge: M={M}, e={e}, tol={tol}")


def eccentric_to_true(ecc_anomaly: float, eccentricity: float) -> float:
    """Convert eccentric anomaly E to true anomaly nu [rad], in [0, 2*pi)."""
    e = eccentricity
    if not (0.0 <= e < 1.0):
        raise ValueError(f"eccentricity must satisfy 0 <= e < 1, got {e}")
    E = ecc_anomaly
    nu = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(E / 2.0),
                          math.sqrt(1.0 - e) * math.cos(E / 2.0))
    return wrap_to_2pi(nu)


def true_to_eccentric(true_anomaly: float, eccentricity: float) -> float:
    """Convert true anomaly nu to eccentric anomaly E [rad], in [0, 2*pi)."""
    e = eccentricity
    if not (0.0 <= e < 1.0):
        raise ValueError(f"eccentricity must satisfy 0 <= e < 1, got {e}")
    nu = true_anomaly
    E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu / 2.0),
                         math.sqrt(1.0 + e) * math.cos(nu / 2.0))
    return wrap_to_2pi(E)


def eccentric_to_mean(ecc_anomaly: float, eccentricity: float) -> float:
    """Mean anomaly M = E - e*sin(E) [rad], wrapped to [0, 2*pi)."""
    return wrap_to_2pi(ecc_anomaly - eccentricity * math.sin(ecc_anomaly))


def true_to_mean(true_anomaly: float, eccentricity: float) -> float:
    """Convert true anomaly nu to mean anomaly M [rad], in [0, 2*pi)."""
    E = true_to_eccentric(true_anomaly, eccentricity)
    return eccentric_to_mean(E, eccentricity)


def mean_to_true(mean_anomaly: float, eccentricity: float) -> float:
    """Convert mean anomaly M to true anomaly nu [rad], in [0, 2*pi)."""
    E = solve_kepler(mean_anomaly, eccentricity)
    return eccentric_to_true(E, eccentricity)
