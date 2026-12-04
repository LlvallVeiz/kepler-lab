"""Hohmann transfer between two circular coplanar orbits.

For circular orbits of radii r1 and r2, the Hohmann transfer ellipse
has semi-major axis a_t = (r1 + r2) / 2 and:

    v_circ(r) = sqrt(mu / r)
    v_t1 = sqrt(mu * (2/r1 - 2/(r1+r2)))   transfer speed at r1
    v_t2 = sqrt(mu * (2/r2 - 2/(r1+r2)))   transfer speed at r2
    dv1 = |v_t1 - v_circ(r1)|
    dv2 = |v_circ(r2) - v_t2|
    t   = pi * sqrt(a_t^3 / mu)             half the ellipse period
"""

import math
from dataclasses import dataclass

from .constants import MU_EARTH, R_EARTH


@dataclass
class HohmannResult:
    r1: float               # initial circular radius [km]
    r2: float               # final circular radius [km]
    a_transfer: float       # transfer ellipse semi-major axis [km]
    dv1: float              # first burn magnitude [km/s]
    dv2: float              # second burn magnitude [km/s]
    dv_total: float         # dv1 + dv2 [km/s]
    transfer_time_s: float  # time of flight [s]

    @property
    def transfer_time_h(self) -> float:
        return self.transfer_time_s / 3600.0


def circular_speed(r: float, mu: float = MU_EARTH) -> float:
    """Circular orbit speed sqrt(mu/r) [km/s]."""
    return math.sqrt(mu / r)


def hohmann(r1: float, r2: float, mu: float = MU_EARTH) -> HohmannResult:
    """Hohmann transfer from circular radius r1 to r2 [km]."""
    if r1 <= 0 or r2 <= 0:
        raise ValueError("orbit radii must be positive")
    a_t = (r1 + r2) / 2.0
    v_c1 = circular_speed(r1, mu)
    v_c2 = circular_speed(r2, mu)
    v_t1 = math.sqrt(mu * (2.0 / r1 - 2.0 / (r1 + r2)))
    v_t2 = math.sqrt(mu * (2.0 / r2 - 2.0 / (r1 + r2)))
    dv1 = abs(v_t1 - v_c1)
    dv2 = abs(v_c2 - v_t2)
    t = math.pi * math.sqrt(a_t ** 3 / mu)
    return HohmannResult(r1=r1, r2=r2, a_transfer=a_t, dv1=dv1, dv2=dv2,
                         dv_total=dv1 + dv2, transfer_time_s=t)


def hohmann_altitudes(alt1: float, alt2: float,
                      mu: float = MU_EARTH) -> HohmannResult:
    """Hohmann transfer between circular altitudes alt1, alt2 [km]."""
    return hohmann(R_EARTH + alt1, R_EARTH + alt2, mu)
