"""Kepler Lab: a from-scratch two-body orbital-mechanics toolkit.

Public API:
    constants   MU_EARTH, R_EARTH, J2, R_GEO
    kepler      solve_kepler, anomaly conversions
    elements    OrbitalElements, elements_to_state, state_to_elements,
                orbital_period, specific_energy, ...
    propagate   propagate, j2_secular_rates, gmst_deg, ground_track,
                is_eclipsed, eclipse_fraction_circular, sun_direction_eci
    transfers   hohmann, hohmann_altitudes, circular_speed
"""

from .constants import J2, MU_EARTH, R_EARTH, R_GEO
from .elements import (OrbitalElements, angular_momentum_magnitude,
                       elements_to_state, mean_motion, orbital_period,
                       specific_energy, state_to_elements)
from .kepler import (eccentric_to_mean, eccentric_to_true, mean_to_true,
                     solve_kepler, true_to_eccentric, true_to_mean)
from .propagate import (PropagationResult, beta_angle_deg, eci_to_ecef,
                        eclipse_fraction_circular, gmst_deg, ground_track,
                        is_eclipsed, j2_secular_rates, propagate,
                        sun_direction_eci)
from .transfers import HohmannResult, circular_speed, hohmann, hohmann_altitudes

__version__ = "1.0.0"

__all__ = [
    "MU_EARTH", "R_EARTH", "J2", "R_GEO",
    "OrbitalElements", "elements_to_state", "state_to_elements",
    "mean_motion", "orbital_period", "specific_energy",
    "angular_momentum_magnitude",
    "solve_kepler", "eccentric_to_true", "true_to_eccentric",
    "eccentric_to_mean", "true_to_mean", "mean_to_true",
    "propagate", "PropagationResult", "j2_secular_rates",
    "gmst_deg", "eci_to_ecef", "ground_track",
    "sun_direction_eci", "is_eclipsed", "beta_angle_deg",
    "eclipse_fraction_circular",
    "hohmann", "hohmann_altitudes", "HohmannResult", "circular_speed",
]
