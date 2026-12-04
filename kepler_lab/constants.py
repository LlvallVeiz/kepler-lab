"""Physical constants for Earth orbital mechanics.

Sources: Vallado, *Fundamentals of Astrodynamics and Applications*
(4th ed.); WGS-84 ellipsoid parameters. Values are the standard
ones used throughout this package.

Units: kilometres, seconds, radians unless stated otherwise.
"""

# Earth gravitational parameter mu = G*M_earth [km^3/s^2] (WGS-84 / Vallado)
MU_EARTH = 398600.4418

# Earth equatorial radius [km] (WGS-84 semi-major axis)
R_EARTH = 6378.137

# Second zonal harmonic (oblateness) coefficient [-] (WGS-84)
J2 = 1.08263e-3

# Geostationary orbit radius from Earth's centre [km]
R_GEO = 42164.0

# Sidereal rotation rate of Earth [rad/s] (for reference)
OMEGA_EARTH = 7.2921150e-5

# J2000.0 epoch components are defined in propagate.py where the
# datetime handling lives.
