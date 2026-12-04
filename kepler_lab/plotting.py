"""Matplotlib plots: orbit projections and ground track (Agg backend)."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .constants import R_EARTH  # noqa: E402


def _earth_circle(ax):
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(R_EARTH * np.cos(theta), R_EARTH * np.sin(theta),
            color="tab:blue", lw=1.2, label="Earth")
    ax.fill(R_EARTH * np.cos(theta), R_EARTH * np.sin(theta),
            color="tab:blue", alpha=0.15)


def plot_orbit(r_eci, outpath: str, title: str = "Orbit (ECI)") -> str:
    """Save X-Y and X-Z projections of an ECI trajectory [km] to PNG."""
    r = np.asarray(r_eci, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (ix, iy, xl, yl) in zip(
            axes, [(0, 1, "X [km]", "Y [km]"), (0, 2, "X [km]", "Z [km]")]):
        _earth_circle(ax)
        ax.plot(r[:, ix], r[:, iy], color="tab:orange", lw=1.2, label="orbit")
        ax.plot(r[0, ix], r[0, iy], "o", color="tab:red", ms=4, label="start")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath


def plot_groundtrack(lon_deg, lat_deg, outpath: str,
                     title: str = "Ground track") -> str:
    """Save a longitude/latitude ground-track plot to PNG.

    Longitude wraps at +/-180 deg; the line is broken at wraps so the
    plot does not draw spurious horizontal streaks.
    """
    lon = np.asarray(lon_deg, dtype=float).copy()
    lat = np.asarray(lat_deg, dtype=float)
    # Break the polyline where longitude jumps across the antimeridian.
    jumps = np.abs(np.diff(lon)) > 180.0
    lon_plot = lon.copy()
    lon_plot[1:][jumps] = np.nan

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(lon_plot, lat, color="tab:orange", lw=1.0)
    ax.plot(lon[0], lat[0], "o", color="tab:red", ms=4, label="start")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 30))
    ax.set_yticks(range(-90, 91, 15))
    ax.set_xlabel("Longitude [deg]")
    ax.set_ylabel("Latitude [deg]")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath


def max_latitude_deg(lat_deg) -> float:
    """Largest |latitude| [deg] in a ground track (sanity helper)."""
    return float(np.max(np.abs(np.asarray(lat_deg, dtype=float))))


# Keep math import used for potential future helpers / lint cleanliness.
_ = math.pi
