"""Parallel disks: a shear rate that grows with the radius.

Two disks of radius ``R`` a distance ``h`` apart; one rotates with angular velocity
``Omega``.  The shear rate is ``Omega r / h``, zero on the axis and ``Omega R / h`` at the
rim, so the torque is an integral over the flow curve and the stress at the rim follows
from the torque and its derivative.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

#: Extra radius, in units of the gap, by which a drowned edge (flat free surface level with
#: the rotating disk) raises the torque; from ``reference.disk_edge_numerical``.
DROWNED_EDGE_EXTRA_RADIUS = 0.44
#: Fraction of the rim shear rate at which the true viscosity equals the apparent one.
SINGLE_POINT_FRACTION = 0.76


def rim_rate(Omega, R, h):
    """Shear rate at the rim, ``Omega R / h``."""
    R_arr, h_arr = np.asarray(R, dtype=float), np.asarray(h, dtype=float)
    if np.any(~np.isfinite(R_arr)) or np.any(R_arr <= 0.0) or np.any(~np.isfinite(h_arr)) or np.any(h_arr <= 0.0):
        raise ValueError("R and h must be positive and finite")
    return np.asarray(Omega, dtype=float) * R_arr / h_arr


def apparent_stress(M, R):
    """Apparent (Newtonian) stress at the rim, ``2 M / (pi R^3)``."""
    R_arr = np.asarray(R, dtype=float)
    if np.any(~np.isfinite(R_arr)) or np.any(R_arr <= 0.0):
        raise ValueError("R must be positive and finite")
    return 2.0 * np.asarray(M, dtype=float) / (math.pi * R_arr**3)


def rim_stress(M, R, slope):
    """Stress at the rim, ``M (3 + slope) / (2 pi R^3)`` with ``slope = d ln M / d ln rate``."""
    R_arr = np.asarray(R, dtype=float)
    if np.any(~np.isfinite(R_arr)) or np.any(R_arr <= 0.0):
        raise ValueError("R must be positive and finite")
    return np.asarray(M, dtype=float) * (3.0 + np.asarray(slope, dtype=float)) / (2.0 * math.pi * R_arr**3)


def torque(rate_R, R, stress_of_rate, n_quad=64):
    """Torque for a liquid with the flow curve ``stress_of_rate(rate)`` at the rim rate ``rate_R``.

    ``M = 2 pi R^3 int_0^1 x^2 stress(rate_R x) dx`` by Gauss-Legendre quadrature.
    """
    rate_R = np.atleast_1d(np.asarray(rate_R, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    out = 2.0 * math.pi * R**3 * (x**2 * stress_of_rate(rate_R.ravel()[:, None] * x[None, :]) * w).sum(axis=1)
    return out.reshape(rate_R.shape)


def log_slope(rate_R, M):
    """``d ln M / d ln rate`` of torque data by second-order differences."""
    rate_R, M = np.asarray(rate_R, dtype=float), np.asarray(M, dtype=float)
    if (
        rate_R.ndim != 1
        or rate_R.shape != M.shape
        or rate_R.size < 3
        or np.any(~np.isfinite(rate_R))
        or np.any(~np.isfinite(M))
        or np.any(rate_R <= 0.0)
        or np.any(np.diff(rate_R) <= 0.0)
        or np.any(M <= 0.0)
    ):
        raise ValueError("at least three finite points with positive increasing rate and positive torque are needed")
    return np.gradient(np.log(M), np.log(rate_R), edge_order=2)


def viscosity_from_data(rate_R, M, R, method="derivative"):
    """Flow-curve points ``(rate, viscosity)`` from torque data.

    ``"apparent"``      the Newtonian formula at the rim rate.
    ``"derivative"``    the stress at the rim from the torque and its logarithmic slope.
    ``"single_point"``  the apparent viscosity assigned to 0.76 of the rim rate.
    """
    rate_R, M = np.asarray(rate_R, dtype=float), np.asarray(M, dtype=float)
    if method == "apparent":
        return rate_R, apparent_stress(M, R) / rate_R
    if method == "single_point":
        return SINGLE_POINT_FRACTION * rate_R, apparent_stress(M, R) / rate_R
    if method == "derivative":
        return rate_R, rim_stress(M, R, log_slope(rate_R, M)) / rate_R
    raise ValueError("unknown method")


def apparent_viscosity_with_slip(eta, h, slip_length):
    """Apparent viscosity of a Newtonian liquid that slips at both disks, ``eta h / (h + 2 b)``.

    The slip velocity is ``b`` times the shear rate at the wall (Navier slip, slip length ``b``).
    """
    return eta * np.asarray(h, dtype=float) / (np.asarray(h, dtype=float) + 2.0 * slip_length)


def slip_from_two_gaps(rate_a1, h1, rate_a2, h2):
    """True rim shear rate and slip velocity from the apparent rim rates at two gaps and the
    same rim stress: ``rate_a = rate + 2 u_s / h``.  Returns ``(rate, u_s)``."""
    if not (math.isfinite(float(h1)) and math.isfinite(float(h2))) or h1 <= 0.0 or h2 <= 0.0:
        raise ValueError("h1 and h2 must be positive and finite")
    if h1 == h2:
        raise ValueError("the two gaps must differ")
    u_s = (rate_a1 - rate_a2) / (2.0 * (1.0 / h1 - 1.0 / h2))
    return rate_a1 - 2.0 * u_s / h1, u_s


def torque_ratio_filling(fill_radius_over_R):
    """Torque of an under-filled gap relative to the full one (Newtonian), ``(R_f / R)^4``."""
    x = np.asarray(fill_radius_over_R, dtype=float)
    if np.any(~np.isfinite(x)) or np.any(x <= 0.0) or np.any(x > 1.0):
        raise ValueError("the filled radius must lie in (0, R]")
    return x**4


def torque_ratio_drowned(h_over_R):
    """Torque with a drowned edge relative to the ideal one (Newtonian), ``(1 + 0.44 h / R)^4``."""
    x = np.asarray(h_over_R, dtype=float)
    if np.any(~np.isfinite(x)) or np.any(x < 0.0):
        raise ValueError("h_over_R must be non-negative and finite")
    return (1.0 + DROWNED_EDGE_EXTRA_RADIUS * x) ** 4
