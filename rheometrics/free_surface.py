"""Free surfaces as gauges of normal stresses, and a one-point indexer.

Three topics: the bulge of the free surface of a liquid flowing down a tilted
semicircular trough, which measures the second normal stress difference; the diameter of
a jet leaving a capillary; and the melt index.

Conventions: stress positive in tension, ``N1 = T11 - T22``, ``N2 = T22 - T33`` with
1 the flow direction, 2 the direction of the velocity gradient and 3 the neutral direction.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

from .falling_ball import G

#: Swell ratio of a Newtonian jet in creeping flow minus one (finite-element value from the literature).
NEWTONIAN_SWELL = 0.13
#: Standard melt-index die and piston: die radius, die length, piston diameter (m).
MI_DIE_RADIUS, MI_DIE_LENGTH, MI_PISTON_DIAMETER = 1.0475e-3, 8.0e-3, 9.55e-3


# ---------------------------------------------------------------------------------------
# Tilted trough
# ---------------------------------------------------------------------------------------
def trough_wall_stress(rho, R, tilt, g=G):
    """Shear stress at the wall of a semicircular trough, ``rho g R sin(tilt) / 2``."""
    if not (math.isfinite(rho) and rho > 0.0 and math.isfinite(R) and R > 0.0 and math.isfinite(g) and g > 0.0):
        raise ValueError("rho, R and g must be positive and finite")
    if not (math.isfinite(tilt) and 0.0 <= tilt <= 0.5 * math.pi):
        raise ValueError("tilt must lie in [0, pi/2]")
    return 0.5 * rho * g * R * math.sin(tilt)


def trough_forcing(x, R, tau_w, n2_of_stress, n_quad=64):
    """``N2 + int_0^x N2 dr / r`` at the distance ``x`` from the centre, with ``tau = tau_w r / R``."""
    if not (math.isfinite(R) and R > 0.0):
        raise ValueError("R must be positive and finite")
    x = np.atleast_1d(np.abs(np.asarray(x, dtype=float)))
    tau = tau_w * x.ravel() / R
    u, w = np.polynomial.legendre.leggauss(n_quad)
    u, w = 0.5 * (u + 1.0), 0.5 * w
    integral = (n2_of_stress(tau[:, None] * u[None, :]) / u[None, :] * w[None, :]).sum(axis=1)
    return (n2_of_stress(tau) + integral).reshape(x.shape)


def trough_bulge(x, R, tau_w, n2_of_stress, rho, tilt, g=G):
    """Height of the free surface without surface tension, with zero mean over the width."""
    if not (math.isfinite(rho) and rho > 0.0 and math.isfinite(R) and R > 0.0 and math.isfinite(g) and g > 0.0):
        raise ValueError("rho, R and g must be positive and finite")
    if not (math.isfinite(tilt) and 0.0 <= tilt < 0.5 * math.pi):
        raise ValueError("tilt must lie in [0, pi/2)")
    a = rho * g * math.cos(tilt)
    xs, w = np.polynomial.legendre.leggauss(96)
    xs, w = 0.5 * R * (xs + 1.0), 0.5 * R * w
    mean = float(np.sum(trough_forcing(xs, R, tau_w, n2_of_stress) * w)) / R
    return (trough_forcing(x, R, tau_w, n2_of_stress) - mean) / a


def trough_bulge_surface_tension(R, tau_w, n2_of_stress, rho, tilt, gamma, n=400, g=G):
    """Height of the free surface with surface tension ``gamma``, edges pinned at the walls.

    Solves ``a h - gamma h'' = C + N2 + int N2 dr / r`` (``a = rho g cos(tilt)``) on
    ``0 <= x <= R`` by second-order finite differences with ``h'(0) = 0``, ``h(R) = 0``
    and zero mean height, which fixes the constant ``C``.  Returns ``(x, h)``.
    """
    if not (math.isfinite(rho) and rho > 0.0 and math.isfinite(R) and R > 0.0 and math.isfinite(g) and g > 0.0):
        raise ValueError("rho, R and g must be positive and finite")
    if not (math.isfinite(tilt) and 0.0 <= tilt < 0.5 * math.pi):
        raise ValueError("tilt must lie in [0, pi/2)")
    if not (math.isfinite(gamma) and gamma >= 0.0):
        raise ValueError("gamma must be finite and non-negative")
    if n < 2:
        raise ValueError("n must be at least 2")
    a = rho * g * math.cos(tilt)
    x = np.linspace(0.0, R, n + 1)
    dx = R / n
    forcing = trough_forcing(x, R, tau_w, n2_of_stress)
    A = np.zeros((n + 2, n + 2))
    b = np.zeros(n + 2)
    for j in range(n):
        A[j, j] = a + 2.0 * gamma / dx**2
        A[j, j + 1] = -gamma / dx**2
        A[j, j - 1 if j > 0 else 1] += -gamma / dx**2      # symmetry at the centre
        A[j, n + 1] = -1.0
        b[j] = forcing[j]
    A[n, n] = 1.0                                           # pinned edge
    weights = np.full(n + 1, dx)
    weights[0] = weights[-1] = 0.5 * dx
    A[n + 1, : n + 1] = weights                             # zero mean height
    sol = np.linalg.solve(A, b)
    return x, sol[: n + 1]


def trough_bulge_quadratic_exact(x, R, b, a, gamma):
    """Exact surface for the forcing ``-b x^2`` with pinned edges and zero mean: used as a check.

    ``h = (C - b x^2) / a - 2 b gamma / a^2 + A cosh(x / l)``, ``l = sqrt(gamma / a)``.
    """
    if not (math.isfinite(R) and R > 0.0 and math.isfinite(a) and a > 0.0 and math.isfinite(gamma) and gamma >= 0.0 and math.isfinite(b)):
        raise ValueError("R and a must be positive, gamma non-negative and b finite")
    x = np.asarray(x, dtype=float)
    if np.any(~np.isfinite(x)):
        raise ValueError("x must be finite")
    if gamma == 0.0:
        return (b / a) * (R**2 / 3.0 - x**2)
    ell = math.sqrt(gamma / a)
    u = R / ell
    if u < 0.5:
        # Exact cancellation-free power series (leading m=1 terms cancel identically)
        s = x / R
        u2 = u * u
        denom = 0.0
        numer = np.zeros_like(s, dtype=float)
        u_pow = 1.0
        for m in range(1, 16):
            f2m = float(math.factorial(2 * m))
            c_den = (2.0 * m) / (f2m * (2.0 * m + 1.0))
            denom += c_den * u_pow
            if m >= 2:
                numer = numer + ((1.0 - s * s) * c_den - (2.0 / 3.0) * (1.0 - s ** (2 * m)) / f2m) * u_pow
            u_pow *= u2
        out = (b * R**2 / a) * numer / denom
        return float(out) if x.ndim == 0 else out
    denom = 1.0 - math.tanh(u) / u
    amp_tilde = 2.0 * b * R**2 / (3.0 * a * denom)
    ax = np.abs(x)
    ratio = (np.exp((ax - R) / ell) + np.exp(-(ax + R) / ell)) / (1.0 + math.exp(-2.0 * u))
    return (b / a) * (R**2 - x**2) - amp_tilde * (1.0 - ratio)


def n2_from_bulge(x, h, rho, tilt, gamma=0.0, g=G):
    """Second normal stress difference from the measured surface ``h(x)``, ``x`` from the centre.

    ``N2 = rho g cos(tilt) [h - (1/x) int_0^x h dx] - gamma [h'' - (h' - h'(0)) / x]``;
    ``x`` must start at zero and be uniformly spaced.  The first point is returned as zero.
    """
    if not (math.isfinite(rho) and rho > 0.0 and math.isfinite(g) and g > 0.0):
        raise ValueError("rho and g must be positive and finite")
    if not (math.isfinite(tilt) and 0.0 <= tilt < 0.5 * math.pi):
        raise ValueError("tilt must lie in [0, pi/2)")
    x, h = np.asarray(x, dtype=float), np.asarray(h, dtype=float)
    if x.ndim != 1 or h.ndim != 1 or x.size != h.size or x.size < 3:
        raise ValueError("x and h must be 1D arrays of equal length >= 3")
    if x[0] != 0.0:
        raise ValueError("x must start at 0")
    diffs = np.diff(x)
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(h)) or np.any(diffs <= 0.0) or not np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-12):
        raise ValueError("x must be finite, strictly increasing and uniformly spaced")
    a = rho * g * math.cos(tilt)
    dx = diffs[0]
    running = np.concatenate([[0.0], np.cumsum(0.5 * (h[1:] + h[:-1]) * dx)])
    d1 = np.gradient(h, dx, edge_order=2)
    d1[0] = 0.0                                             # symmetric surface
    d2 = np.gradient(d1, dx, edge_order=2)
    out = np.zeros_like(h)
    out[1:] = a * (h[1:] - running[1:] / x[1:]) - gamma * (d2[1:] - (d1[1:] - d1[0]) / x[1:])
    return out


# ---------------------------------------------------------------------------------------
# Jets and extrudate swell
# ---------------------------------------------------------------------------------------
def momentum_factor(n=1.0):
    """Momentum flux of the developed power-law profile over ``rho v^2 A``: ``(3n + 1)/(2n + 1)``."""
    n = np.asarray(n, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n <= 0.0):
        raise ValueError("n must be positive and finite")
    return (3.0 * n + 1.0) / (2.0 * n + 1.0)


def jet_contraction(n=1.0):
    """Diameter ratio of a jet at high Reynolds number, ``sqrt((2n + 1)/(3n + 1))`` (0.866 for n = 1)."""
    return np.sqrt(1.0 / momentum_factor(n))


def tanner_swell(recoverable_shear, newtonian=NEWTONIAN_SWELL):
    """Swell ratio from Tanner's relation, ``(1 + S^2 / 2)^(1/6)`` plus the Newtonian swell.

    ``S = N1 / (2 tau)`` at the wall.
    """
    s = np.asarray(recoverable_shear, dtype=float)
    return (1.0 + 0.5 * s**2) ** (1.0 / 6.0) + newtonian


def n1_from_swell(swell, tau_w, newtonian=NEWTONIAN_SWELL):
    """First normal stress difference at the wall from a measured swell ratio, by Tanner's relation."""
    b = np.asarray(swell, dtype=float) - newtonian
    if np.any(~np.isfinite(b)) or np.any(b < 1.0 - 1e-12):
        raise ValueError("the swell ratio is below the Newtonian value")
    b = np.maximum(b, 1.0)
    return 2.0 * np.asarray(tau_w, dtype=float) * np.sqrt(2.0 * np.maximum(b**6 - 1.0, 0.0))


def swell_sensitivity(swell, newtonian=NEWTONIAN_SWELL):
    """Relative error of ``N1`` per relative error of the measured swell ratio."""
    b_ex = np.asarray(swell, dtype=float)
    b = b_ex - newtonian
    if np.any(~np.isfinite(b)) or np.any(b <= 1.0):
        raise ValueError("the swell ratio must exceed the Newtonian value")
    return 3.0 * b**5 * b_ex / (b**6 - 1.0)


# ---------------------------------------------------------------------------------------
# Melt index
# ---------------------------------------------------------------------------------------
def melt_index_pressure(mass, g=G):
    """Pressure under the piston of the melt indexer for the load ``mass`` (kg)."""
    if not (math.isfinite(mass) and mass > 0.0 and math.isfinite(g) and g > 0.0):
        raise ValueError("mass and g must be positive and finite")
    return mass * g / (math.pi * (0.5 * MI_PISTON_DIAMETER) ** 2)


def melt_index(Q, rho):
    """Melt index in g per 10 min from the volume flow rate (m^3/s) and the melt density (kg/m^3)."""
    return np.asarray(Q, dtype=float) * rho * 600.0 * 1000.0


def melt_index_flow_rate(mass, apparent_rate_of_stress, end_correction=None, g=G):
    """Volume flow rate through the melt-index die under the load ``mass``.

    ``apparent_rate_of_stress(tau_w)`` is the apparent wall rate of the liquid in a
    capillary; ``end_correction(tau_w)`` the end correction in radii (``None`` for none).
    The wall stress satisfies ``dp = 2 tau_w (L/R + e(tau_w))`` and is found by bisection.
    Returns ``(Q, tau_w)``.
    """
    dp = melt_index_pressure(mass, g)
    lr = MI_DIE_LENGTH / MI_DIE_RADIUS
    lo, hi = 0.0, dp / (2.0 * lr)
    if end_correction is not None:
        e_hi = float(end_correction(hi))
        if not math.isfinite(e_hi) or e_hi < 0.0:
            raise ValueError("end_correction must return a finite non-negative value")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            e_mid = float(end_correction(mid))
            if not math.isfinite(e_mid) or e_mid < 0.0:
                raise ValueError("end_correction must return a finite non-negative value")
            if 2.0 * mid * (lr + e_mid) < dp:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15 * max(hi, 1e-300):
                break
    tau_w = hi if end_correction is None else 0.5 * (lo + hi)
    rate = float(np.ravel(apparent_rate_of_stress(np.array([tau_w])))[0])
    return rate * math.pi * MI_DIE_RADIUS**3 / 4.0, tau_w
