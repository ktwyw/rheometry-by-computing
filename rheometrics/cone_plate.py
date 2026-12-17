"""Cone and plate: working equations, their exact forms and the main corrections.

A cone of radius ``R`` and small angle ``beta`` (rad, between cone and plate) rotates with
angular velocity ``Omega`` over a plate; the apex touches the plate.  In spherical
coordinates the polar angle is ``theta``, the plate is ``theta = pi/2`` and the cone
``theta = pi/2 - beta``.  The shear stress obeys ``tau sin^2(theta) = const`` for any liquid,
so the stress on the plate is uniform and ``tau_plate = 3 M / (2 pi R^3)`` exactly.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

#: Largest cone angle (rad) accepted, about 20 degrees.
BETA_MAX = 0.35


def _beta(beta):
    b = np.asarray(beta, dtype=float)
    if np.any(~np.isfinite(b)) or np.any(b <= 0.0) or np.any(b > BETA_MAX):
        raise ValueError(f"the cone angle must lie in (0, {BETA_MAX}] rad")
    return b


def shear_rate(Omega, beta):
    """Working equation for the shear rate, ``Omega / beta``."""
    return np.asarray(Omega, dtype=float) / _beta(beta)


def plate_stress(M, R):
    """Shear stress on the plate, ``3 M / (2 pi R^3)`` (exact for any liquid)."""
    R_arr = np.asarray(R, dtype=float)
    if np.any(~np.isfinite(R_arr)) or np.any(R_arr <= 0.0):
        raise ValueError("R must be positive and finite")
    return 3.0 * np.asarray(M, dtype=float) / (2.0 * math.pi * R_arr**3)


def stress_ratio_cone_to_plate(beta):
    """Shear stress on the cone divided by that on the plate, ``1 / cos^2(beta)`` (any liquid)."""
    return 1.0 / np.cos(_beta(beta)) ** 2


def newtonian_angle_function(beta):
    """``g(beta) = Omega eta / tau_plate`` for a Newtonian liquid.

    From ``d omega / d theta = (tau_plate / eta) / sin^3(theta)``:
    ``g = (1/2) [sin(beta) / cos^2(beta) + arctanh(sin(beta))]``.  ``g -> beta`` for small angles.
    """
    b = _beta(beta)
    s = np.sin(b)
    return 0.5 * (s / np.cos(b) ** 2 + np.arctanh(s))


def newtonian_rate_error(beta):
    """``(Omega / beta) / (true shear rate at the plate) - 1`` for a Newtonian liquid."""
    b = _beta(beta)
    small = b < 1e-3
    b2 = b * b
    taylor = b2 * (0.5 + b2 * (11.0 / 40.0 + b2 * (241.0 / 1680.0)))
    safe_b = np.where(small, 0.1, b)
    exact = newtonian_angle_function(safe_b) / safe_b - 1.0
    out = np.where(small, taylor, exact)
    return float(out) if b.ndim == 0 else out


def angular_velocity(tau_plate, beta, rate_of_stress, n_quad=64):
    """Angular velocity of the cone for a liquid with the flow curve ``rate_of_stress(tau)``.

    ``Omega = int_{pi/2 - beta}^{pi/2} rate(tau_plate / sin^2(theta)) d theta / sin(theta)``
    by Gauss-Legendre quadrature; exact for any liquid with a spherical free surface.
    """
    b = float(_beta(beta))
    tau_plate = np.atleast_1d(np.asarray(tau_plate, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    theta = 0.5 * math.pi - 0.5 * b * (1.0 - x)
    values = rate_of_stress(tau_plate.ravel()[:, None] / np.sin(theta)[None, :] ** 2) / np.sin(theta)[None, :]
    return (0.5 * b * (values * w).sum(axis=1)).reshape(tau_plate.shape)


def inertia_thrust(rho, Omega, R):
    """Thrust on the plate caused by inertia in a Newtonian liquid (N); negative: it pulls
    cone and plate together.  ``-(3 pi / 40) rho Omega^2 R^4``."""
    return -0.075 * math.pi * rho * np.asarray(Omega, dtype=float) ** 2 * R**4


def n1_from_thrust(F, R, rho=0.0, Omega=0.0):
    """First normal stress difference from the thrust ``F`` (positive when it pushes the cone
    and the plate apart), with the inertia correction: ``2 F / (pi R^2) + 0.15 rho Omega^2 R^2``."""
    return 2.0 * np.asarray(F, dtype=float) / (math.pi * R**2) + 0.15 * rho * np.asarray(Omega, dtype=float) ** 2 * R**2


def secondary_flow_profile(s):
    """Radial velocity of the secondary flow, ``u_r eta / (rho Omega^2 r h^2)``, at ``s = z / h``.

    Lubrication approximation with the cone surface at ``s = 0`` (speed ``Omega r``) and the
    plate at ``s = 1``.  The pressure gradient is ``dp/dr = 0.3 rho Omega^2 r``.
    """
    s = np.asarray(s, dtype=float)
    return 0.15 * s**2 - (1.0 - s) ** 4 / 12.0 - (0.15 + 1.0 / 12.0) * s + 1.0 / 12.0


def torque_ratio_gap_error(delta):
    """Torque with the cone raised by a height error, relative to the ideal torque (Newtonian).

    ``delta`` is the height error divided by the gap at the rim, ``beta R`` (negative if the
    gap is too small; ``delta > -1`` is not enough, the apex would be below the plate, so
    only ``delta >= 0`` is accepted).  ``3 int_0^1 x^3 / (x + delta) dx``.
    """
    d = np.asarray(delta, dtype=float)
    if np.any(~np.isfinite(d)) or np.any(d < 0.0):
        raise ValueError("delta must be non-negative and finite")
    large = d > 10.0
    u = 1.0 / np.where(large, d, 10.0)
    k = np.arange(15, dtype=float)
    series = 3.0 * np.sum(((-1.0) ** k / (k + 4.0)) * (u[..., None] ** (k + 1.0)), axis=-1)
    safe = np.where((d == 0.0) | large, 1.0, d)
    exact = 3.0 * (1.0 / 3.0 - safe / 2.0 + safe**2 - safe**3 * np.log1p(1.0 / safe))
    out = np.where(d == 0.0, 1.0, np.where(large, series, exact))
    return float(out) if d.ndim == 0 else out


def torque_ratio_truncation(x_t):
    """Torque of a cone truncated at the radius ``x_t R`` (flat inside), relative to the ideal
    torque (Newtonian): ``1 - x_t^3 / 4``."""
    x = np.asarray(x_t, dtype=float)
    if np.any(~np.isfinite(x)) or np.any(x < 0.0) or np.any(x > 1.0):
        raise ValueError("x_t must lie in [0, 1]")
    return 1.0 - 0.25 * x**3


def reynolds_number(rho, Omega, beta, R, eta):
    """``Re = rho Omega beta^2 R^2 / eta``, the Reynolds number on the gap at the rim."""
    return rho * Omega * (beta * R) ** 2 / eta
