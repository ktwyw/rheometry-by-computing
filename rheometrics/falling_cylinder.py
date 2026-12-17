"""Falling cylinder (falling needle) viscometer: a long cylinder on the axis of a tube.

A cylinder of diameter ``d`` falls with speed ``V`` along the axis of a tube of diameter
``D``; ``kappa = d / D``.  In a tube that is closed at the bottom the displaced liquid
flows back through the annulus, which adds a pressure gradient; in a tube with open ends
(or a cylinder pulled through a liquid that can escape) there is none.  The formulas are
for a cylinder so long that the flow near its ends does not matter.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

from .falling_ball import G


def _kappa(kappa):
    k = np.asarray(kappa, dtype=float)
    if np.any(~np.isfinite(k)) or np.any(k <= 0.0) or np.any(k >= 1.0):
        raise ValueError("kappa = d / D must lie in (0, 1)")
    return k


def pressure_number(kappa):
    """Dimensionless back-flow pressure gradient ``Pi = -(dp/dz) R^2 / (4 eta V)`` (closed tube)."""
    k = _kappa(kappa)
    near = k > 0.99
    # Exact positive-term series in u = (1 - k) / (1 + k) avoids O((1 - k)^-2) cancellation as k -> 1
    u = (1.0 - k) / (1.0 + k)
    m = np.arange(1, 10, dtype=float)
    coeff = 1.0 / (2.0 * m + 1.0) + 1.0 / (2.0 * m - 1.0)
    powers = u[..., None] ** (2.0 * m + 1.0)
    denom_near = (4.0 / (1.0 + u) ** 2) * np.sum(coeff * powers, axis=-1)
    safe_k = np.where(near, 0.5, k)
    denom_far = (1.0 + safe_k**2) * np.log(1.0 / safe_k) - (1.0 - safe_k**2)
    denom = np.where(near, denom_near, denom_far)
    out = 1.0 / denom
    return float(out) if k.ndim == 0 else out


def drag_coefficient(kappa, closed=True):
    """Drag per unit length of the cylinder divided by ``2 pi eta V``.

    Closed tube: ``(1 + kappa^2) / ((1 + kappa^2) ln(1/kappa) - (1 - kappa^2))``.
    Open tube:   ``1 / ln(1/kappa)``.
    """
    k = _kappa(kappa)
    if closed:
        return (1.0 + k**2) * pressure_number(k)
    return 1.0 / np.log(1.0 / k)


def velocity_profile(x, kappa, closed=True):
    """Liquid velocity ``u / V`` (upward positive) at ``x = r / R`` in the annulus.

    The cylinder surface ``x = kappa`` moves with ``-1`` and the tube wall ``x = 1`` is at rest.
    """
    k = float(_kappa(kappa))
    x = np.asarray(x, dtype=float)
    if np.any(~np.isfinite(x)) or np.any(x < k - 1e-12) or np.any(x > 1.0 + 1e-12):
        raise ValueError("x = r / R must lie in [kappa, 1]")
    a = float(drag_coefficient(k, closed))
    if not closed:
        return a * np.log(x)
    Pi = float(pressure_number(k))
    if k > 0.99:
        # Exact cancellation-free identity for (1 - x^2) + (1 + k^2) ln(x) as k -> 1
        eps = 1.0 - k
        y = 1.0 - x
        m = np.arange(16, dtype=float)
        tail = np.sum(y[..., None] ** (m + 3.0) / (m + 3.0), axis=-1)
        numer = y * (x - k) * (2.0 - eps) - 0.5 * eps**2 * y**2 - (1.0 + k**2) * tail
        return Pi * numer
    return Pi * (1.0 - x**2) + a * np.log(x)


def _end_factor(d, length, end_correction):
    """Ratio of the speed of a needle with hemispherical ends to that of the infinitely long one.

    The weight is that of the volume ``pi d^2 (L - d/3) / 4`` and the drag that of the length
    ``L + end_correction * d``.
    """
    if length is None:
        if end_correction:
            raise ValueError("an end correction needs the length of the needle")
        return 1.0
    if not (math.isfinite(length) and math.isfinite(end_correction)) or length < d:
        raise ValueError("the needle cannot be shorter than its diameter")
    denom = length + end_correction * d
    if not (math.isfinite(denom) and denom > 0.0):
        raise ValueError("length + end_correction * d must be positive")
    return (length - d / 3.0) / denom


def fall_velocity(d, D, rho_s, rho_f, eta, closed=True, g=G, length=None, end_correction=0.0):
    """Terminal speed of the cylinder (m/s).

    Without ``length`` the cylinder is infinitely long.  With ``length`` it is a needle with
    hemispherical ends, and ``end_correction`` is the extra length ``Delta L / d`` that the
    ends add to the drag (from :func:`rheometrics.reference.needle_end_correction`).
    """
    if not (
        math.isfinite(d)
        and d > 0.0
        and math.isfinite(D)
        and D > 0.0
        and math.isfinite(eta)
        and eta > 0.0
        and math.isfinite(rho_s)
        and math.isfinite(rho_f)
        and rho_s > rho_f
        and math.isfinite(g)
        and g > 0.0
    ):
        raise ValueError("d, D, eta, g must be positive finite numbers and the cylinder denser than the liquid")
    long = (rho_s - rho_f) * g * d**2 / (8.0 * eta * float(drag_coefficient(d / D, closed)))
    return long * _end_factor(d, length, end_correction)


def viscosity_from_fall(d, D, rho_s, rho_f, V, closed=True, g=G, length=None, end_correction=0.0):
    """Viscosity from the measured terminal speed of the cylinder (Pa s); see :func:`fall_velocity`."""
    if not (
        math.isfinite(d)
        and d > 0.0
        and math.isfinite(D)
        and D > 0.0
        and math.isfinite(V)
        and V > 0.0
        and math.isfinite(rho_s)
        and math.isfinite(rho_f)
        and rho_s > rho_f
        and math.isfinite(g)
        and g > 0.0
    ):
        raise ValueError("d, D, V, g must be positive finite numbers and the cylinder denser than the liquid")
    long = (rho_s - rho_f) * g * d**2 / (8.0 * V * float(drag_coefficient(d / D, closed)))
    return long * _end_factor(d, length, end_correction)


def wall_shear_stress(d, D, rho_s, rho_f, closed=True, g=G):
    """Shear stress on the cylinder surface (Pa); it does not depend on the viscosity.

    Open tube: the whole net weight is carried by shear, ``(rho_s - rho_f) g d / 4``.
    Closed tube: part is carried by the pressure difference between the ends, which
    leaves the fraction ``(1 - kappa^2) / (1 + kappa^2)``.
    """
    if d <= 0.0 or D <= 0.0:
        raise ValueError("d and D must be positive")
    k = float(_kappa(d / D))
    tau = (rho_s - rho_f) * g * d / 4.0
    return tau * (1.0 - k**2) / (1.0 + k**2) if closed else tau


def wall_shear_rate(d, D, V, closed=True):
    """Shear rate of a Newtonian liquid at the cylinder surface (1/s)."""
    if d <= 0.0 or D <= 0.0:
        raise ValueError("d and D must be positive")
    k = float(_kappa(d / D))
    if closed:
        Pi = float(pressure_number(k))
        return (V / (0.5 * D)) * Pi * (1.0 - k * k) / k
    a = float(drag_coefficient(k, closed=False))
    return (V / (0.5 * D)) * (a / k)


def reynolds(d, V, rho_f, eta):
    """Reynolds number on the cylinder diameter."""
    return rho_f * V * d / eta


__all__ = [
    "drag_coefficient",
    "fall_velocity",
    "pressure_number",
    "reynolds",
    "velocity_profile",
    "viscosity_from_fall",
    "wall_shear_rate",
    "wall_shear_stress",
]
