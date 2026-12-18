"""Concentric cylinders beyond the ideal flow: inertia, eccentricity and viscous heating.

Closed-form results for a Newtonian liquid between a rotating bob (radius ``R_i``, angular
velocity ``Omega``) and a cup at rest (radius ``R_o``), ``kappa = R_i / R_o``.  The numerical
solutions used to check them, and the stability calculation for Taylor vortices, are in
:mod:`rheometrics.reference`.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

#: Critical value of ``Omega^2 R_i d^3 / nu^2`` for the onset of Taylor vortices in the
#: limit of a narrow gap with the cup at rest (computed in ``reference.taylor_critical``).
TAYLOR_NARROW_GAP = 1695.0


def _kappa(kappa):
    k = np.asarray(kappa, dtype=float)
    if np.any(~np.isfinite(k)) or np.any(k <= 0.0) or np.any(k >= 1.0):
        raise ValueError("kappa = R_i / R_o must lie in (0, 1)")
    return k


def centrifugal_pressure(kappa):
    """Pressure on the cup minus pressure on the bob, in units of ``rho Omega^2 R_o^2``.

    Exact for circular Couette flow of a Newtonian liquid:
    ``kappa^2 [(1 - kappa^4) + 4 kappa^2 ln(kappa)] / (2 (1 - kappa^2)^2)``.
    """
    k = _kappa(kappa)
    near = k > 0.99
    s = 1.0 - k * k
    j = np.arange(1, 14, dtype=float)
    series = k * k * np.sum((s[..., None] ** j) / ((j + 1.0) * (j + 2.0)), axis=-1)
    safe_k = np.where(near, 0.5, k)
    exact = safe_k**2 * ((1.0 - safe_k**4) + 4.0 * safe_k**2 * np.log(safe_k)) / (2.0 * (1.0 - safe_k**2) ** 2)
    out = np.where(near, series, exact)
    return float(out) if k.ndim == 0 else out


def centrifugal_pressure_narrow(kappa):
    """The same for a linear velocity profile across a narrow gap: ``kappa^2 (1 - kappa) / 3``
    divided by the mean radius ratio ``(1 + kappa) / 2``."""
    k = _kappa(kappa)
    return k**2 * (1.0 - k) / 3.0 / (0.5 * (1.0 + k))


def taylor_number(Omega, R_i, R_o, eta, rho):
    """``Ta = rho^2 Omega^2 (R_o - R_i)^3 R_i / eta^2``."""
    return (rho * Omega / eta) ** 2 * (R_o - R_i) ** 3 * R_i


def reynolds_number(Omega, R_i, R_o, eta, rho):
    """``Re = rho Omega R_i (R_o - R_i) / eta``."""
    return rho * Omega * R_i * (R_o - R_i) / eta


def eccentric_torque_lubrication(eps, on="rotor"):
    """Torque of eccentric cylinders relative to the concentric value, narrow-gap (lubrication) limit.

    ``eps`` is the offset of the axes divided by the mean gap.  On the rotating cylinder the
    torque rises, ``2 (1 + 2 eps^2) / ((2 + eps^2) sqrt(1 - eps^2))``; on the cylinder at rest
    it falls, ``2 sqrt(1 - eps^2) / (2 + eps^2)``.  The two differ by the moment of the side
    force about the other axis.
    """
    e = np.asarray(eps, dtype=float)
    if np.any(~np.isfinite(e)) or np.any(e < 0.0) or np.any(e >= 1.0):
        raise ValueError("eps must lie in [0, 1)")
    if on == "rotor":
        return 2.0 * (1.0 + 2.0 * e * e) / ((2.0 + e * e) * np.sqrt(1.0 - e * e))
    if on == "stator":
        return 2.0 * np.sqrt(1.0 - e * e) / (2.0 + e * e)
    raise ValueError("on must be 'rotor' or 'stator'")


def nahme_number(V, eta0, beta, k_thermal, h=None, n=1.0, m0=None):
    """Nahme (Nahme-Griffith) number ``Na = beta eta0 V^2 / k`` of shear between two walls.

    ``beta`` is the temperature coefficient of the viscosity, ``eta = eta0 exp(-beta (T - T0))``.
    For a power-law liquid pass ``n``, the consistency ``m0`` and the gap ``h``:
    ``Na = beta m0 V^(n+1) / (k h^(n-1))``.
    """
    if not (math.isfinite(k_thermal) and k_thermal > 0.0 and math.isfinite(n) and n > 0.0):
        raise ValueError("k_thermal and n must be positive and finite")
    V_arr = np.asarray(V, dtype=float)
    if np.any(~np.isfinite(V_arr)):
        raise ValueError("V must be finite")
    if n == 1.0:
        out = beta * eta0 * V_arr * V_arr / k_thermal
        return float(out) if np.ndim(V) == 0 and np.ndim(eta0) == 0 and np.ndim(beta) == 0 else out
    if m0 is None or h is None:
        raise ValueError("a power-law liquid needs m0 and h")
    if not (math.isfinite(h) and h > 0.0):
        raise ValueError("h must be positive and finite")
    out = beta * m0 * np.abs(V_arr) ** (n + 1.0) / (k_thermal * h ** (n - 1.0))
    return float(out) if np.ndim(V) == 0 and np.ndim(m0) == 0 and np.ndim(beta) == 0 else out


def _log_sinh_over_c(c: float) -> float:
    if c < 0.05:
        c2 = c * c
        return c2 * (1.0 / 6.0 - c2 * (1.0 / 180.0 - c2 / 2835.0))
    if c < 20.0:
        return math.log(math.sinh(c) / c)
    return c - math.log(2.0 * c) + math.log1p(-math.exp(-2.0 * c))


def _log_cosh(x: float) -> float:
    if x < 1.0:
        sx = math.sinh(x)
        return 0.5 * math.log1p(sx * sx)
    return x + math.log1p(math.exp(-2.0 * x)) - math.log(2.0)


def _heating_parameter(Na: float, n: float, factor: float) -> float:
    """Solve ``factor * Na = 4 n c tanh(c/2) (sinh c / c)^n`` for ``c`` in log space."""
    if not math.isfinite(n) or n <= 0.0:
        raise ValueError("power-law index n must be positive and finite")
    target = factor * Na
    if target < 1e-12 * n:
        return math.sqrt(target / (2.0 * n))
    log_target = math.log(target)

    def _log_rhs(c: float) -> float:
        return math.log(4.0 * n * c * math.tanh(0.5 * c)) + n * _log_sinh_over_c(c)

    lo, hi = 1e-12, 1.0
    while _log_rhs(hi) < log_target:
        hi *= 2.0
        if hi > 1e6:
            raise ValueError("Na is too large")
    while _log_rhs(lo) > log_target:
        lo *= 0.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _log_rhs(mid) < log_target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    return 0.5 * (lo + hi)


def heating_stress_ratio(Na, n=1.0, walls="isothermal"):
    """Shear stress with viscous heating divided by the isothermal stress, at a given wall speed.

    Plane shear of a liquid whose viscosity falls exponentially with temperature, in the
    steady state.  ``walls="isothermal"``: both walls at ``T0``.  ``walls="one_adiabatic"``:
    one wall insulated, which is the isothermal problem with twice the gap and twice the
    speed.  The result is exact: ``(c / sinh c)^n`` with ``c`` from
    ``Na = 4 n c tanh(c/2) (sinh c / c)^n`` (isothermal walls).  To first order it is
    ``1 - Na / 12`` (or ``1 - Na / 3``), for any ``n``.
    """
    factor = {"isothermal": 1.0, "one_adiabatic": 4.0}.get(walls)
    if factor is None:
        raise ValueError("walls must be 'isothermal' or 'one_adiabatic'")
    n_val = float(n)
    if not math.isfinite(n_val) or n_val <= 0.0:
        raise ValueError("power-law index n must be positive and finite")
    Na_arr = np.asarray(Na, dtype=float)
    if np.any(~np.isfinite(Na_arr)) or np.any(Na_arr < 0.0):
        raise ValueError("Na must be non-negative and finite")
    flat = Na_arr.ravel()
    out = np.ones_like(flat)
    for i, value in enumerate(flat):
        if value > 0.0:
            c = _heating_parameter(float(value), n_val, factor)
            out[i] = math.exp(-n_val * _log_sinh_over_c(c))
    return out.reshape(Na_arr.shape) if Na_arr.ndim else float(out[0])


def heating_temperature_rise(Na, n=1.0, walls="isothermal"):
    """Largest temperature rise times ``beta``: ``2 n ln cosh(c/2)`` with ``c`` as in
    :func:`heating_stress_ratio`.  For a Newtonian liquid this is ``ln(1 + Na / 8)``
    (isothermal walls) or ``ln(1 + Na / 2)`` (one wall insulated)."""
    factor = {"isothermal": 1.0, "one_adiabatic": 4.0}.get(walls)
    if factor is None:
        raise ValueError("walls must be 'isothermal' or 'one_adiabatic'")
    n_val = float(n)
    if not math.isfinite(n_val) or n_val <= 0.0:
        raise ValueError("power-law index n must be positive and finite")
    Na_arr = np.asarray(Na, dtype=float)
    if np.any(~np.isfinite(Na_arr)) or np.any(Na_arr < 0.0):
        raise ValueError("Na must be non-negative and finite")
    flat = Na_arr.ravel()
    out = np.zeros_like(flat)
    for i, value in enumerate(flat):
        if value > 0.0:
            c = _heating_parameter(float(value), n_val, factor)
            out[i] = 2.0 * n_val * _log_cosh(0.5 * c)
    return out.reshape(Na_arr.shape) if Na_arr.ndim else float(out[0])


def heating_torque_ratio(Na_rim, geometry="cone", n=1.0, walls="isothermal", n_quad=48):
    """Torque with viscous heating relative to the isothermal torque, cone and plate or parallel disks.

    The local stress ratio of :func:`heating_stress_ratio` is integrated over the radius
    with the local Nahme number: ``Na_rim x^2`` in the cone and plate (``x = r / R``), where
    the isothermal stress is uniform, and ``Na_rim x^(n+1)`` between parallel disks, where it
    grows as ``x^n``.  To first order the loss is ``Na_rim / 20`` for the cone and
    ``(3 + n) Na_rim / (12 (4 + 2 n))`` for the disks (``Na_rim / 18`` for ``n = 1``).
    """
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    na_arr = np.asarray(Na_rim, dtype=float)
    if geometry == "cone":
        local, weight = na_arr[..., None] * x**2, 3.0 * x**2
    elif geometry == "disks":
        local, weight = na_arr[..., None] * x ** (n + 1.0), (3.0 + n) * x ** (2.0 + n)
    else:
        raise ValueError("geometry must be 'cone' or 'disks'")
    res = np.sum(w * weight * heating_stress_ratio(local, n=n, walls=walls), axis=-1)
    return float(res) if np.ndim(Na_rim) == 0 else res
