"""The axial side of a rotational rheometer: normal-force transducer, gap opening, gap errors.

A normal-force transducer of stiffness ``K`` must give way by ``delta = F / K`` to indicate
the thrust ``F``.  The fixtures then move apart, and liquid has to flow radially into the
gap; in a narrow gap this is slow.  The same cross flow turns thermal expansion and axial
runout into normal-force signals.  The module has the squeezing resistance of the cone and
other gaps, the first-order response that follows, and the errors of the torque caused by
a wrong gap and by a tilted fixture.

NumPy only.  SI units; angles in radians.
"""

from __future__ import annotations

import math

import numpy as np

TILT_EXPONENT = 0.5 * (math.sqrt(13.0) - 3.0)       # k(k + 3) = 1


# ---------------------------------------------------------------------------------------
# Squeezing resistance of the gap: force = -D * d(delta)/dt
# ---------------------------------------------------------------------------------------
def squeeze_resistance_cone(R, beta, eta):
    """``6 pi eta R / beta^3`` for a cone and plate whose gap opens uniformly by a small amount."""
    return 6.0 * math.pi * np.asarray(eta, dtype=float) * R / beta**3


def squeeze_resistance_disks(R, h, eta):
    """``3 pi eta R^4 / (2 h^3)`` for parallel disks (the law of Stefan)."""
    return 3.0 * math.pi * np.asarray(eta, dtype=float) * R**4 / (2.0 * np.asarray(h, dtype=float) ** 3)


def squeeze_resistance(gap, R, eta, points=400, r_min=0.0):
    """``6 pi eta int r^3 / h(r)^3 dr`` from ``r_min`` to ``R`` for any axisymmetric gap ``h(r)`` (Gauss quadrature)."""
    xg, wg = np.polynomial.legendre.leggauss(points)
    r = 0.5 * (R - r_min) * (xg + 1.0) + r_min
    return 6.0 * math.pi * eta * float(np.sum(0.5 * (R - r_min) * wg * r**3 / gap(r) ** 3))


def response_time(D, K):
    """Time ``D / K`` in which the indicated force follows a step of the thrust to 63%."""
    return np.asarray(D, dtype=float) / K


def thrust(N1, R):
    """Total thrust ``pi R^2 N1 / 2`` of a cone and plate."""
    return 0.5 * math.pi * R**2 * np.asarray(N1, dtype=float)


# ---------------------------------------------------------------------------------------
# First-order response
# ---------------------------------------------------------------------------------------
def indicated_force(t, force, lam, start=0.0):
    """Indicated force for a thrust history, ``lam dF_i/dt + F_i = F``.

    ``force`` is sampled at ``t`` and taken as linear between the samples; the response is
    then exact on each interval.
    """
    t = np.asarray(t, dtype=float)
    force = np.asarray(force, dtype=float)
    out = np.empty_like(force)
    out[0] = start
    for k in range(t.size - 1):
        dt = t[k + 1] - t[k]
        slope = (force[k + 1] - force[k]) / dt
        decay = math.exp(-dt / lam)
        # particular solution F(t) - lam * slope on the interval
        out[k + 1] = force[k + 1] - lam * slope + (out[k] - force[k] + lam * slope) * decay
    return out


def restored_force(t, indicated, lam):
    """Thrust recovered from the indicated force, ``F = F_i + lam dF_i/dt`` (central differences)."""
    return np.asarray(indicated, dtype=float) + lam * np.gradient(np.asarray(indicated, dtype=float), np.asarray(t, dtype=float))


def harmonic_gain(omega, lam):
    """Indicated force amplitude over ``K`` times the amplitude of an imposed axial displacement: ``omega lam / sqrt(1 + (omega lam)^2)``."""
    x = np.asarray(omega, dtype=float) * lam
    return x / np.sqrt(1.0 + x * x)


def thermal_displacement_cone(R, beta, alpha):
    """Axial displacement per kelvin that the expansion of the sample demands, ``beta R alpha / 3``, for a cone and plate."""
    return beta * R * alpha / 3.0


def simulate_gap(t, force, K, resistance, source_rate=None, delta0=0.0, substeps=20):
    """Opening ``delta(t)`` of the gap: ``D(delta) (d delta/dt - s(t)) + K delta = F(t)``.

    ``force(t)`` is the thrust, ``resistance(delta)`` the squeezing resistance at the
    opening ``delta``, ``source_rate(t)`` an imposed rate of axial displacement (thermal
    expansion, runout).  Fourth-order Runge-Kutta.
    """
    t = np.asarray(t, dtype=float)
    source = (lambda s: 0.0) if source_rate is None else source_rate

    def rhs(time, d):
        return (force(time) - K * d) / resistance(d) + source(time)

    d = delta0
    out = [d]
    for k in range(t.size - 1):
        h = (t[k + 1] - t[k]) / substeps
        time = t[k]
        for _ in range(substeps):
            k1 = rhs(time, d)
            k2 = rhs(time + 0.5 * h, d + 0.5 * h * k1)
            k3 = rhs(time + 0.5 * h, d + 0.5 * h * k2)
            k4 = rhs(time + h, d + h * k3)
            d = d + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            time += h
        out.append(d)
    return np.array(out)


# ---------------------------------------------------------------------------------------
# Errors of the torque from the gap
# ---------------------------------------------------------------------------------------
def gap_offset_factor(eps):
    """Newtonian torque of a cone whose gap is ``beta r + delta0`` over the ideal torque, ``eps = delta0 / (beta R) > 0``.

    ``3 int_0^1 x^3 / (x + eps) dx = 1 - 3 eps / 2 + 3 eps^2 - 3 eps^3 ln((1 + eps) / eps)``.
    """
    eps = np.asarray(eps, dtype=float)
    safe = np.where(eps > 0.0, eps, 1.0)
    return np.where(eps > 0.0, 1.0 - 1.5 * safe + 3.0 * safe**2 - 3.0 * safe**3 * np.log((1.0 + safe) / safe), 1.0)


def gap_offset_factor_power_law(eps, n, points=200):
    """The same ratio for a power-law liquid, ``3 int_0^1 x^(2 + n) / (x + eps)^n dx``."""
    xg, wg = np.polynomial.legendre.leggauss(points)
    x = 0.5 * (xg + 1.0)
    return float(np.sum(0.5 * wg * 3.0 * x ** (2.0 + n) / (x + eps) ** n))


def tilt_local_factor(e):
    """Torque ratio if every sector were sheared at its own local rate, ``1 / sqrt(1 - e^2)``; ``e`` is the tilt over the cone angle."""
    return 1.0 / np.sqrt(1.0 - np.asarray(e, dtype=float) ** 2)


def tilt_pressure_amplitude(r, R, eta, omega, beta, e):
    """Amplitude ``A(r)`` of the pressure ``A sin(phi)`` in a slightly tilted cone and plate, ``(6 eta omega e / beta^2)(1 - (r/R)^k)``."""
    return 6.0 * eta * omega * e / beta**2 * (1.0 - (np.asarray(r, dtype=float) / R) ** TILT_EXPONENT)


def tilt_torque_factor(e, member="stationary"):
    """Newtonian shear torque over the ideal torque for a small tilt, to second order in ``e``.

    ``1 + e^2 / 2 -+ (3/2) (k / (3 + k)) e^2``: minus on the stationary surface, plus on the
    moving one; ``k = (sqrt(13) - 3) / 2``.
    """
    e = np.asarray(e, dtype=float)
    part = 1.5 * TILT_EXPONENT / (3.0 + TILT_EXPONENT) * e**2
    if member == "stationary":
        return 1.0 + 0.5 * e**2 - part
    if member == "moving":
        return 1.0 + 0.5 * e**2 + part
    raise ValueError("member is 'stationary' or 'moving'")
