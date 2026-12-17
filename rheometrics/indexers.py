"""Extensional indexers: fibre spinning, converging flow into an orifice, opposed nozzles, bubble collapse.

None of these flows has a uniform, constant extension rate.  The module has their working
equations, thin-filament models of a spun fibre (Newtonian with weight, inertia and
surface tension; Maxwell), the funnel estimates of the entrance pressure drop (Cogswell's
and Binding's kinematics in one functional), and the exact creeping flow of a Newtonian
liquid through an orifice in a thin wall (Sampson) as a reference.

Conventions: stress positive in tension; ``x`` runs along the fibre from the nozzle.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np


def _rk4(rhs, y0, x, substeps):
    y = np.array(y0, dtype=float)
    out = [y.copy()]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for k in range(len(x) - 1):
            h = (x[k + 1] - x[k]) / substeps
            for _ in range(substeps):
                k1 = rhs(y)
                k2 = rhs(y + 0.5 * h * k1)
                k3 = rhs(y + 0.5 * h * k2)
                k4 = rhs(y + h * k3)
                y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            out.append(y.copy())
    return np.array(out)


# ---------------------------------------------------------------------------------------
# Fibre spinning: working equations
# ---------------------------------------------------------------------------------------
def fibre_rate(x, radius, Q):
    """Local extension rate ``-(2 Q / (pi R^3)) dR/dx`` from a measured radius profile."""
    radius = np.asarray(radius, dtype=float)
    return -2.0 * Q / (math.pi * radius**3) * np.gradient(radius, np.asarray(x, dtype=float))


def fibre_apparent_rate(Q, R_end, L, R0=None):
    """Mean rate ``(v_L - v_0) / L``; without ``R0`` the common form ``Q / (pi R_L^2 L)``."""
    rate = Q / (math.pi * R_end**2 * L)
    return rate if R0 is None else rate - Q / (math.pi * R0**2 * L)


def fibre_strain(R0, R_end):
    """Hencky strain of an element drawn from ``R0`` to ``R_end``, ``ln(R0^2 / R_end^2)``."""
    return 2.0 * np.log(R0 / np.asarray(R_end, dtype=float))


def fibre_radius_constant_rate(x, R0, R_end, L):
    """Radius profile of a fibre whose velocity rises linearly from the nozzle to ``L``."""
    x = np.asarray(x, dtype=float)
    return 1.0 / np.sqrt(1.0 / R0**2 + (1.0 / R_end**2 - 1.0 / R0**2) * x / L)


def fibre_apparent_viscosity(f, L, Q):
    """Apparent extensional viscosity ``f L / Q`` of the simple analysis (stress ``f / (pi R_L^2)``, rate ``Q / (pi R_L^2 L)``)."""
    return np.asarray(f, dtype=float) * L / Q


def fibre_stress(x, radius, Q, f_nozzle, rho=0.0, g=9.81, gamma=0.0):
    """Tensile stress along a fibre spun downwards, from the tension at the nozzle.

    ``sigma = [f + rho Q (v - v0) - rho g int_0^x pi R^2 dx'] / (pi R^2) - gamma / R``:
    the momentum taken up by the liquid adds to the tension, the weight carried above ``x``
    and the surface tension are subtracted.
    """
    x = np.asarray(x, dtype=float)
    radius = np.asarray(radius, dtype=float)
    area = math.pi * radius**2
    v = Q / area
    weight = rho * g * np.concatenate(([0.0], np.cumsum(0.5 * (area[1:] + area[:-1]) * np.diff(x))))
    return (f_nozzle + rho * Q * (v - v[0]) - weight) / area - gamma / radius


# ---------------------------------------------------------------------------------------
# Fibre spinning: thin-filament models
# ---------------------------------------------------------------------------------------
def newtonian_fibre_velocity(x, v0, draw_ratio, L):
    """Velocity ``v0 D^(x/L)`` of a Newtonian fibre without weight, inertia and surface tension."""
    return v0 * draw_ratio ** (np.asarray(x, dtype=float) / L)


def newtonian_fibre_force(eta, Q, draw_ratio, L):
    """Tension ``3 eta Q ln(D) / L`` of the same fibre."""
    return 3.0 * eta * Q * math.log(draw_ratio) / L


def spin_newtonian(x, f_nozzle, eta, Q, v0, rho=0.0, g=9.81, gamma=0.0, substeps=4):
    """Velocity and tension ``(v, F)`` along a Newtonian fibre spun downwards.

    ``F = 3 eta Q v'/v + gamma sqrt(pi Q / v)`` and ``dF/dx = rho Q v' - rho g Q / v``,
    integrated from the nozzle with the fourth-order Runge-Kutta method in ``ln v``.
    Returns ``None`` if the tension cannot carry the fibre (the velocity would fall), and
    an infinite velocity if the fibre is drawn without limit.
    """
    def rhs(y):
        v = math.exp(min(max(y[0], -50.0), 50.0))
        dlnv = (y[1] - gamma * math.sqrt(math.pi * Q / v)) / (3.0 * eta * Q)
        return np.array([dlnv, rho * Q * v * dlnv - rho * g * Q / v])

    out = _rk4(rhs, [math.log(v0), f_nozzle], np.asarray(x, dtype=float), substeps)
    if not np.all(np.isfinite(out)) or np.any(out[:, 0] > 50.0):      # drawn without limit
        return np.full(out.shape[0], np.inf), out[:, 1]
    if np.any(np.diff(out[:, 0]) < 0.0):
        return None
    return np.exp(out[:, 0]), out[:, 1]


def spin_maxwell(x, f, G, lam, Q, v0, trr0=0.0, substeps=4):
    """``(v, tau_xx, tau_rr)`` along a fibre of an upper-convected Maxwell liquid under the tension ``f``.

    No weight, inertia or surface tension: ``tau_xx - tau_rr = f v / Q``.  The radial
    polymer stress at the nozzle, ``trr0``, carries the history of the liquid in the die.
    ``dv/dx = (tau_xx - tau_rr) / (lam (3 G + tau_xx + 2 tau_rr))``.
    """
    def rhs(y):
        v, txx, trr = math.exp(min(max(y[0], -50.0), 50.0)) if math.isfinite(y[0]) else math.inf, y[1], y[2]
        dv = (txx - trr) / (lam * (3.0 * G + txx + 2.0 * trr))
        return np.array([dv / v, (2.0 * G * lam * dv + 2.0 * lam * dv * txx - txx) / (lam * v),
                         (-G * lam * dv - lam * dv * trr - trr) / (lam * v)])

    out = _rk4(rhs, [math.log(v0), f * v0 / Q + trr0, trr0], np.asarray(x, dtype=float), substeps)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.exp(out[:, 0]), out[:, 1], out[:, 2]


def draw_force(draw_ratio, velocity_of_force, lower, upper, iterations=60):
    """Tension that gives the draw ratio: bisection on ``ln f`` between ``lower`` and ``upper``.

    ``velocity_of_force(f)`` returns the ratio ``v_L / v_0`` or ``None``.  Returns ``None``
    if the draw ratio is not reached at ``upper``.
    """
    def miss(f):
        d = velocity_of_force(f)
        return -1.0 if d is None else d - draw_ratio

    if miss(upper) < 0.0:
        return None
    lo, hi = lower, upper
    for _ in range(iterations):
        mid = math.sqrt(lo * hi)
        if miss(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return hi


def newtonian_draw_force(draw_ratio, x, eta, Q, v0, rho=0.0, g=9.81, gamma=0.0):
    """Tension at the nozzle that draws a Newtonian fibre with weight, inertia and surface tension to the draw ratio."""
    x = np.asarray(x, dtype=float)

    def ratio(f):
        out = spin_newtonian(x, f, eta, Q, v0, rho, g, gamma)
        return None if out is None else out[0][-1] / v0

    f = 0.5 * newtonian_fibre_force(eta, Q, draw_ratio, x[-1])
    lower = f
    for _ in range(200):
        d = ratio(f)
        if d is not None and d > draw_ratio:
            return draw_force(draw_ratio, ratio, lower, f)
        lower, f = f, 1.3 * f
    return None


def maxwell_draw_limit(deborah):
    """Largest draw ratio ``1 + 1/De`` of a Maxwell fibre with ``De = lam v0 / L`` (rate limited to ``1/lam``)."""
    return 1.0 + 1.0 / np.asarray(deborah, dtype=float)


# ---------------------------------------------------------------------------------------
# Converging flow into an orifice
# ---------------------------------------------------------------------------------------
def sink_rate(Q, R0, half_angle):
    """Extension rate at the orifice for sink flow in a cone, ``Q sin^3(phi) / (pi R0^3 (1 - cos(phi)))``."""
    return Q * math.sin(half_angle) ** 3 / (math.pi * R0**3 * (1.0 - math.cos(half_angle)))


def cogswell(dp, tau_w, gamma_a, n, planar=False):
    """``(stress, rate, viscosity)`` at the orifice from the entrance pressure drop (Cogswell's analysis).

    Axisymmetric: stress ``3 (n + 1) dp / 8``, rate ``4 tau_w gamma_a / (3 (n + 1) dp)``.
    Planar: stress ``(n + 1) dp / 2``, rate ``2 tau_w gamma_a / (3 (n + 1) dp)``.
    """
    dp = np.asarray(dp, dtype=float)
    if planar:
        stress = 0.5 * (n + 1.0) * dp
        rate = tau_w * gamma_a / (3.0 * stress)
    else:
        stress = 0.375 * (n + 1.0) * dp
        rate = tau_w * gamma_a / (2.0 * stress)
    return stress, rate, stress / rate


def funnel_integral(n, t, points=400):
    """``int_0^1 |2 - ((3n + 1)/n) s^(1 + 1/n)|^(t + 1) s ds`` of the developed power-law profile."""
    xg, wg = np.polynomial.legendre.leggauss(points)
    s = 0.5 * (xg + 1.0)
    return float(np.sum(0.5 * wg * np.abs(2.0 - (3.0 * n + 1.0) / n * s ** (1.0 + 1.0 / n)) ** (t + 1.0) * s))


def funnel_coefficients(Q, K, n, l, t, profile=True):
    """``(A, B)`` of the pressure gradient ``A R^(-3n-1) + B |R'|^(t+1) R^(-3t-1)`` in a funnel ``R(z)``.

    Shear viscosity ``K rate^(n-1)``, extensional viscosity ``l rate^(t-1)``.  ``A`` is the
    developed tube flow.  ``B`` is the extensional dissipation over the flow rate, with the
    extension rate of the developed profile (``profile=True``, Binding's kinematics) or of
    the mean velocity (``profile=False``, Cogswell's).
    """
    a = 2.0 * K * ((3.0 * n + 1.0) * Q / (math.pi * n)) ** n
    if profile:
        b = l * (Q / math.pi) ** (t + 1.0) * ((3.0 * n + 1.0) / (n + 1.0)) ** (t + 1.0) * 2.0 * math.pi * funnel_integral(n, t) / Q
    else:
        b = l * (2.0 * Q / math.pi) ** (t + 1.0) * math.pi / Q
    return a, b


def funnel_pressure_drop(Q, R0, K, n, l, t, contraction=0.0, profile=True):
    """Least pressure drop of a funnel that narrows from ``R0 / contraction`` to ``R0``.

    ``(1 + 1/t) A^(t/(t+1)) (t B)^(1/(t+1)) R0^(-e) (1 - contraction^e) / e`` with
    ``e = 3 t (n + 1) / (t + 1)``.
    """
    a, b = funnel_coefficients(Q, K, n, l, t, profile)
    e = 3.0 * t * (n + 1.0) / (t + 1.0)
    return (1.0 + 1.0 / t) * a ** (t / (t + 1.0)) * (t * b) ** (1.0 / (t + 1.0)) * R0 ** (-e) * (1.0 - contraction**e) / e


def funnel_slope(R, Q, K, n, l, t, profile=True):
    """Slope ``|dR/dz|`` of the funnel of least pressure drop at the radius ``R``."""
    a, b = funnel_coefficients(Q, K, n, l, t, profile)
    return (a / (t * b)) ** (1.0 / (t + 1.0)) * np.asarray(R, dtype=float) ** (3.0 * (t - n) / (t + 1.0))


def funnel_pressure_drop_numerical(Q, R0, K, n, l, t, contraction, profile=True, points=200):
    """The same pressure drop by minimising the integrand over the slope at each radius numerically."""
    a, b = funnel_coefficients(Q, K, n, l, t, profile)
    xg, wg = np.polynomial.legendre.leggauss(points)
    lo, hi = math.log(R0), math.log(R0 / contraction)
    u = 0.5 * (hi - lo) * (xg + 1.0) + lo
    w = 0.5 * (hi - lo) * wg
    total = 0.0
    golden = 0.5 * (math.sqrt(5.0) - 1.0)
    for uk, wk in zip(u, w):
        R = math.exp(uk)
        cost = lambda q: a * R ** (-3.0 * n - 1.0) * math.exp(-q) + b * math.exp(t * q) * R ** (-3.0 * t - 1.0)
        q_lo, q_hi = -40.0, 40.0                             # q = ln |R'|
        c, d = q_hi - golden * (q_hi - q_lo), q_lo + golden * (q_hi - q_lo)
        for _ in range(120):
            if cost(c) < cost(d):
                q_hi = d
            else:
                q_lo = c
            c, d = q_hi - golden * (q_hi - q_lo), q_lo + golden * (q_hi - q_lo)
        total += wk * R * cost(0.5 * (q_lo + q_hi))
    return total


def funnel_invert(gamma_a, dp, K, n, R0, profile=True):
    """Fit ``(l, t)`` of a power-law extensional viscosity to entrance pressure drops (no contraction-ratio term).

    The slope of ``ln dp`` against ``ln gamma_a`` is ``t (n + 1) / (t + 1)``; ``l`` follows
    from the level.
    """
    gamma_a = np.asarray(gamma_a, dtype=float)
    dp = np.asarray(dp, dtype=float)
    slope, _ = np.polyfit(np.log(gamma_a), np.log(dp), 1)
    t = slope / (n + 1.0 - slope)
    Q = gamma_a * math.pi * R0**3 / 4.0
    unit = np.array([funnel_pressure_drop(q, R0, K, n, 1.0, t, profile=profile) for q in Q])
    l = float(np.exp(np.mean(np.log(dp / unit))) ** (t + 1.0))
    return l, float(t)


# ---------------------------------------------------------------------------------------
# Newtonian creeping flow through an orifice in a thin wall (Sampson)
# ---------------------------------------------------------------------------------------
def sampson_pressure_drop(eta, Q, R):
    """Pressure difference ``3 eta Q / R^3`` between the two reservoirs."""
    return 3.0 * eta * Q / R**3


def sampson_speed(lam, zeta):
    """Speed over ``Q / R^2`` in oblate spheroidal coordinates, ``3 zeta^2 / (2 pi sqrt((1 + lam^2)(lam^2 + zeta^2)))``.

    ``z = R lam zeta``, ``r = R sqrt((1 + lam^2)(1 - zeta^2))``; the stream function is
    ``-(Q / 2 pi) zeta^3`` and the liquid moves along the hyperboloids ``zeta = const``.
    """
    lam = np.asarray(lam, dtype=float)
    zeta = np.asarray(zeta, dtype=float)
    return 3.0 * zeta**2 / (2.0 * math.pi * np.sqrt((1.0 + lam**2) * (lam**2 + zeta**2)))


def sampson_dissipation(points=200):
    """Dissipation on one side of the wall over ``eta Q^2 / R^3``, by quadrature of the squared vorticity.

    The vorticity is ``3 Q zeta sqrt(1 - zeta^2) / (pi R^3 (lam^2 + zeta^2) sqrt(1 + lam^2))``
    and the volume element ``2 pi R^3 (lam^2 + zeta^2) dlam dzeta``.  The exact value is 3/2,
    half of the pressure difference times the flow rate.
    """
    xg, wg = np.polynomial.legendre.leggauss(points)
    zeta = 0.5 * (xg + 1.0)
    wz = 0.5 * wg
    theta = 0.25 * math.pi * (xg + 1.0)                      # lam = tan(theta)
    wt = 0.25 * math.pi * wg
    lam = np.tan(theta)[:, None]
    z = zeta[None, :]
    omega2 = 9.0 * z**2 * (1.0 - z**2) / (math.pi**2 * (lam**2 + z**2) ** 2 * (1.0 + lam**2))
    volume = 2.0 * math.pi * (lam**2 + z**2) * (1.0 + lam**2)  # dlam = (1 + lam^2) dtheta
    return float(np.sum(wt[:, None] * wz[None, :] * omega2 * volume))


def sampson_residual(lam, zeta, h=1e-2):
    """``E^2(E^2 psi)`` over the size of its terms at a point, by finite differences (zero for creeping flow)."""
    def e2psi(a, b):
        return -6.0 * b * (1.0 - b**2) / (a**2 + b**2)       # E^2 of -zeta^3, times R^2 2 pi / Q

    def e2(f, a, b):
        faa = (f(a + h, b) - 2.0 * f(a, b) + f(a - h, b)) / h**2
        fbb = (f(a, b + h) - 2.0 * f(a, b) + f(a, b - h)) / h**2
        fa = (f(a + h, b) - f(a - h, b)) / (2.0 * h)
        return ((1.0 + a**2) * faa + (1.0 - b**2) * fbb) / (a**2 + b**2), abs((1.0 + a**2) * faa) + abs((1.0 - b**2) * fbb) + abs(fa)

    value, scale = e2(e2psi, lam, zeta)
    return abs(value) / (scale / (lam**2 + zeta**2))


# ---------------------------------------------------------------------------------------
# Opposed nozzles and bubble collapse
# ---------------------------------------------------------------------------------------
def nozzle_rate(Q, R, d):
    """Nominal extension rate ``2 Q / (pi R^2 d)`` between nozzles of radius ``R`` a distance ``d`` apart (``Q`` per nozzle)."""
    return 2.0 * np.asarray(Q, dtype=float) / (math.pi * R**2 * d)


def nozzle_stress(torque, arm, R):
    """Nominal tensile stress, the force ``torque / arm`` on a nozzle over its cross-section."""
    return np.asarray(torque, dtype=float) / (arm * math.pi * R**2)


def stagnation_strain_fraction(strain):
    """Fraction of the flow through an ideal stagnation region that receives more than ``strain``: ``exp(-strain)``."""
    return np.exp(-np.asarray(strain, dtype=float))


def bubble_radius_newtonian(t, R0, overpressure, eta, gamma=0.0):
    """Radius of a bubble that collapses in a Newtonian liquid without inertia.

    ``overpressure`` is the pressure far away minus the pressure in the bubble;
    ``4 eta dR/dt = -(overpressure R + 2 gamma)``.
    """
    shift = 2.0 * gamma / overpressure
    return np.maximum((R0 + shift) * np.exp(-overpressure * np.asarray(t, dtype=float) / (4.0 * eta)) - shift, 0.0)


def bubble_apparent_viscosity(R, dRdt, overpressure, gamma=0.0):
    """Apparent uniaxial viscosity ``3 (overpressure + 2 gamma / R) R / (4 (-dR/dt))``, equal to ``3 eta`` for a Newtonian liquid."""
    R = np.asarray(R, dtype=float)
    return 3.0 * (overpressure + 2.0 * gamma / R) * R / (4.0 * (-np.asarray(dRdt, dtype=float)))
