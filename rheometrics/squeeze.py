"""Squeezing flow between parallel disks filled with liquid.

Two disks of radius ``R`` approach each other; the gap ``H`` closes at the rate
``-dH/dt`` under the force ``f``.  In the lubrication approximation (``H << R``) the liquid
at each radius flows outwards as in a slit, with an apparent shear rate that grows in
proportion to the radius.  The force is then an integral over the flow curve, as the
torque of parallel disks is.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np


def stefan_force(eta, R, H, closing_rate):
    """Force on the disks for a Newtonian liquid, ``3 pi eta R^4 (-dH/dt) / (2 H^3)``."""
    return 3.0 * math.pi * eta * R**4 * np.asarray(closing_rate, dtype=float) / (2.0 * np.asarray(H, dtype=float) ** 3)


def stefan_thickness(t, H0, f, R, eta):
    """Gap under a constant force for a Newtonian liquid, ``H0 / sqrt(1 + 4 f H0^2 t / (3 pi R^4 eta))``."""
    return H0 / np.sqrt(1.0 + 4.0 * f * H0**2 * np.asarray(t, dtype=float) / (3.0 * math.pi * R**4 * eta))


def constant_volume_force(eta, V, H, closing_rate, extension=True):
    """Force for a sample of volume ``V`` smaller than the plates (radius ``sqrt(V / (pi H))``).

    Lubrication term ``3 eta V^2 (-dH/dt) / (2 pi H^5)``; with ``extension`` the force of
    a freely slipping cylinder, ``3 eta V (-dH/dt) / H^2``, is added.
    """
    H, rate = np.asarray(H, dtype=float), np.asarray(closing_rate, dtype=float)
    force = 3.0 * eta * V**2 * rate / (2.0 * math.pi * H**5)
    return force + 3.0 * eta * V * rate / H**2 if extension else force


def power_law_force(m, n, R, H, closing_rate):
    """Force for a power-law liquid, ``2 pi m R^(n+3) ((2n+1)/n)^n (-dH/dt)^n / ((n+3) H^(2n+1))``."""
    H, rate = np.asarray(H, dtype=float), np.asarray(closing_rate, dtype=float)
    return 2.0 * math.pi * m * R ** (n + 3.0) * ((2.0 * n + 1.0) / n) ** n * rate**n / ((n + 3.0) * H ** (2.0 * n + 1.0))


def power_law_thickness(t, H0, f, R, m, n):
    """Gap under a constant force for a power-law liquid, in closed form."""
    A = (f * (n + 3.0) / (2.0 * math.pi * m * R ** (n + 3.0))) ** (1.0 / n) * n / (2.0 * n + 1.0)
    p = 1.0 + 1.0 / n
    return (H0 ** (-p) + p * A * np.asarray(t, dtype=float)) ** (-1.0 / p)


def edge_apparent_rate(R, H, closing_rate):
    """Apparent (slit) wall shear rate at the rim, ``3 R (-dH/dt) / H^2``."""
    return 3.0 * R * np.asarray(closing_rate, dtype=float) / np.asarray(H, dtype=float) ** 2


def force_general(R, H, closing_rate, stress_of_apparent_rate, n_quad=64):
    """Force for a liquid whose slit wall stress is ``stress_of_apparent_rate(apparent rate)``.

    ``f = (2 pi R^3 / H) int_0^1 x^2 tau_w(g_R x) dx`` with ``g_R`` the apparent rate at the rim.
    """
    g = np.atleast_1d(edge_apparent_rate(R, H, closing_rate))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    integral = np.array([np.sum(x**2 * stress_of_apparent_rate(gi * x) * w) for gi in g])
    return 2.0 * math.pi * R**3 / np.atleast_1d(np.asarray(H, dtype=float)) * integral


def closing_rate_general(f, R, H, stress_of_apparent_rate, rate_max=1.0):
    """Closing rate ``-dH/dt`` at the force ``f`` and gap ``H``, by bisection in the logarithm of the rate."""
    lo, hi = 1e-30, rate_max
    while force_general(R, H, hi, stress_of_apparent_rate)[0] < f:
        hi *= 10.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if force_general(R, H, mid, stress_of_apparent_rate)[0] < f:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def force_function(g, stress_of_apparent_rate, n_quad=64):
    """``Phi(g) = int_0^1 x^2 tau_w(g x) dx``, so that ``f H / (2 pi R^3) = Phi(g_R)``."""
    g = np.atleast_1d(np.asarray(g, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    return (x[None, :] ** 2 * stress_of_apparent_rate(g[:, None] * x[None, :]) * w[None, :]).sum(axis=1)


def simulate_constant_force(f, R, H0, t, stress_of_apparent_rate, g_range=(1e-8, 1e8), n_table=801):
    """Gap against time under a constant force, by the classical Runge-Kutta method on ``ln H``.

    The force function is tabulated once on a logarithmic grid of apparent rates and
    inverted by interpolation, followed by three Newton steps on the quadrature itself.  ``t`` is an increasing array starting at zero.
    Returns ``(H, closing rate)`` at the times ``t``.
    """
    t = np.asarray(t, dtype=float)
    log_g = np.linspace(math.log(g_range[0]), math.log(g_range[1]), n_table)
    log_phi = np.log(force_function(np.exp(log_g), stress_of_apparent_rate))

    def closing(H):
        target = math.log(f * H / (2.0 * math.pi * R**3))
        if not log_phi[0] < target < log_phi[-1]:
            raise ValueError("the apparent rate leaves the tabulated range")
        lg = float(np.interp(target, log_phi, log_g))
        k = min(max(int(np.searchsorted(log_g, lg)), 1), n_table - 1)
        slope = (log_phi[k] - log_phi[k - 1]) / (log_g[k] - log_g[k - 1])
        for _ in range(3):                           # polish the interpolated value with the quadrature itself
            lg += (target - math.log(force_function(math.exp(lg), stress_of_apparent_rate)[0])) / slope
        return math.exp(lg) * H**2 / (3.0 * R)

    def rhs(logH):
        H = math.exp(logH)
        return -closing(H) / H

    logH = np.empty_like(t)
    logH[0] = math.log(H0)
    for i in range(t.size - 1):
        dt = t[i + 1] - t[i]
        k1 = rhs(logH[i])
        k2 = rhs(logH[i] + 0.5 * dt * k1)
        k3 = rhs(logH[i] + 0.5 * dt * k2)
        k4 = rhs(logH[i] + dt * k3)
        logH[i + 1] = logH[i] + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    H = np.exp(logH)
    return H, np.array([closing(h) for h in H])


def edge_stress(f, R, H, slope):
    """Slit wall stress at the rim, ``f H (3 + slope) / (2 pi R^3)``, ``slope = d ln(f H) / d ln g_R``."""
    return f * np.asarray(H, dtype=float) * (3.0 + np.asarray(slope, dtype=float)) / (2.0 * math.pi * R**3)


def flow_curve_from_squeeze(f, R, H, closing_rate):
    """Shear rate and viscosity at the rim from a squeezing run, for any liquid without memory.

    Two derivatives are taken: the first gives the wall stress at the rim from the force
    function ``f H / (2 pi R^3)`` against the apparent rate, the second converts the
    apparent rate to the true wall rate as in a slit.  ``f`` may be a constant or an array.
    """
    H, rate = np.asarray(H, dtype=float), np.asarray(closing_rate, dtype=float)
    g = edge_apparent_rate(R, H, rate)
    phi = np.asarray(f, dtype=float) * H / (2.0 * math.pi * R**3)
    order = np.argsort(g)
    g, phi = g[order], phi[order]
    tau = phi * (3.0 + np.gradient(np.log(phi), np.log(g), edge_order=2))
    true_rate = g * (2.0 + np.gradient(np.log(g), np.log(tau), edge_order=2)) / 3.0
    return true_rate, tau / true_rate, g, tau


def power_law_index_from_squeeze(H, closing_rate):
    """Power-law index from a constant-force run: ``1/n = d ln(-dH/dt) / d ln H - 2``."""
    slope = np.gradient(np.log(np.asarray(closing_rate, dtype=float)), np.log(np.asarray(H, dtype=float)), edge_order=2)
    return 1.0 / (slope - 2.0)


def reynolds_number(rho, H, closing_rate, eta):
    """Squeeze Reynolds number ``rho H (-dH/dt) / eta``."""
    return rho * np.asarray(H, dtype=float) * np.asarray(closing_rate, dtype=float) / eta
