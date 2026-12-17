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
    t_arr = np.asarray(t, dtype=float)
    if np.any(~np.isfinite(t_arr)) or np.any(t_arr < 0.0):
        raise ValueError("t must be finite and non-negative")
    if not (
        math.isfinite(H0)
        and H0 > 0
        and math.isfinite(f)
        and f >= 0
        and math.isfinite(R)
        and R > 0
        and math.isfinite(eta)
        and eta > 0
    ):
        raise ValueError("H0, R, eta must be positive finite numbers and f non-negative finite")
    return H0 / np.sqrt(1.0 + 4.0 * f * H0**2 * t_arr / (3.0 * math.pi * R**4 * eta))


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
    t_arr = np.asarray(t, dtype=float)
    if np.any(~np.isfinite(t_arr)) or np.any(t_arr < 0.0):
        raise ValueError("t must be finite and non-negative")
    if not (
        math.isfinite(H0)
        and H0 > 0
        and math.isfinite(f)
        and f >= 0
        and math.isfinite(R)
        and R > 0
        and math.isfinite(m)
        and m > 0
        and math.isfinite(n)
        and n > 0
    ):
        raise ValueError("H0, R, m, n must be positive finite numbers and f non-negative finite")
    if f == 0.0:
        return float(H0) if np.ndim(t) == 0 else np.full_like(t_arr, float(H0), dtype=float)
    p = 1.0 + 1.0 / n
    log_A = (math.log(f * (n + 3.0) / (2.0 * math.pi * m)) - (n + 3.0) * math.log(R)) / n + math.log(n / (2.0 * n + 1.0))
    pos = t_arr > 0.0
    safe_t = np.where(pos, t_arr, 1.0)
    log_term = math.log(p) + log_A + p * math.log(H0) + np.log(safe_t)
    out = np.where(pos, H0 * np.exp(-np.logaddexp(0.0, log_term) / p), float(H0))
    return float(out) if np.ndim(t) == 0 else out


def edge_apparent_rate(R, H, closing_rate):
    """Apparent (slit) wall shear rate at the rim, ``3 R (-dH/dt) / H^2``."""
    return 3.0 * R * np.asarray(closing_rate, dtype=float) / np.asarray(H, dtype=float) ** 2


def force_general(R, H, closing_rate, stress_of_apparent_rate, n_quad=64):
    """Force for a liquid whose slit wall stress is ``stress_of_apparent_rate(apparent rate)``.

    ``f = (2 pi R^3 / H) int_0^1 x^2 tau_w(g_R x) dx`` with ``g_R`` the apparent rate at the rim.
    """
    if not (math.isfinite(R) and R > 0.0):
        raise ValueError("R must be positive and finite")
    H_arr = np.asarray(H, dtype=float)
    if np.any(~np.isfinite(H_arr)) or np.any(H_arr <= 0.0):
        raise ValueError("H must be positive and finite")
    g = np.atleast_1d(edge_apparent_rate(R, H_arr, closing_rate))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    integral = np.array([np.sum(x**2 * stress_of_apparent_rate(gi * x) * w) for gi in g.ravel()]).reshape(g.shape)
    return 2.0 * math.pi * R**3 / np.atleast_1d(H_arr) * integral


def closing_rate_general(f, R, H, stress_of_apparent_rate, rate_max=1.0):
    """Closing rate ``-dH/dt`` at the force ``f`` and gap ``H``, by bisection in the logarithm of the rate."""
    if not (math.isfinite(f) and f > 0.0 and math.isfinite(R) and R > 0.0 and math.isfinite(H) and H > 0.0 and math.isfinite(rate_max) and rate_max > 0.0):
        raise ValueError("f, R, H and rate_max must be positive and finite")
    lo, hi = 1e-30, rate_max
    if force_general(R, H, lo, stress_of_apparent_rate)[0] > f:
        raise ValueError("the force is below the minimum force on the bracket")
    for _ in range(300):
        if force_general(R, H, hi, stress_of_apparent_rate)[0] >= f:
            break
        hi *= 10.0
    else:
        raise ValueError("closing_rate_general could not bracket the force f")
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if force_general(R, H, mid, stress_of_apparent_rate)[0] < f:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    return math.sqrt(lo * hi)


def force_function(g, stress_of_apparent_rate, n_quad=64):
    """``Phi(g) = int_0^1 x^2 tau_w(g x) dx``, so that ``f H / (2 pi R^3) = Phi(g_R)``."""
    g = np.atleast_1d(np.asarray(g, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    out = (x[None, :] ** 2 * stress_of_apparent_rate(g.ravel()[:, None] * x[None, :]) * w[None, :]).sum(axis=1)
    return out.reshape(g.shape)


def simulate_constant_force(f, R, H0, t, stress_of_apparent_rate, g_range=(1e-8, 1e8), n_table=801):
    """Gap against time under a constant force, by the classical Runge-Kutta method on ``ln H``.

    The force function is tabulated once on a logarithmic grid of apparent rates and
    inverted by interpolation, followed by three Newton steps on the quadrature itself.  ``t`` is an increasing array starting at zero.
    Returns ``(H, closing rate)`` at the times ``t``.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2 or np.any(~np.isfinite(t)) or t[0] != 0.0 or np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be finite, strictly increasing and start at 0")
    if not (math.isfinite(f) and f > 0.0 and math.isfinite(R) and R > 0.0 and math.isfinite(H0) and H0 > 0.0):
        raise ValueError("f, R and H0 must be positive and finite")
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
    if not (math.isfinite(R) and R > 0.0):
        raise ValueError("R must be positive and finite")
    H, rate = np.asarray(H, dtype=float), np.asarray(closing_rate, dtype=float)
    f_arr = np.asarray(f, dtype=float)
    if (
        H.ndim != 1
        or rate.ndim != 1
        or H.size != rate.size
        or H.size < 3
        or (f_arr.ndim != 0 and f_arr.shape != H.shape)
        or np.any(~np.isfinite(H))
        or np.any(~np.isfinite(rate))
        or np.any(~np.isfinite(f_arr))
        or np.any(H <= 0.0)
        or np.any(rate <= 0.0)
        or np.any(f_arr <= 0.0)
    ):
        raise ValueError("at least three finite positive points for H, closing_rate and matching f are needed")
    g = edge_apparent_rate(R, H, rate)
    phi = f_arr * H / (2.0 * math.pi * R**3)
    order = np.argsort(g)
    g, phi = g[order], phi[order]
    if np.any(np.diff(g) <= 0.0):
        raise ValueError("apparent shear rates must be strictly distinct")
    tau = phi * (3.0 + np.gradient(np.log(phi), np.log(g), edge_order=2))
    true_rate = g * (2.0 + np.gradient(np.log(g), np.log(tau), edge_order=2)) / 3.0
    return true_rate, tau / true_rate, g, tau


def power_law_index_from_squeeze(H, closing_rate):
    """Power-law index from a constant-force run: ``1/n = d ln(-dH/dt) / d ln H - 2``."""
    H_arr, rate_arr = np.asarray(H, dtype=float), np.asarray(closing_rate, dtype=float)
    diffs = np.diff(H_arr)
    if (
        H_arr.ndim != 1
        or rate_arr.ndim != 1
        or H_arr.size != rate_arr.size
        or H_arr.size < 3
        or np.any(~np.isfinite(H_arr))
        or np.any(~np.isfinite(rate_arr))
        or np.any(H_arr <= 0.0)
        or np.any(rate_arr <= 0.0)
        or not (np.all(diffs > 0.0) or np.all(diffs < 0.0))
    ):
        raise ValueError("at least three finite positive points with strictly monotone H are needed")
    slope = np.gradient(np.log(rate_arr), np.log(H_arr), edge_order=2)
    if np.any(slope == 2.0):
        raise ValueError("d ln(-dH/dt) / d ln H equals 2: power-law index is undefined")
    return 1.0 / (slope - 2.0)


def reynolds_number(rho, H, closing_rate, eta):
    """Squeeze Reynolds number ``rho H (-dH/dt) / eta``."""
    return rho * np.asarray(H, dtype=float) * np.asarray(closing_rate, dtype=float) / eta
