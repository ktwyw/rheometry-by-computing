"""The capillary rheometer: a flow curve from pressure drop and flow rate.

A liquid is pushed at the volume flow rate ``Q`` through a tube of radius ``R`` and length
``L`` by the pressure drop ``dp``.  The shear stress is linear in the radius whatever the
liquid, so the stress at the wall is known; the shear rate at the wall follows from the
flow rate and its derivative.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

#: Fraction of the apparent wall shear rate at which the true viscosity equals the apparent one
#: (single-point method of Schuemmer and Worthoff, 1978).
SINGLE_POINT_FRACTION = 0.83
#: End correction of a Newtonian liquid in creeping flow, in radii: ``3 pi / 8``
#: (Sampson's orifice resistance added to Poiseuille's; literature value, not recomputed here).
NEWTONIAN_END_CORRECTION = 3.0 * math.pi / 8.0
#: Largest fixed-pressure heating parameter with a steady developed state, Eq. (7.19).
LAMBDA_MAX = 8.0


def wall_stress(dp, R, L, end_correction=0.0):
    """Wall shear stress ``dp R / (2 (L + e R))`` with the end correction ``e`` in radii."""
    if not (math.isfinite(R) and R > 0 and math.isfinite(L) and L > 0):
        raise ValueError("R and L must be positive and finite")
    denom = L + end_correction * R
    if not (math.isfinite(denom) and denom > 0):
        raise ValueError("L + end_correction * R must be positive and finite")
    return np.asarray(dp, dtype=float) * R / (2.0 * denom)


def apparent_rate(Q, R):
    """Apparent (Newtonian) wall shear rate ``4 Q / (pi R^3)``."""
    if not (math.isfinite(R) and R > 0):
        raise ValueError("R must be positive and finite")
    return 4.0 * np.asarray(Q, dtype=float) / (math.pi * R**3)


def wall_rate(rate_a, slope):
    """True wall shear rate ``rate_a (3 + slope) / 4`` with ``slope = d ln rate_a / d ln tau_w``."""
    return np.asarray(rate_a, dtype=float) * (3.0 + np.asarray(slope, dtype=float)) / 4.0


def power_law_factor(n):
    """Ratio of the true to the apparent wall shear rate of a power-law liquid, ``(3n + 1)/(4n)``."""
    n = np.asarray(n, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n <= 0):
        raise ValueError("n must be positive and finite")
    return (3.0 * n + 1.0) / (4.0 * n)


def log_slope(tau_w, rate_a):
    """``d ln rate_a / d ln tau_w`` of capillary data by second-order differences."""
    tau_w, rate_a = np.asarray(tau_w, dtype=float), np.asarray(rate_a, dtype=float)
    if (
        tau_w.ndim != 1
        or rate_a.ndim != 1
        or tau_w.size != rate_a.size
        or tau_w.size < 3
        or np.any(~np.isfinite(tau_w))
        or np.any(~np.isfinite(rate_a))
        or np.any(tau_w <= 0)
        or np.any(np.diff(tau_w) <= 0)
        or np.any(rate_a <= 0)
    ):
        raise ValueError("at least three finite points with positive increasing stress and positive rate are needed")
    return np.gradient(np.log(rate_a), np.log(tau_w), edge_order=2)


def viscosity_from_data(tau_w, rate_a, method="derivative"):
    """Shear rate and viscosity from wall stress and apparent rate.

    ``"apparent"``     Newtonian formula, viscosity ``tau_w / rate_a`` at ``rate_a``;
    ``"derivative"``   Weissenberg-Rabinowitsch correction with the slope of the data;
    ``"single_point"`` apparent viscosity assigned to ``0.83 rate_a``.
    """
    tau_w, rate_a = np.asarray(tau_w, dtype=float), np.asarray(rate_a, dtype=float)
    if method == "apparent":
        return rate_a, tau_w / rate_a
    if method == "single_point":
        return SINGLE_POINT_FRACTION * rate_a, tau_w / rate_a
    if method == "derivative":
        rate = wall_rate(rate_a, log_slope(tau_w, rate_a))
        return rate, tau_w / rate
    raise ValueError("method must be 'apparent', 'derivative' or 'single_point'")


def apparent_rate_of_stress(tau_w, rate_of_stress, n_quad=64):
    """Apparent wall shear rate of a liquid with the flow curve ``rate_of_stress(tau)``.

    ``rate_a = (4 / tau_w^3) int_0^tau_w tau^2 rate(tau) d tau`` by Gauss-Legendre quadrature.
    """
    tau_w = np.atleast_1d(np.asarray(tau_w, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    out = 4.0 * (x**2 * rate_of_stress(tau_w.ravel()[:, None] * x[None, :]) * w).sum(axis=1)
    return out.reshape(tau_w.shape)


def ellis_apparent_rate(tau_w, eta0, tau_half, alpha):
    """Apparent wall shear rate of an Ellis liquid, in closed form."""
    tau_w = np.asarray(tau_w, dtype=float)
    safe = np.where(tau_w == 0.0, 1.0, np.abs(tau_w))
    out = np.where(tau_w == 0.0, 0.0, tau_w / eta0 * (1.0 + 4.0 / (alpha + 3.0) * (safe / tau_half) ** (alpha - 1.0))) + 0.0
    return float(out) + 0.0 if tau_w.ndim == 0 else out


def ellis_wall_stress(rate_a, eta0, tau_half, alpha):
    """Wall stress of an Ellis liquid at the apparent rate ``rate_a``, by bisection."""
    if not (math.isfinite(eta0) and eta0 > 0 and math.isfinite(tau_half) and tau_half > 0 and math.isfinite(alpha) and alpha > 0):
        raise ValueError("eta0, tau_half and alpha must be positive and finite")
    rate_a = np.atleast_1d(np.asarray(rate_a, dtype=float))
    if np.any(~np.isfinite(rate_a)) or np.any(rate_a < 0.0):
        raise ValueError("rate_a must be finite and non-negative")
    lo = np.zeros_like(rate_a)
    c_alpha = 4.0 / (alpha + 3.0)
    pos = rate_a > 0.0
    safe_r = np.where(pos, rate_a, 1.0)
    pl_bound = tau_half * (eta0 * safe_r / (c_alpha * tau_half)) ** (1.0 / alpha)
    hi = np.where(pos, np.maximum(np.minimum(eta0 * safe_r, pl_bound), 1e-300), 1e-300)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        with np.errstate(over="ignore"):
            low = ellis_apparent_rate(mid, eta0, tau_half, alpha) < rate_a
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        if np.all(hi - lo <= 1e-15 * np.maximum(hi, 1e-300)):
            break
    return np.where(rate_a == 0.0, 0.0, 0.5 * (lo + hi))


def crossover_radius(n):
    """Radius (over ``R``) at which the power-law and the Newtonian shear rates are equal."""
    n = np.asarray(n, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n <= 0.0):
        raise ValueError("n must be positive and finite")
    d = n - 1.0
    near = np.abs(d) < 1e-6
    safe_n = np.where(near, 0.5, n)
    x = (4.0 * safe_n / (3.0 * safe_n + 1.0)) ** (safe_n / (1.0 - safe_n))
    taylor = np.exp(-0.25 - d / 32.0 + 5.0 * d**2 / 192.0)
    return np.where(near, taylor, x)


def single_point_error(n, fraction=SINGLE_POINT_FRACTION):
    """Relative error of the single-point viscosity for a power-law liquid of index ``n``."""
    n = np.asarray(n, dtype=float)
    return power_law_factor(n) ** n * fraction ** (1.0 - n) - 1.0


def apparent_rate_with_slip(rate_no_slip, u_s, R):
    """Apparent wall shear rate with the slip velocity ``u_s`` at the wall, ``rate + 4 u_s / R``."""
    R = np.asarray(R, dtype=float)
    if np.any(~np.isfinite(R)) or np.any(R <= 0):
        raise ValueError("R must be positive and finite")
    return np.asarray(rate_no_slip, dtype=float) + 4.0 * np.asarray(u_s, dtype=float) / R


def mooney_fit(radii, rate_a):
    """Slip velocity and slip-free apparent rate from the apparent rates of several radii at one stress.

    Straight-line fit of ``rate_a`` against ``1/R``: the intercept is the slip-free apparent
    rate and the slope is ``4 u_s``.  Returns ``(rate_no_slip, u_s)``.
    """
    radii, rate_a = np.asarray(radii, dtype=float), np.asarray(rate_a, dtype=float)
    if (
        radii.ndim != 1
        or rate_a.ndim != 1
        or radii.size != rate_a.size
        or radii.size < 2
        or np.any(~np.isfinite(radii))
        or np.any(~np.isfinite(rate_a))
        or np.any(radii <= 0.0)
        or np.unique(radii).size < 2
    ):
        raise ValueError("at least two distinct positive finite radii and matching finite rates are needed")
    slope, intercept = np.polyfit(1.0 / radii, rate_a, 1)
    return intercept, slope / 4.0


def bagley_fit(length_over_radius, dp, order=1):
    """Wall stress and end correction from the pressure drops of dies of one radius at one flow rate.

    Fit of ``dp`` against ``L/R`` by a polynomial of the given order; the slope at
    ``L/R = 0`` is ``2 tau_w`` and the intercept ``dp_end = 2 tau_w e``.
    Returns ``(tau_w, e, dp_end)``.
    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be an integer >= 1")
    x, dp = np.asarray(length_over_radius, dtype=float), np.asarray(dp, dtype=float)
    if (
        x.ndim != 1
        or dp.ndim != 1
        or x.size != dp.size
        or x.size < order + 1
        or np.any(~np.isfinite(x))
        or np.any(~np.isfinite(dp))
        or np.unique(x).size < order + 1
    ):
        raise ValueError("at least order + 1 distinct finite dies and matching finite dp values are needed")
    c = np.polyfit(x, dp, order)
    tau_w, dp_end = c[-2] / 2.0, c[-1]
    if abs(tau_w) <= 1e-12 * max(float(np.max(np.abs(dp))), 1.0):
        raise ValueError("zero pressure-drop slope at L/R = 0: wall stress and end correction are undefined")
    return tau_w, dp_end / (2.0 * tau_w), dp_end


def pressure_drop_pressure_dependent(tau_w0, length_over_radius, b):
    """Pressure drop when the viscosity grows as ``exp(b p)``, outlet at zero pressure.

    ``dp = -ln(1 - 2 b tau_w0 L/R) / b`` with ``tau_w0`` the wall stress at zero pressure.
    """
    lr = np.asarray(length_over_radius, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    dp0 = 2.0 * np.asarray(tau_w0, dtype=float) * lr
    x = b_arr * dp0
    if np.any(~np.isfinite(x)) or np.any(x >= 1.0):
        raise ValueError("2 b tau_w0 L/R must be finite and below 1: the flow rate cannot be reached")
    zero = b_arr == 0.0
    safe_b = np.where(zero, 1.0, b_arr)
    safe_x = np.where(zero, 0.0, x)
    out = np.where(zero, dp0, -np.log1p(-safe_x) / safe_b)
    return float(out) if out.ndim == 0 else out


def kinetic_energy_factor(n=1.0):
    """Kinetic-energy flux of the developed power-law profile in units of ``rho v^2 / 2`` per volume."""
    n = np.asarray(n, dtype=float)
    return 3.0 * (3.0 * n + 1.0) ** 2 / ((2.0 * n + 1.0) * (5.0 * n + 3.0))


def reynolds_number(rate_a, R, rho, eta):
    """Reynolds number ``rho v 2R / eta`` with the mean velocity ``v = rate_a R / 4``."""
    return rho * np.asarray(rate_a, dtype=float) * R**2 / (2.0 * eta)


def nahme_number(eta, rate_a, R, beta, k):
    """Nahme number of the capillary, ``beta eta rate_a^2 R^2 / (4 k)``."""
    return beta * eta * np.asarray(rate_a, dtype=float) ** 2 * R**2 / (4.0 * k)


def graetz_length(L, R, rate_a, diffusivity):
    """Dimensionless length ``L kappa / (v R^2)`` with the mean velocity ``v = rate_a R / 4``."""
    return L * diffusivity / (np.asarray(rate_a, dtype=float) * R / 4.0 * R**2)


def heating_stress_ratio_developed(Na):
    """Wall stress over its isothermal value at a fixed flow rate, thermally developed flow.

    Newtonian liquid with the viscosity ``eta0 exp(-beta (T - T_w))`` and a wall at ``T_w``:
    ``1 / (1 + Na / 8)`` exactly.
    """
    Na = np.asarray(Na, dtype=float)
    if np.any(~np.isfinite(Na)) or np.any(Na < 0):
        raise ValueError("Na must be finite and non-negative")
    return 1.0 / (1.0 + Na / 8.0)


def heating_profile_developed(s, Na):
    """``beta (T - T_w)`` at the radius ``s = r/R`` in thermally developed flow at a fixed flow rate."""
    s = np.asarray(s, dtype=float)
    Na = np.asarray(Na, dtype=float)
    if np.any(~np.isfinite(Na)) or np.any(Na < 0.0):
        raise ValueError("Na must be finite and non-negative")
    a = Na / 8.0
    return 2.0 * (np.log1p(a) - np.log1p(a * s**4))


def heating_flow_ratio_fixed_pressure(Lam, branch="lower"):
    """Flow rate over its isothermal value at a fixed pressure gradient, developed flow.

    ``Lam = beta tau_w^2 R^2 / (k eta0)``; no steady state exists above ``Lam = 8``.
    """
    if branch not in ("lower", "upper"):
        raise ValueError("branch must be 'lower' or 'upper'")
    Lam = np.asarray(Lam, dtype=float)
    if np.any(~np.isfinite(Lam)) or np.any(Lam > LAMBDA_MAX) or np.any(Lam <= 0.0):
        raise ValueError("Lam must lie in (0, 8]: above 8 there is no steady developed state")
    half = np.sqrt(8.0 / Lam)                         # c + 1/c = 2 half
    c_lo = half + np.sqrt(np.maximum(half**2 - 1.0, 0.0))
    if branch == "lower":
        return 1.0 + 1.0 / c_lo**2
    return 1.0 + c_lo**2
