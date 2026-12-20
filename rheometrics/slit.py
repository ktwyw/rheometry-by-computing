"""The slit rheometer: pressure measured along the flow.

A liquid flows at the volume rate ``Q`` through a channel of thickness ``H``, width ``W``
and length ``L``.  Pressure transducers on the wide wall give the pressure gradient inside
the developed flow, so that no end correction is needed.  The side walls, the curvature of
the pressure profile and the pressure at the exit are the questions of this module.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

#: Fraction of the apparent wall shear rate at which the true viscosity equals the apparent one.
SINGLE_POINT_FRACTION = 0.79
#: Width lost to the two side walls, in units of the thickness, for power-law liquids of
#: index ``n`` (wide channels); from ``reference.duct_power_law_numerical``, n = 1 exact.
LOST_WIDTH_N = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
LOST_WIDTH_C = (1.549, 1.195, 0.996, 0.869, 0.781, 0.717, 0.6302)


def wall_stress(gradient, H):
    """Stress on the wide wall far from the side walls, ``H (-dp/dx) / 2``."""
    if not (math.isfinite(H) and H > 0):
        raise ValueError("H must be positive and finite")
    return 0.5 * H * np.asarray(gradient, dtype=float)


def wall_stress_perimeter(gradient, H, W):
    """Wall stress averaged over the whole perimeter, ``H (-dp/dx) / (2 (1 + H/W))``."""
    if not (math.isfinite(H) and H > 0 and math.isfinite(W) and W > 0):
        raise ValueError("H and W must be positive and finite")
    return 0.5 * H * np.asarray(gradient, dtype=float) / (1.0 + H / W)


def apparent_rate(Q, W, H):
    """Apparent (Newtonian) wall shear rate ``6 Q / (W H^2)``."""
    if not (math.isfinite(H) and H > 0 and math.isfinite(W) and W > 0):
        raise ValueError("H and W must be positive and finite")
    return 6.0 * np.asarray(Q, dtype=float) / (W * H**2)


def wall_rate(rate_a, slope):
    """True wall shear rate ``rate_a (2 + slope) / 3`` with ``slope = d ln rate_a / d ln tau_w``."""
    return np.asarray(rate_a, dtype=float) * (2.0 + np.asarray(slope, dtype=float)) / 3.0


def power_law_factor(n):
    """Ratio of the true to the apparent wall shear rate of a power-law liquid, ``(2n + 1)/(3n)``."""
    n = np.asarray(n, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n <= 0):
        raise ValueError("n must be positive and finite")
    return (2.0 * n + 1.0) / (3.0 * n)


def crossover_fraction(n):
    """Fraction of the apparent rate at which the apparent viscosity of a power-law liquid is its true one."""
    n = np.asarray(n, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n <= 0.0):
        raise ValueError("n must be positive and finite")
    d = n - 1.0
    near = np.abs(d) < 1e-6
    safe_n = np.where(near, 0.5, n)
    x = (3.0 * safe_n / (2.0 * safe_n + 1.0)) ** (safe_n / (1.0 - safe_n))
    taylor = np.exp(-1.0 / 3.0 - d / 18.0 + 7.0 * d**2 / 162.0)
    return np.where(near, taylor, x)


def single_point_error(n, fraction=SINGLE_POINT_FRACTION):
    """Relative error of the single-point viscosity for a power-law liquid of index ``n``."""
    n = np.asarray(n, dtype=float)
    return power_law_factor(n) ** n * fraction ** (1.0 - n) - 1.0


def log_slope(tau_w, rate_a):
    """``d ln rate_a / d ln tau_w`` by second-order differences."""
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
    """Shear rate and viscosity from wall stress and apparent rate of a slit.

    ``"apparent"``, ``"derivative"`` (slope correction) or ``"single_point"`` (factor 0.79).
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
    """Apparent wall shear rate of a slit, ``(3 / tau_w^2) int_0^tau_w tau rate(tau) d tau``."""
    tau_w = np.atleast_1d(np.asarray(tau_w, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    out = 3.0 * (x * rate_of_stress(tau_w.ravel()[:, None] * x[None, :]) * w).sum(axis=1)
    return out.reshape(tau_w.shape)


def ellis_apparent_rate(tau_w, eta0, tau_half, alpha):
    """Apparent wall shear rate of an Ellis liquid in a slit, in closed form."""
    tau_w = np.asarray(tau_w, dtype=float)
    safe = np.where(tau_w == 0.0, 1.0, np.abs(tau_w))
    out = np.where(tau_w == 0.0, 0.0, tau_w / eta0 * (1.0 + 3.0 / (alpha + 2.0) * (safe / tau_half) ** (alpha - 1.0))) + 0.0
    return float(out) + 0.0 if tau_w.ndim == 0 else out


def ellis_wall_stress(rate_a, eta0, tau_half, alpha):
    """Wall stress of an Ellis liquid in a slit at the apparent rate ``rate_a``, by bisection."""
    if not (math.isfinite(eta0) and eta0 > 0 and math.isfinite(tau_half) and tau_half > 0 and math.isfinite(alpha) and alpha > 0):
        raise ValueError("eta0, tau_half and alpha must be positive and finite")
    rate_a = np.atleast_1d(np.asarray(rate_a, dtype=float))
    if np.any(~np.isfinite(rate_a)) or np.any(rate_a < 0.0):
        raise ValueError("rate_a must be finite and non-negative")
    lo = np.zeros_like(rate_a)
    c_alpha = 3.0 / (alpha + 2.0)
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


# ---------------------------------------------------------------------------------------
# Side walls
# ---------------------------------------------------------------------------------------
def newtonian_flow_factor(aspect, terms=200):
    """Flow rate of a Newtonian liquid in a rectangular duct over that of a slit of the same width.

    ``1 - (192 / (pi^5 a)) sum_{k odd} tanh(k pi a / 2) / k^5`` with ``a = W/H``.
    For ``a < 1`` the exact duct symmetry ``f(a) = a^2 f(1/a)`` avoids cancellation.
    """
    a = np.atleast_1d(np.asarray(aspect, dtype=float))
    if np.any(~np.isfinite(a)) or np.any(a <= 0):
        raise ValueError("aspect must be positive and finite")
    a_flat = a.ravel()
    narrow = a_flat < 1.0
    a_eff = np.where(narrow, 1.0 / a_flat, a_flat)
    k = np.arange(1, 2 * terms, 2, dtype=float)
    series = (np.tanh(k[None, :] * math.pi * a_eff[:, None] / 2.0) / k[None, :] ** 5).sum(axis=1)
    f_eff = 1.0 - 192.0 / (math.pi**5 * a_eff) * series
    out = np.where(narrow, a_flat**2 * f_eff, f_eff).reshape(a.shape)
    return out if np.ndim(aspect) else float(out.ravel()[0])


def newtonian_wall_stress_profile(z_over_H, aspect, terms=200):
    """Stress on the wide wall of a rectangular duct over ``H (-dp/dx) / 2``, Newtonian liquid.

    ``z`` is measured from the centre of the width; the side walls are at ``z = +- W/2``.
    """
    if not (math.isfinite(aspect) and aspect > 0.0):
        raise ValueError("aspect must be positive and finite")
    z = np.atleast_1d(np.asarray(z_over_H, dtype=float))
    if np.any(~np.isfinite(z)) or np.any(np.abs(z) > 0.5 * aspect + 1e-12):
        raise ValueError("z_over_H must lie within [-aspect / 2, aspect / 2]")
    az = np.minimum(np.abs(z.ravel()), 0.5 * aspect)
    k = np.arange(1, 2 * terms, 2, dtype=float)
    arg = k[None, :] * math.pi
    # cosh(k pi z) / cosh(k pi a / 2), written with exponentials to avoid overflow
    ratio = (np.exp(arg * (az[:, None] - aspect / 2.0)) + np.exp(-arg * (az[:, None] + aspect / 2.0))) \
        / (1.0 + np.exp(-arg * aspect))
    out = 1.0 - 8.0 / math.pi**2 * (ratio / k[None, :] ** 2).sum(axis=1)
    out = np.where(az >= 0.5 * aspect, 0.0, out)
    return out.reshape(z.shape)


def lost_width(n):
    """Width lost to the two side walls, in units of ``H``, for a power-law liquid (0.3 <= n <= 1)."""
    n = np.asarray(n, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n < LOST_WIDTH_N[0]) or np.any(n > LOST_WIDTH_N[-1]):
        raise ValueError("lost_width is tabulated for 0.3 <= n <= 1")
    return np.interp(n, LOST_WIDTH_N, LOST_WIDTH_C)


def flow_factor(aspect, n=1.0):
    """Flow rate over that of a slit without side walls, ``1 - c(n) H / W``, for ``W/H >= 4``."""
    aspect = np.asarray(aspect, dtype=float)
    if np.any(~np.isfinite(aspect)) or np.any(aspect < 4.0):
        raise ValueError("the lost-width rule is for W/H of 4 or more")
    return 1.0 - lost_width(n) / aspect


# ---------------------------------------------------------------------------------------
# Pressure profile, exit pressure and hole pressure
# ---------------------------------------------------------------------------------------
def pressure_profile(distance, gradient0, b=0.0, p_exit=0.0):
    """Pressure at the ``distance`` upstream of the exit when the viscosity grows as ``exp(b p)``.

    ``gradient0`` is the pressure gradient at zero pressure and ``p_exit`` the pressure at
    the exit plane: ``p = p_exit - ln(1 - b gradient0 exp(b p_exit) distance) / b``.
    """
    distance = np.asarray(distance, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    g0 = np.asarray(gradient0, dtype=float)
    pe = np.asarray(p_exit, dtype=float)
    u = b_arr * g0 * np.exp(b_arr * pe) * distance
    if np.any(~np.isfinite(u)) or np.any(u >= 1.0):
        raise ValueError("the flow rate cannot be reached over this distance")
    zero = b_arr == 0.0
    safe_b = np.where(zero, 1.0, b_arr)
    safe_u = np.where(zero, 0.0, u)
    out = np.where(zero, pe + g0 * distance, pe - np.log1p(-safe_u) / safe_b)
    return float(out) if out.ndim == 0 else out


def profile_fit(distance, p, order=2):
    """Polynomial fit of a pressure profile against the distance from the exit.

    Returns ``(p_exit, gradient_at_exit, b_estimate)``; the estimate of the pressure
    coefficient, ``2 c2 / c1^2``, needs ``order >= 2`` and is ``nan`` otherwise.
    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be an integer >= 1")
    distance, p = np.asarray(distance, dtype=float), np.asarray(p, dtype=float)
    if (
        distance.ndim != 1
        or p.ndim != 1
        or distance.size != p.size
        or distance.size < order + 1
        or np.any(~np.isfinite(distance))
        or np.any(~np.isfinite(p))
        or np.unique(distance).size < order + 1
    ):
        raise ValueError("at least order + 1 distinct finite transducers and matching finite pressures are needed")
    scale = float(np.max(np.abs(distance)))
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError("transducer distances must be finite and not all zero")
    c = np.polyfit(distance / scale, p, order)
    c0, c1 = c[-1], c[-2] / scale
    if order >= 2:
        if abs(c1) <= 1e-12 * max(float(np.max(np.abs(p))) / scale, 1.0):
            raise ValueError("zero pressure gradient at exit: b_estimate is undefined")
        b_est = 2.0 * (c[-3] / scale**2) / c1**2
    else:
        b_est = float("nan")
    return c0, c1, b_est


def exit_pressure_from_n1(tau_w, n1_of_stress, n_quad=64):
    """Exit pressure of a slit, ``(1 / tau_w) int_0^tau_w N1(tau) d tau``."""
    tau_w = np.atleast_1d(np.asarray(tau_w, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    out = (n1_of_stress(tau_w.ravel()[:, None] * x[None, :]) * w).sum(axis=1)
    return out.reshape(tau_w.shape)


def n1_from_exit_pressure(tau_w, p_exit):
    """First normal stress difference ``p_ex (1 + d ln p_ex / d ln tau_w)`` from exit pressures."""
    tau_w, p_exit = np.asarray(tau_w, dtype=float), np.asarray(p_exit, dtype=float)
    if (
        tau_w.ndim != 1
        or p_exit.ndim != 1
        or tau_w.size != p_exit.size
        or tau_w.size < 3
        or np.any(~np.isfinite(tau_w))
        or np.any(~np.isfinite(p_exit))
        or np.any(tau_w <= 0)
        or np.any(np.diff(tau_w) <= 0)
        or np.any(p_exit <= 0)
    ):
        raise ValueError("at least three finite points with positive increasing stress and positive exit pressure are needed")
    return p_exit * (1.0 + np.gradient(np.log(p_exit), np.log(tau_w), edge_order=2))


def hole_pressure_from_n1(tau_w, n_of_stress, slot="transverse", n_quad=64):
    """Hole pressure of a slot from the Higashitani-Pritchard relations.

    ``"transverse"``: ``(1/2) int_0^tau_w N1 / tau d tau``;  ``"parallel"``: ``- int_0^tau_w N2 / tau d tau``.
    ``n_of_stress`` is ``N1(tau)`` or ``N2(tau)`` accordingly.
    """
    tau_w = np.atleast_1d(np.asarray(tau_w, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    integral = (n_of_stress(tau_w.ravel()[:, None] * x[None, :]) / x[None, :] * w).sum(axis=1).reshape(tau_w.shape)
    if slot == "transverse":
        return 0.5 * integral
    if slot == "parallel":
        return -integral
    raise ValueError("slot must be 'transverse' or 'parallel'")


def normal_stress_from_hole_pressure(tau_w, p_hole, slot="transverse"):
    """``N1 = 2 p_h d ln p_h / d ln tau_w`` (transverse slot) or ``N2 = -p_h d ln p_h / d ln tau_w`` (parallel)."""
    if slot not in ("transverse", "parallel"):
        raise ValueError("slot must be 'transverse' or 'parallel'")
    tau_w, p_hole = np.asarray(tau_w, dtype=float), np.asarray(p_hole, dtype=float)
    if (
        tau_w.ndim != 1
        or p_hole.ndim != 1
        or tau_w.size != p_hole.size
        or tau_w.size < 3
        or np.any(~np.isfinite(tau_w))
        or np.any(~np.isfinite(p_hole))
        or np.any(tau_w <= 0)
        or np.any(np.diff(tau_w) <= 0)
        or not (np.all(p_hole > 0.0) or np.all(p_hole < 0.0))
    ):
        raise ValueError("at least three finite points with positive increasing stress and uniform-sign non-zero hole pressure are needed")
    slope = np.gradient(np.log(np.abs(p_hole)), np.log(tau_w), edge_order=2)
    if slot == "transverse":
        return 2.0 * slope * p_hole
    return -slope * p_hole


# ---------------------------------------------------------------------------------------
# Viscous heating
# ---------------------------------------------------------------------------------------
def nahme_number(eta, rate_a, H, beta, k):
    """Nahme number of the slit, ``beta eta rate_a^2 H^2 / (4 k)``."""
    return beta * eta * np.asarray(rate_a, dtype=float) ** 2 * H**2 / (4.0 * k)


def heating_stress_ratio_first_order(Na):
    """Wall stress over its isothermal value in thermally developed flow, to first order: ``1 - Na/21``."""
    return 1.0 - np.asarray(Na, dtype=float) / 21.0
