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

from ._validation import as_int_param, as_real_array, as_real_float
from .extension import _phi1
from .falling_ball import G as G_ACC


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


def fibre_stress(x, radius, Q, f_nozzle, rho=0.0, g=G_ACC, gamma=0.0):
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


def spin_newtonian(x, f_nozzle, eta, Q, v0, rho=0.0, g=G_ACC, gamma=0.0, substeps=4):
    """Velocity and tension ``(v, F)`` along a Newtonian fibre spun downwards.

    ``F = 3 eta Q v'/v + gamma sqrt(pi Q / v)`` and ``dF/dx = rho Q v' - rho g Q / v``,
    integrated from the nozzle with the fourth-order Runge-Kutta method in ``ln v``.
    Returns ``None`` if the tension cannot carry the fibre (the velocity would fall), and
    an infinite velocity if the fibre is drawn without limit.
    """
    x_arr = as_real_array(x, "x", ndim=1, min_size=2, strictly_increasing=True)
    eta = as_real_float(eta, "eta", positive=True)
    Q = as_real_float(Q, "Q", positive=True)
    v0 = as_real_float(v0, "v0", positive=True)
    substeps = as_int_param(substeps, "substeps", min_value=1)
    n = x_arr.size
    lnv = math.log(v0)
    F = float(f_nozzle)
    inv_3etaQ = 1.0 / (3.0 * eta * Q)
    c_surf = gamma * math.sqrt(math.pi * Q)
    rhoQ = rho * Q
    rhogQ = rho * g * Q
    lnvs = np.empty(n, dtype=float)
    Fs = np.empty(n, dtype=float)
    lnvs[0], Fs[0] = lnv, F

    for k in range(n - 1):
        h = (x_arr[k + 1] - x_arr[k]) / substeps
        h2 = 0.5 * h
        h6 = h / 6.0
        for _ in range(substeps):
            v = math.exp(max(-50.0, min(lnv, 50.0)))
            k1_0 = (F - c_surf / math.sqrt(v)) * inv_3etaQ
            k1_1 = rhoQ * v * k1_0 - rhogQ / v

            lnv2, F2 = lnv + h2 * k1_0, F + h2 * k1_1
            v = math.exp(max(-50.0, min(lnv2, 50.0)))
            k2_0 = (F2 - c_surf / math.sqrt(v)) * inv_3etaQ
            k2_1 = rhoQ * v * k2_0 - rhogQ / v

            lnv3, F3 = lnv + h2 * k2_0, F + h2 * k2_1
            v = math.exp(max(-50.0, min(lnv3, 50.0)))
            k3_0 = (F3 - c_surf / math.sqrt(v)) * inv_3etaQ
            k3_1 = rhoQ * v * k3_0 - rhogQ / v

            lnv4, F4 = lnv + h * k3_0, F + h * k3_1
            v = math.exp(max(-50.0, min(lnv4, 50.0)))
            k4_0 = (F4 - c_surf / math.sqrt(v)) * inv_3etaQ
            k4_1 = rhoQ * v * k4_0 - rhogQ / v

            lnv += h6 * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
            F += h6 * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
            if not (math.isfinite(lnv) and math.isfinite(F)) or lnv > 50.0:
                Fs[k + 1 :] = F
                return np.full(n, np.inf), Fs
        lnvs[k + 1], Fs[k + 1] = lnv, F

    if np.any(np.diff(lnvs) < 0.0):
        return None
    return np.exp(lnvs), Fs


def spin_maxwell(x, f, G, lam, Q, v0, trr0=0.0, substeps=4):
    """``(v, tau_xx, tau_rr)`` along a fibre of an upper-convected Maxwell liquid under the tension ``f``.

    No weight, inertia or surface tension: ``tau_xx - tau_rr = f v / Q``.  The radial
    polymer stress at the nozzle, ``trr0``, carries the history of the liquid in the die.
    ``dv/dx = (tau_xx - tau_rr) / (lam (3 G + tau_xx + 2 tau_rr))``.
    """
    x_arr = as_real_array(x, "x", ndim=1, min_size=2, strictly_increasing=True)
    G = as_real_float(G, "G", positive=True)
    lam = as_real_float(lam, "lam", positive=True)
    Q = as_real_float(Q, "Q", positive=True)
    v0 = as_real_float(v0, "v0", positive=True)
    substeps = as_int_param(substeps, "substeps", min_value=1)
    n = x_arr.size
    lnv = math.log(v0)
    txx = f * v0 / Q + trr0
    trr = float(trr0)
    inv_lam = 1.0 / lam
    three_G = 3.0 * G
    two_G_lam = 2.0 * G * lam
    G_lam = G * lam

    lnvs = np.empty(n, dtype=float)
    txxs = np.empty(n, dtype=float)
    trrs = np.empty(n, dtype=float)
    lnvs[0], txxs[0], trrs[0] = lnv, txx, trr

    for k in range(n - 1):
        h = (x_arr[k + 1] - x_arr[k]) / substeps
        h2 = 0.5 * h
        h6 = h / 6.0
        for _ in range(substeps):
            if not (math.isfinite(lnv) and math.isfinite(txx) and math.isfinite(trr)):
                lnv = math.inf
                break
            v = math.exp(max(-50.0, min(lnv, 50.0)))
            den = three_G + txx + 2.0 * trr
            if den == 0.0:
                lnv = math.inf
                break
            dv = (txx - trr) * inv_lam / den
            inv_lv = inv_lam / v
            k1_0 = dv / v
            k1_1 = (two_G_lam * dv + 2.0 * lam * dv * txx - txx) * inv_lv
            k1_2 = (-G_lam * dv - lam * dv * trr - trr) * inv_lv

            lnv2, txx2, trr2 = lnv + h2 * k1_0, txx + h2 * k1_1, trr + h2 * k1_2
            v = math.exp(max(-50.0, min(lnv2, 50.0))) if math.isfinite(lnv2) else math.inf
            den = three_G + txx2 + 2.0 * trr2
            if not math.isfinite(v) or den == 0.0:
                lnv = math.inf
                break
            dv = (txx2 - trr2) * inv_lam / den
            inv_lv = inv_lam / v
            k2_0 = dv / v
            k2_1 = (two_G_lam * dv + 2.0 * lam * dv * txx2 - txx2) * inv_lv
            k2_2 = (-G_lam * dv - lam * dv * trr2 - trr2) * inv_lv

            lnv3, txx3, trr3 = lnv + h2 * k2_0, txx + h2 * k2_1, trr + h2 * k2_2
            v = math.exp(max(-50.0, min(lnv3, 50.0))) if math.isfinite(lnv3) else math.inf
            den = three_G + txx3 + 2.0 * trr3
            if not math.isfinite(v) or den == 0.0:
                lnv = math.inf
                break
            dv = (txx3 - trr3) * inv_lam / den
            inv_lv = inv_lam / v
            k3_0 = dv / v
            k3_1 = (two_G_lam * dv + 2.0 * lam * dv * txx3 - txx3) * inv_lv
            k3_2 = (-G_lam * dv - lam * dv * trr3 - trr3) * inv_lv

            lnv4, txx4, trr4 = lnv + h * k3_0, txx + h * k3_1, trr + h * k3_2
            v = math.exp(max(-50.0, min(lnv4, 50.0))) if math.isfinite(lnv4) else math.inf
            den = three_G + txx4 + 2.0 * trr4
            if not math.isfinite(v) or den == 0.0:
                lnv = math.inf
                break
            dv = (txx4 - trr4) * inv_lam / den
            inv_lv = inv_lam / v
            k4_0 = dv / v
            k4_1 = (two_G_lam * dv + 2.0 * lam * dv * txx4 - txx4) * inv_lv
            k4_2 = (-G_lam * dv - lam * dv * trr4 - trr4) * inv_lv

            lnv += h6 * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
            txx += h6 * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
            trr += h6 * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)
        lnvs[k + 1], txxs[k + 1], trrs[k + 1] = lnv, txx, trr

    with np.errstate(over="ignore", invalid="ignore"):
        return np.exp(lnvs), txxs, trrs


def draw_force(draw_ratio, velocity_of_force, lower, upper, iterations=60, rtol=1e-13):
    """Tension that gives the draw ratio: bisection on ``ln f`` between ``lower`` and ``upper``.

    ``velocity_of_force(f)`` returns the ratio ``v_L / v_0`` or ``None``.  Returns ``None``
    if the draw ratio is not reached at ``upper`` or is already exceeded at ``lower``.
    """
    if not (math.isfinite(lower) and math.isfinite(upper) and 0.0 < lower < upper):
        raise ValueError("lower and upper must satisfy 0 < lower < upper")

    def miss(f):
        d = velocity_of_force(f)
        return -1.0 if d is None else d - draw_ratio

    if miss(upper) < 0.0 or miss(lower) > 0.0:
        return None
    lo, hi = float(lower), float(upper)
    for _ in range(iterations):
        mid = math.sqrt(lo * hi)
        if miss(mid) > 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= rtol * hi:
            break
    final = velocity_of_force(hi)
    if final is None or not math.isfinite(final) or abs(final - draw_ratio) > 1e-3 * max(1.0, draw_ratio):
        return None
    return hi


def newtonian_draw_force(draw_ratio, x, eta, Q, v0, rho=0.0, g=G_ACC, gamma=0.0):
    """Tension at the nozzle that draws a Newtonian fibre with weight, inertia and surface tension to the draw ratio."""
    if not (
        math.isfinite(float(draw_ratio))
        and draw_ratio > 1.0
        and math.isfinite(float(eta))
        and eta > 0.0
        and math.isfinite(float(Q))
        and Q > 0.0
        and math.isfinite(float(v0))
        and v0 > 0.0
    ):
        raise ValueError("draw_ratio > 1 and positive finite eta, Q, v0 are required")
    x = np.asarray(x, dtype=float)
    length = float(x[-1] - x[0])
    if not (math.isfinite(length) and length > 0.0):
        raise ValueError("x must span a positive fibre length")

    def ratio(f):
        out = spin_newtonian(x, f, eta, Q, v0, rho, g, gamma)
        return None if out is None else out[0][-1] / v0

    f = 0.5 * newtonian_fibre_force(eta, Q, draw_ratio, length)
    d = ratio(f)
    if d is not None and d > draw_ratio:
        upper = f
        lower = f
        for _ in range(200):
            lower *= 0.5
            dl = ratio(lower)
            if dl is None or dl <= draw_ratio:
                return draw_force(draw_ratio, ratio, lower, upper)
            upper = lower
        return None
    lower = f
    for _ in range(200):
        f *= 1.3
        d = ratio(f)
        if d is not None and d > draw_ratio:
            return draw_force(draw_ratio, ratio, lower, f)
        lower = f
    return None


def maxwell_draw_limit(deborah):
    """Largest draw ratio ``1 + 1/De`` of a Maxwell fibre with ``De = lam v0 / L`` (rate limited to ``1/lam``)."""
    return 1.0 + 1.0 / np.asarray(deborah, dtype=float)


# ---------------------------------------------------------------------------------------
# Converging flow into an orifice
# ---------------------------------------------------------------------------------------
def sink_rate(Q, R0, half_angle):
    """Extension rate at the orifice for sink flow in a cone, ``Q sin^3(phi) / (pi R0^3 (1 - cos(phi)))``."""
    if not (math.isfinite(R0) and R0 > 0.0):
        raise ValueError("R0 must be positive and finite")
    if not (math.isfinite(half_angle) and 0.0 <= half_angle <= math.pi):
        raise ValueError("half_angle must lie in [0, pi]")
    return Q * math.sin(half_angle) * (1.0 + math.cos(half_angle)) / (math.pi * R0**3)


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
    if not (math.isfinite(n) and n > 0.0 and math.isfinite(t) and t > -1.0):
        raise ValueError("n must be positive and t > -1")
    s_star = (2.0 * n / (3.0 * n + 1.0)) ** (n / (n + 1.0))
    half_pts = max(points // 2, 16)
    xg, wg = np.polynomial.legendre.leggauss(half_pts)
    s1 = 0.5 * s_star * (xg + 1.0)
    w1 = 0.5 * s_star * wg
    s2 = 0.5 * (1.0 - s_star) * (xg + 1.0) + s_star
    w2 = 0.5 * (1.0 - s_star) * wg
    c = (3.0 * n + 1.0) / n
    p = 1.0 + 1.0 / n
    part1 = float(np.sum(w1 * np.maximum(2.0 - c * s1**p, 0.0) ** (t + 1.0) * s1))
    part2 = float(np.sum(w2 * np.maximum(c * s2**p - 2.0, 0.0) ** (t + 1.0) * s2))
    return part1 + part2


def funnel_coefficients(Q, K, n, l, t, profile=True):
    """``(A, B)`` of the pressure gradient ``A R^(-3n-1) + B |R'|^(t+1) R^(-3t-1)`` in a funnel ``R(z)``.

    Shear viscosity ``K rate^(n-1)``, extensional viscosity ``l rate^(t-1)``.  ``A`` is the
    developed tube flow.  ``B`` is the extensional dissipation over the flow rate, with the
    extension rate of the developed profile (``profile=True``, Binding's kinematics) or of
    the mean velocity (``profile=False``, Cogswell's).
    """
    if not (
        math.isfinite(float(Q))
        and Q > 0.0
        and math.isfinite(float(K))
        and K > 0.0
        and math.isfinite(float(n))
        and n > 0.0
        and math.isfinite(float(l))
        and l > 0.0
        and math.isfinite(float(t))
        and t > 0.0
    ):
        raise ValueError("Q, K, n, l and t must be positive and finite")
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
    if not (math.isfinite(float(R0)) and R0 > 0.0 and math.isfinite(float(contraction)) and 0.0 <= contraction < 1.0):
        raise ValueError("R0 must be positive finite and contraction must lie in [0, 1)")
    a, b = funnel_coefficients(Q, K, n, l, t, profile)
    e = 3.0 * t * (n + 1.0) / (t + 1.0)
    return (1.0 + 1.0 / t) * a ** (t / (t + 1.0)) * (t * b) ** (1.0 / (t + 1.0)) * R0 ** (-e) * (1.0 - contraction**e) / e


def funnel_slope(R, Q, K, n, l, t, profile=True):
    """Slope ``|dR/dz|`` of the funnel of least pressure drop at the radius ``R``."""
    a, b = funnel_coefficients(Q, K, n, l, t, profile)
    return (a / (t * b)) ** (1.0 / (t + 1.0)) * np.asarray(R, dtype=float) ** (3.0 * (t - n) / (t + 1.0))


def funnel_pressure_drop_numerical(Q, R0, K, n, l, t, contraction, profile=True, points=200):
    """The same pressure drop by minimising the integrand over the slope at each radius numerically."""
    if not (math.isfinite(float(R0)) and R0 > 0.0 and math.isfinite(float(contraction)) and 0.0 < contraction < 1.0):
        raise ValueError("R0 must be positive finite and contraction must lie in (0, 1)")
    a, b = funnel_coefficients(Q, K, n, l, t, profile)
    xg, wg = np.polynomial.legendre.leggauss(points)
    lo, hi = math.log(R0), math.log(R0 / contraction)
    u = 0.5 * (hi - lo) * (xg + 1.0) + lo
    w = 0.5 * (hi - lo) * wg
    total = 0.0
    golden = 0.5 * (math.sqrt(5.0) - 1.0)
    ln_a, ln_b = math.log(a), math.log(b)
    for uk, wk in zip(u, w, strict=True):
        R = math.exp(uk)
        c_a = ln_a - (3.0 * n + 1.0) * uk
        c_b = ln_b - (3.0 * t + 1.0) * uk
        q_star = (c_a - c_b - math.log(t)) / (t + 1.0)
        span = max(2.0, 20.0 / max(t, 1.0))

        def log_cost(q, ca=c_a, cb=c_b):
            t1 = ca - q
            t2 = cb + t * q
            m = max(t1, t2)
            return m + math.log(math.exp(t1 - m) + math.exp(t2 - m))

        q_lo, q_hi = q_star - span, q_star + span            # q = ln |R'|
        c, d = q_hi - golden * (q_hi - q_lo), q_lo + golden * (q_hi - q_lo)
        for _ in range(120):
            if log_cost(c) < log_cost(d):
                q_hi = d
            else:
                q_lo = c
            c, d = q_hi - golden * (q_hi - q_lo), q_lo + golden * (q_hi - q_lo)
        total += wk * R * math.exp(log_cost(0.5 * (q_lo + q_hi)))
    return total


def funnel_invert(gamma_a, dp, K, n, R0, profile=True):
    """Fit ``(l, t)`` of a power-law extensional viscosity to entrance pressure drops (no contraction-ratio term).

    The slope of ``ln dp`` against ``ln gamma_a`` is ``t (n + 1) / (t + 1)``; ``l`` follows
    from the level.
    """
    if not (math.isfinite(float(K)) and K > 0.0 and math.isfinite(float(n)) and n > 0.0 and math.isfinite(float(R0)) and R0 > 0.0):
        raise ValueError("K, n and R0 must be positive and finite")
    gamma_a = np.asarray(gamma_a, dtype=float)
    dp = np.asarray(dp, dtype=float)
    if (
        gamma_a.ndim != 1
        or dp.ndim != 1
        or gamma_a.size != dp.size
        or gamma_a.size < 2
        or np.any(~np.isfinite(gamma_a))
        or np.any(~np.isfinite(dp))
        or np.any(gamma_a <= 0.0)
        or np.any(dp <= 0.0)
        or np.unique(gamma_a).size < 2
    ):
        raise ValueError("at least two distinct positive finite points for gamma_a and dp are needed")
    slope, _ = np.polyfit(np.log(gamma_a), np.log(dp), 1)
    if not (0.0 < slope < n + 1.0):
        raise ValueError("log-log slope must lie strictly between 0 and n + 1")
    t = slope / (n + 1.0 - slope)
    Q = gamma_a * math.pi * R0**3 / 4.0
    dp_unit_Q = funnel_pressure_drop(1.0, R0, K, n, 1.0, t, profile=profile)
    unit = dp_unit_Q * Q ** (t * (n + 1.0) / (t + 1.0))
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
    lam_in, zeta_in = lam, zeta
    lam = np.asarray(lam, dtype=float)
    zeta = np.asarray(zeta, dtype=float)
    rim = (lam == 0.0) & (zeta == 0.0)
    denom = np.sqrt((1.0 + lam**2) * np.where(rim, 1.0, lam**2 + zeta**2))
    out = np.where(rim, 0.0, 3.0 * zeta**2 / (2.0 * math.pi * denom))
    return float(out) if (np.ndim(lam_in) == 0 and np.ndim(zeta_in) == 0) else out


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
    lam = as_real_float(lam, "lam")
    zeta = as_real_float(zeta, "zeta")
    h = as_real_float(h, "h", positive=True)
    if lam * lam + zeta * zeta <= 0.0:
        raise ValueError("(lam, zeta) cannot lie on the singular rim (0, 0)")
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
    if not (math.isfinite(eta) and eta > 0.0 and math.isfinite(R0) and R0 >= 0.0):
        raise ValueError("eta must be positive and R0 non-negative")
    t_arr = np.asarray(t, dtype=float)
    x = overpressure * t_arr / (4.0 * eta)
    radius = R0 * np.exp(-x) - gamma * t_arr / (2.0 * eta) * _phi1(x)
    out = np.maximum(radius, 0.0)
    return out if np.ndim(t) else float(out)


def bubble_apparent_viscosity(R, dRdt, overpressure, gamma=0.0):
    """Apparent uniaxial viscosity ``3 (overpressure * R + 2 gamma) / (4 (-dR/dt))``, equal to ``3 eta`` for a Newtonian liquid."""
    R = np.asarray(R, dtype=float)
    return 3.0 * (overpressure * R + 2.0 * gamma) / (4.0 * (-np.asarray(dRdt, dtype=float)))
