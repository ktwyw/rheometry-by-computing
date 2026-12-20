"""Concentric cylinders (Couette viscometer): stress, shear rate and the wide-gap problem.

The inner cylinder (bob) of radius ``R_i`` rotates with angular velocity ``Omega`` in a cup
of radius ``R_o`` at rest; ``kappa = R_i / R_o``.  The torque ``M`` on a length ``L`` fixes
the shear stress everywhere, ``tau(r) = M / (2 pi r^2 L)``, so the stress on the cup is
``kappa^2`` times the stress on the bob.  The shear rate is not fixed by the motion alone
unless the liquid is Newtonian; the functions here compute it for a known flow curve
(forward problem) and recover it from torque-speed data (inverse problem).

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np


def _kappa(kappa):
    if isinstance(kappa, (bool, np.bool_)):
        raise ValueError("kappa = R_i / R_o must lie in (0, 1)")
    k = float(kappa)
    if not math.isfinite(k) or not 0.0 < k < 1.0:
        raise ValueError("kappa = R_i / R_o must lie in (0, 1)")
    return k


def _check_at(at: str) -> str:
    if at not in ("bob", "cup"):
        raise ValueError(f"at must be 'bob' or 'cup', got {at!r}")
    return at


def stress(M, r, L):
    """Shear stress at radius ``r`` from the torque ``M`` on a length ``L`` (Pa)."""
    r_arr = np.asarray(r, dtype=float)
    L_arr = np.asarray(L, dtype=float)
    if np.any(~np.isfinite(r_arr)) or np.any(r_arr <= 0.0) or np.any(~np.isfinite(L_arr)) or np.any(L_arr <= 0.0):
        raise ValueError("r and L must be positive and finite")
    return np.asarray(M, dtype=float) / (2.0 * math.pi * r_arr**2 * L_arr)


def rate_newtonian(Omega, kappa, at="bob"):
    """Shear rate of a Newtonian liquid at the bob (or at the cup), ``2 Omega / (1 - kappa^2)``."""
    k = _kappa(kappa)
    _check_at(at)
    rate = 2.0 * np.asarray(Omega, dtype=float) / (1.0 - k * k)
    return rate if at == "bob" else rate * k * k


def rate_narrow_gap(Omega, kappa):
    """Mean shear rate of the narrow-gap formula, ``Omega R_mean / (R_o - R_i)``."""
    k = _kappa(kappa)
    return np.asarray(Omega, dtype=float) * (1.0 + k) / (2.0 * (1.0 - k))


def rate_power_law(Omega, kappa, n, at="bob"):
    """Shear rate of a power-law liquid of index ``n`` at the bob (or at the cup)."""
    k = _kappa(kappa)
    _check_at(at)
    n_arr = np.asarray(n, dtype=float)
    if np.any(~np.isfinite(n_arr)) or np.any(n_arr <= 0.0):
        raise ValueError("the power-law index must be positive and finite")
    om = np.asarray(Omega, dtype=float)
    is_newt = n_arr == 1.0
    safe_n = np.where(is_newt, 1.0, n_arr)
    expo = 2.0 * math.log(k) / safe_n
    denom = -np.expm1(expo)
    rate_pl = 2.0 * om / (safe_n * denom)
    rate_newt = 2.0 * om / (1.0 - k * k)
    rate = np.where(is_newt, rate_newt, rate_pl)
    if at == "cup":
        rate = np.where(is_newt, rate_newt * k * k, rate_pl * np.exp(expo))
    return float(rate) if rate.ndim == 0 else rate


def angular_velocity(tau_bob, kappa, rate_of_stress, n_quad=64):
    """Angular velocity of the bob for a liquid with the flow curve ``rate_of_stress(tau)``.

    ``Omega = (1/2) int_{kappa^2 tau_bob}^{tau_bob} rate(tau) dtau / tau``, evaluated by
    Gauss-Legendre quadrature in ``ln tau``.  ``rate_of_stress`` must accept arrays and may
    return zero below a yield stress.
    """
    k = _kappa(kappa)
    tau_bob = np.atleast_1d(np.asarray(tau_bob, dtype=float))
    if np.any(~np.isfinite(tau_bob)) or np.any(tau_bob <= 0.0):
        raise ValueError("the stress on the bob must be positive and finite")
    x, w = np.polynomial.legendre.leggauss(n_quad)
    span = -2.0 * math.log(k)                       # ln(tau_bob / tau_cup)
    ln_tau = np.log(tau_bob.ravel())[:, None] - 0.5 * span * (1.0 - x)[None, :]
    values = rate_of_stress(np.exp(ln_tau))
    return (0.25 * span * (values * w).sum(axis=1)).reshape(tau_bob.shape)


def log_slope(tau, Omega):
    """Local slope ``m = d ln Omega / d ln tau`` of torque-speed data (second-order differences)."""
    tau, Omega = np.asarray(tau, dtype=float), np.asarray(Omega, dtype=float)
    if (
        tau.ndim != 1
        or tau.shape != Omega.shape
        or tau.size < 3
        or np.any(~np.isfinite(tau))
        or np.any(~np.isfinite(Omega))
        or np.any(tau <= 0.0)
        or np.any(np.diff(tau) <= 0.0)
        or np.any(Omega <= 0.0)
    ):
        raise ValueError("at least three finite points with positive increasing stress and positive speed are needed")
    return np.gradient(np.log(Omega), np.log(tau), edge_order=2)


def rate_from_data(tau_bob, Omega, kappa, method="series", terms=None):
    """Shear rate at the bob from torque-speed data ``(tau_bob, Omega)``.

    Methods
    -------
    ``"newtonian"``      ``2 Omega / (1 - kappa^2)``.
    ``"narrow"``         the narrow-gap mean rate.
    ``"power_law"``      ``2 Omega m / (1 - kappa^(2 m))`` with the local slope ``m = 1/n``.
    ``"krieger_elrod"``  three terms of the expansion for narrow gaps,
                         ``(Omega / ln s) [1 + m ln s + (ln s)^2 (m^2 + m') / 3]``, ``s = 1/kappa``.
    ``"series"``         the sum ``sum_k 2 Omega m`` evaluated at the stresses
                         ``kappa^(2k) tau_bob``, which is exact for any flow curve without a
                         yield stress.  Below the lowest measured stress the data are
                         continued as a power law with the slope of the lowest points.
    """
    k = _kappa(kappa)
    tau_bob, Omega = np.asarray(tau_bob, dtype=float), np.asarray(Omega, dtype=float)
    if tau_bob.shape != Omega.shape or np.any(~np.isfinite(tau_bob)) or np.any(~np.isfinite(Omega)):
        raise ValueError("tau_bob and Omega must be finite arrays of matching shape")
    if terms is not None and (isinstance(terms, (bool, np.bool_)) or not isinstance(terms, (int, np.integer)) or int(terms) < 1):
        raise ValueError("terms must be None or a positive integer")
    if method == "newtonian":
        return rate_newtonian(Omega, k)
    if method == "narrow":
        return rate_narrow_gap(Omega, k)
    m = log_slope(tau_bob, Omega)
    ln_s = -math.log(k)
    if method == "power_law":
        if np.any(m <= 0.0):
            raise ValueError("power_law reduction requires positive log-slope m = d ln Omega / d ln tau")
        return 2.0 * Omega * m / (-np.expm1(-2.0 * m * ln_s))
    if method == "krieger_elrod":
        m_prime = np.gradient(m, np.log(tau_bob), edge_order=2)
        return Omega / ln_s * (1.0 + m * ln_s + ln_s**2 * (m * m + m_prime) / 3.0)
    if method != "series":
        raise ValueError("unknown method")
    ln_tau, ln_Om = np.log(tau_bob), np.log(Omega)
    m0 = float(m[0])
    if m0 <= 0.0:
        raise ValueError("series reduction requires positive low-stress slope m[0]")
    step = 2.0 * ln_s
    rate = np.zeros_like(Omega)
    for j in range(tau_bob.size):
        total = 0.0
        n_full = math.floor((ln_tau[j] - ln_tau[0]) / step) + 1
        n_loop = n_full if terms is None else min(int(terms), n_full)
        for i in range(n_loop):
            lt = ln_tau[j] - i * step
            total += 2.0 * math.exp(float(np.interp(lt, ln_tau, ln_Om))) * float(np.interp(lt, ln_tau, m))
        lt_tail = ln_tau[j] - n_loop * step
        if lt_tail < ln_tau[0]:
            Om_here = math.exp(ln_Om[0] + m0 * (lt_tail - ln_tau[0]))
            total += 2.0 * Om_here * m0 / (-math.expm1(-2.0 * m0 * ln_s))
        else:
            m_tail = float(np.interp(lt_tail, ln_tau, m))
            if m_tail <= 0.0:
                raise ValueError("non-positive slope encountered at series truncation tail")
            Om_here = math.exp(float(np.interp(lt_tail, ln_tau, ln_Om)))
            total += 2.0 * Om_here * m_tail / (-math.expm1(-2.0 * m_tail * ln_s))
        rate[j] = total
    return rate


def ellis_rate(tau, eta0, tau_half, alpha):
    """Flow curve of the Ellis model, ``rate = (tau / eta0) (1 + (|tau| / tau_half)^(alpha - 1))``."""
    tau = np.asarray(tau, dtype=float)
    safe = np.where(tau == 0.0, 1.0, np.abs(tau))
    return np.where(tau == 0.0, 0.0, tau / eta0 * (1.0 + (safe / tau_half) ** (alpha - 1.0))) + 0.0


def bingham_rate(tau, tau_y, eta_p):
    """Flow curve of the Bingham model, zero below the yield stress ``tau_y``."""
    tau = np.asarray(tau, dtype=float)
    return np.maximum(tau - tau_y, 0.0) / eta_p


def end_length_disk_estimate(kappa, gap_over_Ri):
    """Extra length ``Delta L / R_i`` of a flat-bottomed bob if the liquid under it is in
    torsional flow between parallel disks (Newtonian liquid, corners ignored)."""
    k = _kappa(kappa)
    return (1.0 - k * k) / (8.0 * np.asarray(gap_over_Ri, dtype=float))


def ellis_stress(rate, eta0, tau_half, alpha):
    """Stress of the Ellis model at a given shear rate, by bisection on :func:`ellis_rate`."""
    if eta0 <= 0.0 or tau_half <= 0.0 or alpha <= 0.0:
        raise ValueError("eta0, tau_half and alpha must be positive")
    rate = np.asarray(rate, dtype=float)
    if np.any(~np.isfinite(rate)) or np.any(rate < 0.0):
        raise ValueError("the shear rate must be non-negative and finite")
    lo = np.zeros_like(rate)
    pos = rate > 0.0
    safe_r = np.where(pos, rate, 1.0)
    pl_bound = tau_half * (eta0 * safe_r / tau_half) ** (1.0 / alpha)
    hi = np.where(pos, np.maximum(np.minimum(eta0 * safe_r, pl_bound), 1e-300), 1e-300)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        with np.errstate(over="ignore"):
            above = ellis_rate(mid, eta0, tau_half, alpha) > rate
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
        if np.all(hi - lo <= 1e-15 * np.maximum(hi, 1e-300)):
            break
    return np.where(rate == 0.0, 0.0, 0.5 * (lo + hi))
