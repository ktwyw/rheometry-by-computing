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
    k = float(kappa)
    if not 0.0 < k < 1.0:
        raise ValueError("kappa = R_i / R_o must lie in (0, 1)")
    return k


def stress(M, r, L):
    """Shear stress at radius ``r`` from the torque ``M`` on a length ``L`` (Pa)."""
    return np.asarray(M, dtype=float) / (2.0 * math.pi * np.asarray(r, dtype=float) ** 2 * L)


def rate_newtonian(Omega, kappa, at="bob"):
    """Shear rate of a Newtonian liquid at the bob (or at the cup), ``2 Omega / (1 - kappa^2)``."""
    k = _kappa(kappa)
    rate = 2.0 * np.asarray(Omega, dtype=float) / (1.0 - k * k)
    return rate if at == "bob" else rate * k * k


def rate_narrow_gap(Omega, kappa):
    """Mean shear rate of the narrow-gap formula, ``Omega R_mean / (R_o - R_i)``."""
    k = _kappa(kappa)
    return np.asarray(Omega, dtype=float) * (1.0 + k) / (2.0 * (1.0 - k))


def rate_power_law(Omega, kappa, n, at="bob"):
    """Shear rate of a power-law liquid of index ``n`` at the bob (or at the cup)."""
    k = _kappa(kappa)
    n = np.asarray(n, dtype=float)
    if np.any(n <= 0):
        raise ValueError("the power-law index must be positive")
    rate = 2.0 * np.asarray(Omega, dtype=float) / (n * (1.0 - k ** (2.0 / n)))
    return rate if at == "bob" else rate * k ** (2.0 / n)


def angular_velocity(tau_bob, kappa, rate_of_stress, n_quad=64):
    """Angular velocity of the bob for a liquid with the flow curve ``rate_of_stress(tau)``.

    ``Omega = (1/2) int_{kappa^2 tau_bob}^{tau_bob} rate(tau) dtau / tau``, evaluated by
    Gauss-Legendre quadrature in ``ln tau``.  ``rate_of_stress`` must accept arrays and may
    return zero below a yield stress.
    """
    k = _kappa(kappa)
    tau_bob = np.atleast_1d(np.asarray(tau_bob, dtype=float))
    if np.any(tau_bob <= 0):
        raise ValueError("the stress on the bob must be positive")
    x, w = np.polynomial.legendre.leggauss(n_quad)
    span = -2.0 * math.log(k)                       # ln(tau_bob / tau_cup)
    ln_tau = np.log(tau_bob)[:, None] - 0.5 * span * (1.0 - x)[None, :]
    values = rate_of_stress(np.exp(ln_tau))
    return 0.25 * span * (values * w).sum(axis=1)


def log_slope(tau, Omega):
    """Local slope ``m = d ln Omega / d ln tau`` of torque-speed data (second-order differences)."""
    tau, Omega = np.asarray(tau, dtype=float), np.asarray(Omega, dtype=float)
    if tau.size < 3 or np.any(np.diff(tau) <= 0) or np.any(Omega <= 0):
        raise ValueError("at least three points with increasing stress and positive speed are needed")
    return np.gradient(np.log(Omega), np.log(tau), edge_order=2)


def rate_from_data(tau_bob, Omega, kappa, method="series", terms=200):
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
    if method == "newtonian":
        return rate_newtonian(Omega, k)
    if method == "narrow":
        return rate_narrow_gap(Omega, k)
    m = log_slope(tau_bob, Omega)
    if method == "power_law":
        return 2.0 * Omega * m / (1.0 - k ** (2.0 * m))
    ln_s = -math.log(k)
    if method == "krieger_elrod":
        m_prime = np.gradient(m, np.log(tau_bob), edge_order=2)
        return Omega / ln_s * (1.0 + m * ln_s + ln_s**2 * (m * m + m_prime) / 3.0)
    if method != "series":
        raise ValueError("unknown method")
    ln_tau, ln_Om = np.log(tau_bob), np.log(Omega)
    m0 = m[0]
    rate = np.zeros_like(Omega)
    for j in range(tau_bob.size):
        total = 0.0
        for i in range(terms):
            lt = ln_tau[j] - 2.0 * i * ln_s
            if lt < ln_tau[0]:
                # power-law continuation: the remaining terms form a geometric series
                Om_here = math.exp(ln_Om[0] + m0 * (lt - ln_tau[0]))
                total += 2.0 * Om_here * m0 / (1.0 - k ** (2.0 * m0))
                break
            total += 2.0 * math.exp(np.interp(lt, ln_tau, ln_Om)) * np.interp(lt, ln_tau, m)
        rate[j] = total
    return rate


def ellis_rate(tau, eta0, tau_half, alpha):
    """Flow curve of the Ellis model, ``rate = (tau / eta0) (1 + (tau / tau_half)^(alpha - 1))``."""
    tau = np.asarray(tau, dtype=float)
    return tau / eta0 * (1.0 + (tau / tau_half) ** (alpha - 1.0))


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
    rate = np.asarray(rate, dtype=float)
    if np.any(rate < 0):
        raise ValueError("the shear rate must not be negative")
    lo = np.zeros_like(rate)
    hi = np.maximum(eta0 * rate, 1e-300)          # the Newtonian stress is an upper bound
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        above = ellis_rate(mid, eta0, tau_half, alpha) > rate
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return 0.5 * (lo + hi)
