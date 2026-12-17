"""Axial flow in an annulus: a slit without side walls.

Liquid flows along the gap between a cylinder of radius ``kappa R`` and a tube of radius
``R`` under the pressure gradient ``G``.  The stress vanishes at the radius ``lam R``
inside the gap; ``lam`` is known in closed form for a Newtonian liquid and is found
numerically for a power-law liquid.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np


def _check(kappa):
    if not 0.0 < kappa < 1.0:
        raise ValueError("kappa must lie between 0 and 1")


def lam_newtonian(kappa):
    """Radius of zero stress over ``R`` for a Newtonian liquid, ``sqrt((1 - kappa^2) / (2 ln(1/kappa)))``."""
    _check(kappa)
    return math.sqrt((1.0 - kappa**2) / (2.0 * math.log(1.0 / kappa)))


def stress_profile(s, lam):
    """Shear stress over ``G R / 2`` at the radius ``s = r/R``: ``s - lam^2 / s`` (negative inside ``lam``)."""
    s = np.asarray(s, dtype=float)
    return s - lam**2 / s


def newtonian_flow_number(kappa):
    """``Q / (pi R^3 (G R / 2 eta))`` of a Newtonian liquid: ``[1 - kappa^4 - (1 - kappa^2)^2 / ln(1/kappa)] / 4``."""
    _check(kappa)
    return (1.0 - kappa**4 - (1.0 - kappa**2) ** 2 / math.log(1.0 / kappa)) / 4.0


def slit_flow_number(kappa, n=1.0):
    """The same flow number from the slit formulas with ``H = R (1 - kappa)`` and ``W = pi R (1 + kappa)``."""
    _check(kappa)
    return (1.0 + kappa) * (1.0 - kappa) ** (2.0 + 1.0 / n) / (2.0 * (2.0 + 1.0 / n))


def _gauss(a, b, n_quad):
    x, w = np.polynomial.legendre.leggauss(n_quad)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def power_law_flow_number(kappa, n, n_quad=96):
    """Flow number ``Q / (pi R^3 (G R / 2m)^(1/n))`` and ``lam`` of a power-law liquid, numerically.

    ``lam`` is fixed by the condition that the velocity vanishes on both walls,
    ``int_kappa^lam (lam^2/s - s)^(1/n) ds = int_lam^1 (s - lam^2/s)^(1/n) ds``, solved by
    bisection; the flow number is ``int_kappa^1 s^2 |rate| sign ds`` after integration by parts.
    Returns ``(flow_number, lam)``.
    """
    _check(kappa)
    if n <= 0:
        raise ValueError("n must be positive")

    def parts(lam):
        s1, w1 = _gauss(kappa, lam, n_quad)
        s2, w2 = _gauss(lam, 1.0, n_quad)
        inner = (lam**2 / s1 - s1) ** (1.0 / n)
        outer = (s2 - lam**2 / s2) ** (1.0 / n)
        return s1, w1, inner, s2, w2, outer

    lo, hi = kappa, 1.0
    for _ in range(200):
        lam = 0.5 * (lo + hi)
        s1, w1, inner, s2, w2, outer = parts(lam)
        if np.sum(inner * w1) > np.sum(outer * w2):
            hi = lam
        else:
            lo = lam
    lam = 0.5 * (lo + hi)
    s1, w1, inner, s2, w2, outer = parts(lam)
    return float(np.sum(s2**2 * outer * w2) - np.sum(s1**2 * inner * w1)), lam


def wall_stress_slit(G, R, kappa):
    """Wall stress of the narrow annulus, ``G R (1 - kappa) / 2``."""
    _check(kappa)
    return 0.5 * np.asarray(G, dtype=float) * R * (1.0 - kappa)


def wall_stresses(G, R, kappa, lam):
    """Stress on the inner and on the outer wall, ``(G R / 2)(lam^2/kappa - kappa)`` and ``(G R / 2)(1 - lam^2)``."""
    G = np.asarray(G, dtype=float)
    return 0.5 * G * R * (lam**2 / kappa - kappa), 0.5 * G * R * (1.0 - lam**2)


def apparent_rate_slit(Q, R, kappa):
    """Apparent wall shear rate of the narrow annulus, ``6 Q / (pi R^3 (1 - kappa)^2 (1 + kappa))``."""
    _check(kappa)
    return 6.0 * np.asarray(Q, dtype=float) / (math.pi * R**3 * (1.0 - kappa) ** 2 * (1.0 + kappa))


def pressure_difference(G, R, kappa, lam, n2_of_stress, n_quad=96):
    """Pressure on the outer wall minus that on the inner wall, ``int N2 / r dr`` across the gap."""
    total = 0.0
    for a, b in ((kappa, lam), (lam, 1.0)):
        s, w = _gauss(a, b, n_quad)
        tau = 0.5 * G * R * np.abs(stress_profile(s, lam))
        total += float(np.sum(n2_of_stress(tau) / s * w))
    return total


def n2_factor_narrow(kappa):
    """Factor ``(1 + kappa) / (2 (1 - kappa))`` in ``N2 = factor * d(tau_w dp) / d tau_w`` (narrow gap)."""
    _check(kappa)
    return (1.0 + kappa) / (2.0 * (1.0 - kappa))
