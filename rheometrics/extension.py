"""Uniaxial extension of a filament.

A rod of liquid of length ``L`` and cross-section ``A`` is pulled at its ends with the
force ``f``.  The module has the working equations, the stress of a Maxwell liquid in
extension, the corrections for surface tension and weight, and a model of the filament
as a row of slices that share the force, which shows how a small defect grows.

Conventions: stress positive in tension; the extension rate is ``d ln L / dt``.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

G_ACC = 9.80665


# ---------------------------------------------------------------------------------------
# Working equations
# ---------------------------------------------------------------------------------------
def length(t, L0, rate):
    """Length for a constant extension rate, ``L0 exp(rate t)``."""
    return L0 * np.exp(rate * np.asarray(t, dtype=float))


def hencky_strain(L, L0):
    """Hencky strain ``ln(L / L0)``."""
    return np.log(np.asarray(L, dtype=float) / L0)


def rate_rotating_clamps(Omega, clamp_radius, L0, clamps=2, slip=0.0):
    """Extension rate between rotating clamps a fixed distance ``L0`` apart.

    ``clamps`` is 1 (one end fixed) or 2; ``slip`` is the fraction by which the sample
    surface is slower than the clamp surface.
    """
    if clamps not in (1, 2):
        raise ValueError("clamps must be 1 or 2")
    return clamps * Omega * clamp_radius * (1.0 - slip) / L0


def tensile_stress(f, A0, strain):
    """Tensile stress ``f exp(strain) / A0`` of a uniform incompressible sample."""
    return np.asarray(f, dtype=float) * np.exp(np.asarray(strain, dtype=float)) / A0


def surface_tension_stress(gamma, R, L=None):
    """Part of ``f / A`` that is carried by the surface tension, ``(gamma / R)(1 - 2R / L)``.

    The term ``2R / L`` belongs to end faces that are liquid surfaces; with ``L=None``
    (ends held by solid clamps) it is left out.
    """
    R = np.asarray(R, dtype=float)
    if L is None:
        return gamma / R
    return gamma / R * (1.0 - 2.0 * R / np.asarray(L, dtype=float))


def weight_stress(delta_rho, L, g=G_ACC):
    """Extra tensile stress at the top of a vertical sample, ``delta_rho g L``."""
    return delta_rho * g * np.asarray(L, dtype=float)


# ---------------------------------------------------------------------------------------
# Maxwell liquid (upper-convected) in uniaxial extension
# ---------------------------------------------------------------------------------------
def maxwell_stress_growth(t, rate, G, lam):
    """Polymer stresses ``(tau_zz, tau_rr)`` after the start of extension at a constant rate."""
    t = np.asarray(t, dtype=float)
    a, b = 1.0 - 2.0 * lam * rate, 1.0 + lam * rate
    if abs(a) < 1e-12:
        zz = 2.0 * G * rate * t
    else:
        zz = 2.0 * G * lam * rate / a * (1.0 - np.exp(-a * t / lam))
    rr = -G * lam * rate / b * (1.0 - np.exp(-b * t / lam))
    return zz, rr


def maxwell_viscosity_growth(t, rate, G, lam, eta_s=0.0):
    """Transient extensional viscosity ``(tau_zz - tau_rr) / rate + 3 eta_s``; modes may be arrays."""
    G, lam = np.atleast_1d(np.asarray(G, dtype=float)), np.atleast_1d(np.asarray(lam, dtype=float))
    total = 3.0 * eta_s * np.ones_like(np.asarray(t, dtype=float))
    for g, l in zip(G, lam):
        zz, rr = maxwell_stress_growth(t, rate, g, l)
        total = total + (zz - rr) / rate
    return total


def maxwell_viscosity_steady(rate, G, lam, eta_s=0.0):
    """Steady extensional viscosity ``3 G lam / ((1 - 2 lam rate)(1 + lam rate)) + 3 eta_s`` for ``lam rate < 1/2``."""
    rate = np.asarray(rate, dtype=float)
    if np.any(lam * rate >= 0.5):
        raise ValueError("no steady state for lam * rate >= 1/2")
    return 3.0 * G * lam / ((1.0 - 2.0 * lam * rate) * (1.0 + lam * rate)) + 3.0 * eta_s


# ---------------------------------------------------------------------------------------
# A filament as a row of slices
# ---------------------------------------------------------------------------------------
def newtonian_slices(L, area0, length0, viscosity=None):
    """Areas of the slices of a Newtonian filament stretched to the total length ``L``.

    Every slice carries the same force, so that ``eta_i dA_i/dt`` is the same for all:
    ``A_i = A_i0 - Q / eta_i`` with one number ``Q`` fixed by the total length,
    ``sum_i V_i / A_i = L``, found by bisection.  ``viscosity`` holds relative viscosities
    (default one).  Returns ``(areas, Q)``.
    """
    area0, length0 = np.asarray(area0, dtype=float), np.asarray(length0, dtype=float)
    eta = np.ones_like(area0) if viscosity is None else np.asarray(viscosity, dtype=float)
    vol = area0 * length0
    if L < length0.sum():
        raise ValueError("L must not be smaller than the initial length")
    lo, hi = 0.0, float(np.min(area0 * eta))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.sum(vol / (area0 - mid / eta)) < L:
            lo = mid
        else:
            hi = mid
    Q = 0.5 * (lo + hi)
    return area0 - Q / eta, Q


def defect_strain_limit(defect):
    """Nominal Hencky strain at which a Newtonian filament breaks, ``ln(1 / defect)``.

    ``defect`` is the relative deficit of area, or of viscosity, of a short part of a long sample.
    """
    defect = np.asarray(defect, dtype=float)
    if np.any(defect <= 0) or np.any(defect >= 1):
        raise ValueError("defect must lie between 0 and 1")
    return np.log(1.0 / defect)


def simulate_slices(t, rate, area0, length0, model="newtonian", lam=1.0, modulus=1.0, viscosity=None, substeps=20):
    """Stretch a filament of slices at the nominal rate ``rate`` (total length ``L0 exp(rate t)``).

    All slices carry the same force ``F`` and their rates satisfy ``sum_i l_i rate_i = dL/dt``.

    ``model="newtonian"``: ``F = 3 eta_i A_i rate_i`` with unit viscosity times the relative
    ``viscosity`` of each slice.

    ``model="maxwell"``: one upper-convected Maxwell mode ``(modulus, lam)`` without solvent,
    with the modulus of each slice multiplied by ``viscosity``.  The stress is continuous in
    time, so the force balance ``F = A_i (tau_zz,i - tau_rr,i)`` is used in differentiated
    form, ``dF/dt = A_i [rate_i (tau_zz + 2 tau_rr + 3 G) - (tau_zz - tau_rr) / lam]``,
    which is linear in the rates.

    Classical Runge-Kutta steps, ``substeps`` per interval of ``t``.  Returns a dict with
    ``area`` (times by slices), ``force`` and ``strain`` (nominal).
    """
    t = np.asarray(t, dtype=float)
    area0, length0 = np.asarray(area0, dtype=float), np.asarray(length0, dtype=float)
    rel = np.ones_like(area0) if viscosity is None else np.asarray(viscosity, dtype=float)
    vol = area0 * length0
    L0 = length0.sum()
    n = area0.size
    if model not in ("newtonian", "maxwell"):
        raise ValueError("model must be 'newtonian' or 'maxwell'")

    def split(time, y):
        A = np.exp(y[:n])
        ell = vol / A
        dL = rate * L0 * math.exp(rate * time)
        if model == "newtonian":
            F = dL / np.sum(ell / (3.0 * rel * A))
            return A, F / (3.0 * rel * A), F, None
        zz, rr = y[n:2 * n], y[2 * n:3 * n]
        den = zz + 2.0 * rr + 3.0 * modulus * rel
        relax = (zz - rr) / lam
        dF = (dL - np.sum(ell * relax / den)) / np.sum(ell / (A * den))
        return A, (dF / A + relax) / den, y[-1], dF

    def rhs(time, y):
        A, e, F, dF = split(time, y)
        if model == "newtonian":
            return -e
        zz, rr = y[n:2 * n], y[2 * n:3 * n]
        g = modulus * rel
        return np.concatenate([-e, 2.0 * e * zz - zz / lam + 2.0 * g * e, -e * rr - rr / lam - g * e, [dF]])

    y = np.log(area0) if model == "newtonian" else np.concatenate([np.log(area0), np.zeros(2 * n + 1)])
    areas, forces = [area0.copy()], [split(t[0], y)[2]]
    for k in range(t.size - 1):
        h = (t[k + 1] - t[k]) / substeps
        time = t[k]
        for _ in range(substeps):
            k1 = rhs(time, y)
            k2 = rhs(time + 0.5 * h, y + 0.5 * h * k1)
            k3 = rhs(time + 0.5 * h, y + 0.5 * h * k2)
            k4 = rhs(time + h, y + h * k3)
            y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            time += h
        areas.append(np.exp(y[:n]))
        forces.append(split(t[k + 1], y)[2])
    return {"area": np.array(areas), "force": np.array(forces), "strain": rate * (t - t[0])}
