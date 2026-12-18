"""Lubricated squeezing: equibiaxial extension.

A disk of liquid of thickness ``L`` is compressed between plates that are covered with
thin films of a much less viscous lubricant, of thickness ``delta`` each.  If the films
carry no shear stress the sample stretches equally in all radial directions at the rate
``-(1/2L) dL/dt``.  The module has the working equations, the Maxwell liquid in biaxial
extension, estimates of how the lubricant film thins and adds to the force, and the similarity
solution of creeping flow for two Newtonian layers, which keeps the shear in the sample.

Conventions: stress positive in tension; the biaxial rate is the radial rate of extension.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

from .extension import _phi1


# ---------------------------------------------------------------------------------------
# Working equations
# ---------------------------------------------------------------------------------------
def biaxial_strain(L, L0):
    """Biaxial Hencky strain ``-(1/2) ln(L / L0)``."""
    L_arr = np.asarray(L, dtype=float)
    eps = -0.5 * np.log(L_arr / L0)
    out = np.where(np.abs(eps) < 1e-14, 0.0, eps)
    return float(out) if L_arr.ndim == 0 and np.ndim(L0) == 0 else out


def biaxial_rate(L, dLdt):
    """Biaxial extension rate ``-(1 / 2L) dL/dt``."""
    return -0.5 * np.asarray(dLdt, dtype=float) / np.asarray(L, dtype=float)


def sample_radius(L, L0, r0):
    """Radius of a sample of constant volume, ``r0 sqrt(L0 / L)``."""
    return r0 * np.sqrt(L0 / np.asarray(L, dtype=float))


def stress(f, radius):
    """Stress difference ``f / (pi radius^2)`` that drives the flow (radial minus axial stress)."""
    return np.asarray(f, dtype=float) / (math.pi * np.asarray(radius, dtype=float) ** 2)


def thickness_constant_force(t, L0, f, eta, radius=None, volume=None):
    """Thickness of a perfectly lubricated Newtonian sample under a constant force.

    With ``radius`` the plates are full and the stress is constant:
    ``L = L0 exp(-f t / (3 pi R^2 eta))``.  With ``volume`` the sample is smaller than the
    plates and spreads: ``1/L = 1/L0 + f t / (3 eta V)``.
    """
    t = np.asarray(t, dtype=float)
    if (radius is None) == (volume is None):
        raise ValueError("give either radius or volume")
    if radius is not None:
        return L0 * np.exp(-f * t / (3.0 * math.pi * radius**2 * eta))
    return 1.0 / (1.0 / L0 + f * t / (3.0 * eta * volume))


# ---------------------------------------------------------------------------------------
# Maxwell liquid (upper-convected) in equibiaxial extension
# ---------------------------------------------------------------------------------------
def maxwell_stress_growth(t, rate, G, lam):
    """Polymer stresses ``(tau_rr, tau_zz)`` after the start of biaxial extension at a constant rate."""
    if not (math.isfinite(float(lam)) and lam > 0.0):
        raise ValueError("lam must be positive and finite")
    t_arr = np.asarray(t, dtype=float)
    rate_arr = np.asarray(rate, dtype=float)
    xa = (1.0 - 2.0 * lam * rate_arr) * t_arr / lam
    xb = (1.0 + 4.0 * lam * rate_arr) * t_arr / lam
    rr = 2.0 * G * rate_arr * t_arr * _phi1(xa)
    zz = -4.0 * G * rate_arr * t_arr * _phi1(xb)
    return rr, zz


def maxwell_viscosity_growth(t, rate, G, lam):
    """Transient biaxial viscosity ``(tau_rr - tau_zz) / rate``."""
    if not (math.isfinite(float(lam)) and lam > 0.0):
        raise ValueError("lam must be positive and finite")
    t_arr = np.asarray(t, dtype=float)
    rate_arr = np.asarray(rate, dtype=float)
    xa = (1.0 - 2.0 * lam * rate_arr) * t_arr / lam
    xb = (1.0 + 4.0 * lam * rate_arr) * t_arr / lam
    out = G * t_arr * (2.0 * _phi1(xa) + 4.0 * _phi1(xb))
    return out if (np.ndim(t) or np.ndim(rate)) else float(out)


def maxwell_viscosity_steady(rate, G, lam):
    """Steady biaxial viscosity ``6 G lam / ((1 - 2 lam rate)(1 + 4 lam rate))`` for ``-1/4 < lam rate < 1/2``."""
    if not (math.isfinite(float(lam)) and lam > 0.0):
        raise ValueError("lam must be positive and finite")
    rate = np.asarray(rate, dtype=float)
    wi = lam * rate
    if np.any(~np.isfinite(wi)) or np.any(wi >= 0.5) or np.any(wi <= -0.25):
        raise ValueError("no steady state outside -1/4 < lam * rate < 1/2")
    return 6.0 * G * lam / ((1.0 - 2.0 * wi) * (1.0 + 4.0 * wi))


# ---------------------------------------------------------------------------------------
# The film during a test: estimates for a sample in plug flow
# ---------------------------------------------------------------------------------------
def shear_number(L, delta, eta, eta_L, R):
    """``eta_L R^2 / (eta delta L)``: shear stress of the film against the extensional stress of the sample."""
    return eta_L * R**2 / (eta * np.asarray(delta, dtype=float) * np.asarray(L, dtype=float))


def film_thickness(strain, delta0):
    """Film thickness ``delta0 exp(-strain)`` of a thin film carried along by the sample (plates full)."""
    return delta0 * np.exp(-np.asarray(strain, dtype=float))


def force_factor(L, delta, eta, eta_L, R):
    """Measured force over the force of perfect lubrication, ``1 + eta_L R^2 / (12 eta delta L)``.

    The film is sheared between the plate and the sample surface, which moves at the
    radial speed ``rate * r``; the shear stress on the two faces of the sample is balanced
    by a pressure that adds to the force.  Thin film, sample in plug flow.
    """
    return 1.0 + shear_number(L, delta, eta, eta_L, R) / 12.0


def strain_limit(shear_number0, tolerance):
    """Biaxial strain at which the force exceeds that of perfect lubrication by ``tolerance``.

    With the film thinning as ``exp(-strain)`` and the sample as ``exp(-2 strain)`` the
    shear number grows as ``exp(3 strain)``, so the limit is
    ``(1/3) ln(12 tolerance / shear_number0)`` (zero if the test starts beyond it).
    """
    sn0 = np.asarray(shear_number0, dtype=float)
    tol = np.asarray(tolerance, dtype=float)
    if np.any(sn0 <= 0.0) or np.any(tol <= 0.0):
        raise ValueError("shear_number0 and tolerance must be positive")
    x = 12.0 * tol / sn0
    out = np.maximum(np.log(x) / 3.0, 0.0)
    return float(out) if (np.ndim(shear_number0) == 0 and np.ndim(tolerance) == 0) else out


# ---------------------------------------------------------------------------------------
# Two Newtonian layers: similarity solution of creeping flow
# ---------------------------------------------------------------------------------------
def two_layer_mobilities(L, delta, eta, eta_L):
    """Integrals ``(M_s, M_L)`` of the radial velocity over half the sample and over one film.

    The radial velocity is ``r phi(z)`` with ``eta phi'' = -G`` in each layer, no slip at
    the plate ``z = h = L/2 + delta`` and symmetry at the mid-plane.  The integrals of
    ``phi`` are ``G M_s`` over ``0 < z < a = L/2`` and ``G M_L`` over the film:
    ``M_s = a^3 / (3 eta) + a delta (2 a + delta) / (2 eta_L)``,
    ``M_L = delta^2 (3 a + 2 delta) / (6 eta_L)``.
    """
    a = 0.5 * np.asarray(L, dtype=float)
    d = np.asarray(delta, dtype=float)
    m_s = a**3 / (3.0 * eta) + a * d * (2.0 * a + d) / (2.0 * eta_L)
    m_l = d**2 * (3.0 * a + 2.0 * d) / (6.0 * eta_L)
    return m_s, m_l


def two_layer_force_coefficient(R, L, delta, eta, eta_L, edge=True):
    """Force per unit ``G``: ``f = G * coefficient``.

    ``pi R^2 (R^2 / 4 + K)``; the first term is the lubrication pressure, and ``K`` comes
    from the normal viscous stresses with the condition that the radial force on the rim
    of the sample vanishes.  ``edge=False`` drops ``K`` (lubrication theory).
    """
    a = 0.5 * np.asarray(L, dtype=float)
    d = np.asarray(delta, dtype=float)
    phi_i = d * (2.0 * a + d) / (2.0 * eta_L)
    k = 0.0
    if edge:
        k = 4.0 * (eta * phi_i + a**2 / 3.0) + 2.0 * (eta - eta_L) * phi_i
    return math.pi * R**2 * (R**2 / 4.0 + k)


def two_layer_rates(f, R, L, delta, eta, eta_L, edge=True):
    """``(dL/dt, d delta/dt)`` of a sample and two films squeezed by the force ``f``; all layers fill the plates."""
    g = f / two_layer_force_coefficient(R, L, delta, eta, eta_L, edge)
    m_s, m_l = two_layer_mobilities(L, delta, eta, eta_L)
    return -4.0 * g * m_s, -2.0 * g * m_l


def two_layer_force_factor(R, L, delta, eta, eta_L):
    """Force over ``6 eta rate pi R^2``, with ``rate = -(1/2L) dL/dt`` of the sample, in the similarity solution."""
    m_s, _ = two_layer_mobilities(L, delta, eta, eta_L)
    rate = 2.0 * m_s / np.asarray(L, dtype=float)          # per unit G
    return two_layer_force_coefficient(R, L, delta, eta, eta_L) / (6.0 * eta * rate * math.pi * R**2)


def two_layer_profile(z, L, delta, eta, eta_L):
    """``phi(z)`` over the mean of ``phi`` in the sample, for ``0 <= z <= L/2 + delta``."""
    z = np.asarray(z, dtype=float)
    a = 0.5 * L
    h = a + delta
    phi = np.where(z <= a, delta * (2.0 * a + delta) / (2.0 * eta_L) + (a - z) * (a + z) / (2.0 * eta),
                   (h - z) * (h + z) / (2.0 * eta_L))
    m_s, _ = two_layer_mobilities(L, delta, eta, eta_L)
    return phi / (m_s / a)


def shear_share(L, delta, eta, eta_L):
    """Share of the radial flow of the sample that is shear (parabolic), not plug."""
    a = 0.5 * np.asarray(L, dtype=float)
    d = np.asarray(delta, dtype=float)
    shear = a**3 / (3.0 * eta)
    return shear / (shear + a * d * (2.0 * a + d) / (2.0 * eta_L))


def two_layer_squeeze(t, f, R, L0, delta0, eta, eta_L, substeps=20, edge=True):
    """Thicknesses ``(L, delta)`` against time under a constant force (fourth-order Runge-Kutta on the logarithms)."""
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2 or np.any(~np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be finite and strictly increasing with at least two points")
    if not (R > 0 and L0 > 0 and delta0 > 0 and eta > 0 and eta_L > 0 and substeps >= 1):
        raise ValueError("R, L0, delta0, eta, eta_L and substeps must be positive")

    def rhs(y):
        L, d = math.exp(y[0]), math.exp(y[1])
        dL, dd = two_layer_rates(f, R, L, d, eta, eta_L, edge)
        return np.array([dL / L, dd / d])

    y = np.array([math.log(L0), math.log(delta0)])
    out = [y.copy()]
    for k in range(t.size - 1):
        step = (t[k + 1] - t[k]) / substeps
        for _ in range(substeps):
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * step * k1)
            k3 = rhs(y + 0.5 * step * k2)
            k4 = rhs(y + step * k3)
            y = y + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        out.append(y.copy())
    out = np.exp(np.array(out))
    out[0, 0] = float(L0)
    out[0, 1] = float(delta0)
    return out[:, 0], out[:, 1]
