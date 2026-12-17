"""Sliding plates: simple shear, its start-up and its limit in oscillation.

A liquid of viscosity ``eta`` and density ``rho`` fills the gap ``h`` between two parallel
plates.  The plate at ``y = 0`` moves in its own plane, the plate at ``y = h`` is fixed.
Times are made dimensionless with the diffusion time of momentum across the gap,
``T = nu t / h^2`` with ``nu = eta / rho``; frequencies with ``Omega = omega h^2 / nu``.
Stresses are given relative to the ideal value ``eta V / h`` of homogeneous simple shear.

NumPy only.  Functions refuse inputs outside their range.
"""

from __future__ import annotations

import math

import numpy as np

#: Below this dimensionless time the image (error-function) form of the series is used.
T_SWITCH = 0.1


def diffusion_time(h, eta, rho):
    """Diffusion time of momentum across the gap, ``rho h^2 / eta`` (s)."""
    for name, val in (("h", h), ("eta", eta), ("rho", rho)):
        arr = np.asarray(val, dtype=float)
        if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError(f"{name} must be positive and finite")
    return rho * h * h / eta


def startup_velocity(y, T, n_terms=200):
    """Velocity ``u / V`` at ``y / h`` (0 = moving plate, 1 = fixed plate) at time ``T > 0``.

    Fourier series of the start-up problem: the plate at ``y = 0`` is set in motion with
    speed ``V`` at ``T = 0`` in a liquid at rest.
    """
    y_arr = np.asarray(y, dtype=float)
    if np.any(~np.isfinite(y_arr)) or np.any(y_arr < 0.0) or np.any(y_arr > 1.0):
        raise ValueError("y / h must lie in [0, 1]")
    T_val = float(T)
    if not math.isfinite(T_val) or T_val <= 0.0:
        raise ValueError("T must be positive and finite")
    if T_val < T_SWITCH:
        # Image (complementary error function) series avoids Gibbs ringing at small T
        inv_2sqrtT = 0.5 / math.sqrt(T_val)
        flat = y_arr.ravel()
        out_flat = np.empty_like(flat)
        for idx, yv in enumerate(flat):
            total = 0.0
            for m in range(25):
                term = math.erfc((2.0 * m + yv) * inv_2sqrtT) - math.erfc((2.0 * m + 2.0 - yv) * inv_2sqrtT)
                total += term
                if abs(term) <= 1e-17:
                    break
            out_flat[idx] = total
        out = out_flat.reshape(y_arr.shape)
        return float(out) if y_arr.ndim == 0 else out
    n = np.arange(1, n_terms + 1, dtype=float)
    terms = np.sin(np.pi * y_arr[..., None] * n) * np.exp(-((n * np.pi) ** 2) * T_val) / n
    out = 1.0 - y_arr - (2.0 / np.pi) * terms.sum(axis=-1)
    return float(out) if y_arr.ndim == 0 else out


def startup_stress(T, plate="fixed", form="auto"):
    """Shear stress on a plate during start-up, relative to its steady value ``eta V / h``.

    ``plate`` is ``"fixed"`` (the stress rises from zero) or ``"moving"`` (it falls from
    infinity).  Two forms of the same solution are available: the Fourier series
    (``form="modes"``), which converges fast at long times, and the sum over images
    (``form="images"``), which converges fast at short times; ``"auto"`` picks by ``T``.
    """
    T = np.asarray(T, dtype=float)
    if np.any(~np.isfinite(T)) or np.any(T <= 0.0):
        raise ValueError("T must be positive and finite")
    if plate not in ("fixed", "moving"):
        raise ValueError("plate must be 'fixed' or 'moving'")
    if form not in ("auto", "modes", "images"):
        raise ValueError("form must be 'auto', 'modes' or 'images'")
    T_flat = np.atleast_1d(T).ravel()
    out = np.empty_like(T_flat)

    def _modes(tv):
        n = np.arange(1, 400, dtype=float)
        sign = (-1.0) ** n if plate == "fixed" else 1.0
        return 1.0 + 2.0 * (sign * np.exp(-((n * np.pi) ** 2) * tv[:, None])).sum(-1)

    def _images(tv):
        m = np.arange(0, 60, dtype=float)
        if plate == "fixed":
            return 2.0 / np.sqrt(np.pi * tv) * np.exp(-((2.0 * m + 1.0) ** 2) / (4.0 * tv[:, None])).sum(-1)
        return (1.0 + 2.0 * np.exp(-((m + 1.0) ** 2) / tv[:, None]).sum(-1)) / np.sqrt(np.pi * tv)

    if form == "modes":
        out = _modes(T_flat)
    elif form == "images":
        out = _images(T_flat)
    else:
        small = T_flat < T_SWITCH
        if np.any(small):
            out[small] = _images(T_flat[small])
        if np.any(~small):
            out[~small] = _modes(T_flat[~small])
    return out.reshape(T.shape) if T.ndim else float(out[0])


def startup_time(tolerance, plate="fixed"):
    """Dimensionless time after which the plate stress stays within ``tolerance`` of steady."""
    if not math.isfinite(float(tolerance)) or not 0.0 < float(tolerance) < 0.5:
        raise ValueError("tolerance must lie in (0, 0.5)")
    if plate not in ("fixed", "moving"):
        raise ValueError("plate must be 'fixed' or 'moving'")
    n = np.arange(1, 400, dtype=float)
    sign = (-1.0) ** n if plate == "fixed" else 1.0

    def _dev(tv: float) -> float:
        if tv < T_SWITCH:
            return abs(startup_stress(tv, plate, form="images") - 1.0)
        return abs(float(2.0 * np.sum(sign * np.exp(-((n * np.pi) ** 2) * tv))))

    lo, hi = 1e-4, 10.0
    while _dev(hi) > tolerance:
        hi *= 2.0
        if hi > 1e6:
            raise ValueError("tolerance is below floating-point resolution")
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if _dev(mid) > tolerance:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    return math.sqrt(lo * hi)


def oscillation_factor(Omega, plate="fixed"):
    """Complex ratio of the plate stress to the ideal stress ``eta V / h`` in oscillation.

    The moving plate has velocity ``V exp(i omega t)``; ``Omega = omega rho h^2 / eta``.
    With ``k h = sqrt(i Omega)`` the ratio is ``k h / sinh(k h)`` on the fixed plate and
    ``k h / tanh(k h)`` on the moving plate.  Both tend to 1 for ``Omega -> 0`` (gap loading).
    """
    Omega = np.asarray(Omega, dtype=float)
    if np.any(~np.isfinite(Omega)) or np.any(Omega < 0.0):
        raise ValueError("Omega must be non-negative and finite")
    if plate not in ("fixed", "moving"):
        raise ValueError("plate must be 'fixed' or 'moving'")
    small = Omega < 1e-6
    safe = np.where(small, 1.0, Omega)
    kh = np.sqrt(1j * safe)
    with np.errstate(over="ignore", invalid="ignore"):
        if plate == "fixed":
            out = 2.0 * kh * np.exp(-kh) / (1.0 - np.exp(-2.0 * kh))
            taylor = 1.0 - 1j * Omega / 6.0 - 7.0 * Omega**2 / 360.0
        else:
            out = kh * (1.0 + np.exp(-2.0 * kh)) / (1.0 - np.exp(-2.0 * kh))
            taylor = 1.0 + 1j * Omega / 3.0 + Omega**2 / 45.0
    return np.where(small, taylor, out)


def apparent_moduli(omega, h, eta, rho, plate="fixed"):
    """Apparent ``(G', G'')`` of a Newtonian liquid when the gap is assumed to be in simple shear.

    The true values are ``G' = 0`` and ``G'' = eta omega``.
    """
    diffusion_time(h, eta, rho)
    factor = oscillation_factor(omega * rho * h * h / eta, plate)
    G = 1j * omega * eta * factor
    return G.real, G.imag


def simulate(plate_velocity, T_end, n_y=100, n_t=1000, theta=0.5):
    """Finite-difference solution of ``du/dT = d2u/dy2`` between the plates.

    ``plate_velocity(T)`` is the velocity of the plate at ``y = 0``; the plate at ``y = 1``
    is fixed and the liquid starts from rest.  Central differences in ``y`` on ``n_y``
    intervals; the theta scheme in time (``theta = 1`` backward Euler, ``0.5`` Crank-Nicolson).
    Returns ``(T, stress_moving, stress_fixed)`` with the stresses in units of ``eta V / h``,
    from one-sided second-order differences at the plates.
    """
    if not math.isfinite(float(T_end)) or float(T_end) <= 0.0:
        raise ValueError("T_end must be positive and finite")
    if n_y < 4 or n_t < 1:
        raise ValueError("n_y >= 4 and n_t >= 1 are needed")
    if not 0.5 <= theta <= 1.0:
        raise ValueError("theta must lie in [0.5, 1]")
    dy, dt = 1.0 / n_y, T_end / n_t
    r = dt / dy**2
    m = n_y - 1                                   # interior points
    # tridiagonal matrix (I - theta r L), factorised once (Thomas algorithm)
    diag = np.full(m, 1.0 + 2.0 * theta * r)
    off = -theta * r
    c_prime = np.zeros(m)
    denom = np.zeros(m)
    denom[0] = diag[0]
    for i in range(1, m):
        c_prime[i - 1] = off / denom[i - 1]
        denom[i] = diag[i] - off * c_prime[i - 1]
    u = np.zeros(n_y + 1)
    T = dt * np.arange(n_t + 1)
    s_mov, s_fix = np.zeros(n_t + 1), np.zeros(n_t + 1)
    u[0] = plate_velocity(0.0)

    def stresses(u):
        return (-(-3 * u[0] + 4 * u[1] - u[2]) / (2 * dy), -(3 * u[-1] - 4 * u[-2] + u[-3]) / (2 * dy))

    s_mov[0], s_fix[0] = stresses(u)
    for k in range(n_t):
        u_new0 = plate_velocity(T[k + 1])
        lap = u[:-2] - 2.0 * u[1:-1] + u[2:]
        rhs = u[1:-1] + (1.0 - theta) * r * lap
        rhs[0] += theta * r * u_new0
        d = np.empty(m)
        d[0] = rhs[0] / denom[0]
        for i in range(1, m):
            d[i] = (rhs[i] - off * d[i - 1]) / denom[i]
        x = np.empty(m)
        x[-1] = d[-1]
        for i in range(m - 2, -1, -1):
            x[i] = d[i] - c_prime[i] * x[i + 1]
        u[0], u[1:-1], u[-1] = u_new0, x, 0.0
        s_mov[k + 1], s_fix[k + 1] = stresses(u)
    return T, s_mov, s_fix
