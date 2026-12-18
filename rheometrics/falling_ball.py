"""Falling-ball viscometer: Stokes law, wall effect, inertia and the start-up transient.

Everything here needs NumPy only.  The more complete solutions that the notebooks use
as independent checks (the exact start-up solution and a numerical Laplace inversion)
live in :mod:`rheometrics.reference`.

Conventions
-----------
* SI units throughout.  ``d`` is the ball diameter, ``D`` the tube diameter,
  ``lam = d / D`` the diameter ratio.
* ``eta`` is the Newtonian viscosity, ``rho_s`` and ``rho_f`` the densities of ball and liquid.
* The Reynolds number ``Re = rho_f * U * d / eta`` is based on the ball *diameter*.
* The drag on the ball is written ``F = 3 pi eta d U K_wall K_inertia``; both factors are
  at least 1 and tend to 1 for a small ball moving slowly in a wide tube.

Functions refuse inputs outside the range in which their formulas were derived or checked
instead of extrapolating.
"""

from __future__ import annotations

import math

import numpy as np

G = 9.80665  # standard gravity, m s^-2
EULER_GAMMA = 0.5772156649015329

#: Largest diameter ratio for the tube wall factor (approximate solution of Haberman and Sayre).
#: Against the numerical solution in :mod:`rheometrics.reference` the formula is low by 0.3%
#: at lam = 0.4, 1.3% at 0.5, 4.5% at 0.6 and 34% at 0.8, so it is not used beyond 0.5.
LAMBDA_MAX_TUBE = 0.5
#: Largest diameter ratio for the closed-form spherical-container factor.
LAMBDA_MAX_SPHERE = 0.9
#: Largest Reynolds number (diameter based) for the inertia corrections.
RE_MAX = 1.0

#: Coefficients of the Haberman-Sayre wall factor for a sphere on the axis of a tube.
HS_NUMERATOR = 0.75857
HS_DENOMINATOR = (2.1050, 2.0865, 1.7068, 0.72603)  # lam, lam^3, lam^5, lam^6
#: First-order wall coefficients: K = 1 + c * lam + ...
TUBE_FIRST_ORDER = HS_DENOMINATOR[0]
SPHERE_FIRST_ORDER = 9.0 / 4.0


# ----------------------------------------------------------------------------------------
# Input checks
# ----------------------------------------------------------------------------------------

def _positive(name: str, value) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    v = float(value)
    if not (v > 0.0) or not math.isfinite(v):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return v


def _nonnegative(name: str, value) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be non-negative and finite, got {value!r}")
    v = float(value)
    if not (v >= 0.0) or not math.isfinite(v):
        raise ValueError(f"{name} must be non-negative and finite, got {value!r}")
    return v


def _ratio(lam, upper: float, what: str):
    arr = np.asarray(lam, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > upper):
        raise ValueError(f"{what}: diameter ratio must lie in [0, {upper}], got {lam!r}")
    return arr


# ----------------------------------------------------------------------------------------
# Stokes law
# ----------------------------------------------------------------------------------------

def stokes_velocity(d, rho_s, rho_f, eta, g=G):
    """Terminal velocity of a sphere in an unbounded liquid at zero Reynolds number (m/s).

    The weight minus buoyancy, ``(rho_s - rho_f) g pi d^3 / 6``, balances the Stokes drag
    ``3 pi eta d U``.
    """
    if np.any(np.asarray(d, dtype=float) <= 0.0) or np.any(np.asarray(eta, dtype=float) <= 0.0):
        raise ValueError("d and eta must be positive")
    return (rho_s - rho_f) * g * d**2 / (18.0 * eta)


def stokes_viscosity(d, rho_s, rho_f, U, g=G):
    """Viscosity (Pa s) from a measured terminal velocity, with no correction at all."""
    if np.any(np.asarray(d, dtype=float) <= 0.0) or np.any(np.asarray(U, dtype=float) == 0.0):
        raise ValueError("d must be positive and U non-zero")
    return (rho_s - rho_f) * g * d**2 / (18.0 * U)


def reynolds(d, U, rho_f, eta):
    """Reynolds number ``rho_f U d / eta`` based on the ball diameter."""
    if np.any(np.asarray(d, dtype=float) <= 0.0) or np.any(np.asarray(eta, dtype=float) <= 0.0) or np.any(np.asarray(rho_f, dtype=float) < 0.0):
        raise ValueError("d and eta must be positive and rho_f non-negative")
    return rho_f * U * d / eta


# ----------------------------------------------------------------------------------------
# Wall effect
# ----------------------------------------------------------------------------------------

def wall_factor_tube(lam, check_range=True):
    """Drag factor ``K`` of a sphere on the axis of a circular tube.

    Approximate solution of Haberman and Sayre (1958).  ``K = F / F_unbounded`` at equal
    velocity, so a ball in a tube falls ``K`` times more slowly than in an unbounded liquid.
    Used for ``0 <= lam <= 0.5``, where it is within 1.3% of the numerical solution.
    ``check_range=False`` evaluates the formula up to ``lam = 0.9`` for comparisons only.
    """
    lam = _ratio(lam, LAMBDA_MAX_TUBE if check_range else 0.9, "wall_factor_tube")
    c1, c3, c5, c6 = HS_DENOMINATOR
    num = 1.0 - HS_NUMERATOR * lam**5
    den = 1.0 - c1 * lam + c3 * lam**3 - c5 * lam**5 + c6 * lam**6
    return num / den


def wall_factor_spherical_container(lam):
    """Exact Stokes drag factor of a sphere at the centre of a spherical container.

    ``K = (1 - lam^5) / (1 - 9/4 lam + 5/2 lam^3 - 9/4 lam^5 + lam^6)`` with ``lam`` the
    ratio of the radii.  Valid for ``0 <= lam <= 0.9``.
    """
    lam = _ratio(lam, LAMBDA_MAX_SPHERE, "wall_factor_spherical_container")
    num = 1.0 - lam**5
    den = 1.0 - 2.25 * lam + 2.5 * lam**3 - 2.25 * lam**5 + lam**6
    return num / den


def container_stream_function_constants(lam, a=1.0, U=1.0):
    """Constants ``(A, B, C, D)`` of the Stokes stream function in a spherical container.

    The stream function is ``psi = sin^2(theta) (A/r + B r + C r^2 + D r^4)``.  The sphere of
    radius ``a`` moves along the axis with speed ``U``; the container wall at ``b = a/lam`` is
    at rest.  The four constants follow from the four boundary conditions
    ``f(a) = U a^2 / 2``, ``f'(a) = U a``, ``f(b) = 0`` and ``f'(b) = 0``.
    """
    lam = float(_ratio(lam, LAMBDA_MAX_SPHERE, "container_stream_function_constants"))
    if lam == 0.0:
        raise ValueError("lam must be positive for a finite container")
    a = _positive("a", a)
    U = float(U)
    if not math.isfinite(U):
        raise ValueError(f"U must be finite, got {U!r}")
    b = a / lam
    M = np.zeros((4, 4))
    rhs = np.zeros(4)
    for row, (r, f_value, fp_value) in enumerate(((a, U * a**2 / 2.0, U * a), (b, 0.0, 0.0))):
        M[2 * row] = (1.0 / r, r, r**2, r**4)
        M[2 * row + 1] = (-1.0 / r**2, 1.0, 2.0 * r, 4.0 * r**3)
        rhs[2 * row] = f_value
        rhs[2 * row + 1] = fp_value
    return tuple(np.linalg.solve(M, rhs))


def spherical_container_factor_from_stream_function(lam):
    """Drag factor from the stream function: ``F = 8 pi eta B`` divided by ``6 pi eta a U``."""
    _, B, _, _ = container_stream_function_constants(lam)
    return 4.0 * abs(B) / 3.0


# ----------------------------------------------------------------------------------------
# Inertia
# ----------------------------------------------------------------------------------------

def _re_checked(Re):
    arr = np.asarray(Re, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > RE_MAX):
        raise ValueError(f"inertia correction: Re must lie in [0, {RE_MAX}], got {Re!r}")
    return arr


def inertia_factor_oseen(Re):
    """Oseen's correction to the Stokes drag, ``1 + 3 Re / 16``, with ``Re`` on the diameter."""
    return 1.0 + 3.0 * _re_checked(Re) / 16.0


def inertia_factor_chester_breach(Re):
    """Drag factor of the matched-asymptotic expansion of Proudman and Pearson and of Chester and Breach.

    With ``Ra = Re / 2`` the Reynolds number on the radius,
    ``1 + 3/8 Ra + 9/40 Ra^2 (ln Ra + gamma + 5/3 ln 2 - 323/360) + 27/80 Ra^3 ln Ra``.
    """
    Ra = _re_checked(Re) / 2.0
    safe = np.where(Ra > 0.0, Ra, 1.0)
    log = np.where(Ra > 0.0, np.log(safe), 0.0)
    return (
        1.0
        + 3.0 * Ra / 8.0
        + 9.0 / 40.0 * Ra**2 * (log + EULER_GAMMA + 5.0 / 3.0 * math.log(2.0) - 323.0 / 360.0)
        + 27.0 / 80.0 * Ra**3 * log
    )


_INERTIA = {
    None: lambda Re: 1.0 + 0.0 * np.asarray(Re, dtype=float),
    "oseen": inertia_factor_oseen,
    "chester_breach": inertia_factor_chester_breach,
}


def _inertia_function(inertia):
    try:
        return _INERTIA[inertia]
    except KeyError:
        raise ValueError(f"inertia must be one of {list(_INERTIA)}, got {inertia!r}") from None


def _wall(d, D):
    if D is None:
        return 1.0
    return float(wall_factor_tube(d / _positive("D", D)))


# ----------------------------------------------------------------------------------------
# The balance of forces, forwards and backwards
# ----------------------------------------------------------------------------------------

def terminal_velocity(d, rho_s, rho_f, eta, D=None, inertia="oseen", g=G):
    """Terminal velocity with wall and inertia corrections, from the force balance.

    Solves ``U K_wall K_inertia(Re(U)) = U_Stokes`` for ``U`` by bisection on ``[0, U_Stokes]``.
    """
    _positive("d", d)
    _positive("eta", eta)
    _positive("g", g)
    _nonnegative("rho_f", rho_f)
    if isinstance(rho_s, bool) or not math.isfinite(float(rho_s)) or rho_s <= rho_f:
        raise ValueError("the ball must be denser than the liquid")
    f_inertia = _inertia_function(inertia)
    target = stokes_velocity(d, rho_s, rho_f, eta, g) / _wall(d, D)
    lo, hi = 0.0, target
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid * float(f_inertia(min(reynolds(d, mid, rho_f, eta), RE_MAX))) > target:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-15 * target:
            break
    U = 0.5 * (lo + hi)
    if inertia is not None and reynolds(d, U, rho_f, eta) > RE_MAX:
        raise ValueError(f"terminal_velocity: Re exceeds {RE_MAX}; the inertia corrections do not apply")
    return U


def viscosity_from_fall(d, rho_s, rho_f, U, D=None, inertia="oseen", g=G, tol=1e-13, max_iter=100):
    """Viscosity from a measured terminal velocity, with wall and inertia corrections.

    ``eta = (rho_s - rho_f) g d^2 / (18 U K_wall K_inertia(Re))``.  The Reynolds number
    contains ``eta`` itself, so the formula is iterated to a fixed point (it converges
    quickly because the inertia factor is close to 1).
    """
    _positive("d", d)
    _positive("U", U)
    _positive("g", g)
    _nonnegative("rho_f", rho_f)
    if isinstance(rho_s, bool) or not math.isfinite(float(rho_s)) or rho_s <= rho_f:
        raise ValueError("the ball must be denser than the liquid")
    f_inertia = _inertia_function(inertia)
    K_w = _wall(d, D)
    eta = stokes_viscosity(d, rho_s, rho_f, U, g) / K_w
    for _ in range(max_iter):
        Re = min(reynolds(d, U, rho_f, eta), RE_MAX)
        new = stokes_viscosity(d, rho_s, rho_f, U, g) / (K_w * float(f_inertia(Re)))
        if abs(new - eta) <= tol * new:
            if inertia is not None and reynolds(d, U, rho_f, new) > RE_MAX:
                raise ValueError(f"viscosity_from_fall: Re exceeds {RE_MAX}; the inertia corrections do not apply")
            return new
        eta = new
    raise RuntimeError("viscosity_from_fall did not converge")


# ----------------------------------------------------------------------------------------
# Start-up: added mass and the Basset history force
# ----------------------------------------------------------------------------------------

def start_up_parameters(d, rho_s, rho_f, eta, g=G, added_mass=True):
    """Coefficients of the start-up equation ``U' = g' - b U - a/sqrt(pi) * int U'(s)/sqrt(t-s) ds``.

    Returns ``(g_eff, a, b, tau, U_stokes)``: the effective acceleration ``g'``, the history
    coefficient ``a``, the Stokes relaxation rate ``b = 1/tau`` and the Stokes velocity.
    The inertia of the ball is ``(rho_s + rho_f / 2) V`` with added mass, or ``rho_s V`` without.
    """
    _positive("d", d)
    _positive("eta", eta)
    _positive("g", g)
    _positive("rho_s", rho_s)
    _nonnegative("rho_f", rho_f)
    R = 0.5 * d
    V = 4.0 / 3.0 * math.pi * R**3
    M = (rho_s + (0.5 * rho_f if added_mass else 0.0)) * V
    F_weight = (rho_s - rho_f) * V * g
    b = 6.0 * math.pi * eta * R / M
    a = 6.0 * R**2 * math.pi * math.sqrt(rho_f * eta) / M
    return F_weight / M, a, b, 1.0 / b, F_weight / (6.0 * math.pi * eta * R)


def simulate_fall(t, d, rho_s, rho_f, eta, history=True, added_mass=True, g=G, drag_factor=1.0):
    """Velocity of a ball released from rest, on the time grid ``t`` (``t[0] = 0``).

    Backward Euler for the Stokes drag and added mass, with the Basset history integral
    treated by product integration: ``U'`` is constant on each time step and the kernel
    ``(t_n - s)^(-1/2)`` is integrated over each step exactly.  The step that ends at the
    present time is taken implicitly, so the scheme is linear in the new velocity.

    ``drag_factor`` multiplies the Stokes drag term only (an approximate way to include a wall
    factor; the history term is left as it is).  The terminal speed is then ``U_Stokes / drag_factor``.
    """
    _positive("drag_factor", drag_factor)
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2 or np.any(~np.isfinite(t)) or t[0] != 0.0 or np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be finite, strictly increasing and start at 0")
    g_eff, a, b, _, _ = start_up_parameters(d, rho_s, rho_f, eta, g, added_mass)
    b *= drag_factor
    c = a / math.sqrt(math.pi) if history else 0.0
    h = np.diff(t)
    U = np.zeros(t.size)
    for n in range(t.size - 1):
        tn1 = t[n + 1]
        past = 0.0
        if c and n > 0:
            weights = 2.0 * (np.sqrt(tn1 - t[:n]) - np.sqrt(tn1 - t[1:n + 1]))
            past = float(np.dot(np.diff(U[: n + 1]) / h[:n], weights))
        last = 2.0 / math.sqrt(h[n]) if c else 0.0  # (2 sqrt(h)) / h
        U[n + 1] = (g_eff + U[n] / h[n] + c * last * U[n] - c * past) / (1.0 / h[n] + b + c * last)
    return U


def distance_fallen(t, U):
    """Distance fallen, by the trapezoidal rule, from the velocity on the grid ``t``."""
    t = np.asarray(t, dtype=float)
    U = np.asarray(U, dtype=float)
    if t.ndim != 1 or U.ndim != 1 or t.size != U.size or t.size < 1:
        raise ValueError("t and U must be non-empty 1D arrays of equal length")
    return np.concatenate(([0.0], np.cumsum(0.5 * (U[1:] + U[:-1]) * np.diff(t))))
