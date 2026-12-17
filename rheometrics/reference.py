"""More complete solutions used as independent checks (SciPy allowed here).

* :func:`basset_exact`: the exact velocity of a ball released from rest, including added
  mass and the Basset history force, in closed form through the Faddeeva function.
* :func:`inverse_laplace_talbot`: a numerical Laplace inversion (fixed Talbot contour),
  used to check the closed form without using any of its algebra.
* :func:`wall_factor_numerical`: a numerical solution of the Stokes equations for a sphere
  in a tube or in a spherical container (method of fundamental solutions), used to check
  the wall factors.
* :func:`needle_drag_numerical`: the same method for a cylinder with hemispherical ends on
  the axis of a closed tube, used to find the end correction of the falling cylinder.
* :func:`annulus_numerical`: a finite-difference solution of the axial flow in the annulus
  around a long falling cylinder, used to check the closed form.
* :func:`couette_end_numerical`: a finite-difference solution of the swirling flow around a
  flat-bottomed bob in a cup, used to find the end effect of the Couette viscometer; it is
  tested against the exact series :func:`lid_bottom_torque_exact`.
* :func:`taylor_critical`: linear stability of circular Couette flow (onset of Taylor vortices).
* :func:`eccentric_torques_numerical`: two-dimensional Stokes flow between eccentric cylinders.
* :func:`heating_numerical`: plane shear with viscous heating and a temperature-dependent viscosity.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import wofz

from .falling_ball import G, start_up_parameters


def basset_exact(t, d, rho_s, rho_f, eta, g=G, added_mass=True):
    """Exact start-up velocity ``U(t)`` of a ball released from rest (m/s).

    The Laplace transform of the start-up equation is ``g' / (s (s + a sqrt(s) + b))``.  With
    ``z = sqrt(s)`` and the roots ``z1, z2`` of ``z^2 + a z + b = 0``, partial fractions give
    ``U(t) = g' [1/b + C z1 w(z1 sqrt t) + D z2 w(z2 sqrt t)]`` where
    ``w(x) = exp(x^2) erfc(-x)`` is evaluated as ``wofz(-1j x)``.
    """
    t = np.asarray(t, dtype=float)
    if np.any(t <= 0.0):
        raise ValueError("basset_exact needs t > 0")
    g_eff, a, b, _, _ = start_up_parameters(d, rho_s, rho_f, eta, g, added_mass)
    disc = np.sqrt(complex(a * a - 4.0 * b))
    z1 = 0.5 * (-a + disc)
    z2 = 0.5 * (-a - disc)
    C = 1.0 / (z1**2 * (z1 - z2))
    D = 1.0 / (z2**2 * (z2 - z1))
    w1 = wofz(-1j * z1 * np.sqrt(t))
    w2 = wofz(-1j * z2 * np.sqrt(t))
    U = g_eff * (1.0 / b + C * z1 * w1 + D * z2 * w2)
    return U.real


def start_up_transform(s, d, rho_s, rho_f, eta, g=G, added_mass=True):
    """Laplace transform of the start-up velocity, ``g' / (s (s + a sqrt(s) + b))``."""
    g_eff, a, b, _, _ = start_up_parameters(d, rho_s, rho_f, eta, g, added_mass)
    s = np.asarray(s, dtype=complex)
    return g_eff / (s * (s + a * np.sqrt(s) + b))


def inverse_laplace_talbot(F, t, M=32):
    """Numerical inverse Laplace transform on the fixed Talbot contour (Abate and Valko).

    ``F`` is a function of a complex array; ``t`` is a positive scalar or array.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.empty(t.size)
    k = np.arange(1, M)
    theta = k * math.pi / M
    for i, ti in enumerate(t):
        r = 2.0 * M / (5.0 * ti)
        delta = np.empty(M, dtype=complex)
        gamma = np.empty(M, dtype=complex)
        delta[0] = r
        delta[1:] = r * theta * (1.0 / np.tan(theta) + 1j)
        gamma[0] = 0.5 * math.exp(r * ti) * F(np.array([r]))[0]
        s = delta[1:]
        gamma[1:] = np.exp(ti * s) * F(s) * (1.0 + 1j * theta * (1.0 + (1.0 / np.tan(theta)) ** 2)
                                             - 1j / np.tan(theta))
        out[i] = (r / M * np.sum(gamma)).real
    return out


# ----------------------------------------------------------------------------------------
# Numerical Stokes solution for a sphere inside a tube or a spherical container
# ----------------------------------------------------------------------------------------
def _ring_matrix(rho_c, z_c, rho_s, z_s, n_phi):
    """Velocity (u_rho, u_z) at the points ``(rho_c, z_c)`` of the plane ``phi = 0`` due to
    rings of ``n_phi`` point forces (Stokeslets, unit viscosity).  The first half of the
    columns is for unit radial forces, the second half for unit axial forces."""
    phi = 2.0 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    c, s = np.cos(phi), np.sin(phi)
    X = rho_c[:, None, None] - rho_s[None, :, None] * c
    Y = -rho_s[None, :, None] * s + 0.0 * X
    Z = z_c[:, None, None] - z_s[None, :, None] + 0.0 * X
    r2 = X * X + Y * Y + Z * Z
    r = np.sqrt(r2)
    r3 = r2 * r
    f_dot_r = X * c + Y * s                      # radial unit force (c, s, 0)
    u_rho_rad = (c / r + f_dot_r * X / r3).sum(-1)
    u_z_rad = (f_dot_r * Z / r3).sum(-1)
    u_rho_ax = (Z * X / r3).sum(-1)              # axial unit force (0, 0, 1)
    u_z_ax = (1.0 / r + Z * Z / r3).sum(-1)
    return np.block([[u_rho_rad, u_rho_ax], [u_z_rad, u_z_ax]]) / (8.0 * np.pi)


def _ring_matrix_chunked(rho_c, z_c, rho_s, z_s, n_phi, chunk=200):
    """The same matrix built in blocks of rows, to limit the memory needed."""
    top, bottom = [], []
    for i in range(0, rho_c.size, chunk):
        A = _ring_matrix(rho_c[i:i + chunk], z_c[i:i + chunk], rho_s, z_s, n_phi)
        half = A.shape[0] // 2
        top.append(A[:half])
        bottom.append(A[half:])
    return np.vstack(top + bottom)


def _half_circle(n, radius):
    theta = np.pi * (np.arange(n) + 0.5) / n
    return radius * np.sin(theta), radius * np.cos(theta)


def _capsule(radius, half_length, spacing):
    """Points on the meridian of a cylinder of the given radius closed by two hemispheres."""
    total = 2.0 * half_length + np.pi * radius
    n = int(np.ceil(total / spacing))
    s = (np.arange(n) + 0.5) * total / n
    rho, z = np.empty(n), np.empty(n)
    top = s < 0.5 * np.pi * radius
    side = (~top) & (s < 0.5 * np.pi * radius + 2.0 * half_length)
    bottom = ~(top | side)
    rho[top], z[top] = radius * np.sin(s[top] / radius), half_length + radius * np.cos(s[top] / radius)
    rho[side], z[side] = radius, half_length - (s[side] - 0.5 * np.pi * radius)
    ang = (s[bottom] - 0.5 * np.pi * radius - 2.0 * half_length) / radius
    rho[bottom], z[bottom] = radius * np.cos(ang), -half_length - radius * np.sin(ang)
    return rho, z


def wall_factor_numerical(lam, wall="tube", n_sphere=40, refine=1.0, length=3.0, n_phi=96):
    """Drag factor of a sphere at the centre of a tube or of a spherical container, numerically.

    Method of fundamental solutions for axisymmetric Stokes flow: rings of point forces are
    placed inside the sphere and outside the wall, and their strengths are found by least
    squares so that the velocity is ``U`` on the sphere and zero on the wall.  The drag is the
    sum of the axial forces inside the sphere.  The tube is a cylinder of half-length
    ``length`` tube radii closed by two hemispheres; the ends are too far away to matter.

    Returns ``(K, residual)``: the drag factor and the largest remaining error of the
    boundary velocity (in units of ``U``).  ``refine < 1`` makes the wall discretisation finer.
    """
    lam = float(lam)
    if not 0.0 < lam <= 0.9:
        raise ValueError("wall_factor_numerical needs 0 < lam <= 0.9")
    R_wall = 1.0 / lam                      # sphere radius 1
    gap = R_wall - 1.0
    rho_c, z_c = _half_circle(2 * n_sphere, 1.0)
    rho_s, z_s = _half_circle(n_sphere, 0.5)
    h = refine * min(0.08 * R_wall, 0.4 * gap)
    if wall == "tube":
        rho_sw, z_sw = _capsule(R_wall + 2.0 * h, length * R_wall, h)
        rho_cw, z_cw = _capsule(R_wall, length * R_wall, 0.5 * h)
    elif wall == "sphere":
        n_wall = int(np.ceil(np.pi * R_wall / h))
        rho_sw, z_sw = _half_circle(n_wall, R_wall + 2.0 * h)
        rho_cw, z_cw = _half_circle(2 * n_wall, R_wall)
    else:
        raise ValueError("wall must be 'tube' or 'sphere'")
    Rc, Zc = np.concatenate((rho_c, rho_cw)), np.concatenate((z_c, z_cw))
    Rs, Zs = np.concatenate((rho_s, rho_sw)), np.concatenate((z_s, z_sw))
    A = _ring_matrix(Rc, Zc, Rs, Zs, n_phi)
    rhs = np.zeros(2 * Rc.size)
    rhs[Rc.size:Rc.size + rho_c.size] = 1.0     # u_z = U = 1 on the sphere
    x = np.linalg.lstsq(A, rhs, rcond=1e-13)[0]
    force = n_phi * x[Rs.size:Rs.size + rho_s.size].sum()
    return force / (6.0 * math.pi), float(np.abs(A @ x - rhs).max())


def needle_drag_numerical(kappa, aspect, spacing=0.12, refine=1.0, length=3.0, n_phi=96):
    """Drag of a cylinder with hemispherical ends moving along the axis of a closed tube.

    ``kappa`` is the diameter ratio and ``aspect`` the total length of the needle divided by
    its diameter (1 is a sphere).  The method is that of :func:`wall_factor_numerical`.
    Returns ``(F / (eta V d), residual)``.
    """
    kappa, aspect = float(kappa), float(aspect)
    if not 0.0 < kappa <= 0.7 or aspect < 1.0:
        raise ValueError("needle_drag_numerical needs 0 < kappa <= 0.7 and aspect >= 1")
    R_wall = 1.0 / kappa                    # needle radius 1
    gap = R_wall - 1.0
    half = aspect - 1.0                     # half-length of the straight part
    rho_c, z_c = _capsule(1.0, half, 0.5 * spacing)
    rho_s, z_s = _capsule(0.5, half, spacing)
    h = refine * min(0.08 * R_wall, 0.4 * gap)
    half_tube = half + 1.0 + length * R_wall
    rho_sw, z_sw = _capsule(R_wall + 2.0 * h, half_tube, h)
    rho_cw, z_cw = _capsule(R_wall, half_tube, 0.5 * h)
    Rc, Zc = np.concatenate((rho_c, rho_cw)), np.concatenate((z_c, z_cw))
    Rs, Zs = np.concatenate((rho_s, rho_sw)), np.concatenate((z_s, z_sw))
    A = _ring_matrix_chunked(Rc, Zc, Rs, Zs, n_phi)
    rhs = np.zeros(2 * Rc.size)
    rhs[Rc.size:Rc.size + rho_c.size] = 1.0
    x = np.linalg.lstsq(A, rhs, rcond=1e-13)[0]
    force = n_phi * x[Rs.size:Rs.size + rho_s.size].sum()      # in units of eta V (needle radius)
    return 0.5 * force, float(np.abs(A @ x - rhs).max())


def needle_end_correction(kappa, aspect=6.0, **kwargs):
    """Extra length ``Delta L / d`` that the two ends add to the drag of a long needle.

    Defined by ``F = 2 pi eta V a(kappa) (L + Delta L)`` with ``L`` the total length of the
    needle and ``a`` the drag coefficient of the infinitely long cylinder in a closed tube.
    """
    from .falling_cylinder import drag_coefficient

    drag, _ = needle_drag_numerical(kappa, aspect, **kwargs)
    return drag / (2.0 * math.pi * float(drag_coefficient(kappa))) - aspect


def annulus_numerical(kappa, n=200):
    """Finite-difference solution of the flow around a long cylinder falling in a closed tube.

    Solves ``w'' + w'/x = -4 Pi`` on ``kappa <= x <= 1`` with ``w(kappa) = -1``, ``w(1) = 0``
    and the unknown ``Pi`` fixed by the condition that the liquid displaced by the cylinder
    flows back through the annulus, ``int 2 x w dx = kappa^2`` (trapezoidal rule).
    Returns ``(Pi, a)`` where ``a`` is the drag coefficient from the force balance,
    ``a = kappa w'(kappa) / 1 + 2 Pi kappa^2``, with a one-sided second-order derivative.
    """
    kappa = float(kappa)
    if not 0.0 < kappa < 1.0 or n < 8:
        raise ValueError("annulus_numerical needs 0 < kappa < 1 and n >= 8")
    x = np.linspace(kappa, 1.0, n + 1)
    h = x[1] - x[0]
    M = np.zeros((n + 2, n + 2))            # unknowns w_0 .. w_n and Pi
    rhs = np.zeros(n + 2)
    M[0, 0], rhs[0] = 1.0, -1.0
    M[n, n] = 1.0
    for i in range(1, n):
        M[i, i - 1] = 1.0 / h**2 - 1.0 / (2.0 * h * x[i])
        M[i, i] = -2.0 / h**2
        M[i, i + 1] = 1.0 / h**2 + 1.0 / (2.0 * h * x[i])
        M[i, n + 1] = 4.0
    weights = np.full(n + 1, h)
    weights[[0, -1]] = 0.5 * h
    M[n + 1, :n + 1] = 2.0 * x * weights
    rhs[n + 1] = kappa**2
    sol = np.linalg.solve(M, rhs)
    w, Pi = sol[:n + 1], sol[n + 1]
    slope = (-3.0 * w[0] + 4.0 * w[1] - w[2]) / (2.0 * h)
    return float(Pi), float(kappa * slope + 2.0 * Pi * kappa**2)


# ----------------------------------------------------------------------------------------
# Swirling flow without inertia: end effect of a flat-bottomed bob in a cup
# ----------------------------------------------------------------------------------------
def _swirl_solve(n, nz, solid, free_top):
    """Angular velocity ``w(r, z)`` of a liquid in a cup of radius 1 and height ``nz / n``.

    ``w_rr + (3/r) w_r + w_zz = 0`` with central differences on a square grid of spacing
    ``1/n``.  ``solid`` marks the grid points that rotate with unit angular velocity; the cup
    wall ``r = 1`` and bottom ``z = 0`` are at rest.  With ``free_top`` the top row is a free
    surface without shear stress, otherwise it must be marked solid.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    h = 1.0 / n
    I, J = np.meshgrid(np.arange(n + 1), np.arange(nz + 1), indexing="ij")
    fixed = ((I == n) | (J == 0)) & ~solid
    known = solid | fixed
    value = np.where(solid, 1.0, 0.0)
    unknown = ~known
    index = -np.ones(I.shape, dtype=int)
    index[unknown] = np.arange(unknown.sum())
    rows, cols, vals = [], [], []
    rhs = np.zeros(unknown.sum())

    def add(mask, di, dj, coeff):
        """Couple the unknowns in ``mask`` to their neighbours at the offset ``(di, dj)``."""
        ii, jj = I[mask], J[mask]
        r = index[ii, jj]
        i2, j2 = ii + di, jj + dj
        c = coeff[mask]
        is_known = known[i2, j2]
        np.add.at(rhs, r[is_known], -c[is_known] * value[i2[is_known], j2[is_known]])
        rows.append(r[~is_known])
        cols.append(index[i2[~is_known], j2[~is_known]])
        vals.append(c[~is_known])

    ones = np.ones(I.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = I * h
        east = np.where(I > 0, 1.0 + 1.5 * h / radius, 8.0)      # on the axis: 4 w_rr, by symmetry
        west = np.where(I > 0, 1.0 - 1.5 * h / radius, 0.0)
    centre = np.where(I > 0, -4.0, -10.0) * ones
    add(unknown, 1, 0, east)
    add(unknown & (I > 0), -1, 0, west)
    add(unknown, 0, -1, np.where(J == nz, 2.0, 1.0) * ones)     # free surface: mirror point
    add(unknown & (J < nz), 0, 1, ones)
    if not free_top and np.any(unknown & (J == nz)):
        raise ValueError("without a free surface the top row must be solid")
    r_all = index[unknown]
    rows.append(r_all)
    cols.append(r_all)
    vals.append(centre[unknown])
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(rhs.size, rhs.size)).tocsr()
    w = value.copy()
    w[unknown] = spsolve(A, rhs)
    return w


def _cup_torques(w, n):
    """Torques ``M / (eta Omega R_o^3)`` on the wall and on the bottom of the cup."""
    h = 1.0 / n
    nz = w.shape[1] - 1
    dwdr = (3.0 * w[n, :] - 4.0 * w[n - 1, :] + w[n - 2, :]) / (2.0 * h)
    wz = np.full(nz + 1, h)
    wz[[0, -1]] = 0.5 * h
    M_wall = 2.0 * math.pi * float(np.sum(-dwdr * wz))
    dwdz = (-3.0 * w[:, 0] + 4.0 * w[:, 1] - w[:, 2]) / (2.0 * h)
    wr = np.full(n + 1, h)
    wr[[0, -1]] = 0.5 * h
    radius = h * np.arange(n + 1)
    M_bottom = 2.0 * math.pi * float(np.sum(radius**3 * dwdz * wr))
    return M_wall, M_bottom


def couette_end_numerical(kappa, gap, length, n=100):
    """Torque on a flat-bottomed bob in a cup, from a finite-difference solution.

    Lengths are in units of the cup radius.  The bob of radius ``kappa`` rotates with unit
    angular velocity; its flat bottom is ``gap`` above the bottom of the cup and it is
    immersed over ``length``, up to a free surface without shear stress.  Newtonian liquid,
    no inertia.  The torque is evaluated on the cup (wall and bottom), where the solution
    is smooth; in steady flow it equals the torque on the bob.

    Returns ``(M / (eta Omega R_o^3), extra)`` where ``extra`` is the extra length, in units
    of the bob radius, that the end adds to the ideal torque
    ``4 pi eta Omega R_i^2 L / (1 - kappa^2)``.
    """
    ni, nb, nl = round(kappa * n), round(gap * n), round(length * n)
    if abs(ni - kappa * n) > 1e-9 or abs(nb - gap * n) > 1e-9 or abs(nl - length * n) > 1e-9:
        raise ValueError("kappa, gap and length must be multiples of 1/n")
    if ni < 2 or n - ni < 2 or nb < 2 or nl < 2:
        raise ValueError("the grid is too coarse for this geometry")
    nz = nb + nl
    I, J = np.meshgrid(np.arange(n + 1), np.arange(nz + 1), indexing="ij")
    w = _swirl_solve(n, nz, (I <= ni) & (J >= nb), free_top=True)
    M = sum(_cup_torques(w, n))
    ideal_per_length = 4.0 * math.pi * kappa**2 / (1.0 - kappa**2)
    return M, (M / ideal_per_length - length) / kappa


def couette_end_field(kappa, gap, length, n=100):
    """Angular velocity field around the end of the bob, for plotting.

    Returns ``(r, z, w)`` on the grid of :func:`couette_end_numerical`, with ``r`` and ``z``
    in units of the cup radius and ``w`` in units of the angular velocity of the bob.
    """
    ni, nb, nl = round(kappa * n), round(gap * n), round(length * n)
    nz = nb + nl
    I, J = np.meshgrid(np.arange(n + 1), np.arange(nz + 1), indexing="ij")
    w = _swirl_solve(n, nz, (I <= ni) & (J >= nb), free_top=True)
    return I / n, J / n, w


def lid_bottom_torque_numerical(height, n=100):
    """Torque on the bottom of a cup whose lid rotates, by the solver of :func:`couette_end_numerical`.

    The cup has radius 1 and the given height; the lid ``z = height`` rotates with unit
    angular velocity.  Used only to test the solver against :func:`lid_bottom_torque_exact`.
    """
    nz = round(height * n)
    if abs(nz - height * n) > 1e-9 or nz < 3:
        raise ValueError("height must be a multiple of 1/n")
    I, J = np.meshgrid(np.arange(n + 1), np.arange(nz + 1), indexing="ij")
    w = _swirl_solve(n, nz, (J == nz) & (I < n), free_top=False)
    return _cup_torques(w, n)[1]


def lid_bottom_torque_exact(height, terms=200):
    """The same torque from the Fourier-Bessel series, ``4 pi sum 1 / (j_k sinh(j_k H))``.

    ``j_k`` are the zeros of the Bessel function ``J_1``.
    """
    from scipy.special import jn_zeros

    j = jn_zeros(1, terms)
    x = np.minimum(j * height, 700.0)
    return 4.0 * math.pi * float(np.sum(1.0 / (j * np.sinh(x))))


# ----------------------------------------------------------------------------------------
# Onset of Taylor vortices: linear stability of circular Couette flow
# ----------------------------------------------------------------------------------------
def taylor_marginal(kappa, k, mu=0.0, n=200):
    """Marginal value of ``(Omega_i d^2 / nu)^2`` for axisymmetric vortices of wavenumber ``k``.

    ``d = R_o - R_i`` is the unit of length, ``mu = Omega_o / Omega_i``.  The radial and
    azimuthal velocity perturbations ``u, v`` of a stationary marginal state obey
    ``nu L^2 u = 2 k^2 Omega(r) v`` and ``nu L v = 2 A u`` with ``L = d2/dr2 + (1/r) d/dr - 1/r^2 - k^2``
    and the base flow ``Omega(r) = A + B / r^2``; ``u = du/dr = v = 0`` on both cylinders.
    Second-order finite differences on ``n`` intervals; the smallest eigenvalue is returned.
    """
    kappa = float(kappa)
    if not 0.0 < kappa < 1.0:
        raise ValueError("kappa must lie in (0, 1)")
    ri = kappa / (1.0 - kappa)
    h = 1.0 / n
    r = ri + h * np.arange(1, n)
    A = (mu - kappa**2) / (1.0 - kappa**2)
    B = ri**2 * (1.0 - mu) / (1.0 - kappa**2)
    if A >= 0.0:
        raise ValueError("this flow is stable by Rayleigh's criterion (mu >= kappa^2)")
    up = 1.0 / h**2 + 1.0 / (2.0 * h * r)
    lo = 1.0 / h**2 - 1.0 / (2.0 * h * r)
    L = np.diag(-2.0 / h**2 - 1.0 / r**2 - k * k) + np.diag(up[:-1], 1) + np.diag(lo[1:], -1)
    L2 = L @ L
    L2[0, 0] += lo[0] * 2.0 / h**2            # du/dr = 0: mirror point at the wall
    L2[-1, -1] += up[-1] * 2.0 / h**2
    Q = 2.0 * k * k * (A + B / r**2)[:, None] * np.linalg.solve(L, 2.0 * A * np.eye(n - 1))
    ev = np.linalg.eigvals(np.linalg.solve(L2, Q))
    ev = ev[np.abs(ev.imag) < 1e-9 * np.abs(ev).max()].real
    return 1.0 / ev.max()


def taylor_critical(kappa, mu=0.0, n=200):
    """Critical conditions for Taylor vortices: ``(Re_c, Ta_c, k_c)``.

    ``Re_c = Omega_i R_i d / nu``, ``Ta_c = Omega_i^2 R_i d^3 / nu^2`` and ``k_c`` the critical
    axial wavenumber in units of ``1/d``, from a golden-section search over the wavenumber.
    """
    ks = np.linspace(2.4, 4.0, 9)
    vals = [taylor_marginal(kappa, k, mu, n) for k in ks]
    i = int(np.clip(np.argmin(vals), 1, len(ks) - 2))
    a, b, c = ks[i - 1], ks[i], ks[i + 1]
    fb = vals[i]
    for _ in range(40):
        x = b - 0.382 * (b - a) if (b - a) > (c - b) else b + 0.382 * (c - b)
        fx = taylor_marginal(kappa, x, mu, n)
        if fx < fb:
            if x < b:
                c = b
            else:
                a = b
            b, fb = x, fx
        elif x < b:
            a = x
        else:
            c = x
        if c - a < 1e-5:
            break
    ratio = kappa / (1.0 - kappa)
    return math.sqrt(fb) * ratio, fb * ratio, b


# ----------------------------------------------------------------------------------------
# Eccentric cylinders: two-dimensional Stokes flow
# ----------------------------------------------------------------------------------------
def eccentric_torques_numerical(kappa, eps, spacing=None):
    """Torques on eccentric cylinders, the inner one rotating, by the method of fundamental solutions.

    ``eps`` is the offset of the axes divided by the mean gap ``R_o - R_i``.  Returns
    ``(rotor, stator, residual)``: the torque on the rotating inner cylinder about its own
    axis and on the outer cylinder about its axis, both divided by the concentric value
    ``4 pi eta Omega R_i^2 / (1 - kappa^2)`` per unit length, and the largest error of the
    boundary velocity.
    """
    kappa, eps = float(kappa), float(eps)
    if not 0.0 < kappa < 1.0 or not 0.0 <= eps < 1.0:
        raise ValueError("need 0 < kappa < 1 and 0 <= eps < 1")
    gap = 1.0 - kappa
    e = eps * gap
    h = spacing or min(0.04, gap * (1.0 - eps) / 3.0)

    def circle(radius, centre, step):
        m = int(np.ceil(2.0 * np.pi * radius / step))
        t = 2.0 * np.pi * (np.arange(m) + 0.5) / m
        return centre + radius * np.cos(t), radius * np.sin(t)

    xi, yi = circle(kappa, e, 0.5 * h)
    xo, yo = circle(1.0, 0.0, 0.5 * h)
    sxi, syi = circle(kappa - 2.0 * h, e, h)
    sxo, syo = circle(1.0 + 2.0 * h, 0.0, h)
    X, Y = np.concatenate((xi, xo)), np.concatenate((yi, yo))
    SX, SY = np.concatenate((sxi, sxo)), np.concatenate((syi, syo))
    dx, dy = X[:, None] - SX[None, :], Y[:, None] - SY[None, :]
    r2 = dx * dx + dy * dy
    lg = -0.5 * np.log(r2)
    N, Ms = X.size, SX.size
    A = np.zeros((2 * N, 2 * Ms + 2))
    A[:N, :Ms], A[:N, Ms:2 * Ms] = lg + dx * dx / r2, dx * dy / r2
    A[N:, :Ms], A[N:, Ms:2 * Ms] = dx * dy / r2, lg + dy * dy / r2
    A[:, :2 * Ms] /= 4.0 * np.pi
    A[:N, 2 * Ms] = 1.0                       # a uniform velocity completes the representation
    A[N:, 2 * Ms + 1] = 1.0
    b = np.zeros(2 * N)
    b[:xi.size] = -yi                         # rigid rotation about the axis of the inner cylinder
    b[N:N + xi.size] = xi - e
    x = np.linalg.lstsq(A, b, rcond=1e-13)[0]
    fx, fy = x[:sxi.size], x[Ms:Ms + sxi.size]
    M0 = 4.0 * np.pi * kappa**2 / (1.0 - kappa**2)
    rotor = float(np.sum((sxi - e) * fy - syi * fx)) / M0
    stator = float(np.sum(sxi * fy - syi * fx)) / M0
    return rotor, stator, float(np.abs(A @ x - b).max())


# ----------------------------------------------------------------------------------------
# Viscous heating in plane shear with a temperature-dependent viscosity
# ----------------------------------------------------------------------------------------
def heating_numerical(Na, n=1.0, walls="isothermal", n_y=400, tol=1e-12):
    """Stress ratio and largest temperature rise from a finite-difference solution.

    Steady plane shear at a given wall speed of a power-law liquid with the consistency
    ``m0 exp(-theta)``, ``theta = beta (T - T0)``.  The stress is uniform, so the shear rate
    is proportional to ``exp(theta / n)``, and the heat equation is
    ``theta'' = -Na s g(y)`` with ``g = exp(theta/n) / mean(exp(theta/n))`` and the stress
    ratio ``s = mean(exp(theta/n))^(-n)``.  Solved by Newton's method on the grid values.
    Returns ``(s, theta_max)``.
    """
    y = np.linspace(0.0, 1.0, n_y + 1)
    h = y[1] - y[0]
    w = np.full(n_y + 1, h)
    w[[0, -1]] = 0.5 * h

    def residual(theta):
        e = np.exp(theta / n)
        mean = float(np.sum(w * e))
        res = np.empty_like(theta)
        res[1:-1] = (theta[:-2] - 2.0 * theta[1:-1] + theta[2:]) / h**2 + Na * mean ** (-n - 1.0) * e[1:-1]
        if walls == "isothermal":
            res[0] = theta[0]
        else:                                  # insulated wall at y = 0 (second-order mirror condition)
            res[0] = 2.0 * (theta[1] - theta[0]) / h**2 + Na * mean ** (-n - 1.0) * e[0]
        res[-1] = theta[-1]
        return res

    theta = np.zeros(n_y + 1)
    for _ in range(100):
        r0 = residual(theta)
        J = np.empty((theta.size, theta.size))
        step = 1e-7
        for j in range(theta.size):
            t2 = theta.copy()
            t2[j] += step
            J[:, j] = (residual(t2) - r0) / step
        delta = np.linalg.solve(J, r0)
        theta = theta - delta
        if np.abs(delta).max() < tol * 1e2:
            break
    else:
        raise RuntimeError("heating_numerical did not converge")
    e = np.exp(theta / n)
    return float(np.sum(w * e)) ** (-n), float(theta.max())


# ----------------------------------------------------------------------------------------
# Cone and plate: secondary flow in the lubrication approximation, by finite differences
# ----------------------------------------------------------------------------------------
def cone_plate_secondary_numerical(n=200):
    """Pressure-gradient coefficient and radial velocity profile of the inertial secondary flow.

    Solves ``U'' = P - (1 - s)^2`` on ``0 <= s <= 1`` with ``U(0) = U(1) = 0`` and the unknown
    ``P = (dp/dr) / (rho Omega^2 r)`` fixed by zero net radial flow, ``int U ds = 0``
    (trapezoidal rule).  Returns ``(P, s, U)``; the closed form has ``P = 0.3``.
    """
    s = np.linspace(0.0, 1.0, n + 1)
    h = s[1] - s[0]
    A = np.zeros((n + 2, n + 2))
    rhs = np.zeros(n + 2)
    A[0, 0] = A[n, n] = 1.0
    for i in range(1, n):
        A[i, i - 1] = A[i, i + 1] = 1.0 / h**2
        A[i, i] = -2.0 / h**2
        A[i, n + 1] = -1.0
        rhs[i] = -(1.0 - s[i]) ** 2
    A[n + 1, :n + 1] = h
    A[n + 1, 0] = A[n + 1, n] = 0.5 * h
    sol = np.linalg.solve(A, rhs)
    return float(sol[n + 1]), s, sol[:n + 1]


# ----------------------------------------------------------------------------------------
# Parallel disks with a drowned edge (Newtonian liquid, no inertia)
# ----------------------------------------------------------------------------------------
def disk_edge_numerical(radius, gap, n=400):
    """Torque of a rotating disk above a fixed plate when the liquid extends beyond the rim.

    Lengths are in units of the radius of the surrounding cup (wall at rest).  The disk of
    the given ``radius`` rotates at the height ``gap`` above the bottom; outside the disk the
    liquid has a flat free surface level with the lower face of the disk.  Uses the solver
    of :func:`couette_end_numerical`.  Returns ``M / M_ideal`` with the ideal torque
    ``pi eta Omega R^4 / (2 h)`` of the liquid under the disk alone.
    """
    ni, nb = round(radius * n), round(gap * n)
    if abs(ni - radius * n) > 1e-9 or abs(nb - gap * n) > 1e-9:
        raise ValueError("radius and gap must be multiples of 1/n")
    if ni < 4 or n - ni < 4 or nb < 4:
        raise ValueError("the grid is too coarse for this geometry")
    I, J = np.meshgrid(np.arange(n + 1), np.arange(nb + 1), indexing="ij")
    w = _swirl_solve(n, nb, (I <= ni) & (J == nb), free_top=True)
    M = sum(_cup_torques(w, n))
    return M / (math.pi * radius**4 / (2.0 * gap))


# ----------------------------------------------------------------------------------------
# Capillary: viscous heating at a fixed flow rate, developed and developing
# ----------------------------------------------------------------------------------------
def _capillary_grid(n):
    h = 1.0 / n
    s = (np.arange(n) + 0.5) * h
    return h, s


def _capillary_diffusion(n):
    """Banded finite-volume matrix of ``(1/s) d/ds (s d/ds)`` with a regular axis and a wall at zero."""
    h, s = _capillary_grid(n)
    lower = np.zeros(n)
    upper = np.zeros(n)
    diag = np.zeros(n)
    east = (s + 0.5 * h) / (s * h * h)             # face at s + h/2
    west = (s - 0.5 * h) / (s * h * h)             # face at s - h/2 (zero on the axis)
    upper[1:] = east[:-1]
    lower[:-1] = west[1:]
    diag[:] = -(east + west)
    diag[-1] = -(west[-1] + 2.0 * east[-1])        # wall value zero at half a cell
    return np.vstack([upper, diag, lower])


def capillary_heating_numerical(Na, n=200, tol=1e-12):
    """Developed viscous heating in a tube at a fixed flow rate, by finite volumes and Newton's method.

    Newtonian liquid with the viscosity ``eta0 exp(-phi)``, ``phi = beta (T - T_w)``, wall at
    ``T_w``.  With ``s = r/R`` the heat equation is ``(1/s)(s phi')' + (Na/4) g^2 s^2 exp(phi) = 0``
    and the pressure gradient over its isothermal value is ``g/4`` with
    ``g = 1 / int_0^1 s^3 exp(phi) ds``.  Returns ``(g/4, phi at the centre, s, phi)``.
    """
    h, s = _capillary_grid(n)
    band = _capillary_diffusion(n)
    A = np.zeros((n, n))
    idx = np.arange(n)
    A[idx, idx] = band[1]
    A[idx[:-1], idx[:-1] + 1] = band[0][1:]
    A[idx[1:], idx[1:] - 1] = band[2][:-1]

    phi = np.zeros(n)
    stages = [Na] if Na <= 2.0 else list(np.geomspace(2.0, Na, int(math.ceil(math.log2(Na / 2.0))) + 1))
    for na in stages:                                # continuation in Na keeps Newton's method in range
        for _ in range(100):
            e = np.exp(phi)
            g = 1.0 / np.sum(s**3 * e * h)
            q = 0.25 * na * g * g * s**2 * e
            r0 = A @ phi + q
            J = A + np.diag(q) - 2.0 * g * np.outer(q, s**3 * e * h)
            delta = np.linalg.solve(J, r0)
            phi = phi - delta
            if np.abs(delta).max() < tol * 1e2:
                break
        else:
            raise RuntimeError("capillary_heating_numerical did not converge")
    g = 1.0 / np.sum(s**3 * np.exp(phi) * h)
    centre = 1.5 * phi[0] - 0.5 * phi[1]
    return g / 4.0, float(centre), s, phi


def capillary_heating_developing(Na, zeta_end, n=100, n_steps=400, zeta_start=1e-6, wall="isothermal", dz_max=0.01):
    """Developing viscous heating in a tube at a fixed flow rate (Graetz-Nahme problem).

    The liquid enters at the wall temperature.  ``zeta = z kappa / (v R^2)`` is the axial
    distance, with ``kappa`` the thermal diffusivity and ``v`` the mean velocity.  At each
    station the axial velocity ``u`` follows from the local viscosity (lubrication
    approximation) and the radial velocity from continuity.  The heat equation in
    conservative form,
    ``(u phi)_zeta + (1/s)(s v phi)_s = (1/s)(s phi_s)_s + (Na/4) g^2 s^2 exp(phi)``,
    is advanced by the implicit Euler method on finite volumes, on a geometric grid of
    stations whose spacing is limited to ``dz_max``.  ``wall`` is ``"isothermal"`` or
    ``"adiabatic"``.  Returns a dict with the stations ``zeta``, the local pressure gradient
    over its isothermal value ``local``, its average from the inlet ``mean``, the bulk
    (cup-mixing) and largest temperature rises, the heat generated and the heat lost to the
    wall up to each station, and the residual ``balance`` of the energy balance.
    """
    from scipy.linalg import solve_banded

    h, s = _capillary_grid(n)
    band0 = _capillary_diffusion(n)
    if wall == "adiabatic":
        band0 = band0.copy()
        band0[1, -1] = -(s[-1] - 0.5 * h) / (s[-1] * h * h)
    elif wall != "isothermal":
        raise ValueError("wall must be 'isothermal' or 'adiabatic'")
    zeta = np.concatenate([[0.0], np.geomspace(zeta_start, zeta_end, n_steps)])
    big = np.diff(zeta) > dz_max                   # geometric stations, then uniform ones of dz_max
    if big.any():
        first = int(np.argmax(big))
        rest = int(math.ceil((zeta_end - zeta[first]) / dz_max))
        zeta = np.concatenate([zeta[:first], np.linspace(zeta[first], zeta_end, rest + 1)])

    def flow(phi):
        e = np.exp(phi)
        f = s * e * h
        shape = np.cumsum(f[::-1])[::-1] - 0.5 * f          # u / g at the cell centres
        g = 0.5 / np.sum(shape * s * h)                      # mean velocity one: sum(u s h) = 1/2
        return g, g * shape, e

    phi = np.zeros(n)
    g, u, e = flow(phi)
    local, bulk, peak = [g / 4.0], [0.0], [0.0]
    heat_in, heat_out = [0.0], [0.0]
    for k in range(1, zeta.size):
        dz = zeta[k] - zeta[k - 1]
        old, u_old = phi.copy(), u.copy()
        for _ in range(100):
            g, u, e = flow(phi)
            src = 0.25 * Na * g * g * s**2 * e
            face = -np.cumsum((u - u_old) * s * h) / dz      # s v at the outer face of each cell
            face[-1] = 0.0
            f_e = face / (2.0 * s * h)
            f_w = np.concatenate([[0.0], face[:-1]]) / (2.0 * s * h)
            band = -band0.copy()
            band[1] += u / dz + f_e - f_w - src              # source linearised: src (1 + phi_new - phi)
            band[0, 1:] += f_e[:-1]
            band[2, :-1] -= f_w[1:]
            rhs = u_old / dz * old + src * (1.0 - phi)
            new = solve_banded((1, 1), band, rhs)
            change = np.abs(new - phi).max()
            phi = new
            if change < 1e-12:
                break
        g, u, e = flow(phi)
        local.append(g / 4.0)
        bulk.append(2.0 * np.sum(u * phi * s * h))
        peak.append(phi.max())
        heat_in.append(heat_in[-1] + 2.0 * np.sum(0.25 * Na * g * g * s**3 * e * h) * dz)
        loss = 0.0 if wall == "adiabatic" else 2.0 * (s[-1] + 0.5 * h) * phi[-1] / (0.5 * h)
        heat_out.append(heat_out[-1] + loss * dz)
    local, bulk = np.array(local), np.array(bulk)
    heat_in, heat_out = np.array(heat_in), np.array(heat_out)
    cum = np.concatenate([[0.0], np.cumsum(local[1:] * np.diff(zeta))])
    mean = np.where(zeta > 0, cum / np.where(zeta > 0, zeta, 1.0), local[0])
    return {"zeta": zeta, "local": local, "mean": mean, "bulk": bulk, "peak": np.array(peak),
            "heat_in": heat_in, "heat_out": heat_out, "balance": bulk - (heat_in - heat_out)}


# ----------------------------------------------------------------------------------------
# Slit: power-law flow in a rectangular duct, and viscous heating between two walls
# ----------------------------------------------------------------------------------------
def duct_power_law_numerical(aspect, n=1.0, cells=24, tol=1e-10, max_iter=2000):
    """Developed flow of a power-law liquid in a rectangular duct, by finite volumes.

    Thickness ``H = 1`` in ``y``, width ``W = aspect`` in ``z``, pressure gradient 1 and
    consistency 1, so that ``div(rate^(n-1) grad w) = -1`` with ``w = 0`` on the walls.
    One quarter of the cross-section is solved on square cells (``cells`` across the half
    thickness) with Picard iteration on the viscosity.  Returns a dict with the flow rate
    ``Q`` of the whole duct, the flow rate ``Q_slit`` of the same width without side
    walls, their ratio ``factor``, the lost width ``(1 - factor) * aspect`` in units of
    ``H``, and the stress on the wide wall, over its value without side walls, at the
    positions ``z`` measured from the centre.
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    if aspect < 1.0 or n <= 0:
        raise ValueError("aspect must be at least 1 and n positive")
    ny = cells
    h = 0.5 / ny
    nz = int(round(0.5 * aspect / h))
    if abs(nz * h - 0.5 * aspect) > 1e-12:
        raise ValueError("aspect times cells must be an integer")
    y = (np.arange(ny) + 0.5) * h
    z = (np.arange(nz) + 0.5) * h
    w = np.tile((0.5 ** (1 + 1 / n) - y ** (1 + 1 / n)) / (1 + 1 / n), (nz, 1)).T   # slit profile, shape (ny, nz)
    eps2 = 1e-16
    q_old = 0.0
    for it in range(max_iter):
        p = np.empty((ny + 2, nz + 2))
        p[1:-1, 1:-1] = w
        p[0, 1:-1] = w[0]              # symmetry at y = 0
        p[-1, 1:-1] = -w[-1]           # wall at y = 1/2
        p[1:-1, 0] = w[:, 0]           # symmetry at z = 0
        p[1:-1, -1] = -w[:, -1]        # wall at z = aspect/2
        p[0, 0], p[0, -1], p[-1, 0], p[-1, -1] = p[0, 1], -p[0, -2], -p[-2, 0], p[-2, -2]
        # faces normal to y (between rows i and i+1 of the padded array), for interior columns
        dy_n = (p[1:, 1:-1] - p[:-1, 1:-1]) / h
        dz_c = (p[:, 2:] - p[:, :-2]) / (2 * h)
        dz_n = 0.5 * (dz_c[1:] + dz_c[:-1])
        eta_n = (dy_n**2 + dz_n**2 + eps2) ** (0.5 * (n - 1.0))        # shape (ny+1, nz)
        # faces normal to z
        dz_e = (p[1:-1, 1:] - p[1:-1, :-1]) / h
        dy_c = (p[2:, :] - p[:-2, :]) / (2 * h)
        dy_e = 0.5 * (dy_c[:, 1:] + dy_c[:, :-1])
        eta_e = (dz_e**2 + dy_e**2 + eps2) ** (0.5 * (n - 1.0))        # shape (ny, nz+1)
        south, north = eta_n[:-1].copy(), eta_n[1:].copy()
        west, east = eta_e[:, :-1].copy(), eta_e[:, 1:].copy()
        south[0] = 0.0                                                 # symmetry: no flux
        west[:, 0] = 0.0
        diag = south + north + west + east
        diag[-1] += north[-1]                                          # wall at half a cell: factor two
        diag[:, -1] += east[:, -1]
        north_link, east_link = north.copy(), east.copy()
        north_link[-1] = 0.0
        east_link[:, -1] = 0.0
        # unknowns ordered row by row: index = i * nz + j
        A = diags(
            [diag.ravel(), -east_link.ravel()[:-1], -west.ravel()[1:], -north_link.ravel()[:-nz], -south.ravel()[nz:]],
            [0, 1, -1, nz, -nz], format="csc")
        new = spsolve(A, np.full(ny * nz, h * h)).reshape(ny, nz)
        w = new if n >= 0.999 else 0.7 * new + 0.3 * w
        q = 4.0 * w.sum() * h * h
        if abs(q - q_old) < tol * abs(q) and it > 3:
            break
        q_old = q
    else:
        raise RuntimeError("duct_power_law_numerical did not converge")
    q_slit = aspect * 2.0 * 0.5 ** (2 + 1 / n) / (2 + 1 / n)
    stress = eta_n[-1] * (2.0 * w[-1] / h)                             # at the wide wall, y = 1/2
    return {"Q": q, "Q_slit": q_slit, "factor": q / q_slit, "lost_width": (1.0 - q / q_slit) * aspect,
            "z": z, "wall_stress": stress / 0.5, "iterations": it + 1, "w": w, "y": y}


def slit_heating_numerical(Na, cells=200, tol=1e-12):
    """Developed viscous heating between two walls at a fixed flow rate, by finite volumes.

    Newtonian liquid with the viscosity ``eta0 exp(-phi)``, walls at ``phi = 0``.  With
    ``s = 2y/H`` the heat equation is ``phi'' + Na g^2 s^2 exp(phi) = 0`` with
    ``g = 1 / (3 int_0^1 s^2 exp(phi) ds)`` the pressure gradient over its isothermal value
    and ``Na = beta eta0 rate_a^2 H^2 / (4 k)``.  Returns ``(g, phi at the centre)``.
    """
    n = cells
    h = 1.0 / n
    s = (np.arange(n) + 0.5) * h
    A = np.zeros((n, n))
    idx = np.arange(n)
    A[idx, idx] = -2.0 / h**2
    A[idx[:-1], idx[:-1] + 1] = 1.0 / h**2
    A[idx[1:], idx[1:] - 1] = 1.0 / h**2
    A[0, 0] = -1.0 / h**2                           # symmetry at the centre
    A[-1, -1] = -3.0 / h**2                         # wall value zero at half a cell
    phi = np.zeros(n)
    stages = [Na] if Na <= 2.0 else list(np.geomspace(2.0, Na, int(math.ceil(math.log2(Na / 2.0))) + 1))
    for na in stages:
        for _ in range(100):
            e = np.exp(phi)
            g = 1.0 / (3.0 * np.sum(s**2 * e * h))
            q = na * g * g * s**2 * e
            r0 = A @ phi + q
            J = A + np.diag(q) - 2.0 * g * np.outer(q, 3.0 * s**2 * e * h)
            delta = np.linalg.solve(J, r0)
            phi = phi - delta
            if np.abs(delta).max() < tol * 1e2:
                break
        else:
            raise RuntimeError("slit_heating_numerical did not converge")
    g = 1.0 / (3.0 * np.sum(s**2 * np.exp(phi) * h))
    return g, float(1.5 * phi[0] - 0.5 * phi[1])


def tilt_pressure_numerical(n_r=400, e_small=1e-3, n_phi=64):
    """Reynolds equation in a slightly tilted cone and plate, solved by finite differences.

    The gap is ``beta r (1 + e cos(phi))``, the lower surface turns at ``omega``, the
    pressure vanishes at the rim.  In units of ``eta omega / beta^2`` and ``R`` the equation is
    ``(1/r) d/dr(r^4 g^3 dp/dr) + r d/dphi(g^3 dp/dphi) = 6 r dg/dphi`` with
    ``g = 1 + e cos(phi)``.  Unknowns on a grid in ``ln r`` and ``phi``; the innermost
    radius is ``exp(-12)``, where the regular solution has zero radial gradient.
    Returns ``(r, phi, p)`` with ``p`` already divided by ``e``.
    """
    s = np.linspace(-12.0, 0.0, n_r)                 # s = ln r
    ds = s[1] - s[0]
    phi = np.arange(n_phi) * 2.0 * np.pi / n_phi
    dphi = phi[1] - phi[0]
    g = 1.0 + e_small * np.cos(phi)
    gh = 1.0 + e_small * np.cos(phi + 0.5 * dphi)    # g at phi + dphi/2
    n = n_r * n_phi
    A = np.zeros((n, n))
    b = np.zeros(n)
    idx = lambda i, j: i * n_phi + (j % n_phi)
    # in s: e^{-2s} d/ds(e^{3s} g^3 dp/ds) + e^{s} d/dphi(g^3 dp/dphi) = 6 e^{s} dg/dphi
    # divide by e^{s}: e^{-3s} d/ds(e^{3s} g^3 dp/ds) + d/dphi(g^3 dp/dphi) = 6 dg/dphi
    for i in range(n_r):
        for j in range(n_phi):
            row = idx(i, j)
            if i == n_r - 1:
                A[row, row] = 1.0                     # p = 0 at the rim
                continue
            wp = math.exp(-3.0 * s[i]) * math.exp(3.0 * (s[i] + 0.5 * ds)) * g[j] ** 3 / ds**2
            wm = math.exp(-3.0 * s[i]) * math.exp(3.0 * (s[i] - 0.5 * ds)) * g[j] ** 3 / ds**2
            if i == 0:
                wm = 0.0                              # zero gradient at the inner end
            else:
                A[row, idx(i - 1, j)] += wm
            A[row, idx(i + 1, j)] += wp
            ap = gh[j] ** 3 / dphi**2
            am = gh[(j - 1) % n_phi] ** 3 / dphi**2
            A[row, idx(i, j + 1)] += ap
            A[row, idx(i, j - 1)] += am
            A[row, row] += -(wp + wm + ap + am)
            b[row] = 6.0 * (gh[j] - gh[(j - 1) % n_phi]) / dphi
    p = np.linalg.solve(A, b).reshape(n_r, n_phi)
    return np.exp(s), phi, p / e_small


def tilt_torques_numerical(e, n_r=160, n_phi=48):
    """Newtonian shear torques ``(stationary, moving)`` over the ideal torque for a tilted cone and plate.

    From the finite-difference pressure of ``tilt_pressure_numerical`` at the finite tilt
    ``e``; the shear stress on the two surfaces is ``1/g -+ (g/2) dp/dphi`` in units of
    ``eta omega / beta``.  The radial integral uses the same rule for the ideal torque, so
    that its discretisation error cancels.
    """
    r, phi, p = tilt_pressure_numerical(n_r=n_r, n_phi=n_phi, e_small=e)
    p = p * e
    g = 1.0 + e * np.cos(phi)
    dp = (np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)) / (2.0 * (phi[1] - phi[0]))
    s = np.log(r)
    w = r**3                                           # r^2 dr = r^3 ds
    ideal = float(np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(s)))
    out = []
    for sign in (-1.0, 1.0):
        tau = 1.0 / g[None, :] + sign * 0.5 * g[None, :] * dp
        f = (tau * w[:, None]).mean(axis=1)
        out.append(float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(s))) / ideal)
    return tuple(out)


def rotor_with_liquid_inertia(t, motor_torque, I, R, h, eta, rho, nodes=81, substeps=10):
    """Rotor on parallel disks with the inertia of a Newtonian liquid: angular velocity of the rotor.

    The liquid turns at ``Omega(z, t)`` with ``rho dOmega/dt = eta d2Omega/dz2``, at rest on
    the fixed disk ``z = 0`` and with the rotor at ``z = h``.  The rotor obeys
    ``I w' = M(t) - (pi R^4 / 2) eta dOmega/dz`` at ``z = h``.  Finite volumes in ``z``,
    Crank-Nicolson in time; the rotor is the last unknown.
    """
    t = np.asarray(t, dtype=float)
    n = nodes
    dz = h / (n - 1)
    c = math.pi * R**4 / 2.0
    # unknowns: Omega_1 ... Omega_{n-2} (interior), w (rotor = Omega_{n-1}); Omega_0 = 0
    m = n - 1
    A = np.zeros((m, m))
    for i in range(m - 1):                      # interior node i + 1
        A[i, i] = -2.0 * eta / (rho * dz**2)
        if i > 0:
            A[i, i - 1] = eta / (rho * dz**2)
        A[i, i + 1] = eta / (rho * dz**2)
    # rotor with the half cell of liquid next to it: (I + c rho dz / 2) w' = M - c eta (w - Omega_{n-2}) / dz
    inertia = I + c * rho * dz / 2.0
    A[m - 1, m - 1] = -c * eta / dz / inertia
    A[m - 1, m - 2] = c * eta / dz / inertia
    y = np.zeros(m)
    out = [0.0]
    eye = np.eye(m)
    for k in range(t.size - 1):
        dt = (t[k + 1] - t[k]) / substeps
        left = np.linalg.inv(eye - 0.5 * dt * A)
        step = left @ (eye + 0.5 * dt * A)
        time = t[k]
        for _ in range(substeps):
            f = np.zeros(m)
            f[m - 1] = 0.5 * (motor_torque(time) + motor_torque(time + dt)) / inertia
            y = step @ y + left @ (dt * f)
            time += dt
        out.append(y[m - 1])
    return np.array(out)
