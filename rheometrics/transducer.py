"""The torque transducer of a controlled-strain rheometer: inertia and compliance.

One fixture is driven through the angle ``phi(t)``; the other hangs on a torsion spring of
stiffness ``K`` and has the moment of inertia ``I``.  The spring must twist by ``theta``
to indicate the torque ``K theta``, and the sample sees the angle ``phi - theta``.  The
module has the coupling coefficients of a cone-and-plate sample, the closed solutions of
the resulting oscillator, the closed results without inertia for a Maxwell sample, and a
numerical integration of the full equations.

NumPy only.  SI units; angles in radians.
"""

from __future__ import annotations

import math

import numpy as np

from .extension import _phi1


# ---------------------------------------------------------------------------------------
# Coupling of a cone-and-plate sample
# ---------------------------------------------------------------------------------------
def cone_damping(R, beta, eta):
    """Torque per unit of relative angular velocity for a Newtonian sample, ``2 pi R^3 eta / (3 beta)``."""
    return 2.0 * math.pi * R**3 * np.asarray(eta, dtype=float) / (3.0 * beta)


def cone_stiffness(R, beta, G):
    """Torque per unit of relative angle for an elastic sample, ``2 pi R^3 G / (3 beta)``."""
    return 2.0 * math.pi * R**3 * np.asarray(G, dtype=float) / (3.0 * beta)


def natural_frequency(K, I):
    """``sqrt(K / I)`` in rad/s."""
    return math.sqrt(K / I)


def damping_ratio(C, K, I, xi=0.0):
    """``(C + xi) / (2 sqrt(K I))``: below one the transducer rings, above one it creeps."""
    return (np.asarray(C, dtype=float) + xi) / (2.0 * math.sqrt(K * I))


def critical_viscosity(R, beta, K, I, xi=0.0):
    """Viscosity of the sample at which the transducer is critically damped (zero if already overdamped by ``xi``)."""
    return max(2.0 * math.sqrt(K * I) - xi, 0.0) * 3.0 * beta / (2.0 * math.pi * R**3)


def viscous_time(C, K):
    """Time constant ``C / K`` of a transducer without inertia loaded by a viscous sample."""
    return np.asarray(C, dtype=float) / K


# ---------------------------------------------------------------------------------------
# Closed solutions of I theta'' + c theta' + K theta = 0
# ---------------------------------------------------------------------------------------
def free_twist(t, theta0, rate0, c, K, I):
    """Twist after the drive has stopped, from the twist ``theta0`` and its rate ``rate0`` at ``t = 0``."""
    t = np.asarray(t, dtype=float)
    a = c / (2.0 * I)
    disc = a * a - K / I
    if disc < 0.0:
        w = math.sqrt(-disc)
        return np.exp(-a * t) * (theta0 * np.cos(w * t) + (rate0 + a * theta0) / w * np.sin(w * t))
    if disc == 0.0:
        return np.exp(-a * t) * (theta0 + (rate0 + a * theta0) * t)
    s = math.sqrt(disc)
    s2 = -a - s
    s1 = (K / I) / s2                                # rationalized to avoid cancellation when a^2 >> K/I
    return np.exp(s1 * t) * (theta0 + (rate0 - s1 * theta0) * t * _phi1((s1 - s2) * t))


def settling_time(c, K, I, fraction=0.01):
    """Time for the slowest part of the free response to fall to ``fraction``: ``ln(1/fraction)`` over the slowest decay rate."""
    c = np.asarray(c, dtype=float)
    a = c / (2.0 * I)
    disc = a * a - K / I
    slow = np.where(disc < 0.0, a, 2.0 * (K / I) / (2.0 * (a + np.sqrt(np.maximum(disc, 0.0)))))
    return math.log(1.0 / fraction) / slow


# ---------------------------------------------------------------------------------------
# A Maxwell sample on a transducer without inertia
# ---------------------------------------------------------------------------------------
def compliance_number(S, K):
    """``S / K``: stiffness of the sample over that of the transducer."""
    return np.asarray(S, dtype=float) / K


def step_strain_fraction(kappa):
    """Strain reached in the sample over the commanded strain just after a step, ``1 / (1 + kappa)``."""
    return 1.0 / (1.0 + np.asarray(kappa, dtype=float))


def maxwell_relaxation_apparent(t, G, lam, kappa):
    """Indicated relaxation modulus of a Maxwell sample after a step strain: ``G / (1 + kappa) exp(-t / (lam (1 + kappa)))``."""
    f = 1.0 + kappa
    return G / f * np.exp(-np.asarray(t, dtype=float) / (lam * f))


def maxwell_growth_apparent(t, eta, lam, kappa):
    """Indicated stress-growth viscosity of a Maxwell sample at the start of steady shear: ``eta (1 - exp(-t / (lam (1 + kappa))))``."""
    return eta * (-np.expm1(-np.asarray(t, dtype=float) / (lam * (1.0 + kappa))))


# ---------------------------------------------------------------------------------------
# Full equations
# ---------------------------------------------------------------------------------------
def simulate(t, drive_rate, K, I, C, lam=0.0, C_solvent=0.0, xi=0.0, theta0=0.0, rate0=0.0, torque0=0.0, substeps=20):
    """Twist ``theta`` and sample torque ``M`` against time for a prescribed drive.

    ``I theta'' + xi theta' + K theta = M``.  The sample torque is
    ``M = M_p + C_solvent (phi' - theta')`` with ``M_p + lam M_p' = C (phi' - theta')``
    (one Maxwell mode); with ``lam = 0`` the sample is Newtonian with the coefficient
    ``C + C_solvent``.  ``drive_rate(t)`` is ``phi'``.  ``torque0`` is ``M_p`` at the start,
    which carries a step of the drive angle made at ``t = 0``: ``(C / lam) * step``.
    Fourth-order Runge-Kutta.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 2 or np.any(~np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be finite and strictly increasing with at least two points")
    if not (math.isfinite(I) and I > 0.0 and math.isfinite(K) and K >= 0.0 and substeps >= 1):
        raise ValueError("I must be positive, K non-negative and substeps >= 1")
    if not (math.isfinite(lam) and lam >= 0.0):
        raise ValueError("lam must be finite and non-negative")
    newtonian = lam == 0.0
    c_fast = float(C_solvent + (C if newtonian else 0.0))
    inv_I = 1.0 / I
    inv_lam = 0.0 if newtonian else 1.0 / lam
    k_eff = float(K) + (0.0 if newtonian else float(C) * inv_lam)
    max_rate = max(math.sqrt(max(k_eff, 0.0) * inv_I), (c_fast + xi) * inv_I, inv_lam)

    theta = float(theta0)
    omega = float(rate0)
    mp = 0.0 if newtonian else float(torque0)
    n = t.size
    thetas = np.empty(n, dtype=float)
    torques = np.empty(n, dtype=float)
    thetas[0] = theta
    torques[0] = mp + c_fast * (drive_rate(t[0]) - omega)

    for k in range(n - 1):
        dt = float(t[k + 1] - t[k])
        n_sub = max(int(substeps), math.ceil(4.0 * dt * max_rate))
        h = dt / n_sub
        h2 = 0.5 * h
        h6 = h / 6.0
        time = float(t[k])
        for _ in range(n_sub):
            d0 = drive_rate(time)
            d_mid = drive_rate(time + h2)
            d1 = drive_rate(time + h)

            rel1 = d0 - omega
            k1_0 = omega
            k1_1 = (mp + c_fast * rel1 - K * theta - xi * omega) * inv_I
            k1_2 = 0.0 if newtonian else (C * rel1 - mp) * inv_lam

            th2, om2, mp2 = theta + h2 * k1_0, omega + h2 * k1_1, mp + h2 * k1_2
            rel2 = d_mid - om2
            k2_0 = om2
            k2_1 = (mp2 + c_fast * rel2 - K * th2 - xi * om2) * inv_I
            k2_2 = 0.0 if newtonian else (C * rel2 - mp2) * inv_lam

            th3, om3, mp3 = theta + h2 * k2_0, omega + h2 * k2_1, mp + h2 * k2_2
            rel3 = d_mid - om3
            k3_0 = om3
            k3_1 = (mp3 + c_fast * rel3 - K * th3 - xi * om3) * inv_I
            k3_2 = 0.0 if newtonian else (C * rel3 - mp3) * inv_lam

            th4, om4, mp4 = theta + h * k3_0, omega + h * k3_1, mp + h * k3_2
            rel4 = d1 - om4
            k4_0 = om4
            k4_1 = (mp4 + c_fast * rel4 - K * th4 - xi * om4) * inv_I
            k4_2 = 0.0 if newtonian else (C * rel4 - mp4) * inv_lam

            theta += h6 * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
            omega += h6 * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
            mp += h6 * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)
            time += h
        thetas[k + 1] = theta
        torques[k + 1] = mp + c_fast * (drive_rate(t[k + 1]) - omega)
    return thetas, torques
