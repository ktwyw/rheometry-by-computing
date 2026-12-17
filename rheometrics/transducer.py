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
    """Viscosity of the sample at which the transducer is critically damped."""
    return (2.0 * math.sqrt(K * I) - xi) * 3.0 * beta / (2.0 * math.pi * R**3)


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
    s1, s2 = -a + s, -a - s
    b1 = (rate0 - s2 * theta0) / (s1 - s2)
    return b1 * np.exp(s1 * t) + (theta0 - b1) * np.exp(s2 * t)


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
    return eta * (1.0 - np.exp(-np.asarray(t, dtype=float) / (lam * (1.0 + kappa))))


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
    newtonian = lam == 0.0
    c_fast = C_solvent + (C if newtonian else 0.0)

    def rhs(time, y):
        theta, omega, mp = y
        rel = drive_rate(time) - omega
        torque = mp + c_fast * rel
        dmp = 0.0 if newtonian else (C * rel - mp) / lam
        return np.array([omega, (torque - K * theta - xi * omega) / I, dmp])

    y = np.array([theta0, rate0, 0.0 if newtonian else torque0])
    thetas, torques = [y[0]], [y[2] + c_fast * (drive_rate(t[0]) - y[1])]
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
        thetas.append(y[0])
        torques.append(y[2] + c_fast * (drive_rate(t[k + 1]) - y[1]))
    return np.array(thetas), np.array(torques)
