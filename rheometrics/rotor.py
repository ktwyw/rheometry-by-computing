"""The rotor of a controlled-stress rheometer: instrument inertia.

A motor applies the torque ``M(t)`` to a rotor of moment of inertia ``I`` that carries one
fixture; the angle of the same rotor is measured.  The sample receives the motor torque
minus what accelerates the rotor.  The module has the closed responses with a Newtonian
sample (step, ramp, loop), the correction for inertia, the ringing of the rotor on an
elastic sample and its use, and a numerical integration for a sample with memory.

NumPy only.  SI units; angles in radians.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------------------
# Geometry: sample torque = stiffness_factor * G * angle = stiffness_factor * eta * angular velocity
# ---------------------------------------------------------------------------------------
def disk_factor(R, h):
    """``pi R^4 / (2 h)``: torque of parallel disks per unit of modulus and angle (or viscosity and angular velocity)."""
    return math.pi * R**4 / (2.0 * h)


def cone_factor(R, beta):
    """``2 pi R^3 / (3 beta)``: the same for a cone and plate."""
    return 2.0 * math.pi * R**3 / (3.0 * beta)


def inertia_time(I, b):
    """``I / b``, the time in which the rotor approaches its steady speed on a Newtonian sample of coefficient ``b``."""
    return I / np.asarray(b, dtype=float)


# ---------------------------------------------------------------------------------------
# Newtonian sample: I w' + b w = M(t)
# ---------------------------------------------------------------------------------------
def step_velocity(t, M, b, I):
    """Angular velocity after a step of the torque, ``(M / b)(1 - exp(-t / t_I))``."""
    return M / b * (1.0 - np.exp(-np.asarray(t, dtype=float) * b / I))


def step_angle(t, M, b, I):
    """Angle after a step of the torque, ``(M / b)[t - t_I (1 - exp(-t / t_I))]``."""
    t = np.asarray(t, dtype=float)
    ti = I / b
    return M / b * (t - ti * (1.0 - np.exp(-t / ti)))


def ramp_velocity(t, slope, b, I):
    """Angular velocity for a torque ``slope * t``: ``(slope / b)[t - t_I (1 - exp(-t / t_I))]``."""
    return step_angle(t, slope, b, I)


def loop_velocity(t, slope, t_up, b, I):
    """Angular velocity for a torque that rises as ``slope * t`` until ``t_up`` and falls back at the same rate to zero at ``2 t_up``."""
    t = np.asarray(t, dtype=float)
    ti = I / b
    up = ramp_velocity(np.minimum(t, t_up), slope, b, I)
    s = np.maximum(t - t_up, 0.0)
    w_turn = float(ramp_velocity(t_up, slope, b, I))
    # falling branch: I w' + b w = slope (t_up - s), w(0) = w_turn
    particular = slope / b * (t_up - s + ti)
    down = particular + (w_turn - slope / b * (t_up + ti)) * np.exp(-s / ti)
    return np.where(t <= t_up, up, down)


def loop_torque(t, slope, t_up):
    """The commanded torque of the loop."""
    t = np.asarray(t, dtype=float)
    return slope * np.where(t <= t_up, t, np.maximum(2.0 * t_up - t, 0.0))


def corrected_torque(t, angle, motor_torque, I, xi=0.0):
    """Torque on the sample, ``M - I theta'' - xi theta'``, from the measured angle (differences on the given grid)."""
    t = np.asarray(t, dtype=float)
    w = np.gradient(np.asarray(angle, dtype=float), t)
    return np.asarray(motor_torque, dtype=float) - I * np.gradient(w, t) - xi * w


def smooth(y, points):
    """Moving average over an odd number of points, with the ends held."""
    m = max(int(points) | 1, 1)
    y = np.asarray(y, dtype=float)
    pad = np.concatenate((np.full(m // 2, y[0]), y, np.full(m // 2, y[-1])))
    return np.convolve(pad, np.ones(m) / m, mode="valid")


# ---------------------------------------------------------------------------------------
# Elastic sample: I theta'' + b theta' + k theta = M
# ---------------------------------------------------------------------------------------
def ringing_frequency(k, b, I):
    """``(omega*, a)`` of the free oscillation ``exp(-a t) cos(omega* t)``; ``omega*`` is zero if overdamped."""
    a = b / (2.0 * I)
    return math.sqrt(max(k / I - a * a, 0.0)), a


def creep_kelvin_voigt(t, M, k, b, I):
    """Angle after a step of the torque with a sample that is a spring ``k`` and a dashpot ``b`` in parallel."""
    t = np.asarray(t, dtype=float)
    w, a = ringing_frequency(k, b, I)
    if w > 0.0:
        return M / k * (1.0 - np.exp(-a * t) * (np.cos(w * t) + a / w * np.sin(w * t)))
    s = math.sqrt(a * a - k / I)
    s1, s2 = -a + s, -a - s
    if s == 0.0:
        return M / k * (1.0 - np.exp(-a * t) * (1.0 + a * t))
    return M / k * (1.0 - (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1))


def ringing_moduli(omega_star, decrement, I, factor):
    """``(G', G'')`` at the ringing frequency from that frequency and the logarithmic decrement per period.

    ``G' = I omega*^2 [1 + (Delta / 2 pi)^2] / factor``, ``G'' = I omega*^2 (Delta / pi) / factor``.
    """
    g1 = I * omega_star**2 * (1.0 + (decrement / (2.0 * math.pi)) ** 2) / factor
    g2 = I * omega_star**2 * decrement / math.pi / factor
    return g1, g2


def measure_ringing(t, angle, final=None):
    """``(omega*, Delta)`` from a creep curve that rings: successive maxima and minima about the final value.

    The extrema are located by a parabola through the three samples around each one.
    ``final`` defaults to the mean of the last tenth of the record.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(angle, dtype=float)
    if final is None:
        final = float(np.mean(y[-max(y.size // 10, 1):]))
    d = y - final
    times, values = [], []
    for i in range(1, d.size - 1):
        if (d[i] - d[i - 1]) * (d[i + 1] - d[i]) < 0.0:
            den = d[i - 1] - 2.0 * d[i] + d[i + 1]
            shift = 0.5 * (d[i - 1] - d[i + 1]) / den
            times.append(t[i] + shift * (t[i + 1] - t[i]))
            values.append(abs(d[i] - 0.25 * (d[i - 1] - d[i + 1]) * shift))
        if len(times) == 5:
            break
    if len(times) < 3:
        raise ValueError("fewer than three extrema: the curve does not ring")
    times, values = np.array(times), np.array(values)
    half_period = float(np.mean(np.diff(times)))
    decrement = 2.0 * float(np.mean(np.log(values[:-1] / values[1:])))
    return math.pi / half_period, decrement


# ---------------------------------------------------------------------------------------
# A sample with memory: numerical integration
# ---------------------------------------------------------------------------------------
def simulate(t, motor_torque, I, b_solvent=0.0, modes=(), k=0.0, xi=0.0, substeps=20):
    """Angle and angular velocity of the rotor for a prescribed motor torque.

    ``I theta'' + xi theta' + M_s = M(t)`` with the sample torque
    ``M_s = k theta + b_solvent theta' + sum_i m_i`` and Maxwell modes
    ``m_i + lam_i m_i' = b_i theta'`` given as pairs ``(b_i, lam_i)``.  Fourth-order
    Runge-Kutta.  With no solvent, no spring and only Maxwell modes the rotor equation is
    still of second order because ``I > 0``.
    """
    t = np.asarray(t, dtype=float)
    modes = tuple(modes)
    nm = len(modes)

    def rhs(time, y):
        theta, w = y[0], y[1]
        sample = k * theta + b_solvent * w + float(np.sum(y[2:]))
        out = np.empty_like(y)
        out[0] = w
        out[1] = (motor_torque(time) - sample - xi * w) / I
        for j, (bj, lj) in enumerate(modes):
            out[2 + j] = (bj * w - y[2 + j]) / lj
        return out

    y = np.zeros(2 + nm)
    angles, speeds = [0.0], [0.0]
    for i in range(t.size - 1):
        h = (t[i + 1] - t[i]) / substeps
        time = t[i]
        for _ in range(substeps):
            k1 = rhs(time, y)
            k2 = rhs(time + 0.5 * h, y + 0.5 * h * k1)
            k3 = rhs(time + 0.5 * h, y + 0.5 * h * k2)
            k4 = rhs(time + h, y + h * k3)
            y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            time += h
        angles.append(y[0])
        speeds.append(y[1])
    return np.array(angles), np.array(speeds)


def maxwell_roots(I, b, lam, b_solvent=0.0):
    """Rates of the free motion of the rotor on one Maxwell mode with a solvent: roots of ``I lam s^2 + (I + b_solvent lam) s + b + b_solvent = 0``.

    (The third root is zero: the angle itself is free.)
    """
    return np.roots([I * lam, I + b_solvent * lam, b + b_solvent])
