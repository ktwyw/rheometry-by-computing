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

from .extension import _phi1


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
    return M / b * (-np.expm1(-np.asarray(t, dtype=float) * b / I))


def step_angle(t, M, b, I):
    """Angle after a step of the torque, ``(M / b)[t - t_I (1 - exp(-t / t_I))]``."""
    t_arr = np.asarray(t, dtype=float)
    ti = I / b
    x = t_arr / ti
    small = np.abs(x) < 1e-3
    xs = np.where(small, x, 0.0)
    taylor = ti * xs * xs * (0.5 - xs * (1.0 / 6.0 - xs * (1.0 / 24.0 - xs / 120.0)))
    safe_x = np.where(small, 1.0, x)
    exact = ti * (safe_x + np.expm1(-safe_x))
    out = (M / b) * np.where(small, taylor, exact)
    return out if np.ndim(t) else float(out)


def ramp_velocity(t, slope, b, I):
    """Angular velocity for a torque ``slope * t``: ``(slope / b)[t - t_I (1 - exp(-t / t_I))]``."""
    return step_angle(t, slope, b, I)


def loop_velocity(t, slope, t_up, b, I):
    """Angular velocity for a torque that rises as ``slope * t`` until ``t_up``, falls back to zero at ``2 t_up``, and stays zero thereafter."""
    t_arr = np.asarray(t, dtype=float)
    ti = I / b
    t_up_f = float(t_up)
    up = ramp_velocity(np.clip(t_arr, 0.0, t_up_f), slope, b, I)
    s = np.clip(t_arr - t_up_f, 0.0, t_up_f)
    w_turn = float(ramp_velocity(t_up_f, slope, b, I))
    # falling branch: I w' + b w = slope (t_up - s), w(0) = w_turn
    particular = slope / b * (t_up_f - s + ti)
    down = particular + (w_turn - slope / b * (t_up_f + ti)) * np.exp(-s / ti)
    w_end = slope / b * ti + (w_turn - slope / b * (t_up_f + ti)) * math.exp(-t_up_f / ti)
    tail = w_end * np.exp(-np.maximum(t_arr - 2.0 * t_up_f, 0.0) / ti)
    out = np.where(t_arr <= 0.0, 0.0, np.where(t_arr <= t_up_f, up, np.where(t_arr <= 2.0 * t_up_f, down, tail)))
    return out if np.ndim(t) else float(out)


def loop_torque(t, slope, t_up):
    """The commanded torque of the loop."""
    t = np.asarray(t, dtype=float)
    return slope * np.where(t <= 0.0, 0.0, np.where(t <= t_up, t, np.maximum(2.0 * t_up - t, 0.0)))


def corrected_torque(t, angle, motor_torque, I, xi=0.0):
    """Torque on the sample, ``M - I theta'' - xi theta'``, from the measured angle (differences on the given grid)."""
    t = np.asarray(t, dtype=float)
    w = np.gradient(np.asarray(angle, dtype=float), t)
    return np.asarray(motor_torque, dtype=float) - I * np.gradient(w, t) - xi * w


def smooth(y, points):
    """Moving average over an odd number of points, with the ends held."""
    if isinstance(points, (bool, np.bool_)) or not isinstance(points, (int, np.integer)) or int(points) < 1:
        raise ValueError("points must be a positive integer")
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a non-empty 1D array")
    m = int(points) | 1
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
    if s == 0.0:
        return M / k * (1.0 - np.exp(-a * t) * (1.0 + a * t))
    s2 = -a - s
    s1 = (k / I) / s2                                # rationalized to avoid cancellation when a^2 >> k/I
    return M / k * (1.0 - np.exp(s1 * t) * (1.0 - s1 * t * _phi1((s1 - s2) * t)))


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
    if t.ndim != 1 or y.ndim != 1 or t.size != y.size or t.size < 5 or np.any(~np.isfinite(t)) or np.any(~np.isfinite(y)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("t and angle must be finite 1D arrays of equal length >= 5 with strictly increasing t")
    if final is None:
        final = float(np.mean(y[-max(y.size // 10, 1):]))
    d = y - final
    times, values = [], []
    i = 1
    while i < d.size - 1:
        dl = d[i] - d[i - 1]
        dr = d[i + 1] - d[i]
        if dl * dr < 0.0:
            # Exact vertex of the quadratic through (t[i-1], d[i-1]), (t[i], d[i]), (t[i+1], d[i+1])
            h1 = t[i] - t[i - 1]
            h2 = t[i + 1] - t[i]
            s1 = dl / h1
            s2 = dr / h2
            a_quad = (s2 - s1) / (h1 + h2)
            b_quad = (s1 * h2 + s2 * h1) / (h1 + h2)
            dt_v = -0.5 * b_quad / a_quad
            times.append(t[i] + dt_v)
            values.append(abs(d[i] + 0.5 * b_quad * dt_v))
        elif dr == 0.0 and dl != 0.0 and i + 2 < d.size and dl * (d[i + 2] - d[i + 1]) < 0.0:
            times.append(0.5 * (t[i] + t[i + 1]))
            values.append(abs(d[i]))
            i += 1
        if len(times) == 5:
            break
        i += 1
    if len(times) < 3:
        raise ValueError("fewer than three extrema: the curve does not ring")
    times, values = np.array(times), np.array(values)
    if np.any(values <= 0.0):
        raise ValueError("zero extremum amplitude: logarithmic decrement is undefined")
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
    if t.ndim != 1 or t.size < 2 or np.any(~np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be finite and strictly increasing with at least two points")
    if not (math.isfinite(I) and I > 0.0 and substeps >= 1):
        raise ValueError("I must be positive and substeps >= 1")
    modes = tuple((float(bj), float(lj)) for bj, lj in modes)
    for _, lj in modes:
        if not (math.isfinite(lj) and lj > 0.0):
            raise ValueError("Maxwell mode relaxation times must be positive and finite")
    nm = len(modes)
    inv_I = 1.0 / I
    damp = float(b_solvent + xi)
    k_eff = float(k) + sum(bj / lj for bj, lj in modes)
    max_rate = max(
        math.sqrt(max(k_eff, 0.0) * inv_I),
        damp * inv_I,
        max((1.0 / lj for _, lj in modes), default=0.0),
    )

    n = t.size
    angles = np.empty(n, dtype=float)
    speeds = np.empty(n, dtype=float)
    theta, w = 0.0, 0.0
    angles[0], speeds[0] = 0.0, 0.0

    if nm == 0:
        for i in range(n - 1):
            dt = float(t[i + 1] - t[i])
            n_sub = max(int(substeps), math.ceil(4.0 * dt * max_rate))
            h = dt / n_sub
            h2, h6 = 0.5 * h, h / 6.0
            time = float(t[i])
            for _ in range(n_sub):
                m0 = motor_torque(time)
                mm = motor_torque(time + h2)
                m1 = motor_torque(time + h)

                k1_0 = w
                k1_1 = (m0 - k * theta - damp * w) * inv_I
                th2, w2 = theta + h2 * k1_0, w + h2 * k1_1
                k2_0 = w2
                k2_1 = (mm - k * th2 - damp * w2) * inv_I
                th3, w3 = theta + h2 * k2_0, w + h2 * k2_1
                k3_0 = w3
                k3_1 = (mm - k * th3 - damp * w3) * inv_I
                th4, w4 = theta + h * k3_0, w + h * k3_1
                k4_0 = w4
                k4_1 = (m1 - k * th4 - damp * w4) * inv_I

                theta += h6 * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
                w += h6 * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
                time += h
            angles[i + 1], speeds[i + 1] = theta, w
        return angles, speeds

    b_vec = [bj for bj, _ in modes]
    inv_l = [1.0 / lj for _, lj in modes]
    m_state = [0.0] * nm
    m2 = [0.0] * nm
    m3 = [0.0] * nm
    m4 = [0.0] * nm
    k1m = [0.0] * nm
    k2m = [0.0] * nm
    k3m = [0.0] * nm
    k4m = [0.0] * nm

    for i in range(n - 1):
        dt = float(t[i + 1] - t[i])
        n_sub = max(int(substeps), math.ceil(4.0 * dt * max_rate))
        h = dt / n_sub
        h2, h6 = 0.5 * h, h / 6.0
        time = float(t[i])
        for _ in range(n_sub):
            m0 = motor_torque(time)
            mm = motor_torque(time + h2)
            m1 = motor_torque(time + h)

            k1_0 = w
            k1_1 = (m0 - k * theta - damp * w - sum(m_state)) * inv_I
            for j in range(nm):
                k1m[j] = (b_vec[j] * w - m_state[j]) * inv_l[j]
                m2[j] = m_state[j] + h2 * k1m[j]

            th2, w2 = theta + h2 * k1_0, w + h2 * k1_1
            k2_0 = w2
            k2_1 = (mm - k * th2 - damp * w2 - sum(m2)) * inv_I
            for j in range(nm):
                k2m[j] = (b_vec[j] * w2 - m2[j]) * inv_l[j]
                m3[j] = m_state[j] + h2 * k2m[j]

            th3, w3 = theta + h2 * k2_0, w + h2 * k2_1
            k3_0 = w3
            k3_1 = (mm - k * th3 - damp * w3 - sum(m3)) * inv_I
            for j in range(nm):
                k3m[j] = (b_vec[j] * w3 - m3[j]) * inv_l[j]
                m4[j] = m_state[j] + h * k3m[j]

            th4, w4 = theta + h * k3_0, w + h * k3_1
            k4_0 = w4
            k4_1 = (m1 - k * th4 - damp * w4 - sum(m4)) * inv_I
            for j in range(nm):
                k4m[j] = (b_vec[j] * w4 - m4[j]) * inv_l[j]
                m_state[j] += h6 * (k1m[j] + 2.0 * k2m[j] + 2.0 * k3m[j] + k4m[j])

            theta += h6 * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
            w += h6 * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
            time += h
        angles[i + 1], speeds[i + 1] = theta, w
    return angles, speeds


def maxwell_roots(I, b, lam, b_solvent=0.0):
    """Rates of the free motion of the rotor on one Maxwell mode with a solvent: roots of ``I lam s^2 + (I + b_solvent lam) s + b + b_solvent = 0``.

    (The third root is zero: the angle itself is free.)
    """
    return np.roots([I * lam, I + b_solvent * lam, b + b_solvent])
