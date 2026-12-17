"""From signals to the dynamic moduli, and between the linear material functions.

Correlation of sampled signals with a reference wave, its response to noise and to other
frequencies, the corrections of the raw moduli for the inertia and compliance of the two
kinds of rotational rheometer, multi-wave strains, and the conversions between the
relaxation modulus, the stress growth and the dynamic moduli of a liquid in its linear
range.

NumPy only.  SI units; phases in radians unless stated.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------------------
def correlate(t, signal, omega):
    """``(a, b)`` such that the signal is ``a sin(omega t) + b cos(omega t)`` plus what the correlation rejects.

    ``t`` must be uniformly spaced and cover a whole number of periods, with the last
    sample one interval before the end: ``a = (2/n) sum y sin``, ``b = (2/n) sum y cos``.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(signal, dtype=float)
    return 2.0 * float(np.mean(y * np.sin(omega * t))), 2.0 * float(np.mean(y * np.cos(omega * t)))


def amplitude_phase(t, signal, omega):
    """Amplitude ``R0`` and phase ``phi`` of the component ``R0 sin(omega t + phi)``."""
    a, b = correlate(t, signal, omega)
    return math.hypot(a, b), math.atan2(b, a)


def sample_times(omega, cycles, per_cycle):
    """Uniform sample times over a whole number of periods, end point left out."""
    n = int(cycles) * int(per_cycle)
    return np.arange(n) * (2.0 * math.pi / omega) / per_cycle


def correlator_gain(ratio, cycles):
    """Largest response of an N-cycle correlation to a unit wave at ``ratio`` times the reference frequency.

    ``|sinc(N (ratio - 1))| + |sinc(N (ratio + 1))|`` with ``sinc(x) = sin(pi x) / (pi x)``:
    an upper bound over the phase of the interfering wave, exact where one term dominates.
    """
    r = np.asarray(ratio, dtype=float)
    return np.abs(np.sinc(cycles * (r - 1.0))) + np.abs(np.sinc(cycles * (r + 1.0)))


def noise_std(sigma, samples):
    """Standard deviation of ``a`` and of ``b`` for white noise of standard deviation ``sigma`` on each of ``samples`` readings: ``sigma sqrt(2 / n)``."""
    return np.asarray(sigma, dtype=float) * np.sqrt(2.0 / np.asarray(samples, dtype=float))


# ---------------------------------------------------------------------------------------
# Moduli and their errors
# ---------------------------------------------------------------------------------------
def moduli(stress_amplitude, strain_amplitude, delta):
    """``(G', G'')`` from the amplitudes and the phase lead ``delta`` of the stress."""
    g = stress_amplitude / strain_amplitude
    return g * math.cos(delta), g * math.sin(delta)


def modulus_errors(delta, amplitude_error, phase_error):
    """Relative errors ``(dG'/G', dG''/G'')`` for a relative error of the amplitude ratio and an error of the phase (rad), added in quadrature."""
    delta = np.asarray(delta, dtype=float)
    return (np.sqrt(amplitude_error**2 + (np.tan(delta) * phase_error) ** 2),
            np.sqrt(amplitude_error**2 + (phase_error / np.tan(delta)) ** 2))


# ---------------------------------------------------------------------------------------
# Instrument corrections in oscillation
# ---------------------------------------------------------------------------------------
def strain_controlled_raw(S, K, I, omega):
    """Indicated complex stiffness ``K theta / phi`` of a torsion-bar transducer for the true complex stiffness ``S`` of the sample.

    ``(K - I omega^2) theta = S (phi - theta)``, hence ``K S / (K - I omega^2 + S)``.
    """
    S = np.asarray(S, dtype=complex)
    return K * S / (K - I * np.asarray(omega, dtype=float) ** 2 + S)


def strain_controlled_correct(S_raw, K, I, omega):
    """The inverse: ``S = S_raw (1 - I omega^2 / K) / (1 - S_raw / K)``."""
    S_raw = np.asarray(S_raw, dtype=complex)
    return S_raw * (1.0 - I * np.asarray(omega, dtype=float) ** 2 / K) / (1.0 - S_raw / K)


def stress_controlled_raw(G, F, I, omega, xi=0.0):
    """Raw complex modulus ``M / (F theta)`` of a controlled-stress rheometer: ``G - I omega^2 / F + i omega xi / F``."""
    omega = np.asarray(omega, dtype=float)
    return np.asarray(G, dtype=complex) - I * omega**2 / F + 1j * omega * xi / F


def stress_controlled_correct(G_raw, F, I, omega, xi=0.0):
    """The inverse: add the inertia term and remove the bearing friction."""
    omega = np.asarray(omega, dtype=float)
    return np.asarray(G_raw, dtype=complex) + I * omega**2 / F - 1j * omega * xi / F


# ---------------------------------------------------------------------------------------
# Maxwell modes
# ---------------------------------------------------------------------------------------
def maxwell_moduli(omega, G_i, lam_i):
    """Complex modulus ``G' + i G''`` of a set of Maxwell modes."""
    w = np.asarray(omega, dtype=float)[..., None] * np.asarray(lam_i, dtype=float)
    return np.sum(np.asarray(G_i, dtype=float) * (w**2 + 1j * w) / (1.0 + w**2), axis=-1)


def relaxation_modulus(t, G_i, lam_i):
    """``G(t) = sum G_i exp(-t / lam_i)``."""
    t = np.asarray(t, dtype=float)[..., None]
    return np.sum(np.asarray(G_i, dtype=float) * np.exp(-t / np.asarray(lam_i, dtype=float)), axis=-1)


def growth_viscosity(t, G_i, lam_i):
    """``eta+(t) = sum G_i lam_i (1 - exp(-t / lam_i))``, the integral of ``G``."""
    t = np.asarray(t, dtype=float)[..., None]
    lam = np.asarray(lam_i, dtype=float)
    return np.sum(np.asarray(G_i, dtype=float) * lam * (1.0 - np.exp(-t / lam)), axis=-1)


# ---------------------------------------------------------------------------------------
# Conversions between the linear material functions
# ---------------------------------------------------------------------------------------
def relaxation_from_growth(t, eta_plus):
    """``G(t) = d eta+ / dt`` by second-order differences on the given (possibly non-uniform) times."""
    return np.gradient(np.asarray(eta_plus, dtype=float), np.asarray(t, dtype=float))


def moduli_from_relaxation(t, G, omega):
    """``G*(omega) = i omega int_0^inf G(t) exp(-i omega t) dt`` from sampled ``G(t)``.

    ``G`` is taken as constant from zero to the first time, as linear between the samples
    (integrated exactly against the exponential, so that the phase need not be resolved),
    and as a single exponential beyond the last time, with the decay rate of the last two
    samples.
    """
    t = np.asarray(t, dtype=float)
    G = np.asarray(G, dtype=float)
    out = []
    for w in np.atleast_1d(np.asarray(omega, dtype=float)):
        e = np.exp(-1j * w * t)
        dt = np.diff(t)
        slope = np.diff(G) / dt
        # int (G_k + s (t - t_k)) e^{-i w t} dt over each interval, by parts
        seg = (G[1:] * e[1:] - G[:-1] * e[:-1]) / (-1j * w) - slope * (e[1:] - e[:-1]) / (-1j * w) ** 2
        total = np.sum(seg) + G[0] * (e[0] - 1.0) / (-1j * w)
        if G[-1] > 0.0 and G[-2] > G[-1]:
            rate = math.log(G[-2] / G[-1]) / dt[-1]
            total += G[-1] * e[-1] / (rate + 1j * w)
        out.append(1j * w * total)
    return np.array(out)


def ninomiya_ferry(t, moduli_function):
    """Approximate ``G(t)`` from the dynamic moduli: ``G'(w) - 0.40 G''(0.40 w) + 0.014 G''(10 w)`` at ``w = 1/t``.

    ``moduli_function(omega)`` returns the complex modulus.
    """
    w = 1.0 / np.asarray(t, dtype=float)
    return moduli_function(w).real - 0.40 * moduli_function(0.40 * w).imag + 0.014 * moduli_function(10.0 * w).imag


def ramp_relaxation(t, growth_function, rise):
    """Indicated relaxation modulus after a strain applied at a constant rate during ``rise``: ``[eta+(t) - eta+(t - rise)] / rise`` for ``t > rise``.

    ``growth_function(t)`` returns ``eta+``, the integral of ``G``.  The time is counted
    from the start of the ramp.
    """
    t = np.asarray(t, dtype=float)
    return (growth_function(t) - growth_function(np.maximum(t - rise, 0.0))) / rise


def low_pass(t, signal, tau, start=None):
    """A first-order analogue filter of time constant ``tau`` applied to a sampled signal (exact for a signal linear between samples)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(signal, dtype=float)
    out = np.empty_like(y)
    out[0] = y[0] if start is None else start
    for k in range(t.size - 1):
        dt = t[k + 1] - t[k]
        slope = (y[k + 1] - y[k]) / dt
        out[k + 1] = y[k + 1] - tau * slope + (out[k] - y[k] + tau * slope) * math.exp(-dt / tau)
    return out


# ---------------------------------------------------------------------------------------
# Multi-wave strains and changing samples
# ---------------------------------------------------------------------------------------
def multiwave(t, omega, harmonics, amplitudes, phases=None):
    """``sum_k A_k sin(m_k omega t + p_k)`` for integer harmonics ``m_k`` of the fundamental."""
    t = np.asarray(t, dtype=float)
    phases = np.zeros(len(harmonics)) if phases is None else phases
    return sum(a * np.sin(m * omega * t + p) for m, a, p in zip(harmonics, amplitudes, phases))


def mutation_number(omega, G, dG_dt):
    """Relative change of a modulus during one period, ``(2 pi / omega) |dG/dt| / G``."""
    return 2.0 * math.pi / np.asarray(omega, dtype=float) * np.abs(dG_dt) / np.asarray(G, dtype=float)
