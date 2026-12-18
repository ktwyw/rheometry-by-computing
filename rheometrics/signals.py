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

from ._validation import as_int_param, as_real_array, as_real_float


# ---------------------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------------------
def correlate(t, signal, omega):
    """``(a, b)`` such that the signal is ``a sin(omega t) + b cos(omega t)`` plus what the correlation rejects.

    ``t`` must be uniformly spaced and cover a whole number of periods, with the last
    sample one interval before the end: ``a = (2/n) sum y sin``, ``b = (2/n) sum y cos``.
    """
    t = as_real_array(t, "t", ndim=1, min_size=1)
    y = as_real_array(signal, "signal", ndim=1, min_size=1)
    if t.size != y.size:
        raise ValueError("t and signal must have the same length")
    omega = as_real_float(omega, "omega")
    return 2.0 * float(np.mean(y * np.sin(omega * t))), 2.0 * float(np.mean(y * np.cos(omega * t)))


def amplitude_phase(t, signal, omega):
    """Amplitude ``R0`` and phase ``phi`` of the component ``R0 sin(omega t + phi)``."""
    a, b = correlate(t, signal, omega)
    return math.hypot(a, b), math.atan2(b, a)


def sample_times(omega, cycles, per_cycle):
    """Uniform sample times over a whole number of periods, end point left out."""
    omega = as_real_float(omega, "omega", positive=True)
    cycles = as_int_param(cycles, "cycles", min_value=1)
    per_cycle = as_int_param(per_cycle, "per_cycle", min_value=1)
    n = cycles * per_cycle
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
    g = np.asarray(stress_amplitude, dtype=float) / np.asarray(strain_amplitude, dtype=float)
    d = np.asarray(delta, dtype=float)
    g1, g2 = g * np.cos(d), g * np.sin(d)
    if np.ndim(stress_amplitude) == 0 and np.ndim(strain_amplitude) == 0 and np.ndim(delta) == 0:
        return float(g1), float(g2)
    return g1, g2


def modulus_errors(delta, amplitude_error, phase_error):
    """Relative errors ``(dG'/G', dG''/G'')`` for a relative error of the amplitude ratio and an error of the phase (rad), added in quadrature."""
    d_in, ae_in, pe_in = delta, amplitude_error, phase_error
    d = np.asarray(delta, dtype=float)
    ae = np.asarray(amplitude_error, dtype=float)
    pe = np.asarray(phase_error, dtype=float)
    s, c = np.sin(d), np.cos(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        tan_term = np.where(pe == 0.0, 0.0, np.where(np.abs(c) < 1e-15, np.inf, (s / c) * pe))
        cot_term = np.where(pe == 0.0, 0.0, np.where(np.abs(s) < 1e-15, np.inf, (c / s) * pe))
    e1 = np.sqrt(ae**2 + tan_term**2)
    e2 = np.sqrt(ae**2 + cot_term**2)
    if np.ndim(d_in) == 0 and np.ndim(ae_in) == 0 and np.ndim(pe_in) == 0:
        return float(e1), float(e2)
    return e1, e2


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
    K = as_real_float(K, "K", positive=True)
    S_raw = np.asarray(S_raw, dtype=complex)
    if np.any(S_raw == K):
        raise ValueError("S_raw cannot equal transducer stiffness K")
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
    hi = np.abs(w) > 1.0
    w_lo = np.where(hi, 0.0, w)
    w_hi = np.where(hi, w, 1.0)
    inv = 1.0 / w_hi
    frac_lo = (w_lo * w_lo + 1j * w_lo) / (1.0 + w_lo * w_lo)
    frac_hi = (1.0 + 1j * inv) / (1.0 + inv * inv)
    return np.sum(np.asarray(G_i, dtype=float) * np.where(hi, frac_hi, frac_lo), axis=-1)


def relaxation_modulus(t, G_i, lam_i):
    """``G(t) = sum G_i exp(-t / lam_i)``."""
    t = np.asarray(t, dtype=float)[..., None]
    return np.sum(np.asarray(G_i, dtype=float) * np.exp(-t / np.asarray(lam_i, dtype=float)), axis=-1)


def growth_viscosity(t, G_i, lam_i):
    """``eta+(t) = sum G_i lam_i (1 - exp(-t / lam_i))``, the integral of ``G``."""
    t = np.asarray(t, dtype=float)[..., None]
    lam = np.asarray(lam_i, dtype=float)
    return np.sum(np.asarray(G_i, dtype=float) * lam * (-np.expm1(-t / lam)), axis=-1)


# ---------------------------------------------------------------------------------------
# Conversions between the linear material functions
# ---------------------------------------------------------------------------------------
def relaxation_from_growth(t, eta_plus):
    """``G(t) = d eta+ / dt`` by second-order differences on the given (possibly non-uniform) times."""
    t_arr = np.asarray(t, dtype=float)
    eta_arr = np.asarray(eta_plus, dtype=float)
    if (
        t_arr.ndim != 1
        or eta_arr.ndim != 1
        or t_arr.size != eta_arr.size
        or t_arr.size < 3
        or np.any(~np.isfinite(t_arr))
        or np.any(~np.isfinite(eta_arr))
        or np.any(np.diff(t_arr) <= 0.0)
    ):
        raise ValueError("t and eta_plus must be finite 1D arrays of equal length >= 3 with strictly increasing t")
    return np.gradient(eta_arr, t_arr, edge_order=2)


def _quad_moments(z):
    """Evaluate ``M0(z) = int_0^1 e^{-z u} du`` and ``M1(z) = int_0^1 u e^{-z u} du`` stably."""
    z = np.asarray(z, dtype=complex)
    small = np.abs(z) < 0.1
    safe = np.where(small, 1.0 + 0.0j, z)
    ez = np.exp(-safe)
    m0_exact = (1.0 - ez) / safe
    m1_exact = (1.0 - (1.0 + safe) * ez) / (safe * safe)
    zs = np.where(small, z, 0.0 + 0.0j)
    m0_taylor = 1.0 - zs * (
        0.5 - zs * (1.0 / 6.0 - zs * (1.0 / 24.0 - zs * (1.0 / 120.0 - zs * (1.0 / 720.0 - zs * (1.0 / 5040.0 - zs / 40320.0)))))
    )
    m1_taylor = 0.5 - zs * (
        1.0 / 3.0 - zs * (1.0 / 8.0 - zs * (1.0 / 30.0 - zs * (1.0 / 144.0 - zs * (1.0 / 840.0 - zs * (1.0 / 5760.0 - zs / 45360.0)))))
    )
    return np.where(small, m0_taylor, m0_exact), np.where(small, m1_taylor, m1_exact)


def moduli_from_relaxation(t, G, omega):
    """``G*(omega) = i omega int_0^inf G(t) exp(-i omega t) dt`` from sampled ``G(t)``.

    ``G`` is taken as constant from zero to the first time, as linear between the samples
    (integrated exactly against the exponential, so that the phase need not be resolved),
    and beyond the last time as a single exponential with the decay rate of the last two
    samples (or a constant equilibrium plateau ``G[-1]`` when ``G[-2] == G[-1] > 0``).
    """
    t = np.asarray(t, dtype=float)
    G = np.asarray(G, dtype=float)
    if t.ndim != 1 or G.ndim != 1 or t.size != G.size or t.size < 2 or t[0] < 0.0 or np.any(np.diff(t) <= 0.0):
        raise ValueError("t and G must be 1D arrays of equal length >= 2 with non-negative increasing t")
    dt = np.diff(t)
    dG = np.diff(G)
    is_plateau = bool(
        G[-1] > 0.0
        and (
            G[-2] <= G[-1]
            or (G[-2] > 0.0 and t[-1] * math.log(G[-2] / G[-1]) / dt[-1] < 1e-8)
        )
    )
    out = []
    for w in np.atleast_1d(np.asarray(omega, dtype=float)):
        if w == 0.0:
            g_eq = G[-1] if is_plateau else 0.0
            out.append(complex(g_eq, 0.0))
            continue
        e = np.exp(-1j * w * t)
        m0, m1 = _quad_moments(1j * w * dt)
        seg = e[:-1] * dt * (G[:-1] * m0 + dG * m1)
        m0_init, _ = _quad_moments(1j * w * t[0])
        total = np.sum(seg) + G[0] * t[0] * m0_init
        if is_plateau:
            total += G[-1] * e[-1] / (1j * w)
        elif G[-1] > 0.0 and G[-2] > G[-1]:
            rate = math.log(G[-2] / G[-1]) / dt[-1]
            total += G[-1] * e[-1] / (rate + 1j * w)
        out.append(1j * w * total)
    return np.array(out)


def ninomiya_ferry(t, moduli_function):
    """Approximate ``G(t)`` from the dynamic moduli: ``G'(w) - 0.40 G''(0.40 w) + 0.014 G''(10 w)`` at ``w = 1/t``.

    ``moduli_function(omega)`` returns the complex modulus.
    """
    t_in = t
    t_arr = as_real_array(t, "t", positive=True)
    w = 1.0 / t_arr
    res = moduli_function(w).real - 0.40 * moduli_function(0.40 * w).imag + 0.014 * moduli_function(10.0 * w).imag
    return float(res) if np.ndim(t_in) == 0 else res


def ramp_relaxation(t, growth_function, rise):
    """Indicated relaxation modulus after a strain applied at a constant rate during ``rise``: ``[eta+(t) - eta+(t - rise)] / rise`` for ``t > rise``.

    ``growth_function(t)`` returns ``eta+``, the integral of ``G``.  The time is counted
    from the start of the ramp.
    """
    rise = as_real_float(rise, "rise", positive=True)
    t = np.asarray(t, dtype=float)
    return (growth_function(t) - growth_function(np.maximum(t - rise, 0.0))) / rise


def low_pass(t, signal, tau, start=None):
    """A first-order analogue filter of time constant ``tau`` applied to a sampled signal (exact for a signal linear between samples)."""
    if not (math.isfinite(float(tau)) and tau >= 0.0):
        raise ValueError("tau must be finite and non-negative")
    t = np.asarray(t, dtype=float)
    y = np.asarray(signal, dtype=float)
    if (
        t.ndim != 1
        or y.ndim != 1
        or t.size != y.size
        or t.size < 2
        or np.any(~np.isfinite(t))
        or np.any(~np.isfinite(y))
        or np.any(np.diff(t) <= 0.0)
    ):
        raise ValueError("t and signal must be finite 1D arrays of equal length >= 2 with strictly increasing t")
    if start is not None and not math.isfinite(float(start)):
        raise ValueError("start must be finite")
    out = np.empty_like(y)
    out[0] = y[0] if start is None else start
    if tau == 0.0:
        out[1:] = y[1:]
        return out
    for k in range(t.size - 1):
        dt = float(t[k + 1] - t[k])
        x = dt / tau
        decay = math.exp(-x)
        one_minus_decay = -math.expm1(-x)
        if x < 1e-4:
            c_slope = x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0)))
        else:
            c_slope = 1.0 - one_minus_decay / x
        out[k + 1] = out[k] * decay + y[k] * one_minus_decay + (y[k + 1] - y[k]) * c_slope
    return out


# ---------------------------------------------------------------------------------------
# Multi-wave strains and changing samples
# ---------------------------------------------------------------------------------------
def multiwave(t, omega, harmonics, amplitudes, phases=None):
    """``sum_k A_k sin(m_k omega t + p_k)`` for integer harmonics ``m_k`` of the fundamental."""
    t = np.asarray(t, dtype=float)
    harmonics = tuple(harmonics)
    amplitudes = tuple(amplitudes)
    phases = tuple(np.zeros(len(harmonics))) if phases is None else tuple(phases)
    out = np.zeros_like(t)
    for m, a, p in zip(harmonics, amplitudes, phases, strict=True):
        out = out + a * np.sin(m * omega * t + p)
    return out


def mutation_number(omega, G, dG_dt):
    """Relative change of a modulus during one period, ``(2 pi / omega) |dG/dt| / G``."""
    return 2.0 * math.pi / np.asarray(omega, dtype=float) * np.abs(dG_dt) / np.asarray(G, dtype=float)
