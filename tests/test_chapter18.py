import math

import numpy as np
import pytest

from rheometrics import rotor as ro
from rheometrics import signals as sg
from rheometrics import transducer as td

G_I = np.array([1e5, 3e4, 1e4, 3e3])
L_I = np.array([0.01, 0.1, 1.0, 10.0])


def test_correlation():
    w = 3.0
    t = sg.sample_times(w, 4, 64)
    assert t.size == 256 and t[-1] == pytest.approx(4 * 2 * math.pi / w * (1 - 1 / 256))
    y = 2.0 * np.sin(w * t + 0.7) + 0.5 + 0.3 * np.sin(3 * w * t + 1.0)
    amp, ph = sg.amplitude_phase(t, y, w)
    assert amp == pytest.approx(2.0, abs=1e-12) and ph == pytest.approx(0.7, abs=1e-12)
    assert sg.amplitude_phase(t, y, 3 * w)[0] == pytest.approx(0.3, abs=1e-12)
    g1, g2 = sg.moduli(200.0, 0.01, math.radians(30.0))
    assert g1 == pytest.approx(2e4 * math.cos(math.radians(30.0))) and g2 == pytest.approx(1e4)


def test_filter_and_noise():
    assert float(sg.correlator_gain(1.0, 7)) == pytest.approx(1.0)
    assert float(sg.correlator_gain(3.0, 1)) == pytest.approx(0.0, abs=1e-12)
    assert float(sg.correlator_gain(0.5, 10)) == pytest.approx(0.0, abs=1e-12)
    t = sg.sample_times(1.0, 1, 400)
    num = max(math.hypot(*sg.correlate(t, np.sin(1.5 * t + psi), 1.0)) for psi in np.linspace(0, math.pi, 181))
    assert num == pytest.approx(float(sg.correlator_gain(1.5, 1)), abs=1e-4)
    assert float(sg.noise_std(0.05, 320)) == pytest.approx(0.05 * math.sqrt(2 / 320))
    rng = np.random.default_rng(1)
    tt = sg.sample_times(1.0, 10, 32)
    a = [sg.correlate(tt, np.sin(tt) + 0.1 * rng.standard_normal(tt.size), 1.0)[0] for _ in range(2000)]
    assert np.std(a) == pytest.approx(float(sg.noise_std(0.1, tt.size)), rel=0.08)
    e1, e2 = sg.modulus_errors(math.atan(57.3), 0.0, math.radians(0.1))
    assert float(e1) == pytest.approx(0.1, rel=1e-3) and float(e2) < 1e-4


def test_instrument_corrections_in_time_domain():
    R, beta, K, I = 12.5e-3, 0.1, 10.0, 1.6e-4
    F = float(td.cone_stiffness(R, beta, 1.0))
    G, lam, eta_s = 1e5, 1.0, 1e3
    w, per = 30.0, 64
    t = sg.sample_times(w, 40, per)
    theta, _ = td.simulate(t, lambda s: 0.01 * w * math.cos(w * s), K, I, F * G * lam, lam=lam, C_solvent=F * eta_s, substeps=40)
    tail = slice(30 * per, None)
    a, b = sg.correlate(t[tail], theta[tail], w)
    S_raw = K * (a + 1j * b) / 0.01
    G_true = G * ((w * lam) ** 2 + 1j * w * lam) / (1 + (w * lam) ** 2) + 1j * w * eta_s
    assert complex(sg.strain_controlled_raw(F * G_true, K, I, w)) == pytest.approx(S_raw, rel=1e-4)
    assert complex(sg.strain_controlled_correct(S_raw, K, I, w)) / F == pytest.approx(G_true, rel=1e-4)
    assert abs(S_raw / F) < 0.8 * abs(G_true)                      # the raw modulus is far off
    # rotor
    Fd, Ir = ro.disk_factor(30e-3, 0.5e-3), 2e-5
    G2, lam2, es2, w2 = 10.0, 0.1, 5e-3, 100.0
    t2 = sg.sample_times(w2, 60, per)
    ang, _ = ro.simulate(t2, lambda s: 1e-6 * math.sin(w2 * s), Ir, b_solvent=Fd * es2, modes=((Fd * G2 * lam2, lam2),), xi=Fd * 0.2, substeps=40)
    tail = slice(50 * per, None)
    a, b = sg.correlate(t2[tail], ang[tail] - np.mean(ang[tail]), w2)
    G_raw = 1e-6 / (Fd * (a + 1j * b))
    G_true2 = G2 * ((w2 * lam2) ** 2 + 1j * w2 * lam2) / (1 + (w2 * lam2) ** 2) + 1j * w2 * es2
    assert G_raw.real < 0 < G_true2.real
    assert complex(sg.stress_controlled_correct(G_raw, Fd, Ir, w2, xi=Fd * 0.2)) == pytest.approx(G_true2, rel=1e-3)
    assert complex(sg.stress_controlled_raw(G_true2, Fd, Ir, w2, xi=Fd * 0.2)) == pytest.approx(G_raw, rel=1e-3)


def test_conversions():
    t = np.logspace(-5, 3, 1601)
    G = sg.relaxation_modulus(t, G_I, L_I)
    eta = sg.growth_viscosity(t, G_I, L_I)
    assert float(eta[-1]) == pytest.approx(float(np.sum(G_I * L_I)), rel=1e-6)
    w = np.logspace(-2, 3, 11)
    assert np.allclose(sg.moduli_from_relaxation(t, G, w), sg.maxwell_moduli(w, G_I, L_I), rtol=2e-4)
    mid = (t > 1e-3) & (t < 30)
    assert np.allclose(sg.relaxation_from_growth(t, eta)[mid], G[mid], rtol=1e-3)
    nf = sg.ninomiya_ferry(t[mid], lambda x: sg.maxwell_moduli(x, G_I, L_I))
    assert np.all(abs(nf / G[mid] - 1) < 0.08)
    # low frequency limits of the mode sums
    g = complex(sg.maxwell_moduli(1e-4, G_I, L_I))
    assert g.imag == pytest.approx(1e-4 * float(np.sum(G_I * L_I)), rel=1e-4)
    # ramp: time from the middle of the rise
    tr = 0.02
    ts = np.array([0.03, 0.1, 1.0])
    ramp = sg.ramp_relaxation(ts + tr, lambda s: sg.growth_viscosity(s, G_I, L_I), tr)
    assert np.allclose(ramp, sg.relaxation_modulus(ts + tr / 2, G_I, L_I), rtol=0.02)
    assert np.all(ramp < sg.relaxation_modulus(ts, G_I, L_I))


def test_filter_multiwave_mutation():
    t = np.linspace(0.0, 1.0, 2001)
    y = sg.low_pass(t, np.ones_like(t), 0.1, start=0.0)
    assert np.allclose(y, 1 - np.exp(-t / 0.1), atol=1e-12)
    w0 = 0.5
    tt = sg.sample_times(w0, 1, 512)
    strain = sg.multiwave(tt, w0, (1, 2, 4), (0.01, 0.02, 0.03))
    for m, a in zip((1, 2, 4), (0.01, 0.02, 0.03)):
        assert sg.amplitude_phase(tt, strain, m * w0)[0] == pytest.approx(a, abs=1e-12)
    assert float(sg.mutation_number(2 * math.pi, 100.0, 5.0)) == pytest.approx(0.05)
