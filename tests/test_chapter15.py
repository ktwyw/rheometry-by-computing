import math

import numpy as np
import pytest

from rheometrics import transducer as td

R, BETA, K, W0 = 12.5e-3, 0.1, 10.0, 250.0
I = K / W0**2


def test_coefficients():
    C = float(td.cone_damping(R, BETA, 1.0))
    assert C == pytest.approx(4.0906e-5, rel=1e-4)
    assert float(td.cone_stiffness(R, BETA, 1e5)) == pytest.approx(4.0906, rel=1e-4)
    assert td.natural_frequency(K, I) == pytest.approx(W0)
    assert float(td.damping_ratio(C, K, I)) == pytest.approx(C / (2 * math.sqrt(K * I)))
    eta_c = td.critical_viscosity(R, BETA, K, I)
    assert float(td.damping_ratio(float(td.cone_damping(R, BETA, eta_c)), K, I)) == pytest.approx(1.0)
    assert float(td.viscous_time(0.4, K)) == pytest.approx(0.04)


def test_free_response():
    t = np.linspace(0.0, 0.2, 401)
    for eta in (1.0, 300.0, td.critical_viscosity(R, BETA, K, I), 1e4):
        C = float(td.cone_damping(R, BETA, eta))
        th, _ = td.simulate(t, lambda s: 0.0, K, I, C, theta0=1.0, substeps=40)
        assert np.allclose(th, td.free_twist(t, 1.0, 0.0, C, K, I), atol=1e-9)
    # initial rate and continuity across critical damping
    C = float(td.cone_damping(R, BETA, 300.0))
    h = 1e-7
    assert (float(td.free_twist(h, 0.0, 2.0, C, K, I)) - 0.0) / h == pytest.approx(2.0, rel=1e-3)
    c_crit = 2 * math.sqrt(K * I)
    assert float(td.free_twist(0.01, 1.0, 0.0, c_crit * (1 + 1e-7), K, I)) == pytest.approx(float(td.free_twist(0.01, 1.0, 0.0, c_crit, K, I)), rel=1e-5)
    # decay time and settling time
    C1 = float(td.cone_damping(R, BETA, 1.0))
    assert 2 * I / C1 == pytest.approx(7.82, rel=1e-3)
    assert float(td.settling_time(C1, K, I)) == pytest.approx(math.log(100) * 2 * I / C1)
    C5 = float(td.cone_damping(R, BETA, 1e5))
    assert float(td.settling_time(C5, K, I)) == pytest.approx(math.log(100) * C5 / K, rel=1e-3)


def test_integration_order():
    C = float(td.cone_damping(R, BETA, 300.0))
    ends = np.array([0.0, 0.05])
    exact = float(td.free_twist(0.05, 1.0, 0.0, C, K, I))
    e1 = abs(td.simulate(ends, lambda s: 0.0, K, I, C, theta0=1.0, substeps=160)[0][-1] - exact)
    e2 = abs(td.simulate(ends, lambda s: 0.0, K, I, C, theta0=1.0, substeps=320)[0][-1] - exact)
    assert 3.6 < math.log2(e1 / e2) < 4.3


def test_maxwell_on_compliant_bar():
    G, lam, eta_fast = 1e5, 1.0, 1e3
    S = float(td.cone_stiffness(R, BETA, G))
    C, Cf = S * lam, float(td.cone_damping(R, BETA, eta_fast))
    kap = float(td.compliance_number(S, K))
    assert float(td.step_strain_fraction(kap)) == pytest.approx(0.7097, rel=1e-3)
    phi0, rise = 0.01, 5e-3
    t = np.concatenate((np.linspace(0.0, rise, 51), np.logspace(math.log10(rise * 1.02), math.log10(40.0), 800)))
    drive = lambda s: phi0 / rise if s < rise else 0.0
    theta, _ = td.simulate(t, drive, K, I, C, lam=lam, C_solvent=Cf, substeps=100)
    Ga = K * theta / (S * phi0) * G
    for tk in (0.1, 1.0, 3.0):
        assert float(np.interp(tk, t, Ga)) == pytest.approx(float(td.maxwell_relaxation_apparent(tk, G, lam, kap)), rel=0.01)
    # the time integral of the indicated torque is exact
    integral = float(np.sum(0.5 * (K * theta[1:] + K * theta[:-1]) * np.diff(t)))
    assert integral == pytest.approx((C + Cf) * phi0, rel=1e-3)
    # area under the closed apparent modulus is the viscosity
    tt = np.linspace(0.0, 60.0, 600001)
    y = td.maxwell_relaxation_apparent(tt, G, lam, kap)
    assert float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(tt))) == pytest.approx(G * lam, rel=1e-6)
    assert float(td.maxwell_growth_apparent(1e3, G * lam, lam, kap)) == pytest.approx(G * lam)
    # start-up: steady torque is exact, the growth follows the lengthened time
    t_up = np.linspace(0.0, 6.0, 301)
    th_up, _ = td.simulate(t_up, lambda s: 1.0, K, I, C, lam=lam, C_solvent=Cf, substeps=400)
    assert K * th_up[-1] / (C + Cf) == pytest.approx(1 - (C / (C + Cf)) * math.exp(-6.0 / (lam * (1 + kap))), rel=5e-3)


def test_newtonian_steady_twist():
    C = float(td.cone_damping(R, BETA, 1e4))
    t = np.linspace(0.0, 1.0, 201)
    th, M = td.simulate(t, lambda s: 2.0, K, I, C, substeps=100)
    assert K * th[-1] == pytest.approx(2.0 * C, rel=1e-6) and M[-1] == pytest.approx(2.0 * C, rel=1e-6)
