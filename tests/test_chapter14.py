import math

import numpy as np
import pytest

from rheometrics import extension as ex
from rheometrics import indexers as ix


def test_fibre_working_equations():
    Q, R0, RL, L = 1e-8, 1e-3, 2e-4, 0.05
    x = np.linspace(0.0, L, 2001)
    R = ix.fibre_radius_constant_rate(x, R0, RL, L)
    assert R[0] == pytest.approx(R0) and R[-1] == pytest.approx(RL)
    rate = ix.fibre_rate(x, R, Q)
    assert rate[1000] == pytest.approx(ix.fibre_apparent_rate(Q, RL, L, R0), rel=1e-4)
    assert ix.fibre_apparent_rate(Q, RL, L) == pytest.approx(Q / (math.pi * RL**2 * L))
    assert float(ix.fibre_strain(R0, RL)) == pytest.approx(math.log(25.0))
    assert float(ix.fibre_apparent_viscosity(2.0, 0.5, 4.0)) == pytest.approx(0.25)


def test_newtonian_fibre():
    eta, R0, L, v0, D = 100.0, 0.5e-3, 0.03, 0.02, 20.0
    Q = math.pi * R0**2 * v0
    x = np.linspace(0.0, L, 301)
    f = ix.newtonian_fibre_force(eta, Q, D, L)
    v, F = ix.spin_newtonian(x, f, eta, Q, v0)
    assert np.allclose(v, ix.newtonian_fibre_velocity(x, v0, D, L), rtol=1e-10)
    assert np.allclose(F, f)
    assert float(ix.fibre_apparent_viscosity(f, L, Q)) == pytest.approx(3 * eta * math.log(D))
    kw = {"rho": 1200.0, "g": 9.81, "gamma": 0.06}
    f2 = ix.newtonian_draw_force(D, x, eta, Q, v0, **kw)
    v2, F2 = ix.spin_newtonian(x, f2, eta, Q, v0, **kw)
    assert v2[-1] / v0 == pytest.approx(D, rel=1e-8)
    R = np.sqrt(Q / (math.pi * v2))
    sigma = ix.fibre_stress(x, R, Q, f2, **kw)
    rate_model = (F2 - 0.06 * math.pi * R) / (3 * eta * math.pi * R**2)
    assert np.allclose(sigma, 3 * eta * rate_model, rtol=1e-4)
    assert f2 > f                                                 # weight and surface tension add to the nozzle force
    assert ix.spin_newtonian(x, 1e-9, eta, Q, v0, **kw) is None   # cannot carry the fibre
    assert np.isinf(ix.spin_newtonian(x, 10.0, eta, Q, v0, **kw)[0][-1])


def test_maxwell_fibre():
    G, lam, R0, L = 1e4, 10.0, 1e-3, 0.1
    x = np.linspace(0.0, L, 401)
    De = 0.05
    v0 = De * L / lam
    Q = math.pi * R0**2 * v0
    fN = ix.newtonian_fibre_force(G * lam, Q, 20.0, L)
    f = ix.draw_force(20.0, lambda force: ix.spin_maxwell(x, force, G, lam, Q, v0)[0][-1] / v0, 1e-3 * fN, 1e4 * fN)
    v, txx, trr = ix.spin_maxwell(x, f, G, lam, Q, v0)
    assert v[-1] / v0 == pytest.approx(20.0, rel=1e-8)
    assert np.allclose((txx - trr) * Q / (f * v), 1.0, atol=1e-8)
    assert f / fN == pytest.approx(11.98, rel=0.01)
    big = ix.spin_maxwell(x, 1e4 * fN, G, lam, Q, v0)[0][-1] / v0
    assert big < float(ix.maxwell_draw_limit(De)) and big == pytest.approx(21.0, rel=1e-3)
    assert ix.draw_force(30.0, lambda force: ix.spin_maxwell(x, force, G, lam, Q, v0)[0][-1] / v0, 1e-3 * fN, 1e4 * fN) is None
    v0s = 1e-3 * L / lam
    Qs = math.pi * R0**2 * v0s
    fNs = ix.newtonian_fibre_force(G * lam, Qs, 5.0, L)
    fs = ix.draw_force(5.0, lambda force: ix.spin_maxwell(x, force, G, lam, Qs, v0s, substeps=16)[0][-1] / v0s, 0.1 * fNs, 10 * fNs)
    assert fs / fNs == pytest.approx(1.0, abs=1e-3)


def test_funnel_and_cogswell():
    Q, R0 = 1e-8, 0.5e-3
    ga = 4 * Q / (math.pi * R0**3)
    assert ix.funnel_pressure_drop(Q, R0, 1.0, 1.0, 3.0, 1.0, profile=False) / ga == pytest.approx(math.sqrt(8 / 3))
    assert ix.funnel_pressure_drop(Q, R0, 1.0, 1.0, 3.0, 1.0) / ga == pytest.approx(4 * math.sqrt(2) / 3, rel=1e-8)
    assert ix.funnel_integral(1.0, 1.0) == pytest.approx(2 / 3)
    K, n, l, t = 1e4, 0.5, 6e4, 1.3
    closed = ix.funnel_pressure_drop(Q, R0, K, n, l, t, 0.1)
    assert ix.funnel_pressure_drop_numerical(Q, R0, K, n, l, t, 0.1) == pytest.approx(closed, rel=1e-10)
    # any other slope costs more
    a, b = ix.funnel_coefficients(Q, K, n, l, t)
    s = float(ix.funnel_slope(R0, Q, K, n, l, t))
    cost = lambda q: a * R0 ** (-3 * n - 1) / q + b * q**t * R0 ** (-3 * t - 1)
    assert cost(s) < cost(1.1 * s) and cost(s) < cost(0.9 * s)
    # Cogswell's formulas invert the mean-velocity funnel with t = 1
    tau_w = K * ((3 * n + 1) / (4 * n) * ga) ** n
    eta_E = 5e4
    dp = ix.funnel_pressure_drop(Q, R0, K, n, eta_E, 1.0, profile=False)
    assert dp == pytest.approx(4 / (3 * (n + 1)) * math.sqrt(2 * tau_w * eta_E * ga))
    stress, _rate, visc = ix.cogswell(dp, tau_w, ga, n)
    assert float(visc) == pytest.approx(eta_E) and float(stress) == pytest.approx(0.375 * (n + 1) * dp)
    # planar form: dp = 2 sqrt(tau_w eta_p gamma_a / 3) / (n + 1)
    eta_p = 7e4
    dp_planar = 2 * math.sqrt(tau_w * eta_p * ga / 3) / (n + 1)
    assert float(ix.cogswell(dp_planar, tau_w, ga, n, planar=True)[2]) == pytest.approx(eta_p)
    # inversion of synthetic data
    rates = np.logspace(0.5, 3, 6)
    dps = np.array([ix.funnel_pressure_drop(g * math.pi * R0**3 / 4, R0, K, n, l, t) for g in rates])
    l_fit, t_fit = ix.funnel_invert(rates, dps, K, n, R0)
    assert t_fit == pytest.approx(t, rel=1e-8) and l_fit == pytest.approx(l, rel=1e-6)
    assert ix.sink_rate(Q, R0, math.radians(15.0)) == pytest.approx(ga / 7.86, rel=2e-3)


def test_orifice_exact():
    assert ix.sampson_pressure_drop(2.0, 3.0, 0.5) == pytest.approx(3 * 2.0 * 3.0 / 0.125)
    assert ix.sampson_dissipation(160) == pytest.approx(1.5, rel=1e-7)
    assert ix.sampson_residual(0.7, 0.4, 1e-3) < 1e-4
    # flow rate through the orifice plane: speed 3 zeta / (2 pi) with zeta = sqrt(1 - r^2)
    r = np.linspace(0.0, 1.0 - 1e-9, 20001)
    speed = ix.sampson_speed(0.0, np.sqrt(1 - r**2))
    y = speed * 2 * math.pi * r
    assert float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(r))) == pytest.approx(1.0, rel=1e-5)
    # the funnel estimates lie above the exact entrance loss
    assert math.sqrt(8 / 3) > 3 * math.pi / 8


def test_nozzles_and_bubble():
    assert float(ix.nozzle_rate(1e-7, 1e-3, 1e-3)) == pytest.approx(2e-7 / (math.pi * 1e-9))
    assert float(ix.nozzle_stress(1e-4, 0.1, 1e-3)) == pytest.approx(1e-3 / (math.pi * 1e-6))
    assert float(ix.stagnation_strain_fraction(3.0)) == pytest.approx(math.exp(-3.0))
    # averaged Maxwell viscosity in a stagnation flow
    G, lam, Wi = 1.0, 1.0, 0.3
    strain = np.linspace(0.0, 60.0, 600001)
    y = ex.maxwell_viscosity_growth(strain / Wi, Wi, G, lam) * np.exp(-strain)
    mean = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(strain)))
    assert mean / 3 == pytest.approx((1 + Wi) / ((1 - Wi) * (1 + 2 * Wi)), rel=1e-6)
    t = np.linspace(0.0, 1.0, 1001)
    R = ix.bubble_radius_newtonian(t, 2e-3, 1000.0, 100.0, 0.03)
    dR = np.gradient(R, t)
    app = ix.bubble_apparent_viscosity(R[5:-5], dR[5:-5], 1000.0, 0.03)
    assert np.allclose(app, 300.0, rtol=1e-4)
    assert float(ix.bubble_radius_newtonian(0.8, 1.0, 1000.0, 100.0)) == pytest.approx(math.exp(-2.0))
