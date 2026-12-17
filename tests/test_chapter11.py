import math

import numpy as np
import pytest

from rheometrics import capillary as cap
from rheometrics import free_surface as fs

RHO, R, TILT, GAMMA = 1000.0, 0.015, math.radians(10.0), 0.06


def n2_law(tau):
    return -0.1 * tau**1.6


def test_trough_without_tension():
    tau_w = fs.trough_wall_stress(RHO, R, TILT)
    assert tau_w == pytest.approx(0.5 * RHO * fs.G * R * math.sin(TILT))
    x = np.linspace(0.0, R, 401)
    k = 0.02
    a = RHO * fs.G * math.cos(TILT)
    h = fs.trough_bulge(x, R, tau_w, lambda t: -k * t**2, RHO, TILT)
    assert np.allclose(h, 1.5 * k * tau_w**2 / a * (1 / 3 - (x / R) ** 2), atol=1e-12)
    rec = fs.n2_from_bulge(x, fs.trough_bulge(x, R, tau_w, n2_law, RHO, TILT), RHO, TILT)
    assert np.allclose(rec[40:], n2_law(tau_w * x[40:] / R), rtol=2e-3)
    assert np.allclose(fs.n2_from_bulge(x, h + 1e-4, RHO, TILT), fs.n2_from_bulge(x, h, RHO, TILT))


def test_trough_with_tension():
    tau_w = fs.trough_wall_stress(RHO, R, TILT)
    a = RHO * fs.G * math.cos(TILT)
    b = 3.0e4
    law = lambda t: -(b / 1.5) * (t / tau_w * R) ** 2
    x, h = fs.trough_bulge_surface_tension(R, tau_w, law, RHO, TILT, GAMMA, 200)
    exact = fs.trough_bulge_quadratic_exact(x, R, b, a, GAMMA)
    assert np.max(np.abs(h - exact)) < 1e-4 * np.abs(exact).max()
    assert h[-1] == pytest.approx(0.0, abs=1e-12)
    x, h = fs.trough_bulge_surface_tension(R, tau_w, n2_law, RHO, TILT, GAMMA, 200)
    rec = fs.n2_from_bulge(x, h, RHO, TILT, GAMMA)
    assert np.allclose(rec[40:180], n2_law(tau_w * x[40:180] / R), rtol=1e-3)
    assert abs(fs.n2_from_bulge(x, h, RHO, TILT, 0.0)[160]) < 0.7 * abs(n2_law(tau_w * x[160] / R))


def test_jet_and_swell():
    assert float(fs.jet_contraction(1.0)) == pytest.approx(math.sqrt(3) / 2)
    assert np.allclose(fs.tanner_swell(np.array([0.75, 1.55, 1.9])), [1.172, 1.271, 1.318], atol=1e-3)
    assert float(fs.n1_from_swell(fs.tanner_swell(1.5), 2.0)) == pytest.approx(6.0)
    with pytest.raises(ValueError):
        fs.n1_from_swell(1.1, 1.0)
    B = float(fs.tanner_swell(1.0))
    d = 1e-6
    num = (math.log(float(fs.n1_from_swell(B * (1 + d), 1.0))) - math.log(float(fs.n1_from_swell(B, 1.0)))) / d
    assert float(fs.swell_sensitivity(B)) == pytest.approx(num, rel=1e-4)


def test_melt_index():
    assert fs.melt_index_pressure(2.16) == pytest.approx(2.957e5, rel=1e-3)
    rate = lambda t: cap.ellis_apparent_rate(t, 1000.0, 3.0e4, 3.0)
    Q, tau = fs.melt_index_flow_rate(2.16, rate)
    assert tau == pytest.approx(fs.melt_index_pressure(2.16) * fs.MI_DIE_RADIUS / (2 * fs.MI_DIE_LENGTH))
    assert float(fs.melt_index(Q, 760.0)) == pytest.approx(10.18, abs=0.01)
    _Q2, tau2 = fs.melt_index_flow_rate(2.16, rate, lambda t: 2.0 + 6.0 * t / 1e5)
    assert tau2 < tau and 2 * tau2 * (fs.MI_DIE_LENGTH / fs.MI_DIE_RADIUS + 2 + 6 * tau2 / 1e5) == pytest.approx(fs.melt_index_pressure(2.16))
