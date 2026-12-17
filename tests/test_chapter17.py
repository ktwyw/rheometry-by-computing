import math

import numpy as np
import pytest

from rheometrics import reference as ref
from rheometrics import rotor as ro

R, H, I = 30e-3, 0.5e-3, 2e-5
F = ro.disk_factor(R, H)


def test_factors_and_time():
    assert F == pytest.approx(math.pi * R**4 / (2 * H))
    assert ro.cone_factor(R, 0.02) == pytest.approx(2 * math.pi * R**3 / 0.06)
    assert float(ro.inertia_time(I, F * 5e-3)) == pytest.approx(2 * H * I / (math.pi * R**4 * 5e-3))
    assert float(ro.inertia_time(I, F * 5e-3)) == pytest.approx(1.572, rel=1e-3)


def test_newtonian_closed_forms():
    b = F * 5e-3
    ti = I / b
    t = np.linspace(0.0, 40.0, 401)
    slope, t_up = 1e-6, 20.0
    _, w = ro.simulate(t, lambda s: float(ro.loop_torque(s, slope, t_up)), I, b_solvent=b)
    assert np.allclose(w, ro.loop_velocity(t, slope, t_up, b, I), atol=1e-12 * 1e6)
    a, w2 = ro.simulate(t, lambda s: 1e-6, I, b_solvent=b)
    assert np.allclose(a, ro.step_angle(t, 1e-6, b, I), rtol=1e-8, atol=1e-14)
    assert np.allclose(w2, ro.step_velocity(t, 1e-6, b, I), rtol=1e-8, atol=1e-14)
    # early time: free rotor; late time: displaced by t_I
    assert float(ro.step_angle(1e-3 * ti, 1.0, b, I)) == pytest.approx((1e-3 * ti) ** 2 / (2 * I), rel=1e-3)
    assert float(ro.step_angle(50 * ti, 1.0, b, I)) == pytest.approx(49 * ti / b, rel=1e-9)
    # error of the apparent viscosity at the turn is about t_I / t_up
    ratio = slope * t_up / (b * float(ro.loop_velocity(t_up, slope, t_up, b, I)))
    assert ratio == pytest.approx(1 / (1 - ti / t_up), rel=1e-4)
    # the rotor still turns when the torque is back at zero
    assert float(ro.loop_velocity(2 * t_up, slope, t_up, b, I)) > 0
    assert float(ro.loop_torque(2 * t_up, slope, t_up)) == 0.0


def test_correction_recovers_sample_torque():
    b = F * 5e-3
    t = np.arange(0.0, 40.0001, 0.01)
    slope, t_up = 1e-6, 20.0
    theta, _ = ro.simulate(t, lambda s: float(ro.loop_torque(s, slope, t_up)), I, b_solvent=b, substeps=4)
    Ms = ro.corrected_torque(t, theta, ro.loop_torque(t, slope, t_up), I)
    w = np.gradient(theta, t)
    sel = (t > 1.0) & (t < 39.0) & (abs(t - 20.0) > 0.1)
    assert np.allclose(Ms[sel], b * w[sel], rtol=2e-3)
    y = ro.smooth(np.arange(10.0), 3)
    assert y[5] == pytest.approx(5.0) and y.size == 10


def test_ringing():
    G, eta = 50.0, 0.1
    k, b = F * G, F * eta
    w, a = ro.ringing_frequency(k, b, I)
    assert w == pytest.approx(math.sqrt(k / I - a * a))
    t = np.linspace(0.0, 1.5, 15001)
    th = ro.creep_kelvin_voigt(t, 1.0, k, b, I)
    num, _ = ro.simulate(t[::30], lambda s: 1.0, I, b_solvent=b, k=k, substeps=60)
    assert np.allclose(num, th[::30], atol=1e-8 / k * 1e3)
    wm, dm = ro.measure_ringing(t, th)
    assert wm == pytest.approx(w, rel=1e-4) and dm == pytest.approx(2 * math.pi * a / w, rel=1e-3)
    g1, g2 = ro.ringing_moduli(wm, dm, I, F)
    assert g1 == pytest.approx(G, rel=1e-3) and g2 == pytest.approx(eta * wm, rel=2e-3)
    # overdamped and critical branches approach the static angle without overshoot
    for bb in (2 * math.sqrt(k * I), 5 * math.sqrt(k * I)):
        th2 = ro.creep_kelvin_voigt(np.linspace(0, 5, 501), 1.0, k, bb, I)
        assert th2.max() <= 1 / k * (1 + 1e-9) and th2[-1] == pytest.approx(1 / k, rel=1e-6)
    with pytest.raises(ValueError):
        ro.measure_ringing(np.linspace(0, 1, 101), np.linspace(0, 1, 101))


def test_maxwell_roots():
    b, lam = F * 10.0, 1.0
    r = ro.maxwell_roots(I, b, lam)
    assert r[0].real == pytest.approx(-0.5) and abs(r[0].imag) == pytest.approx(math.sqrt(b / (I * lam) - 0.25))
    # no ringing below lam = t_I / 4
    ti = I / b
    assert np.all(np.isreal(ro.maxwell_roots(I, b, 0.2 * ti)))
    assert np.any(np.iscomplex(ro.maxwell_roots(I, b, 0.3 * ti)))


def test_liquid_inertia():
    eta, rho = 5e-3, 1000.0
    b = F * eta
    tq = np.linspace(0.0, 3 * I / b, 61)
    wq = ref.rotor_with_liquid_inertia(tq, lambda s: 1e-6, I, R, H, eta, rho, nodes=61)
    I_f = math.pi / 2 * rho * R**4 * H
    assert np.allclose(wq[3:], ro.step_velocity(tq[3:], 1e-6, b, I + I_f / 3), rtol=1e-3)
    assert float(np.max(abs(wq[3:] / ro.step_velocity(tq[3:], 1e-6, b, I) - 1))) > 5e-3
