import math

import numpy as np
import pytest

from rheometrics import normalforce as nf
from rheometrics import reference as ref
from rheometrics import squeeze as sq

R, BETA, ETA = 12.5e-3, 0.1, 5.0e4


def test_squeeze_resistance():
    D = float(nf.squeeze_resistance_cone(R, BETA, ETA))
    assert D == pytest.approx(6 * math.pi * ETA * R / BETA**3)
    assert nf.squeeze_resistance(lambda r: BETA * r, R, ETA, r_min=1e-9) == pytest.approx(D, rel=1e-6)
    h = 0.5e-3
    Dd = float(nf.squeeze_resistance_disks(R, h, ETA))
    assert nf.squeeze_resistance(lambda r: h + 0 * r, R, ETA) == pytest.approx(Dd, rel=1e-10)
    assert float(sq.stefan_force(ETA, R, h, 1.0)) == pytest.approx(Dd)
    # disks with the rim gap of the cone have a quarter of its resistance
    assert float(nf.squeeze_resistance_disks(R, BETA * R, ETA)) / D == pytest.approx(0.25)
    # response times of the 24 mm cones with 1e8 N/m
    lam = [float(nf.response_time(nf.squeeze_resistance_cone(0.012, b, ETA), 1e8)) for b in (0.035, 0.07, 0.105)]
    assert lam == pytest.approx([2.638, 0.3297, 0.0977], rel=1e-3)
    assert float(nf.thrust(1e3, R)) == pytest.approx(0.2454, rel=1e-3)


def test_first_order_response():
    lam = 2.0
    t = np.linspace(0.0, 10.0, 201)
    step = nf.indicated_force(t, np.ones_like(t), lam)
    assert np.allclose(step, 1 - np.exp(-t / lam), atol=1e-12)
    ramp = nf.indicated_force(t, t, lam)                      # exact for a linear thrust
    assert np.allclose(ramp, t - lam * (1 - np.exp(-t / lam)), atol=1e-12)
    tt = np.linspace(0.0, 10.0, 4001)
    F = np.sin(tt) ** 2
    Fi = nf.indicated_force(tt, F, lam)
    back = nf.restored_force(tt, Fi, lam)
    assert np.allclose(back[5:-5], F[5:-5], atol=1e-4)
    D, K = 4.0, 2.0
    num = K * nf.simulate_gap(t, lambda s: 1.0, K, lambda d: D)
    assert np.allclose(num, 1 - np.exp(-t / (D / K)), atol=1e-8)
    e1 = abs(K * nf.simulate_gap(np.array([0.0, 5.0]), lambda s: 1.0, K, lambda d: D, substeps=8)[-1] - (1 - math.exp(-2.5)))
    e2 = abs(K * nf.simulate_gap(np.array([0.0, 5.0]), lambda s: 1.0, K, lambda d: D, substeps=16)[-1] - (1 - math.exp(-2.5)))
    assert 3.6 < math.log2(e1 / e2) < 4.4


def test_disturbances():
    D = float(nf.squeeze_resistance_cone(R, BETA, ETA))
    K = 1e7
    lam = D / K
    assert nf.thermal_displacement_cone(R, BETA, 7e-4) == pytest.approx(2.917e-7, rel=1e-3)
    assert float(nf.harmonic_gain(1e-6, lam)) == pytest.approx(1e-6 * lam, rel=1e-6)
    assert float(nf.harmonic_gain(1e6, lam)) == pytest.approx(1.0, rel=1e-6)
    w = 2 * math.pi / 10.0
    tt = np.linspace(0.0, 400.0, 4001)
    d = nf.simulate_gap(tt, lambda s: 0.0, K, lambda dd: D, source_rate=lambda s: 1e-7 * w * math.cos(w * s))
    assert float(np.max(abs(d[2000:]))) == pytest.approx(1e-7 * float(nf.harmonic_gain(w, lam)), rel=1e-3)


def test_large_opening_is_faster():
    beta, K = 0.02, 1e6
    D0 = float(nf.squeeze_resistance_cone(R, beta, ETA))
    res = lambda d: nf.squeeze_resistance(lambda r: beta * r + max(d, 1e-12), R, ETA, points=120)
    assert res(0.1 * beta * R) / D0 == pytest.approx(0.504, abs=0.005)
    tau = np.linspace(0.0, 2.0, 41)
    F = K * 0.1 * beta * R
    y = nf.simulate_gap(tau * D0 / K, lambda s: F, K, res, substeps=4) / (0.1 * beta * R)
    assert float(np.interp(0.632, y, tau)) == pytest.approx(0.73, abs=0.02)


def test_gap_offset():
    xg, wg = np.polynomial.legendre.leggauss(200)
    x = 0.5 * (xg + 1)
    for eps in (0.004, 0.04, 0.2):
        assert float(nf.gap_offset_factor(eps)) == pytest.approx(float(np.sum(0.5 * wg * 3 * x**3 / (x + eps))), rel=1e-12)
        assert nf.gap_offset_factor_power_law(eps, 1.0) == pytest.approx(float(nf.gap_offset_factor(eps)), rel=1e-10)
    assert float(nf.gap_offset_factor(0.0)) == 1.0
    assert float(nf.gap_offset_factor(1e-3)) == pytest.approx(1 - 1.5e-3, abs=5e-6)
    assert nf.gap_offset_factor_power_law(0.04, 0.5) > float(nf.gap_offset_factor(0.04))


def test_tilt():
    k = nf.TILT_EXPONENT
    assert k * (k + 3) == pytest.approx(1.0)
    assert float(nf.tilt_torque_factor(0.1)) == pytest.approx(1 + 0.3625e-2, abs=2e-6)
    assert float(nf.tilt_torque_factor(0.1, "moving")) == pytest.approx(1 + 0.6375e-2, abs=2e-6)
    assert float(nf.tilt_local_factor(0.6)) == pytest.approx(1.25)
    with pytest.raises(ValueError):
        nf.tilt_torque_factor(0.1, "other")
    r, phi, p = ref.tilt_pressure_numerical(n_r=100, n_phi=24)
    j = int(np.argmin(abs(phi - math.pi / 2)))
    sel = (r > 0.05) & (r < 0.9)
    assert np.allclose(p[sel, j], 6 * (1 - r[sel] ** k), rtol=0.01)
    assert float(np.max(abs(p[:, 0]))) < 1e-10
    assert float(nf.tilt_pressure_amplitude(0.0, R, 1.0, 1.0, 0.02, 0.05)) == pytest.approx(6 * 0.05 / 0.02**2)
    stat, mov = ref.tilt_torques_numerical(0.1, n_r=100, n_phi=24)
    assert stat == pytest.approx(float(nf.tilt_torque_factor(0.1)), abs=2e-4)
    assert mov == pytest.approx(float(nf.tilt_torque_factor(0.1, "moving")), abs=2e-4)
