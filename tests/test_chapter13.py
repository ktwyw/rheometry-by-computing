import math

import numpy as np
import pytest

from rheometrics import biaxial as bx
from rheometrics import extension as ex
from rheometrics import squeeze as sq

ETA, ETA_L, R, L0, D0 = 1.0e5, 1.0, 25e-3, 10e-3, 0.1e-3


def test_working_equations():
    assert float(bx.biaxial_strain(L0 * math.exp(-2.0), L0)) == pytest.approx(1.0)
    assert float(bx.biaxial_rate(2.0, -0.4)) == pytest.approx(0.1)
    assert float(bx.sample_radius(L0 / 4, L0, 1.0)) == pytest.approx(2.0)
    assert float(bx.stress(math.pi, 1.0)) == pytest.approx(1.0)
    f = 6.0e3 * math.pi * R**2
    L = bx.thickness_constant_force(100.0, L0, f, ETA, radius=R)
    assert float(bx.biaxial_strain(L, L0)) == pytest.approx(1.0)
    V = math.pi * 1e-4 * L0
    L = bx.thickness_constant_force(8.0, L0, f, ETA, volume=V)
    assert L0 / float(L) == pytest.approx(1.0 + 8.0 * f * L0 / (3 * ETA * V))
    with pytest.raises(ValueError):
        bx.thickness_constant_force(1.0, L0, f, ETA)


def test_maxwell():
    G, lam = 2.0, 3.0
    for wi in (0.05, 0.125, 0.3, 0.45):
        rate = wi / lam
        steady = float(bx.maxwell_viscosity_steady(rate, G, lam))
        assert float(bx.maxwell_viscosity_growth(1e4, rate, G, lam)) == pytest.approx(steady)
        assert steady == pytest.approx(2 * float(ex.maxwell_viscosity_steady(-2 * rate, G, lam)))
    assert float(bx.maxwell_viscosity_steady(0.125 / lam, G, lam)) == pytest.approx(6 * G * lam * 8 / 9)
    rr, _ = bx.maxwell_stress_growth(np.array([1.5]), 0.5 / lam, G, lam)          # 2 lam rate = 1
    assert rr[0] == pytest.approx(2 * G * 0.5 / lam * 1.5)
    with pytest.raises(ValueError):
        bx.maxwell_viscosity_steady(1.0, G, lam)


def test_film_estimates():
    lam0 = float(bx.shear_number(L0, D0, ETA, ETA_L, R))
    assert lam0 == pytest.approx(6.25e-3)
    assert float(bx.force_factor(L0, D0, ETA, ETA_L, R)) == pytest.approx(1 + lam0 / 12)
    assert float(bx.strain_limit(lam0, 0.10)) == pytest.approx(1.75, abs=0.01)
    assert float(bx.strain_limit(100.0, 0.10)) == 0.0
    assert float(bx.film_thickness(1.0, D0)) == pytest.approx(D0 / math.e)


def test_three_layers_limits():
    for H in (10e-3, 1e-3):
        g = 1.0 / bx.two_layer_force_coefficient(R, H, 1e-12, ETA, ETA)
        closing = 4 * g * bx.two_layer_mobilities(H, 1e-12, ETA, ETA)[0]
        assert 1.0 / float(sq.stefan_force(ETA, R, H, closing)) == pytest.approx(1 + 4 * H**2 / (3 * R**2), rel=1e-6)
    assert float(bx.two_layer_force_factor(R, L0, D0, ETA, 1e-6)) == pytest.approx(1.0, abs=1e-8)
    # lubrication theory alone returns the law of Stefan
    t = np.linspace(0.0, 50.0, 6)
    f = 10.0
    L, d = bx.two_layer_squeeze(t, f, R, 2e-3, 1e-4, 100.0, 100.0, edge=False)
    assert np.allclose(L + 2 * d, sq.stefan_thickness(t, 2.2e-3, f, R, 100.0), rtol=1e-8)
    z = np.linspace(0.0, L0 / 2, 2001)
    profile = bx.two_layer_profile(z, L0, D0, ETA, ETA_L)
    assert float(np.sum(0.5 * (profile[1:] + profile[:-1]) * np.diff(z))) / (L0 / 2) == pytest.approx(1.0, rel=1e-6)


def test_three_layers_against_estimates():
    Ls = 2e-3
    for ratio, tol in ((0.001, 0.007), (0.01, 0.016), (0.1, 0.11)):
        d = ratio * Ls
        eta_l = 1.0 * ETA * d * Ls / R**2                       # shear number of 1
        excess = float(bx.two_layer_force_factor(R, Ls, d, ETA, eta_l)) - 1
        assert excess == pytest.approx(1 / 12, rel=tol)
    f = 6.0e3 * math.pi * R**2
    t = np.linspace(0.0, 200.0, 201)
    L, d = bx.two_layer_squeeze(t, f, R, L0, D0, ETA, ETA_L)
    strain = bx.biaxial_strain(L, L0)
    k = int(np.argmin(abs(strain - 1.0)))
    assert d[k] / (D0 * math.exp(-strain[k])) == pytest.approx(1.0, abs=0.01)
    ff = bx.two_layer_force_factor(R, L, d, ETA, ETA_L)
    assert float(np.interp(1.10, ff, strain)) == pytest.approx(float(bx.strain_limit(6.25e-3, 0.10)), abs=0.05)
    assert float(bx.shear_share(L0, D0, ETA, ETA_L)) < 1e-3
    assert strain[100] == pytest.approx(1.0, abs=0.01)           # free sliding: rate 0.01 1/s


def test_time_integration_order():
    f = 6.0e3 * math.pi * R**2
    tt = np.array([0.0, 300.0])
    ref = bx.two_layer_squeeze(tt, f, R, L0, D0, ETA, ETA_L, substeps=2048)[0][-1]
    e1 = abs(bx.two_layer_squeeze(tt, f, R, L0, D0, ETA, ETA_L, substeps=16)[0][-1] / ref - 1)
    e2 = abs(bx.two_layer_squeeze(tt, f, R, L0, D0, ETA, ETA_L, substeps=32)[0][-1] / ref - 1)
    assert 3.7 < math.log2(e1 / e2) < 4.3
