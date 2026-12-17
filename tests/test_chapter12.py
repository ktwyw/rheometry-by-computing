import math

import numpy as np
import pytest

from rheometrics import extension as ex


def test_working_equations():
    assert float(ex.length(4.0, 0.01, 1.0)) == pytest.approx(0.546, abs=1e-3)
    assert float(ex.hencky_strain(0.02, 0.01)) == pytest.approx(math.log(2))
    assert ex.rate_rotating_clamps(1.0, 0.01, 0.1) == pytest.approx(0.2)
    assert ex.rate_rotating_clamps(1.0, 0.01, 0.1, clamps=1, slip=0.1) == pytest.approx(0.09)
    assert float(ex.tensile_stress(2.0, 1e-4, 1.0)) == pytest.approx(2e4 * math.e)
    R, L = 1e-3, 1e-2
    assert float(ex.surface_tension_stress(0.03, R, L)) == pytest.approx(30.0 * 0.8)
    assert float(ex.surface_tension_stress(0.03, R)) == pytest.approx(30.0)
    assert float(ex.weight_stress(100.0, 0.1, g=10.0)) == pytest.approx(100.0)


def test_maxwell():
    G, lam, rate = 2.0, 3.0, 0.1
    assert float(ex.maxwell_viscosity_growth(1e4, rate, G, lam)) == pytest.approx(float(ex.maxwell_viscosity_steady(rate, G, lam)))
    assert float(ex.maxwell_viscosity_steady(1e-9, G, lam)) == pytest.approx(3 * G * lam, rel=1e-6)
    zz, _rr = ex.maxwell_stress_growth(np.array([0.5]), 1.0, 1.0, 0.5)     # 2 lam rate = 1
    assert zz[0] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ex.maxwell_viscosity_steady(1.0, G, lam)
    t = np.array([1e-6])
    assert float(ex.maxwell_viscosity_growth(t, 1.0, G, lam)[0]) == pytest.approx(3 * G * t[0], rel=1e-4)


def test_newtonian_slices():
    n = 100
    a0, l0 = np.ones(n), np.full(n, 1.0 / n)
    a0[50] = 0.98
    for strain in (1.0, 3.0):
        areas, _Q = ex.newtonian_slices(math.exp(strain), a0, l0)
        assert np.sum(a0 * l0 / areas) == pytest.approx(math.exp(strain))
        assert areas[0] - areas[50] == pytest.approx(0.02)
    run = ex.simulate_slices(np.array([0.0, 1.0, 2.0, 3.0]), 1.0, a0, l0, substeps=30)
    exact = np.array([ex.newtonian_slices(math.exp(s), a0, l0)[0] for s in (0.0, 1.0, 2.0, 3.0)])
    assert np.allclose(run["area"], exact, rtol=1e-6)
    assert float(ex.defect_strain_limit(0.01)) == pytest.approx(math.log(100))


def test_maxwell_slices():
    t = np.linspace(0.0, 3.0, 31)
    run = ex.simulate_slices(t, 1.0, np.ones(3), np.ones(3) / 3, model="maxwell", lam=1.0)
    zz, rr = ex.maxwell_stress_growth(t, 1.0, 1.0, 1.0)
    assert np.allclose(run["force"][1:], (np.exp(-t) * (zz - rr))[1:], rtol=1e-8)
    n = 50
    a0, l0 = np.ones(n), np.full(n, 1.0 / n)
    a0[25] = 0.99
    strain = np.linspace(0.0, 6.0, 61)
    hard = ex.simulate_slices(strain, 1.0, a0, l0, model="maxwell", lam=1.0, substeps=40)
    soft = ex.simulate_slices(strain / 0.1, 0.1, a0, l0, model="maxwell", lam=1.0, substeps=40)
    assert hard["area"][-1, 25] / hard["area"][-1, 0] > 0.96
    assert soft["area"][-1, 25] / soft["area"][-1, 0] < 0.1
    assert np.allclose(np.sum(a0 * l0 / hard["area"], axis=1), np.exp(strain), rtol=1e-10)
