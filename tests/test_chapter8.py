import math

import numpy as np
import pytest

from rheometrics import reference as ref
from rheometrics import slit


def n1_law(tau):
    return 4.0e4 * (tau / 3.0e4) ** 1.6


def test_working_equations():
    assert float(slit.wall_stress(2.0e8, 1e-3)) == pytest.approx(1.0e5)
    assert float(slit.wall_stress_perimeter(2.0e8, 1e-3, 1e-2)) == pytest.approx(1.0e5 / 1.1)
    assert float(slit.apparent_rate(1e-8 / 6, 1e-2, 1e-3)) == pytest.approx(1.0)
    assert float(slit.power_law_factor(0.5)) == pytest.approx(4.0 / 3.0)
    n = np.array([0.2, 0.5, 0.9])
    assert np.allclose(slit.single_point_error(n, slit.crossover_fraction(n)), 0.0, atol=1e-12)
    tau = np.geomspace(1e3, 2e5, 49)
    ellis = (1000.0, 3.0e4, 3.0)
    rate = lambda t: t / ellis[0] * (1 + (t / ellis[1]) ** (ellis[2] - 1))
    rate_a = slit.ellis_apparent_rate(tau, *ellis)
    assert np.allclose(slit.apparent_rate_of_stress(tau, rate), rate_a, rtol=1e-12)
    assert np.allclose(slit.ellis_wall_stress(rate_a, *ellis), tau, rtol=1e-10)
    r, _v = slit.viscosity_from_data(tau, rate_a)
    assert np.max(np.abs(r / rate(tau) - 1)[1:-1]) < 1e-3


def test_side_walls_newtonian():
    assert slit.newtonian_flow_factor(1.0) == pytest.approx(0.42173, abs=1e-5)
    assert slit.newtonian_flow_factor(10.0) == pytest.approx(1 - 0.6302 / 10, abs=1e-5)
    prof = slit.newtonian_wall_stress_profile([0.0, 5.0], 10.0)
    assert prof[0] == pytest.approx(1.0, abs=1e-6) and prof[1] == pytest.approx(0.0, abs=2e-3)
    assert float(slit.flow_factor(10.0, 0.5)) == pytest.approx(1 - 0.0996)
    with pytest.raises(ValueError):
        slit.lost_width(0.2)


def test_duct_solver():
    exact = slit.newtonian_flow_factor(4.0)
    e8 = ref.duct_power_law_numerical(4, 1.0, 8)["factor"] - exact
    e16 = ref.duct_power_law_numerical(4, 1.0, 16)["factor"] - exact
    assert e8 / e16 == pytest.approx(4.0, rel=0.03)
    c = [ref.duct_power_law_numerical(8, 0.5, k)["lost_width"] for k in (8, 16)]
    assert c[1] + (c[1] - c[0]) / 3 == pytest.approx(float(slit.lost_width(0.5)), abs=5e-3)


def test_profile_and_normal_stresses():
    b, G0, pex = 2e-8, 4e7, 8e3
    ell = np.array([0.02, 0.04, 0.06, 0.08])
    p = slit.pressure_profile(ell, G0, b, pex)
    assert np.allclose(np.gradient(p, ell, edge_order=2)[1:-1], G0 * np.exp(b * p[1:-1]), rtol=2e-3)
    c0, c1, b_est = slit.profile_fit(ell, p, 3)
    assert c0 == pytest.approx(pex, rel=0.01) and c1 == pytest.approx(G0 * math.exp(b * pex), rel=1e-3) and b_est == pytest.approx(b, rel=0.01)
    assert slit.profile_fit(ell, p, 1)[0] < 0
    tau = np.geomspace(1e4, 1e5, 9)
    assert np.allclose(slit.exit_pressure_from_n1(tau, n1_law), n1_law(tau) / 2.6)
    assert np.allclose(slit.n1_from_exit_pressure(tau, n1_law(tau) / 2.6), n1_law(tau))
    ph = slit.hole_pressure_from_n1(tau, n1_law)
    assert np.allclose(ph, n1_law(tau) / 3.2, rtol=1e-6)
    assert np.allclose(slit.normal_stress_from_hole_pressure(tau, ph), n1_law(tau), rtol=1e-6)
    assert np.allclose(slit.hole_pressure_from_n1(tau, lambda t: 1e-5 * t**2), 1e-5 * tau**2 / 4)


def test_slit_heating():
    g0 = ref.slit_heating_numerical(1e-9, 200)[0]
    assert (1 - ref.slit_heating_numerical(0.01, 200)[0] / g0) / 0.01 == pytest.approx(1 / 21, rel=2e-3)
    assert ref.slit_heating_numerical(10.0, 200)[0] == pytest.approx(0.6853, abs=5e-4)
    assert float(slit.heating_stress_ratio_first_order(2.1)) == pytest.approx(0.9)
