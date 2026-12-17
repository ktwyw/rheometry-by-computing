import numpy as np
import pytest

from rheometrics import couette as co
from rheometrics import couette_limits as cl
from rheometrics import parallel_disks as pdk
from rheometrics import reference as ref

R = 12.5e-3


def test_power_law_torque_and_rim_stress():
    for n in (1.0, 0.5, 0.25):
        rate = np.geomspace(0.1, 100, 9)
        M = pdk.torque(rate, R, lambda g, n_val=n: 3.0 * g**n_val)
        assert np.allclose(M, 2 * np.pi * R**3 * 3.0 * rate**n / (3 + n), rtol=1e-11)
        assert np.allclose(pdk.rim_stress(M, R, pdk.log_slope(rate, M)), 3.0 * rate**n, rtol=1e-9)
        assert np.allclose(pdk.apparent_stress(M, R) / (3.0 * rate**n), 4 / (3 + n), rtol=1e-11)


def test_round_trip_ellis():
    stress = lambda g: co.ellis_stress(g, 10.0, 20.0, 3.0)
    assert np.allclose(co.ellis_rate(stress(np.array([0.1, 5.0, 200.0])), 10.0, 20.0, 3.0), [0.1, 5.0, 200.0], rtol=1e-10)
    rate = np.geomspace(0.05, 300.0, 49)
    M = pdk.torque(rate, R, stress)
    r, v = pdk.viscosity_from_data(rate, M, R, "derivative")
    assert np.max(np.abs(v / (stress(r) / r) - 1)[2:-2]) < 5e-4
    r, v = pdk.viscosity_from_data(rate, M, R, "single_point")
    assert np.max(np.abs(v / (stress(r) / r) - 1)) < 0.015


def test_slip():
    gaps = np.array([1e-3, 0.5e-3])
    eta_a = pdk.apparent_viscosity_with_slip(50.0, gaps, 20e-6)
    rate_a = 10.0 * 50.0 / eta_a
    rate, u_s = pdk.slip_from_two_gaps(rate_a[0], gaps[0], rate_a[1], gaps[1])
    assert rate == pytest.approx(10.0) and u_s == pytest.approx(200e-6)


def test_edges_and_heating():
    extra = [(ref.disk_edge_numerical(0.5, 0.04, n) ** 0.25 - 1) / 0.08 for n in (200, 400)]
    assert 2 * extra[1] - extra[0] == pytest.approx(pdk.DROWNED_EDGE_EXTRA_RADIUS, abs=0.01)
    assert float(pdk.torque_ratio_filling(0.99)) == pytest.approx(0.99**4)
    assert (1 - cl.heating_torque_ratio(0.01, "cone", 0.4)) / 0.01 == pytest.approx(1 / 20, rel=2e-3)
    assert (1 - cl.heating_torque_ratio(0.01, "disks", 1.0)) / 0.01 == pytest.approx(1 / 18, rel=2e-3)
