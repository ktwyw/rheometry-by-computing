import numpy as np
import pytest

from rheometrics import capillary as cap
from rheometrics import reference as ref

ELLIS = (1000.0, 3.0e4, 3.0)


def ellis_rate(tau):
    return tau / ELLIS[0] * (1.0 + (tau / ELLIS[1]) ** (ELLIS[2] - 1.0))


def test_working_equations():
    assert float(cap.wall_stress(1.0e6, 0.5e-3, 10e-3)) == pytest.approx(2.5e4)
    assert float(cap.wall_stress(1.0e6, 0.5e-3, 10e-3, end_correction=5.0)) == pytest.approx(2.0e4)
    assert float(cap.apparent_rate(np.pi * 1e-9 / 4, 1e-3)) == pytest.approx(1.0)
    assert float(cap.power_law_factor(0.5)) == pytest.approx(1.25)
    n = np.array([0.2, 0.5, 0.9])
    assert np.allclose(cap.single_point_error(n, cap.crossover_radius(n)), 0.0, atol=1e-12)
    assert float(cap.crossover_radius(1.0)) == pytest.approx(np.exp(-0.25))


def test_round_trip_ellis():
    tau = np.geomspace(1e3, 2e5, 49)
    rate_a = cap.ellis_apparent_rate(tau, *ELLIS)
    assert np.allclose(cap.apparent_rate_of_stress(tau, ellis_rate), rate_a, rtol=1e-12)
    assert np.allclose(cap.ellis_wall_stress(rate_a, *ELLIS), tau, rtol=1e-10)
    rate, visc = cap.viscosity_from_data(tau, rate_a, "derivative")
    assert np.max(np.abs(rate / ellis_rate(tau) - 1)[1:-1]) < 5e-4
    assert np.allclose(visc * rate, tau)


def test_slip_and_bagley():
    radii = np.array([0.5e-3, 1e-3, 2e-3])
    base, u = cap.mooney_fit(radii, cap.apparent_rate_with_slip(800.0, 0.02, radii))
    assert base == pytest.approx(800.0) and u == pytest.approx(0.02)
    lr = np.array([10.0, 20.0, 40.0])
    tau, e, dp_end = cap.bagley_fit(lr, 2 * 5e4 * (lr + 6.0))
    assert tau == pytest.approx(5e4) and e == pytest.approx(6.0) and dp_end == pytest.approx(6e5)
    b = 2e-8
    dp = cap.pressure_drop_pressure_dependent(1e5, 40.0, b)
    assert 1 - np.exp(-b * dp) == pytest.approx(2 * b * 1e5 * 40.0)
    with pytest.raises(ValueError):
        cap.pressure_drop_pressure_dependent(1e5, 300.0, b)
    assert float(cap.kinetic_energy_factor(1.0)) == pytest.approx(2.0)
    assert float(cap.reynolds_number(16800.0, 0.5e-3, 1000.0, 1e-3)) == pytest.approx(2100.0)


def test_heating_developed():
    for Na in (0.5, 8.0, 40.0):
        ratio, centre, s, phi = ref.capillary_heating_numerical(Na, 100)
        assert ratio == pytest.approx(float(cap.heating_stress_ratio_developed(Na)), abs=5e-5)
        assert centre == pytest.approx(2 * np.log(1 + Na / 8), abs=1e-3)
        assert np.allclose(phi, cap.heating_profile_developed(s, Na), atol=1e-3)
    assert float(cap.heating_flow_ratio_fixed_pressure(8.0)) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        cap.heating_flow_ratio_fixed_pressure(8.5)


def test_heating_developing():
    d = ref.capillary_heating_developing(2.0, 3.0, n=60, n_steps=200, dz_max=0.02)
    assert np.abs(d["balance"]).max() < 1e-9
    assert d["local"][-1] == pytest.approx(0.8, abs=2e-3)
    assert np.all(np.diff(d["mean"][1:]) < 0)
    a = ref.capillary_heating_developing(1.0, 0.05, n=60, n_steps=200, wall="adiabatic")
    assert a["bulk"][-1] == pytest.approx(2 * 1.0 * 0.05 * a["mean"][-1], rel=5e-3)
