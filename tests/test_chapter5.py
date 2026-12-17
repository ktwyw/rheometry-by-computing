import numpy as np
import pytest

from rheometrics import cone_plate as cp
from rheometrics import reference as ref


def test_angle_function_and_rate_error():
    for b in (0.02, 0.1, 0.3):
        t = np.linspace(np.pi / 2 - b, np.pi / 2, 100001)
        f = 1 / np.sin(t) ** 3
        assert float(cp.newtonian_angle_function(b)) == pytest.approx(float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t))), rel=1e-9)
        assert cp.angular_velocity(np.array([2.0]), b, lambda x: x / 4.0)[0] == pytest.approx(0.5 * float(cp.newtonian_angle_function(b)), rel=1e-12)
    assert float(cp.newtonian_rate_error(0.1)) == pytest.approx(0.00503, abs=1e-5)
    assert float(cp.stress_ratio_cone_to_plate(0.1)) == pytest.approx(1 / np.cos(0.1) ** 2)
    with pytest.raises(ValueError):
        cp.shear_rate(1.0, 0.5)


def test_power_law_rate_error_leading_order():
    n, b = 0.25, 0.02
    Om = cp.angular_velocity(np.array([10.0]), b, lambda t: (t / 3.0) ** (1 / n))[0]
    assert (Om / b) / (10.0 / 3.0) ** (1 / n) - 1 == pytest.approx((2 / n + 1) * b * b / 6, rel=5e-3)


def test_secondary_flow_and_thrust():
    P, s, U = ref.cone_plate_secondary_numerical(200)
    assert P == pytest.approx(0.3, abs=1e-5)
    assert np.max(np.abs(U - cp.secondary_flow_profile(s))) < 1e-6
    assert float(np.sum(0.5 * (U[1:] + U[:-1]) * np.diff(s))) == pytest.approx(0.0, abs=1e-12)
    assert float(cp.inertia_thrust(900.0, 100.0, 0.025)) == pytest.approx(-0.075 * np.pi * 900.0 * 1e4 * 0.025**4)
    assert float(cp.n1_from_thrust(cp.inertia_thrust(900.0, 100.0, 0.025), 0.025, 900.0, 100.0)) == pytest.approx(0.0, abs=1e-9)


def test_gap_error_and_truncation():
    x = np.linspace(0, 1, 100001)
    f = 3 * x**3 / (x + 0.05)
    assert float(cp.torque_ratio_gap_error(0.05)) == pytest.approx(float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x))), rel=1e-8)
    assert float(cp.torque_ratio_gap_error(0.001)) == pytest.approx(1 - 0.0015, abs=5e-6)
    assert float(cp.torque_ratio_gap_error(0.0)) == 1.0
    assert float(cp.torque_ratio_truncation(0.1)) == pytest.approx(1 - 0.00025)
