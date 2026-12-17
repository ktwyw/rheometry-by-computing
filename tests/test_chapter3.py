import numpy as np
import pytest

from rheometrics import couette as co
from rheometrics import reference as ref


def ellis(tau):
    return co.ellis_rate(tau, 10.0, 20.0, 3.0)


def test_power_law_forward_and_inverse():
    for k in (0.5, 0.8, 0.95):
        for n in (1.0, 0.5, 0.25):
            tau = np.geomspace(1.0, 100.0, 9)
            rate = (tau / 3.0) ** (1 / n)
            Om = co.angular_velocity(tau, k, lambda t, n=n: (t / 3.0) ** (1 / n))
            assert np.allclose(co.rate_power_law(Om, k, n), rate, rtol=1e-12)
            assert np.allclose(co.rate_from_data(tau, Om, k, "power_law"), rate, rtol=1e-10)
            assert np.allclose(co.rate_from_data(tau, Om, k, "series"), rate, rtol=1e-10)
            assert np.allclose(co.rate_power_law(Om, k, n, at="cup"), rate * k ** (2 / n), rtol=1e-12)


def test_newtonian_and_narrow_gap():
    assert co.rate_newtonian(1.0, 0.8) == pytest.approx(2 / 0.36)
    assert co.rate_narrow_gap(1.0, 0.9) / co.rate_newtonian(1.0, 0.9) == pytest.approx(1.9**2 / 4)


def test_series_converges_with_second_order():
    errs = []
    for npts in (25, 49, 97):
        tau = np.geomspace(0.5, 100.0, npts)
        Om = co.angular_velocity(tau, 0.8, ellis)
        keep = (tau > 1) & (tau < 50)
        errs.append(np.max(np.abs(co.rate_from_data(tau, Om, 0.8, "series") / ellis(tau) - 1)[keep]))
    assert errs[0] < 5e-3 and errs[2] < 4e-4
    assert errs[0] / errs[1] > 3 and errs[1] / errs[2] > 3


def test_newtonian_reduction_error_matches_formula():
    k, n = 0.6, 0.3
    tau = np.geomspace(1.0, 20.0, 9)
    Om = co.angular_velocity(tau, k, lambda t: (t / 5.0) ** (1 / n))
    f = n * (1 - k ** (2 / n)) / (1 - k**2)
    assert np.allclose(co.rate_from_data(tau, Om, k, "newtonian") / (tau / 5.0) ** (1 / n), f, rtol=1e-12)


def test_bingham_closed_forms():
    tau_y, eta_p, k = 10.0, 0.5, 0.8
    flow = lambda t: co.bingham_rate(t, tau_y, eta_p)
    full = co.angular_velocity(np.array([40.0]), k, flow, n_quad=64)[0]
    assert full == pytest.approx(40 * (1 - k * k) / (2 * eta_p) - tau_y / eta_p * np.log(1 / k), rel=1e-12)
    part = co.angular_velocity(np.array([13.0]), k, flow, n_quad=2000)[0]
    assert part == pytest.approx((13 - tau_y) / (2 * eta_p) - tau_y / (2 * eta_p) * np.log(13 / tau_y), rel=1e-3)


def test_swirl_solver_against_bessel_series():
    exact = ref.lid_bottom_torque_exact(0.5)
    e40 = abs(ref.lid_bottom_torque_numerical(0.5, 40) / exact - 1)
    e80 = abs(ref.lid_bottom_torque_numerical(0.5, 80) / exact - 1)
    assert e80 < 2e-3 and 3.5 < e40 / e80 < 4.5


def test_end_effect_values():
    extra = (4 * ref.couette_end_numerical(0.8, 0.4, 2.0, 100)[1] - ref.couette_end_numerical(0.8, 0.4, 2.0, 50)[1]) / 3
    assert extra == pytest.approx(0.225, abs=0.003)
    assert extra > 2 * float(co.end_length_disk_estimate(0.8, 0.5))
    with pytest.raises(ValueError):
        ref.couette_end_numerical(0.8, 0.33, 2.0, 50)
