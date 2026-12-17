import numpy as np
import pytest

from rheometrics import couette_limits as cl
from rheometrics import reference as ref


def test_centrifugal_pressure():
    k = 0.8
    x = np.linspace(k, 1.0, 100001)
    A, B = -k**2 / (1 - k**2), k**2 / (1 - k**2)
    f = (A * x + B / x) ** 2 / x
    assert float(cl.centrifugal_pressure(k)) == pytest.approx(float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x))), rel=1e-8)
    assert float(cl.centrifugal_pressure_narrow(0.99)) == pytest.approx(float(cl.centrifugal_pressure(0.99)), rel=1e-4)


def test_taylor_convection_limit_and_wide_gap():
    kap, mu = 0.9999, 0.9995
    A = (mu - kap**2) / (1 - kap**2)
    T = []
    for n in (100, 200):
        Ta = ref.taylor_critical(kap, mu, n)[1]
        T.append(-4 * A * 0.5 * (1 + mu) * Ta * (1 - kap) / kap)
    assert (4 * T[1] - T[0]) / 3 == pytest.approx(1707.762, abs=0.05)
    Re = [ref.taylor_critical(0.5, n=n)[0] for n in (60, 120)]
    assert (4 * Re[1] - Re[0]) / 3 == pytest.approx(68.19, abs=0.02)
    with pytest.raises(ValueError):
        ref.taylor_marginal(0.8, 3.1, mu=0.7)


def test_eccentric_torques():
    rotor, stator, res = ref.eccentric_torques_numerical(0.8, 0.0)
    assert rotor == pytest.approx(1.0, abs=1e-5) and stator == pytest.approx(1.0, abs=1e-5)
    rotor, stator, _res = ref.eccentric_torques_numerical(0.8, 0.5)
    assert stator == pytest.approx(float(cl.eccentric_torque_lubrication(0.5, "stator")), rel=5e-3)
    assert 1.0 < rotor < float(cl.eccentric_torque_lubrication(0.5))
    assert float(cl.eccentric_torque_lubrication(0.1)) == pytest.approx(1.02, abs=2e-4)


def test_heating_closed_form_against_numerical():
    for Na, kw in ((3.0, {}), (3.0, {"walls": "one_adiabatic"}), (3.0, {"n": 0.5}), (20.0, {"n": 0.5})):
        s, theta = ref.heating_numerical(Na, n_y=100, **kw)
        assert cl.heating_stress_ratio(Na, **kw) == pytest.approx(s, abs=1e-4)
        assert cl.heating_temperature_rise(Na, **kw) == pytest.approx(theta, abs=1e-3)
    assert cl.heating_stress_ratio(0.01) == pytest.approx(1 - 0.01 / 12, abs=1e-6)
    assert cl.heating_stress_ratio(0.01, n=0.3) == pytest.approx(1 - 0.01 / 12, abs=1e-6)
    assert cl.heating_temperature_rise(4.0) == pytest.approx(np.log(1.5))
