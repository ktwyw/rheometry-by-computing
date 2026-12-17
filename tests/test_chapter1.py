import numpy as np
import pytest

from rheometrics import falling_ball as fb
from rheometrics import reference as ref

RS, RF, ETA, D = 7800.0, 900.0, 1.0, 25e-3


def test_stokes_round_trip():
    U = fb.stokes_velocity(3e-3, RS, RF, ETA)
    assert fb.stokes_viscosity(3e-3, RS, RF, U) == pytest.approx(ETA, rel=1e-13)
    assert U == pytest.approx(0.033833, abs=1e-6)


def test_container_closed_form_matches_stream_function():
    for lam in (0.05, 0.1, 0.3, 0.5, 0.9):
        a = float(fb.wall_factor_spherical_container(lam))
        b = fb.spherical_container_factor_from_stream_function(lam)
        assert a == pytest.approx(b, rel=1e-10)


def test_container_first_order_coefficient():
    c = [(fb.spherical_container_factor_from_stream_function(x) - 1) / x for x in (2e-3, 1e-3)]
    assert 2 * c[1] - c[0] == pytest.approx(9 / 4, abs=1e-3)


def test_tube_factor_values_and_monotonic():
    assert float(fb.wall_factor_tube(0.1)) == pytest.approx(1.2633, abs=1e-4)
    assert float(fb.wall_factor_tube(0.2)) == pytest.approx(1.6797, abs=1e-4)
    lam = np.linspace(0.0, 0.5, 50)
    assert np.all(np.diff(fb.wall_factor_tube(lam)) > 0)


def test_out_of_range_refused():
    with pytest.raises(ValueError):
        fb.wall_factor_tube(0.6)
    with pytest.raises(ValueError):
        fb.terminal_velocity(4e-3, RS, RF, 0.15, D=D)      # Re > 1
    with pytest.raises(ValueError):
        fb.inertia_factor_oseen(1.5)
    with pytest.raises(ValueError):
        fb.terminal_velocity(3e-3, 800.0, 900.0, 1.0)


def test_inertia_factors_agree_at_first_order():
    assert float(fb.inertia_factor_oseen(0.01)) == pytest.approx(float(fb.inertia_factor_chester_breach(0.01)), abs=2e-4)
    assert float(fb.inertia_factor_oseen(1.0)) == pytest.approx(1.1875)


def test_forward_inverse_round_trip():
    U = fb.terminal_velocity(3e-3, RS, RF, ETA, D=D)
    assert U == pytest.approx(0.02509, abs=2e-5)
    assert fb.viscosity_from_fall(3e-3, RS, RF, U, D=D) == pytest.approx(ETA, rel=1e-10)


def test_basset_closed_form_against_talbot():
    t = np.geomspace(1e-3, 100.0, 15)
    closed = ref.basset_exact(t, 3e-3, RS, RF, ETA)
    talbot = ref.inverse_laplace_talbot(lambda s: ref.start_up_transform(s, 3e-3, RS, RF, ETA), t, M=48)
    assert np.max(np.abs(talbot / closed - 1)) < 1e-6


def test_long_time_deficit():
    nu, R = ETA / RF, 1.5e-3
    U_S = fb.stokes_velocity(3e-3, RS, RF, ETA)
    U = ref.basset_exact(np.array([100.0]), 3e-3, RS, RF, ETA)[0]
    assert (1 - U / U_S) == pytest.approx(R / np.sqrt(np.pi * nu * 100.0), rel=5e-3)


def test_scheme_is_first_order():
    errs = []
    for N in (200, 400, 800):
        t = np.linspace(0.0, 1.0, N + 1)
        U = fb.simulate_fall(t, 3e-3, RS, RF, ETA)
        errs.append(abs(U[-1] / ref.basset_exact(t[-1:], 3e-3, RS, RF, ETA)[0] - 1))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(np.abs(orders - 1) < 0.05)


def test_drag_factor_lowers_terminal_speed():
    t = np.linspace(0.0, 60.0, 6001)
    U = fb.simulate_fall(t, 3e-3, RS, RF, ETA, drag_factor=1.33)
    assert U[-1] == pytest.approx(fb.stokes_velocity(3e-3, RS, RF, ETA) / 1.33, rel=5e-3)


def test_numerical_wall_factor_reproduces_exact_container():
    for lam in (0.1, 0.5, 0.8):
        K, _ = ref.wall_factor_numerical(lam, wall="sphere")
        assert K == pytest.approx(float(fb.wall_factor_spherical_container(lam)), rel=1e-5)


def test_tube_formula_against_numerical_solution():
    for lam, tol in ((0.1, 5e-4), (0.3, 5e-4), (0.4, 4e-3), (0.5, 1.5e-2)):
        K, _ = ref.wall_factor_numerical(lam)
        assert float(fb.wall_factor_tube(lam)) == pytest.approx(K, rel=tol)
    K08, _ = ref.wall_factor_numerical(0.8)
    assert float(fb.wall_factor_tube(0.8, check_range=False)) / K08 < 0.7     # the formula fails there
