import numpy as np
import pytest

from rheometrics import falling_cylinder as fc
from rheometrics import reference as ref
from rheometrics import sliding_plate as sp


def test_startup_forms_agree_and_limits():
    T = np.geomspace(0.02, 1.0, 20)
    for plate in ("fixed", "moving"):
        assert np.allclose(sp.startup_stress(T, plate, "modes"), sp.startup_stress(T, plate, "images"), atol=1e-12)
        assert sp.startup_stress(10.0, plate) == pytest.approx(1.0, abs=1e-14)
    assert sp.startup_time(0.01) == pytest.approx(np.log(200) / np.pi**2, rel=1e-4)


def test_startup_against_finite_differences():
    T, s_mov, s_fix = sp.simulate(lambda t: 1.0, 0.5, n_y=80, n_t=6400, theta=1.0)
    k = len(T) // 5
    assert s_fix[k] == pytest.approx(sp.startup_stress(T[k], "fixed"), abs=1e-3)
    assert s_mov[k] == pytest.approx(sp.startup_stress(T[k], "moving"), abs=3e-3)


def test_oscillation_first_order_and_simulation():
    Om = 0.05
    assert np.angle(sp.oscillation_factor(Om, "fixed")) == pytest.approx(-Om / 6, rel=1e-3)
    assert np.angle(sp.oscillation_factor(Om, "moving")) == pytest.approx(Om / 3, rel=1e-3)
    Om, spp, n_per = 1.0, 200, 4
    T, s_mov, s_fix = sp.simulate(lambda t: np.sin(Om * t), n_per * 2 * np.pi / Om, n_y=100, n_t=n_per * spp)
    phase = np.exp(-1j * Om * T[-spp:])
    assert 2j * np.mean(s_fix[-spp:] * phase) == pytest.approx(sp.oscillation_factor(Om, "fixed"), rel=1e-3)
    assert 2j * np.mean(s_mov[-spp:] * phase) == pytest.approx(sp.oscillation_factor(Om, "moving"), rel=1e-3)


def test_apparent_storage_modulus_of_newtonian_liquid():
    Gp, Gpp = sp.apparent_moduli(10.0, 1e-3, 1.0, 900.0, "fixed")
    assert Gp == pytest.approx(900.0 * 100.0 * 1e-6 / 6, rel=1e-3)
    assert Gpp == pytest.approx(10.0, rel=1e-4)
    Gp_m, _ = sp.apparent_moduli(10.0, 1e-3, 1.0, 900.0, "moving")
    assert Gp_m == pytest.approx(-900.0 * 100.0 * 1e-6 / 3, rel=1e-3)


def test_cylinder_flux_boundary_and_force_balance():
    for k in (0.05, 0.12, 0.5, 0.9):
        x = np.linspace(k, 1.0, 100001)
        w = fc.velocity_profile(x, k)
        flux = float(np.sum((x[1:] * w[1:] + x[:-1] * w[:-1]) * np.diff(x)))
        assert flux == pytest.approx(k * k, abs=1e-8)
        assert w[0] == pytest.approx(-1.0) and w[-1] == pytest.approx(0.0, abs=1e-12)
    V = fc.fall_velocity(3e-3, 25e-3, 7800.0, 900.0, 1.0)
    assert fc.wall_shear_rate(3e-3, 25e-3, V) * 1.0 == pytest.approx(fc.wall_shear_stress(3e-3, 25e-3, 7800.0, 900.0))
    assert fc.viscosity_from_fall(3e-3, 25e-3, 7800.0, 900.0, V) == pytest.approx(1.0)


def test_cylinder_limits():
    assert float(fc.drag_coefficient(0.99)) == pytest.approx(3 / 0.01**3, rel=0.02)
    k = 1e-4
    assert float(fc.drag_coefficient(k)) == pytest.approx(1 / (np.log(1 / k) - 1), rel=1e-6)
    with pytest.raises(ValueError):
        fc.drag_coefficient(1.0)


def test_annulus_finite_differences():
    for k in (0.12, 0.5):
        Pi, a = ref.annulus_numerical(k, 400)
        assert Pi == pytest.approx(float(fc.pressure_number(k)), rel=1e-4)
        assert a == pytest.approx(float(fc.drag_coefficient(k)), rel=1e-3)


def test_needle_drag_per_length_and_end_correction():
    k = 0.3
    d5, _ = ref.needle_drag_numerical(k, 5.0)
    d10, _ = ref.needle_drag_numerical(k, 10.0)
    assert (d10 - d5) / 5.0 == pytest.approx(2 * np.pi * float(fc.drag_coefficient(k)), rel=2e-3)
    assert ref.needle_end_correction(0.12) == pytest.approx(1.33, abs=0.02)
    sphere, _ = ref.needle_drag_numerical(0.3, 1.0)
    assert sphere / (3 * np.pi) == pytest.approx(ref.wall_factor_numerical(0.3)[0], rel=1e-4)
