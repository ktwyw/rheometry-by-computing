"""Regression, edge-case, pure-NumPy isolation, and full-API coverage tests for rheometrics."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

import rheometrics
from rheometrics import (
    annulus,
    biaxial,
    capillary,
    compare,
    cone_plate,
    couette,
    couette_limits,
    extension,
    falling_ball,
    falling_cylinder,
    free_surface,
    indexers,
    normalforce,
    parallel_disks,
    reference,
    rotor,
    signals,
    sliding_plate,
    slit,
    squeeze,
    transducer,
)


# ---------------------------------------------------------------------------------------
# Package contract: version, lazy submodules, and pure-NumPy core isolation
# ---------------------------------------------------------------------------------------
def test_pure_numpy_core_isolation_and_version():
    assert rheometrics.__version__ == "1.2.2"
    code = (
        "import sys; sys.modules['scipy'] = None; sys.modules['matplotlib'] = None; "
        "import rheometrics; "
        "assert rheometrics.__version__ == '1.2.2'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert rheometrics.reference is reference
    assert hasattr(rheometrics.plotting, "JOSEY_CMAP_R")
    with pytest.raises(AttributeError):
        _ = rheometrics.nonexistent_submodule


# ---------------------------------------------------------------------------------------
# Critical regression fixes (C1-C6)
# ---------------------------------------------------------------------------------------
def test_c1_sparse_tilt_pressure_default_grid_and_zero_tilt():
    r, phi, p = reference.tilt_pressure_numerical()  # default 400 x 64 (formerly 5.24 GB OOM)
    assert p.shape == (400, 64)
    assert np.all(np.isfinite(p))
    # Amplitude at sin(phi) = 1 matches linear perturbation theory 6*(1 - r^k)
    idx = np.argmin(np.abs(phi - 0.5 * math.pi))
    exact = 6.0 * (1.0 - r**normalforce.TILT_EXPONENT)
    assert np.allclose(p[10:, idx], exact[10:], rtol=5e-3)
    assert reference.tilt_torques_numerical(0.0) == (1.0, 1.0)
    with pytest.raises(ValueError):
        reference.tilt_torques_numerical(1.0)
    with pytest.raises(ValueError):
        reference.tilt_pressure_numerical(e_small=0.0)


def test_c2_couette_series_narrow_gap_truncation_and_tail_closure():
    for kappa in (0.99, 0.995):
        tau = np.geomspace(1.0, 1e3, 40)
        omega = couette.angular_velocity(tau, kappa, lambda s: s / 2.5)
        rate_exact = tau / 2.5
        rate_full = couette.rate_from_data(tau, omega, kappa, method="series", terms=None)
        rate_closed = couette.rate_from_data(tau, omega, kappa, method="series", terms=40)
        assert np.allclose(rate_full[2:-2], rate_exact[2:-2], rtol=1e-4)
        assert np.allclose(rate_closed[2:-2], rate_exact[2:-2], rtol=1e-4)
    with pytest.raises(ValueError):
        couette.rate_from_data([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 0.9, method="series")


def test_c3_tanner_swell_round_trip_and_sensitivity():
    swell_0 = free_surface.tanner_swell(0.0)
    assert float(free_surface.n1_from_swell(swell_0, 1.0e4)) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        free_surface.n1_from_swell(1.05, 1.0e4)
    with pytest.raises(ValueError):
        free_surface.swell_sensitivity(1.13)
    assert float(free_surface.swell_sensitivity(1.5)) > 0.0


def test_c4_capillary_heating_profile_isothermal_and_validation():
    s = np.linspace(0.0, 1.0, 11)
    assert np.allclose(capillary.heating_profile_developed(s, 0.0), 0.0)
    assert np.allclose(capillary.heating_profile_developed(s, 1e-12), 0.25 * 1e-12 * (1.0 - s**4), rtol=1e-6)
    with pytest.raises(ValueError):
        capillary.heating_profile_developed(s, -1.0)


def test_c5_squeeze_closing_rate_bounded_stress_and_sub_yield():
    with pytest.raises(ValueError):
        squeeze.closing_rate_general(1e6, 0.02, 1e-3, lambda g: np.full_like(g, 1.0))
    with pytest.raises(ValueError):
        squeeze.closing_rate_general(1e-10, 0.02, 1e-3, lambda g: 100.0 + g)
    with pytest.raises(ValueError):
        squeeze.closing_rate_general(-1.0, 0.02, 1e-3, lambda g: g)


def test_c6_narrow_gap_positive_term_series_no_sign_flips():
    k = 1.0 - 1e-6
    eps = 1.0 - k
    pi_num = float(falling_cylinder.pressure_number(k))
    assert pi_num > 0.0
    assert pi_num == pytest.approx(1.5 / eps**3, rel=1e-4)

    q_ann = annulus.newtonian_flow_number(k)
    assert q_ann > 0.0
    assert q_ann == pytest.approx(annulus.slit_flow_number(k, n=1.0), rel=1e-5)

    p_cent = float(couette_limits.centrifugal_pressure(k))
    assert p_cent > 0.0
    assert p_cent == pytest.approx(eps / 3.0, rel=1e-4)


# ---------------------------------------------------------------------------------------
# High & Medium numerical / validation regression fixes across Parts I-IV & reference
# ---------------------------------------------------------------------------------------
def test_part1_regressions_and_untested_functions():
    # sliding_plate: scalar/2D startup_velocity, startup_stress continuity, small-fraction startup_time, diffusion_time
    assert sliding_plate.diffusion_time(1e-3, 1.0, 1000.0) == pytest.approx(1e-3)
    v_sc = sliding_plate.startup_velocity(0.5, 0.1)
    assert np.ndim(v_sc) == 0 and 0.0 < float(v_sc) < 1.0
    v_2d = sliding_plate.startup_velocity(np.array([[0.25, 0.5], [0.75, 1.0]]), 0.1)
    assert v_2d.shape == (2, 2) and np.all(np.isfinite(v_2d))
    assert float(sliding_plate.startup_stress(0.05 - 1e-12)) == pytest.approx(
        float(sliding_plate.startup_stress(0.05 + 1e-12)), rel=1e-9
    )
    assert sliding_plate.startup_time(1e-6) > 0.0
    osc = complex(sliding_plate.oscillation_factor(1e-8))
    assert osc.real == pytest.approx(1.0, rel=1e-14)
    assert osc.imag == pytest.approx(-1e-8 / 6.0, rel=1e-6)
    with pytest.raises(ValueError):
        sliding_plate.simulate(lambda t: 1.0, T_end=0.0)

    # falling_ball: repeated-root basset_exact (5/8, 9/8), container constants, start_up_parameters, distance_fallen
    d, rho_f, eta = 2e-3, 1000.0, 0.05
    t_grid = np.array([1e-4, 1e-3, 5e-3, 2e-2])
    for ratio, added in ((5.0 / 8.0, True), (9.0 / 8.0, False)):
        rho_s = ratio * rho_f
        u_ex = reference.basset_exact(t_grid, d, rho_s, rho_f, eta, added_mass=added)
        u_tl = reference.inverse_laplace_talbot(
            lambda s, rs=rho_s, am=added: reference.start_up_transform(s, d, rs, rho_f, eta, added_mass=am),
            t_grid,
        )
        assert np.all(np.isfinite(u_ex))
        assert np.allclose(u_ex, u_tl, rtol=1e-9)
    consts = falling_ball.container_stream_function_constants(0.4, a=1.5, U=2.0)
    assert len(consts) == 4 and all(math.isfinite(c) for c in consts)
    g_eff, a_h, b_s, tau, u_s = falling_ball.start_up_parameters(d, 7800.0, rho_f, eta)
    assert tau == pytest.approx(1.0 / b_s) and u_s == pytest.approx(g_eff * tau) and a_h > 0.0
    t_lin = np.linspace(0.0, 2.0, 21)
    assert falling_ball.distance_fallen(t_lin, 3.0 * np.ones_like(t_lin))[-1] == pytest.approx(6.0)
    with pytest.raises(ValueError):
        falling_ball.viscosity_from_fall(-1e-3, 7800.0, 1000.0, 0.1)
    with pytest.raises(ValueError):
        falling_ball.viscosity_from_fall(1e-3, 900.0, 1000.0, 0.1)
    with pytest.raises(ValueError):
        falling_ball.simulate_fall(np.array([0.0, np.nan, 1.0]), 1e-3, 7800.0, 1000.0, 0.1)
    with pytest.raises(ValueError):
        falling_ball.terminal_velocity(True, 7800.0, 1000.0, 0.1)

    # couette: invalid 'at', large n no overflow, ellis_rate(0), krieger_elrod branch
    with pytest.raises(ValueError):
        couette.rate_power_law(1.0, 0.8, 1.0, at="middle")
    assert float(couette.rate_power_law(1.0, 0.8, 100.0)) > 0.0
    assert float(couette.ellis_rate(0.0, 10.0, 100.0, 2.5)) == 0.0
    tau = np.geomspace(10.0, 1e3, 30)
    om = couette.angular_velocity(tau, 0.9, lambda s: (s / 5.0) ** (1.0 / 0.6))
    r_ke = couette.rate_from_data(tau, om, 0.9, method="krieger_elrod")
    assert np.allclose(r_ke[2:-2], (tau[2:-2] / 5.0) ** (1.0 / 0.6), rtol=5e-3)
    with pytest.raises(ValueError):
        couette.log_slope([-1.0, 1.0, 2.0], [1.0, 2.0, 3.0])

    # couette_limits: heating overflow, small Na, 2D array, taylor_number, nahme_number, reference fixes
    ta = couette_limits.taylor_number(10.0, 0.01, 0.0125, 0.01, 1000.0)
    re = couette_limits.reynolds_number(10.0, 0.01, 0.0125, 0.01, 1000.0)
    assert ta == pytest.approx(re**2 * (0.0025 / 0.01))
    assert couette_limits.nahme_number(1.0, 10.0, 0.03, 0.15) == pytest.approx(2.0)
    assert couette_limits.nahme_number(1.0, 10.0, 0.03, 0.15, h=1e-3, n=0.5, m0=10.0) > 0.0
    assert couette_limits.heating_stress_ratio(1e6, n=1.0) > 0.0
    assert couette_limits.heating_stress_ratio(1e-14, n=1.0) == pytest.approx(1.0 - 1e-14 / 12.0, rel=1e-12)
    assert couette_limits.heating_stress_ratio(0.0, n=0.5) == 1.0
    na_2d = np.array([[0.0, 1.0], [5.0, 10.0]])
    assert couette_limits.heating_stress_ratio(na_2d).shape == (2, 2)
    assert couette_limits.heating_temperature_rise(na_2d).shape == (2, 2)
    with pytest.raises(ValueError):
        couette_limits.heating_stress_ratio(-1.0)
    with pytest.raises(ValueError):
        reference.heating_numerical(1.0, walls="invalid")
    with pytest.raises(ValueError):
        reference.couette_end_field(0.8123, 0.2, 1.0, n=20)
    r_f, z_f, w_f = reference.couette_end_field(0.8, 0.2, 1.0, n=20)
    assert r_f.shape == z_f.shape == w_f.shape == (21, 25)
    # eccentric_torques_numerical at small kappa (previously kappa - 2*h <= 0!)
    rot, stat, res = reference.eccentric_torques_numerical(0.08, 0.2)
    assert rot > 1.0 and stat > 0.0 and res < 1e-4
    # taylor_critical for counter-rotating cylinders (k_c > 4 exercises dynamic bracket expansion)
    re_c, ta_c, k_c = reference.taylor_critical(0.8, mu=-1.5, n=60)
    assert re_c > 0.0 and ta_c > 0.0 and k_c > 4.0

    # cone_plate & parallel_disks
    assert float(cone_plate.newtonian_rate_error(1e-6)) == pytest.approx(0.5e-12, rel=1e-9)
    assert float(cone_plate.torque_ratio_gap_error(1e4)) == pytest.approx(0.75e-4, rel=1e-3)
    assert float(cone_plate.plate_stress(1.0, 0.025)) == pytest.approx(3.0 / (2.0 * math.pi * 0.025**3))
    assert float(parallel_disks.rim_rate(10.0, 0.025, 1e-3)) == pytest.approx(250.0)
    assert float(parallel_disks.torque_ratio_drowned(0.05)) == pytest.approx(1.0 + 0.05 * 2.0 / math.pi * (math.log(2.0) + 1.0), rel=0.1)
    with pytest.raises(ValueError):
        parallel_disks.rim_rate(10.0, -0.025, 1e-3)


def test_part2_regressions_and_untested_functions():
    # capillary
    assert float(capillary.wall_rate(100.0, 1.0)) == pytest.approx(100.0)
    assert float(capillary.nahme_number(10.0, 100.0, 1e-3, 0.03, 0.15)) == pytest.approx(5.0e-3)
    assert float(capillary.graetz_length(0.02, 1e-3, 100.0, 1e-7)) > 0.0
    assert float(capillary.heating_flow_ratio_fixed_pressure(1e-10, branch="upper")) == pytest.approx(
        3.2e11, rel=1e-6
    )
    with pytest.raises(ValueError):
        capillary.heating_flow_ratio_fixed_pressure(1.0, branch="sideways")
    with pytest.raises(ValueError):
        capillary.bagley_fit([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], order=0)
    with pytest.raises(ValueError):
        capillary.wall_stress(1e5, 1e-3, 1e-3, end_correction=-2.0)
    assert float(capillary.crossover_radius(1.0 + 1e-7)) == pytest.approx(
        math.exp(-0.25 - 1e-7 / 32.0), rel=1e-12
    )

    # slit: small-aspect symmetry, tiny-b pressure_profile, parallel hole pressure, wall_rate, nahme_number
    assert slit.newtonian_flow_factor(1e-4) > 0.0
    assert slit.newtonian_flow_factor(1e-4) == pytest.approx(1e-8 * (1.0 - 0.6302 * 1e-4), rel=1e-3)
    p_tiny_b = slit.pressure_profile(0.05, 1e6, b=1e-12, p_exit=1e4)
    # Exact O(b) expansion: p_exit + G0*x*(1 + b*p_exit) + 0.5*b*(G0*x)^2 = 60000.00175
    assert float(p_tiny_b) == pytest.approx(60000.00175, rel=1e-12)
    assert float(slit.wall_rate(90.0, 1.0)) == pytest.approx(90.0)
    assert float(slit.nahme_number(10.0, 100.0, 1e-3, 0.03, 0.15)) == pytest.approx(5.0e-3)
    assert float(slit.crossover_fraction(1.0 + 1e-7)) == pytest.approx(
        math.exp(-1.0 / 3.0 - 1e-7 / 18.0), rel=1e-12
    )
    tau = np.geomspace(10.0, 1e3, 25)
    p_h_par = slit.hole_pressure_from_n1(tau, lambda s: -0.2 * s**2, slot="parallel")
    n2_rec = slit.normal_stress_from_hole_pressure(tau, p_h_par, slot="parallel")
    assert np.allclose(n2_rec[2:-2], -0.2 * tau[2:-2] ** 2, rtol=1e-3)
    with pytest.raises(ValueError):
        slit.newtonian_wall_stress_profile(3.0, aspect=4.0)
    with pytest.raises(ValueError):
        slit.profile_fit([0.01, 0.02, 0.03], [1e5, 2e5, 3e5], order=0)
    # Shear-thickening duct_power_law_numerical (n > 1 Picard under-relaxation)
    duct_st = reference.duct_power_law_numerical(4.0, n=1.5, cells=8, tol=1e-7)
    assert 0.5 < duct_st["factor"] < 1.0

    # annulus: narrow-gap small-n power law + wall_stress_slit + apparent_rate_slit
    q_pl, lam_pl = annulus.power_law_flow_number(0.995, 0.1)
    assert q_pl > 0.0 and 0.995 < lam_pl < 1.0
    assert q_pl == pytest.approx(annulus.slit_flow_number(0.995, 0.1), rel=1e-2)
    assert float(annulus.wall_stress_slit(1e5, 0.01, 0.9)) == pytest.approx(50.0)
    assert float(annulus.apparent_rate_slit(1e-6, 0.01, 0.9)) > 0.0

    # squeeze: 2D force_general, duplicate rates guard, force_function, edge_stress, extension=False
    g_2d = np.array([[1.0, 2.0], [3.0, 4.0]])
    f_2d = squeeze.force_general(0.02, 1e-3, g_2d, lambda x: 5.0 * x)
    assert f_2d.shape == (2, 2)
    assert squeeze.force_function([10.0], lambda x: 2.0 * x)[0] == pytest.approx(5.0)
    assert float(squeeze.edge_stress(100.0, 0.02, 1e-3, 1.0)) == pytest.approx(
        100.0 * 1e-3 * 4.0 / (2.0 * math.pi * 0.02**3)
    )
    assert float(squeeze.constant_volume_force(10.0, 1e-6, 1e-3, 1e-4, extension=False)) < float(
        squeeze.constant_volume_force(10.0, 1e-6, 1e-3, 1e-4, extension=True)
    )
    with pytest.raises(ValueError):
        squeeze.flow_curve_from_squeeze(100.0, 0.02, [1e-3, 1e-3, 0.5e-3], [1e-4, 1e-4, 1e-4])
    # Noisy squeeze data producing a negative deduced stress should not crash under np.errstate
    with np.errstate(invalid="ignore"):
        g_noisy, t_noisy, eta_noisy, slope_noisy = squeeze.flow_curve_from_squeeze(
            100.0, 0.02, [2e-3, 1.5e-3, 1.0e-3], [1e-4, 1.01e-4, 5e-4]
        )
    assert len(g_noisy) == len(t_noisy) == len(eta_noisy) == len(slope_noisy) == 3

    # compare: array kappa, unknown setup key, dynamic taylor_reynolds, window validation
    arr_ratio = compare.apparent_ratio("couette", 0.5, kappa=np.array([0.8, 0.9]))
    assert arr_ratio.shape == (2,) and np.all(arr_ratio > 1.0)
    with pytest.raises(ValueError):
        compare.apparent_ratio("couette", 0.5, kappa=1.0)
    with pytest.raises(ValueError):
        compare.limits("couette", [1.0, 10.0], [1.0, 1.0], 1000.0, 0.02, 0.2, setup={"typo": 1.0})
    lim_narrow = compare.limits("couette", [1.0, 1000.0], [0.001, 0.001], 1000.0, 0.02, 0.2, setup={"kappa": 0.95})
    assert "inertia" in lim_narrow
    with pytest.raises(ValueError):
        compare.window([1.0, 2.0], [True])

    # free_surface: trough_bulge_quadratic_exact at gamma=0, tiny gamma, huge gamma; trough_forcing, momentum_factor
    x_tr = np.linspace(0.0, 0.02, 21)
    h0 = free_surface.trough_bulge_quadratic_exact(x_tr, 0.02, 100.0, 9800.0, 0.0)
    assert np.allclose(h0, (100.0 / 9800.0) * (0.02**2 / 3.0 - x_tr**2))
    h_tiny = free_surface.trough_bulge_quadratic_exact(x_tr, 0.02, 100.0, 9800.0, 1e-14)
    assert np.all(np.isfinite(h_tiny)) and h_tiny[-1] == pytest.approx(0.0, abs=1e-15)
    h_huge = free_surface.trough_bulge_quadratic_exact(x_tr, 0.02, 100.0, 9800.0, 1e6)
    assert np.all(np.isfinite(h_huge))
    assert float(free_surface.trough_forcing(0.01, 0.02, 100.0, lambda s: -0.1 * s**2)[0]) < 0.0
    assert float(free_surface.momentum_factor(1.0)) == pytest.approx(4.0 / 3.0)
    with pytest.raises(ValueError):
        free_surface.n2_from_bulge(np.array([0.001, 0.002, 0.003]), np.zeros(3), 1000.0, 0.2)


def test_part3_regressions_and_untested_functions():
    # extension: lower pole Wi=-1, rate=0, array rate, simulate_slices t0 != 0, steady lower pole
    zz, rr = extension.maxwell_stress_growth(1.5, -1.0, 100.0, 1.0)
    assert math.isfinite(float(zz)) and math.isfinite(float(rr))
    assert float(rr) == pytest.approx(100.0 * 1.5)
    assert float(extension.maxwell_viscosity_growth(2.0, 0.0, 100.0, 0.5, eta_s=10.0)) == pytest.approx(
        3.0 * 100.0 * 0.5 * (1.0 - math.exp(-4.0)) + 30.0
    )
    rates = np.array([0.0, 0.1, 0.5])
    assert extension.maxwell_viscosity_growth(1.0, rates, 100.0, 1.0).shape == (3,)
    with pytest.raises(ValueError):
        extension.maxwell_viscosity_steady(-1.0, 100.0, 1.0)
    a0 = np.array([1.0, 0.98, 1.0])
    l0 = np.array([0.45, 0.1, 0.45])
    r_zero = extension.simulate_slices(np.linspace(0.0, 1.0, 11), 1.0, a0, l0, model="maxwell")
    r_shift = extension.simulate_slices(np.linspace(10.0, 11.0, 11), 1.0, a0, l0, model="maxwell")
    assert np.allclose(r_zero["area"], r_shift["area"], rtol=1e-12)
    assert np.allclose(r_zero["force"], r_shift["force"], rtol=1e-12)

    # biaxial: lower pole Wi=-0.25, rate=0, thin-film cancellation, two_layer_rates
    rr_b, zz_b = biaxial.maxwell_stress_growth(1.5, -0.25, 100.0, 1.0)
    assert math.isfinite(float(rr_b)) and float(zz_b) == pytest.approx(100.0 * 1.5)
    assert float(biaxial.maxwell_viscosity_growth(2.0, 0.0, 100.0, 0.5)) == pytest.approx(
        6.0 * 100.0 * 0.5 * (1.0 - math.exp(-4.0))
    )
    with pytest.raises(ValueError):
        biaxial.maxwell_viscosity_steady(-0.25, 100.0, 1.0)
    L_b, d_b = 1.0e-2, 1.0e-12
    _ms, ml = biaxial.two_layer_mobilities(L_b, d_b, 1e5, 1.0)
    assert ml == pytest.approx(d_b**2 * (1.5 * L_b + 2.0 * d_b) / 6.0, rel=1e-13)
    dL, dd = biaxial.two_layer_rates(10.0, 0.025, 0.01, 1e-4, 1e5, 1.0)
    assert dL < 0.0 and dd < 0.0

    # indexers: funnel_integral cusp split, sink_rate(0), bubble overpressure=0 / R=0, gravity-assisted newtonian_draw_force
    assert indexers.funnel_integral(1.0, 1.0, points=80) == pytest.approx(2.0 / 3.0, rel=1e-12)
    assert indexers.funnel_integral(1.0, 0.0, points=80) == pytest.approx(0.5, rel=1e-12)
    assert indexers.sink_rate(1e-6, 1e-3, 0.0) == 0.0
    assert indexers.bubble_radius_newtonian(0.5, 1e-3, 0.0, 100.0, gamma=0.04) == pytest.approx(
        1e-3 - 0.04 * 0.5 / (2.0 * 100.0)
    )
    assert float(indexers.bubble_apparent_viscosity(0.0, -1e-4, 1e3, gamma=0.04)) == pytest.approx(
        3.0 * 0.08 / (4.0 * 1e-4)
    )
    # Inertia lowers required nozzle force below 0.5 * newtonian_fibre_force; non-zero x[0] also tested
    x_in = np.linspace(0.02, 0.12, 51)
    f_in = indexers.newtonian_draw_force(5.0, x_in, eta=5.0, Q=1e-6, v0=0.5, rho=1200.0, g=0.0)
    f_n0 = indexers.newtonian_fibre_force(5.0, 1e-6, 5.0, 0.10)
    assert f_in is not None and 0.0 < f_in < 0.5 * f_n0
    v_in, _ = indexers.spin_newtonian(x_in, f_in, 5.0, 1e-6, 0.5, rho=1200.0, g=0.0)
    assert v_in[-1] / 0.5 == pytest.approx(5.0, rel=1e-5)
    # Overwhelming gravity makes D = 5 unreachable without buckling -> returns None
    assert indexers.newtonian_draw_force(5.0, x_in, eta=10.0, Q=1e-7, v0=0.05, rho=1200.0, g=9.81) is None
    with pytest.raises(ValueError):
        indexers.draw_force(5.0, lambda f: f, 10.0, 5.0)


def test_part4_regressions_and_untested_functions():
    # transducer: overdamped free_twist, clamped critical_viscosity, stiff simulate
    th_od = transducer.free_twist(np.array([0.0, 1.0, 10.0]), 1.0, 0.0, c=1e4, K=1.0, I=1e-4)
    assert np.all(np.isfinite(th_od)) and th_od[1] == pytest.approx(math.exp(-1e-4), rel=1e-6)
    assert transducer.critical_viscosity(0.025, 0.04, 1.0, 1e-4, xi=1.0) == 0.0
    th_stiff, _ = transducer.simulate(np.linspace(0.0, 0.05, 11), lambda t: 1.0, K=100.0, I=1e-4, C=0.01, substeps=2)
    assert np.all(np.isfinite(th_stiff))

    # normalforce: indicated_force at lam=0 & tiny dt/lam; gap_offset_factor at huge eps
    t_nf = np.linspace(0.0, 1e-6, 11)
    f_nf = 10.0 * t_nf / 1e-6
    assert np.allclose(normalforce.indicated_force(t_nf, f_nf, 0.0)[1:], f_nf[1:])
    fi_small = normalforce.indicated_force(t_nf, np.ones_like(t_nf), lam=1.0e2, start=0.0)
    assert fi_small[-1] == pytest.approx(1.0 - math.exp(-1e-8), rel=1e-10)
    assert float(normalforce.gap_offset_factor(1e6)) == pytest.approx(0.75e-6, rel=1e-5)
    with pytest.raises(ValueError):
        normalforce.gap_offset_factor(-0.1)

    # rotor: loop_velocity decay for t > 2*t_up, ramp_velocity, overdamped creep_kelvin_voigt, tie-safe measure_ringing
    assert float(rotor.ramp_velocity(1.0, 1e-3, 1e-3, 1e-5)) > 0.0
    t_loop = np.array([-0.1, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
    w_loop = rotor.loop_velocity(t_loop, slope=1e-3, t_up=1.0, b=1e-3, I=5e-4)
    assert w_loop[0] == 0.0 and w_loop[1] == 0.0
    assert np.all(w_loop[2:] > 0.0) and w_loop[-1] < w_loop[-2] < w_loop[-3]
    th_kv = rotor.creep_kelvin_voigt(np.array([0.0, 1.0, 100.0]), M=1.0, k=1.0, b=1e4, I=1e-4)
    assert np.all(np.isfinite(th_kv)) and th_kv[1] == pytest.approx(1.0 - math.exp(-1e-4), rel=1e-5)
    # Flat-peak tie in measure_ringing
    t_ring = np.linspace(0.0, 2.0, 201)
    y_ring = 1.0 - np.exp(-0.5 * t_ring) * np.cos(10.0 * t_ring)
    w_meas, dec_meas = rotor.measure_ringing(t_ring, y_ring, final=1.0)
    assert w_meas == pytest.approx(10.0, rel=1e-2) and dec_meas > 0.0

    # signals: solid plateau in moduli_from_relaxation, omega=0, low_pass tiny dt/tau, array moduli, multiwave empty
    t_sls = np.geomspace(1e-3, 20.0, 400)
    G_eq, G1, lam1 = 500.0, 1000.0, 0.5
    G_sls = G_eq + G1 * np.exp(-t_sls / lam1)
    w_sls = np.array([0.0, 1e-3, 1.0, 10.0])
    g_star = signals.moduli_from_relaxation(t_sls, G_sls, w_sls)
    assert g_star[0].real == pytest.approx(G_eq, rel=1e-6) and g_star[0].imag == 0.0
    exact_sls = G_eq + signals.maxwell_moduli(w_sls[1:], [G1], [lam1])
    assert np.allclose(g_star[1:], exact_sls, rtol=2e-3)
    assert np.allclose(signals.low_pass(t_nf, f_nf, 0.0), f_nf)
    lp_small = signals.low_pass(t_nf, np.ones_like(t_nf), tau=1.0e2, start=0.0)
    assert lp_small[-1] == pytest.approx(1.0 - math.exp(-1e-8), rel=1e-10)
    g1_arr, g2_arr = signals.moduli(np.array([10.0, 20.0]), np.array([1.0, 2.0]), np.array([0.0, 0.5 * math.pi]))
    assert np.allclose(g1_arr, [10.0, 0.0], atol=1e-12) and np.allclose(g2_arr, [0.0, 10.0], atol=1e-12)
    assert np.allclose(signals.multiwave(t_nf, 1.0, [], []), 0.0)
    with pytest.raises(ValueError):
        signals.multiwave(t_nf, 1.0, [1, 3], [0.1])


# ---------------------------------------------------------------------------------------
# Plotting helper contracts (Josey 2024 palette, smart panel_label, figure guards)
# ---------------------------------------------------------------------------------------
def test_plotting_module_contracts():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    from rheometrics import plotting

    plotting.use_style()
    assert mpl.rcParams["figure.dpi"] == 180
    assert "josey2024" in mpl.colormaps
    assert "josey2024_r" in mpl.colormaps
    assert len(plotting.palette(5)) == 5
    with pytest.raises(ValueError):
        plotting.palette(True)
    with pytest.raises(ValueError):
        plotting.palette(0)

    fig, axes = plotting.figure(1, 2)
    try:
        t_top = plotting.panel_label(axes[0], "(a)")
        assert t_top.get_va() == "top" and t_top.get_ha() == "left"
        t_bot = plotting.panel_label(axes[1], "(b)", x=0.96, y=0.06)
        assert t_bot.get_va() == "bottom" and t_bot.get_ha() == "right"
        axes[0].loglog([1.0, 10.0], [1.0, 100.0])
        plotting.slope_triangle(axes[0], 2.0, 4.0, 2.0)
    finally:
        plt.close(fig)

    fig_custom, ax_custom = plotting.figure(1, 1, figsize=(6.0, 4.0))
    try:
        assert ax_custom is not None
        assert tuple(fig_custom.get_size_inches()) == pytest.approx((6.0, 4.0))
    finally:
        plt.close(fig_custom)

    with pytest.raises(ValueError):
        plotting.figure(1, 3)
    with pytest.raises(ValueError):
        plotting.figure(0, 1)
    fig_s, ax_s = plotting.figure(1, 1)
    try:
        with pytest.raises(ValueError):
            plotting.slope_triangle(ax_s, -1.0, 1.0, 2.0)
    finally:
        plt.close(fig_s)


# ---------------------------------------------------------------------------------------
# Second-pass numerical, validation, 2-D broadcasting & full-coverage regressions (v1.2.0)
# ---------------------------------------------------------------------------------------
def test_v120_critical_numerical_and_solver_regressions():
    # 1. Stiff Maxwell RK4 stability in transducer.simulate (C/lam >> K)
    th_stiff, m_stiff = transducer.simulate(
        np.linspace(0.0, 0.05, 6), lambda _s: 1.0, K=1.0, I=1e-4, C=100.0, lam=1e-2, substeps=20
    )
    assert np.all(np.isfinite(th_stiff)) and np.all(np.isfinite(m_stiff))
    assert np.max(np.abs(th_stiff)) < 1e3

    # 2. Narrow-gap falling_cylinder.velocity_profile (no cancellation at k = 1 - 1e-6)
    k_narrow = 1.0 - 1e-6
    u_wall = float(falling_cylinder.velocity_profile(k_narrow, k_narrow, closed=True))
    assert u_wall == pytest.approx(-1.0, rel=1e-12)
    assert float(falling_cylinder.velocity_profile(1.0, k_narrow, closed=True)) == pytest.approx(0.0, abs=1e-12)

    # 3. Large-surface-tension trough_bulge_quadratic_exact (no O(u^-4) double cancellation)
    h_big = float(free_surface.trough_bulge_quadratic_exact(0.0, 0.02, 100.0, 9800.0, 1e8))
    u_big = 0.02 / math.sqrt(1e8 / 9800.0)
    h_asymp = (100.0 * 0.02**2 / 9800.0) * (u_big**2 / 60.0)
    assert h_big == pytest.approx(h_asymp, rel=1e-5)
    assert float(free_surface.trough_bulge_quadratic_exact(0.02, 0.02, 100.0, 9800.0, 1e8)) == 0.0

    # 4. Heating-solver convergence at high Na + zeta_end validation
    g_cap, _c, _s, _p = reference.capillary_heating_numerical(512.0, n=100)
    assert g_cap == pytest.approx(capillary.heating_stress_ratio_developed(512.0), rel=5e-3)
    ratio_pl, _tmax = reference.heating_numerical(500.0, n=1.0, n_y=80)
    assert ratio_pl == pytest.approx(couette_limits.heating_stress_ratio(500.0, n=1.0), rel=5e-3)
    dev_50 = reference.capillary_heating_developing(50.0, zeta_end=0.1, n=40, n_steps=60)
    assert np.all(np.isfinite(dev_50["local"]))
    with pytest.raises(ValueError):
        reference.capillary_heating_developing(1.0, zeta_end=1e-7)

    # 5. SI-unit bisection precision + ellis_apparent_rate(0, alpha < 1)
    a0_si = np.array([3.14e-10, 3.10e-10, 3.14e-10])
    l0_si = np.array([1e-3, 1e-3, 1e-3])
    a_out, _q = extension.newtonian_slices(6e-3, a0_si, l0_si)
    assert float(np.sum(a0_si * l0_si / a_out)) == pytest.approx(6e-3, rel=1e-13)
    assert float(capillary.ellis_apparent_rate(0.0, 1.0, 10.0, 0.5)) == 0.0
    assert float(slit.ellis_apparent_rate(0.0, 1.0, 10.0, 0.5)) == 0.0
    tau_small = float(capillary.ellis_wall_stress(1e-13, 1.0, 10.0, 2.0)[0])
    assert capillary.ellis_apparent_rate(tau_small, 1.0, 10.0, 2.0) == pytest.approx(1e-13, rel=1e-12)
    tau_slit_small = float(slit.ellis_wall_stress(1e-13, 1.0, 10.0, 2.0)[0])
    assert slit.ellis_apparent_rate(tau_slit_small, 1.0, 10.0, 2.0) == pytest.approx(1e-13, rel=1e-12)

    # 6. Small-t rotor.step_angle (no negative sign flip) & signals.growth_viscosity
    ang_tiny = rotor.step_angle(1e-8, 1.0, 1.0, 1.0)
    assert ang_tiny > 0.0 and ang_tiny == pytest.approx(0.5e-16, rel=1e-12)
    assert float(signals.growth_viscosity(1e-17, [1.0], [1.0])) == pytest.approx(1e-17, rel=1e-12)

    # 7. Large-frequency signals.maxwell_moduli (no inf/inf = NaN)
    gm = signals.maxwell_moduli(np.array([1.0, 1e160]), [10.0], [1.0])
    assert np.all(np.isfinite(gm)) and gm[1].real == pytest.approx(10.0, rel=1e-12)

    # 8. Small-H0, small-n squeeze.power_law_thickness (no OverflowError)
    assert squeeze.power_law_thickness(0.0, 1e-4, 0.0, 0.02, 1.0, 0.01) == pytest.approx(1e-4)
    assert math.isfinite(squeeze.power_law_thickness(1.0, 1e-4, 10.0, 0.02, 1.0, 0.01))


def test_v120_medium_precision_validation_broadcasting_and_coverage():
    from rheometrics import _validation

    # _validation pure-NumPy helpers
    assert _validation.as_real_float(2, "x", positive=True) == 2.0
    assert _validation.as_int_param(3, "n", min_value=1) == 3
    assert _validation.as_real_array([1.0, 2.0], "a", positive=True, strictly_increasing=True).shape == (2,)
    with pytest.raises(ValueError):
        _validation.as_real_float(True, "x")
    with pytest.raises(ValueError):
        _validation.as_int_param(True, "n")
    with pytest.raises(ValueError):
        _validation.as_real_array([1.0, np.nan], "a")

    # sliding_plate small-T image series & tiny tolerance
    assert sliding_plate.startup_velocity(0.01, 1e-6) == pytest.approx(math.erfc(5.0), rel=1e-12)
    assert reference.lid_bottom_torque_exact(200.0) == 0.0
    with pytest.raises(ValueError):
        reference.lid_bottom_torque_exact(0.0)

    # Near-critical overdamped cancellation in free_twist & creep_kelvin_voigt
    c_near = 2.0 * (1.0 + 1e-15)
    assert float(transducer.free_twist(1.0, 1.0, 0.0, c_near, 1.0, 1.0)) == pytest.approx(
        float(transducer.free_twist(1.0, 1.0, 0.0, 2.0, 1.0, 1.0)), rel=1e-12
    )
    assert float(rotor.creep_kelvin_voigt(1.0, 1.0, 1.0, c_near, 1.0)) == pytest.approx(
        float(rotor.creep_kelvin_voigt(1.0, 1.0, 1.0, 2.0, 1.0)), rel=1e-12
    )

    # signals: edge_order=2 relaxation_from_growth, smooth _quad_moments, continuous moduli_from_relaxation
    t_g = np.linspace(0.0, 2.0, 21)
    g_rec = signals.relaxation_from_growth(t_g, 1.0 - np.exp(-t_g))
    assert abs(g_rec[0] - 1.0) < 5e-3
    g_noisy_tail = np.array([10.0, 5.0, 5.0001])
    t_tail = np.array([0.0, 1.0, 2.0])
    assert signals.moduli_from_relaxation(t_tail, g_noisy_tail, 1e-12)[0].real == pytest.approx(5.0001, rel=1e-4)

    # compare.limits continuous when explicit default kappa=0.8 is passed
    lim_def = compare.limits("couette", [12.5], [1e-3], 1000.0, 0.02, 0.15)
    lim_exp = compare.limits("couette", [12.5], [1e-3], 1000.0, 0.02, 0.15, setup={"kappa": 0.8})
    assert bool(lim_def["inertia"][0]) == bool(lim_exp["inertia"][0])

    # slit side-wall exact 0.0 + array b + uniform-sign hole pressure
    assert float(slit.newtonian_wall_stress_profile(2.0, aspect=4.0)[0]) == 0.0
    assert capillary.pressure_drop_pressure_dependent(1e4, 10.0, np.array([0.0, 1e-8])).shape == (2,)
    assert slit.pressure_profile(0.01, 1e5, b=np.array([0.0, 1e-8])).shape == (2,)
    with pytest.raises(ValueError):
        slit.normal_stress_from_hole_pressure([10.0, 20.0, 30.0], [-1.0, 1.0, 4.0])

    # Zero negative-zero leaks in biaxial & couette
    L_sq, _d_sq = biaxial.two_layer_squeeze(np.linspace(0.0, 1.0, 6), 10.0, 0.025, 0.01, 1e-4, 1e5, 1.0)
    eps_sq = biaxial.biaxial_strain(L_sq, 0.01)
    assert eps_sq[0] == 0.0 and not math.copysign(1.0, eps_sq[0]) < 0.0
    assert float(couette.rate_power_law(1.0, 0.99, 1.0)) == float(couette.rate_newtonian(1.0, 0.99))

    # Validation regressions
    with pytest.raises(ValueError):
        squeeze.power_law_index_from_squeeze([3.0, 2.0, 3.0], [1.0, 0.5, 1.0])
    with pytest.raises(ValueError):
        squeeze.flow_curve_from_squeeze([100.0, 100.0], 0.02, [3e-3, 2e-3, 1e-3], [1e-4, 2e-4, 3e-4])
    with pytest.raises(ValueError):
        couette.rate_from_data([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.8, method="series", terms=-1)
    with pytest.raises(ValueError):
        indexers.funnel_invert([1.0, 10.0], [100.0, 50.0], 1e4, 0.5, 1e-3)
    with pytest.raises(ValueError):
        indexers.newtonian_draw_force(1.0, np.linspace(0.0, 0.1, 11), 10.0, 1e-6, 0.1)
    with pytest.raises(ValueError):
        normalforce.indicated_force([0.0, np.nan, 1.0], [0.0, 1.0, 2.0], 0.1)
    with pytest.raises(ValueError):
        signals.low_pass([0.0, np.nan, 1.0], [0.0, 1.0, 2.0], 0.1)
    with pytest.raises(ValueError):
        reference.taylor_marginal(0.8, 3.13, mu=float("nan"))
    with pytest.raises(ValueError):
        reference.rotor_with_liquid_inertia([0.0, 1.0], lambda _t: 1.0, 1e-5, 0.03, 1e-3, 1.0, 1000.0, nodes=2)
    with pytest.raises(ValueError):
        rotor.smooth([], 3)

    # 2-D array broadcasting across quadrature helpers
    arr2d = np.array([[10.0, 20.0], [30.0, 40.0]])
    assert couette.angular_velocity(arr2d, 0.8, lambda s: s).shape == (2, 2)
    assert cone_plate.angular_velocity(arr2d, 0.1, lambda s: s).shape == (2, 2)
    assert parallel_disks.torque(arr2d, 0.025, lambda g: g).shape == (2, 2)
    assert capillary.apparent_rate_of_stress(arr2d, lambda s: s).shape == (2, 2)
    assert slit.apparent_rate_of_stress(arr2d, lambda s: s).shape == (2, 2)
    assert squeeze.force_function(arr2d, lambda g: g).shape == (2, 2)
    assert free_surface.trough_forcing(np.array([[0.005, 0.01], [0.015, 0.02]]), 0.02, 100.0, lambda s: -s).shape == (2, 2)

    # Direct coverage of previously untested public functions
    assert float(annulus.stress_profile(1.0, 0.89)) > 0.0
    assert falling_ball.reynolds(3e-3, 0.05, 900.0, 1.0) == pytest.approx(0.135)
    assert falling_cylinder.reynolds(2e-3, 0.05, 900.0, 1.0) == pytest.approx(0.09)


def test_v121_asymptotics_validation_and_full_callable_coverage():
    """Third-pass regression suite covering large-alpha Ellis, short-time/near-critical Basset, rim limits, and coverage."""
    # 1. Large-alpha Ellis stress inversion (no float64 overflow)
    tau_c = float(couette.ellis_stress(100.0, 1e4, 10.0, 100.0))
    assert couette.ellis_rate(tau_c, 1e4, 10.0, 100.0) == pytest.approx(100.0, rel=1e-12)
    tau_cap = float(capillary.ellis_wall_stress(100.0, 1e4, 10.0, 100.0)[0])
    assert capillary.ellis_apparent_rate(tau_cap, 1e4, 10.0, 100.0) == pytest.approx(100.0, rel=1e-12)
    tau_sl = float(slit.ellis_wall_stress(100.0, 1e4, 10.0, 100.0)[0])
    assert slit.ellis_apparent_rate(tau_sl, 1e4, 10.0, 100.0) == pytest.approx(100.0, rel=1e-12)

    # 2. melt_index_flow_rate rejects negative end_correction callbacks
    with pytest.raises(ValueError):
        free_surface.melt_index_flow_rate(2.16, lambda s: s / 1e4, end_correction=lambda _s: -1.0)

    # 3. basset_exact short-time (t -> 0+) and near-critical density (Delta -> 0+) precision without sign flip
    rho_f = 1000.0
    rho_s_near = rho_f * (5.0 / 8.0 - 1.5e-12)  # buoyant sphere just above Delta = 0
    u_tiny = reference.basset_exact(1e-12, 2e-3, rho_s_near, rho_f, 0.05)
    g_eff, a_b, _b_b, _, _ = falling_ball.start_up_parameters(2e-3, rho_s_near, rho_f, 0.05)
    u_asym = g_eff * 1e-12 * (1.0 - 4.0 * a_b * math.sqrt(1e-12) / (3.0 * math.sqrt(math.pi)))
    assert u_tiny < 0.0 and u_tiny == pytest.approx(u_asym, rel=1e-11)
    # Near-critical moderate time matches Talbot Laplace inversion smoothly across Delta = 0
    for dr in (-1e-10, 0.0, 1e-10):
        rs = rho_f * (5.0 / 8.0 + dr)
        u_ex = reference.basset_exact(0.02, 2e-3, rs, rho_f, 0.05)
        u_tb = float(
            reference.inverse_laplace_talbot(
                lambda s, _rs=rs: reference.start_up_transform(s, 2e-3, _rs, rho_f, 0.05), 0.02
            )[0]
        )
        assert u_ex == pytest.approx(u_tb, rel=1e-9)

    # 4. Sampson orifice rim removable singularity (0, 0) -> 0.0
    assert indexers.sampson_speed(0.0, 0.0) == 0.0
    assert np.allclose(indexers.sampson_speed([0.0, 0.0], [0.0, 1.0]), [0.0, 1.5 / math.pi])
    with pytest.raises(ValueError):
        indexers.sampson_residual(0.0, 0.0)

    # 5. Viscoelastic-solid equilibrium plateau consistency at omega = 0 vs omega -> 0+
    t_sol = np.geomspace(1e-3, 18.0, 200)
    g_sol = 500.0 + 1000.0 * np.exp(-t_sol / 0.5)
    g0 = signals.moduli_from_relaxation(t_sol, g_sol, [0.0, 1e-7])
    assert g0[0].real == pytest.approx(500.0, rel=1e-9)
    assert g0[1].real == pytest.approx(500.0, rel=1e-6)

    # 6. Smooth _log_sinh_over_c branch crossover at c = 0.05 & array Na_rim in heating_torque_ratio
    assert abs(couette_limits._log_sinh_over_c(0.05 - 1e-12) - couette_limits._log_sinh_over_c(0.05 + 1e-12)) < 1e-12
    ht_arr = couette_limits.heating_torque_ratio(np.array([0.0, 0.2]), geometry="cone")
    assert ht_arr.shape == (2,) and ht_arr[0] == pytest.approx(1.0) and ht_arr[1] < 1.0

    # 7. modulus_errors at delta = 0 and pi/2 without RuntimeWarning, and strain_controlled_correct S_raw == K guard
    e_g1, e_g2 = signals.modulus_errors(0.0, 0.01, 0.002)
    assert e_g1 == pytest.approx(0.01) and math.isinf(e_g2)
    e90_1, e90_2 = signals.modulus_errors(0.5 * math.pi, 0.01, 0.002)
    assert math.isinf(e90_1) and e90_2 == pytest.approx(0.01)
    with pytest.raises(ValueError):
        signals.strain_controlled_correct(100.0 + 0.0j, 100.0, 1e-5, 10.0)

    # 8. Previously unexecuted public callables & open-tube / finite-needle falling_cylinder branches
    assert couette.stress(0.01, 0.02, 0.05) == pytest.approx(0.01 / (2.0 * math.pi * 0.02**2 * 0.05))
    with pytest.raises(ValueError):
        couette.stress(0.01, 0.0, 0.05)
    assert cone_plate.reynolds_number(1000.0, 10.0, 0.04, 0.025, 0.1) == pytest.approx(0.1)
    assert squeeze.reynolds_number(1000.0, 1e-3, 0.01, 0.5) == pytest.approx(0.02)

    assert falling_cylinder.drag_coefficient(0.5, closed=False) < falling_cylinder.drag_coefficient(0.5, closed=True)
    x_fc = np.linspace(0.5, 1.0, 11)
    vp_open = falling_cylinder.velocity_profile(x_fc, 0.5, closed=False)
    assert vp_open[0] == pytest.approx(-1.0) and vp_open[-1] == pytest.approx(0.0)
    assert falling_cylinder.wall_shear_stress(2e-3, 4e-3, 2000.0, 1000.0, closed=False) > 0.0
    assert falling_cylinder.wall_shear_rate(2e-3, 4e-3, 0.01, closed=False) > 0.0
    u_fin = falling_cylinder.fall_velocity(2e-3, 4e-3, 2000.0, 1000.0, 1.0, length=0.05, end_correction=0.6)
    assert falling_cylinder.viscosity_from_fall(2e-3, 4e-3, 2000.0, 1000.0, u_fin, length=0.05, end_correction=0.6) == pytest.approx(1.0)

    # 9. Domain & np.bool_ validation guards
    with pytest.raises(ValueError):
        falling_ball.terminal_velocity(np.bool_(True), 2500.0, 1000.0, 1.0)
    with pytest.raises(ValueError):
        normalforce.tilt_local_factor(1.0)
    with pytest.raises(ValueError):
        normalforce.squeeze_resistance(lambda r: np.ones_like(r), 0.02, 1.0, r_min=0.03)
    with pytest.raises(ValueError):
        biaxial.strain_limit(-0.1, 0.05)
    with pytest.raises(ValueError):
        indexers.spin_maxwell([0.0, 0.1], 1e-3, 100.0, 0.0, 1e-7, 0.1)
    with pytest.raises(ValueError):
        signals.sample_times(0.0, 2, 16)


def test_v1_2_2_rotor_weak_spring_weak_damping_negative_ellis_and_validation():
    # B-C1: rotor.creep_kelvin_voigt at k = 0, small k = 1e-16, and small t = 1e-9 across under/critical/overdamped
    assert rotor.creep_kelvin_voigt(1.0, 1.0, 0.0, 1.0, 1.0) == pytest.approx(rotor.step_angle(1.0, 1.0, 1.0, 1.0), rel=1e-13)
    assert rotor.creep_kelvin_voigt(1.0, 1.0, 1e-16, 1.0, 1.0) == pytest.approx(math.exp(-1.0), rel=1e-12)
    for k_val, b_val in ((4.0, 1.0), (1.0, 2.0), (0.1, 2.0)):
        assert rotor.creep_kelvin_voigt(1e-9, 2.0, k_val, b_val, 1.0) == pytest.approx(1e-18, rel=1e-8)

    # B-C2: rotor.loop_velocity, step_velocity, step_angle at weak and zero damping b
    assert rotor.step_velocity(2.0, 3.0, 0.0, 1.5) == pytest.approx(4.0, rel=1e-14)
    assert rotor.step_angle(2.0, 3.0, 0.0, 1.5) == pytest.approx(4.0, rel=1e-14)
    assert rotor.loop_velocity(1.5, 1.0, 1.0, 1e-8, 1.0) == pytest.approx(0.875, rel=1e-7)
    assert rotor.loop_velocity(2.0, 1.0, 1.0, 0.0, 1.0) == pytest.approx(1.0, rel=1e-13)

    # B-H1 & B-M3: negative-stress Ellis odd symmetry & cone_plate.torque_ratio_gap_error at delta in (2, 10)
    assert couette.ellis_rate(-50.0, 100.0, 25.0, 2.5) == pytest.approx(-couette.ellis_rate(50.0, 100.0, 25.0, 2.5))
    assert capillary.ellis_apparent_rate(-50.0, 100.0, 25.0, 2.5) == pytest.approx(-capillary.ellis_apparent_rate(50.0, 100.0, 25.0, 2.5))
    assert slit.ellis_apparent_rate(-50.0, 100.0, 25.0, 2.5) == pytest.approx(-slit.ellis_apparent_rate(50.0, 100.0, 25.0, 2.5))
    assert cone_plate.torque_ratio_gap_error(8.0) == pytest.approx(normalforce.gap_offset_factor(8.0), rel=1e-14)

    # B-H2: validation guards in rotor, transducer, and plotting
    for bad in (
        lambda: rotor.disk_factor(-1.0, 1e-3),
        lambda: rotor.creep_kelvin_voigt(1.0, 1.0, -0.1, 1.0, 1.0),
        lambda: transducer.settling_time(0.0, 1.0, 1e-4),
        lambda: transducer.settling_time(1.0, 1.0, 1e-4, fraction=1.0),
        lambda: rheometrics.plotting.slope_triangle(None, True, 1.0, 1.0),
        lambda: rheometrics.plotting.figure(1, 1, width=-1.0),
    ):
        with pytest.raises(ValueError):
            bad()
