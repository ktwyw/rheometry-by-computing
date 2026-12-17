import math

import numpy as np
import pytest

from rheometrics import annulus as an
from rheometrics import slit
from rheometrics import squeeze as sq


def test_annulus_newtonian_and_slit_limit():
    for kappa in (0.2, 0.5, 0.9):
        q, lam = an.power_law_flow_number(kappa, 1.0)
        assert q == pytest.approx(an.newtonian_flow_number(kappa), rel=1e-9)
        assert lam == pytest.approx(an.lam_newtonian(kappa), abs=1e-12)
    for n in (1.0, 0.5, 0.3):
        assert an.power_law_flow_number(0.999, n)[0] == pytest.approx(an.slit_flow_number(0.999, n), rel=1e-5)
    assert an.slit_flow_number(0.5) / an.newtonian_flow_number(0.5) == pytest.approx(0.9922, abs=1e-4)
    inner, outer = an.wall_stresses(2.0, 1.0, 0.5, an.lam_newtonian(0.5))
    assert inner > outer                                                                     # the rod carries more
    assert inner * 2 * np.pi * 0.5 + outer * 2 * np.pi == pytest.approx(2.0 * np.pi * (1 - 0.25))   # force balance


def test_pressure_difference():
    law = lambda tau: -1e-5 * tau**2
    kappa, R = 0.9, 0.02
    lam = an.lam_newtonian(kappa)
    tw = 5e4 * np.array([0.98, 1.0, 1.02])
    dp = np.array([an.pressure_difference(2 * x / (R * (1 - kappa)), R, kappa, lam, law) for x in tw])
    assert np.all(dp < 0)
    est = an.n2_factor_narrow(kappa) * np.gradient(tw * dp, tw, edge_order=2)[1]
    assert est == pytest.approx(law(tw[1]), rel=0.01)


def test_squeeze_closed_forms():
    R, H, v = 0.025, 1e-3, 1e-5
    assert sq.force_general(R, H, v, lambda g: 1000.0 * g)[0] == pytest.approx(float(sq.stefan_force(1000.0, R, H, v)))
    n, m = 0.4, 3000.0
    law = lambda g: m * ((2 * n + 1) / (3 * n) * g) ** n
    assert sq.force_general(R, H, v, law)[0] == pytest.approx(float(sq.power_law_force(m, n, R, H, v)), rel=1e-10)
    assert sq.closing_rate_general(float(sq.power_law_force(m, n, R, H, v)), R, H, law) == pytest.approx(v, rel=1e-9)
    t = np.array([0.0, 10.0])
    H2 = sq.stefan_thickness(t, 2e-3, 100.0, R, 1000.0)
    assert (2e-3 / H2[1]) ** 2 == pytest.approx(1 + 4 * 100.0 * 4e-6 * 10.0 / (3 * math.pi * R**4 * 1000.0))
    assert float(sq.constant_volume_force(1.0, 1e-6, 1e-3, 1.0, False)) == pytest.approx(3e-12 / (2 * math.pi * 1e-15))


def test_squeeze_simulation_and_inversion():
    R, H0, n, m = 0.025, 2e-3, 0.5, 2000.0
    law = lambda g: m * ((2 * n + 1) / (3 * n) * g) ** n
    t = np.concatenate([[0.0], np.geomspace(0.02, 600.0, 60)])
    H, rate = sq.simulate_constant_force(200.0, R, H0, t, law)
    assert np.allclose(H, sq.power_law_thickness(t, H0, 200.0, R, m, n), rtol=1e-5)
    assert np.allclose(sq.power_law_index_from_squeeze(H[1:], rate[1:])[2:-2], n, atol=2e-3)
    ellis = (1000.0, 3.0e4, 3.0)
    stress = lambda g: slit.ellis_wall_stress(np.ravel(g), *ellis).reshape(np.shape(g))
    H, rate = sq.simulate_constant_force(500.0, R, H0, t, stress)
    true_rate, visc, _g, _tau = sq.flow_curve_from_squeeze(500.0, R, H[1:], rate[1:])
    tau_true = np.geomspace(1.0, 1e7, 6000)
    eta = np.interp(true_rate, tau_true / ellis[0] * (1 + (tau_true / ellis[1]) ** 2), tau_true) / true_rate
    assert np.max(np.abs(visc / eta - 1)[2:-2]) < 1e-3
