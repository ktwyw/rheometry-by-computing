import numpy as np
import pytest

from rheometrics import capillary as cap
from rheometrics import compare as cm
from rheometrics import couette as co
from rheometrics import parallel_disks as pdk
from rheometrics import slit
from rheometrics import squeeze as sq


def test_apparent_ratio_against_forward_models():
    n, m = 0.4, 2000.0
    rate_of_stress = lambda s: (s / m) ** (1 / n)
    tw = np.array([3.0e3])
    rn = co.rate_newtonian(co.angular_velocity(tw, 0.8, rate_of_stress), 0.8)
    assert (tw / rn / (m * rn ** (n - 1)))[0] == pytest.approx(float(cm.apparent_ratio("couette", n)), rel=1e-10)
    rr = np.array([7.0])
    ratio = pdk.apparent_stress(pdk.torque(rr, 0.0125, lambda r: m * r**n), 0.0125) / rr / (m * rr ** (n - 1))
    assert ratio[0] == pytest.approx(float(cm.apparent_ratio("parallel_disks", n)), rel=1e-10)
    for module, name in ((cap, "capillary"), (slit, "slit")):
        ra = module.apparent_rate_of_stress(tw, rate_of_stress)
        assert (tw / ra / (m * ra ** (n - 1)))[0] == pytest.approx(float(cm.apparent_ratio(name, n)), rel=1e-10)
    f = float(sq.power_law_force(m, n, 0.025, 1e-3, 1e-5))
    g = float(sq.edge_apparent_rate(0.025, 1e-3, 1e-5))
    assert 2 * f * 1e-9 / (3 * np.pi * 0.025**4 * 1e-5) / (m * g ** (n - 1)) == pytest.approx(float(cm.apparent_ratio("squeeze", n)))
    for name in cm.GEOMETRIES:
        assert float(cm.apparent_ratio(name, 1.0)) == pytest.approx(1.0)


def test_limits_and_window():
    rates = np.geomspace(1e-4, 1e7, 441)
    lim = cm.limits("cone_plate", rates, np.full_like(rates, 0.1), 900.0, 0.03, 0.15)
    lo, hi = cm.window(rates, np.all(list(lim.values()), axis=0))
    assert 0.2 < lo < 0.3 and 500 < hi < 1000
    # the lower end is the smallest torque: 2 pi R^3 eta rate / 3 = 1e-7 N m
    assert lo == pytest.approx(3 * 1e-7 / (2 * np.pi * 0.0125**3 * 0.1), rel=0.06)
    lim = cm.limits("capillary", rates, np.full_like(rates, 0.1), 900.0, 0.03, 0.15)
    assert np.isnan(cm.window(rates, np.all(list(lim.values()), axis=0))[0])
    assert cm.window([1, 2, 3, 4, 5], [True, False, True, True, False]) == (3.0, 4.0)
    with pytest.raises(ValueError):
        cm.limits("squeeze", rates, rates, 1.0, 1.0, 1.0)
