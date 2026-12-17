"""Comparing the shear rheometers of Parts I and II.

Two tools: the factor by which the Newtonian reduction of each geometry misplaces the
viscosity of a power-law liquid, and the window of shear rates that a geometry can reach
for a given liquid once the limits found in the earlier chapters are applied.

NumPy only.  SI units.
"""

from __future__ import annotations

import math

import numpy as np

GEOMETRIES = ("cone_plate", "couette", "parallel_disks", "capillary", "slit", "squeeze")

#: Assumed instrument and geometry values used by :func:`limits` (override with ``setup``).
DEFAULT_SETUP = {
    "torque_min": 1.0e-7, "torque_max": 0.2,          # N m
    "speed_min": 1.0e-4, "speed_max": 300.0,          # rad/s
    "cone_radius": 12.5e-3, "cone_angle": 0.1,        # m, rad
    "disk_radius": 12.5e-3, "disk_gap": 1.0e-3,       # m
    "bob_radius": 12.5e-3, "kappa": 0.8, "bob_length": 37.5e-3, "taylor_reynolds": 94.73,
    "cone_reynolds_max": 1.0,
    "die_radius": 0.5e-3, "die_length": 20.0e-3,      # m
    "slit_gap": 1.0e-3, "slit_length": 60.0e-3,       # m, between the outer transducers
    "pressure_min": 0.2e6, "pressure_max": 100.0e6,   # Pa
    "rate_a_min": 1.0, "rate_a_max": 1.0e5,           # 1/s, piston drive
    "heating_loss": 0.05, "kinetic_share": 0.05, "pipe_reynolds": 2100.0,
}


def apparent_ratio(geometry, n, kappa=0.8):
    """Apparent (Newtonian-reduction) viscosity over the true viscosity at the same nominal rate.

    Power-law liquid of index ``n``; ``kappa`` is the radius ratio of the concentric cylinders.
    """
    n = np.asarray(n, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n <= 0):
        raise ValueError("n must be positive and finite")
    if isinstance(kappa, bool):
        raise ValueError("kappa must lie between 0 and 1")
    kap = np.asarray(kappa, dtype=float)
    if np.any(~np.isfinite(kap)) or np.any(kap <= 0.0) or np.any(kap >= 1.0):
        raise ValueError("kappa must lie between 0 and 1")
    if geometry == "cone_plate":
        return np.ones_like(n)
    if geometry == "couette":
        denom = -np.expm1(2.0 * np.log(kap) / n)
        return ((1.0 - kap**2) / (n * denom)) ** n
    if geometry == "parallel_disks":
        return 4.0 / (3.0 + n)
    if geometry == "capillary":
        return ((3.0 * n + 1.0) / (4.0 * n)) ** n
    if geometry == "slit":
        return ((2.0 * n + 1.0) / (3.0 * n)) ** n
    if geometry == "squeeze":
        return 4.0 * ((2.0 * n + 1.0) / (3.0 * n)) ** n / (n + 3.0)
    raise ValueError(f"geometry must be one of {GEOMETRIES}")


def limits(geometry, rate, viscosity, rho, beta, k_thermal, edge_stress=None, setup=None):
    """Which limits a geometry respects at the shear rates ``rate`` for a liquid of given viscosity.

    ``viscosity`` is the array of viscosities at ``rate``; ``beta`` the temperature coefficient
    of the viscosity; ``edge_stress`` the shear stress above which a free edge fails (``None``
    for none).  Returns a dict of boolean arrays, one per limit, ``True`` where it is respected.
    Heating uses the first-order losses of Chapters 4 to 8 with the local viscosity.
    """
    s = dict(DEFAULT_SETUP)
    if setup:
        unknown = set(setup) - set(DEFAULT_SETUP)
        if unknown:
            raise ValueError(f"unknown setup keys: {sorted(unknown)}")
        s.update(setup)
        if "kappa" in setup and "taylor_reynolds" not in setup:
            kap = s["kappa"]
            if not (math.isfinite(kap) and 0.0 < kap < 1.0):
                raise ValueError("kappa must lie between 0 and 1")
            if kap != DEFAULT_SETUP["kappa"]:
                s["taylor_reynolds"] = math.sqrt(1695.0 * kap / (1.0 - kap))
    if not (math.isfinite(s["kappa"]) and 0.0 < s["kappa"] < 1.0):
        raise ValueError("kappa must lie between 0 and 1")
    rate = np.asarray(rate, dtype=float)
    eta = np.asarray(viscosity, dtype=float)
    tau = eta * rate
    out = {}

    def rotational(torque, speed):
        out["torque"] = (torque >= s["torque_min"]) & (torque <= s["torque_max"])
        out["speed"] = (speed >= s["speed_min"]) & (speed <= s["speed_max"])

    if geometry == "cone_plate":
        R, b = s["cone_radius"], s["cone_angle"]
        speed = rate * b
        rotational(2.0 * math.pi * R**3 * tau / 3.0, speed)
        out["heating"] = beta * eta * (speed * R) ** 2 / k_thermal / 20.0 <= s["heating_loss"]
        out["inertia"] = rho * speed * (b * R) ** 2 / eta <= s["cone_reynolds_max"]
    elif geometry == "parallel_disks":
        R, h = s["disk_radius"], s["disk_gap"]
        speed = rate * h / R
        rotational(0.5 * math.pi * R**3 * tau, speed)
        out["heating"] = beta * eta * (speed * R) ** 2 / k_thermal / 18.0 <= s["heating_loss"]
        out["inertia"] = rho * speed * h**2 / eta <= s["cone_reynolds_max"]
    elif geometry == "couette":
        Ri, kap, L = s["bob_radius"], s["kappa"], s["bob_length"]
        gap = Ri / kap - Ri
        speed = rate * (1.0 - kap**2) / 2.0
        rotational(2.0 * math.pi * Ri**2 * L * tau, speed)
        out["heating"] = beta * eta * (speed * Ri) ** 2 / k_thermal / 12.0 <= s["heating_loss"]
        out["inertia"] = rho * speed * Ri * gap / eta <= s["taylor_reynolds"]
    elif geometry in ("capillary", "slit"):
        if geometry == "capillary":
            R, L = s["die_radius"], s["die_length"]
            dp, v, size, loss = 2.0 * tau * L / R, rate * R / 4.0, 2.0 * R, 8.0
            na = beta * eta * rate**2 * R**2 / (4.0 * k_thermal)
        else:
            H, L = s["slit_gap"], s["slit_length"]
            dp, v, size, loss = 2.0 * tau * L / H, rate * H / 6.0, 2.0 * H, 21.0
            na = beta * eta * rate**2 * H**2 / (4.0 * k_thermal)
        out["pressure"] = (dp >= s["pressure_min"]) & (dp <= s["pressure_max"])
        out["drive"] = (rate >= s["rate_a_min"]) & (rate <= s["rate_a_max"])
        out["heating"] = na / loss <= s["heating_loss"]
        out["inertia"] = (rho * v * size / eta <= s["pipe_reynolds"]) & (rho * v**2 <= s["kinetic_share"] * dp)
    else:
        raise ValueError("limits are defined for cone_plate, parallel_disks, couette, capillary and slit")
    if edge_stress is not None and geometry in ("cone_plate", "parallel_disks"):
        out["edge"] = tau <= edge_stress
    return out


def window(rate, ok):
    """Lowest and highest rate of the longest run of ``True`` in ``ok``; ``(nan, nan)`` if there is none."""
    rate, ok = np.asarray(rate, dtype=float), np.asarray(ok, dtype=bool)
    if rate.ndim != 1 or ok.ndim != 1 or rate.size != ok.size:
        raise ValueError("rate and ok must be 1D arrays of the same length")
    best, start = (0, 0, 0), None
    for i, flag in enumerate(np.append(ok, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > best[0]:
                best = (i - start, start, i - 1)
            start = None
    if best[0] == 0:
        return float("nan"), float("nan")
    return float(rate[best[1]]), float(rate[best[2]])
