"""Rheometry by Computing: a small NumPy package under an open book of executed notebooks.

The core needs NumPy only.  SciPy is used in :mod:`rheometrics.reference` (independent
checks) and Matplotlib only in :mod:`rheometrics.plotting`.
"""

from __future__ import annotations

import importlib

from . import (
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
    rotor,
    signals,
    sliding_plate,
    slit,
    squeeze,
    transducer,
)
from .falling_ball import (
    G,
    inertia_factor_chester_breach,
    inertia_factor_oseen,
    reynolds,
    simulate_fall,
    start_up_parameters,
    stokes_velocity,
    stokes_viscosity,
    terminal_velocity,
    viscosity_from_fall,
    wall_factor_spherical_container,
    wall_factor_tube,
)

__version__ = "1.2.2"

_LAZY_SUBMODULES = frozenset({"plotting", "reference"})


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "G",
    "__version__",
    "annulus",
    "biaxial",
    "capillary",
    "compare",
    "cone_plate",
    "couette",
    "couette_limits",
    "extension",
    "falling_ball",
    "falling_cylinder",
    "free_surface",
    "indexers",
    "inertia_factor_chester_breach",
    "inertia_factor_oseen",
    "normalforce",
    "parallel_disks",
    "reynolds",
    "rotor",
    "signals",
    "simulate_fall",
    "sliding_plate",
    "slit",
    "squeeze",
    "start_up_parameters",
    "stokes_velocity",
    "stokes_viscosity",
    "terminal_velocity",
    "transducer",
    "viscosity_from_fall",
    "wall_factor_spherical_container",
    "wall_factor_tube",
]
