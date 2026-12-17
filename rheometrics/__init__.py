"""Rheometry by Computing: a small NumPy package under an open book of executed notebooks.

The core needs NumPy only.  SciPy is used in :mod:`rheometrics.reference` (independent
checks) and Matplotlib only in :mod:`rheometrics.plotting`.
"""

from . import annulus, biaxial, capillary, compare, cone_plate, couette, couette_limits, extension, falling_ball, falling_cylinder, free_surface, indexers, normalforce, parallel_disks, rotor, signals, sliding_plate, slit, squeeze, transducer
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

__version__ = "1.0.0"

__all__ = [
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
    "normalforce",
    "parallel_disks",
    "rotor",
    "signals",
    "sliding_plate",
    "slit",
    "squeeze",
    "transducer",
    "G",
    "inertia_factor_chester_breach",
    "inertia_factor_oseen",
    "reynolds",
    "simulate_fall",
    "start_up_parameters",
    "stokes_velocity",
    "stokes_viscosity",
    "terminal_velocity",
    "viscosity_from_fall",
    "wall_factor_spherical_container",
    "wall_factor_tube",
    "__version__",
]
