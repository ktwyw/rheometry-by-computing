# Rheometry by Computing

**What a rheometer really measures, and how working equations and corrections behave in practice — learned by computing in 36 executed Jupyter notebooks.**

```{figure} images/rotor_inertia_ringing.gif
:name: fig-intro-hero
:width: 96%
:alt: Controlled-stress rotor inertia creating a fake thixotropic loop on a Newtonian oil alongside viscoelastic creep ringing

**Part IV in motion (Chapter 17):** on a controlled-stress rheometer ( $t_I = 1.57$ s ), a stress ramp on a $5$ $\mathrm{mPa\cdot s}$ Newtonian oil produces a wide fake thixotropic loop (crimson) that collapses onto the true viscosity when $I\ddot\theta$ is subtracted (cobalt), while on an elastic gel the same rotor inertia drives creep ringing that measures $G'$ and $G''$ directly.
```

A rheometer records torques, forces, pressures, and displacements; viscosities, normal stress differences, and dynamic moduli are computed from them using working equations that assume an ideal flow and an ideal instrument. Each chapter asks one question about a measurement, derives and computes the model using **`rheometrics`** (whose 20-module core requires NumPy alone), and checks it against an independent reference solution.

```{note}
**Relationship to Macosko (1994).** This book follows the four rheometry chapters (Chapters 5–8) of Professor Christopher W. Macosko's classic textbook *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York, 1994; ISBN 978-0-471-18575-8; [author's page](https://macosko.cems.umn.edu/macosko-textbooks), [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758)). No text, figure, or table of the textbook is reproduced; statements that were re-derived or checked numerically are collected in [Independent checks](errata_check.md).
```

## Where to start

- **Rotational & drag viscometry (Parts I & II):** start with [Chapter 1 (Falling ball)](../notebooks/part1_drag_flows/01_falling_ball.ipynb) or jump straight to [Chapter 3 (Concentric cylinders)](../notebooks/part1_drag_flows/03_concentric_cylinders.ipynb), [Chapter 5 (Cone and plate)](../notebooks/part1_drag_flows/05_cone_and_plate.ipynb), [Chapter 7 (Capillary)](../notebooks/part2_pressure_flows/07_capillary.ipynb), and the six-instrument synthesis in [Chapter 10](../notebooks/part2_pressure_flows/10_comparison.ipynb).
- **Extensional rheometry (Part III):** start with [Chapter 12 (Pulling a filament)](../notebooks/part3_extension/12_filament.ipynb), [Chapter 13 (Lubricated squeezing)](../notebooks/part3_extension/13_biaxial.ipynb), and [Chapter 14 (Extensional indexers)](../notebooks/part3_extension/14_indexers.ipynb).
- **Instrument dynamics & signals (Part IV):** start with [Chapter 15 (Torque transducer)](../notebooks/part4_instrument/15_transducer.ipynb) through [Chapter 18 (From signals to $G'$ and $G''$ )](../notebooks/part4_instrument/18_signals.ipynb).
- **Reference pages:** [Notation](notation.md) · [Independent checks](errata_check.md) · [References](references.md).
- **Run interactively:** launch any chapter or worked-solution notebook in Google Colab via its top-of-page badge, or browse the source repository on [GitHub](https://github.com/ktwyw/rheometry-by-computing).

## Physics in motion

```{figure} images/falling_ball_basset.gif
:name: fig-intro-basset
:width: 96%
:alt: Falling steel sphere comparing added-mass start-up against exact Basset history force

**Part I (Chapter 1):** diffusing vorticity around a falling $2$ mm steel sphere drives an algebraic $t^{-1/2}$ Basset history force (`ref.basset_exact`) that delays terminal velocity far beyond exponential added-mass relaxation.
```

```{figure} images/filament_necking_hardening.gif
:name: fig-intro-filament
:width: 96%
:alt: 2D axisymmetric 1 percent defect filament stretching showing Newtonian pinch-off versus UCM strain-hardening arrest

**Part III (Chapter 12):** stretching a 1% defect filament (`ex.simulate_slices`) pinches off a Newtonian thread at $\varepsilon_b = \ln(1/0.01) = 4.61$, whereas upper-convected Maxwell strain hardening above $\mathrm{Wi} = 1/2$ arrests the defect.
```

## Chapters & worked solutions

### Part I — Drag flows

| Chapter | Worked Solutions |
|---|---|
| [01. The falling ball](../notebooks/part1_drag_flows/01_falling_ball.ipynb) | [Solutions 01](../solutions/part1_drag_flows/01_solutions.ipynb) |
| [02. The sliding plate and the falling cylinder](../notebooks/part1_drag_flows/02_sliding_plate_falling_cylinder.ipynb) | [Solutions 02](../solutions/part1_drag_flows/02_solutions.ipynb) |
| [03. Concentric cylinders](../notebooks/part1_drag_flows/03_concentric_cylinders.ipynb) | [Solutions 03](../solutions/part1_drag_flows/03_solutions.ipynb) |
| [04. Concentric cylinders beyond the ideal flow](../notebooks/part1_drag_flows/04_couette_limits.ipynb) | [Solutions 04](../solutions/part1_drag_flows/04_solutions.ipynb) |
| [05. The cone and plate](../notebooks/part1_drag_flows/05_cone_and_plate.ipynb) | [Solutions 05](../solutions/part1_drag_flows/05_solutions.ipynb) |
| [06. Parallel disks](../notebooks/part1_drag_flows/06_parallel_disks.ipynb) | [Solutions 06](../solutions/part1_drag_flows/06_solutions.ipynb) |

### Part II — Pressure-driven and free-surface flows

| Chapter | Worked Solutions |
|---|---|
| [07. The capillary rheometer](../notebooks/part2_pressure_flows/07_capillary.ipynb) | [Solutions 07](../solutions/part2_pressure_flows/07_solutions.ipynb) |
| [08. The slit rheometer](../notebooks/part2_pressure_flows/08_slit.ipynb) | [Solutions 08](../solutions/part2_pressure_flows/08_solutions.ipynb) |
| [09. Annular and squeezing flows](../notebooks/part2_pressure_flows/09_annular_squeeze.ipynb) | [Solutions 09](../solutions/part2_pressure_flows/09_solutions.ipynb) |
| [10. Comparing the shear methods](../notebooks/part2_pressure_flows/10_comparison.ipynb) | [Solutions 10](../solutions/part2_pressure_flows/10_solutions.ipynb) |
| [11. Free surfaces and indexers](../notebooks/part2_pressure_flows/11_free_surfaces.ipynb) | [Solutions 11](../solutions/part2_pressure_flows/11_solutions.ipynb) |

### Part III — Extensional flows

| Chapter | Worked Solutions |
|---|---|
| [12. Pulling a filament](../notebooks/part3_extension/12_filament.ipynb) | [Solutions 12](../solutions/part3_extension/12_solutions.ipynb) |
| [13. Squeezing with lubricated plates](../notebooks/part3_extension/13_biaxial.ipynb) | [Solutions 13](../solutions/part3_extension/13_solutions.ipynb) |
| [14. Extensional indexers](../notebooks/part3_extension/14_indexers.ipynb) | [Solutions 14](../solutions/part3_extension/14_solutions.ipynb) |

### Part IV — The instrument and its signals

| Chapter | Worked Solutions |
|---|---|
| [15. The torque transducer](../notebooks/part4_instrument/15_transducer.ipynb) | [Solutions 15](../solutions/part4_instrument/15_solutions.ipynb) |
| [16. Normal force and the gap](../notebooks/part4_instrument/16_normal_force.ipynb) | [Solutions 16](../solutions/part4_instrument/16_solutions.ipynb) |
| [17. Controlled stress: the inertia of the rotor](../notebooks/part4_instrument/17_rotor.ipynb) | [Solutions 17](../solutions/part4_instrument/17_solutions.ipynb) |
| [18. From signals to $G'$ and $G''$](../notebooks/part4_instrument/18_signals.ipynb) | [Solutions 18](../solutions/part4_instrument/18_solutions.ipynb) |

## Companion books

- **Macosko companions on constitutive laws & complex fluids:** [Rheology Constitutive Laws by Computing](https://github.com/ktwyw/rheology-constitutive-laws) (stress, finite deformation, viscous/plastic liquids, and linear & nonlinear viscoelasticity; Ch. 1–4) · [Rheology of Complex Fluids by Computing](https://github.com/ktwyw/rheology-complex-fluids) (suspensions, emulsions, colloids, fractal gels, polymer solutions, and entangled melts; Ch. 10–11)
- **The Computational Rheology Trilogy:** [Volume I — Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals) · [Volume II — Applied](https://github.com/ktwyw/computational-rheology-applied) · [Volume III — Advanced](https://github.com/ktwyw/computational-rheology-advanced)
- **Polymer processing & soft matter:** [sheet-die-design](https://github.com/ktwyw/sheet-die-design) · [screw-extrusion](https://github.com/ktwyw/screw-extrusion) · [melt-printing](https://github.com/ktwyw/melt-printing) · [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods) · [engbayesopt](https://github.com/ktwyw/engbayesopt)

## Author & license

**Yanwei Wang** · Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [yanwei.wang@nu.edu.kz](mailto:yanwei.wang@nu.edu.kz) · [NU Research Portal](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

Source repository: [github.com/ktwyw/rheometry-by-computing](https://github.com/ktwyw/rheometry-by-computing). Code is licensed under the [MIT License](https://github.com/ktwyw/rheometry-by-computing/blob/main/LICENSE); text, figures, animations, and notebook outputs are licensed under [CC BY 4.0](https://github.com/ktwyw/rheometry-by-computing/blob/main/DATA_LICENSE.md).
