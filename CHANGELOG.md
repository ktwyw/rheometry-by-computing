# Changelog

## 1.0.0 (2026-12-17)

First public release: 18 chapters, each with a solutions notebook, and the package `rheometrics`. The project is based primarily on C. W. Macosko, *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, 1994).

- **Part I, drag flows (Chapters 1 to 6).** The falling ball; the sliding plate and the falling cylinder;
  concentric cylinders; end effects, inertia and heating in the Couette cell; the cone and plate; parallel disks.
- **Part II, pressure-driven and free-surface flows (Chapters 7 to 11).** The capillary; the slit; the annulus
  and squeezing flow; one synthetic liquid measured in every shear geometry; the tilted channel and extrudate swell.
- **Part III, extension (Chapters 12 to 14).** Stretching a filament; lubricated squeezing and biaxial extension;
  fibre spinning, contraction flows, opposed nozzles and the inflated bubble as extensional indexers.
- **Part IV, the instrument (Chapters 15 to 18).** The torque transducer; the normal force and the gap; controlled
  stress and the inertia of the rotor; from signals to G′ and G″.
- **Package.** One module per chapter, with NumPy as the only dependency of the core; `reference` holds the
  numerical solutions used in the checks (it needs SciPy) and `plotting` the figure style.
- **Checks.** 98 tests; every chapter compares its model with an independent solution and prints the difference.
- **Statements checked.** `docs/errata_check.md` lists the textbook statements that were re-derived or tested
  numerically, with the outcome of each.
