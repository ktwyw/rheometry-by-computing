# Changelog

## 1.1.0 (2026-12-17)

Flagship upgrade aligning `rheometry-by-computing` with the *Computational Rheology* trilogy across numerics, solver performance, visuals, notebooks, packaging, and CI.

### Numerics, solvers & core package (`rheometrics`)
- **Critical fixes:** Replaced the dense $O(N^3)$ matrix in `reference.tilt_pressure_numerical` with a sparse CSR solver (eliminating a 5.24 GB OOM on the default $400 \times 64$ grid); added automatic series depth and power-law tail closure in `couette.rate_from_data(..., method="series")` for narrow gaps ($\kappa \to 1$); fixed Tanner die-swell round-trip and sensitivity edge cases in `free_surface.py`; added isothermal $G_N \to 0$ limit in `capillary.heating_profile_developed`; guarded bounded-stress and sub-yield failure modes in `squeeze.closing_rate_general`; eliminated catastrophic narrow-gap cancellation in `falling_cylinder.pressure_number`, `annulus.newtonian_flow_number`, and `couette_limits.centrifugal_pressure`.
- **Solver speedups & edge-case hardening:** Upgraded `reference.py` with repeated-root `basset_exact` ($\rho_s/\rho_f \in \{5/8, 9/8\}$), fore-aft symmetric `needle_drag_numerical`, banded sparse-LU `taylor_marginal` with dynamic bracket expansion in `taylor_critical`, small-$\kappa$ `eccentric_torques_numerical`, tridiagonal + Sherman–Morrison heating solvers (`heating_numerical`, `capillary_heating_numerical`, `slit_heating_numerical`), shear-thickening Picard under-relaxation in `duct_power_law_numerical`, and tridiagonal Crank–Nicolson `rotor_with_liquid_inertia` — cutting full test-suite runtime by more than $4\times$.
- **High/Medium fixes across all 20 core modules:** Hardened scalar/2-D array handling, zero-rate and extreme-parameter asymptotics (`sliding_plate`, `couette_limits`, `cone_plate`, `capillary`, `slit`, `annulus`, `squeeze`, `compare`, `free_surface`, `extension`, `biaxial`, `indexers`, `transducer`, `normalforce`, `rotor`, `signals`), and strict domain validation while preserving a **pure-NumPy core** (zero SciPy or Matplotlib imports at core import time).
- **Plotting (`rheometrics.plotting`):** Raised default figure resolution to 180 DPI, registered `josey2024_r`, added smart vertical/horizontal alignment in `panel_label` (eliminating bottom-spine clipping), and preserved caller `figsize` overrides in `figure`.

### Notebooks, animations & reference docs
- **36 notebooks upgraded & freshly executed at 180 DPI:** Added Google Colab launch badges and `@main` fallback installers to all 36 notebooks, Learning Objectives + doc links to all 18 chapters, globally unique cell IDs, stripped execution timing metadata and `language_info.version`, fixed all MathJax/GFM collisions (`\operatorname` $\to$ `\mathrm`, bare `^*` $\to$ `^{\ast}`), fixed numerical/prose mismatches in Chapters 3, 4, 8, 16, 17, 18 and Solutions 14, 17, 18, and eliminated negative-zero formatting leaks.
- **Visuals:** Rebuilt all 37 gallery PNGs at 180 DPI (`scripts/make_gallery.py`) and added three animated physics demonstrations (`scripts/make_animations.py`): `rotor_inertia_ringing.gif` (Ch. 17 hero), `falling_ball_basset.gif` (Ch. 1), and `filament_necking_hardening.gif` (Ch. 12).
- **Documentation:** Rebuilt `README.md`, `docs/intro.md`, and `myst.yml` to flagship trilogy layout; verified and added 21 DOIs plus Josey et al. (2024) in `docs/references.md`; hardened LaTeX and numerical precision in `docs/errata_check.md` and `docs/notation.md`.

### Packaging, tests & CI
- Adopted PEP 639 license metadata in `pyproject.toml`, added `MANIFEST.in` and `CONTRIBUTING.md`, removed duplicate `requirements.txt`, and expanded tests with `tests/test_regressions.py` and `tests/test_notebooks.py` under `-W error`.
- Upgraded `.github/workflows/tests.yml` (3-OS $\times$ Python 3.10–3.14, pure-NumPy wheel isolation, unpacked sdist verification, ruff lint, and parallel 36-notebook execution) and `.github/workflows/book.yml` (Actions v6, Node 22, Pages v4).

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
