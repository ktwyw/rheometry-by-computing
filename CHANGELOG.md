# Changelog

## 1.2.2 (2026-12-20)

Fourth-pass numerical asymptotics, complete CrossRef DOI bibliography, MyST equation/sidebar polish, and Macosko trilogy parity release.

- **Controlled-stress rotor, transducer & Ellis asymptotics (`rheometrics.rotor`, `transducer`, `couette`, `capillary`, `slit`, `cone_plate`, `plotting`):** eliminated `ZeroDivisionError` at $k = 0$ and 202% weak-spring / short-time cancellation in `rotor.creep_kelvin_voigt` via a 16-term short-time Taylor recurrence and $\phi_1$-difference overdamped evaluation; reformulated `rotor.step_velocity`, `step_angle`, and `loop_velocity` via $\phi_1$ and $\phi_2$ Boltzmann superposition so weak and zero damping $b \ge 0$ never cancel or divide by zero; preserved odd sign symmetry for negative shear stresses in `couette.ellis_rate`, `capillary.ellis_apparent_rate`, and `slit.ellis_apparent_rate`; lowered `cone_plate.torque_ratio_gap_error` series crossover to $\delta > 2$ (60 terms, matching `normalforce.gap_offset_factor`); wired `rheometrics._validation` across `rotor`, `transducer`, and `plotting` (fixing `transducer.settling_time` zero-divide warnings); and added explicit pure-white facecolors in `plotting.use_style()`.
- **Complete CrossRef DOIs, figures, MyST equations & trilogy parity (`docs/references.md`, `notebooks/`, `solutions/`, `myst.yml`, `tests/`):** backfilled verified CrossRef DOIs across all journal articles in `docs/references.md` and chapter `Suggested references` sections (with URL-encoded Elsevier `10.1016` parentheses); cleared the `(a)` panel-label collision in Chapter 3 (`ch03_fig1`), added explicit uncorrected vs. corrected legend keys in Chapter 10 (`ch10_fig3`), and added the $\beta^{-3}$ power-law `slope_triangle` in Chapter 16 (`ch16_fig1`); wrapped the 12 remaining wide display equations under 480 px; repaired 10 notebook GFM inline-math tokens (`Pa$^{-1}$`, `%`-in-`$`, `)_`) and enabled notebook-level GFM checks in `tests/test_notebooks.py`; shortened `myst.yml` sidebar titles to clean single-line Title Case; and standardized author contact metadata across all three Macosko companion volumes.

## 1.2.1 (2026-12-18)

Third-pass MyST rendering, numerical asymptotics, and companion-ecosystem parity release synchronizing `rheometry-by-computing` with `rheology-complex-fluids`.

### MyST Book rendering, DOI links & scholarly tone
- **Display-equation alignment & tag visibility:** Wrapped all wide multi-column `\qquad` and prose-bearing display equations across the 36 notebooks into `\begin{aligned} ... \end{aligned}` blocks and adjusted `docs/custom.css` (`3.25em` symmetric tag reserve), eliminating horizontal scrollbars and right-hand `(X.Y)` equation-tag clipping in MyST's article column.
- **Explicit `DOI:` links & duplicate-bibliography suppression:** Formatted all 106 bare `https://doi.org/...` links across `docs/references.md`, `DATA_LICENSE.md`, and all 18 chapter `Suggested references` sections as explicit `[DOI: 10.xxxx/...](https://doi.org/10.xxxx/...)` links (with URL-encoded parentheses on Elsevier DOIs) and suppressed MyST's redundant auto-generated `.myst-bibliography` footer.
- **Ecosystem parity & collegial headings:** Added bidirectional companion links to `rheology-complex-fluids` in `README.md` and `docs/intro.md`, standardized all 18 chapter diagnostic headings from `What to trust` to `Scope and validity`, refined remaining colloquial phrasing, and made `docs/*.md` GFM inline-math clean on GitHub.

### Numerical asymptotics, validation & test coverage (`rheometrics`)
- **Asymptotic & bracket hardening:** Tightened the initial upper bisection bracket in `couette.ellis_stress`, `capillary.ellis_wall_stress`, and `slit.ellis_wall_stress` using the power-law bound to eliminate `float64` overflow at large Ellis exponents $\alpha$; validated finite non-negative `end_correction` callbacks in `free_surface.melt_index_flow_rate`; added a cancellation-free $\sqrt{t}$ series and smooth Cauchy contour residue evaluation near $\Delta = a^2 - 4b \to 0$ (with lazy `wofz` import) in `reference.basset_exact`; resolved the removable $0/0$ orifice-rim limit in `indexers.sampson_speed`; unified $\omega = 0$ and $\omega \to 0^+$ viscoelastic-solid plateau detection in `signals.moduli_from_relaxation`; raised `couette_limits._log_sinh_over_c` Taylor crossover to $c < 0.05$ with the $c^6 / 2835$ Bernoulli term; guarded $\delta \in \{0, \pi/2\}$ in `signals.modulus_errors` and $S_{\mathrm{raw}} = K$ in `strain_controlled_correct`; aligned `rotor.simulate` RK4 substep density with `transducer.simulate`; and supported array `Na_rim` in `couette_limits.heating_torque_ratio`.
- **Validation, CI & coverage:** Wired `rheometrics._validation` across `falling_ball`, `normalforce`, `indexers`, `biaxial`, and `signals`; added `OPENBLAS_NUM_THREADS: "1"` across CI test steps; and added direct unit tests for `couette.stress`, `cone_plate.reynolds_number`, `squeeze.reynolds_number`, and open-tube/finite-needle `falling_cylinder` modes.

## 1.2.0 (2026-12-17)

Second-pass flagship polish release closing subtle numerical edge cases, aligning scientific/editorial prose and scholarly tone, tightening figure and animation aesthetics, curating the gallery, and bringing CI and companion-series parity to *Computational Rheology* trilogy standards.

### Core numerics, solvers & validation (`rheometrics`)
- **8 critical numerical & solver fixes:** Added Maxwell sample stiffness $C/\lambda$ to the RK4 stability budget in `transducer.simulate`; eliminated $O((1-\kappa)^{-2})$ cancellation in narrow-gap `falling_cylinder.velocity_profile(..., closed=True)`; replaced double-cancelling `free_surface.trough_bulge_quadratic_exact` with a cancellation-free small $u$ series; added Newton step damping, continuation, and strict `0 < zeta_start < zeta_end` validation in `reference.py` heating solvers (`heating_numerical`, `capillary_heating_numerical`, `capillary_heating_developing`); fixed SI-unit bisection tolerance floors (`max(hi, 1e-300)`) and $\tau_w = 0$ Ellis guards (`extension`, `capillary`, `slit`, `free_surface`); eliminated small $t$ cancellation and sign flips via Taylor series and `-np.expm1` (`rotor`, `signals`, `transducer`); fixed large $\omega\lambda$ overflow in `signals.maxwell_moduli`; moved `squeeze.power_law_thickness` into log-space to prevent small $H_0$ or small $n$ `OverflowError`.
- **Precision, memory & validation hardening:** Added pure-stdlib `math.erfc` short-time image series in `sliding_plate.startup_velocity` and removed artificial `700.0` clips (`sliding_plate`, `reference`); used `_phi1` in near-critical overdamped `transducer.free_twist` and `rotor.creep_kelvin_voigt`; chunked `reference.wall_factor_numerical` to remove an 800 MB peak memory spike at $\lambda = 0.9$; eliminated the two remaining `-0.00` formatting leaks (`biaxial.two_layer_squeeze`/`biaxial_strain` and `couette.rate_power_law` at `n = 1`); fixed `compare.limits` default `kappa = 0.8` consistency; removed dead `_rk4` and unified `G = 9.80665` in `indexers.py`; added centralized pure-NumPy `rheometrics._validation` and 2-D broadcasting fixes across all 11 quadrature helpers; expanded `tests/test_regressions.py` with full regression and direct API coverage.

### Notebooks, Macosko scholarly tone & reference docs
- **Scientific & pedagogical polish:** Fixed log-log viscosity interpolation, cone-and-plate error sign (`0.5% low`), Eq. (6.5) citation, and prose/stdout alignment in Chapter 10; fixed Chapter 9 Exercise 4 (`500 N run`), Chapter 4 exact viscosity table points, Chapters 1, 5, 7, 8, 14, 15, 16, 18 precision and typography notes; cleaned raw NumPy ndarray stdout formatting across Part I; backfilled 26 verified DOIs from `docs/references.md` into chapter references; added `[Back to Chapter X]` footers to Solutions 01–06 and 13–18; upgraded all 36 Cell 1 bootstraps to walk ancestor directories and install `rheometrics[notebooks]` on Colab.
- **Scholarly tone & reference docs:** Refined `docs/errata_check.md`, notebook prose, and `README.md` with respectful, collegial scholarly phrasing toward Professor Christopher W. Macosko's classic textbook (1994), fixed column-reference slips in `docs/errata_check.md`, and completed missing symbols and explicit SI units in `docs/notation.md`.

### Publication visuals, pure-white GIFs & curated gallery
- **Figure layout polish:** Cleared all remaining panel-label and legend touches across Chapters 1, 3, 4, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, restored log y-axis minor ticks in Chapters 8, 9, 11, 12, replaced non-Josey fills with `COLORS["ice"]`, and upgraded three README gallery picks (`ch05_fig1.png`, `ch10_fig3.png`, `ch12_fig1.png`).
- **Pure-white GIFs & curated `docs/images/`:** Pinned the quantized GIF white-background entry to exact `#ffffff` in `scripts/make_animations.py`, refined layout/headroom across all three animations, and streamlined `scripts/make_gallery.py` to export the exact 19 curated README PNGs verified byte-for-byte in `tests/test_notebooks.py`.

### CI & flagship series parity
- Added `isolated-numpy1` (Python 3.10 + NumPy 1.26.4 + SciPy 1.12.0), dynamic `importlib.metadata.version`, and zero-stderr notebook execution checks in `.github/workflows/tests.yml`; gated `.github/workflows/book.yml` behind a `verify` test job; added the companion Rheology & Polymer Processing series table to `README.md` and Colab/source/license links to `docs/intro.md`.

## 1.1.0 (2026-12-17)

Flagship upgrade aligning `rheometry-by-computing` with the *Computational Rheology* trilogy across numerics, solver performance, visuals, notebooks, packaging, and CI.

### Numerics, solvers & core package (`rheometrics`)
- **Critical fixes:** Replaced the dense $O(N^3)$ matrix in `reference.tilt_pressure_numerical` with a sparse CSR solver (eliminating a 5.24 GB OOM on the default $400 \times 64$ grid); added automatic series depth and power-law tail closure in `couette.rate_from_data(..., method="series")` for narrow gaps $\kappa \to 1$; fixed Tanner die-swell round-trip and sensitivity edge cases in `free_surface.py`; added isothermal $G_N \to 0$ limit in `capillary.heating_profile_developed`; guarded bounded-stress and sub-yield failure modes in `squeeze.closing_rate_general`; eliminated catastrophic narrow-gap cancellation in `falling_cylinder.pressure_number`, `annulus.newtonian_flow_number`, and `couette_limits.centrifugal_pressure`.
- **Solver speedups & edge-case hardening:** Upgraded `reference.py` with repeated-root `basset_exact` for $\rho_s/\rho_f \in \{5/8, 9/8\}$, fore-aft symmetric `needle_drag_numerical`, banded sparse-LU `taylor_marginal` with dynamic bracket expansion in `taylor_critical`, small $\kappa$ `eccentric_torques_numerical`, tridiagonal + Sherman–Morrison heating solvers (`heating_numerical`, `capillary_heating_numerical`, `slit_heating_numerical`), shear-thickening Picard under-relaxation in `duct_power_law_numerical`, and tridiagonal Crank–Nicolson `rotor_with_liquid_inertia` — cutting full test-suite runtime by more than $4\times$.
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
