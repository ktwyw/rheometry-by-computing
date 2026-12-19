<div align="center">

# Rheometry by Computing

**What a rheometer really measures, and how working equations and corrections behave in practice — learned by computing in 36 executed Jupyter notebooks.**

[![tests](https://github.com/ktwyw/rheometry-by-computing/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/rheometry-by-computing/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/rheometry-by-computing/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/rheometry-by-computing/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)
[![executed notebooks](https://img.shields.io/badge/executed%20notebooks-36-orange)](#whats-inside)
[![code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)

<a href="docs/images/rotor_inertia_ringing.gif"><img src="docs/images/rotor_inertia_ringing.gif" width="820" alt="Controlled-stress rotor inertia creating a fake thixotropic loop on a 5 mPa s Newtonian oil that collapses under inertia correction, alongside viscoelastic creep ringing"></a>

<p><em>Part IV in motion (Chapter 17): on a controlled-stress rheometer with inertia time t<sub>I</sub> = 1.57 s, a stress ramp on a Newtonian 5 mPa·s oil draws a wide fake thixotropic loop (left, crimson) that collapses flat onto the true Newtonian line once rotor acceleration I θ̈ is subtracted (cobalt); on a viscoelastic gel, the same rotor inertia drives damped creep ringing whose frequency ω<sub>*</sub> and decrement Δ recover G′ and G″ directly (right) (<code>scripts/make_animations.py</code>).</em></p>

</div>

A rheometer records torques, forces, pressures, and displacements; viscosities, normal stress differences, and dynamic moduli are computed from them with working equations that assume an ideal flow and an ideal instrument. This book teaches rheological measurement by deriving those equations and their corrections, computing them with **`rheometrics`** (a compact Python package whose 20-module core requires **NumPy alone**), and checking every single model against an independent reference solution. All **18 chapters** and **18 worked-solution notebooks** (72 exercises) are stored executed with high-resolution Josey et al. (2024) figures, paired with [Notation](docs/notation.md), [Independent checks of textbook statements](docs/errata_check.md), and [References](docs/references.md).

> **Based on.** This project is based primarily on Professor Christopher W. Macosko's classic textbook *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York, 1994; ISBN 978-0-471-18575-8; [author's page](https://macosko.cems.umn.edu/macosko-textbooks), [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758)). The 18 chapters follow its four rheometry chapters (Chapters 5–8: drag flows, pressure-driven and free-surface flows, extensional rheometry, and rheometer design) and are meant to be read alongside the textbook. No text, figure, or table of the book is reproduced; all derivations, code, and figures were written independently for this repository, which is not affiliated with or endorsed by Professor Macosko or the publisher.

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/rheometry-by-computing.git
cd rheometry-by-computing
pip install -e ".[notebooks]"
jupyter lab notebooks/part1_drag_flows/01_falling_ball.ipynb
```

Or browse all 36 executed notebooks directly on the [live Jupyter Book site](https://ktwyw.github.io/rheometry-by-computing/), or launch any chapter in Google Colab via its top-of-page badge.

## Status

Complete (release `1.2.1`): all 18 chapter notebooks and 18 worked-solution notebooks (72 exercises) are executed in fresh kernels at 180 DPI and verified against independent analytical, numerical Stokes, finite-difference, finite-volume, sparse 2-D Reynolds, and Monte Carlo checks.

## What the checks show

[<img src="docs/images/ch01_fig3.png" width="720" alt="Chapter 1 verification checks: wall factor against Stokes MFS, exact Faddeeva start-up against Talbot inversion, product-integration convergence, and inertia expansions">](docs/images/ch01_fig3.png)

*Chapter 1 verification suite: Haberman–Sayre wall factor against axisymmetric Stokes MFS, exact Faddeeva start-up against Talbot Laplace inversion, first-order product-integration convergence, and Oseen versus Chester–Breach inertia factors.*

| Check | Model / Formula | Independent Reference | Agreement |
|---|---|---|---|
| Ch. 1: falling ball | Haberman–Sayre Eq. (1.12); exact Faddeeva start-up Eq. (1.21) | axisymmetric Stokes MFS; fixed Talbot Laplace inversion | ≤ 0.02% for $\lambda \le 0.3$ (cutoff λ ≤ 0.5); $1.6\times 10^{-8}$ start-up |
| Ch. 2: sliding plate & needle | Fourier start-up Eq. (2.6); long-cylinder drag Eq. (2.26) | image sum & FD; axisymmetric Stokes MFS for finite needles | $4\times 10^{-16}$ start-up; drag/length within 0.01%; end $+1.33~d$ at $\kappa=0.12$ |
| Ch. 3: concentric cylinders | Krieger–Elrod Eq. (3.13) & sum Eq. (3.12); flat-bottom bob | synthetic Ellis round trip; 2-D swirling FD vs Bessel series | sum within 0.4% (O(h²)); deep-cup end $0.21~R_i$ at $\kappa=0.8$ |
| Ch. 4: Couette limits | Taylor stability; eccentric lubrication; exact heating Eq. (4.16) | thermal convection limit $1707.76$; 2-D Stokes; tridiagonal Newton | $1707.76$ exact; narrow-gap $\mathrm{Ta}_c = 1695$; heating $1.4\times 10^{-6}$ |
| Ch. 5: cone and plate | exact angle function Eq. (5.7); inertial secondary flow Eq. (5.12) | Gauss quadratures; finite-difference secondary-flow solver | $2.3\times 10^{-13}$ angle function; $5\times 10^{-6}$ (O(h²)) inertial thrust $0.075\pi\rho\Omega^2 R^4$ |
| Ch. 6: parallel disks | rim-stress slope Eq. (6.4) & $0.76~\dot\gamma_R$; drowned rim | synthetic Ellis round trip; 2-D swirling FD with extrapolation | slope 0.08% (O(h²)); single point 1.2%; extra radius $0.44~h$ |
| Ch. 7: capillary | Weissenberg–Rabinowitsch; Bagley/Mooney; developed heating | closed-form Ellis melt; finite volumes & Graetz–Nahme marching | slope 0.09%; developed heating $2\times 10^{-5}$; realistic die $\sim\frac{1}{3}$ developed loss |
| Ch. 8: slit rheometer | lost width $c(n)H$; exponential $p(\ell)$ & exit pressure | rectangular-duct series (n = 1) & power-law FV; noisy synthetic profiles | FV $2\times 10^{-4}$ (O(h²)); $c = 0.63, 1.00, 1.55$ (n = 1, 0.5, 0.3) |
| Ch. 9: annulus & squeeze | narrow-gap annulus; general squeeze inversion Eq. (9.14) | closed Newtonian & power-law annulus; RK4 synthetic Ellis run | annulus 0.08% at $\kappa = 0.8$; squeeze flow curve within 0.02% over 3 decades |
| Ch. 10: six-instrument comparison | corrected reductions of Ch. 3–9 & accessible rate windows | forward models of all 6 geometries on one synthetic Ellis melt | collapse within 0.25% (cone & plate 0.5%); Newtonian spreads 19% |
| Ch. 11: free surfaces & MI | tilted-trough $N_2$ with surface tension; jet & melt index | exact quadratic-forcing bulge; momentum quadrature; round trip | $1.5\times 10^{-5}$ (O(h²)); contraction $\sqrt{3}/2 = 0.866$ |
| Ch. 12: uniaxial filament | multi-slice defect filament; UCM stress growth | closed Newtonian slice solution; analytical UCM growth | $6\times 10^{-8}$ (O(h⁴)); Newtonian break $\varepsilon_b = \ln(1/a)$; UCM arrests for $\mathrm{Wi} > 1/2$ |
| Ch. 13: lubricated squeezing | plug-on-thin-films (Λ/12, exp(−ε)); UCM biaxial | creeping three-layer similarity flow; Stefan & free-sliding limits | excess force within 1.5% (1% film); Stefan $1 + 4L^2/(3R^2)$ to 6 digits |
| Ch. 14: extensional indexers | spun Newtonian/UCM fibres; Cogswell & Binding funnels | closed Newtonian fibre; Sampson orifice dissipation $3/2$; numerical min | dissipation $1.49999999$ vs $3/2$; funnels +39% / +60% above exact orifice |
| Ch. 15: torque transducer | damped torsion bar; compliant Maxwell relaxation & growth | full ODE integration with inertia, solvent & 5 ms rise | $G/(1+\kappa)$ and $\lambda(1+\kappa)$ within 0.8%; torque integral $2\times 10^{-5}$ |
| Ch. 16: normal force & gap | cone squeezing resistance $6\pi\eta R/\beta^3$; tilted-plate torque | Stefan's law; RK4 nonlinear gap; sparse 2-D Reynolds solver | resistance $10^{-7}$; tilt pressure 0.4%, torque $5\times 10^{-5}$ at $e = 0.1$ |
| Ch. 17: rotor inertia | Newtonian loop & $I\ddot\theta$ cure; creep ringing moduli | closed step/ramp/ringing; coupled liquid-inertia diffusion PDE | ringing recovers $G' = 50.00~\mathrm{Pa}$; liquid adds $I_f/3$ within 0.02% |
| Ch. 18: signals to $G', G''$ | $N$-cycle correlation; compliance/inertia cures; $G(t)\leftrightarrow G^\ast(\omega)$ | Monte Carlo noise; Ch. 15 & 17 time-domain runs; 4-mode Maxwell | phase scatter $s\sqrt{2/n}$ (6%); corrected $G^\ast$ within $2\times 10^{-5}$; transform $7\times 10^{-5}$ |

Independent derivations and numerical checks of selected statements from Macosko (1994) are catalogued in [docs/errata_check.md](docs/errata_check.md).

## Physics in motion

<p align="center">
<a href="docs/images/falling_ball_basset.gif"><img src="docs/images/falling_ball_basset.gif" width="820" alt="Falling steel sphere comparing added-mass start-up against exact Basset history force and growing vorticity diffusion halo"></a>
</p>

<p align="center"><em>Part I (Chapter 1): a 2 mm steel sphere released in viscous oil (η = 50 mPa·s) lags far behind exponential added-mass start-up because diffusing vorticity (warm halo, left) drives an algebraic t<sup>−1/2</sup> Basset history force (<code>ref.basset_exact</code>), leaving a +8.4% early-read viscosity bias even at t = 30τ (right) (<code>scripts/make_animations.py</code>).</em></p>

<p align="center">
<a href="docs/images/filament_necking_hardening.gif"><img src="docs/images/filament_necking_hardening.gif" width="820" alt="2D axisymmetric 1 percent defect filament stretching from Hencky strain 0 to 5.5 showing Newtonian pinch-off versus UCM Maxwell strain-hardening arrest"></a>
</p>

<p align="center"><em>Part III (Chapter 12): stretching a 41-slice filament with a 1% central area deficit (<code>ex.simulate_slices</code>). A Newtonian thread necks to pinch-off at ε<sub>b</sub> = ln(1/0.01) = 4.61 (top left, crimson), whereas an upper-convected Maxwell thread above Wi = 1/2 strain-hardens inside the thinner slice and arrests the defect (bottom left, cobalt) (<code>scripts/make_animations.py</code>).</em></p>

## Gallery

All gallery panels are extracted directly from the executed 180-DPI chapter notebooks (`scripts/make_gallery.py`, one representative figure per chapter; all 19 curated gallery PNGs live in [`docs/images/`](docs/images)).

<table align="center">
<tbody>
<tr>
  <td align="center"><a href="docs/images/ch01_fig2.png"><img src="docs/images/ch01_fig2.png" width="400" alt="Ch. 1 falling-ball start-up and ball-diameter error budget"></a><br><sub>Ch. 1: falling-ball Basset start-up &amp; error budget</sub></td>
  <td align="center"><a href="docs/images/ch02_fig2.png"><img src="docs/images/ch02_fig2.png" width="400" alt="Ch. 2 falling-cylinder velocity profile and drag coefficient"></a><br><sub>Ch. 2: falling-cylinder profile &amp; drag coefficient</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch03_fig1.png"><img src="docs/images/ch03_fig1.png" width="400" alt="Ch. 3 Couette bob shear-rate reductions on an Ellis liquid"></a><br><sub>Ch. 3: Couette wide-gap shear-rate reductions</sub></td>
  <td align="center"><a href="docs/images/ch04_fig1.png"><img src="docs/images/ch04_fig1.png" width="400" alt="Ch. 4 Taylor vortex critical threshold and eccentric Couette torques"></a><br><sub>Ch. 4: Taylor vortex onset &amp; cylinder eccentricity</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch05_fig1.png"><img src="docs/images/ch05_fig1.png" width="400" alt="Ch. 5 cone-and-plate finite-angle deviations and inertial secondary recirculation profile"></a><br><sub>Ch. 5: cone-and-plate angle deviations &amp; secondary flow</sub></td>
  <td align="center"><a href="docs/images/ch06_fig1.png"><img src="docs/images/ch06_fig1.png" width="400" alt="Ch. 6 parallel-disk rim reduction and two-gap wall slip"></a><br><sub>Ch. 6: parallel-disk rim stress &amp; wall slip</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch07_fig2.png"><img src="docs/images/ch07_fig2.png" width="400" alt="Ch. 7 capillary Bagley plot and Graetz-Nahme viscous heating"></a><br><sub>Ch. 7: capillary Bagley plot &amp; viscous heating</sub></td>
  <td align="center"><a href="docs/images/ch08_fig2.png"><img src="docs/images/ch08_fig2.png" width="400" alt="Ch. 8 slit pressure curvature and extrapolated exit pressure"></a><br><sub>Ch. 8: slit pressure curvature &amp; exit-pressure bias</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch09_fig2.png"><img src="docs/images/ch09_fig2.png" width="400" alt="Ch. 9 squeezing flow gap thinning and recovered Ellis flow curve"></a><br><sub>Ch. 9: squeezing flow &amp; flow-curve inversion</sub></td>
  <td align="center"><a href="docs/images/ch10_fig3.png"><img src="docs/images/ch10_fig3.png" width="400" alt="Ch. 10 six shear rheometers collapsing onto one flow curve across five decades"></a><br><sub>Ch. 10: six shear rheometers collapsed onto one curve</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch11_fig1.png"><img src="docs/images/ch11_fig1.png" width="400" alt="Ch. 11 tilted trough bulge and N2 recovery with surface tension"></a><br><sub>Ch. 11: tilted-trough bulge &amp; <i>N</i><sub>2</sub> recovery</sub></td>
  <td align="center"><a href="docs/images/ch12_fig1.png"><img src="docs/images/ch12_fig1.png" width="400" alt="Ch. 12 uniaxial UCM extensional viscosity growth and coil-stretch divergence"></a><br><sub>Ch. 12: UCM extensional growth &amp; coil-stretch onset</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch13_fig2.png"><img src="docs/images/ch13_fig2.png" width="400" alt="Ch. 13 lubricated squeezing creep and loss of lubrication"></a><br><sub>Ch. 13: lubricated squeezing &amp; film breakdown</sub></td>
  <td align="center"><a href="docs/images/ch14_fig2.png"><img src="docs/images/ch14_fig2.png" width="400" alt="Ch. 14 converging-flow funnels and extensional viscosity recovery"></a><br><sub>Ch. 14: converging funnels &amp; Cogswell/Binding index</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch15_fig2.png"><img src="docs/images/ch15_fig2.png" width="400" alt="Ch. 15 compliant torque transducer distorting Maxwell relaxation and growth"></a><br><sub>Ch. 15: torsion-bar compliance in relaxation &amp; growth</sub></td>
  <td align="center"><a href="docs/images/ch16_fig1.png"><img src="docs/images/ch16_fig1.png" width="400" alt="Ch. 16 normal-force response time across three cone angles"></a><br><sub>Ch. 16: normal-force lag across cone angles</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch17_fig2.png"><img src="docs/images/ch17_fig2.png" width="400" alt="Ch. 17 inertia-corrected stress loop and viscoelastic creep ringing"></a><br><sub>Ch. 17: rotor inertia cure &amp; creep ringing</sub></td>
  <td align="center"><a href="docs/images/ch18_fig2.png"><img src="docs/images/ch18_fig2.png" width="400" alt="Ch. 18 raw versus instrument-corrected dynamic moduli G' and G''"></a><br><sub>Ch. 18: raw vs corrected <i>G</i>′ and <i>G</i>″ on both instruments</sub></td>
</tr>
</tbody>
</table>

## Installation

Requires Python 3.10 or later.

```bash
pip install -e .               # pure-NumPy core package only
pip install -e ".[notebooks]"  # plus SciPy, Matplotlib, Pillow, and JupyterLab execution tools
pip install -e ".[dev]"        # plus pytest, ruff, and notebook validation tools
pip install -e ".[book]"       # plus Jupyter Book 2 (MyST)
pytest -q
```

## Quick start

```python
from rheometrics import falling_ball as fb, rotor as ro

# Falling-ball forward and inverse balance (3 mm steel sphere, 25 mm tube)
U = fb.terminal_velocity(3e-3, 7800, 900, 1.0, D=25e-3)
eta = fb.viscosity_from_fall(3e-3, 7800, 900, U, D=25e-3)

# Controlled-stress rotor inertia time for 60 mm disks, 0.5 mm gap, 5 mPa s oil
t_I = ro.inertia_time(2.0e-5, ro.disk_factor(30e-3, 0.5e-3) * 5e-3)
print(f"eta = {eta:.4f} Pa s | rotor inertia time t_I = {t_I:.2f} s")
```

## What's inside

**Part I — Drag Flows**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [01. The falling ball](notebooks/part1_drag_flows/01_falling_ball.ipynb) | Stokes's law, wall & inertia factors, added mass and Basset history force | axisymmetric Stokes MFS, exact sphere solution, Talbot Laplace inversion |
| [02. Sliding plate & falling cylinder](notebooks/part1_drag_flows/02_sliding_plate_falling_cylinder.ipynb) | start-up diffusion, gap-loading limit in oscillation, closed-tube needle drag | image sum, finite differences, time simulation, axisymmetric Stokes MFS |
| [03. Concentric cylinders](notebooks/part1_drag_flows/03_concentric_cylinders.ipynb) | wide-gap shear-rate reductions (Krieger–Elrod, series), bob end effect | synthetic Ellis round trip, exact Bessel series, grid convergence |
| [04. Couette limits](notebooks/part1_drag_flows/04_couette_limits.ipynb) | centrifugal pressure, Taylor vortices, eccentric cylinders, viscous heating | convection threshold $1707.76$, 2-D Stokes MFS, tridiagonal Newton FD |
| [05. The cone and plate](notebooks/part1_drag_flows/05_cone_and_plate.ipynb) | finite-angle stress & rate, inertial secondary flow & $N_1$ sign, gap offset | Gauss quadratures, finite-difference secondary-flow solver |
| [06. Parallel disks](notebooks/part1_drag_flows/06_parallel_disks.ipynb) | rim-stress derivative, $0.76~\dot\gamma_R$ rule, two-gap wall slip, drowned rim | synthetic Ellis round trip, 2-D swirling FD with Richardson extrapolation |

**Part II — Pressure-Driven & Free-Surface Flows**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [07. The capillary rheometer](notebooks/part2_pressure_flows/07_capillary.ipynb) | Weissenberg–Rabinowitsch, Mooney slip, Bagley ends, pressure & heating | closed-form Ellis melt, finite volumes, Graetz–Nahme energy balance |
| [08. The slit rheometer](notebooks/part2_pressure_flows/08_slit.ipynb) | duct side walls & lost width, pressure curvature, exit & hole pressures | rectangular-duct series, 2-D power-law FV, synthetic noisy profiles |
| [09. Annular & squeezing flows](notebooks/part2_pressure_flows/09_annular_squeeze.ipynb) | axial annulus & $N_2$ pressure difference, Stefan & general squeeze inversion | closed Newtonian/power-law solutions, quadrature, RK4 synthetic run |
| [10. Comparing the shear methods](notebooks/part2_pressure_flows/10_comparison.ipynb) | Newtonian biases across all six geometries, operating shear-rate windows | forward models of all six shear geometries on one synthetic melt |
| [11. Free surfaces & indexers](notebooks/part2_pressure_flows/11_free_surfaces.ipynb) | tilted-trough $N_2$ with surface tension, jet contraction/swell, melt index | exact quadratic-forcing bulge, round trip, momentum quadrature |

**Part III — Extensional Flows**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [12. Pulling a filament](notebooks/part3_extension/12_filament.ipynb) | uniaxial kinematics, UCM stress growth, surface tension/weight, slice necking | closed Newtonian defect breakup, analytical UCM growth |
| [13. Squeezing with lubricated plates](notebooks/part3_extension/13_biaxial.ipynb) | equibiaxial UCM extension, lubricant film thinning & shear-number limit | three-layer creeping similarity flow, Stefan & free-sliding limits |
| [14. Extensional indexers](notebooks/part3_extension/14_indexers.ipynb) | Newtonian/UCM fibre spinning, Cogswell/Binding funnels, opposed nozzles, bubbles | closed Newtonian fibre, exact Sampson orifice dissipation, numerical min |

**Part IV — The Instrument & Signals**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [15. The torque transducer](notebooks/part4_instrument/15_transducer.ipynb) | torsion-bar oscillator, ringing vs creep, compliance factor $\kappa = S/K$ | closed free response, full ODE integration with inertia & finite rise |
| [16. Normal force & the gap](notebooks/part4_instrument/16_normal_force.ipynb) | cone squeezing resistance, thermal & runout drift, cone offset & plate tilt | Stefan's law, RK4 nonlinear gap, sparse 2-D Reynolds solver |
| [17. Controlled stress: rotor inertia](notebooks/part4_instrument/17_rotor.ipynb) | rotor inertia time $t_I$, fake thixotropic loop & cure, creep ringing, liquid $I_f/3$ | closed responses vs RK4, modulus recovery, liquid-inertia diffusion PDE |
| [18. From signals to G′ and G″](notebooks/part4_instrument/18_signals.ipynb) | $N$-cycle correlation, noise/harmonic rejection, instrument cures, $G(t)\leftrightarrow G^\ast$ | Monte Carlo noise, Ch. 15 & 17 time-domain runs, 4-mode Maxwell |

Executed worked solutions (72 exercises): [01](solutions/part1_drag_flows/01_solutions.ipynb) · [02](solutions/part1_drag_flows/02_solutions.ipynb) · [03](solutions/part1_drag_flows/03_solutions.ipynb) · [04](solutions/part1_drag_flows/04_solutions.ipynb) · [05](solutions/part1_drag_flows/05_solutions.ipynb) · [06](solutions/part1_drag_flows/06_solutions.ipynb) · [07](solutions/part2_pressure_flows/07_solutions.ipynb) · [08](solutions/part2_pressure_flows/08_solutions.ipynb) · [09](solutions/part2_pressure_flows/09_solutions.ipynb) · [10](solutions/part2_pressure_flows/10_solutions.ipynb) · [11](solutions/part2_pressure_flows/11_solutions.ipynb) · [12](solutions/part3_extension/12_solutions.ipynb) · [13](solutions/part3_extension/13_solutions.ipynb) · [14](solutions/part3_extension/14_solutions.ipynb) · [15](solutions/part4_instrument/15_solutions.ipynb) · [16](solutions/part4_instrument/16_solutions.ipynb) · [17](solutions/part4_instrument/17_solutions.ipynb) · [18](solutions/part4_instrument/18_solutions.ipynb).

## The package (`rheometrics`)

All 20 core modules depend on **NumPy alone** (verified in CI by an isolated pure-NumPy wheel job); SciPy is imported only by `rheometrics.reference`, and Matplotlib only by `rheometrics.plotting`.

| Group | Modules | Purpose |
|---|---|---|
| **Part I — Drag flows** | `falling_ball`, `sliding_plate`, `falling_cylinder`, `couette`, `couette_limits`, `cone_plate`, `parallel_disks` | Stokes wall/inertia/Basset fall, gap-loading diffusion, Couette reductions/Taylor/eccentricity/heating, cone-plate & disk reductions/slip/rims |
| **Part II — Pressure & free surfaces** | `capillary`, `slit`, `annulus`, `squeeze`, `compare`, `free_surface` | Capillary/slit reductions, Mooney/Bagley fits, duct lost width, axial annulus, squeeze inversion, 6-geometry windows, tilted trough, die swell, MI |
| **Part III — Extension** | `extension`, `biaxial`, `indexers` | Uniaxial & biaxial UCM growth/steady limits, multi-slice filament necking, 2-layer lubricated squeezing, fibre spinning, funnels, Sampson orifice, bubble collapse |
| **Part IV — Instrument & signals** | `transducer`, `normalforce`, `rotor`, `signals` | Torsion-bar compliance & inertia, axial squeezing & tilt, controlled-stress rotor loops & creep ringing, correlation, complex-modulus cures, $G(t)\leftrightarrow G^\ast(\omega)$ |
| **Independent checks (SciPy)** | `reference` | Faddeeva & Talbot start-up, axisymmetric/2-D Stokes MFS, swirling FD, banded Taylor stability, tridiagonal Newton heating, power-law duct FV, sparse 2-D Reynolds tilt, liquid-inertia PDE |
| **Visual styling (Matplotlib)** | `plotting` | Boxed 1.0 pt axes, 4-side inward ticks, smart `panel_label`, `slope_triangle`, `figure`, and the 14-stop `josey2024` / `josey2024_r` colormap (Josey et al., *Nature* 636, 635–639, 2024) |

## Repository layout

```text
rheometrics/          20 pure-NumPy core modules + reference.py (SciPy) + plotting.py (Matplotlib)
notebooks/part1..4/   18 executed chapter notebooks (180 DPI, Colab-ready)
solutions/part1..4/   18 executed worked-solution notebooks (72 exercises)
tests/                pytest chapter, regression, pure-NumPy isolation, and notebook hygiene suites
scripts/              180-DPI gallery extractor (make_gallery.py) & 3-GIF generator (make_animations.py)
docs/                 MyST intro, notation dictionary, independent checks of Macosko (1994), verified references, images
.github/workflows/    3-OS x Python 3.10-3.14 CI, pure-NumPy wheel/sdist gates, lint, notebooks & Pages
myst.yml              Jupyter Book 2 configuration
```

## Companion books

**Rheology & Polymer Fluid Mechanics Series**

| Repository | Focus |
|---|---|
| [computational-rheology-fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals) | *Computational Rheology Trilogy, Vol. I* — constitutive laws, channel flows, linear viscoelastic memory, Prony identifiability, and inverse checks |
| [computational-rheology-applied](https://github.com/ktwyw/computational-rheology-applied) | *Computational Rheology Trilogy, Vol. II* — frame-indifferent tensor models, Brownian dynamics, shear banding, yield-stress ADMM, log-conformation viscoelastic flow, and suspensions |
| [computational-rheology-advanced](https://github.com/ktwyw/computational-rheology-advanced) | *Computational Rheology Trilogy, Vol. III* — viscoelastic PDEs, mixed & spectral elements, curvilinear benchmarks, and mesoscopic melts |
| [rheology-constitutive-laws](https://github.com/ktwyw/rheology-constitutive-laws) | Stress, finite deformation, elastic solids, viscous & yield-stress liquids, and linear & nonlinear viscoelastic constitutive laws across 16 chapters (following Macosko, 1994, Ch. 1–4) |
| **rheometry-by-computing** *(this repo)* | Rheological measurement, working equations, corrections, instrument dynamics, and signal analysis across 18 chapters (following Macosko, 1994, Ch. 5–8) |
| [rheology-complex-fluids](https://github.com/ktwyw/rheology-complex-fluids) | Microstructural rheology of dilute & concentrated suspensions, emulsions, colloids, fractal gels, polymer solutions, and entangled melts across 16 chapters (following Macosko, 1994, Ch. 10–11) |

**Polymer processing & scientific computing companions**

- [sheet-die-design](https://github.com/ktwyw/sheet-die-design) · [screw-extrusion](https://github.com/ktwyw/screw-extrusion) · [melt-printing](https://github.com/ktwyw/melt-printing): learning polymer extrusion and filament printing by computing.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational methods in soft matter.
- [engbayesopt](https://github.com/ktwyw/engbayesopt): Bayesian optimization for engineering design and scientific discovery.

## Scope and limitations

- **Part I (Drag flows):** Steady Newtonian and GNF/Ellis liquids in ideal geometries with single-effect corrections (λ ≤ 0.5, Re ≤ 1, creeping end/edge solvers, isothermal or one-wall-adiabatic plane-shear heating); elastic instabilities, rod climbing, and edge fracture are not modelled.
- **Part II (Pressure & free surfaces):** Fully developed incompressible flows with exponential pressure/temperature viscosity laws, narrow-gap annulus & lubrication squeezing, and small-bulge troughs; melt fracture, compressibility, and direct hole-pressure CFD are outside scope.
- **Part III (Extension):** Uniform or thin-filament kinematics with Newtonian and single-mode UCM liquids (unbounded strain hardening above Wi = 1/2), creeping two-layer lubricated squeezing, and power-law converging funnels; air drag, non-isothermal cooling, and finite-extensibility constitutive laws are left to the *Computational Rheology* trilogy.
- **Part IV (Instrument & signals):** Linear passive torsion bars, small-gap axial squeezing, frictionless controlled-stress rotors, and white-noise sinusoidal signals on discrete Maxwell spectra; active force-rebalance servo loops, nonlinear LAOS harmonics, and spectrum regularization are outside scope (see Trilogy Volumes I–III).

## Roadmap

The 18-chapter core book and its 72 worked solutions are complete, and together with [rheology-constitutive-laws](https://github.com/ktwyw/rheology-constitutive-laws), [rheology-complex-fluids](https://github.com/ktwyw/rheology-complex-fluids), and the [Computational Rheology Trilogy](https://github.com/ktwyw/computational-rheology-fundamentals) (Volumes I–III) form a unified computational curriculum across constitutive laws, rheological measurement, complex-fluid microstructure, and viscoelastic continuum mechanics. Possible future additions to `rheometry-by-computing` include:

- Published experimental benchmark datasets (e.g., NIST SRM 2490/2491 and IUPAC LDPE melt series) run through the exact reduction pipelines of Chapters 3–18.
- Large-amplitude oscillatory shear (LAOS) harmonics and Fourier-transform rheometry extending Chapter 18's correlator.
- Elastic edge-fracture criteria and Tanner–Keentok critical stress limits complementing the shear-rate windows of Chapter 10.

Corrections, additional textbook checks, and suggestions are welcome through the [issue tracker](https://github.com/ktwyw/rheometry-by-computing/issues).

## Author

Yanwei Wang · Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[yanwei.wang@nu.edu.kz](mailto:yanwei.wang@nu.edu.kz) · [NU Research Portal](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or `rheometrics` in teaching or research, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{wang2026rheometry,
  author  = {Wang, Yanwei},
  title   = {Rheometry by Computing},
  version = {1.2.1},
  year    = {2026},
  url     = {https://github.com/ktwyw/rheometry-by-computing}
}
```

## License

- **Code (`rheometrics/`, `tests/`, `scripts/`, notebook code cells):** [MIT License](LICENSE).
- **Text, figures, animations, and notebook outputs:** [CC BY 4.0](DATA_LICENSE.md). See [DATA_LICENSE.md](DATA_LICENSE.md) for third-party attribution (including the colormap adapted from Josey et al., *Nature* 636, 635–639, 2024).
