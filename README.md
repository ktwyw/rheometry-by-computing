<div align="center">

# Rheometry by Computing

**What a rheometer really measures, and how far the textbook formulas can be trusted: learned by computing.**

[![tests](https://github.com/ktwyw/rheometry-by-computing/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/rheometry-by-computing/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/rheometry-by-computing/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/rheometry-by-computing/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Notebooks](https://img.shields.io/badge/notebooks-36%20executed-brightgreen.svg)](#whats-inside)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

<img src="docs/images/ch01_fig2.png" width="640" alt="Start-up of a falling ball and the choice of ball diameter">

*Chapter 1: the approach of a falling ball to its Stokes speed (left) and the errors of the viscosity against ball diameter (right). Assumed oil and steel values.*

</div>

A rheometer records torques, forces, pressures and displacements; viscosities, normal stress
differences and moduli are computed from them with formulas that assume an ideal flow and an ideal
instrument. This repository teaches the measurement of rheological properties by computing those
formulas and their corrections. Each chapter asks one question about a measurement, answers it with
one model and checks the model against something independent. It contains **Part I: 6 chapters on
drag flows** (falling ball, sliding plate, concentric cylinders, cone and plate, parallel disks),
**Part II: 5 chapters on pressure-driven and free-surface flows** (capillary, slit, annulus and
squeezing, a comparison of all shear methods on one synthetic liquid, tilted channel and extrudate
swell), **Part III: 3 chapters on extension** (filament stretching, lubricated squeezing, extensional
indexers), **Part IV: 4 chapters on the instrument** (torque transducer, normal force and gap, rotor
inertia, from signals to the dynamic moduli), **worked solutions to all 72 exercises** in
[`solutions/`](solutions), a small tested Python package (**`rheometrics`**, with NumPy as the only
dependency of its core), a [list of textbook statements that were re-derived or tested](docs/errata_check.md),
and a list of **[suggested references](docs/references.md)**. All 36 notebooks are stored executed.

> **Based on.** This project is based primarily on the textbook by Professor Christopher W. Macosko,
> *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York, 1994;
> ISBN 978-0-471-18575-8): see the [author's page on the book](https://macosko.cems.umn.edu/macosko-textbooks) and the
> [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758).
> The chapters here follow the part of the book on rheometry (its Chapters 5 to 8: shear rheometry in
> drag flows and in pressure-driven flows, extensional rheometry, and rheometer design) and are
> meant to be read with the book at hand. No text, figure or table of the book is reproduced; the
> derivations, the code and the figures were made for this repository, and any errors in them are its own. The project is independent
> and is not affiliated with or endorsed by Professor Macosko or the publisher.

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/rheometry-by-computing
cd rheometry-by-computing
pip install -e ".[book]"
jupyter lab notebooks/part1_drag_flows/01_falling_ball.ipynb
```

## Status

Version 1.0.0 is the complete book: 18 chapters with their solutions. Part I covers drag flows, Part II pressure-driven and free-surface flows, which complete the shear methods, Part III extensional flows, and Part IV the instrument and its signals.

## Why this book?

Instrument formulas are often applied without asking how far they hold. Here every correction is
derived, computed and compared with an independent solution: an exact solution, a numerical
inversion, a numerical solution of the flow, a convergence study or a higher-order expansion. Statements found to need
correction are logged in [docs/errata_check.md](docs/errata_check.md).

## What the checks show

![checks](docs/images/ch01_fig3.png)

| Check | Model | Reference | Agreement |
|---|---|---|---|
| Wall factor of a tube (Ch. 1) | approximate formula of Haberman and Sayre, Eq. (1.12) | numerical solution of the Stokes equations (method of fundamental solutions) | within 0.02% for λ ≤ 0.3, 1.3% low at λ = 0.5, 34% low at λ = 0.8; used only for λ ≤ 0.5 |
| Numerical Stokes solver (Ch. 1) | method of fundamental solutions | exact solution for a spherical container | $2\times10^{-6}$ or better (λ ≤ 0.8) |
| Wall factor of a spherical container (Ch. 1) | closed form, Eq. (1.11) | solution of the four boundary conditions of the stream function | $4\times10^{-16}$ (λ ≤ 0.5); first-order coefficient 2.2500 |
| Start-up with history force (Ch. 1) | closed form, Eq. (1.21) | numerical Laplace inversion (fixed Talbot contour) | $1.5\times10^{-8}$ |
| Time-stepping scheme (Ch. 1) | product integration | closed form | first order (observed 1.00) |
| Oseen inertia factor (Ch. 1) | $1 + 3\mathrm{Re}/16$ | Chester and Breach expansion | below $10^{-3}$ for Re ≤ 0.07 |
| Start-up of shear between plates (Ch. 2) | Fourier series, Eq. (2.6) | sum over images; finite differences | $4\times10^{-16}$; second order |
| Oscillating plate, gap-loading limit (Ch. 2) | $kh/\sinh kh$, $kh/\tanh kh$, Eq. (2.11) | simulation in time | $10^{-7}$ to $10^{-3}$, second order |
| Long falling cylinder in a closed tube (Ch. 2) | Eq. (2.26) | numerical Stokes solution for needles of finite length | drag per unit length within 0.01% |
| End correction of a falling needle (Ch. 2) | none in the long-cylinder formula | numerical Stokes solution | extra length 1.33 d at κ = 0.12, 0.31 d at κ = 0.3 |
| Wide-gap shear rate in a Couette viscometer (Ch. 3) | Newtonian, narrow-gap, local power-law and series reductions | round trip with a synthetic Ellis liquid | Newtonian 27% low at κ = 0.8; local power law 1%; exact sum converges with second order |
| Flow solver for the end of the bob (Ch. 3) | finite differences | exact Fourier–Bessel series for a rotating lid | second order, $2.7\times10^{-4}$ |
| End effect of a flat-bottomed bob (Ch. 3) | parallel-disk estimate | finite-difference solution | disk estimate misses 0.3 to 0.75 gap widths; 0.21 $R_i$ remains for a deep cup at κ = 0.8 |
| Onset of Taylor vortices (Ch. 4) | linear stability by finite differences | threshold of thermal convection, 1707.76, in the limit of nearly rigid rotation | reproduced to 1707.76, second order; narrow-gap Ta_c = 1695 |
| Torque of eccentric cylinders (Ch. 4) | narrow-gap (lubrication) formulas | two-dimensional Stokes solution | cup within 0.3% at κ = 0.8; bob 10% below the formula at κ = 0.8, 2% at κ = 0.95 (ε = 0.5) |
| Viscous heating in shear (Ch. 4) | exact closed form, Newtonian and power law | finite differences with Newton's method | $1.4\times10^{-6}$, second order |
| Cone and plate, shear rate at a finite angle (Ch. 5) | exact angle function, Eq. (5.7) | two quadratures | $10^{-13}$; error of Ω/β is β²/2 |
| Cone and plate, inertial thrust (Ch. 5) | lubrication solution with secondary flow, coefficient 0.3 | finite differences | $5\times10^{-6}$, second order |
| Parallel disks, stress at the rim (Ch. 6) | slope formula, Newtonian formula, single-point shortcut | round trip with a synthetic Ellis liquid | slope formula second order (0.08% with 25 points); Newtonian 19% high; single point 1.2% |
| Parallel disks, drowned edge (Ch. 6) | ideal rim | finite-difference solution, extrapolated | extra radius 0.44 gaps, independent of gap and cup size |
| Capillary, wall shear rate (Ch. 7) | slope correction, Newtonian formula, single-point method | round trip with a synthetic Ellis melt (closed form) | slope correction second order (0.09% with 25 points); Newtonian 14% high; single point 1.1% |
| Capillary, viscous heating (Ch. 7) | exact developed solution, stress ratio 1/(1 + Na/8) | finite volumes; marching solution of the developing flow | 2e-5, second order; in a die of realistic length the loss is a third of the developed value |
| Slit, side walls (Ch. 8) | lost width c(n) H; perimeter-average stress | exact series (n = 1); finite volumes for power-law liquids | solver second order, 2e-4 with 48 cells; c = 0.63, 1.00, 1.55 for n = 1, 0.5, 0.3; perimeter average over-corrects by 3 to 4% at W/H = 10 |
| Slit, exit pressure (Ch. 8) | extrapolation of the pressure profile | synthetic profile with a pressure-dependent viscosity | straight line gives negative values; parabola 2.5 times too high at 19 MPa |
| Squeezing flow (Ch. 9) | flow curve from one constant-force run, Eq. (9.14) with the slit correction | simulated run of a synthetic Ellis melt; closed solutions for Newtonian and power-law liquids | flow curve within 0.02% over three decades of shear rate; integration fourth order |
| Annulus as a slit (Ch. 9) | slit formulas with the mean circumference | closed Newtonian solution; numerical solution for power-law liquids | viscosity 0.8% low at a radius ratio of 0.5, 0.08% at 0.8 |
| One melt in six instruments (Ch. 10) | corrected reductions of Chapters 3 to 9 | forward model of each geometry for one synthetic Ellis melt | one flow curve within 0.25% (cone and plate 0.5%); Newtonian reductions spread by 19% at 1000 1/s |
| Tilted trough (Ch. 11) | surface equation with surface tension; N2 from the surface | exact solution for a quadratic forcing; round trip | second order, 1.5e-5 with 400 points; ignoring surface tension gives 20 to 99% of N2 depending on the size of the trough |
| Stretched filament with a defect (Ch. 12) | row of slices under a common force | closed solution for a Newtonian filament; closed stress growth of a Maxwell liquid | fourth order, 6e-8; a deficit a breaks a Newtonian filament at a strain of ln(1/a); strain hardening arrests it |
| Lubricated squeezing (Ch. 13) | plug on two thin films: excess force Λ/12, film thinning as exp(−ε) | creeping flow of three Newtonian layers with shear in the sample; law of Stefan and free sliding as its limits | excess force within 1.5% for films of 1% of the sample; 10% strain limit 1.75 against 1.77; Stefan's law times 1 + 4L²/(3R²) to six digits |
| Extensional indexers (Ch. 14) | thin-filament model of a spun fibre; funnel of least pressure drop for converging flow (Cogswell, Binding) | closed Newtonian fibre; exact creeping flow of a Newtonian liquid through an orifice; numerical minimisation | fibre index of a Newtonian liquid is 3η ln D; funnels 39% and 60% above the exact entrance loss; fourth order, 2e-6; dissipation of the orifice flow 1.49999999 against 3/2 |
| Torque transducer (Ch. 15) | torsion bar as an oscillator; Maxwell sample on a bar without inertia | integration of the full equations with inertia, a fast viscous part and a step made in 5 ms | ringing decays in 2I/C whatever the stiffness; indicated modulus G/(1 + κ) and relaxation time λ(1 + κ) within 0.8% from 0.1 s; time integral of the torque exact to 2e-5 |
| Normal force and the gap (Ch. 16) | squeezing resistance of the cone gap and first-order response of the normal force; second-order torque of a tilted cone | law of Stefan (Chapter 9); numerical integration; finite-difference solution of the lubrication equation for the tilted gap | resistance 6πηR/β³ to 1e-7; tilt pressure within 0.4% and torque within 5e-5 at a tilt of a tenth of the cone angle |
| Rotor inertia (Ch. 17) | rotor of a controlled-stress rheometer on Newtonian, gel-like and Maxwell samples | closed step, ramp and ringing responses; known moduli recovered from simulated ringing; diffusion of momentum in the liquid with the rotor | a Newtonian liquid draws a loop with an error of t_I/t_u; ringing returns G' = 50.00 Pa for 50 Pa put in; liquid inertia equals I_f/3 within 0.02% at a gap of 0.5 mm |
| Signals and conversions (Ch. 18) | correlation with a reference wave; frequency-domain corrections for both instruments; conversions between G(t), η⁺ and G* | Monte Carlo noise; time-domain simulations of Chapters 15 and 17; exact functions of Maxwell modes | phase scatter s√(2/n) within 6%; corrected G* within 2e-5 where the raw value is off by up to a factor of 2; transform of G(t) within 7e-5 |

## Gallery

<table>
<tr>
<td><img src="docs/images/ch01_fig1.png" alt="Chapter 1, Figure 1.1"></td>
<td><img src="docs/images/ch01_fig2.png" alt="Chapter 1, Figure 1.2"></td>
</tr>
<tr>
<td align="center">Ch. 1: wall and inertia factors</td>
<td align="center">Ch. 1: start-up and choice of ball</td>
</tr>
<tr>
<td><img src="docs/images/ch02_fig1.png" alt="Chapter 2, Figure 2.1"></td>
<td><img src="docs/images/ch02_fig2.png" alt="Chapter 2, Figure 2.2"></td>
</tr>
<tr>
<td align="center">Ch. 2: start-up and oscillation between plates</td>
<td align="center">Ch. 2: the falling cylinder</td>
</tr>
<tr>
<td><img src="docs/images/ch03_fig1.png" alt="Chapter 3, Figure 3.1"></td>
<td><img src="docs/images/ch03_fig2.png" alt="Chapter 3, Figure 3.2"></td>
</tr>
<tr>
<td align="center">Ch. 3: shear rate at the bob</td>
<td align="center">Ch. 3: the end of the bob</td>
</tr>
<tr>
<td><img src="docs/images/ch04_fig1.png" alt="Chapter 4, Figure 4.1"></td>
<td><img src="docs/images/ch04_fig2.png" alt="Chapter 4, Figure 4.2"></td>
</tr>
<tr>
<td align="center">Ch. 4: Taylor vortices and eccentricity</td>
<td align="center">Ch. 4: viscous heating and the window of a Couette cell</td>
</tr>
<tr>
<td><img src="docs/images/ch05_fig1.png" alt="Chapter 5, Figure 5.1"></td>
<td><img src="docs/images/ch05_fig2.png" alt="Chapter 5, Figure 5.2"></td>
</tr>
<tr>
<td align="center">Ch. 5: uniformity of the shear and the secondary flow</td>
<td align="center">Ch. 5: inertial normal stress and gap setting</td>
</tr>
<tr>
<td><img src="docs/images/ch06_fig1.png" alt="Chapter 6, Figure 6.1"></td>
<td><img src="docs/images/ch06_fig2.png" alt="Chapter 6, Figure 6.2"></td>
</tr>
<tr>
<td align="center">Ch. 6: reducing parallel-disk data, wall slip</td>
<td align="center">Ch. 6: errors of the formulas and of the rim</td>
</tr>
<tr>
<td><img src="docs/images/ch07_fig1.png" alt="Chapter 7, Figure 7.1"></td>
<td><img src="docs/images/ch07_fig2.png" alt="Chapter 7, Figure 7.2"></td>
</tr>
<tr>
<td align="center">Ch. 7: wall shear rate and slip in a capillary</td>
<td align="center">Ch. 7: Bagley plot and viscous heating</td>
</tr>
<tr>
<td><img src="docs/images/ch08_fig1.png" alt="Chapter 8, Figure 8.1"></td>
<td><img src="docs/images/ch08_fig2.png" alt="Chapter 8, Figure 8.2"></td>
</tr>
<tr>
<td align="center">Ch. 8: side walls of a slit</td>
<td align="center">Ch. 8: pressure profile and exit pressure</td>
</tr>
<tr>
<td><img src="docs/images/ch09_fig1.png" alt="Chapter 9, Figure 9.1"></td>
<td><img src="docs/images/ch09_fig2.png" alt="Chapter 9, Figure 9.2"></td>
</tr>
<tr>
<td align="center">Ch. 9: stress in an annulus and error of the slit formulas</td>
<td align="center">Ch. 9: squeezing runs and the recovered flow curve</td>
</tr>
<tr>
<td><img src="docs/images/ch10_fig1.png" alt="Chapter 10, Figure 10.1"></td>
<td><img src="docs/images/ch10_fig2.png" alt="Chapter 10, Figure 10.2"></td>
</tr>
<tr>
<td align="center">Ch. 10: what the Newtonian reductions do in each geometry</td>
<td align="center">Ch. 10: windows of shear rate for a melt and an oil</td>
</tr>
<tr>
<td><img src="docs/images/ch11_fig1.png" alt="Chapter 11, Figure 11.1"></td>
<td><img src="docs/images/ch11_fig2.png" alt="Chapter 11, Figure 11.2"></td>
</tr>
<tr>
<td align="center">Ch. 11: free surface of a tilted trough and the recovered N2</td>
<td align="center">Ch. 11: extrudate swell and two melts with one melt index</td>
</tr>
<tr>
<td><img src="docs/images/ch12_fig1.png" alt="Chapter 12, Figure 12.1"></td>
<td><img src="docs/images/ch12_fig2.png" alt="Chapter 12, Figure 12.2"></td>
</tr>
<tr>
<td align="center">Ch. 12: stress growth and force of a Maxwell melt in extension</td>
<td align="center">Ch. 12: growth of a defect in a stretched filament</td>
</tr>
<tr>
<td><img src="docs/images/ch13_fig1.png" alt="Chapter 13, Figure 13.1"></td>
<td><img src="docs/images/ch13_fig2.png" alt="Chapter 13, Figure 13.2"></td>
</tr>
<tr>
<td align="center">Ch. 13: a Maxwell melt in equibiaxial extension</td>
<td align="center">Ch. 13: creep between lubricated plates and the loss of lubrication</td>
</tr>
<tr>
<td><img src="docs/images/ch14_fig1.png" alt="Chapter 14, Figure 14.1"></td>
<td><img src="docs/images/ch14_fig2.png" alt="Chapter 14, Figure 14.2"></td>
</tr>
<tr>
<td align="center">Ch. 14: a spun Newtonian fibre and what its tension contains</td>
<td align="center">Ch. 14: funnels of least pressure drop and the extensional viscosity they return</td>
</tr>
<tr>
<td><img src="docs/images/ch15_fig1.png" alt="Chapter 15, Figure 15.1"></td>
<td><img src="docs/images/ch15_fig2.png" alt="Chapter 15, Figure 15.2"></td>
</tr>
<tr>
<td align="center">Ch. 15: ringing and creep of a torsion-bar transducer</td>
<td align="center">Ch. 15: relaxation modulus and stress growth indicated by compliant transducers</td>
</tr>
<tr>
<td><img src="docs/images/ch16_fig1.png" alt="Chapter 16, Figure 16.1"></td>
<td><img src="docs/images/ch16_fig2.png" alt="Chapter 16, Figure 16.2"></td>
</tr>
<tr>
<td align="center">Ch. 16: normal force at the start of shearing for three cone angles</td>
<td align="center">Ch. 16: normal force from temperature fluctuations and runout</td>
</tr>
<tr>
<td><img src="docs/images/ch17_fig1.png" alt="Chapter 17, Figure 17.1"></td>
<td><img src="docs/images/ch17_fig2.png" alt="Chapter 17, Figure 17.2"></td>
</tr>
<tr>
<td align="center">Ch. 17: a Newtonian liquid in a stress loop and in creep on a rotor with inertia</td>
<td align="center">Ch. 17: the loop corrected for inertia, and creep ringing</td>
</tr>
<tr>
<td><img src="docs/images/ch18_fig1.png" alt="Chapter 18, Figure 18.1"></td>
<td><img src="docs/images/ch18_fig2.png" alt="Chapter 18, Figure 18.2"></td>
</tr>
<tr>
<td align="center">Ch. 18: the correlation as a filter, and the scatter of the phase</td>
<td align="center">Ch. 18: raw and corrected dynamic moduli on the two instruments</td>
</tr>
</table>

## Installation

```bash
pip install -e ".[book]"      # notebooks and book build
pip install -e ".[test]"      # tests only
```

## Quick start

```python
from rheometrics import falling_ball as fb

# assumed steel ball (3 mm) in an assumed oil, 25 mm tube
U = fb.terminal_velocity(3e-3, 7800, 900, 1.0, D=25e-3)          # forward
eta = fb.viscosity_from_fall(3e-3, 7800, 900, U, D=25e-3)        # inverse
```

## What's inside

### Part I. Drag flows

| Chapter | Topics | Checked against |
|---|---|---|
| [1. The falling ball](notebooks/part1_drag_flows/01_falling_ball.ipynb) | Stokes' law, wall factors, inertia, start-up with added mass and history force | numerical Stokes solution, exact container solution, Laplace inversion, convergence study, higher-order expansion |
| [2. The sliding plate and the falling cylinder](notebooks/part1_drag_flows/02_sliding_plate_falling_cylinder.ipynb) | simple shear, start-up, gap-loading limit in oscillation, falling cylinder with return flow, end correction of a needle | image sum, finite differences, simulation in time, numerical Stokes solution |
| [3. Concentric cylinders](notebooks/part1_drag_flows/03_concentric_cylinders.ipynb) | stress from torque, shear rate in a wide gap (Newtonian, power law, exact sum, narrow-gap expansion), end effect of the bob | round trip with synthetic data, exact Bessel series, grid convergence |
| [4. Concentric cylinders beyond the ideal flow](notebooks/part1_drag_flows/04_couette_limits.ipynb) | centrifugal pressure, Taylor vortices, eccentric bob, viscous heating, window of a Couette cell | threshold of thermal convection, two-dimensional Stokes solution, finite differences |
| [5. The cone and plate](notebooks/part1_drag_flows/05_cone_and_plate.ipynb) | working equations, exact stress and shear rate at a finite angle, inertial thrust and secondary flow, height error and truncation | quadratures, finite differences |
| [6. Parallel disks](notebooks/part1_drag_flows/06_parallel_disks.ipynb) | stress at the rim from the slope of the torque, single-point shortcut, wall slip from two gaps, under-filled and drowned edges, heating | round trip with synthetic data, finite differences with extrapolation |

Solutions: [Chapter 1](solutions/part1_drag_flows/01_solutions.ipynb) · [Chapter 2](solutions/part1_drag_flows/02_solutions.ipynb) · [Chapter 3](solutions/part1_drag_flows/03_solutions.ipynb) · [Chapter 4](solutions/part1_drag_flows/04_solutions.ipynb) · [Chapter 5](solutions/part1_drag_flows/05_solutions.ipynb) · [Chapter 6](solutions/part1_drag_flows/06_solutions.ipynb)

### Part II. Pressure-driven and free-surface flows

| Chapter | Topics | Checked against |
|---|---|---|
| [7. The capillary rheometer](notebooks/part2_pressure_flows/07_capillary.ipynb) | wall stress and wall shear rate, single-point method, slip from several radii, end correction, pressure-dependent viscosity, kinetic energy, viscous heating in developed and developing flow | round trip with a closed-form synthetic melt, finite volumes, energy balance of the marching solution |
| [8. The slit rheometer](notebooks/part2_pressure_flows/08_slit.ipynb) | working equations, side walls for Newtonian and power-law liquids, curvature of the pressure profile, exit pressure and hole pressure | exact series for a rectangular duct, finite volumes with Picard iteration, round trips with synthetic profiles and random errors |
| [9. Annular and squeezing flows](notebooks/part2_pressure_flows/09_annular_squeeze.ipynb) | axial flow in an annulus for Newtonian and power-law liquids, wall pressure difference and the second normal stress difference, squeezing flow, flow curve from a squeezing run | closed solutions, quadrature, round trip from a simulated run |
| [10. Comparing the shear methods](notebooks/part2_pressure_flows/10_comparison.ipynb) | apparent-viscosity factors of every geometry, one synthetic melt in six instruments, windows of shear rate under the limits of Chapters 4 to 8 | round trips through the forward models of all geometries |
| [11. Free surfaces and indexers](notebooks/part2_pressure_flows/11_free_surfaces.ipynb) | tilted trough and the second normal stress difference with surface tension, contraction and swell of a jet, Tanner's relation, the melt index | exact solution of the surface equation, round trip, momentum balance by quadrature |

Solutions: [Chapter 7](solutions/part2_pressure_flows/07_solutions.ipynb) · [Chapter 8](solutions/part2_pressure_flows/08_solutions.ipynb) · [Chapter 9](solutions/part2_pressure_flows/09_solutions.ipynb) · [Chapter 10](solutions/part2_pressure_flows/10_solutions.ipynb) · [Chapter 11](solutions/part2_pressure_flows/11_solutions.ipynb)

### Part III. Extensional flows

| Chapter | Topics | Checked against |
|---|---|---|
| [12. Pulling a filament](notebooks/part3_extension/12_filament.ipynb) | kinematics and working equations of uniaxial extension, a Maxwell liquid in extension, surface tension and weight, growth of a defect in a stretched filament | closed solutions for the Newtonian filament with a defect and for the Maxwell liquid |
| [13. Squeezing with lubricated plates](notebooks/part3_extension/13_biaxial.ipynb) | working equations of equibiaxial extension, a Maxwell liquid in biaxial extension, creep under a constant force, thinning of the lubricant films and the strain at which lubrication is lost | creeping flow of sample and films together; law of Stefan (Chapter 9) and free sliding as limits; numerical integration of the Maxwell stresses; Chapter 12 at negative rates |
| [14. Extensional indexers](notebooks/part3_extension/14_indexers.ipynb) | fibre spinning: kinematics, simple index, weight, inertia and surface tension, Newtonian and Maxwell fibres; converging flow: sink flow, the funnel of least pressure drop, Cogswell's formulas; opposed nozzles and the strain in a stagnation flow | closed Newtonian fibre; limit of the draw ratio of a Maxwell fibre; exact Newtonian orifice flow; numerical minimisation of the funnel |

Solutions: [Chapter 12](solutions/part3_extension/12_solutions.ipynb) · [Chapter 13](solutions/part3_extension/13_solutions.ipynb) · [Chapter 14](solutions/part3_extension/14_solutions.ipynb)

### Part IV. The instrument

| Chapter | Topics | Checked against |
|---|---|---|
| [15. The torque transducer](notebooks/part4_instrument/15_transducer.ipynb) | the torsion bar and the sample as an oscillator, ringing with thin liquids, creep with thick ones, the strain lost to the twist, indicated relaxation modulus and stress growth of a Maxwell melt | closed free response; integration of the full equations with inertia and a finite rise time; the exact time integral of the torque |
| [16. Normal force and the gap](notebooks/part4_instrument/16_normal_force.ipynb) | squeezing resistance when the gap opens, response time of the normal force, thermal expansion and runout as sources of normal force, a cone that sits too high, a tilted plate | law of Stefan; closed step and harmonic responses against numerical integration; finite-difference solution of the lubrication equation |
| [17. Controlled stress: the inertia of the rotor](notebooks/part4_instrument/17_rotor.ipynb) | inertia time of the rotor, a step and a loop of stress on a Newtonian liquid, correction for inertia with encoder data, creep ringing on gels and Maxwell liquids, the inertia of the liquid | closed responses against numerical integration; moduli recovered from ringing; diffusion of momentum in the liquid |
| [18. From signals to G′ and G″](notebooks/part4_instrument/18_signals.ipynb) (project) | correlation over whole periods, its response to noise and to other frequencies, phase errors and the moduli, corrections for transducer compliance and inertia and for rotor inertia, conversions between the relaxation modulus, the stress growth and the dynamic moduli, the rise time of a step | Monte Carlo runs; time-domain simulations; exact functions of a set of Maxwell modes |

Solutions: [Chapter 15](solutions/part4_instrument/15_solutions.ipynb) · [Chapter 16](solutions/part4_instrument/16_solutions.ipynb) · [Chapter 17](solutions/part4_instrument/17_solutions.ipynb) · [Chapter 18](solutions/part4_instrument/18_solutions.ipynb)

## The package

The core modules need NumPy alone.

| Module | Chapter | Purpose |
|---|---|---|
| `rheometrics.falling_ball` | 1 | Stokes law, wall factors for a tube and a spherical container, inertia factors, forward and inverse falling-ball formulas, start-up simulation |
| `rheometrics.sliding_plate` | 2 | start-up and oscillation of shear between plates, apparent moduli, finite-difference solver |
| `rheometrics.falling_cylinder` | 2 | long cylinder in an open or closed tube, wall shear stress and rate, needle with end correction |
| `rheometrics.couette` | 3 | stress and shear rate between concentric cylinders, forward problem for any flow curve, reductions of torque-speed data |
| `rheometrics.couette_limits` | 4 | centrifugal pressure, Taylor and Reynolds numbers, torque of eccentric cylinders, viscous heating (exact) |
| `rheometrics.cone_plate` | 5 | working equations, exact angle function, forward problem for any flow curve, inertial thrust, gap errors |
| `rheometrics.parallel_disks` | 6 | rim shear rate and stress, forward problem, reductions of torque data, wall slip, filling errors |
| `rheometrics.capillary` | 7 | wall stress and shear rate, reductions of capillary data, wall slip, Mooney and Bagley fits, pressure and kinetic-energy terms, exact developed heating |
| `rheometrics.slit` | 8 | working equations of the slit, side-wall factors, pressure profile, exit and hole pressure relations, heating to first order |
| `rheometrics.annulus` | 9 | axial annular flow: stress profile, flow numbers (Newtonian, power law, slit), wall pressure difference |
| `rheometrics.squeeze` | 9 | squeezing flow: Stefan and power-law forces, force for any flow curve, simulation of a run, flow curve from a run |
| `rheometrics.compare` | 10 | apparent-viscosity factors of the Newtonian reductions, limits and windows of shear rate of each geometry |
| `rheometrics.free_surface` | 11 | tilted trough (surface with surface tension, N2 from the surface), jet contraction, Tanner's swell relation, melt index |
| `rheometrics.extension` | 12 | uniaxial extension: working equations, Maxwell liquid, surface-tension and weight terms, filament as a row of slices |
| `rheometrics.biaxial` | 13 | lubricated squeezing: working equations of equibiaxial extension, Maxwell liquid, film estimates, three-layer creeping-flow solution |
| `rheometrics.indexers` | 14 | fibre spinning (working equations, Newtonian and Maxwell thin-filament models), funnel estimates of the entrance pressure drop, exact orifice flow, opposed nozzles, bubble collapse |
| `rheometrics.transducer` | 15 | torsion-bar torque transducer: coupling to a cone-and-plate sample, free response, compliance with a Maxwell sample, integration of the full equations |
| `rheometrics.normalforce` | 16 | squeezing resistance of the gap, response of the normal force, thermal and runout disturbances, torque errors from gap offset and tilt |
| `rheometrics.rotor` | 17 | rotor of a controlled-stress rheometer: step, ramp and loop on a Newtonian liquid, inertia correction, creep ringing and its moduli, integration for samples with memory |
| `rheometrics.signals` | 18 | correlation of sampled signals, noise and filter characteristics, corrections of the raw moduli for both kinds of instrument, Maxwell modes, conversions between the linear material functions, multi-wave strains |
| `rheometrics.reference` | all | reference solutions used in the checks; the only module that needs SciPy (Faddeeva closed form and Talbot inversion for the falling ball; numerical Stokes solutions for a sphere or a needle in a tube; finite differences for the annulus, the end of a Couette bob, the secondary flow in a cone and plate, the edge of parallel disks and a power-law duct; stability of Couette flow; eccentric cylinders; viscous heating in Couette, capillary and slit flow; Reynolds equation for a tilted plate; a rotor with the inertia of the liquid) |
| `rheometrics.plotting` | all | figure style and helpers (the only module that imports Matplotlib) |

## Repository layout

```
rheometrics/    package          notebooks/    executed chapters
solutions/      executed solutions        tests/        pytest
docs/           intro, notation, references, errata check, images
scripts/        gallery script            .github/      workflows
```

## Suggested references

The book on which this project is based: Macosko, C. W. (1994). *Rheology: Principles, Measurements, and Applications.* Wiley-VCH, New York ([author's page](https://macosko.cems.umn.edu/macosko-textbooks), [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758)).

The original papers and the other books are listed in [docs/references.md](docs/references.md).

## Companion books

- [computational-rheology-fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals):
  Volume I of the Computational Rheology trilogy: constitutive laws, channel flows, viscoelastic memory
  and inverse checks.
- [computational-rheology-applied](https://github.com/ktwyw/computational-rheology-applied): Volume II: constitutive
  models, Brownian dynamics, log-conformation solvers, yield-stress flow, suspensions and microrheology.
- [computational-rheology-advanced](https://github.com/ktwyw/computational-rheology-advanced): Volume III: viscoelastic
  partial differential equations, mixed and spectral elements, benchmarks and mesoscopic melts.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational methods
  in soft matter.

## Scope and limitations

- **Chapter 1.** Newtonian liquid; ball on the axis of a long tube; diameter ratio λ ≤ 0.5 and Re ≤ 1; the inertia factor is that of an unbounded liquid and is an upper estimate in a narrow tube; the start-up model is for an unbounded liquid and gives upper bounds for a tube.
- **Chapter 2.** Newtonian liquid; plates much larger than the gap, with prescribed motion (no instrument inertia); cylinder on the axis of the tube, no inertia and no start-up; the end correction is numerical and for hemispherical ends only.
- **Chapter 3.** No yield stress and no wall slip in the series reduction; noise-free synthetic data (smoothing of real data is not treated); end effect for a Newtonian liquid and a sharp flat-bottomed bob only; no inertia, eccentricity or heating.
- **Chapter 4.** Taylor threshold for an infinitely long gap and a Newtonian liquid; eccentricity with parallel axes, steady, two-dimensional; heating in steady plane shear with ideal wall conditions; elastic instabilities and rod climbing are not treated.
- **Chapter 5.** Spherical free surface; inertial thrust from the lubrication approximation at small Reynolds number; gap errors for a Newtonian liquid; edge failure and the torque rise by secondary flow are not treated; a tilted cone is left to Chapter 16.
- **Chapter 6.** No inertia; ideal rim unless stated; slip law the same on both disks; drowned edge for a Newtonian liquid and one filling level; normal stresses and edge failure are not treated.
- **Chapter 7.** Developed flow between the ends; slip velocity a function of the wall stress alone; end loss as an extra length (the Newtonian value is taken from the literature); heating for a Newtonian liquid with an exponential viscosity law and a wall at a fixed temperature; elasticity, compressibility and melt fracture are not treated.
- **Chapter 8.** Developed flow; side walls for power-law liquids with 0.3 ≤ n ≤ 1 and W/H ≥ 4; pressure-dependent viscosity as the only cause of a curved profile; the exit-pressure relation is derived under its usual assumptions, the hole-pressure relation is taken from the literature and not checked.
- **Chapter 9.** Annulus: developed flow, power-law liquids, Newtonian stress distribution for the pressure difference. Squeezing: lubrication approximation, disks filled with a liquid without memory, no slip, no inertia; tangential annular flow is not treated, and the tilted open channel is left to Chapter 11.
- **Chapter 10.** The windows rest on assumed instrument limits and thresholds (edge failure at 5 kPa, a gap Reynolds number of one for the cone and the disks) and on first-order heating estimates; steady viscosity only.
- **Chapter 11.** Trough: small bulge, semicircular cross-section filled to the diameter, pinned edges, flow undisturbed by the bulge. Swell: the Newtonian swell of 0.13 and Tanner's relation are taken from the literature and not checked. Melt index: an assumed end correction.
- **Chapter 12.** A uniform sample for the working equations; a single upper-convected Maxwell mode as the synthetic liquid, which hardens without limit; the slice model has no inertia, surface tension, weight or variation across the filament, and does not describe the region near the clamps.
- **Chapter 13.** Newtonian sample and lubricant for the films; flat parallel plates that stay full; a velocity field proportional to the radius, with the rim condition satisfied on average over the sample, so that loss of lubricant at the rim is not described; a single Maxwell mode for the liquid with memory. Sheet stretching and inflation are not treated.
- **Chapter 14.** Thin-filament equations without air drag, cooling or the rearrangement near the nozzle; one Maxwell mode with an assumed stress state at the nozzle; funnel estimates built on developed tube flow and on purely viscous power laws, with synthetic data generated by one of them; an ideal stagnation flow for the opposed nozzles, whose wall shear and surrounding pressure are not computed; the tubeless siphon and planar contractions are not treated.
- **Chapter 15.** A passive torsion bar without damping of its own and a drive that follows its command exactly; one Maxwell mode with an assumed fast viscous part; linear response; no sample inertia. Servo-controlled (force rebalance) transducers are not modelled.
- **Chapter 16.** Newtonian cross flow with the zero-rate viscosity and a small, uniform opening of the gap; assumed stiffness and expansion coefficients; lubrication theory for the tilted gap, torque only, to second order in the tilt; the effect of gap errors on the thrust is not computed.
- **Chapter 17.** A rotor without bearing friction and a motor that delivers the commanded torque at once; linear samples (Newtonian, spring and dashpot, one Maxwell mode); assumed moment of inertia and encoder; oscillation is left to Chapter 18.
- **Chapter 18.** White, independent noise on the samples; instruments as modelled in Chapters 15 and 17, without the inertia of the sample; linear response throughout; synthetic liquids made of a few Maxwell modes; no fitting of relaxation spectra and no time-temperature superposition.

## Roadmap

The book is complete with Chapter 18. Two further books in the same form are in preparation, one on constitutive laws and one on the rheology of complex fluids. Corrections and suggestions are welcome through the issue tracker.

## Author

Yanwei Wang, yanwei.wang@nu.edu.kz, ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833).

## Citing

See `CITATION.cff`.

## License

Code: MIT (`LICENSE`). Text, figures and notebook outputs: CC BY 4.0 (`DATA_LICENSE.md`).
