# Notation

## Conventions

- **SI units** are used throughout unless stated otherwise (for example, melt index in $\mathrm{g / (10\,min)}$).
- **Stress sign convention:** normal stresses are positive in tension, with $N_1 = \sigma_{11} - \sigma_{22}$ and $N_2 = \sigma_{22} - \sigma_{33}$ where $1$ is the flow direction, $2$ the velocity-gradient direction, and $3$ the neutral direction (matching Macosko, 1994, and the companion *Computational Rheology* trilogy).
- **Equation numbers** refer to the chapter notebooks in this book; the independent checks of statements from Macosko (1994) are collected in [Independent checks](errata_check.md).

## Symbols

| Symbol | Meaning | Unit |
|---|---|---|
| $d$, $R$ | ball diameter, radius | m |
| $D$ | tube (or container) diameter | m |
| $\lambda = d/D$ | diameter ratio | – |
| $\rho_s$, $\rho_f$ | densities of ball and liquid | kg m⁻³ |
| $\eta$, $\nu = \eta/\rho_f$ | viscosity, kinematic viscosity | Pa s, m² s⁻¹ |
| $g$ | standard gravitational acceleration, $9.80665$ | m s⁻² |
| $U$, $U_S$ | ball speed, Stokes speed, Eq. (1.2) | m s⁻¹ |
| $\mathrm{Re} = \rho_f U d/\eta$ | Reynolds number on the diameter | – |
| $K_{\mathrm{tube}}$, $K_{\mathrm{sphere}}$ | wall factors, Eqs. (1.12) for $\lambda \le 0.5$ and (1.11) | – |
| $K_{\mathrm{Oseen}}$, $K_{\mathrm{CB}}$ | inertia factors, Eqs. (1.13), (1.14) | – |
| $g'$, $a$, $b$, $\tau = 1/b$ | start-up coefficients, Eq. (1.19) | m s⁻², $\mathrm{s}^{-1/2}$, s⁻¹, s |
| $t_\varepsilon$ | time to come within a fraction $\varepsilon$ of $U_S$, Eq. (1.23) | s |
| $h$ | gap between the plates (Chapter 2) | m |
| $T = \eta t/(\rho h^2)$ | dimensionless time, Eq. (2.4) | – |
| $\Omega = \omega\rho h^2/\eta$ | dimensionless frequency, Eq. (2.10) | – |
| $\delta = \sqrt{2\nu/\omega}$ | penetration depth of a shear wave, Eq. (2.9) | m |
| $\Phi$ | complex ratio of the plate stress to $\eta V/h$, Eq. (2.11) | – |
| $\kappa = d/D$ | diameter ratio of cylinder and tube, Eq. (2.16) | – |
| $\Pi$, $a$ | pressure number and drag coefficient of the falling cylinder, Eqs. (2.18), (2.22) | – |
| $\tau_w$ | shear stress on the cylinder, Eq. (2.27) | Pa |
| $\ell$, $\Delta\ell$ | length of the needle and extra length of its ends, Eq. (2.29) | m |
| $R_i$, $R_o$, $\kappa = R_i/R_o$ | radii of bob and cup and their ratio (Chapter 3) | m, – |
| $M$, $\Omega$, $L$ | torque, angular velocity and immersed length of the bob | N m, rad s⁻¹, m |
| $\tau_i$, $\tau_o$, $\dot\gamma_i$ | stress on bob and cup, shear rate at the bob, Eqs. (3.3), (3.6) | Pa, s⁻¹ |
| $n$, $\mu = 1/n$ | local power-law index $d\ln M/d\ln\Omega$ and its inverse, Eqs. (3.10), (3.12) | – |
| $\eta_0$, $\tau_{1/2}$, $\alpha$ | Ellis-model zero-shear viscosity, half-viscosity stress and exponent, Eq. (3.14) | Pa s, Pa, – |
| $b$, $\Delta L$ | gap under the bob and extra length of its end, Eq. (3.16) | m |
| $d = R_o - R_i$ | gap between the cylinders (Chapter 4) | m |
| $\mathrm{Re}$, $\mathrm{Ta}$ | Reynolds and Taylor numbers of Couette flow, Eq. (4.5) | – |
| $k$ | axial wavenumber of Taylor vortices | m⁻¹ |
| $\mu = \Omega_o/\Omega_i$ | ratio of the angular velocities of cup and bob | – |
| $\varepsilon$ | offset of the axes divided by the mean gap (Chapter 4) | – |
| $\beta$, $k_T$ | temperature coefficient of viscosity, Eq. (4.11), and thermal conductivity | K⁻¹, W m⁻¹ K⁻¹ |
| $\mathrm{Na}$, $\theta$ | Nahme number, Eq. (4.14), and $\beta(T - T_0)$ | – |
| $\beta$ (Chapter 5) | cone angle between cone and plate | rad |
| $\theta$ (Chapter 5) | polar angle of spherical coordinates; plate at $\pi/2$ | rad |
| $\tau_p$, $g(\beta)$ | stress on the plate and angle function, Eqs. (5.4), (5.7) | Pa, – |
| $F$, $N_1$ | thrust on the plate and first normal stress difference, Eqs. (5.3), (5.13) | N, Pa |
| $\delta$, $r_t$ | height error of the cone over the rim gap, truncation radius, Eqs. (5.15), (5.16) | –, m |
| $\dot\gamma_R$, $\tau_R$, $\tau_a$ | shear rate and stress at the rim of parallel disks, apparent stress, Eqs. (6.1), (6.4), (6.3) | s⁻¹, Pa |
| $u_s$, $b$ | slip velocity and slip length, Eqs. (6.7), (6.9) | m s⁻¹, m |
| $R_f$, $\Delta R$ | filled radius and extra radius of a drowned edge, Eqs. (6.10), (6.11) | m |
| $Q$, $k$ | volume flow rate and thermal conductivity (Chapters 7–8) | m³ s⁻¹, W m⁻¹ K⁻¹ |
| $\tau_w$, $\dot\gamma_a$, $\dot\gamma_w$ | wall stress, apparent and true wall shear rate of a capillary, Eqs. (7.1), (7.3), (7.4) | Pa, s⁻¹ |
| $e$, $b$ (Chapter 7) | end correction in radii, Eq. (7.8); pressure coefficient of viscosity, Eq. (7.9) | –, Pa⁻¹ |
| $\alpha_{\mathrm{ke}}$ | kinetic-energy factor of the developed profile, Eq. (7.10) | – |
| $\Lambda$, $\mathrm{Na}$ (Chapter 7) | heating parameters at fixed pressure and fixed flow rate, Eqs. (7.12), (7.16) | – |
| $\zeta$, $\kappa$ | dimensionless length of the tube, Eq. (7.19); thermal diffusivity | –, m² s⁻¹ |
| $H$, $W$, $G$ | thickness and width of a slit, pressure gradient $-dp/dx$, Eqs. (8.1), (8.6) | m, m, Pa m⁻¹ |
| $F$, $c(n)$ | flow factor of a duct with side walls and lost width in units of $H$, Eqs. (8.7), (8.8) | – |
| $\ell$, $p_{\mathrm{ex}}$, $p_h$ | distance upstream of the exit, exit pressure, hole pressure, Eqs. (8.11), (8.14), (8.15) | m, Pa |
| $\lambda$ (Chapter 9) | radius of zero shear stress in an annulus over $R$, Eqs. (9.1), (9.2) | – |
| $g_R$, $f$, $\dot H$ | apparent rate at the rim, force and rate of change of the gap in squeezing flow, Eqs. (9.9), (9.10) | s⁻¹, N, m s⁻¹ |
| $N_1$, $N_2$ (convention) | $N_1 = \sigma_{11} - \sigma_{22}$, $N_2 = \sigma_{22} - \sigma_{33}$, stress positive in tension (Section 9.2) | Pa |
| $\beta$ (Chapter 11) | tilt angle of the inclined trough, Eq. (11.1) | rad |
| $h(x)$, $\Gamma$, $\ell$ | height of the free surface of the trough, surface tension, capillary length, Eqs. (11.3)–(11.5) | m, N m⁻¹, m |
| $B_{\mathrm{ex}}$, $\mathrm{MI}$ | swell ratio of a jet, Eq. (11.6); melt index, Eq. (11.10) | –, g / (10 min) |
| $\varepsilon$, $\dot\varepsilon$, $\eta_E$ | Hencky strain, extension rate, uniaxial extensional viscosity, Eqs. (12.1), (12.3) | –, s⁻¹, Pa s |
| $G$, $\lambda$, $\mathrm{Wi}$ | modulus and relaxation time of a Maxwell mode, Weissenberg number $\lambda\dot\varepsilon$, Eq. (12.5) | Pa, s, – |
| $A_i$, $l_i$, $a$ | area and length of a slice of the filament, relative deficit of a defect, Eqs. (12.10)–(12.12) | m², m, – |
| $\varepsilon$, $\dot\varepsilon$, $\eta_b$ (Chapter 13) | biaxial strain $-\frac12\ln(L/L_0)$, biaxial extension rate, equibiaxial viscosity, Eqs. (13.1), (13.4) | –, s⁻¹, Pa s |
| $\delta$, $\eta_L$, $\Lambda$ | thickness and viscosity of a lubricant film, shear number $\eta_L R^2/(\eta\delta L)$, Eq. (13.16) | m, Pa s, – |
| $\phi(z)$, $G$ (Chapter 13) | radial velocity over the radius and the constant $-\eta\phi''$ of the three-layer solution, Eqs. (13.20), (13.21) | s⁻¹, Pa m⁻² |
| $D$, $\mathrm{De}$, $\eta_{E,a}$ | draw ratio $v_L/v_0$ of a fibre, Deborah number $\lambda v_0/L$, apparent extensional viscosity, Eqs. (14.3), (14.4), (14.12) | –, –, Pa s |
| $\Delta p_{\mathrm{en}}$, $l$, $t$ | entrance pressure drop; coefficient and exponent of power-law extensional viscosity $l\dot\varepsilon^{t-1}$, Eqs. (14.15), (14.18) | Pa, Pa sᵗ, – |
| $A$, $B$, $R(z)$ | coefficients of the shear and extensional pressure gradients in a funnel of radius $R(z)$, Eqs. (14.14), (14.15) | $\mathrm{Pa\,m}^{3n}$, $\mathrm{Pa\,m}^{3t}$, m |
| $\phi$, $\theta$, $K$, $I$, $\xi$ | driven angle, transducer twist, stiffness, moment of inertia and internal damping, Eqs. (15.1)–(15.3) | rad, rad, N m rad⁻¹, kg m², N m s rad⁻¹ |
| $C$, $S$, $\kappa$ | torque of the sample per unit of relative angular velocity and of relative angle, compliance number $S/K$, Eqs. (15.2), (15.9) | N m s rad⁻¹, N m rad⁻¹, – |
| $\omega_0$, $\zeta$, $t_d$, $\lambda_K$ | natural frequency, damping ratio, decay time of the ringing and creep time of the transducer, Eqs. (15.4), (15.5), (15.7) | rad s⁻¹, –, s, s |
| $\delta$, $K_z$, $D$, $\lambda_z$ | opening of the gap, axial stiffness, squeezing resistance and response time of the normal force, Eqs. (16.2), (16.4) | m, N m⁻¹, N s m⁻¹, s |
| $\alpha$, $\epsilon_f$, $a$ | volumetric expansion of the sample, growth of the fixtures per kelvin, axial runout, Eq. (16.7) | K⁻¹, m K⁻¹, m |
| $\delta_0$, $\varepsilon$, $\psi$, $e$ | offset of the cone and its ratio to the rim gap, tilt of the plate and its ratio to the cone angle, Eqs. (16.9), (16.10) | m, –, rad, – |
| $F$, $b$, $t_I$ | geometry factor of the sample torque, coefficient $F\eta$, inertia time $I/b$ of the rotor, Eqs. (17.2), (17.3) | m³, N m s rad⁻¹, s |
| $J_a$, $t_u$ | indicated creep compliance, duration of one branch of a stress loop, Eqs. (17.5), (17.7) | Pa⁻¹, s |
| $\omega_*$, $\Delta$, $I_f$ | frequency and logarithmic decrement of creep ringing, moment of inertia of the liquid, Eqs. (17.10), (17.11), (17.13) | rad s⁻¹, –, kg m² |
| $a$, $b$, $R_0$, $\varphi$ | in-phase and quadrature components, amplitude and phase of a signal from correlation, Eq. (18.2) | signal units, rad |
| $N$, $n$, $s$, $g(r)$ | cycles and samples of a correlation, noise per sample, largest response to a disturbance at $r$ times the test frequency, Eqs. (18.4), (18.5) | –, –, signal units, – |
| $G'$, $G''$, $G^{\ast}$ | storage, loss and complex shear moduli ($G^{\ast} = G' + iG''$), Eq. (18.3) | Pa |
| $\delta$, $S^{\ast}$, $G^{\ast}_{\mathrm{raw}}$ | phase lead of the stress, complex stiffness $F G^{\ast}$ of the sample, raw complex modulus, Eqs. (18.3), (18.7), (18.8) | rad, N m rad⁻¹, Pa |
| $G(t)$, $\eta^+(t)$, $t_r$ | relaxation modulus, stress-growth viscosity, rise time of a strain step, Eqs. (18.9), (18.12) | Pa, Pa s, s |
