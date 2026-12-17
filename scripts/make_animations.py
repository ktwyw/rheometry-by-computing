"""Generate three synchronized physics animations (GIFs) for the README and book intro,
powered directly by rheometrics solvers and the Josey et al. (2024) colormap.

Outputs (written to docs/images/):
    rotor_inertia_ringing.gif      Hero (Part IV, Ch. 17): Newtonian 5 mPa s stress ramp
                                   fake thixotropic loop collapsing under inertia correction
                                   alongside viscoelastic creep ringing and modulus recovery.
    falling_ball_basset.gif        Part I (Ch. 1): falling steel sphere contrasting added-mass
                                   start-up against the exact Basset history force and growing
                                   viscous vorticity halo.
    filament_necking_hardening.gif Part III (Ch. 12): 2-D axisymmetric 1% defect filament
                                   stretching from eps = 0 to 5.5 — Newtonian pinch-off at
                                   eps = 4.61 vs UCM Maxwell (Wi = 1) strain-hardening arrest.

Run from the repository root:
    python scripts/make_animations.py
"""

from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from PIL import Image

from rheometrics import extension as ex
from rheometrics import falling_ball as fb
from rheometrics import reference as ref
from rheometrics import rotor as ro
from rheometrics.plotting import COLORS, JOSEY_CMAP, use_style

OUT_DIR = ROOT / "docs" / "images"


def _fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")


def _save_gif(
    frames: list[Image.Image],
    path: pathlib.Path,
    duration_ms: int = 85,
    start_hold: int = 6,
    end_hold: int = 18,
    colors: int = 128,
) -> None:
    """Save crisp, speckle-free scientific GIF using a shared median-cut palette."""
    all_frames = [frames[0]] * start_hold + frames + [frames[-1]] * end_hold
    sample_idx = np.linspace(0, len(frames) - 1, min(12, len(frames)), dtype=int)
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(sample_idx)))
    for k, idx in enumerate(sample_idx):
        strip.paste(frames[int(idx)], (0, k * h))
    master_pal = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantized = [f.quantize(palette=master_pal, dither=Image.Dither.NONE) for f in all_frames]
    # Pin the exact palette index used by pure-white background pixels to #ffffff
    # (Pillow's 5-bit quantize lookup can map (255,255,255) to a near-white bin like 253,252,252)
    pal = list(quantized[0].getpalette())
    bg_idx = quantized[0].getpixel((0, 0))
    pal[3 * bg_idx : 3 * bg_idx + 3] = [255, 255, 255]
    for q in quantized:
        q.putpalette(pal)
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} kB, {len(all_frames)} frames)")


# ---------------------------------------------------------------------------
# 1. Hero GIF: Controlled-stress rotor inertia & creep ringing (Part IV, Ch. 17)
# ---------------------------------------------------------------------------
def make_rotor_inertia_ringing() -> None:
    use_style()
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "figure.dpi": 130,
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.5,
    })

    # Left panel physics: Newtonian 5 mPa s oil in 60 mm parallel disks (h = 0.5 mm)
    R, h, I_rot = 30.0e-3, 0.5e-3, 2.0e-5
    eta_oil = 5.0e-3
    F_geo = ro.disk_factor(R, h)
    b_oil = F_geo * eta_oil
    t_I = float(ro.inertia_time(I_rot, b_oil))  # ~1.571 s
    t_up = 10.0  # 10 s up, 10 s down -> dramatic fake thixotropic loop
    tau_peak = 4.0  # Pa rim stress
    M_peak = tau_peak * math.pi * R**3 / 2.0
    slope = M_peak / t_up

    t_loop = np.linspace(0.0, 2.0 * t_up, 401)
    M_cmd = ro.loop_torque(t_loop, slope, t_up)
    w_loop = ro.loop_velocity(t_loop, slope, t_up, b_oil, I_rot)
    theta_loop = np.concatenate(([0.0], np.cumsum(0.5 * (w_loop[1:] + w_loop[:-1]) * np.diff(t_loop))))
    M_corr = ro.corrected_torque(t_loop, theta_loop, M_cmd, I_rot)
    # Remove one-sided second-derivative edge artifact at endpoints and turnaround kink
    i_turn = t_loop.size // 2
    for j in (0, 1, i_turn - 1, i_turn, i_turn + 1, t_loop.size - 2, t_loop.size - 1):
        M_corr[j] = b_oil * w_loop[j]

    rate_rim = w_loop * R / h
    tau_raw = M_cmd / (math.pi * R**3 / 2.0)
    tau_corr = M_corr / (math.pi * R**3 / 2.0)

    # Right panel physics: Kelvin-Voigt gel creep ringing on the same rotor
    G_gel, eta_gel = 10.0, 0.08
    k_gel, b_gel = F_geo * G_gel, F_geo * eta_gel
    tau_step = 0.5
    M_step = tau_step * math.pi * R**3 / 2.0
    t_ring = np.linspace(0.0, 1.4, 561)
    th_ring = ro.creep_kelvin_voigt(t_ring, M_step, k_gel, b_gel, I_rot)
    th_inf = M_step / k_gel
    norm_strain = th_ring / th_inf
    omega_star, decay_a = ro.ringing_frequency(k_gel, b_gel, I_rot)
    w_meas, dec_meas = ro.measure_ringing(t_ring, th_ring, final=th_inf)
    g1_rec, g2_rec = ro.ringing_moduli(w_meas, dec_meas, I_rot, F_geo)
    env_hi = 1.0 + np.exp(-decay_a * t_ring) * math.hypot(1.0, decay_a / omega_star)
    env_lo = 1.0 - np.exp(-decay_a * t_ring) * math.hypot(1.0, decay_a / omega_star)

    n_frames = 64
    idx_loop = np.linspace(4, t_loop.size - 1, n_frames, dtype=int)
    idx_ring = np.linspace(4, t_ring.size - 1, n_frames, dtype=int)
    rate_ref = np.linspace(0.0, 820.0, 200)

    frames: list[Image.Image] = []
    for f_i in range(n_frames):
        il = int(idx_loop[f_i])
        ir = int(idx_ring[f_i])
        i_mid = t_loop.size // 2

        fig = plt.figure(figsize=(8.4, 3.65))
        gs = GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.27, left=0.08, right=0.97, top=0.84, bottom=0.15)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: Stress loop
        ax.plot(rate_ref, eta_oil * rate_ref, ":", color="0.55", lw=1.1, label=r"true Newtonian ($5\,\mathrm{mPa\cdot s}$)")
        # Ghost full raw loop so viewer sees the envelope
        ax.plot(rate_rim, tau_raw, "-", color=COLORS["crimson"], lw=0.7, alpha=0.18)
        # Active raw trace up to frame (keep legend text constant across frames)
        if il <= i_mid:
            ax.plot(rate_rim[: il + 1], tau_raw[: il + 1], "-", color=COLORS["crimson"], lw=2.0, label="raw motor stress (up/down)")
        else:
            ax.plot(rate_rim[: i_mid + 1], tau_raw[: i_mid + 1], "-", color=COLORS["crimson"], lw=2.0, label="raw motor stress (up/down)")
            ax.plot(rate_rim[i_mid : il + 1], tau_raw[i_mid : il + 1], "--", color=COLORS["coral"], lw=2.0)
            # Fill hysteresis area swept so far
            r_dn = rate_rim[i_mid : il + 1]
            t_dn = tau_raw[i_mid : il + 1]
            t_up_interp = np.interp(r_dn, rate_rim[: i_mid + 1], tau_raw[: i_mid + 1])
            ax.fill_between(r_dn, t_dn, t_up_interp, color=COLORS["peach"], alpha=0.55, zorder=1)
        # Corrected stress trace
        ax.plot(rate_rim[: il + 1], tau_corr[: il + 1], "-", color=COLORS["cobalt"], lw=2.1, label=r"inertia-corrected ($M - I\ddot\theta$)")
        # Live markers
        ax.plot(rate_rim[il], tau_raw[il], "o", color=COLORS["crimson"], ms=6.0, zorder=6)
        ax.plot(rate_rim[il], tau_corr[il], "s", color=COLORS["cobalt"], ms=5.5, mfc="white", mew=1.6, zorder=6)

        branch_txt = "ramp up" if il <= i_mid else "ramp down"
        eta_app = tau_raw[il] / max(rate_rim[il], 1e-6) * 1e3
        pill_col = COLORS["crimson"] if abs(eta_app - 5.0) > 0.4 else COLORS["cobalt"]
        ax.text(
            0.97,
            0.04,
            f"$t = {t_loop[il]:4.1f}$ s ({branch_txt})\n"
            f"raw $\\eta_a = {eta_app:4.2f}$ | corr. $5.00$ mPa$\\cdot$s",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            color=pill_col,
            bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "edgecolor": pill_col, "alpha": 0.94, "lw": 0.9},
        )
        ax.set(
            title=f"Newtonian oil looks thixotropic ($t_I = {t_I:.2f}$ s)",
            xlabel=r"rim shear rate $\dot\gamma$ (s$^{-1}$)",
            ylabel=r"rim shear stress $\tau$ (Pa)",
            xlim=(-15, 820),
            ylim=(-0.45, 4.75),
        )
        ax.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
        ax.legend(loc="upper left", fontsize=7.5)
        ax.text(0.97, 0.96, "(a)", transform=ax.transAxes, ha="right", va="top", fontweight="bold", fontsize=9.5)

        # ---- Right panel: Viscoelastic creep ringing
        bx.axhline(1.0, color="0.55", lw=1.0, ls=":", label=r"equilibrium $\gamma_\infty = \tau_0 / G'$")
        bx.plot(t_ring, env_hi, "--", color=COLORS["plum"], lw=1.0, alpha=0.65, label=r"damped envelope $\propto e^{-at}$")
        bx.plot(t_ring, env_lo, "--", color=COLORS["plum"], lw=1.0, alpha=0.65)
        bx.plot(t_ring, norm_strain, "-", color=COLORS["cobalt"], lw=0.7, alpha=0.18)
        bx.plot(t_ring[: ir + 1], norm_strain[: ir + 1], "-", color=COLORS["cobalt"], lw=2.0, label="rotor creep ringing")
        bx.fill_between(
            t_ring[: ir + 1],
            1.0,
            norm_strain[: ir + 1],
            where=norm_strain[: ir + 1] > 1.0,
            color=COLORS["sky"],
            alpha=0.38,
        )
        bx.plot(t_ring[ir], norm_strain[ir], "o", color=COLORS["crimson"], ms=6.0, zorder=6)

        if t_ring[ir] > 0.6:
            info = (
                f"$\\omega_* = {w_meas:.1f}$ rad/s, $\\Delta = {dec_meas:.2f}$\n"
                f"recovered $G' = {g1_rec:.2f}$ Pa, $G'' = {g2_rec:.2f}$ Pa"
            )
            box_c = COLORS["cobalt"]
        else:
            info = f"$t = {t_ring[ir]:.2f}$ s  |  overshoot {100 * max(norm_strain[: ir + 1].max() - 1.0, 0.0):.0f}%"
            box_c = COLORS["plum"]
        bx.text(
            0.97,
            0.07,
            info,
            transform=bx.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            color=box_c,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": box_c, "alpha": 0.92, "lw": 0.9},
        )
        bx.set(
            title=r"Elastic gel rings — reading $G'$ and $G''$ from inertia",
            xlabel="time $t$ (s)",
            ylabel=r"normalized strain $\gamma(t) / \gamma_\infty$",
            xlim=(0.0, 1.4),
            ylim=(0.0, 2.08),
        )
        bx.legend(loc="upper right", fontsize=7.6)
        bx.text(0.14, 0.95, "(b)", transform=bx.transAxes, ha="left", va="top", fontweight="bold", fontsize=9.5)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "rotor_inertia_ringing.gif", duration_ms=80, start_hold=6, end_hold=20, colors=128)


# ---------------------------------------------------------------------------
# 2. Motion GIF 1: Falling-ball start-up & Basset history force (Part I, Ch. 1)
# ---------------------------------------------------------------------------
def make_falling_ball_basset() -> None:
    use_style()
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "figure.dpi": 130,
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.5,
    })

    # 2 mm steel ball in viscous oil (nu = 5e-5 m^2/s)
    d, rho_s, rho_f, eta = 2.0e-3, 7800.0, 1000.0, 0.05
    _g_eff, _a, _b, tau, U_s = fb.start_up_parameters(d, rho_s, rho_f, eta, added_mass=True)
    nu = eta / rho_f

    t_end = 30.0 * tau
    t_grid = np.linspace(0.0, t_end, 601)
    U_am = fb.simulate_fall(t_grid, d, rho_s, rho_f, eta, history=False, added_mass=True)
    U_basset = np.concatenate(([0.0], ref.basset_exact(t_grid[1:], d, rho_s, rho_f, eta, added_mass=True)))
    z_am = fb.distance_fallen(t_grid, U_am) * 1e3  # mm
    z_ba = fb.distance_fallen(t_grid, U_basset) * 1e3  # mm
    t_over_tau = t_grid / tau

    # Pre-build background grid for left-panel vorticity diffusion halo
    gx = np.linspace(-1.2, 1.2, 120)
    gz = np.linspace(0.0, z_am[-1] * 1.06, 160)
    GX, GZ = np.meshgrid(gx, gz)

    n_frames = 58
    # Denser near early start-up where Basset lag opens sharply
    frac = np.linspace(0.0, 1.0, n_frames) ** 1.35
    f_indices = np.clip(np.round(frac * (t_grid.size - 1)).astype(int), 1, t_grid.size - 1)
    f_indices[0] = 1

    frames: list[Image.Image] = []
    z_max_mm = z_am[-1] * 1.06
    z_top_mm = -0.18 * z_max_mm
    x_left, x_right = -0.52, 0.52
    r_ball_x = 0.14
    r_ball_z = z_max_mm * 0.032

    for idx in f_indices:
        ti = t_grid[idx]
        t_star = t_over_tau[idx]
        za = z_am[idx]
        zb = z_ba[idx]
        ua = U_am[idx] / U_s
        ub = U_basset[idx] / U_s

        fig = plt.figure(figsize=(8.4, 3.65))
        gs = GridSpec(1, 2, width_ratios=[0.92, 1.42], wspace=0.24, left=0.07, right=0.97, top=0.84, bottom=0.15)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: side-by-side tube drop with vorticity diffusion halo around Basset ball
        # Viscous boundary layer thickness delta ~ sqrt(4 nu t) scaled into tube units
        delta_mm = math.sqrt(4.0 * nu * ti) * 1e3
        halo_rx = r_ball_x + 0.045 * delta_mm
        halo_rz = r_ball_z + 0.85 * delta_mm
        dist2 = ((GX - x_right) / halo_rx) ** 2 + ((GZ - zb) / halo_rz) ** 2
        vort_field = np.exp(-1.15 * dist2) * (0.45 + 0.55 * (1.0 - ub))
        # Soft ice-blue fluid background with warm Josey 2024 halo on the right lane (liquid starts at z = 0)
        vort_field = np.where(GX > 0.0, 0.50 + 0.50 * vort_field, 0.46)
        ax.pcolormesh(GX, GZ, vort_field, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, shading="gouraud")

        # Release surface line (z = 0), divider and tube walls
        ax.axhline(0.0, color=COLORS["cobalt"], ls="--", lw=0.9, alpha=0.65)
        ax.axvline(0.0, color="0.55", ls=":", lw=0.9)
        ax.axvline(-1.15, color="#30343f", lw=2.0)
        ax.axvline(1.15, color="#30343f", lw=2.0)
        # Trails
        ax.plot([x_left, x_left], [0.0, za], "-", color=COLORS["cobalt"], lw=1.8, alpha=0.65)
        ax.plot([x_right, x_right], [0.0, zb], "-", color=COLORS["crimson"], lw=1.8, alpha=0.65)

        # Spheres
        ax.scatter([x_left], [za], s=185, color=COLORS["cobalt"], edgecolor="#1d2538", lw=1.1, zorder=6)
        ax.scatter([x_right], [zb], s=185, color=COLORS["crimson"], edgecolor="#2b1218", lw=1.1, zorder=6)

        # Lane headers in clean headroom above z = 0 (spheres never clip or cross text)
        ax.text(x_left, 0.54 * z_top_mm, "added mass\nonly", ha="center", va="center", fontsize=7.6, color=COLORS["cobalt"], fontweight="bold")
        ax.text(x_right, 0.54 * z_top_mm, "exact Basset\n+ halo", ha="center", va="center", fontsize=7.6, color=COLORS["crimson"], fontweight="bold")

        # Lag bracket with clean pill label placed in the left lane clear of the red ball
        if za - zb > 2.5:
            ax.annotate(
                "",
                xy=(0.0, za),
                xytext=(0.0, zb),
                arrowprops={"arrowstyle": "<->", "color": COLORS["plum"], "lw": 1.3},
            )
            ax.text(
                -0.07,
                0.5 * (za + zb),
                f"$\\Delta z = {za - zb:.1f}$ mm",
                fontsize=7.3,
                color=COLORS["plum"],
                ha="right",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
            )

        ax.set(
            title=f"Falling steel ball ($d = 2$ mm, $t/\\tau = {t_star:4.1f}$)",
            ylabel="distance fallen $z$ (mm)",
            xlim=(-1.2, 1.2),
            ylim=(z_max_mm, z_top_mm),
        )
        ax.set_yticks([yt for yt in ax.get_yticks() if 0.0 <= yt <= z_max_mm])
        ax.set_xticks([])
        ax.text(0.04, 0.05, "(a)", transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=9.5)

        # ---- Right panel: U(t)/U_S start-up curve
        bx.axhline(1.0, color="0.55", ls=":", lw=1.0, label="Stokes terminal speed $U_S$")
        bx.plot(t_over_tau, U_am / U_s, "--", color=COLORS["cobalt"], lw=0.8, alpha=0.22)
        bx.plot(t_over_tau, U_basset / U_s, "-", color=COLORS["crimson"], lw=0.8, alpha=0.22)
        bx.plot(t_over_tau[: idx + 1], U_am[: idx + 1] / U_s, "--", color=COLORS["cobalt"], lw=2.0, label="added mass only ($1 - e^{-t/\\tau}$)")
        bx.plot(t_over_tau[: idx + 1], U_basset[: idx + 1] / U_s, "-", color=COLORS["crimson"], lw=2.1, label="exact Basset history force")
        bx.fill_between(
            t_over_tau[: idx + 1],
            U_basset[: idx + 1] / U_s,
            U_am[: idx + 1] / U_s,
            color=COLORS["peach"],
            alpha=0.55,
            label=r"history lag ($\sim t^{-1/2}$ tail)",
        )
        bx.plot(t_star, ua, "o", color=COLORS["cobalt"], ms=5.5, mfc="white", mew=1.6, zorder=6)
        bx.plot(t_star, ub, "o", color=COLORS["crimson"], ms=6.0, zorder=6)

        bias_pct = 100.0 * (1.0 / max(ub, 1e-4) - 1.0)
        bias_txt = "> 999%" if bias_pct > 999.0 else f"+{bias_pct:.1f}%"
        pill_txt = (
            f"$t/\\tau = {t_star:4.1f}$  ($t = {ti * 1e3:5.1f}$ ms)\n"
            f"$U/U_S$: {ub:.3f} (Basset) vs {ua:.3f} (exp.)\n"
            f"early-read $\\eta$ bias: {bias_txt}"
        )
        bx.text(
            0.97,
            0.08,
            pill_txt,
            transform=bx.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            color=COLORS["crimson"],
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": COLORS["crimson"], "alpha": 0.93, "lw": 0.9},
        )
        bx.set(
            title=r"Algebraic $t^{-1/2}$ memory delays terminal speed",
            xlabel=r"dimensionless time $t / \tau$",
            ylabel=r"speed over terminal speed $U / U_S$",
            xlim=(0.0, 30.0),
            ylim=(0.0, 1.13),
        )
        bx.legend(loc="center right", bbox_to_anchor=(0.99, 0.55), fontsize=7.6)
        bx.text(0.03, 0.96, "(b)", transform=bx.transAxes, ha="left", va="top", fontweight="bold", fontsize=9.5)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "falling_ball_basset.gif", duration_ms=85, start_hold=6, end_hold=18, colors=128)


# ---------------------------------------------------------------------------
# 3. Motion GIF 2: Filament necking vs strain-hardening arrest (Part III, Ch. 12)
# ---------------------------------------------------------------------------
def make_filament_necking_hardening() -> None:
    use_style()
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "figure.dpi": 130,
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.5,
    })

    # 41-slice filament with a smooth 1% Gaussian area defect at the midpoint
    n_slices = 41
    s_pos = np.linspace(-1.0, 1.0, n_slices)
    defect = 0.01
    area0 = 1.0 - defect * np.exp(-((s_pos / 0.14) ** 2))
    length0 = np.full(n_slices, 1.0 / n_slices)
    eps_break = float(ex.defect_strain_limit(defect))  # ln(100) = 4.605

    eps_grid = np.linspace(0.0, 5.5, 221)
    # Newtonian: compute via exact newtonian_slices up to breakup (with small floor after pinch-off)
    areas_newt = np.zeros((eps_grid.size, n_slices))
    min_ratio_newt = np.zeros(eps_grid.size)
    L0 = float(length0.sum())
    for i, eps in enumerate(eps_grid):
        a_s, _ = ex.newtonian_slices(L0 * math.exp(eps), area0, length0)
        areas_newt[i] = np.maximum(a_s, 1e-6)
        min_ratio_newt[i] = float(areas_newt[i].min() / areas_newt[i].max())

    # UCM Maxwell across Wi = 0.4, 0.6, 1.0, 2.0
    wis = (0.4, 0.6, 1.0, 2.0)
    maxwell_runs = {}
    for wi in wis:
        res = ex.simulate_slices(eps_grid / wi, wi, area0, length0, model="maxwell", lam=1.0, modulus=1.0, substeps=12)
        ar = res["area"]
        maxwell_runs[wi] = (ar, ar.min(axis=1) / ar.max(axis=1))

    areas_ucm1 = maxwell_runs[1.0][0]
    n_frames = 56
    f_indices = np.linspace(0, eps_grid.size - 1, n_frames, dtype=int)

    def _filament_xy(areas_row: np.ndarray, vol: np.ndarray):
        """Return axial coordinates z in [-0.5, 0.5] (normalized to current total length) and radius r/r_max."""
        lens = vol / np.maximum(areas_row, 1e-6)
        L_tot = float(lens.sum())
        edges = np.concatenate(([0.0], np.cumsum(lens))) / L_tot - 0.5
        centers = 0.5 * (edges[:-1] + edges[1:])
        radii = np.sqrt(np.maximum(areas_row, 1e-6))
        r_norm = radii / max(float(radii.max()), 1e-6)
        return centers, r_norm

    vol0 = area0 * length0
    frames: list[Image.Image] = []

    for idx in f_indices:
        eps = float(eps_grid[idx])
        zn, rn = _filament_xy(areas_newt[idx], vol0)
        zu, ru = _filament_xy(areas_ucm1[idx], vol0)

        # Normalize visual thickness so thinning is vivid yet readable
        scale_r = 0.28 * math.exp(-0.22 * eps)
        scale_r = max(scale_r, 0.14)

        fig = plt.figure(figsize=(8.4, 3.65))
        gs = GridSpec(1, 2, width_ratios=[1.12, 1.22], wspace=0.25, left=0.06, right=0.97, top=0.84, bottom=0.15)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: 2-D axisymmetric silhouettes (top: Newtonian, bottom: UCM Wi = 1)
        y_top, y_bot = 0.55, -0.55
        # Color slices by local stress amplification (A_max / A_i) mapped to Josey 2024
        amp_n = np.clip(np.log10(areas_newt[idx].max() / areas_newt[idx]) / 2.2, 0.0, 1.0)
        amp_u = np.clip(np.log10(areas_ucm1[idx].max() / areas_ucm1[idx]) / 2.2, 0.0, 1.0)

        for k in range(n_slices - 1):
            # Newtonian top filament (edgecolor='face' removes subpixel Agg seams)
            z_seg = [zn[k], zn[k + 1]]
            r_seg = [scale_r * rn[k], scale_r * rn[k + 1]]
            col_n = JOSEY_CMAP(0.22 + 0.78 * 0.5 * (amp_n[k] + amp_n[k + 1]))
            ax.fill_between(z_seg, [y_top - r for r in r_seg], [y_top + r for r in r_seg], facecolor=col_n, edgecolor=col_n, lw=0.6)
            # UCM bottom filament
            z_seg_u = [zu[k], zu[k + 1]]
            r_seg_u = [scale_r * ru[k], scale_r * ru[k + 1]]
            col_u = JOSEY_CMAP(0.22 + 0.78 * 0.5 * (amp_u[k] + amp_u[k + 1]))
            ax.fill_between(z_seg_u, [y_bot - r for r in r_seg_u], [y_bot + r for r in r_seg_u], facecolor=col_u, edgecolor=col_u, lw=0.6)

        ax.plot(zn, y_top + scale_r * rn, "-", color="#222222", lw=1.0)
        ax.plot(zn, y_top - scale_r * rn, "-", color="#222222", lw=1.0)
        ax.plot(zu, y_bot + scale_r * ru, "-", color="#222222", lw=1.0)
        ax.plot(zu, y_bot - scale_r * ru, "-", color="#222222", lw=1.0)

        # Clamps at z = +-0.5
        for yc in (y_top, y_bot):
            for xc in (-0.54, 0.50):
                ax.add_patch(Rectangle((xc, yc - 0.30), 0.04, 0.60, facecolor="#404652", edgecolor="#1e222a", lw=0.8, zorder=5))

        ax.axhline(0.0, color="0.7", ls=":", lw=0.8)
        n_state = "PINCHED OFF" if min_ratio_newt[idx] < 0.025 else f"$A_{{\\min}}/A_{{\\max}} = {min_ratio_newt[idx]:.2f}$"
        ax.text(-0.48, y_top + 0.34, f"Newtonian ($\\mathrm{{Wi}}=0$): {n_state}", fontsize=7.9, color=COLORS["crimson"], fontweight="bold")
        ax.text(-0.48, y_bot + 0.34, f"UCM Maxwell ($\\mathrm{{Wi}}=1$): $A_{{\\min}}/A_{{\\max}} = {maxwell_runs[1.0][1][idx]:.2f}$", fontsize=7.9, color=COLORS["cobalt"], fontweight="bold")

        ax.set(
            title=f"1% defect stretched to Hencky strain $\\varepsilon = {eps:.2f}$",
            xlabel="normalized axial coordinate $z / L(t)$",
            xlim=(-0.57, 0.57),
            ylim=(-1.02, 1.12),
        )
        ax.set_yticks([])
        ax.text(0.97, 0.96, "(a)", transform=ax.transAxes, ha="right", va="top", fontweight="bold", fontsize=9.5)

        # ---- Right panel: A_min / A_max vs Hencky strain across Wi
        bx.axvline(eps_break, color="0.45", ls=":", lw=1.0)
        bx.text(eps_break - 0.08, 0.73, r"$\varepsilon_b = \ln(1/a)$", ha="right", va="center", fontsize=7.5, color="0.35")

        curves = [
            ("Newtonian ($\\mathrm{Wi}=0$)", min_ratio_newt, COLORS["crimson"], "-"),
            ("UCM $\\mathrm{Wi}=0.4$", maxwell_runs[0.4][1], COLORS["coral"], "--"),
            ("UCM $\\mathrm{Wi}=0.6$", maxwell_runs[0.6][1], COLORS["plum"], "-."),
            ("UCM $\\mathrm{Wi}=1.0$", maxwell_runs[1.0][1], COLORS["cobalt"], "-"),
            ("UCM $\\mathrm{Wi}=2.0$", maxwell_runs[2.0][1], COLORS["cerulean"], ":"),
        ]
        for label, series, col, ls in curves:
            bx.plot(eps_grid, series, ls, color=col, lw=0.75, alpha=0.22)
            bx.plot(eps_grid[: idx + 1], series[: idx + 1], ls, color=col, lw=1.9, label=label)
            bx.plot(eps, series[idx], "o", color=col, ms=4.8, zorder=6)

        bx.text(
            0.03,
            0.06,
            r"$\mathrm{Wi} < 1/2$: runaway necking" + "\n" + r"$\mathrm{Wi} > 1/2$: strain hardening arrests defect",
            transform=bx.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.6,
            color=COLORS["cobalt"],
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLORS["cobalt"], "alpha": 0.92, "lw": 0.9},
        )
        bx.set(
            title=r"Necking arrest above $\mathrm{Wi} = 1/2$ (41-slice model)",
            xlabel=r"nominal Hencky strain $\varepsilon$",
            ylabel=r"thin-slice area ratio $A_{\min} / A_{\max}$",
            xlim=(0.0, 5.5),
            ylim=(-0.03, 1.12),
        )
        bx.legend(loc="lower left", bbox_to_anchor=(0.01, 0.25), fontsize=7.3)
        bx.text(0.96, 0.96, "(b)", transform=bx.transAxes, ha="right", va="top", fontweight="bold", fontsize=9.5)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "filament_necking_hardening.gif", duration_ms=85, start_hold=6, end_hold=18, colors=128)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_rotor_inertia_ringing()
    make_falling_ball_basset()
    make_filament_necking_hardening()


if __name__ == "__main__":
    main()
