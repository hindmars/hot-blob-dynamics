"""
Numerical solution of the flux-limited diffusion (FLD) equation for a
spherically symmetric Fermi-liquid hot spot (see fermi_liquid_fld.tex).

Dimensionless units used inside this script:
    r in units of r0 (1/e radius of the initial Gaussian energy excess)
    t in units of r0 / v_F
    q = E / (C_Vc T_c),  T / T_c = sqrt(2 q)  (normal Fermi liquid)
    eps = l_c / r0
With EOS != "normal" (superfluid_eos.py), q is the total energy density
including the condensation energy below T_c, T = t_of_q(q), and the flux is
written in terms of the quasiparticle energy q_N = (T/T_c)^2/2 (normal
conductivity): q -> q_N in the flux, mean free path and R below.
(fld_rmax_scan.py converts results to l_c and l_c^2/D_c units.)

Equation (DIM = 3, spherical; DIM = 2 gives the cylindrical version, with
r^2 -> r, for a hot column in a slab with insulating top and bottom):
    dq/dt = (1/r^2) d/dr ( lambda(R) * eps * r^2 / (2 q) * dq/dr ),
    R = (eps/2) |dq/dr| / q^2,
    lambda(R) = (coth R - 1/R) / R          (Levermore-Pomraning)

Discretisation: conservative finite volumes on spherical shells,
zero-flux at r = 0 and at r = r_max, time integration by scipy BDF.

Usage:
    python fld_hotspot.py [eps ...] [--tpeak T] [--tbg T] [--rmax R] [--n N]
                          [--tend t ...] [--nt NT] [--rplot R]
"""
import time
import numpy as np
from paths import datapath, figpath
from scipy.integrate import solve_ivp
from scipy.sparse import diags
import matplotlib
matplotlib.use("Agg")            # draw to files only, no display needed
import matplotlib.pyplot as plt
import superfluid_eos as seos

# ---------------- parameters ----------------
# These module-level values are the defaults. They are overwritten by the
# command-line options below, or by assigning e.g. fld_hotspot.T_PEAK = 100
# when the module is imported (as fld_rmax_scan.py does).
T_PEAK = 1.0      # initial central temperature / T_c
T_BG = 0.1        # background temperature / T_c (must be > 0: ln q)
R_MAX = 20.0      # outer boundary (units of r0)
N = 800           # number of uniform cells in r < R_UNI
R_UNI = 20.0      # extent of uniform grid; beyond it cells grow
GROW = 1.02       # geometric growth factor per cell beyond R_UNI
PROGRESS = False  # print solver time every 20 s
NT = 60           # number of output times (log-spaced)
R_PLOT = None     # plot range in r (None: automatic)
DIM = 3           # 3: spherical hot spot; 2: cylindrical column in a slab
WALL = None       # wall-scattering length a*d in units of l_c (None: no walls);
                  # the mean free path becomes 1/l_eff = 1/l + 1/(a d)
EOS = "normal"    # equation of state below T_c: "normal", "gl_wc", "gl_sc", "bcs"


def q_of_t(t):
    """Energy density q at temperature t = T/T_c (current EOS)."""
    return seos.q_of_t(t, EOS)


def t_of_q(q):
    """Temperature T/T_c at energy density q (current EOS)."""
    return seos.t_of_q(q, EOS)


def t2(t):
    """2 q(t): equals t^2 for the normal Fermi liquid. Formulas written with
    T^2 for energies (e.g. T_pk^2 - T_bg^2) become t2(T_pk) - t2(T_bg)."""
    return 2.0 * q_of_t(t)


def qn_of_q(q):
    """Quasiparticle energy q_N = t^2/2 that drives the flux."""
    if EOS == "normal":
        return q
    return 0.5 * t_of_q(q)**2


def lam(R):
    """Levermore-Pomraning flux limiter lambda(R) = (coth R - 1/R)/R.

    lambda -> 1/3 for R -> 0 (diffusion) and lambda -> 1/R for R -> infinity
    (free streaming, |flux| -> v_F E).

    For small R the closed form suffers from cancellation between coth R
    and 1/R, so a Taylor series is used for R < 0.1. The series is taken to
    order R^6 so that the two branches match to ~1e-9 at R = 0.1: a visible
    kink in lambda(R) makes the implicit solver's Newton iterations stall
    (an earlier two-term series switched at R = 1e-3 slowed some runs by a
    factor of ~10^5).
    """
    R = np.asarray(R, dtype=float)
    out = np.empty_like(R)
    small = R < 0.1
    R2 = R[small]**2
    out[small] = 1.0 / 3.0 - R2 / 45.0 + 2.0 * R2**2 / 945.0 - R2**3 / 4725.0
    Rl = R[~small]
    out[~small] = (1.0 / np.tanh(Rl) - 1.0 / Rl) / Rl
    return out


def make_grid(r_max=None, n=None):
    """Radial grid of spherical shells.

    Uniform cells (n of them) out to R_UNI, where the hot spot and its halo
    need resolving; beyond that the cell width grows geometrically by GROW
    per cell out to r_max, which only holds slowly-warming background. This
    keeps the cell count ~1000 even for r_max = 150.

    Returns
        rf  : cell faces, rf[0] = 0
        rc  : cell centres
        vol : shell volumes divided by 4 pi, (rf_out^3 - rf_in^3)/3
              (DIM = 2: annulus areas divided by 2 pi, (rf_out^2 - rf_in^2)/2)
    """
    # defaults are read at call time, so changes to N/R_MAX take effect
    r_max = R_MAX if r_max is None else r_max
    n = N if n is None else n
    r_uni = min(R_UNI, r_max)
    rf = np.linspace(0.0, r_uni, n + 1)          # faces of the uniform part
    dr = rf[1] - rf[0]
    while rf[-1] < r_max:                        # append growing cells
        dr *= GROW
        rf = np.append(rf, rf[-1] + dr)
    rf[-1] = max(rf[-1], r_max)
    rc = 0.5 * (rf[1:] + rf[:-1])                # centres
    vol = (rf[1:]**DIM - rf[:-1]**DIM) / DIM     # shell volume / 4pi (2D: area / 2pi)
    return rf, rc, vol


def initial_q(rc):
    """Initial condition: Gaussian energy excess on a uniform background,
    q = q_bg + (q_pk - q_bg) exp(-r^2/r0^2), with r in units of r0."""
    q_pk, q_bg = q_of_t(T_PEAK), q_of_t(T_BG)    # normal: q = (T/T_c)^2 / 2
    return q_bg + (q_pk - q_bg) * np.exp(-rc**2)


def mfp(qf, eps):
    """Mean free path in units of r0 at energy density qf.

    Bulk Fermi liquid: l = l_c/(2q) = eps/(2q). With slab walls (WALL = a d
    in units of l_c, i.e. a d/r0 = WALL * eps in code units), quasiparticles
    also scatter off the walls, and the rates add (Matthiessen):
        1/l_eff = 1/l + 1/(a d),
    so that l_eff <= a d. a ~ 1 for diffusely scattering walls."""
    ell = eps / (2.0 * qf)
    if WALL is not None:
        ell = 1.0 / (1.0 / ell + 1.0 / (WALL * eps))
    return ell


def rhs_factory(eps, rf, rc, vol):
    """Build dq/dt = rhs(t, q) for the method-of-lines ODE system.

    Finite-volume form: the energy in cell i changes by the net flux
    through its two faces,
        dq_i/dt = -(A_out F_out - A_in F_in) / V_i,
    so total energy is conserved to round-off (only the boundary fluxes,
    both set to zero, could change it).
    """
    dr = np.diff(rc)                              # centre spacing at faces
    area = rf[1:-1]**(DIM - 1)                    # interior faces / 4pi (2D: / 2pi)
    last = [time.time()]                          # for progress printing

    def rhs(t, q):
        if PROGRESS and time.time() - last[0] > 20:
            last[0] = time.time()
            print(f"    t = {t:.4g}", flush=True)
        # quasiparticle energy (= q for the normal EOS); guard against tiny
        # negative values from solver overshoot, since the flux contains
        # 1/q and 1/q^2
        q = np.maximum(qn_of_q(q), 1e-14)
        # gradient at each interior face from the two neighbouring centres
        dq = (q[1:] - q[:-1]) / dr
        # q at the face: geometric mean (natural for a flux ~ d(ln q)/dr)
        qf = np.sqrt(q[1:] * q[:-1])
        # mean free path at the face (bulk l_c/(2q), limited by walls if WALL)
        ell = mfp(qf, eps)
        # gradient parameter R = l |grad E| / E
        R = ell * np.abs(dq) / qf
        # FLD flux: lambda(R) * v_F * l * (-dq/dr), in units of v_F C_Vc T_c
        flux = -lam(R) * ell * dq
        F = np.zeros(len(q) + 1)                  # area-weighted flux at all faces
        F[1:-1] = area * flux                     # F[0] = F[-1] = 0: no flux at r=0, r_max
        return -(F[1:] - F[:-1]) / vol            # net inflow / cell volume

    return rhs


def solve(eps, t_out):
    """Integrate from the initial condition and return the solution at the
    times t_out.

    The system is stiff (fast diffusion where q is small), so an implicit
    method (BDF) is used. Each cell couples only to its neighbours, so the
    Jacobian is tridiagonal; telling solve_ivp this makes its finite-
    difference Jacobian and linear solves cheap.

    Returns rc, t, q[t, r], E_tot[t] (excess energy over the background
    q_bg = q(T_BG), / 4 pi, as a check on conservation).
    """
    rf, rc, vol = make_grid()
    rhs = rhs_factory(eps, rf, rc, vol)
    q0 = initial_q(rc)
    n = len(rc)
    sparsity = diags([1, 1, 1], [-1, 0, 1], shape=(n, n))
    sol = solve_ivp(rhs, (0.0, t_out[-1]), q0, method="BDF",
                    t_eval=t_out, jac_sparsity=sparsity,
                    rtol=1e-6, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    q = sol.y.T                                   # shape (nt, nr)
    E_tot = ((q - q_of_t(T_BG)) * vol).sum(axis=1)
    return rc, sol.t, q, E_tot


def tag():
    """Filename tag recording the temperatures, so runs don't overwrite."""
    etag = "" if EOS == "normal" else f"{EOS}_"
    return f"Tp{T_PEAK:g}_Tb{T_BG:g}_{etag}"


def run(eps, t_end=None):
    """Solve for one value of eps = l_c/r0, save the data (.npz) and plot
    temperature profiles and a T(r,t) colour map (.png)."""
    # default time range: one diffusion time r0^2/D_c = 3/eps
    t_end = 3.0 / eps if t_end is None else t_end
    # log-spaced output times, since the evolution spans several decades
    t_out = np.concatenate([[0.0], np.geomspace(1e-3 * t_end, t_end, NT)])
    print(f"eps = {eps:g}: solving to t = {t_end:g}", flush=True)
    rc, t, q, E = solve(eps, t_out)
    T = t_of_q(q)                                 # T / T_c
    print(f"eps = {eps:g}: t_end = {t_end:g}, "
          f"relative energy drift = {abs(E[-1] - E[0]) / E[0]:.2e}, "
          f"T(0, t_end) = {T[-1, 0]:.3f}", flush=True)

    np.savez(datapath(f"fld_hotspot_{tag()}eps{eps:g}.npz"), r=rc, t=t, q=q, T=T, eps=eps,
             T_peak=T_PEAK, T_bg=T_BG)

    # left panel: T(r) at 9 times spread through the run
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    idx = np.unique(np.linspace(0, len(t) - 1, 9).astype(int))
    cmap = plt.get_cmap("viridis")
    for k, i in enumerate(idx):
        axs[0].plot(rc, T[i], color=cmap(k / (len(idx) - 1)),
                    label=f"t = {t[i]:.3g}")
    axs[0].set_xlim(0, R_PLOT if R_PLOT else min(R_MAX, max(4.0, 1.3 * t_end + 3)))
    axs[0].set_xlabel(r"$r/r_0$")
    axs[0].set_ylabel(r"$T/T_c$")
    axs[0].set_title(rf"Temperature profiles, $\ell_c/r_0 = {eps:g}$")
    axs[0].legend(fontsize=8)
    logT = T_PEAK / T_BG > 20                     # wide T range: use log scales
    if logT:
        axs[0].set_yscale("log")

    # right panel: colour map of T over (r, log t); t = 0 omitted for log axis
    tt, rr = np.meshgrid(t[1:], rc, indexing="ij")
    norm = matplotlib.colors.LogNorm(vmin=T_BG, vmax=T_PEAK) if logT else None
    pc = axs[1].pcolormesh(rr, tt, T[1:], shading="auto", cmap="inferno",
                           norm=norm)
    axs[1].set_yscale("log")
    axs[1].set_xlim(axs[0].get_xlim())
    axs[1].set_xlabel(r"$r/r_0$")
    axs[1].set_ylabel(r"$t\,v_F/r_0$")
    axs[1].set_title(r"$T(r,t)/T_c$")
    fig.colorbar(pc, ax=axs[1])
    fig.tight_layout()
    fig.savefig(figpath(f"fld_hotspot_{tag()}eps{eps:g}.png"), dpi=130)
    plt.close(fig)
    return rc, t, T


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eps", nargs="*", type=float, default=[0.01, 0.1, 1.0],
                    help="l_c / r0 values")
    ap.add_argument("--tpeak", type=float, default=T_PEAK, help="T(0,0)/T_c")
    ap.add_argument("--tbg", type=float, default=T_BG, help="T_background/T_c")
    ap.add_argument("--rmax", type=float, default=R_MAX, help="outer radius / r0")
    ap.add_argument("--n", type=int, default=N,
                    help="number of uniform cells in r < 20")
    ap.add_argument("--tend", type=float, nargs="*", default=None,
                    help="end time(s) in r0/v_F, one per eps (default 3/eps)")
    ap.add_argument("--nt", type=int, default=NT, help="number of output times")
    ap.add_argument("--rplot", type=float, default=None, help="plot range in r")
    a = ap.parse_args()
    # overwrite the module-level defaults with the command-line values
    T_PEAK, T_BG, R_MAX, N, R_PLOT = a.tpeak, a.tbg, a.rmax, a.n, a.rplot
    PROGRESS = True
    NT = a.nt
    tends = a.tend or [None] * len(a.eps)
    results = {eps: run(eps, te) for eps, te in zip(a.eps, tends)}

    # summary plot: central temperature vs time for all eps
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for eps, (rc, t, T) in results.items():
        ax.loglog(t[1:], T[1:, 0], label=rf"$\ell_c/r_0 = {eps:g}$")
    ax.axhline(T_BG, color="gray", ls=":", label="background")
    ax.set_xlabel(r"$t\,v_F/r_0$")
    ax.set_ylabel(r"$T(0,t)/T_c$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figpath(f"fld_hotspot_{tag()}Tcentre.png"), dpi=130)
