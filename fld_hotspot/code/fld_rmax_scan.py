"""
Maximum radius of the normal region (T > T_c) as a function of the initial
excess energy  Delta Q_0 = Delta E / (C_Vc T_c l_c^3)  (dimensionless; Delta E
is the total excess energy), at fixed peak temperature.

Units: lengths in l_c (mean free path at T_c), times in l_c^2 / D_c, so D_c = 1.

The initial profile is the Gaussian of fld_hotspot.py,
    q(r,0) = q_bg + (q_pk - q_bg) exp(-r^2/r0^2),
so  Delta Q_0 = 4 pi * (pi^{3/2}/(4 pi)) (q_pk - q_bg) (r0/l_c)^3
             = (pi^{3/2}/2) (T_pk^2 - T_bg^2) (r0/l_c)^3   (T in units of T_c),
which fixes r0 (in l_c) and hence eps = l_c / r0 for the solver.

Unit conversion from the solver (r in r0, t in r0/v_F):
    r [l_c]          = r_code * r0
    t [l_c^2/D_c]    = t_code * r0 / 3          (D_c = v_F l_c / 3)

In the pure diffusion limit (no flux limiting) the problem has no length
scale, and R_max = c(T_pk, T_bg) Delta Q_0^{1/3} exactly (c = 0.588, 0.500,
0.430 for T_pk = 3, 10, 30 and T_bg = 0.7); deviations from this line
measure the effect of the flux limiter. The plain scan obtains c from one
extra diffusion run.

With --compare, every case is also run in the pure diffusion limit
(lambda = 1/3 everywhere), and the plot shows the compensated radius
R_max / Delta Q_0^{1/3} and the lifetime for both. At small Delta Q_0 the
edge of the normal region free-streams; free streaming also has no length
scale, so R_max ~ Delta Q_0^{1/3} again but with a larger coefficient, and
t_life ~ r0/v_F ~ Delta Q_0^{1/3} instead of Delta Q_0^{2/3}.

Usage:
    python fld_rmax_scan.py [--tpeak 100] [--tbg 0.7] [--nq 10] [--qmin 1e2] [--qmax 1e4]
                            [--compare] [--runi R] [--n N] [--dr 0.025] [--rmax R]
                            [--replot TXT]
"""
import argparse
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fld_hotspot as fh
from fld_radius import hot_radius

# Delta Q_0 = GAUSS * (T_pk^2 - T_bg^2) * r0^3, from integrating the Gaussian
# excess (q_pk - q_bg) exp(-r^2/r0^2) over all space, with q = T^2/2
GAUSS = np.pi**1.5 / 2.0


def r0_from_dq(dq0, T_pk, T_bg):
    """Initial Gaussian width r0 [l_c] giving dimensionless excess energy dq0."""
    return (dq0 / (GAUSS * (fh.t2(T_pk) - fh.t2(T_bg))))**(1.0 / 3.0)


def lam_diffusion(R):
    """Flux limiter switched off: lambda = 1/3 (pure diffusion)."""
    return np.full_like(np.asarray(R, dtype=float), 1.0 / 3.0)


def box_radius(T_pk, T_bg, warm_tol=1e-3):
    """Outer radius (in r0) such that spreading all the excess energy over
    the box would raise q_bg by at most warm_tol.

    Total excess / 4 pi in code units is (q_pk - q_bg) sqrt(pi)/4 (Gaussian),
    and the box volume / 4 pi is R^3/3. A box that is too small lets the
    hot spot warm its own background, which inflates the normal region; this
    matters at high T_pk, where the excess per r0^3 is large.
    """
    excess = 0.5 * (fh.t2(T_pk) - fh.t2(T_bg)) * np.sqrt(np.pi) / 4.0
    return max(150.0, (3.0 * excess / warm_tol)**(1.0 / 3.0))


def uniform_extent(T_pk, T_bg):
    """Extent (in r0) of the uniform fine grid: 25% beyond the energy-bound
    radius, so the edge of the normal region never reaches coarse cells."""
    r_bound = r_bound_coeff(T_bg) * (GAUSS * (fh.t2(T_pk) - fh.t2(T_bg)))**(1.0 / 3.0)
    return max(20.0, 1.25 * r_bound)


def run_one(dq0, T_pk, T_bg, nt=600, diffusion=False, r_uni=None, n=None,
            dr=0.025, r_max=None):
    """Solve one case and return R_max, t_max, t_life (in l_c, l_c^2/D_c)
    together with the full R_out(t) curve.

    diffusion=True replaces the flux limiter by lambda = 1/3.
    r_uni, n: extent (in r0) and number of the uniform grid cells; by default
    r_uni = uniform_extent(T_pk, T_bg) and n = r_uni / dr.
    r_max: outer box radius in r0; default box_radius(T_pk, T_bg)."""
    r_uni = uniform_extent(T_pk, T_bg) if r_uni is None else r_uni
    n = int(round(r_uni / dr)) if n is None else n
    r_max = box_radius(T_pk, T_bg) if r_max is None else r_max
    r0 = r0_from_dq(dq0, T_pk, T_bg)
    # the solver works in units of r0, where the only parameter is l_c/r0;
    # with lengths measured in l_c this is simply 1/r0
    eps = 1.0 / r0
    # set the solver's module-level parameters
    fh.T_PEAK, fh.T_BG, fh.R_MAX = T_pk, T_bg, r_max
    fh.R_UNI, fh.N = r_uni, n
    t_end = 3000.0 / eps              # ~2x the diffusion-limit lifetime (code units)
    lam_saved = fh.lam
    if diffusion:
        fh.lam = lam_diffusion
    try:
        # if the normal region outlives the run (flux limiting lengthens the
        # lifetime), repeat with a 10x longer run, up to 5 times
        for attempt in range(6):
            # dense log-spaced output, so R_max and t_life are resolved to ~1.5%
            t_out = np.concatenate([[0.0], np.geomspace(1e-4 * t_end, t_end, nt)])
            rc, t, q, E = fh.solve(eps, t_out)
            T = fh.t_of_q(q)
            R_out, _ = hot_radius(rc, T, 1.0)
            alive = np.nonzero(R_out > 0)[0]      # output times with a normal region
            if alive[-1] < len(t) - 1:
                break
            t_end *= 10.0
        else:
            raise RuntimeError(f"DQ0={dq0:g}: normal region survives to t_end")
    finally:
        fh.lam = lam_saved                        # always restore the limiter
    k = np.argmax(R_out)                          # output time of maximum radius
    # convert to l_c and l_c^2/D_c units
    r_phys, t_phys = rc * r0, t * r0 / 3.0
    res = dict(dq0=dq0, r0=r0, eps=eps,
               R_max=R_out[k] * r0, t_max=t_phys[k],
               t_life=t_phys[alive[-1] + 1],
               t=t_phys, R_out=R_out * r0,
               dE_drift=abs(E[-1] - E[0]) / E[0])
    print(f"{'diff' if diffusion else 'FLD '} DQ0 = {dq0:9.4g}  r0 = {r0:.4g}  l_c/r0 = {eps:7.4g}  "
          f"R_max = {res['R_max']:.4g}  "
          f"t_max = {res['t_max']:.4g}  t_life = {res['t_life']:.4g}", flush=True)
    return res


def r_bound_coeff(T_bg):
    """Coefficient of the energy bound R_max <= c * Delta Q_0^{1/3} l_c.

    T >= T_bg everywhere, so a normal ball of radius R holds excess energy
    >= (q_c - q_bg) (4 pi/3) R^3 with q_c = 1/2, q_bg = T_bg^2/2."""
    return (3.0 / (2.0 * np.pi * (1.0 - fh.t2(T_bg))))**(1.0 / 3.0)


def plot_compare(txtfile, T_pk, T_bg):
    """Plot an FLD vs pure-diffusion scan from its saved table."""
    d = np.loadtxt(datapath(txtfile))
    dqs = d[:, 0]
    Rf, Rd, tmf, tmd, tlf, tld = d[:, 3], d[:, 4], d[:, 5], d[:, 6], d[:, 7], d[:, 8]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axs[0]
    # compensated radius: flat lines mean R_max ~ Delta Q_0^{1/3}
    ax.semilogx(dqs, Rf / dqs**(1 / 3), "o-", ms=4, label="FLD")
    ax.semilogx(dqs, Rd / dqs**(1 / 3), "s--", ms=3,
                label=r"pure diffusion ($\lambda=1/3$)")
    c = r_bound_coeff(T_bg)
    ax.axhline(c, color="k", ls=":", lw=1,
               label=rf"energy bound ${c:.3f}$")
    ax.set_xlabel(r"$\Delta Q_0 = \Delta E/(C_{Vc}T_c\,\ell_c^3)$")
    ax.set_ylabel(r"$R_{\max}/\Delta Q_0^{1/3}$  $[\ell_c]$")
    ax.set_title(rf"$T_{{pk}}={T_pk:g}\,T_c$, $T_{{bg}}={T_bg:g}\,T_c$")
    ax.set_ylim(0, 1.1 * c)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.38))
    sec = ax.secondary_xaxis("top", functions=(
        lambda x: 1.0 / r0_from_dq(np.maximum(x, 1e-30), T_pk, T_bg),
        lambda e: GAUSS * (fh.t2(T_pk) - fh.t2(T_bg)) / np.maximum(e, 1e-30)**3))
    sec.set_xlabel(r"$\ell_c/r_0$")

    ax = axs[1]
    ax.loglog(dqs, tlf, "o-", ms=4, label=r"$t_{\rm life}$ FLD")
    ax.loglog(dqs, tld, "s--", ms=3, label=r"$t_{\rm life}$ pure diffusion")
    ax.loglog(dqs, tmf, "o-", ms=3, alpha=0.6, label=r"$t_{\max}$ FLD")
    ax.loglog(dqs, tmd, "s--", ms=2, alpha=0.6, label=r"$t_{\max}$ pure diffusion")
    # reference slopes, anchored at the ends of the scan
    ax.loglog(dqs, tld[-1] * (dqs / dqs[-1])**(2 / 3), "k:", lw=1,
              label=r"$\propto\Delta Q_0^{2/3}$")
    ax.loglog(dqs, tlf[0] * (dqs / dqs[0])**(1 / 3), "k-.", lw=1,
              label=r"$\propto\Delta Q_0^{1/3}$")
    ax.set_xlabel(r"$\Delta Q_0$")
    ax.set_ylabel(r"time  $[\ell_c^2/D_c]$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = txtfile.replace(".txt", ".png")
    fig.savefig(figpath(out), dpi=130)
    plt.close(fig)
    print(f"saved {out}, {txtfile}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tpeak", type=float, default=100.0)
    ap.add_argument("--tbg", type=float, default=0.7)
    ap.add_argument("--nq", type=int, default=10)
    ap.add_argument("--qmin", type=float, default=1e2)
    ap.add_argument("--qmax", type=float, default=1e4)
    ap.add_argument("--compare", action="store_true",
                    help="also run pure diffusion (lambda = 1/3) and plot both")
    ap.add_argument("--runi", type=float, default=None,
                    help="extent of uniform grid, in r0 (default: 1.25 x energy-bound radius)")
    ap.add_argument("--n", type=int, default=None,
                    help="number of uniform cells (default: runi/dr)")
    ap.add_argument("--dr", type=float, default=0.025,
                    help="uniform cell width in r0, used when --n is not given")
    ap.add_argument("--rmax", type=float, default=None,
                    help="outer box radius in r0 (default: background warms by < 1e-3 in q)")
    ap.add_argument("--wall", type=float, default=None,
                    help="wall-scattering length a*d in l_c, 1/l_eff = 1/l + 1/(a d) "
                         "(sphere inside a slab; default: no walls)")
    ap.add_argument("--replot", metavar="TXT",
                    help="redraw a --compare plot from its saved table, no runs")
    ap.add_argument("--eos", default="normal", choices=fh.seos.EOS_NAMES,
                    help="equation of state below T_c (superfluid_eos.py)")
    a = ap.parse_args()
    fh.EOS = a.eos
    if a.replot:
        plot_compare(a.replot, a.tpeak, a.tbg)
        raise SystemExit

    dqs = np.geomspace(a.qmin, a.qmax, a.nq)      # log-spaced Delta Q_0 values
    fh.WALL = a.wall
    wtag = "" if a.wall is None else f"_wall{a.wall:.4g}"
    if a.eos != "normal":
        wtag += f"_{a.eos}"

    if a.compare:
        tag = f"Tp{a.tpeak:g}_Tb{a.tbg:g}{wtag}_dq{a.qmin:g}-{a.qmax:g}_compare"
        fld = [run_one(dq, a.tpeak, a.tbg, r_uni=a.runi, n=a.n, dr=a.dr, r_max=a.rmax) for dq in dqs]
        dif = [run_one(dq, a.tpeak, a.tbg, diffusion=True, r_uni=a.runi, n=a.n, dr=a.dr, r_max=a.rmax)
               for dq in dqs]
        get = lambda res, key: np.array([r[key] for r in res])
        r0 = get(fld, "r0")
        np.savetxt(datapath(f"fld_rmax_scan_{tag}.txt"),
                   np.column_stack([dqs, r0, get(fld, "eps"),
                                    get(fld, "R_max"), get(dif, "R_max"),
                                    get(fld, "t_max"), get(dif, "t_max"),
                                    get(fld, "t_life"), get(dif, "t_life")]),
                   header="Delta_Q0  r0[l_c]  l_c/r0  R_max_FLD[l_c]  R_max_diff[l_c]  "
                          "t_max_FLD  t_max_diff  t_life_FLD  t_life_diff  "
                          "(times in l_c^2/D_c)", fmt="%.6g")

        plot_compare(f"fld_rmax_scan_{tag}.txt", a.tpeak, a.tbg)
        raise SystemExit
    results = [run_one(dq, a.tpeak, a.tbg, r_uni=a.runi, n=a.n, dr=a.dr, r_max=a.rmax) for dq in dqs]
    tag = f"Tp{a.tpeak:g}_Tb{a.tbg:g}_dq{a.qmin:g}-{a.qmax:g}"

    R_max = np.array([r["R_max"] for r in results])
    t_max = np.array([r["t_max"] for r in results])
    t_life = np.array([r["t_life"] for r in results])
    eps = np.array([r["eps"] for r in results])
    r0 = np.array([r["r0"] for r in results])
    np.savetxt(datapath(f"fld_rmax_scan_{tag}.txt"),
               np.column_stack([dqs, r0, eps, R_max, t_max, t_life]),
               header="Delta_Q0  r0[l_c]  l_c/r0  R_max[l_c]  "
                      "t_at_Rmax[l_c^2/D_c]  t_life[l_c^2/D_c]", fmt="%.6g")

    # diffusion is scale-free, so a single run fixes R_max / Delta Q_0^{1/3}
    rd = run_one(dqs[-1], a.tpeak, a.tbg, diffusion=True, r_uni=a.runi,
                 n=a.n, dr=a.dr, r_max=a.rmax)
    c_diff = rd["R_max"] / dqs[-1]**(1.0 / 3.0)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axs[0]
    ax.loglog(dqs, R_max, "o-", label="FLD")
    ax.loglog(dqs, c_diff * dqs**(1.0 / 3.0), "k--", lw=1,
              label=rf"diffusion limit ${c_diff:.3f}\,\Delta Q_0^{{1/3}}$")
    ax.set_xlabel(r"$\Delta Q_0 = \Delta E/(C_{Vc}T_c\,\ell_c^3)$")
    ax.set_ylabel(r"$R_{\max}$ of region $T>T_c$  $[\ell_c]$")
    ax.set_title(rf"$T_{{pk}}={a.tpeak:g}\,T_c$, $T_{{bg}}={a.tbg:g}\,T_c$")
    ax.legend(fontsize=8)
    # top axis: l_c/r0 corresponding to each Delta Q_0 (forward and inverse maps)
    sec = ax.secondary_xaxis("top", functions=(
        lambda x: 1.0 / r0_from_dq(np.maximum(x, 1e-30), a.tpeak, a.tbg),
        lambda e: GAUSS * (fh.t2(a.tpeak) - fh.t2(a.tbg)) / np.maximum(e, 1e-30)**3))
    sec.set_xlabel(r"$\ell_c/r_0$")

    ax = axs[1]
    cmap = plt.get_cmap("viridis")
    for j, r in enumerate(results):
        m = r["t"] > 0
        ax.plot(r["t"][m], r["R_out"][m], color=cmap(j / (len(results) - 1)),
                label=rf"$\Delta Q_0={r['dq0']:.3g}$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$t$  $[\ell_c^2/D_c]$")
    ax.set_ylabel(r"$R_{\rm n}(t)$  $[\ell_c]$")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figpath(f"fld_rmax_scan_{tag}.png"), dpi=130)
    print(f"saved fld_rmax_scan_{tag}.png, fld_rmax_scan_{tag}.txt")
