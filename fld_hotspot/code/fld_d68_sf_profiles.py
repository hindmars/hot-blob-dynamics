"""
Temperature profiles and normal-region trajectories R_out(t) in the 6.8 um
slab (walls a = 1, T_pk = 10 T_c, FLD) for the Fermi-liquid background
(EOS "normal") and the equilibrium superfluid backgrounds "gl_sc" and "bcs"
(superfluid_eos.py).

Cases: Delta E = 0.1, 1, 10 keV; sphere (point deposit) and column (deposit
across the slab); T_bg = 0.7 and 0.9 T_c.

Profiles are stored at t = (0.25, 0.5, 1, 1.5, 2) x t_max of the Fermi-liquid
run, so that all EOS are compared at the same physical times.

Energy partition at the time of maximum radius:
    f_in   = excess energy inside R_out / Delta E
    w_halo = (radius where T falls to T_bg + 0.1 (T_c - T_bg)) - R_out
             (width of the warm superfluid halo ahead of the normal region)

Writes
  fld_d68_sf_profiles.npz       all R_out(t) and stored profiles
  fld_d68_sf_profiles.txt       R_max, t_max, t_life, f_in, w_halo
  fld_d68_sf_Rt_Tb0.7.png, fld_d68_sf_Rt_Tb0.9.png   R_out(t)
  fld_d68_sf_T_sphere_Tb0.7.png, fld_d68_sf_T_column_Tb0.7.png  T(r) profiles
  (and Tb0.9 versions)

Usage:
    python fld_d68_sf_profiles.py [--replot]
"""
import argparse
from multiprocessing import Pool
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fld_hotspot as fh
from fld_radius import hot_radius
from fld_d68_lowE import EU, L_C, T_UNIT, D

T_PK = 10.0
A_WALL = 1.0
ES = [0.1, 1.0, 10.0]
TBGS = [0.7, 0.9]
GEOMS = ["sphere", "column"]
EOSS = ["normal", "gl_sc", "bcs"]
FRACS = [0.25, 0.5, 1.0, 1.5, 2.0]
NS = 1.0e3 * T_UNIT                   # ns per l_c^2/D_c
LABEL = {"normal": "Fermi liquid", "gl_sc": "GL (strong coupling)", "bcs": "BCS"}
LS = {"normal": "-", "gl_sc": ":", "bcs": "--"}


def setup(geom, E, tb, eos):
    """Set the solver globals exactly as the scan scripts do; return r0, eps."""
    fh.EOS, fh.WALL = eos, A_WALL * D / L_C
    if geom == "sphere":
        import fld_rmax_scan as s
        fh.DIM = 3                          # fld_slab_scan sets 2 on import
    else:
        import fld_slab_scan as s
        fh.DIM = 2
    r0 = s.r0_from_dq(E / EU[geom], T_PK, tb)
    r_uni = s.uniform_extent(T_PK, tb)
    fh.T_PEAK, fh.T_BG, fh.R_MAX = T_PK, tb, s.box_radius(T_PK, tb)
    fh.R_UNI, fh.N = r_uni, int(round(r_uni / 0.025))
    return r0, 1.0 / r0


def run(args):
    """One case. t_prof: profile times in l_c^2/D_c (None: none stored)."""
    geom, E, tb, eos, t_prof = args
    r0, eps = setup(geom, E, tb, eos)
    tc = lambda tphys: np.asarray(tphys) * 3.0 / r0          # to code units
    t_end = tc(0.3 * E / EU[geom]) if geom == "column" else 3000.0 / eps
    extra = [] if t_prof is None else list(tc(t_prof))
    for attempt in range(10):
        t_end = max(t_end, 1.05 * max(extra, default=0.0))
        t_out = np.unique(np.concatenate([[0.0], np.geomspace(1e-4 * t_end, t_end, 400),
                                          np.linspace(0, t_end, 1500)[1:], extra]))
        t_out = t_out[t_out <= t_end]
        rc, t, q, Eex = fh.solve(eps, t_out)
        T = fh.t_of_q(q)
        R, _ = hot_radius(rc, T, 1.0, dim=fh.DIM)
        alive = np.nonzero(R > 0)[0]
        if alive[-1] < len(t) - 1:
            break
        t_end *= 3.0
    k = int(np.argmax(R))
    # energy partition at t_max
    rf, _, vol = fh.make_grid()
    q_bg = fh.q_of_t(tb)
    ex = (q[k] - q_bg) * vol
    j = np.searchsorted(rf, R[k]) - 1
    f_in = (ex[:j].sum() + (q[k, j] - q_bg) * (R[k]**fh.DIM - rf[j]**fh.DIM) / fh.DIM) / Eex[0]
    thr = tb + 0.1 * (1.0 - tb)
    outer = np.nonzero(T[k] > thr)[0][-1]
    r_halo = rc[outer] + (T[k, outer] - thr) / (T[k, outer] - T[k, outer + 1]) * (rc[outer + 1] - rc[outer])
    res = dict(geom=geom, E=E, tb=tb, eos=eos,
               t=t * r0 / 3.0, R=R * r0, R_max=R[k] * r0, t_max=t[k] * r0 / 3.0,
               t_life=t[alive[-1] + 1] * r0 / 3.0, f_in=f_in, w_halo=(r_halo - R[k]) * r0,
               drift=abs(Eex[-1] - Eex[0]) / Eex[0])
    if t_prof is not None:
        idx = [int(np.argmin(abs(t - x))) for x in tc(t_prof)]
        m = rc * r0 < 4.0 * res["R_max"] + 1.0
        res.update(r=rc[m] * r0, T_prof=T[idx][:, m], t_prof=t[idx] * r0 / 3.0)
    print(f"{geom:6s} E={E:5g} Tbg={tb} {eos:6s} R_max={res['R_max'] * L_C:.3f} um "
          f"t_max={res['t_max'] * NS:.2f} ns t_life={res['t_life'] * NS:.2f} ns "
          f"f_in={f_in:.3f} drift={res['drift']:.1e}", flush=True)
    return res


def compute():
    cases = [(g, E, tb) for g in GEOMS for E in ES for tb in TBGS]
    with Pool(7) as pool:
        # Fermi liquid first (fixes the profile times), with a first pass for t_max
        first = pool.map(run, [(g, E, tb, "normal", None) for g, E, tb in cases])
        tp = {(r["geom"], r["E"], r["tb"]): np.array(FRACS) * r["t_max"] for r in first}
        rest = pool.map(run, [(g, E, tb, e, tp[(g, E, tb)]) for g, E, tb in cases for e in EOSS])
    out = {}
    for r in rest:
        key = f"{r['geom']}_{r['E']:g}_{r['tb']:g}_{r['eos']}"
        for k, v in r.items():
            if k not in ("geom", "eos"):
                out[f"{key}__{k}"] = v
    np.savez(datapath("fld_d68_sf_profiles.npz"), **out)
    with open(datapath("fld_d68_sf_profiles.txt"), "w") as fo:
        fo.write("# 6.8 um slab, a = 1, T_pk = 10, FLD. R in um, t in ns.\n"
                 "# geom   dE[keV] T_bg eos     R_max   t_max   t_life   f_in  w_halo[um]\n")
        for r in rest:
            fo.write(f"{r['geom']:6s} {r['E']:6g} {r['tb']:4g} {r['eos']:6s} "
                     f"{r['R_max'] * L_C:7.3f} {r['t_max'] * NS:7.2f} {r['t_life'] * NS:8.2f} "
                     f"{r['f_in']:6.3f} {r['w_halo'] * L_C:7.3f}\n")


def get(d, geom, E, tb, eos, k):
    return d[f"{geom}_{E:g}_{tb:g}_{eos}__{k}"]


def plots():
    d = np.load(datapath("fld_d68_sf_profiles.npz"))
    for tb in TBGS:
        # R_out(t)
        fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
        for i, g in enumerate(GEOMS):
            for j, E in enumerate(ES):
                ax = axs[i, j]
                for c, e in enumerate(EOSS):
                    t, R = get(d, g, E, tb, e, "t"), get(d, g, E, tb, e, "R")
                    tl = float(get(d, g, E, tb, e, "t_life"))
                    m = t <= 1.02 * tl
                    ax.plot(t[m] * NS, R[m] * L_C, LS[e], color=f"C{c}", label=LABEL[e])
                ax.set_xlim(0, None)
                ax.set_ylim(0, None)
                ax.set_title(rf"{g}, $\Delta E = {E:g}$ keV", fontsize=10)
                ax.set_xlabel(r"$t$  [ns]")
                ax.set_ylabel(r"$R_{\rm n}$  [$\mu$m]")
        axs[0, 0].legend(fontsize=8)
        fig.suptitle(rf"Normal region, 6.8 $\mu$m slab, $a = 1$, $T_{{bg}} = {tb:g}\,T_c$, "
                     rf"$T_{{pk}} = {T_PK:g}\,T_c$, FLD")
        fig.tight_layout()
        fig.savefig(figpath(f"fld_d68_sf_Rt_Tb{tb:g}.png"), dpi=130)
        plt.close(fig)

        # T(r) profiles
        for g in GEOMS:
            fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
            for ax, E in zip(axs, ES):
                tp = get(d, g, E, tb, "normal", "t_prof")
                cmap = plt.get_cmap("viridis")
                for e in EOSS:
                    r, Tp = get(d, g, E, tb, e, "r"), get(d, g, E, tb, e, "T_prof")
                    for k in range(len(tp)):
                        ax.plot(r * L_C, Tp[k], LS[e], color=cmap(k / (len(tp) - 0.5)),
                                lw=1.3, label=(rf"$t = {tp[k] * NS:.3g}$ ns" if e == "normal" else None))
                Rn = float(get(d, g, E, tb, "normal", "R_max"))
                ax.axhline(1.0, color="gray", lw=0.7)
                ax.set_xlim(0, 2.2 * Rn * L_C)
                ax.set_ylim(tb - 0.02, 1.6)
                ax.set_xlabel(r"$r$  [$\mu$m]")
                ax.set_ylabel(r"$T/T_c$")
                ax.set_title(rf"$\Delta E = {E:g}$ keV", fontsize=10)
                ax.legend(fontsize=7, title=r"$0.25$–$2\,t_{\max}^{\rm FL}$", title_fontsize=7)
            fig.suptitle(rf"{g}, $T_{{bg}} = {tb:g}\,T_c$, $a = 1$: solid Fermi liquid, "
                         rf"dashed BCS, dotted GL strong coupling")
            fig.tight_layout()
            fig.savefig(figpath(f"fld_d68_sf_T_{g}_Tb{tb:g}.png"), dpi=130)
            plt.close(fig)
    print(open(datapath("fld_d68_sf_profiles.txt")).read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replot", action="store_true", help="plots only, from the .npz")
    a = ap.parse_args()
    if not a.replot:
        compute()
    plots()
