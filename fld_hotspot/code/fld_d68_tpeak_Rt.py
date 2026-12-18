"""
R_out(t) for T_pk = 10 and 30 T_c, Delta E = 1 keV, T_bg = 0.8 T_c, 6.8 um slab
(walls a = 1, FLD), Fermi-liquid and GL strong-coupling backgrounds, sphere and column.
Shows that a hotter initial deposit delays t_max but leaves the collapse
t_max -> t_life almost unchanged.

Writes fld_d68_tpeak_Rt.npz, fld_d68_tpeak_Rt_slides.png (both geometries) and
fld_d68_tpeak_Rt_{sphere,column}[_slides].png (one each) (R_out against t - t_max;
circles mark t_life).
Dotted: the ordinary heat equation (constant C and D, point source in n dimensions) with
the same R_max and collapse time t_coll = t_life - t_max as the T_pk = 10 run,
    R^2 = 2 n D t' ln(t_L/t'),  t' = t - t_max + t_L/e,  t_L = e t_coll/(e-1),
    D = (e-1) R_max^2 / (2 n t_coll),
i.e. R/R_max = sqrt(e x ln(1/x)), x = t'/t_L, the same curve for sphere and column.
The figure lists each one's heat content Q_h = C_Vc (T_c - T_bg) (2 pi e/n)^(n/2) R_max^n
(times the slab thickness d for the column), in keV.

Usage:
    python fld_d68_tpeak_Rt.py [--replot]
"""
import sys
from multiprocessing import Pool
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fld_d68_sf_profiles as sp
from fld_d68_lowE import L_C

NS = sp.NS
E, TB = 1.0, 0.8
CASES = [(g, e, tp) for g in ("sphere", "column") for e in ("normal", "gl_sc") for tp in (10.0, 30.0)]


def one(c):
    g, e, tp = c
    sp.T_PK = tp
    r = sp.run((g, E, TB, e, None))
    return {f"{g}_{e}_{tp:g}__{k}": v for k, v in r.items() if k in ("t", "R", "t_max", "t_life", "R_max")}


def compute():
    out = {}
    with Pool(8) as pool:
        for d in pool.map(one, CASES):
            out.update(d)
    np.savez(datapath("fld_d68_tpeak_Rt.npz"), **out)


def heat_eq(Rm, tc, n):
    """Heat-equation R(tau), tau = t - t_max [ns], with R_max = Rm [um] and collapse time tc [ns]."""
    tL = np.e * tc / (np.e - 1)
    x = np.linspace(1e-4, 1, 400)
    D = (np.e - 1) * Rm**2 / (2 * n * tc)
    return tL * (x - 1 / np.e), Rm * np.sqrt(np.e * x * np.log(1 / x)), D


CVT, D_SLAB = 11.7, 6.8   # C_Vc T_c [eV/um^3], slab thickness [um]


COL = {"normal": "k", "gl_sc": "C1"}
LAB = {"normal": "FL", "gl_sc": "SF"}


def panel(ax, d, g, qlabel=False):
    """R_n(t - t_max) for one geometry; returns the heat-equation Q_h [keV] per background."""
    qs = {}
    for e in ("normal", "gl_sc"):
        for tp, ls in ((10.0, "-"), (30.0, "--")):
            k = f"{g}_{e}_{tp:g}__"
            t, R, tl = d[k + "t"], d[k + "R"], float(d[k + "t_life"])
            tm = float(d[k + "t_max"])
            m = t <= 1.01 * tl
            ax.plot((t[m] - tm) * NS, R[m] * L_C, ls, color=COL[e], lw=2,
                    label=rf"{LAB[e]}, $T_{{\rm pk}}={tp:g}\,T_c$")
            ax.plot((tl - tm) * NS, 0, "o", color=COL[e], ms=7, clip_on=False,
                    mfc="w" if tp == 30 else COL[e])
        k = f"{g}_{e}_10__"
        tm, tl = float(d[k + "t_max"]) * NS, float(d[k + "t_life"]) * NS
        n = 3 if g == "sphere" else 2
        Rm = float(d[k + "R_max"]) * L_C
        tau, Rh, Dh = heat_eq(Rm, tl - tm, n)
        Qh = (1 - TB) * (2 * np.pi * np.e / n)**(n / 2) * Rm**n * CVT * (1 if n == 3 else D_SLAB) / 1e3
        qs[e] = Qh
        ax.plot(tau, Rh, ":", color=COL[e], lw=2.2, alpha=0.8,
                label=rf"{LAB[e]}, heat eq." + (rf", $Q_h={Qh:.2f}\,$keV" if qlabel else ""))
        print(f"{g} {e}: heat-equation Q_h = {Qh:.3f} keV (Delta E = {E:g} keV), D = {Dh:.4f} um^2/ns, "
              f"origin t_max - t_L/e = {tm + tau[0]:.1f} ns")
    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$t-t_{\max}$  [ns]")
    ax.set_ylabel(r"$R_{\rm n}$  [$\mu$m]")
    return qs


def plot():
    d = np.load(datapath("fld_d68_tpeak_Rt.npz"))
    plt.rcParams.update({"font.size": 17})
    # two panels (slides)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3))
    qall = []
    for ax, g in zip(axs, ("sphere", "column")):
        qs = panel(ax, d, g)
        ax.text(0.03, 0.93, g, transform=ax.transAxes, va="top")
        qall.append(f"{g}: " + ", ".join(f"{LAB[e]} {q:.2f}" for e, q in qs.items()))
    h, l = axs[0].get_legend_handles_labels()
    axs[1].legend(h, l, loc="center left", bbox_to_anchor=(1.02, 0.62), fontsize=15, frameon=False)
    fig.tight_layout()
    axs[1].text(1.06, 0.0, "heat eq. $Q_h$ [keV]\n" + "\n".join(qall), transform=axs[1].transAxes,
                fontsize=13, va="bottom")
    fig.savefig(figpath("fld_d68_tpeak_Rt_slides.png"), dpi=150)
    plt.close(fig)
    # one figure per geometry: notes (fld_d68_tpeak_Rt_<g>.png) and slides (..._<g>_slides.png)
    for slides in (False, True):
        plt.rcParams.update({"font.size": 20 if slides else 15})
        for g in ("sphere", "column"):
            fig, ax = plt.subplots(figsize=(11, 4.0) if slides else (10, 4.8))
            panel(ax, d, g, qlabel=True)
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=17 if slides else 13,
                      frameon=False)
            fig.tight_layout()
            out = f"fld_d68_tpeak_Rt_{g}" + ("_slides" if slides else "") + ".png"
            fig.savefig(figpath(out), dpi=150)
            plt.close(fig)
            print("saved", out)
    for g in ("sphere", "column"):
        for e in ("normal", "gl_sc"):
            v = {tp: (float(d[f"{g}_{e}_{tp:g}__t_max"]) * NS, float(d[f"{g}_{e}_{tp:g}__t_life"]) * NS,
                      float(d[f"{g}_{e}_{tp:g}__R_max"]) * L_C) for tp in (10.0, 30.0)}
            print(g, e, {tp: tuple(round(x, 2) for x in w) for tp, w in v.items()},
                  "tcoll ratio", round((v[30][1] - v[30][0]) / (v[10][1] - v[10][0]), 3))


if __name__ == "__main__":
    if "--replot" not in sys.argv:
        compute()
    plot()
