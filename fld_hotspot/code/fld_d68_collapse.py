"""
Collapse time of the normal region, t_coll = t_life - t_max (time from maximum
radius to disappearance), 6.8 um slab, FLD, against deposited energy.

Compares with a constant-diffusivity point source in D dimensions, for which
R_out^2 = 2 D_T t ln(t_life/t) (D = 3 sphere, 2 column), so
    t_max = t_life/e,  R_max^2 = 2 D D_T t_life / e,
    t_coll = (e - 1) R_max^2 / (2 D D_T),   t_coll/t_max = e - 1.
D_T is the diffusivity at T_c with wall scattering, l_eff(T_c)/l_c * D_c.

Writes
  fld_d68_collapse.txt   per case: c = t_coll/R_max^2 [ns/um^2] (at 10 keV and range
                         over 0.1-10 keV), c~ = c D_T (dimensionless, point source:
                         0.286 sphere, 0.430 column), t_coll/t_max, local exponent
                         dln t_coll/dln dE at 1 keV, and B in t_coll ~ B (dE/keV)^(2/D)
  fld_d68_collapse.png   t_coll, t_coll/R_max^2 and t_coll/t_max against dE (a = 1, T_pk = 10)

Usage:
    python fld_d68_collapse.py
"""
import os
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fld_d68_lowE import EU, L_C, T_UNIT, D
from fld_d68_rmax_formula import fname, WALLS

TBGS = [0.7, 0.8, 0.9]
EOSS = ["normal", "gl_sc", "bcs"]
LABEL = {"normal": "Fermi liquid", "gl_sc": "GL strong coupling", "bcs": "BCS"}
COL = {"normal": "k", "gl_sc": "C1", "bcs": "C3"}
LST = {0.7: "-", 0.8: "--", 0.9: ":"}
NDIM = {"sphere": 3, "column": 2}
D_C = L_C**2 / (T_UNIT * 1e3)                                  # um^2/ns


def d_t(a):
    """Diffusivity at T_c with walls, um^2/ns."""
    return D_C / (1.0 + L_C / (a * D))


def load(geom, tp, tb, a, eos):
    d = np.loadtxt(datapath(fname(geom, tp, tb, a, eos)))
    E = d[:, 0] * EU[geom]
    R = d[:, 3] * L_C
    tm, tl = d[:, 5] * T_UNIT * 1e3, d[:, 7] * T_UNIT * 1e3
    return E, R, tm, tl - tm


def main():
    with open(datapath("fld_d68_collapse.txt"), "w") as fo:
        fo.write(f"# t_coll = t_life - t_max. c = t_coll/R_max^2 [ns/um^2]; c~ = c D_T, "
                 f"D_T = {d_t(1):.4f} (a=1), {d_t(2):.4f} (a=2) um^2/ns\n"
                 f"# point source, constant D_T: c~ = (e-1)/(2D) = {(np.e - 1) / 6:.3f} sphere, "
                 f"{(np.e - 1) / 4:.3f} column; t_coll/t_max = e-1 = {np.e - 1:.3f}\n"
                 "# B: t_coll ~ B (dE/keV)^(2/D) [ns], from 10 keV. n1: dln t_coll/dln dE at 1 keV\n"
                 "# geom   a T_pk T_bg eos    c10keV  c(0.1-10keV)  c~10keV  tc/tm(0.01,0.1,1,10keV)    n1     B[ns]\n")
        for g in ("sphere", "column"):
            for a in WALLS:
                for tp in (10.0, 30.0):
                    for eos in EOSS:
                        for tb in TBGS:
                            if not os.path.exists(datapath(fname(g, tp, tb, a, eos))):
                                continue
                            E, R, tm, tc = load(g, tp, tb, a, eos)
                            c = tc / R**2
                            m = E >= 0.0999
                            n = np.gradient(np.log(tc), np.log(E))
                            r = [np.interp(np.log(x), np.log(E), tc / tm) for x in (0.01, 0.1, 1, 10)]
                            n1 = np.interp(0.0, np.log(E), n)
                            B = tc[-1] / E[-1]**(2 / NDIM[g])
                            fo.write(f"{g:6s} {a} {tp:4g} {tb:4g} {eos:6s} {c[-1]:6.2f}   "
                                     f"{c[m].min():5.2f}-{c[m].max():5.2f}   {c[-1] * d_t(a):6.3f}   "
                                     + " ".join(f"{x:5.2f}" for x in r)
                                     + f"   {n1:5.2f}  {B:7.2f}\n")

    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for i, g in enumerate(("sphere", "column")):
        pt = (np.e - 1) / (2 * NDIM[g] * d_t(1))
        for e in EOSS:
            for tb in TBGS:
                E, R, tm, tc = load(g, 10.0, tb, 1, e)
                kw = dict(color=COL[e], ls=LST[tb], lw=1.5, label=rf"{LABEL[e]}, $T_{{bg}}={tb:g}$")
                axs[i, 0].loglog(E, tc, **kw)
                axs[i, 1].semilogx(E, tc / R**2, **kw)
                axs[i, 2].semilogx(E, tc / tm, **kw)
        Eg = np.array([0.01, 10.0])
        t0 = load(g, 10.0, 0.7, 1, "normal")[3][0]
        axs[i, 0].loglog(Eg, 0.5 * t0 * (Eg / 0.01)**(2 / NDIM[g]), color="gray", lw=0.8)
        axs[i, 0].text(0.02, 0.9, rf"gray: $\propto\Delta E^{{{'2/3' if g == 'sphere' else '1'}}}$",
                       transform=axs[i, 0].transAxes, fontsize=8)
        axs[i, 1].axhline(pt, color="gray", lw=0.8)
        axs[i, 1].text(0.02, 0.04, r"gray: point source, constant $D_T$", transform=axs[i, 1].transAxes,
                       fontsize=8)
        axs[i, 2].axhline(np.e - 1, color="gray", lw=0.8)
        axs[i, 0].set_ylabel(r"$t_{\rm coll} = t_{\rm life}-t_{\max}$  [ns]")
        axs[i, 1].set_ylabel(r"$t_{\rm coll}/R_{\max}^2$  [ns/$\mu$m$^2$]")
        axs[i, 2].set_ylabel(r"$t_{\rm coll}/t_{\max}$")
        for ax in axs[i]:
            ax.set_title(g, fontsize=10)
            ax.grid(alpha=0.25, lw=0.5)
    axs[1, 1].set_ylim(0, None)
    axs[0, 1].set_ylim(0, None)
    for ax in axs[1]:
        ax.set_xlabel(r"$\Delta E$  [keV]")
    axs[0, 0].legend(fontsize=6.5, ncol=1, loc="lower right")
    fig.suptitle(r"Collapse time, 6.8 $\mu$m slab, walls $a = 1$, $T_{pk} = 10\,T_c$, FLD")
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_collapse.png"), dpi=130)
    plt.close(fig)
    print(open(datapath("fld_d68_collapse.txt")).read())


if __name__ == "__main__":
    main()
