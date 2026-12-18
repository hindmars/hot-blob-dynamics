"""
Approximate formula for R_max(Delta E, T_bg), 10 eV - 10 keV, T_bg = 0.7 - 0.99 T_c,
6.8 um slab, walls a = 1, T_pk = 10 T_c, FLD; Fermi liquid (FL) and GL
strong-coupling superfluid (SF) backgrounds, sphere and column.

    R_max = xi(t) R_E,   t = T_bg/T_c
    R_E   = 2.735 um (Delta E[keV]/Delta q)^(1/3)   sphere
            2.003 um (Delta E[keV]/Delta q)^(1/2)   column
    Delta q = (1 - t^2)/2 (FL),  ~ 2.55 (1 - t^2)/2 (SF; exact GL value used in the fit)
    xi(t) = xi_1 (1 - c sqrt(1 - t))

For FL, xi_1 is the point-source linear-diffusion value,
    sphere (4 pi/3)^(1/3) (3/(2 pi e))^(1/2) = 0.676,   column e^(-1/2) = 0.607;
for SF xi_1 is fitted. c is fitted on 0.1 - 10 keV (least squares in ln xi).

Writes fld_d68_rmax_fit.txt, fld_d68_rmax_fit.png (xi = R_max/R_E) and
fld_d68_rmax_fit_R.png (R_max against Delta E, simulation and formula).

Usage:
    python fld_d68_rmax_fit.py      (needs the scans of run_sf_scans.sh and run_tbg_hi_scans.sh)
"""
import numpy as np
from paths import datapath, figpath
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import superfluid_eos as seos
import fld_d68_rmax_formula as f

TBGS = [0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
GEOMS = ["sphere", "column"]
EOSS = ["normal", "gl_sc"]
LAB = {"normal": "FL", "gl_sc": "SF"}
XI_PS = {"sphere": (4 * np.pi / 3)**(1 / 3) * (3 / (2 * np.pi * np.e))**0.5,
         "column": np.exp(-0.5)}


def load(g, e):
    rows = []
    for tb in TBGS:
        E, k, dq = f.kappa(g, 10.0, tb, 1, e)
        rows += [(tb, Ei, ki) for Ei, ki in zip(E, k)]
    return np.array(rows).T


def xi_model(p, t, e, g):
    x1, c = (XI_PS[g], p[0]) if e == "normal" else p
    return x1 * (1 - c * np.sqrt(1 - t))


def fit(g, e):
    t, E, k = load(g, e)
    m = E >= 0.0999
    p0 = [0.2] if e == "normal" else [0.75, 0.2]
    r = least_squares(lambda p: np.log(xi_model(p, t[m], e, g) / k[m]), p0)
    p = r.x
    err = xi_model(p, t, e, g) / k - 1
    return p, t, E, k, err, m


def main():
    res = {(g, e): fit(g, e) for g in GEOMS for e in EOSS}
    with open(datapath("fld_d68_rmax_fit.txt"), "w") as fo:
        fo.write("# R_max = xi_1 (1 - c sqrt(1-t)) R_E;  t = T_bg/T_c in 0.7-0.99; fit on 0.1-10 keV\n"
                 "# R_E = 2.735 um (dE[keV]/dq)^(1/3) sphere, 2.003 um (dE[keV]/dq)^(1/2) column\n"
                 "# geom   bg  xi_1   c     maxerr(0.1-10keV) maxerr(0.01-10keV) rms(0.1-10keV)\n")
        for (g, e), (p, t, E, k, err, m) in res.items():
            x1, c = (XI_PS[g], p[0]) if e == "normal" else p
            fo.write(f"{g:6s} {LAB[e]}  {x1:.3f}  {c:.3f}   {abs(err[m]).max():.3f}   "
                     f"{abs(err).max():.3f}   {np.sqrt((err[m]**2).mean()):.3f}\n")
        fo.write("\n# Explicit form: R_max = B (1 - c sqrt(1-t)) [dE[keV]/(1-t^2)]^(1/n),  n = 3 sphere, 2 column\n"
                 "# B = xi_1 R_E(1 keV, dq=1) (2/f)^(1/n), f = 1 (FL), 2.55 (SF); errors of this explicit form\n"
                 "# geom   bg  B[um]  c      maxerr(0.1-10keV) maxerr(0.01-10keV)\n")
        for (g, e), (p, t, E, k, err, m) in res.items():
            x1, c = (XI_PS[g], p[0]) if e == "normal" else p
            fac = 1.0 if e == "normal" else 2.55
            B = x1 * f.RE1[g] * (2 / fac)**f.POW[g]
            Rsim = np.array([k[i] * f.RE1[g] * (E[i] / (0.5 - seos.q_of_t(t[i], e)))**f.POW[g]
                             for i in range(len(t))])
            Rf = B * (1 - c * np.sqrt(1 - t)) * (E / (1 - t**2))**f.POW[g]
            er = Rf / Rsim - 1
            fo.write(f"{g:6s} {LAB[e]}  {B:.3f}  {c:.3f}   {abs(er[m]).max():.3f}   {abs(er).max():.3f}\n")
        fo.write("\n# Delta q: t  FL=(1-t^2)/2  SF(GL sc)  SF/FL\n")
        for tb in TBGS:
            a, b = 0.5 - seos.q_of_t(tb, "normal"), 0.5 - seos.q_of_t(tb, "gl_sc")
            fo.write(f"{tb:5.2f} {a:.4f} {b:.4f} {b / a:.3f}\n")
    print(open(datapath("fld_d68_rmax_fit.txt")).read())

    cmap = plt.get_cmap("viridis")
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for i, g in enumerate(GEOMS):
        for j, e in enumerate(EOSS):
            ax = axs[i, j]
            p, t, E, k, err, m = res[(g, e)]
            for n, tb in enumerate(TBGS):
                s = t == tb
                col = cmap(n / (len(TBGS) - 0.5))
                ax.semilogx(E[s], k[s], "o-", color=col, ms=4, lw=1.2, label=rf"$T_{{bg}}={tb:g}$")
                ax.axhline(xi_model(p, tb, e, g), color=col, ls="--", lw=1)
            ax.axvspan(0.01, 0.1, color="0.92", zorder=0)
            ax.set_title(f"{g}, {LAB[e]}")
            ax.set_ylabel(r"$\xi = R_{\max}/R_E$")
            if i == 1:
                ax.set_xlabel(r"$\Delta E$ [keV]")
    axs[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle(r"$R_{\max}/R_E$: simulation (points) and $\xi_1(1-c\sqrt{1-t})$ (dashed); "
                 r"grey: below the fitted range")
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_rmax_fit.png"), dpi=130)

    # R_max itself: simulation points, formula lines
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    Ef = np.geomspace(0.01, 10, 100)
    for i, g in enumerate(GEOMS):
        for j, e in enumerate(EOSS):
            ax = axs[i, j]
            p, t, E, k, err, m = res[(g, e)]
            for n, tb in enumerate(TBGS):
                s = t == tb
                col = cmap(n / (len(TBGS) - 0.5))
                dq = 0.5 - seos.q_of_t(tb, e)
                RE = lambda x: f.RE1[g] * (x / dq)**f.POW[g]
                ax.loglog(E[s], k[s] * RE(E[s]), "o", color=col, ms=5, label=rf"$T_{{bg}}={tb:g}$")
                ax.loglog(Ef, xi_model(p, tb, e, g) * RE(Ef), "-", color=col, lw=1.2)
            if g == "sphere":
                ax.axhline(3.4, color="gray", ls=":", lw=1)
                ax.text(0.012, 3.6, r"$d/2$", color="gray")
            ax.axvspan(0.01, 0.1, color="0.92", zorder=0)
            ax.set_title(f"{g}, {LAB[e]}")
            ax.set_ylabel(r"$R_{\max}$ [$\mu$m]")
            if i == 1:
                ax.set_xlabel(r"$\Delta E$ [keV]")
    axs[0, 0].legend(fontsize=9, ncol=2, loc="upper left")
    fig.suptitle(r"$R_{\max}$: simulation (points) and $\xi_1(1-c\sqrt{1-t})\,R_E$ (lines); "
                 r"grey: below the fitted range")
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_rmax_fit_R.png"), dpi=130)


if __name__ == "__main__":
    main()
