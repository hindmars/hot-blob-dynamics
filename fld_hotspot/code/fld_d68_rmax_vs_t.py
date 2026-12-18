"""
R_max against the background temperature t = T_bg/T_c at Delta E = 0.1 and 1 keV,
6.8 um slab, walls a = 1, T_pk = 10 T_c, FLD, Fermi-liquid (FL) and superfluid
(SF, GL strong coupling) backgrounds, sphere and column.

Points: simulations (scan tables, log-log interpolation in Delta E).
Lines: the explicit fit formula (fld_superfluid_background.tex, eq. rmax-t)
    R_max = B (1 - c sqrt(1-t)) [Delta E / (1 - t^2)]^(1/n),  Delta E in keV,
with B, c from fld_d68_rmax_fit.txt.

Writes fld_d68_rmax_vs_t.png (two panels, 0.1 and 1 keV) and
fld_d68_rmax_vs_t_1keV.png (1 keV, both geometries on one graph) and its slide
version fld_d68_rmax_vs_t_1keV_slides.png.

Usage:
    python fld_d68_rmax_vs_t.py
"""
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fld_d68_lowE import EU, L_C, D
from fld_d68_fld_vs_diff import fname

TBGS = [0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
ES = [0.1, 1.0]
COL = {0.1: "#6baed6", 1.0: "#08306b"}
# explicit-form coefficients (fld_d68_rmax_fit.txt): B [um], c
BC = {("sphere", "normal"): (2.328, 0.228), ("sphere", "gl_sc"): (1.943, 0.195),
      ("column", "normal"): (1.718, 0.149), ("column", "gl_sc"): (1.258, 0.109)}
NPOW = {"sphere": 3, "column": 2}


def rmax_sim(g, tb, e, E):
    d = np.loadtxt(datapath(fname(g, tb, e)))
    Es = d[:, 0] * EU[g]
    return np.exp(np.interp(np.log(E), np.log(Es), np.log(d[:, 3] * L_C)))


def rmax_formula(g, e, t, E):
    B, c = BC[(g, e)]
    return B * (1 - c * np.sqrt(1 - t)) * (E / (1 - t**2))**(1 / NPOW[g])


def main():
    plt.rcParams.update({"font.size": 15})
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    tt = np.linspace(0.68, 0.995, 300)
    for ax, g in zip(axs, ("sphere", "column")):
        for E in ES:
            for e, ls, mk, mf in (("normal", "-", "o", COL[E]), ("gl_sc", "--", "s", "white")):
                ax.plot(tt, rmax_formula(g, e, tt, E), ls, color=COL[E], lw=2)
                R = [rmax_sim(g, tb, e, E) for tb in TBGS]
                ax.plot(TBGS, R, mk, color=COL[E], mfc=mf, mew=1.8, ms=8, ls="none")
        if g == "sphere":
            ax.axhline(D / 2, color="gray", ls=":", lw=1.2)
            ax.text(0.69, D / 2 * 1.05, r"$d/2$", color="gray")
        ax.set_yscale("log")
        ax.set_xlabel(r"$t = T_{\rm bg}/T_c$")
        ax.set_ylabel(r"$R_{\max}$  [$\mu$m]")
        ax.set_title(g)
        ax.grid(alpha=0.25, which="both", lw=0.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
    h = [plt.Line2D([], [], color=COL[E], lw=2, label=rf"$\Delta E = {E:g}\,$keV") for E in ES]
    h += [plt.Line2D([], [], color="k", marker="o", ls="-", lw=2, label="FL"),
          plt.Line2D([], [], color="k", marker="s", mfc="white", ls="--", lw=2, label="SF")]
    axs[0].legend(handles=h, loc="upper left", fontsize=13)
    fig.suptitle(r"6.8 $\mu$m slab, walls $a=1$: points simulation, lines "
                 r"$B(1-c\sqrt{1-t})\,[\Delta E/(1-t^2)]^{1/n}$", fontsize=14)
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_rmax_vs_t.png"), dpi=150)
    print("saved fld_d68_rmax_vs_t.png")
    for g in ("sphere", "column"):
        for e in ("normal", "gl_sc"):
            for E in ES:
                err = [rmax_formula(g, e, tb, E) / rmax_sim(g, tb, e, E) - 1 for tb in TBGS]
                print(f"{g:6s} {e:6s} {E:4g} keV: max |formula/sim - 1| = {max(map(abs, err)):.3f}")


GCOL = {"sphere": "#2a6fdb", "column": "#d9730d"}


def single(E=1.0, slides=False):
    """Both geometries on one graph at one energy (slides: wide, larger fonts, no title)."""
    plt.rcParams.update({"font.size": 18 if slides else 15})
    fig, ax = plt.subplots(figsize=(11, 4.2) if slides else (8, 5.6))
    tt = np.linspace(0.68, 0.995, 300)
    for g in ("sphere", "column"):
        for e, ls, mk, mf in (("normal", "-", "o", GCOL[g]), ("gl_sc", "--", "s", "white")):
            ax.plot(tt, rmax_formula(g, e, tt, E), ls, color=GCOL[g], lw=2)
            ax.plot(TBGS, [rmax_sim(g, tb, e, E) for tb in TBGS], mk, color=GCOL[g],
                    mfc=mf, mew=1.8, ms=8, ls="none")
    ax.axhline(D / 2, color="gray", ls=":", lw=1.2)
    ax.text(0.69, D / 2 * 1.04, r"$d/2$ (sphere fills the slab)", color="gray", fontsize=12)
    ax.set_yscale("log")
    ax.set_xlabel(r"$t = T_{\rm bg}/T_c$")
    ax.set_ylabel(r"$R_{\max}$  [$\mu$m]")
    if not slides:
        ax.set_title(rf"$\Delta E = {E:g}\,$keV, 6.8 $\mu$m slab, walls $a=1$", fontsize=14)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "235" else ""))
    h = [plt.Line2D([], [], color=GCOL[g], lw=2, label=g) for g in ("sphere", "column")]
    h += [plt.Line2D([], [], color="k", marker="o", ls="-", lw=2, label="FL"),
          plt.Line2D([], [], color="k", marker="s", mfc="white", ls="--", lw=2, label="SF")]
    if slides:
        ax.legend(handles=h, loc="upper left", fontsize=16, ncol=2)
    else:
        ax.legend(handles=h, loc="upper left", fontsize=13)
        ax.text(0.98, 0.03, r"points: simulation; lines: $B(1-c\sqrt{1-t})\,[\Delta E/(1-t^2)]^{1/n}$",
                transform=ax.transAxes, ha="right", fontsize=11, color="0.3")
    fig.tight_layout()
    out = f"fld_d68_rmax_vs_t_{E:g}keV" + ("_slides" if slides else "") + ".png"
    fig.savefig(figpath(out), dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
    single(1.0)
    single(1.0, slides=True)
