"""
Effect of the superfluid equation of state (superfluid_eos.py) on hot spots of
10 eV - 10 keV in the d = 6.8 um slab (T_pk = 10 T_c, walls a = 1, 2),
compared with the Fermi-liquid background used so far (EOS "normal").

The superfluid EOS is the equilibrium limit (gap follows T): heating the
background to T_c costs the condensation energy as well; heat is still
carried with the normal conductivity.

Reads the scan tables written by run_sf_scans.sh (and the normal-EOS tables
already present), writes
  fld_d68_sf_compare.txt          ratios EOS/normal of R_max, t_max, t_life (FLD)
  fld_d68_sf_compare_rmax.png     R_max against Delta E, all EOS
  fld_d68_sf_compare_ratio.png    ratios against Delta E

Usage:
    python fld_d68_sf_compare.py
"""
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fld_d68_lowE import EU, L_C, T_UNIT, T_PK, D

TBGS = [0.7, 0.8, 0.9]
AS = [1.0, 2.0]
EOSS = ["normal", "gl_wc", "gl_sc", "bcs"]
LABEL = {"normal": "Fermi liquid", "gl_wc": "GL weak coupling",
         "gl_sc": "GL strong coupling", "bcs": "BCS weak coupling"}
STYLE = {"normal": "k-", "gl_wc": "C0--", "gl_sc": "C1-.", "bcs": "C3-"}


def fname(geom, tb, aa, eos):
    w = f"_wall{aa * D / L_C:.4g}" + ("" if eos == "normal" else f"_{eos}")
    if geom == "column":
        return f"fld_slab_scan_Tp{T_PK:g}_Tb{tb:g}{w}_dq0.00299201-2.99201.txt"
    return f"fld_rmax_scan_Tp{T_PK:g}_Tb{tb:g}{w}_dq0.00313493-3.13493_compare.txt"


def load(geom, tb, aa, eos):
    d = np.loadtxt(datapath(fname(geom, tb, aa, eos)))
    return dict(E=d[:, 0] * EU[geom], R=d[:, 3] * L_C, Rd=d[:, 4] * L_C,
                tm=d[:, 5] * T_UNIT, tl=d[:, 7] * T_UNIT)


def main():
    data = {(g, tb, aa, e): load(g, tb, aa, e)
            for g in ("sphere", "column") for tb in TBGS for aa in AS for e in EOSS}

    # table at 10 eV, 100 eV, 1 keV, 10 keV (interpolated in log E)
    Es = [0.01, 0.1, 1.0, 10.0]
    lines = ["# ratios superfluid-EOS / Fermi-liquid background, FLD, T_pk = 10, d = 6.8 um",
             "# geom  a  T_bg  eos   E[keV]  R_max[um]  R/R_FL  t_max/t_max_FL  t_life/t_life_FL"]
    for g in ("sphere", "column"):
        for aa in AS:
            for tb in TBGS:
                ref = data[(g, tb, aa, "normal")]
                for e in EOSS:
                    d = data[(g, tb, aa, e)]
                    for E in Es:
                        f = lambda y: np.exp(np.interp(np.log(E), np.log(d["E"]), np.log(y)))
                        fr = lambda y: np.exp(np.interp(np.log(E), np.log(ref["E"]), np.log(y)))
                        lines.append(f"{g:6s} {aa:.0f} {tb:.1f} {e:6s} {E:7.3g}  {f(d['R']):8.3f}  "
                                     f"{f(d['R']) / fr(ref['R']):.3f}  {f(d['tm']) / fr(ref['tm']):.3f}  "
                                     f"{f(d['tl']) / fr(ref['tl']):.3f}")
    open(datapath("fld_d68_sf_compare.txt"), "w").write("\n".join(lines) + "\n")

    # R_max against Delta E: rows geometry, columns T_bg (a = 1)
    for aa in AS:
        fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
        for i, g in enumerate(("sphere", "column")):
            for j, tb in enumerate(TBGS):
                ax = axs[i, j]
                for e in EOSS:
                    d = data[(g, tb, aa, e)]
                    ax.loglog(d["E"], d["R"], STYLE[e], label=LABEL[e])
                ax.axhline(D / 2 if g == "sphere" else D, color="gray", ls=":", lw=1)
                ax.set_title(rf"{g}, $T_{{bg}} = {tb:g}\,T_c$", fontsize=10)
                if j == 0:
                    ax.set_ylabel(r"$R_{\max}$  [$\mu$m]")
                if i == 1:
                    ax.set_xlabel(r"$\Delta E$  [keV]")
        axs[0, 0].legend(fontsize=8)
        fig.suptitle(rf"6.8 $\mu$m slab, walls $a = {aa:g}$, $T_{{pk}} = {T_PK:g}\,T_c$, FLD"
                     " (dotted: $d/2$ sphere, $d$ column)")
        fig.tight_layout()
        fig.savefig(figpath(f"fld_d68_sf_compare_rmax_a{aa:g}.png"), dpi=130)
        plt.close(fig)

    # ratios to Fermi liquid, a = 1: R_max, t_max, t_life
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    cols = {0.7: "C0", 0.8: "C2", 0.9: "C1"}
    ls = {"gl_sc": "-.", "bcs": "-", "gl_wc": "--"}
    for i, g in enumerate(("sphere", "column")):
        for j, (key, lab) in enumerate((("R", r"$R_{\max}$"), ("tm", r"$t_{\max}$"),
                                        ("tl", r"$t_{\rm life}$"))):
            ax = axs[i, j]
            for tb in TBGS:
                ref = data[(g, tb, 1.0, "normal")]
                for e in ("gl_sc", "bcs"):
                    d = data[(g, tb, 1.0, e)]
                    ax.semilogx(d["E"], d[key] / ref[key], color=cols[tb], ls=ls[e],
                                label=rf"{LABEL[e]}, $T_{{bg}}={tb:g}$")
            ax.axhline(1, color="gray", lw=0.8)
            ax.set_title(f"{g}: {lab} / Fermi liquid", fontsize=10)
            if i == 1:
                ax.set_xlabel(r"$\Delta E$  [keV]")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(r"Superfluid background vs Fermi-liquid background, walls $a = 1$")
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_sf_compare_ratio.png"), dpi=130)
    plt.close(fig)
    print("saved fld_d68_sf_compare.txt, fld_d68_sf_compare_rmax_a1.png, "
          "fld_d68_sf_compare_rmax_a2.png, fld_d68_sf_compare_ratio.png")


if __name__ == "__main__":
    main()
