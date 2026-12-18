"""
Dependence on the peak temperature of the initial deposit, T_pk = 10 vs 30 T_c,
for the 6.8 um slab (walls a = 1), 10 eV - 10 keV, with the Fermi-liquid
background and the superfluid backgrounds gl_sc and bcs.

Reads the scan tables (run_sf_scans.sh, run_sf_scans_tp30.sh), writes
  fld_d68_tpeak_compare.txt     R_max, t_max, t_life at both T_pk and their ratios,
                                and the superfluid/Fermi-liquid ratios at both T_pk
  fld_d68_tpeak_compare.png     R_max and t_life vs Delta E, T_pk = 10 and 30
  fld_d68_tpeak_ratio.png       ratios T_pk = 30 / T_pk = 10

Usage:
    python fld_d68_tpeak_compare.py
"""
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fld_d68_lowE import EU, L_C, T_UNIT, D

TBGS = [0.7, 0.8, 0.9]
EOSS = ["normal", "gl_sc"]
TPKS = [10.0, 30.0]
LABEL = {"normal": "Fermi liquid", "gl_sc": "GL strong coupling", "bcs": "BCS"}
COL = {"normal": "k", "gl_sc": "C1", "bcs": "C3"}
ES = [0.01, 0.1, 1.0, 10.0]


def fname(geom, tp, tb, eos):
    w = "_wall1.048" + ("" if eos == "normal" else f"_{eos}")
    if geom == "column":
        return f"fld_slab_scan_Tp{tp:g}_Tb{tb:g}{w}_dq0.00299201-2.99201.txt"
    return f"fld_rmax_scan_Tp{tp:g}_Tb{tb:g}{w}_dq0.00313493-3.13493_compare.txt"


def load(geom, tp, tb, eos):
    d = np.loadtxt(datapath(fname(geom, tp, tb, eos)))
    return dict(E=d[:, 0] * EU[geom], R=d[:, 3] * L_C, Rd=d[:, 4] * L_C,
                tm=d[:, 5] * T_UNIT * 1e3, tl=d[:, 7] * T_UNIT * 1e3)   # um, ns


def at(d, key, E):
    return np.exp(np.interp(np.log(E), np.log(d["E"]), np.log(d[key])))


def main():
    data = {(g, tp, tb, e): load(g, tp, tb, e) for g in ("sphere", "column")
            for tp in TPKS for tb in TBGS for e in EOSS}
    with open(datapath("fld_d68_tpeak_compare.txt"), "w") as fo:
        fo.write("# 6.8 um slab, a = 1, FLD. R in um, t in ns. r30 = value(T_pk=30)/value(T_pk=10);\n"
                 "# sf/FL = superfluid / Fermi liquid at the same T_pk\n"
                 "# geom  T_bg eos    E[keV]  R10    R30   rR30  tlife10 tlife30 rt30 "
                 " tmax10 tmax30 rtm30  sfR10 sfR30 sft10 sft30\n")
        for g in ("sphere", "column"):
            for tb in TBGS:
                for e in EOSS:
                    for E in ES:
                        v = {tp: data[(g, tp, tb, e)] for tp in TPKS}
                        n = {tp: data[(g, tp, tb, "normal")] for tp in TPKS}
                        R = [at(v[tp], "R", E) for tp in TPKS]
                        tl = [at(v[tp], "tl", E) for tp in TPKS]
                        tm = [at(v[tp], "tm", E) for tp in TPKS]
                        sfR = [R[i] / at(n[tp], "R", E) for i, tp in enumerate(TPKS)]
                        sft = [tl[i] / at(n[tp], "tl", E) for i, tp in enumerate(TPKS)]
                        fo.write(f"{g:6s} {tb:4g} {e:6s} {E:6g} {R[0]:6.3f} {R[1]:6.3f} {R[1] / R[0]:5.3f} "
                                 f"{tl[0]:7.4g} {tl[1]:7.4g} {tl[1] / tl[0]:5.3f} "
                                 f"{tm[0]:7.4g} {tm[1]:7.4g} {tm[1] / tm[0]:5.3f} "
                                 f"{sfR[0]:5.3f} {sfR[1]:5.3f} {sft[0]:5.3f} {sft[1]:5.3f}\n")

    # absolute R_max and t_life, T_bg = 0.7 and 0.9
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5))
    for i, g in enumerate(("sphere", "column")):
        for j, (tb, key, lab) in enumerate(((0.7, "R", r"$R_{\max}$ [$\mu$m]"), (0.9, "R", r"$R_{\max}$ [$\mu$m]"),
                                            (0.7, "tl", r"$t_{\rm life}$ [ns]"), (0.9, "tl", r"$t_{\rm life}$ [ns]"))):
            ax = axs[i, j]
            for e in EOSS:
                for tp, ls in ((10.0, "-"), (30.0, "--")):
                    d = data[(g, tp, tb, e)]
                    ax.loglog(d["E"], d[key], ls, color=COL[e],
                              label=rf"{LABEL[e]}, $T_{{pk}}={tp:g}$")
            if key == "R":
                ax.axhline(D / 2 if g == "sphere" else D, color="gray", ls=":", lw=1)
            ax.set_title(rf"{g}, $T_{{bg}}={tb:g}\,T_c$", fontsize=10)
            ax.set_ylabel(lab)
            ax.set_xlabel(r"$\Delta E$ [keV]")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(r"6.8 $\mu$m slab, $a=1$, FLD: $T_{pk} = 10\,T_c$ (solid) and $30\,T_c$ (dashed)")
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_tpeak_compare.png"), dpi=130)
    plt.close(fig)

    # ratios T_pk = 30 / 10
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    lst = {0.7: "-", 0.8: "--", 0.9: ":"}
    for i, g in enumerate(("sphere", "column")):
        for j, (key, lab) in enumerate((("R", r"$R_{\max}$"), ("tm", r"$t_{\max}$"),
                                        ("tl", r"$t_{\rm life}$"))):
            ax = axs[i, j]
            for tb in TBGS:
                for e in EOSS:
                    a, b = data[(g, 10.0, tb, e)], data[(g, 30.0, tb, e)]
                    ax.semilogx(a["E"], b[key] / a[key], lst[tb], color=COL[e],
                                label=rf"{LABEL[e]}, $T_{{bg}}={tb:g}$")
            ax.axhline(1, color="gray", lw=0.8)
            ax.set_title(rf"{g}: {lab}($T_{{pk}}=30$) / {lab}($T_{{pk}}=10$)", fontsize=10)
            if i == 1:
                ax.set_xlabel(r"$\Delta E$ [keV]")
    axs[0, 0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_tpeak_ratio.png"), dpi=130)
    plt.close(fig)
    print("saved fld_d68_tpeak_compare.txt/.png, fld_d68_tpeak_ratio.png")


if __name__ == "__main__":
    main()
