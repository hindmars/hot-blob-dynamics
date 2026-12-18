"""
FLD against pure diffusion (lambda = 1/3) for the 6.8 um slab, walls a = 1,
T_pk = 10 T_c, Fermi-liquid (normal) and superfluid (gl_sc) backgrounds.

Every scan table (fld_rmax_scan.py --compare for the sphere, fld_slab_scan.py
for the column) holds both an FLD and a pure-diffusion run of each case, with
the same walls and equation of state. This script reads them and writes the
ratios FLD / diffusion of R_max, t_max, t_coll = t_life - t_max and t_life at
Delta E = 0.01, 0.1, 1, 10 keV.

Writes fld_d68_fld_vs_diff.txt (and prints the LaTeX rows of table tab:fld-diff in
fld_superfluid_background.tex), and fld_d68_fld_vs_diff.png: the ratios of
R_max, t_max and t_coll against Delta E (rows sphere, column; colour T_bg;
solid Fermi liquid, dashed superfluid), and the slide version
fld_d68_fld_vs_diff_slides.png.

Usage:
    python fld_d68_fld_vs_diff.py
"""
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from fld_d68_lowE import EU

TBGS = [0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
TBGS_TEX = [0.7, 0.9, 0.99]
EOSS = ["normal", "gl_sc"]
ES = [0.01, 0.1, 1.0, 10.0]
SHORT = {"normal": "FL", "gl_sc": "SF"}


def fname(geom, tb, eos):
    w = "_wall1.048" + ("" if eos == "normal" else f"_{eos}")
    if geom == "column":
        return f"fld_slab_scan_Tp10_Tb{tb:g}{w}_dq0.00299201-2.99201.txt"
    return f"fld_rmax_scan_Tp10_Tb{tb:g}{w}_dq0.00313493-3.13493_compare.txt"


def at(E, Es, y):
    """log-log interpolation; raises outside the tabulated range."""
    if not (Es.min() * (1 - 1e-3) <= E <= Es.max() * (1 + 1e-3)):
        raise ValueError(f"{E} keV outside [{Es.min():g}, {Es.max():g}]")
    return np.exp(np.interp(np.log(E), np.log(Es), np.log(y)))


def ratios(geom, tb, eos):
    d = np.loadtxt(datapath(fname(geom, tb, eos)))
    E = d[:, 0] * EU[geom]
    q = {"R": d[:, 3] / d[:, 4], "tmax": d[:, 5] / d[:, 6],
         "tcoll": (d[:, 7] - d[:, 5]) / (d[:, 8] - d[:, 6]), "tlife": d[:, 7] / d[:, 8]}
    return {k: [at(x, E, v) for x in ES] for k, v in q.items()}


TBGS_FIG = [0.7, 0.8, 0.9, 0.99]
COL_FIG = {0.7: "#08306b", 0.8: "#2171b5", 0.9: "#6baed6", 0.99: "#b8d4ea"}   # one-hue ramp


def curves(geom, tb, eos):
    """Full ratio curves against Delta E [keV]."""
    d = np.loadtxt(datapath(fname(geom, tb, eos)))
    return (d[:, 0] * EU[geom], d[:, 3] / d[:, 4], d[:, 5] / d[:, 6],
            (d[:, 7] - d[:, 5]) / (d[:, 8] - d[:, 6]))


def figure(slides=False):
    plt.rcParams.update({"font.size": 17})
    fig, axs = plt.subplots(2, 3, figsize=(17, 7) if slides else (14, 9), sharex=True)
    titles = (r"$R_{\max}$", r"$t_{\max}$", r"$t_{\rm coll} = t_{\rm life}-t_{\max}$")
    for i, g in enumerate(("sphere", "column")):
        for tb in TBGS_FIG:
            for e, ls in (("normal", "-"), ("gl_sc", "--")):
                E, rR, rtm, rtc = curves(g, tb, e)
                for j, y in enumerate((rR, rtm, rtc)):
                    axs[i, j].plot(E, y, ls, color=COL_FIG[tb], lw=2)
        for j in range(3):
            ax = axs[i, j]
            ax.set_xscale("log")
            ax.axhline(1, color="gray", lw=0.8)
            if j != 1:
                ax.axhspan(0.97, 1.03, color="0.9", zorder=0)
            ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(titles[j], fontsize=17)
            else:
                ax.set_xlabel(r"$\Delta E$  [keV]")
        axs[i, 1].set_yscale("log")
        axs[i, 1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axs[i, 1].yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if round(v) in (2, 3, 5) and abs(v - round(v)) < 1e-6 else ""))
        axs[i, 0].set_ylabel("FLD / diffusion")
        axs[i, 0].text(0.96, 0.06, g, transform=axs[i, 0].transAxes, fontsize=18, ha="right")
    for i in range(2):
        axs[i, 0].set_ylim(0.78, 1.22)
        axs[i, 2].set_ylim(0.7, 1.75)
    h = [plt.Line2D([], [], color=COL_FIG[tb], lw=2, label=rf"$T_{{bg}}={tb:g}\,T_c$") for tb in TBGS_FIG]
    h += [plt.Line2D([], [], color="k", lw=2, ls="-", label="FL"),
          plt.Line2D([], [], color="k", lw=2, ls="--", label="SF (GL strong coupling)")]
    if slides:
        h[-1].set_label("SF")
        fig.legend(handles=h, loc="center right", ncol=1, frameon=False, fontsize=16)
        fig.tight_layout(rect=(0, 0, 0.83, 1))
    else:
        fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=16)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
    out = "fld_d68_fld_vs_diff" + ("_slides" if slides else "") + ".png"
    fig.savefig(figpath(out), dpi=150)
    plt.close(fig)
    print("saved", out)


def main():
    res = {(g, tb, e): ratios(g, tb, e) for g in ("sphere", "column")
           for tb in TBGS for e in EOSS}
    keys = ("R", "tmax", "tcoll", "tlife")
    with open(datapath("fld_d68_fld_vs_diff.txt"), "w") as fo:
        fo.write("# 6.8 um slab, a = 1, T_pk = 10 T_c. Ratios FLD / pure diffusion at "
                 "Delta E = " + ", ".join(f"{x:g}" for x in ES) + " keV\n"
                 "# geom  T_bg  eos   " + "  ".join(f"{k}(x4)" for k in keys) + "\n")
        for (g, tb, e), r in res.items():
            fo.write(f"{g:6s} {tb:4g} {e:6s} " + "   ".join(
                " ".join(f"{v:5.2f}" for v in r[k]) for k in keys) + "\n")
    print(open(datapath("fld_d68_fld_vs_diff.txt")).read())
    print("% LaTeX rows (tab:fld-diff): R_max, t_max, t_coll ratios")
    for g in ("sphere", "column"):
        for e in EOSS:
            for tb in TBGS_TEX:
                r = res[(g, tb, e)]
                print(f"{g} {SHORT[e]} & {tb:g} & " + " & ".join(
                    " & ".join(f"{v:.2f}" for v in r[k]) for k in ("R", "tmax", "tcoll")) + r" \\")


if __name__ == "__main__":
    main()
    figure()
    figure(slides=True)
