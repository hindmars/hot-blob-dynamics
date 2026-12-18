"""
Hot spots of 10 eV - 10 keV in a slab of thickness d = 6.8 um of 3He at 5.5 bar,
T_bg = 0.7, 0.8, 0.9 T_c, T_pk = 10 T_c, without walls and with wall
scattering 1/l_eff = 1/l + 1/(a d), a = 1, 2.

In this energy range R_max is comparable to or smaller than d, so two
geometries are shown:
  column  - energy spread uniformly across the slab thickness, cylindrical
            (fld_slab_scan.py, Delta Q_2 = Delta E/(C_Vc T_c l_c^2 d))
  sphere  - point-like deposit, spherical spreading inside the slab, valid
            while R_max < d/2 (fld_rmax_scan.py --compare,
            Delta Q_0 = Delta E/(C_Vc T_c l_c^3))
The wall-limited mean free path is used in both.

Reads the scan tables, writes
  fld_d68_lowE.txt        R_max, t_max, t_life, collapse time, FLD/diffusion
  fld_d68_lowE_rmax.png   R_max against Delta E
  fld_d68_lowE_times.png  t_max, t_life against Delta E
  fld_d68_lowE_Rt.png     R_out(t) at 0.1, 1, 10 keV (a = 1)

Usage:
    python fld_d68_lowE.py [--no-runs]
"""
import argparse
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L_C = 6.49            # um
C_V, T_C, V_F = 1230.0, 1.52e-3, 50.4
D_C = V_F * L_C * 1e-6 / 3.0
T_UNIT = (L_C * 1e-6)**2 / D_C * 1e6             # us
KEV = 1.602176634e-16
D = 6.8
TBGS = [0.7, 0.8, 0.9]
AS = [None, 1.0, 2.0]
T_PK = 10.0


def e_unit(length):
    """keV for Delta Q = 1: C_Vc T_c l_c^2 * length (length in um)."""
    return C_V * T_C * (L_C * 1e-6)**2 * length * 1e-6 / KEV


EU = {"column": e_unit(D), "sphere": e_unit(L_C)}


def wtag(aa):
    return "" if aa is None else f"_wall{aa * D / L_C:.4g}"


def load(geom, tb, aa):
    if geom == "column":
        fn = f"fld_slab_scan_Tp{T_PK:g}_Tb{tb:g}{wtag(aa)}_dq0.00299201-2.99201.txt"
    else:
        fn = f"fld_rmax_scan_Tp{T_PK:g}_Tb{tb:g}{wtag(aa)}_dq0.00313493-3.13493_compare.txt"
    d = np.loadtxt(datapath(fn))
    return dict(E=d[:, 0] * EU[geom], Rf=d[:, 3] * L_C, Rd=d[:, 4] * L_C,
                tmf=d[:, 5] * T_UNIT, tmd=d[:, 6] * T_UNIT,
                tlf=d[:, 7] * T_UNIT, tld=d[:, 8] * T_UNIT)


def interp(x, xs, ys):
    return np.exp(np.interp(np.log(x), np.log(xs), np.log(ys)))


LAB = {None: "no walls", 1.0: "$a=1$", 2.0: "$a=2$"}
LS = {"column": "-", "sphere": "--"}


def figures(data):
    for name, keys, ylab in (("rmax", ["Rf"], r"$R_{\max}$  [$\mu$m]"),
                             ("times", ["tlf", "tmf"], r"time  [$\mu$s]")):
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
        for ax, tb in zip(axs, TBGS):
            for k, aa in enumerate(AS):
                for geom in ("column", "sphere"):
                    x = data[geom, tb, aa]
                    for key in keys:
                        mk = "o" if key != "tmf" else "s"
                        lab = f"{geom}, {LAB[aa]}" + ("" if len(keys) == 1 else
                                                       (r", $t_{\rm life}$" if key == "tlf" else r", $t_{\max}$"))
                        ax.loglog(x["E"], x[key], LS[geom] + mk, ms=3, color=f"C{k}",
                                  alpha=1.0 if key != "tmf" else 0.5, label=lab)
            if name == "rmax":
                ax.axhline(D, color="k", lw=0.8)
                ax.axhline(D / 2, color="k", lw=0.8, ls=":")
                ax.text(0.012, D * 1.08, r"$d$", fontsize=9)
                ax.text(0.012, D / 2 * 1.08, r"$d/2$", fontsize=9)
            ax.set_xlabel(r"$\Delta E$  [keV]")
            ax.set_title(rf"$d={D:g}\,\mu$m, $T_{{bg}}={tb:g}\,T_c$, $T_{{pk}}={T_PK:g}\,T_c$",
                         fontsize=9)
            ax.set_xlim(0.009, 11)
        axs[0].set_ylabel(ylab)
        axs[0].legend(fontsize=6.5, ncol=1 if name == "rmax" else 2)
        fig.suptitle("solid: column (deposit spread across the slab); "
                     "dashed: sphere (point deposit, valid for $R_{\\max}<d/2$)", fontsize=9)
        fig.tight_layout()
        fig.savefig(figpath(f"fld_d68_lowE_{name}.png"), dpi=130)
        plt.close(fig)
        print(f"saved fld_d68_lowE_{name}.png")


def table(data):
    Es = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    with open(datapath("fld_d68_lowE.txt"), "w") as fo:
        fo.write(f"# d = {D} um, T_pk = {T_PK:g} T_c, 5.5 bar. FLD values; R in um, t in us.\n"
                 "# a = 0: no walls. ratios are FLD / pure diffusion.\n"
                 "# geom  T_bg  a  dE[keV]  R_max  R_max/d  t_max  t_life  t_life-t_max  "
                 "R_ratio  t_life_ratio\n")
        for geom in ("column", "sphere"):
            for tb in TBGS:
                for aa in AS:
                    x = data[geom, tb, aa]
                    for E in Es:
                        g = lambda k: interp(E, x["E"], x[k])
                        R, tm, tl = g("Rf"), g("tmf"), g("tlf")
                        line = (f"{geom:6s} {tb:3g} {aa or 0:g} {E:6g} {R:8.4g} {R / D:7.3g} "
                                f"{tm:9.4g} {tl:9.4g} {tl - tm:9.4g} {R / g('Rd'):6.3f} "
                                f"{tl / g('tld'):6.3f}")
                        fo.write(line + "\n")
    print(open(datapath("fld_d68_lowE.txt")).read())


def rt_figure():
    """R_out(t) at 0.1, 1, 10 keV with a = 1, column and sphere."""
    import fld_hotspot as fh
    import fld_slab_scan as s2
    import fld_slab_collapse as fc
    import fld_rmax_scan as s3
    Eplot = [0.1, 1.0, 10.0]
    fh.WALL = 1.0 * D / L_C
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    out = open(datapath("fld_d68_lowE_collapse.txt"), "w")
    out.write("# a = 1. geom T_bg dE[keV] R_max[um] t_max[us] t_life[us] "
              "collapse_frac R(f=0.5)/R_max R(f=0.9)/R_max\n")
    for ax, E in zip(axs, Eplot):
        for j, tb in enumerate(TBGS):
            fh.DIM = 2
            r = fc.resolved(E / EU["column"], T_PK, tb)
            res = [("column", r["t"], r["R_out"], r["R_max"], r["t_max"], r["t_life"])]
            fh.DIM = 3
            r3 = s3.run_one(E / EU["sphere"], T_PK, tb, nt=2000)
            res.append(("sphere", r3["t"], r3["R_out"], r3["R_max"], r3["t_max"], r3["t_life"]))
            for geom, t, R, Rm, tm, tl in res:
                m = t <= 1.02 * tl
                ax.plot(t[m] * T_UNIT, R[m] * L_C, LS[geom], color=f"C{j}",
                        label=rf"{geom}, $T_{{bg}}={tb:g}$")
                Rf = lambda f: R[np.argmin(abs(t - (tm + f * (tl - tm))))] / Rm
                out.write(f"{geom} {tb:g} {E:g} {Rm * L_C:.4g} {tm * T_UNIT:.4g} "
                          f"{tl * T_UNIT:.4g} {(tl - tm) / tl:.3f} {Rf(0.5):.3f} {Rf(0.9):.3f}\n")
        ax.axhline(D / 2, color="k", lw=0.8, ls=":")
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        ax.set_xlabel(r"$t$  [$\mu$s]")
        ax.set_ylabel(r"$R_{\rm n}$  [$\mu$m]")
        ax.set_title(rf"$\Delta E={E:g}$ keV, $d={D:g}\,\mu$m, walls $a=1$", fontsize=9)
        ax.legend(fontsize=7)
    fh.DIM, fh.WALL = 2, None
    out.close()
    print(open(datapath("fld_d68_lowE_collapse.txt")).read())
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_lowE_Rt.png"), dpi=130)
    plt.close(fig)
    print("saved fld_d68_lowE_Rt.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-runs", action="store_true", help="skip the R_out(t) runs")
    a = ap.parse_args()
    data = {(g, tb, aa): load(g, tb, aa) for g in ("column", "sphere")
            for tb in TBGS for aa in AS}
    table(data)
    figures(data)
    if not a.no_runs:
        rt_figure()
