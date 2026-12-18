"""
Hot columns in a slab of thickness d = 6.8 um of 3He at 5.5 bar, for
background temperatures T_bg = 0.7, 0.8, 0.9 T_c (T_pk = 10 T_c).

Reads the scan tables written by fld_slab_scan.py and the collapse tables
written by fld_slab_collapse.py, converts to physical units, and runs a few
extra cases (fld_slab_collapse.resolved) to show R_out(t) in um and us.

Physical values (Greywall, 5.5 bar): l_c = 6.49 um, T_c = 1.52 mK,
C_Vc = 1230 J/K/m^3, v_F = 50.4 m/s, so D_c = v_F l_c/3 and
    energy unit  C_Vc T_c l_c^2 d = 3.19 keV * d/l_c = 3.34 keV  (d = 6.8 um)
    time unit    l_c^2/D_c = 0.386 us

Outputs:
  fld_slab_d68_rmax.png      R_max and t_max, t_life against Delta E, for
                             the three T_bg (FLD and pure diffusion)
  fld_slab_d68_Rt.png        R_out(t) for Delta E = 10 keV, 100 keV, 1 MeV
  fld_slab_d68_profiles.png  T(r) during the collapse, 100 keV, three T_bg
  fld_slab_d68_collapse.png  collapse shape R/R_max against f for the three T_bg
  fld_slab_d68.txt           table of R_max, t_max, t_life, collapse time

With --a, scattering off the slab faces is included,
1/l_eff = 1/l + 1/(a d), and the output names get the suffix _a<a>.
--compare 1 2 overlays no walls, a = 1 and a = 2 (fld_slab_d68_walls_*).

Usage:
    python fld_slab_d68.py [--d 6.8] [--tpeak 10] [--tbgs 0.7 0.8 0.9] [--a A]
    python fld_slab_d68.py --compare 1 2
"""
import argparse
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fld_slab_plots import table
from fld_slab_scan import r_bound_coeff

L_C = 6.49            # um
C_V, T_C, V_F = 1230.0, 1.52e-3, 50.4
D_C = V_F * L_C * 1e-6 / 3.0                     # m^2/s
T_UNIT = (L_C * 1e-6)**2 / D_C * 1e6             # us
KEV = 1.602176634e-16


def e_unit(d):
    """Energy (keV) corresponding to Delta Q_2 = 1 for thickness d (um)."""
    return C_V * T_C * (L_C * 1e-6)**2 * d * 1e-6 / KEV


def interp(x, xs, ys):
    """log-log interpolation; raises outside the tabulated range instead of clamping."""
    if not np.all((x >= xs.min() * (1 - 1e-9)) & (x <= xs.max() * (1 + 1e-9))):
        raise ValueError(f"interp: {x} outside table range [{xs.min():g}, {xs.max():g}]")
    return np.exp(np.interp(np.log(x), np.log(xs), np.log(ys)))


def compare_walls(a):
    """Compare no walls with wall scattering (values a.compare of a):
    R_max and t_life against Delta E, and R_out(t) at 100 keV."""
    import fld_hotspot as fh
    import fld_slab_collapse as fc
    eu = e_unit(a.d)
    cases = [None] + list(a.compare)
    ls = {None: "-", 1.0: "--", 2.0: ":"}
    lab = lambda aa: "no walls" if aa is None else rf"walls $a={aa:g}$"
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    out = open(datapath("fld_slab_d68_walls.txt"), "w")
    out.write("# d = %g um, T_pk = %g. Ratios to no walls, and values, FLD.\n"
              "# T_bg  a  R_max/diff_coeff[l_c]  t_max/DQ2  t_life/DQ2  "
              "R_max(100keV)[um]  t_max(100keV)[us]  t_life(100keV)[us]\n" % (a.d, a.tpeak))
    for j, tb in enumerate(a.tbgs):
        for aa in cases:
            wall = None if aa is None else aa * a.d / L_C
            d = np.loadtxt(datapath(table(a.tpeak, tb, wall, cover=1e4)))
            E = d[:, 0] * eu
            m = E >= 1.0
            axs[0].loglog(E[m], d[m, 3] * L_C, ls.get(aa, "-."), color=f"C{j}",
                          label=rf"$T_{{bg}}={tb:g}$, " + lab(aa))
            axs[1].loglog(E[m], d[m, 7] * T_UNIT, ls.get(aa, "-."), color=f"C{j}",
                          label=rf"$T_{{bg}}={tb:g}$, " + lab(aa))
            Q = 100.0 / eu
            out.write(f"{tb:g} {aa if aa else 0:g} {d[-1, 4] / d[-1, 0]**0.5:.4f} "
                      f"{d[-1, 6] / d[-1, 0]:.4f} {d[-1, 8] / d[-1, 0]:.4f} "
                      f"{interp(Q, d[:, 0], d[:, 3]) * L_C:.4g} "
                      f"{interp(Q, d[:, 0], d[:, 5]) * T_UNIT:.4g} "
                      f"{interp(Q, d[:, 0], d[:, 7]) * T_UNIT:.4g}\n")
    out.close()
    print(open(datapath("fld_slab_d68_walls.txt")).read())
    axs[0].axhline(a.d, color="k", lw=0.8)
    for ax, yl in zip(axs, [r"$R_{\max}$  [$\mu$m]", r"$t_{\rm life}$  [$\mu$s]"]):
        ax.set_xlabel(r"$\Delta E$  [keV]")
        ax.set_ylabel(yl)
        ax.legend(fontsize=6.5, ncol=1)
    axs[0].set_title(rf"$d={a.d:g}\,\mu$m, $T_{{pk}}={a.tpeak:g}\,T_c$: "
                     r"wall scattering $1/\ell_{\rm eff}=1/\ell+1/(a d)$", fontsize=9)
    fig.tight_layout()
    fig.savefig(figpath("fld_slab_d68_walls_rmax.png"), dpi=130)
    plt.close(fig)
    print("saved fld_slab_d68_walls_rmax.png")

    # R_out(t) at 100 keV, one panel per T_bg
    fig, axs = plt.subplots(1, len(a.tbgs), figsize=(5 * len(a.tbgs), 4.2))
    for ax, tb in zip(axs, a.tbgs):
        for k, aa in enumerate(cases):
            fh.WALL = None if aa is None else aa * a.d / L_C
            r = fc.resolved(100.0 / eu, a.tpeak, tb)
            t, R = r["t"] * T_UNIT, r["R_out"] * L_C
            mm = t <= 1.02 * r["t_life"] * T_UNIT
            ax.plot(t[mm], R[mm], color=f"C{k}", label=lab(aa))
            ax.plot([r["t_max"] * T_UNIT], [r["R_max"] * L_C], "o", ms=4, color=f"C{k}")
        fh.WALL = None
        ax.axhline(a.d, color="k", lw=0.8, ls=":")
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        ax.set_xlabel(r"$t$  [$\mu$s]")
        ax.set_ylabel(r"$R_{\rm n}$  [$\mu$m]")
        ax.set_title(rf"$\Delta E=100$ keV, $d={a.d:g}\,\mu$m, $T_{{bg}}={tb:g}\,T_c$",
                     fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figpath("fld_slab_d68_walls_Rt.png"), dpi=130)
    plt.close(fig)
    print("saved fld_slab_d68_walls_Rt.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=float, default=6.8, help="slab thickness in um")
    ap.add_argument("--tpeak", type=float, default=10.0)
    ap.add_argument("--tbgs", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    ap.add_argument("--a", type=float, default=None,
                    help="wall scattering, 1/l_eff = 1/l + 1/(a d) (default: none)")
    ap.add_argument("--compare", type=float, nargs="+", default=None, metavar="A",
                    help="only compare no walls with these values of a")
    a = ap.parse_args()
    eu = e_unit(a.d)
    if a.compare:
        compare_walls(a)
        raise SystemExit
    import fld_hotspot as fh
    wall = None if a.a is None else a.a * a.d / L_C
    fh.WALL = wall
    sfx = "" if a.a is None else f"_a{a.a:g}"
    print(f"walls: {'none' if wall is None else f'a = {a.a:g}, a d = {wall:.4g} l_c'}")
    print(f"d = {a.d} um = {a.d / L_C:.3f} l_c; Delta Q_2 = 1 <-> {eu:.3f} keV; "
          f"time unit {T_UNIT:.4f} us")

    # ---------- R_max and times against Delta E ----------
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    tabs = {}
    for j, tb in enumerate(a.tbgs):
        d = np.loadtxt(datapath(table(a.tpeak, tb, wall, cover=1e4)))   # plots run to eu * 1e4
        tabs[tb] = d
        E = d[:, 0] * eu
        c = f"C{j}"
        lab = rf"$T_{{bg}}={tb:g}\,T_c$"
        axs[0].loglog(E, d[:, 3] * L_C, "o-", ms=3, color=c, label=lab + " FLD")
        axs[0].loglog(E, d[:, 4] * L_C, "--", color=c, lw=1, label=lab + " diffusion")
        axs[0].loglog(E, r_bound_coeff(tb) * np.sqrt(d[:, 0]) * L_C, ":", color=c, lw=1)
        axs[1].loglog(E, d[:, 7] * T_UNIT, "o-", ms=3, color=c, label=lab + r" $t_{\rm life}$")
        axs[1].loglog(E, d[:, 5] * T_UNIT, "s--", ms=2, color=c, lw=1, label=lab + r" $t_{\max}$")
    axs[0].axhline(a.d, color="k", lw=0.8)
    axs[0].text(2e-3, a.d * 1.15, rf"$d={a.d:g}\,\mu$m", fontsize=8)
    axs[0].set_xlim(0.1, eu * 1e4)                # below ~0.1 keV R_max << d
    axs[0].set_ylim(0.3, None)
    axs[0].set_xlabel(r"$\Delta E$  [keV]")
    axs[0].set_ylabel(r"$R_{\max}$  [$\mu$m]")
    axs[0].set_title(rf"slab $d={a.d:g}\,\mu$m, $T_{{pk}}={a.tpeak:g}\,T_c$"
                     + ("" if a.a is None else rf", walls $a={a.a:g}$") + "; "
                     "dotted: energy bound; column picture needs $R_{\\max}\\gg d$", fontsize=9)
    axs[0].legend(fontsize=7)
    axs[1].set_xlim(axs[0].get_xlim())
    axs[1].set_xlabel(r"$\Delta E$  [keV]")
    axs[1].set_ylabel(r"time  [$\mu$s]")
    axs[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figpath(f"fld_slab_d68_rmax{sfx}.png"), dpi=130)
    plt.close(fig)
    print(f"saved fld_slab_d68_rmax{sfx}.png")

    # ---------- table in physical units ----------
    Es = [3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
    with open(datapath(f"fld_slab_d68{sfx}.txt"), "w") as fo:
        fo.write(f"# slab d = {a.d} um, T_pk = {a.tpeak:g} T_c, 5.5 bar, walls: "
                 f"{'none' if a.a is None else f'a = {a.a:g}'}. FLD values; "
                 "R in um, times in us\n# T_bg  dE[keV]  DQ2  R_max  R_max/d  "
                 "FLD/diff  t_max  t_life  t_life-t_max\n")
        for tb in a.tbgs:
            d = tabs[tb]
            for E in Es:
                Q = E / eu
                if Q > d[-1, 0]:
                    continue
                R = interp(Q, d[:, 0], d[:, 3]) * L_C
                ratio = R / (interp(Q, d[:, 0], d[:, 4]) * L_C)
                tm = interp(Q, d[:, 0], d[:, 5]) * T_UNIT
                tl = interp(Q, d[:, 0], d[:, 7]) * T_UNIT
                line = (f"{tb:4g} {E:8g} {Q:9.4g} {R:8.4g} {R / a.d:7.3g} {ratio:6.3f} "
                        f"{tm:9.4g} {tl:9.4g} {tl - tm:9.4g}")
                fo.write(line + "\n")
                print(line)
        # diffusive coefficients
        for tb in a.tbgs:
            d = tabs[tb]
            fo.write(f"# T_bg={tb:g}: R_max^diff = {d[-1, 4] / d[-1, 0]**0.5:.4f} DQ2^1/2 l_c "
                     f"(bound {r_bound_coeff(tb):.4f}), t_max = {d[-1, 6] / d[-1, 0]:.4f} DQ2, "
                     f"t_life = {d[-1, 8] / d[-1, 0]:.4f} DQ2\n")
    print(f"saved fld_slab_d68{sfx}.txt")

    # ---------- R_out(t) in physical units ----------
    import fld_slab_collapse as fc
    Eplot = [10.0, 100.0, 1000.0]
    fig, axs = plt.subplots(1, len(Eplot), figsize=(5 * len(Eplot), 4.2))
    fig2, ax2 = plt.subplots(figsize=(6, 4.3))
    ff = np.linspace(0, 1, 201)
    prof = {}
    for k, E in enumerate(Eplot):
        for j, tb in enumerate(a.tbgs):
            r = fc.resolved(E / eu, a.tpeak, tb)
            t, R = r["t"] * T_UNIT, r["R_out"] * L_C
            tm, tl = r["t_max"] * T_UNIT, r["t_life"] * T_UNIT
            m = t <= 1.02 * tl
            axs[k].plot(t[m], R[m], color=f"C{j}", label=rf"$T_{{bg}}={tb:g}\,T_c$")
            axs[k].plot([tm], [r["R_max"] * L_C], "o", color=f"C{j}", ms=4)
            print(f"dE={E:g} keV T_bg={tb:g}: R_max={r['R_max'] * L_C:.3g} um "
                  f"t_max={tm:.3g} us t_life={tl:.3g} us collapse={tl - tm:.3g} us "
                  f"Q_N(t_max)={r['QN'][np.argmin(abs(r['t'] - r['t_max']))] * eu:.3g} keV")
            if E == 100.0:
                prof[tb] = r
                mm = (r["t"] >= r["t_max"]) & (r["t"] <= r["t_life"])
                f = (r["t"][mm] - r["t_max"]) / (r["t_life"] - r["t_max"])
                ax2.plot(f, r["R_out"][mm] / r["R_max"], color=f"C{j}",
                         label=rf"$T_{{bg}}={tb:g}\,T_c$")
        axs[k].axhline(a.d, color="k", lw=0.8, ls=":")
        axs[k].set_xlabel(r"$t$  [$\mu$s]")
        axs[k].set_ylabel(r"$R_{\rm n}$  [$\mu$m]")
        axs[k].set_title(rf"$\Delta E={E:g}$ keV ($\Delta Q_2={E / eu:.3g}$), "
                         rf"$d={a.d:g}\,\mu$m", fontsize=9)
        axs[k].set_xlim(0, None)
        axs[k].set_ylim(0, None)
        axs[k].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figpath(f"fld_slab_d68_Rt{sfx}.png"), dpi=130)
    plt.close(fig)
    print(f"saved fld_slab_d68_Rt{sfx}.png")
    ax2.plot(ff, np.sqrt(1 - ff**2), "k--", lw=1, label=r"$\sqrt{1-f^2}$")
    ax2.set_xlabel(r"$f=(t-t_{\max})/(t_{\rm life}-t_{\max})$")
    ax2.set_ylabel(r"$R_{\rm n}/R_{\max}$")
    ax2.set_title(rf"collapse, $\Delta E=100$ keV, $d={a.d:g}\,\mu$m", fontsize=9)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    fig2.savefig(figpath(f"fld_slab_d68_collapse{sfx}.png"), dpi=130)
    print(f"saved fld_slab_d68_collapse{sfx}.png")

    # ---------- T(r) during the collapse, 100 keV, three T_bg ----------
    fig, axs = plt.subplots(1, len(a.tbgs), figsize=(5 * len(a.tbgs), 4.2), sharey=True)
    cmap = plt.get_cmap("plasma")
    fs = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    for ax, tb in zip(axs, a.tbgs):
        r = prof[tb]
        tm, tl = r["t_max"], r["t_life"]
        for j, f in enumerate(fs):
            i = np.argmin(abs(r["t"] - (tm + f * (tl - tm))))
            ax.plot(r["r"] * L_C, r["T"][i], color=cmap(j / len(fs)),
                    label=rf"$f={f:g}$, $t={r['t'][i] * T_UNIT:.2f}\,\mu$s")
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_xlim(0, 1.6 * r["R_max"] * L_C)
        ax.set_ylim(0.65, 1.7)
        ax.set_xlabel(r"$r$  [$\mu$m]")
        ax.set_title(rf"$T_{{bg}}={tb:g}\,T_c$: $R_{{\max}}={r['R_max'] * L_C:.3g}\,\mu$m, "
                     rf"$t_{{\rm life}}={tl * T_UNIT:.3g}\,\mu$s", fontsize=9)
        ax.legend(fontsize=6.5)
    axs[0].set_ylabel(r"$T/T_c$")
    fig.suptitle(rf"Collapse of the normal region, $\Delta E=100$ keV, $d={a.d:g}\,\mu$m, "
                 rf"$T_{{pk}}={a.tpeak:g}\,T_c$", fontsize=10)
    fig.tight_layout()
    fig.savefig(figpath(f"fld_slab_d68_profiles{sfx}.png"), dpi=130)
    print(f"saved fld_slab_d68_profiles{sfx}.png")
