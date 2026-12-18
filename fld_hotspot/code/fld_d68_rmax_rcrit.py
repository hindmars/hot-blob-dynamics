"""
Normal-region size against the critical bubble radius, 6.8 um slab, walls a = 1,
T_pk = 10 T_c, FLD, FL and SF backgrounds, sphere and column, p = 5.5 bar.

Critical radius of a B bubble in metastable A, in the experimental field H = 0.03 T
(fld_d68_rcrit_gl_bubble_H0.03.txt), shown as a band 2 R_c:
    lower edge  2 R_mid : exact GL bubble, radius halfway from B to A;
    centre      2 R_E   : exact GL bubble, energy radius, E_c = (2 pi/3)(f_A - f_B) R_E^3;
    upper edge  2 R_E (f_A - f_B)_GL/(f_A - f_B)_BCS : weak-coupling BCS bulk free
                          energy difference with sigma_AB unchanged (fld_d68_bcs_ab.txt),
                          the largest of the beyond-GL estimates (x1.29 at t = 0.7;
                          zero-field ratio, -> 1 near T_c where the field matters).
Also shown: thin-wall R_c with sigma_AB = 0.95 |f_B| xi_GL(T) in field (he3_tools
default; grey dashed), the zero-field exact 2 R_E (thin black), and the field A-B
equilibrium t_AB(H) above which B cannot nucleate.

Left:  R_max(t) at Delta E = 1 keV (points: simulation; lines: explicit formula), and the band.
Right: the energy for which R_max = 2 R_c (formula: lines = centre, shading = band;
       points: simulations at the centre).

Writes fld_d68_rmax_rcrit.png and fld_d68_rmax_rcrit.txt.

Usage:
    python fld_d68_rmax_rcrit.py
"""
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from fld_d68_lowE import EU, L_C, D
from fld_d68_fld_vs_diff import fname
from fld_d68_rmax_vs_t import TBGS, BC, NPOW, GCOL, rmax_formula, rmax_sim

K = 2.0          # R_max = K R_c


def energy_formula(g, e, t, R):
    B, c = BC[(g, e)]
    return (1 - t**2) * (R / (B * (1 - c * np.sqrt(1 - t))))**NPOW[g]


def energy_sim(g, tb, e, R):
    """Delta E [keV] with R_max = R, from the scan table (nan outside it)."""
    d = np.loadtxt(datapath(fname(g, tb, e)))
    Es, Rs = d[:, 0] * EU[g], d[:, 3] * L_C
    if not Rs.min() <= R <= Rs.max():
        return np.nan
    return np.exp(np.interp(np.log(R), np.log(Rs), np.log(Es)))


def logfit(t0, R0):
    """R(t) interpolated as log R against log(1-t) (R ~ (1-t)^(-1/2) near T_c)."""
    return lambda t: np.exp(np.interp(-np.log(1 - np.asarray(t)), -np.log(1 - t0), np.log(R0)))


H_FIELD = 0.03      # tesla
T_AB_H = 0.99650    # he3_magnetic.tAB_mag(5.5, 0.03)


def radii(H=H_FIELD):
    tag = f"_H{H:g}" if H else ""
    tg, Rmid, RE, Rthin = np.loadtxt(datapath(f"fld_d68_rcrit_gl_bubble{tag}.txt"), usecols=(0, 1, 2, 3)).T
    tb, _, _, rat = np.loadtxt(datapath("fld_d68_bcs_ab.txt"), usecols=(0, 1, 2, 3)).T
    lo, mid, thin = logfit(tg, Rmid), logfit(tg, RE), logfit(tg, Rthin)
    hi = lambda t: mid(t) / np.interp(t, tb, rat)
    return lo, mid, hi, thin


def main():
    lo, mid, hi, thin = radii()
    mid0 = radii(0)[1]
    plt.rcParams.update({"font.size": 15})
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    tt = np.linspace(0.7, 0.99, 300)        # R_max formula: fitted range
    tr = np.linspace(0.7, 0.995, 300)       # critical radius
    styles = (("normal", "-", "o", None), ("gl_sc", "--", "s", "white"))

    ax = axs[0]
    ax.fill_between(tr, K * lo(tr), K * hi(tr), color="0.8", lw=0, zorder=0)
    ax.plot(tr, K * mid(tr), color="k", lw=2.5)
    ax.plot(tr, K * thin(tr), color="0.45", lw=1.3, ls=(0, (5, 3)))
    ax.plot(tr, K * mid0(tr), color="k", lw=0.9)
    for g in ("sphere", "column"):
        for e, ls, mk, mf in styles:
            ax.plot(tt, rmax_formula(g, e, tt, 1.0), ls, color=GCOL[g], lw=2)
            ax.plot(TBGS, [rmax_sim(g, tb, e, 1.0) for tb in TBGS], mk, color=GCOL[g],
                    mfc=mf or GCOL[g], mew=1.8, ms=8, ls="none")
    ax.axhline(D / 2, color="gray", ls=":", lw=1.2)
    ax.text(0.705, D / 2 * 1.04, r"$d/2$", color="gray", fontsize=12)
    ax.set_title(r"$R_{\max}$ at $\Delta E = 1\,$keV and $2R_c$", fontsize=14)
    ax.set_ylabel(r"radius  [$\mu$m]")

    ax = axs[1]
    rows = []
    for g in ("sphere", "column"):
        for e, ls, mk, mf in styles:
            Elo, Emid, Ehi = (energy_formula(g, e, tt, K * f(tt)) for f in (lo, mid, hi))
            ax.fill_between(tt, Elo, Ehi, color=GCOL[g], alpha=0.12 if e == "normal" else 0.08, lw=0)
            ax.plot(tt, Emid, ls, color=GCOL[g], lw=2)
            Esim = [energy_sim(g, tb, e, K * mid(tb)) for tb in TBGS]
            ax.plot(TBGS, Esim, mk, color=GCOL[g], mfc=mf or GCOL[g], mew=1.8, ms=8, ls="none")
            rows += [(g, e, tb, *(K * f(tb) for f in (lo, mid, hi, thin)),
                      *(energy_formula(g, e, tb, K * f(tb)) for f in (lo, mid, hi, thin)), Es)
                     for tb, Es in zip(TBGS, Esim)]
    ax.set_title(rf"Energy for which $R_{{\max}} = {K:g}R_c$", fontsize=14)
    ax.set_ylabel(r"$\Delta E$  [keV]")

    for ax in axs:
        ax.set_yscale("log")
        ax.set_xlabel(r"$t = T_{\rm bg}/T_c$")
        ax.grid(alpha=0.25, which="both", lw=0.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
    h = [plt.Line2D([], [], color=GCOL[g], lw=2, label=g) for g in ("sphere", "column")]
    h += [plt.Line2D([], [], color="0.4", marker="o", ls="-", lw=2, label="FL"),
          plt.Line2D([], [], color="0.4", marker="s", mfc="white", ls="--", lw=2, label="SF")]
    h2 = [plt.Line2D([], [], color="k", lw=2.5, label=rf"$2R_c$, exact GL bubble ($R_E$), {H_FIELD:g}$\,$T"),
          plt.Line2D([], [], color="k", lw=0.9, label=r"same, $H = 0$"),
          matplotlib.patches.Patch(color="0.8", label=r"band: GL $R_{\rm mid}$ to BCS bulk"),
          plt.Line2D([], [], color="0.45", lw=1.3, ls=(0, (5, 3)),
                     label=r"thin wall, $\sigma_{AB}=0.95|f_B|\xi_{\rm GL}$, " + f"{H_FIELD:g}" + r"$\,$T")]
    leg = axs[0].legend(handles=h, loc="upper left", fontsize=12)
    axs[0].add_artist(leg)
    axs[0].legend(handles=h2, loc="lower right", fontsize=11)
    for ax in axs:
        ax.axvline(T_AB_H, color="0.3", lw=1, ls="-.")
    axs[0].text(T_AB_H - 0.002, 0.82, rf"$t_{{AB}}({H_FIELD:g}\,$T$)$", rotation=90, ha="right",
                va="bottom", fontsize=11, color="0.3")
    fig.text(0.5, 0.005, f"B bubble in A, 5.5 bar, H = {H_FIELD:g} T.  Points: simulation; lines: formula "
             r"$R_{\max} = B(1-c\sqrt{1-t})\,[\Delta E/(1-t^2)]^{1/n}$", ha="center",
             fontsize=12, color="0.3")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figpath("fld_d68_rmax_rcrit.png"), dpi=150)
    with open(datapath("fld_d68_rmax_rcrit.txt"), "w") as fo:
        fo.write(f"# Delta E [keV] for R_max = {K:g} R_c, 6.8 um slab, a = 1, p = 5.5 bar, H = {H_FIELD:g} T\n"
                 "# R_c: lo = exact GL R_mid, mid = exact GL R_E, hi = R_E x BCS bulk factor, "
                 "thin = thin wall sigma = 0.95\n"
                 "# geom   eos     t    2Rc[um]: lo    mid    hi   thin    E_formula: lo  mid  hi  thin   E_sim(mid)\n")
        for g, e, tb, *v in rows:
            fo.write(f"{g:6s} {e:6s} {tb:5.2f}  " + " ".join(f"{x:6.3f}" for x in v[:4]) + "   "
                     + " ".join(f"{x:7.3g}" for x in v[4:]) + "\n")
    print("saved fld_d68_rmax_rcrit.png, fld_d68_rmax_rcrit.txt")
    print(open(datapath("fld_d68_rmax_rcrit.txt")).read())


if __name__ == "__main__":
    main()
