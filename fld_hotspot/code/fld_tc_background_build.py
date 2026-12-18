"""
Builds the near-T_c background models used by tc_background.py and the note
fld_tc_background.tex, from the profiles of fld_d68_profile_runs.py --late --nlate 65
(fld_d68_profile_late65.npz): 6.8 um slab, walls a = 1, T_pk = 10 T_c, FLD,
Fermi-liquid ("fl", EOS normal) and equilibrium-superfluid ("sf", EOS gl_sc) backgrounds.

Fits the Gaussian model of fld_d68_late_fit.py (points with T <= 1.2 T_c) and writes
  tc_background_data.npz        parameters (um, ns) and tables T(r, t) for tc_background.py
  fld_tc_background_params.txt  parameters and near-T_c accuracy, all cases
  fld_tc_background_rows_fl.tex, _sf.tex   LaTeX table rows (parameters, accuracy)
  fld_tc_background_store.npy   near-T_c quantities of simulation and model (for summary numbers)
  fld_tc_background_prof.png    profiles near T_c, both backgrounds (1 keV, T_bg = 0.8)
  fld_tc_background_tc.png      R_out, |dT/dr| and -dT/dt at T_c against time (1 keV, T_bg = 0.8)
  fld_tc_background_quench.png  -dT/dt at T_c against radius, all cases (simulation and model)

Usage:
    python fld_tc_background_build.py            (fits, data, figures)
    python fld_tc_background_build.py --slides   (slide versions of the figures, *_slides.png)
"""
import numpy as np
from paths import datapath, figpath, texpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fld_d68_late_fit as L
from fld_d68_lowE import L_C, EU
from fld_d68_sf_profiles import NS

BG = {"normal": "fl", "gl_sc": "sf"}
NAME = {"fl": "Fermi liquid", "sf": "superfluid (GL s.c.)"}
COL = {"fl": "k", "sf": "C1"}
SRC = "fld_d68_profile_late65.npz"


def near_tc(f, p_phys, c):
    """Simulation and model: R_out, |dT/dr|, -dT/dt at T_c at each stored time (physical units)."""
    import tc_background as tcb
    r, Tp, ts = c["r_tab"], c["T_tab"], c["t_tab"]
    tt, R = f["tt_full"] * NS, f["R_full"] * L_C
    Rdot = np.gradient(R, tt)
    out = dict(s=(ts - c["t_max"]) / (c["t_life"] - c["t_max"]), R=[], g=[], Q=[])
    for j, tj in enumerate(ts):
        g = L.crossing_gradient(r, Tp[j])
        Rj = np.interp(tj, tt, R)
        out["R"].append(Rj)
        out["g"].append(g)
        out["Q"].append(g * max(-np.interp(tj, tt, Rdot), 0.0))
    out = {k: np.asarray(v) for k, v in out.items()}
    out.update(Rm=tcb.R_out(c, ts), gm=tcb.grad_Tc(c, ts), Qm=tcb.quench_rate(c, ts))
    return out


def main():
    d = np.load(datapath(SRC))
    out, rows, txt = {}, [], []
    store = {}
    for g in L.GEOMS:
        for E in L.ES:
            for tb in L.TBGS:
                for eos in L.EOSS:
                    f = L.fit_case(d, g, E, tb, eos)
                    key = f"{g}_{E:g}_{tb:g}_{eos}"
                    n = f["n"]
                    Phi, D, t0 = f["p"]
                    bg = BG[eos]
                    k2 = f"{g}_{E:g}_{tb:g}_{bg}"
                    c = dict(Phi=Phi * L_C**n, D=D * L_C**2 / NS, t0=t0 * NS,
                             t_max=f["tm"] * NS, t_life=f["tl"] * NS, R_max=f["Rm"] * L_C,
                             r_tab=d[key + "__r"] * L_C, t_tab=d[key + "__t_prof"] * NS,
                             T_tab=d[key + "__T_prof"])
                    for kk, v in c.items():
                        out[f"{k2}__{kk}"] = v
                    c.update(n=n, Tbg=tb)
                    f["tt_full"], f["R_full"] = d[key + "__t"], d[key + "__R"]
                    nt = near_tc(f, None, c)
                    store[(g, E, tb, bg)] = (c, nt)
                    w = (nt["s"] >= 0.2) & (nt["s"] <= 0.9)
                    gr = nt["gm"][w] / nt["g"][w]
                    qr = nt["Qm"][w] / nt["Q"][w]
                    j5 = np.argmin(abs(nt["s"] - 0.5))
                    tauQ = 1.0 / nt["Q"][j5]
                    txt.append(f"{g:6s} {E:5g} {tb:4g} {bg:2s} {c['t_max']:8.2f} {c['t_life']:8.2f} {c['R_max']:6.3f}  "
                               f"{c['Phi']:10.4g} {c['D']:7.4f} {c['t0']:8.2f}  {Phi / (E / EU[g]):5.3f} "
                               f"{D / L.D_T:5.3f}  {f['dTband']:6.4f} {f['dR90']:5.3f}  "
                               f"{gr.min():4.2f}-{gr.max():4.2f}  {qr.min():4.2f}-{qr.max():4.2f}  {tauQ:8.2f}")
                    rows.append(f"{bg}|{g} & {E:g} & {tb:g} & {c['t_max']:.4g} & {c['t_life']:.4g} & "
                                f"{c['R_max']:.3g} & {c['Phi']:.3g} & {c['D']:.4f} & {c['t0']:.4g} & "
                                f"{f['dTband']:.3f} & {gr.min():.2f}--{gr.max():.2f} & "
                                f"{qr.min():.2f}--{qr.max():.2f} & {tauQ:.3g}\\\\")
    np.savez(datapath("tc_background_data.npz"), **out)
    with open(datapath("fld_tc_background_params.txt"), "w") as fo:
        fo.write("# T^2 = T_bg^2 + 2 Phi/(pi w^2)^(n/2) exp(-r^2/w^2), w^2 = 4 D (t - t0); r um, t ns, T in T_c\n"
                 "# Phi in um^n (n = 3 sphere, 2 column); D in um^2/ns; fit to T <= 1.2 T_c, t_max..t_life\n"
                 "# dT = max|T_mod - T_sim| for T <= 1.2; dR = max |R_out error|/R_max (first 90%);\n"
                 "# g, Q = model/simulation of |dT/dr| and -dT/dt at T_c (20-90% of collapse);"
                 " tauQ = T_c/(-dT/dt) at mid-collapse (simulation) [ns]\n"
                 "# geom  E[keV] T_bg bg  t_max   t_life   R_max  Phi        D       t0       Phi/PhiE D/D_T"
                 "  dT     dR     g          Q          tauQ\n")
        fo.write("\n".join(txt) + "\n")
    for bg in ("fl", "sf"):
        rr = [x.split("|", 1)[1] for x in rows if x.startswith(bg + "|")]
        open(texpath(f"fld_tc_background_rows_{bg}.tex"), "w").write("\n".join(rr) + "\n")
    np.save(datapath("fld_tc_background_store.npy"), {k: v[1] for k, v in store.items()}, allow_pickle=True)
    print(open(datapath("fld_tc_background_params.txt")).read())
    plots(store)


def plots(store, tag="", scale=1.0, suptitle=True, size=(16, 8.5), lscale=None, short=False):
    """Figures; tag is appended to the file names, scale multiplies all font sizes
    (lscale those of the legends, default scale)."""
    fs = lambda x: x * scale
    fl = lambda x: x * (scale if lscale is None else lscale)
    plt.rcParams.update({"font.size": fs(10)})
    import tc_background as tcb
    E, tb = 1.0, 0.8
    # profiles
    fig, axs = plt.subplots(2, 3, figsize=size)
    cmap = plt.get_cmap("viridis")
    S = [0.0, 0.25, 0.5, 0.75, 0.9]
    for i, g in enumerate(L.GEOMS):
        for j, bg in enumerate(("fl", "sf")):
            c, nt = store[(g, E, tb, bg)]
            ax = axs[i, j]
            for k, s in enumerate(S):
                jj = np.argmin(abs(nt["s"] - s))
                t = c["t_tab"][jj]
                col = cmap(k / len(S))
                ax.plot(c["r_tab"], c["T_tab"][jj], color=col, lw=2.6, alpha=0.4)
                ax.plot(c["r_tab"], tcb.T_gauss(c, c["r_tab"], t), color=col, lw=1.0,
                        label=(rf"$s={s:g}$" if short else rf"$s={s:g}$, $t={t:.3g}$ ns"))
            ax.axhline(1, color="gray", lw=0.7)
            ax.set_ylim(tb - 0.01, 1.25)
            ax.set_xlim(0, 2.5 * c["R_max"])
            ax.set_title(f"{g}, {NAME[bg]}", fontsize=fs(10))
            ax.set_xlabel(r"$r$  [$\mu$m]")
            ax.set_ylabel(r"$T/T_c$")
            ax.legend(fontsize=fl(7), loc="upper right" if short else "best")
        ax = axs[i, 2]
        for bg in ("fl", "sf"):
            c, nt = store[(g, E, tb, bg)]
            for s, ls in ((0.5, "-"), (0.85, "--")):
                jj = np.argmin(abs(nt["s"] - s))
                ax.plot(c["r_tab"] / c["R_max"], c["T_tab"][jj], ls, color=COL[bg],
                        label=(f"{bg.upper()}, $s={s:g}$" if short else f"{NAME[bg]}, $s={s:g}$"))
        ax.axhline(1, color="gray", lw=0.7)
        ax.set_xlim(0, 2.0)
        ax.set_ylim(0.9, 1.15)
        ax.set_xlabel(r"$r/R_{\max}$")
        ax.set_ylabel(r"$T/T_c$")
        ax.set_title(f"{g}: simulations compared near $T_c$", fontsize=fs(10))
        ax.legend(fontsize=fl(7))
    suptitle and fig.suptitle(rf"After $t_{{\max}}$, $\Delta E = {E:g}$ keV, $T_{{bg}} = {tb:g}\,T_c$; "
                 r"$s = (t-t_{\max})/(t_{\rm life}-t_{\max})$; thick faint: simulation, thin: Gaussian model")
    fig.tight_layout()
    fig.savefig(figpath(f"fld_tc_background_prof{tag}.png"), dpi=130)
    plt.close(fig)

    # near-T_c quantities against s
    fig, axs = plt.subplots(2, 3, figsize=size)
    for i, g in enumerate(L.GEOMS):
        for bg in ("fl", "sf"):
            c, nt = store[(g, E, tb, bg)]
            s = nt["s"]
            for j, (a, b, lab) in enumerate((("R", "Rm", r"$R_{\rm n}$ [$\mu$m]"),
                                             ("g", "gm", r"$|\partial T/\partial r|$ at $T_c$ [$T_c/\mu$m]"),
                                             ("Q", "Qm", r"$-\partial T/\partial t$ at $T_c$ [$T_c$/ns]"))):
                ax = axs[i, j]
                ax.plot(s, nt[a], color=COL[bg], lw=2.6, alpha=0.4)
                ax.plot(s, nt[b], color=COL[bg], lw=1.0, label=NAME[bg])
                ax.set_ylabel(lab)
                ax.set_xlabel(r"$s = (t-t_{\max})/(t_{\rm life}-t_{\max})$")
                ax.set_title(g, fontsize=fs(10))
                ax.set_xlim(0, 1)
        axs[i, 1].set_ylim(0, None)
        axs[i, 2].set_yscale("log")
        top = max(np.nanmax(store[(g, E, tb, bg)][1]["Q"]) for bg in ("fl", "sf"))
        axs[i, 2].set_ylim(top / 100, top * 2)
        axs[i, 0].legend(fontsize=fl(8))
    suptitle and fig.suptitle(rf"At the $T_c$ contour, $\Delta E = {E:g}$ keV, $T_{{bg}} = {tb:g}\,T_c$; "
                 "thick faint: simulation, thin: Gaussian model")
    fig.tight_layout()
    fig.savefig(figpath(f"fld_tc_background_tc{tag}.png"), dpi=130)
    plt.close(fig)

    # quench rate against radius, all cases
    fig, axs = plt.subplots(2, 3, figsize=size)
    ls = {0.7: "-", 0.8: "--", 0.9: ":"}
    for i, g in enumerate(L.GEOMS):
        for j, E in enumerate(L.ES):
            ax = axs[i, j]
            for tb in L.TBGS:
                for bg in ("fl", "sf"):
                    c, nt = store[(g, E, tb, bg)]
                    m = (nt["s"] > 0.05) & (nt["s"] < 0.98)
                    ax.plot(nt["R"][m] / c["R_max"], nt["Q"][m], ls[tb], color=COL[bg], lw=2.6, alpha=0.35)
                    ax.plot(nt["Rm"][m] / c["R_max"], nt["Qm"][m], ls[tb], color=COL[bg], lw=1.0,
                            label=rf"{NAME[bg]}, $T_{{bg}}={tb:g}$")
            ax.set_yscale("log")
            top = max(np.nanmax(store[(g, E, tb, bg)][1]["Q"]) for tb in L.TBGS for bg in ("fl", "sf"))
            ax.set_ylim(top / 40, top * 1.5)
            ax.set_xlim(0, 1.05)
            ax.set_xlabel(r"$R_{\rm n}/R_{\max}$")
            ax.set_ylabel(r"$-\partial T/\partial t$ at $T_c$ [$T_c$/ns]")
            ax.set_title(rf"{g}, $\Delta E = {E:g}$ keV", fontsize=fs(10))
    axs[0, 0].legend(fontsize=fl(6.5))
    suptitle and fig.suptitle("Quench rate at the $T_c$ contour against its radius (collapse runs right to left); "
                 "thick faint: simulation, thin: Gaussian model")
    fig.tight_layout()
    fig.savefig(figpath(f"fld_tc_background_quench{tag}.png"), dpi=130)
    plt.close(fig)


def slide_figures():
    """Slide versions (larger fonts, no overall title) from the saved data."""
    import tc_background as tcb
    nts = np.load(datapath("fld_tc_background_store.npy"), allow_pickle=True).item()
    store = {k: (tcb.case(*k), v) for k, v in nts.items()}
    plots(store, tag="_slides", scale=1.25, suptitle=False, size=(12, 5.4), lscale=1.35, short=True)


if __name__ == "__main__":
    import sys
    if "--slides" in sys.argv:
        slide_figures()
    else:
        main()
