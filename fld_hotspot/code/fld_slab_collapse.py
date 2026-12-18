"""
Collapse of the normal region (T > T_c) of a hot column in a slab, from its
maximum radius to the return of the superfluid. Cylindrical geometry, see
fld_slab_scan.py. Units: lengths l_c, times l_c^2/D_c, energy per unit slab
thickness in C_Vc T_c l_c^2 (Delta Q_2).

Each case is run twice: once (fld_slab_scan.run_one) to locate t_max and
t_life, then again with output times concentrated in [t_max, t_life], so
that the collapse is resolved even in the free-streaming regime, where it
takes well under 1% of the lifetime.

Figures:
  fld_slab_collapse_profiles_Tp<T>_Tb<T>.png
      T(r) during the collapse, diffusive (Delta Q_2 = 100) and
      free-streaming (Delta Q_2 = 1e-4) cases
  fld_slab_collapse_shape_Tp<T>_Tb<T>.png
      R_out / R_max and Q_N / Delta Q_2 against the collapse fraction
      f = (t - t_max)/(t_life - t_max), for a range of Delta Q_2, with
      R^2 = R_max^2 (1 - f^2) and the 3D diffusive collapse for comparison

Usage:
    python fld_slab_collapse.py [--tpeak 10] [--tbg 0.7] [--prof 100 1e-4] [--dqs ...]
"""
import argparse
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fld_hotspot as fh
import fld_slab_scan as s
from fld_radius import hot_radius

V_F = 3.0
T_BG = 0.7                     # set from --tbg; used in figure titles


def resolved(dq2, T_pk, T_bg, diffusion=False, n_coll=1500, n_early=300):
    """Run one case with the collapse resolved by n_coll output times.

    Returns dict with r [l_c], t [l_c^2/D_c], T(t, r), R_out, Q_N, P, and
    t_max, t_life, R_max (refined)."""
    first = s.run_one(dq2, T_pk, T_bg, diffusion=diffusion)
    r0, eps = first["r0"], first["eps"]
    tm, tl = first["t_max"], first["t_life"]
    # solver units: t_code = t * 3 / r0
    c = V_F / r0
    span = tl - tm
    # t_max and t_life from the first run are known to one output step;
    # pad the window so that both fall inside it
    lo = max(0.0, tm - 0.3 * span - 0.02 * tm)
    hi = tl + 0.05 * span
    t_out = np.unique(np.concatenate([[0.0], np.geomspace(1e-4 * hi, hi, n_early),
                                      np.linspace(lo, hi, n_coll)])) * c
    lam_saved = fh.lam
    lamf = s.lam_diffusion if diffusion else lam_saved
    fh.lam = lamf
    try:
        rc, t, q, E = fh.solve(eps, t_out)
    finally:
        fh.lam = lam_saved
    T = np.sqrt(2.0 * q)
    R_out, _ = hot_radius(rc, T, 1.0, dim=2)
    QN, P, alpha = s.edge_diagnostics(rc, q, R_out, eps, 0.5 * T_bg**2, lamf)
    alive = np.nonzero(R_out > 0)[0]
    k = np.argmax(R_out)
    return dict(dq2=dq2, r=rc * r0, t=t / c, T=T, R_out=R_out * r0,
                QN=2 * np.pi * QN * r0**2, P=2 * np.pi * P * V_F * r0,
                alpha=alpha, R_max=R_out[k] * r0, t_max=t[k] / c,
                t_life=t[alive[-1] + 1] / c)


def collapse_3d(T_pk, T_bg):
    """3D diffusive collapse curve R/R_max against f, for comparison."""
    import fld_rmax_scan as s3
    fh.DIM = 3
    try:
        r = s3.run_one(1e4, T_pk, T_bg, nt=1500, diffusion=True)
    finally:
        fh.DIM = 2
    t, R = r["t"], r["R_out"]
    m = t >= r["t_max"]
    f = (t[m] - r["t_max"]) / (r["t_life"] - r["t_max"])
    return f, R[m] / r["R_max"]


def plot_profiles(cases, T_pk, out):
    fig, axs = plt.subplots(1, len(cases), figsize=(5.5 * len(cases), 4.2))
    cmap = plt.get_cmap("plasma")
    fs = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    for ax, c in zip(axs, cases):
        tm, tl = c["t_max"], c["t_life"]
        for j, f in enumerate(fs):
            i = np.argmin(abs(c["t"] - (tm + f * (tl - tm))))
            ax.plot(c["r"] / c["R_max"], c["T"][i], color=cmap(j / len(fs)),
                    label=rf"$f={f:g}$")
        # profile at the start, for reference
        ax.plot(c["r"] / c["R_max"], c["T"][0], color="0.6", ls=":", lw=1, label=r"$t=0$")
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_xlim(0, 1.6)
        Tm = c["T"][np.argmin(abs(c["t"] - tm))]
        ax.set_ylim(0.65, 1.15 * max(1.2, Tm[0]))
        ax.set_xlabel(r"$r / R_{\max}$")
        ax.set_ylabel(r"$T/T_c$")
        ax.set_title(rf"$\Delta Q_2={c['dq2']:g}$: $R_{{\max}}={c['R_max']:.3g}\,\ell_c$, "
                     rf"$t_{{\max}}={tm:.3g}$, $t_{{\rm life}}={tl:.3g}$", fontsize=9)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(rf"Collapse of the normal region, slab, $T_{{pk}}={T_pk:g}\,T_c$, $T_{{bg}}={T_BG:g}\,T_c$; "
                 r"$f=(t-t_{\max})/(t_{\rm life}-t_{\max})$", fontsize=10)
    fig.tight_layout()
    fig.savefig(figpath(out), dpi=130)
    plt.close(fig)
    print("saved", out)


def plot_shape(cases, f3, R3, T_pk, out):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    cmap = plt.get_cmap("viridis")
    ff = np.linspace(0, 1, 201)
    for j, c in enumerate(cases):
        tm, tl = c["t_max"], c["t_life"]
        m = (c["t"] >= tm) & (c["t"] <= tl)
        f = (c["t"][m] - tm) / (tl - tm)
        col = cmap(j / max(1, len(cases) - 1))
        lab = rf"$\Delta Q_2={c['dq2']:g}$"
        axs[0].plot(f, c["R_out"][m] / c["R_max"], color=col, label=lab)
        axs[1].plot(f, c["QN"][m] / c["dq2"], color=col, label=lab)
        # collapse rate of the area, normalised to the pure-diffusion law:
        # A/A_max against f
        axs[2].plot(f, (c["R_out"][m] / c["R_max"])**2, color=col, label=lab)
    axs[0].plot(ff, np.sqrt(1 - ff**2), "k--", lw=1, label=r"$\sqrt{1-f^2}$")
    axs[0].plot(f3, R3, "r:", lw=1.5, label="3D, diffusive")
    axs[2].plot(ff, 1 - ff**2, "k--", lw=1, label=r"$1-f^2$")
    axs[0].set_ylabel(r"$R_{\rm n}/R_{\max}$")
    axs[1].set_ylabel(r"$Q_N/\Delta Q_2$  (excess energy inside $R_{\rm n}$)")
    axs[2].set_ylabel(r"$A/A_{\max} = (R_{\rm n}/R_{\max})^2$")
    for ax in axs:
        ax.set_xlabel(r"$f=(t-t_{\max})/(t_{\rm life}-t_{\max})$")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, None)
    axs[0].legend(fontsize=7)
    axs[1].legend(fontsize=7)
    fig.suptitle(rf"Slab, $T_{{pk}}={T_pk:g}\,T_c$, $T_{{bg}}={T_BG:g}\,T_c$ (FLD)", fontsize=10)
    fig.tight_layout()
    fig.savefig(figpath(out), dpi=130)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tpeak", type=float, default=10.0)
    ap.add_argument("--tbg", type=float, default=0.7)
    ap.add_argument("--prof", type=float, nargs=2, default=[100.0, 1e-4],
                    help="the two Delta Q_2 values for the profile figure")
    ap.add_argument("--wall", type=float, default=None,
                    help="wall-scattering length a*d in l_c (default: no walls)")
    ap.add_argument("--no3d", action="store_true", help="skip the 3D comparison curve")
    ap.add_argument("--dqs", type=float, nargs="+", default=None,
                    help="Delta Q_2 values for the collapse-shape figure and table")
    a = ap.parse_args()
    fh.WALL = a.wall
    wtag = "" if a.wall is None else f"_wall{a.wall:.4g}"
    tag = f"Tp{a.tpeak:g}_Tb{a.tbg:g}{wtag}"
    T_BG = a.tbg                                   # for figure titles
    prof = [resolved(dq, a.tpeak, a.tbg) for dq in a.prof]
    plot_profiles(prof, a.tpeak, f"fld_slab_collapse_profiles_{tag}.png")
    # below ~1e-5 the edge stalls at R_max (R_out flat to <0.1%) and t_max
    # is ill-defined, so the collapse is only analysed down to 1e-4
    dqs = a.dqs or [1e2, 1.0, 1e-1, 1e-2, 1e-3, 1e-4]
    cases = [resolved(dq, a.tpeak, a.tbg) for dq in dqs]
    f3, R3 = ([], []) if a.no3d else collapse_3d(a.tpeak, a.tbg)
    plot_shape(cases, f3, R3, a.tpeak, f"fld_slab_collapse_shape_{tag}.png")
    # summary table of the collapse
    with open(datapath(f"fld_slab_collapse_{tag}.txt"), "w") as fo:
        fo.write("# Delta_Q2  R_max[l_c]  t_max  t_life  (t_life-t_max)/t_life  "
                 "Q_N(t_max)/DQ2  mean dQ_N/dt  R(f=0.5)/R_max  R(f=0.9)/R_max\n")
        for c in cases:
            tm, tl = c["t_max"], c["t_life"]
            i0 = np.argmin(abs(c["t"] - tm))
            Rf = lambda f: c["R_out"][np.argmin(abs(c["t"] - (tm + f * (tl - tm))))] / c["R_max"]
            line = (f"{c['dq2']:.4g} {c['R_max']:.5g} {tm:.5g} {tl:.5g} {(tl - tm) / tl:.4g} "
                    f"{c['QN'][i0] / c['dq2']:.4g} {c['QN'][i0] / (tl - tm):.4g} "
                    f"{Rf(0.5):.4f} {Rf(0.9):.4f}")
            fo.write(line + "\n")
            print(line)
