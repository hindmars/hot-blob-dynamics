"""
Plots of the slab (cylindrical) scans written by fld_slab_scan.py, and of the
collapse tables written by fld_slab_collapse.py.

  fld_slab_scan_<tag>.png       one T_pk: compensated R_max / Delta Q_2^{1/2}
                                (FLD and pure diffusion, energy bound) and
                                t_max, t_life against Delta Q_2
  fld_slab_compare_Tpeak.png    all T_pk: compensated R_max; ratio
                                R_max(FLD)/R_max(diff) against l_c/R_max(diff);
                                collapse duration (t_life - t_max)/Delta Q_2

Usage:
    python fld_slab_plots.py [--tpeaks 3 10 30] [--tbg 0.7] [--shade 3.13e-4]
"""
import argparse
import os
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fld_slab_scan import r_bound_coeff


def table(T_pk, T_bg, wall=None, cover=None):
    """Scan table for this T_pk (and wall length a d/l_c, None = no walls).
    If there are several, the one reaching the smallest Delta Q_2 among those
    whose range extends up to Delta Q_2 = cover (all of them if cover is None).
    Raises if no table reaches cover."""
    import glob
    import re
    wtag = "" if wall is None else f"_wall{wall:.4g}"
    fns = glob.glob(datapath(f"fld_slab_scan_Tp{T_pk:g}_Tb{T_bg:g}{wtag}_dq*.txt"))
    if not fns:
        return "missing"
    num = r"([0-9.]+(?:e[-+]?[0-9]+)?)"
    rng = {f: tuple(map(float, re.search(rf"_dq{num}-{num}\.txt$", f).groups())) for f in fns}
    if cover is not None:
        fns = [f for f in fns if rng[f][1] >= cover * (1 - 1e-9)]
        if not fns:
            raise ValueError(f"no slab scan for T_pk={T_pk:g}, T_bg={T_bg:g}, wall={wall} "
                             f"reaches Delta Q_2 = {cover:g}: {sorted(rng.values())}")
    return min(fns, key=lambda f: rng[f][0])


def plot_one(T_pk, T_bg):
    fn = table(T_pk, T_bg)
    d = np.loadtxt(datapath(fn))
    dq, Rf, Rd, tmf, tmd, tlf, tld = d[:, 0], d[:, 3], d[:, 4], d[:, 5], d[:, 6], d[:, 7], d[:, 8]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axs[0]
    ax.semilogx(dq, Rf / dq**0.5, "o-", ms=4, label="FLD")
    ax.semilogx(dq, Rd / dq**0.5, "s--", ms=3, label=r"pure diffusion ($\lambda=1/3$)")
    c = r_bound_coeff(T_bg)
    ax.axhline(c, color="k", ls=":", lw=1, label=rf"energy bound ${c:.3f}$")
    ax.set_ylim(0, 1.1 * c)
    ax.set_xlabel(r"$\Delta Q_2 = \Delta E/(C_{Vc}T_c\,\ell_c^2 d)$")
    ax.set_ylabel(r"$R_{\max}/\Delta Q_2^{1/2}$  $[\ell_c]$")
    ax.set_title(rf"Slab: $T_{{pk}}={T_pk:g}\,T_c$, $T_{{bg}}={T_bg:g}\,T_c$")
    ax.legend(fontsize=8, loc="lower left")
    ax = axs[1]
    ax.loglog(dq, tlf, "o-", ms=4, label=r"$t_{\rm life}$ FLD")
    ax.loglog(dq, tld, "s--", ms=3, label=r"$t_{\rm life}$ pure diffusion")
    ax.loglog(dq, tmf, "o-", ms=3, alpha=0.6, label=r"$t_{\max}$ FLD")
    ax.loglog(dq, tmd, "s--", ms=2, alpha=0.6, label=r"$t_{\max}$ pure diffusion")
    ax.loglog(dq, tld[-1] * dq / dq[-1], "k:", lw=1, label=r"$\propto\Delta Q_2$")
    ax.loglog(dq, tlf[0] * (dq / dq[0])**0.5, "k-.", lw=1, label=r"$\propto\Delta Q_2^{1/2}$")
    ax.set_xlabel(r"$\Delta Q_2$")
    ax.set_ylabel(r"time  $[\ell_c^2/D_c]$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = fn.replace(".txt", ".png")
    fig.savefig(figpath(out), dpi=130)
    plt.close(fig)
    print("saved", out)


def onset(x, ratio, level):
    """Smallest l_c/R_diff at which ratio first exceeds level (log interp)."""
    o = np.argsort(x)
    x, ratio = x[o], ratio[o]
    i = np.nonzero(ratio > level)[0][0]
    return np.exp(np.interp(level, ratio[i - 1:i + 1], np.log(x[i - 1:i + 1])))


def plot_compare(T_pks, T_bg, shade, out="fld_slab_compare_Tpeak.png"):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    for j, T_pk in enumerate(T_pks):
        fn = table(T_pk, T_bg)
        if not os.path.exists(datapath(fn)):
            print("missing", fn)
            continue
        d = np.loadtxt(datapath(fn))
        dq, Rf, Rd = d[:, 0], d[:, 3], d[:, 4]
        c = f"C{j}"
        axs[0].semilogx(dq, Rf / dq**0.5, "o-", ms=3, color=c,
                        label=rf"FLD, $T_{{pk}}={T_pk:g}\,T_c$")
        axs[0].semilogx(dq, Rd / dq**0.5, "--", color=c,
                        label=rf"diffusion, $T_{{pk}}={T_pk:g}\,T_c$")
        x = 1.0 / Rd
        axs[1].semilogx(x, Rf / Rd, "o-", ms=3, color=c, label=rf"$T_{{pk}}={T_pk:g}\,T_c$")
        print(f"T_pk={T_pk:g}: diff coeff {Rd[-1] / dq[-1]**0.5:.4f}, "
              f"FS plateau {Rf[0] / dq[0]**0.5:.4f}, max ratio {(Rf / Rd).max():.3f}, "
              f"1% onset l_c/R_diff = {onset(x, Rf / Rd, 1.01):.2f}, "
              f"5% at {onset(x, Rf / Rd, 1.05):.2f}, "
              f"t_life ratio at 1e-8 = {d[0, 7] / d[0, 8]:.3g}, "
              f"diff t_max/Q {d[-1, 6] / dq[-1]:.4f}, t_life/Q {d[-1, 8] / dq[-1]:.4f}, "
              f"t_max/t_life {d[-1, 6] / d[-1, 8]:.3f}, min ratio {(Rf / Rd).min():.5f}")
        cf = f"fld_slab_collapse_Tp{T_pk:g}_Tb{T_bg:g}.txt"
        if os.path.exists(datapath(cf)):
            e = np.loadtxt(datapath(cf))
            axs[2].loglog(e[:, 0], (e[:, 3] - e[:, 2]) / e[:, 0], "o-", ms=4, color=c,
                          label=rf"FLD, $T_{{pk}}={T_pk:g}\,T_c$")
            axs[2].axhline((d[-1, 8] - d[-1, 6]) / dq[-1], color=c, ls="--", lw=1)
    cb = r_bound_coeff(T_bg)
    axs[0].axhline(cb, color="k", ls=":", lw=1, label=rf"energy bound ${cb:.3f}$")
    axs[0].set_ylim(0, 1.1 * cb)
    if shade:
        axs[0].axvspan(1e-30, shade, color="0.9", zorder=0)
        axs[0].set_xlim(5e-9, 2e4)
    axs[0].set_xlabel(r"$\Delta Q_2 = \Delta E/(C_{Vc}T_c\,\ell_c^2 d)$")
    axs[0].set_ylabel(r"$R_{\max}/\Delta Q_2^{1/2}$  $[\ell_c]$")
    axs[0].set_title(rf"Slab, $T_{{bg}}={T_bg:g}\,T_c$")
    axs[0].legend(fontsize=7, loc="lower left")
    axs[1].axhline(1.0, color="gray", lw=0.8)
    axs[1].set_xlabel(r"$\ell_c / R_{\max}^{\rm diff}$")
    axs[1].set_ylabel(r"$R_{\max}^{\rm FLD} / R_{\max}^{\rm diff}$")
    axs[1].legend(fontsize=8)
    axs[2].set_xlabel(r"$\Delta Q_2$")
    axs[2].set_ylabel(r"$(t_{\rm life}-t_{\max})/\Delta Q_2$  $[\ell_c^2/D_c]$")
    axs[2].set_title("collapse duration (dashed: pure diffusion)", fontsize=9)
    axs[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figpath(out), dpi=130)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tpeaks", type=float, nargs="+", default=[3, 10, 30])
    ap.add_argument("--tbg", type=float, default=0.7)
    ap.add_argument("--shade", type=float, default=None)
    a = ap.parse_args()
    for tp in a.tpeaks:
        if os.path.exists(datapath(table(tp, a.tbg))):
            plot_one(tp, a.tbg)
    plot_compare(a.tpeaks, a.tbg, a.shade)
