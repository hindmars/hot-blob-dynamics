"""
Compare FLD vs pure-diffusion scans (from fld_rmax_scan.py --compare) for
different peak temperatures.

Left panel:  compensated radius R_max / Delta Q_0^{1/3} against Delta Q_0,
             FLD (solid) and pure diffusion (dashed), with the energy bound.
Right panel: ratio R_max(FLD) / R_max(diffusion) against l_c / R_max(diffusion),
             i.e. the mean free path at T_c compared with the size the normal
             region would have without flux limiting. If the edge of the
             normal region controls the crossover, the onset should coincide
             for all T_pk on this axis.

Usage:
    python fld_compare_tpeak.py TABLE.txt[:T_pk] ... [--tbg 0.7] [--out name.png]
                                [--shade DQ]
If :T_pk is omitted it is read from the "Tp<value>_" part of the filename.
--shade DQ greys out Delta Q_0 < DQ in the left panel (e.g. 3.13e-4, which is
1 eV at 5.5 bar: smaller deposits are of no physical interest).
"""
import argparse
import re
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fld_rmax_scan import r_bound_coeff


def parse(spec):
    """'file.txt:10' -> ('file.txt', 10.0); else take T_pk from the filename."""
    if ":" in spec:
        fn, tp = spec.rsplit(":", 1)
        return fn, float(tp)
    m = re.search(r"Tp([0-9.eE+-]+?)_", spec)
    if not m:
        raise ValueError(f"cannot find T_pk in {spec}; use FILE:T_pk")
    return spec, float(m.group(1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--tbg", type=float, default=0.7)
    ap.add_argument("--out", default="fld_rmax_compare_Tpeak.png")
    ap.add_argument("--shade", type=float, default=None,
                    help="grey out Delta Q_0 below this value (left panel)")
    a = ap.parse_args()

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for j, spec in enumerate(a.tables):
        fn, T_pk = parse(spec)
        d = np.loadtxt(datapath(fn))
        dq, Rf, Rd = d[:, 0], d[:, 3], d[:, 4]   # columns as written by fld_rmax_scan.py
        c = f"C{j}"
        axs[0].semilogx(dq, Rf / dq**(1 / 3), "o-", ms=3, color=c,
                        label=rf"FLD, $T_{{pk}}={T_pk:g}\,T_c$")
        axs[0].semilogx(dq, Rd / dq**(1 / 3), "--", color=c,
                        label=rf"diffusion, $T_{{pk}}={T_pk:g}\,T_c$")
        x = 1.0 / Rd                                  # l_c / R_max(diffusion), R in l_c
        o = np.argsort(x)
        axs[1].semilogx(x[o], (Rf / Rd)[o], "o-", ms=3, color=c,
                        label=rf"$T_{{pk}}={T_pk:g}\,T_c$")

    if a.shade is not None:
        axs[0].axvspan(1e-30, a.shade, color="0.9", zorder=0)
        axs[0].set_xlim(dq.min() / 2, dq.max() * 2)
    cb = r_bound_coeff(a.tbg)
    axs[0].axhline(cb, color="k", ls=":", lw=1, label=rf"energy bound ${cb:.3f}$")
    axs[0].set_ylim(0, 1.1 * cb)
    axs[0].set_xlabel(r"$\Delta Q_0 = \Delta E/(C_{Vc}T_c\,\ell_c^3)$")
    axs[0].set_ylabel(r"$R_{\max}/\Delta Q_0^{1/3}$  $[\ell_c]$")
    axs[0].set_title(rf"$T_{{bg}}={a.tbg:g}\,T_c$")
    axs[0].legend(fontsize=7, loc="lower left")

    axs[1].axhline(1.0, color="gray", lw=0.8)
    axs[1].axvline(2.0, color="gray", ls=":", lw=1)    # observed common onset (1%)
    axs[1].set_xlabel(r"$\ell_c / R_{\max}^{\rm diff}$")
    axs[1].set_ylabel(r"$R_{\max}^{\rm FLD} / R_{\max}^{\rm diff}$")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figpath(a.out), dpi=130)
    print(f"saved {a.out}")
