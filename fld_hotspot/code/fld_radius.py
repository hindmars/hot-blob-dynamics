"""
Radius of the region with T > T_threshold (default T_c) as a function of
time, from the .npz files written by fld_hotspot.py.

Two measures are computed:
    R_out(t)  outermost radius at which T crosses T_threshold
              (linear interpolation between cells)
    R_vol(t)  radius of a sphere with the same volume as the region
              T > T_threshold, (3 V / 4 pi)^(1/3)
They coincide while the hot region is a simple ball; R_vol < R_out if the
region is a shell or has gaps.

Usage:
    python fld_radius.py file1.npz [file2.npz ...] [--tthr 1.0] [--out name.png]
"""
import argparse
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def cell_faces(r):
    """Reconstruct cell faces from cell centres (r[0] = dr0/2).

    The .npz files store only cell centres. Each centre is midway between
    its two faces, so starting from rf[0] = 0 each face follows from the
    previous one: rf[i+1] = 2 r[i] - rf[i]. Works for the non-uniform grid.
    """
    rf = np.empty(len(r) + 1)
    rf[0] = 0.0
    for i, rc in enumerate(r):
        rf[i + 1] = 2.0 * rc - rf[i]
    return rf


def hot_radius(r, T, T_thr=1.0, dim=3):
    """Return R_out(t), R_vol(t) for the region T > T_thr.

    r : (nr,) cell centres;  T : (nt, nr) temperatures (same units as T_thr).
    dim = 2 for a cylindrical column (R_vol is then the equal-area radius).
    """
    T = np.atleast_2d(T)
    rf = cell_faces(r)
    vol = (rf[1:]**dim - rf[:-1]**dim) / dim      # shell volume / 4 pi (2D: area / 2 pi)
    R_out = np.zeros(T.shape[0])
    for k, Tk in enumerate(T):
        hot = np.nonzero(Tk > T_thr)[0]           # indices of hot cells
        if hot.size == 0:                         # no normal region: R_out = 0
            continue
        i = hot[-1]                               # outermost hot cell
        if i == len(r) - 1:                       # hot out to the boundary
            R_out[k] = r[-1]
            continue
        # linear interpolation between r[i] (T > thr) and r[i+1] (T <= thr)
        R_out[k] = r[i] + (Tk[i] - T_thr) / (Tk[i] - Tk[i + 1]) * (r[i + 1] - r[i])
    # volume of hot cells (vol is volume / 4 pi), then V = (4 pi/3) R_vol^3
    R_vol = (dim * ((T > T_thr) * vol).sum(axis=1))**(1.0 / dim)
    return R_out, R_vol


def plot_hot_radius(files, T_thr=1.0, out="fld_hot_radius.png"):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for j, fn in enumerate(files):
        d = np.load(datapath(fn))
        r, t, T = d["r"], d["t"], d["T"]
        R_out, R_vol = hot_radius(r, T, T_thr)
        c = f"C{j}"
        lab = (rf"$\ell_c/r_0={float(d['eps']):g}$, "
               rf"$T_{{pk}}={float(d['T_peak']):g}$, $T_{{bg}}={float(d['T_bg']):g}$")
        m = t > 0                                 # t = 0 cannot go on a log axis
        ax.plot(t[m], R_out[m], color=c, label=lab)
        ax.plot(t[m], R_vol[m], color=c, ls="--", lw=1)
        # report when the normal region disappears (first output time after
        # the last one with R_out > 0), if it does so before the run ends
        alive = R_out > 0
        if alive.any() and not alive[-1]:
            t_die = t[np.nonzero(alive)[0][-1] + 1]
            print(f"{fn}: region T > {T_thr:g} T_c disappears by t = {t_die:.4g} r0/v_F "
                  f"(max R_out = {R_out.max():.3g} r0 at t = {t[np.argmax(R_out)]:.4g})")
        else:
            print(f"{fn}: region T > {T_thr:g} T_c still present at t = {t[-1]:.4g}; "
                  f"R_out = {R_out[-1]:.3g} r0")
    ax.set_xscale("log")
    ax.set_xlabel(r"$t\,v_F/r_0$")
    ax.set_ylabel(r"radius of region $T>%g\,T_c$  $[r_0]$" % T_thr)
    # dummy lines, so the legend explains solid vs dashed
    ax.plot([], [], color="k", label=r"$R_{\rm n}$ (outer edge)")
    ax.plot([], [], color="k", ls="--", lw=1, label=r"$R_{\rm vol}$ (equal-volume)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figpath(out), dpi=130)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tthr", type=float, default=1.0, help="threshold T / T_c")
    ap.add_argument("--out", default="fld_hot_radius.png")
    a = ap.parse_args()
    plot_hot_radius(a.files, a.tthr, a.out)
