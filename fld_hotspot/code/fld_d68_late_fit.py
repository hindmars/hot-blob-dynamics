"""
Three-parameter model of the temperature profile after maximum radius
(t_max <= t <= t_life), 6.8 um slab, walls a = 1, T_pk = 10 T_c, FLD.

Model: a spreading Gaussian in phi = (T^2 - T_bg^2)/2 (the normal-state energy
q_N = T^2/2 above background, which drives the heat flux for every EOS):

    T(r,t)^2 = T_bg^2 + 2 Phi / (pi w^2)^(n/2) * exp(-r^2/w^2),
    w(t)^2   = 4 D (t - t_0),

n = 3 (sphere), 2 (column). Parameters: Phi ("energy" in units of C_Vc T_c l_c^n,
per unit thickness for the column), D (diffusivity, units D_c), t_0 (virtual
time origin). Consequences:
    normal radius  R_out^2 = w^2 ln(w_l^n / w^n) ,  w_l^n = Phi / (pi^(n/2) phi_c),
                   phi_c = (1 - T_bg^2)/2,
    t_life = t_0 + w_l^2/(4D),   and R_out is largest at w^2 = w_l^2/e.

Fitted by least squares in T over all profiles from t_max to t_life (fld_d68_profile_late.npz,
written by fld_d68_profile_runs.py --late), r < 3 R_max, using only points with
simulated T <= T_BAND = 1.2 T_c: the hot core is ignored, since the model is meant
as a background near T_c (e.g. for order-parameter simulations).

Diagnostics near T_c, over the first 90% of the collapse (t_max to
t_max + 0.9 (t_life - t_max)):
  dT_band   max |T_model - T| for T <= T_BAND
  dR        max |R_out,model - R_out| / R_max
  g         gradient |dT/dr| at T = T_c (model / simulation, range over snapshots
            from 20% to 90% of the collapse)
  Q         quench rate -dT/dt at T = T_c, = g |dR_out/dt| (model / simulation, same snapshots)

Writes
  fld_d68_late_fit.txt    parameters (physical units), D/D_T, fit errors, errors in R_out(t), t_life
  fld_d68_late_fit_T.png  profiles: simulation against model, selected cases
  fld_d68_late_fit_R.png  R_out(t) after t_max: simulation against model

Usage:
    python fld_d68_late_fit.py
"""
import numpy as np
from paths import datapath, figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from fld_d68_lowE import L_C, EU, D as D_SLAB
from fld_d68_sf_profiles import NS
from fld_d68_collapse import d_t

T_BAND = 1.2
ES = [0.1, 1.0, 10.0]
TBGS = [0.7, 0.8, 0.9]
EOSS = ["normal", "gl_sc"]
GEOMS = ["sphere", "column"]
NDIM = {"sphere": 3, "column": 2}
D_T = d_t(1) * NS / L_C**2          # diffusivity at T_c with walls (a = 1), units of D_c
LABEL = {"normal": "Fermi liquid", "gl_sc": "GL strong coupling"}


def T_model(p, r, t, n, tb):
    Phi, D, t0 = p
    w2 = 4.0 * D * np.maximum(t - t0, 1e-30)
    phi = Phi / (np.pi * w2)**(n / 2) * np.exp(-r**2 / w2)
    return np.sqrt(tb**2 + 2.0 * phi)


def R_model(p, t, n, tb):
    Phi, D, t0 = p
    w2 = 4.0 * D * np.maximum(t - t0, 1e-30)
    wl2 = (Phi / (np.pi**(n / 2) * (1 - tb**2) / 2))**(2 / n)
    return np.sqrt(np.maximum((n / 2) * w2 * np.log(wl2 / w2), 0.0))


def Rdot_model(p, t, n, tb, h=1e-4):
    dt = h * max(abs(t), 1e-6)
    return (R_model(p, t + dt, n, tb) - R_model(p, t - dt, n, tb)) / (2 * dt)


def crossing_gradient(r, T):
    """|dT/dr| where T falls through 1 (outermost crossing)."""
    i = np.nonzero(T > 1.0)[0]
    if len(i) == 0 or i[-1] + 1 >= len(r):
        return np.nan
    i = i[-1]
    return (T[i] - T[i + 1]) / (r[i + 1] - r[i])


def fit_case(d, g, E, tb, e):
    key = f"{g}_{E:g}_{tb:g}_{e}"
    get = lambda k: d[f"{key}__{k}"]
    n = NDIM[g]
    r, Tp, ts = get("r"), get("T_prof"), get("t_prof")
    tm, tl, Rm = float(get("t_max")), float(get("t_life")), float(get("R_max"))
    m = r < 3.0 * Rm
    r, Tp = r[m], Tp[:, m]
    band = Tp <= T_BAND
    # start: point source with t_life, R_max as observed
    wl2 = 2 * np.e * Rm**2 / n
    D0 = wl2 * (1 - 1 / np.e) / (4 * (tl - tm))
    t00 = tl - wl2 / (4 * D0)
    Phi0 = np.pi**(n / 2) * (1 - tb**2) / 2 * wl2**(n / 2)
    f = least_squares(lambda x: (T_model([np.exp(x[0]), np.exp(x[1]), x[2]], r[None, :], ts[:, None], n, tb) - Tp)[band],
                      [np.log(Phi0), np.log(D0), t00],
                      bounds=([-np.inf, -np.inf, -np.inf], [np.inf, np.inf, tm * 0.999]))
    p = [np.exp(f.x[0]), np.exp(f.x[1]), f.x[2]]
    Tm = T_model(p, r[None, :], ts[:, None], n, tb)
    dT = Tm - Tp
    tt, R = get("t"), get("R")
    k = (tt >= tm) & (tt <= tl)
    Rmod = R_model(p, tt[k], n, tb)
    # near-T_c diagnostics, first 90% of the collapse
    t90 = tm + 0.9 * (tl - tm)
    k90 = (tt >= tm) & (tt <= t90)
    dR90 = np.abs(R_model(p, tt[k90], n, tb) - R[k90]).max() / Rm
    Rdot = np.gradient(R, tt)
    gs, Qs = [], []
    for j, tj in enumerate(ts):
        if tj > t90 or tj < tm + 0.2 * (tl - tm):      # R_out stationary at t_max: skip early times
            continue
        gr = [crossing_gradient(r, Tp[j]), crossing_gradient(r, Tm[j])]
        Rd = [abs(np.interp(tj, tt, Rdot)), abs(Rdot_model(p, tj, n, tb))]
        gs.append(gr[1] / gr[0])
        Qs.append(gr[1] * Rd[1] / (gr[0] * Rd[0]) if Rd[0] > 0 else np.nan)
    wl2 = (p[0] / (np.pi**(n / 2) * (1 - tb**2) / 2))**(2 / n)
    tl_mod = p[2] + wl2 / (4 * p[1])
    return dict(p=p, n=n, maxdT=np.abs(dT).max(), rmsdT=np.sqrt((dT**2).mean()),
                dTband=np.abs(dT[band]).max(), dR90=dR90, g=np.array(gs), Q=np.array(Qs),
                dR=np.abs(Rmod - R[k]).max() / Rm, tl_mod=tl_mod, tm=tm, tl=tl, Rm=Rm,
                r=r, Tp=Tp, ts=ts, tt=tt[k], R=R[k], Rmod=Rmod)


def main():
    d = np.load(datapath("fld_d68_profile_late.npz"))
    fits = {(g, E, tb, e): fit_case(d, g, E, tb, e)
            for g in GEOMS for E in ES for tb in TBGS for e in EOSS}
    with open(datapath("fld_d68_late_fit.txt"), "w") as fo:
        fo.write("# T^2 = T_bg^2 + 2 Phi/(pi w^2)^(n/2) exp(-r^2/w^2), w^2 = 4 D (t - t_0), t_max <= t <= t_life\n"
                 f"# D_T = {D_T:.3f} D_c = {d_t(1):.4f} um^2/ns (diffusivity at T_c, walls a = 1)\n"
                 "# Phi in C_Vc T_c l_c^3 (sphere) or C_Vc T_c l_c^2 d (column); Phi_E = Delta Q_0 or Delta Q_2\n"
                 f"# fit to points with T <= {T_BAND:g} T_c; near-T_c diagnostics over first 90% of collapse:\n"
                 "#   dT_band = max |dT| for T <= T_BAND, dR = max|dR_out|/R_max, g = |dT/dr| at T_c and\n"
                 "#   Q = -dT/dt at T_c: ranges of model/simulation\n"
                 "# geom  dE[keV] T_bg eos  Phi/Phi_E  D/D_T  t_0/t_max  dT_band  dR     g_mod/g_sim   "
                 "Q_mod/Q_sim  t_life_mod/t_life  max|dT|(all)\n")
        for (g, E, tb, e), f in fits.items():
            Phi, D, t0 = f["p"]
            PhiE = E / EU[g]
            fo.write(f"{g:6s} {E:6g} {tb:4g} {e:6s} {Phi / PhiE:7.3f}  {D / D_T:6.3f}  {t0 / f['tm']:6.3f}   "
                     f"{f['dTband']:6.4f}  {f['dR90']:5.3f}  {np.nanmin(f['g']):5.2f}-{np.nanmax(f['g']):5.2f}   "
                     f"{np.nanmin(f['Q']):5.2f}-{np.nanmax(f['Q']):5.2f}   {f['tl_mod'] / f['tl']:6.3f}   "
                     f"{f['maxdT']:6.3f}\n")
    print(open(datapath("fld_d68_late_fit.txt")).read())
    return fits




def plots(fits):
    # R_out(t), all cases: rows geometry, columns energy
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    col = {0.7: "C0", 0.8: "C2", 0.9: "C1"}
    for i, g in enumerate(GEOMS):
        for j, E in enumerate(ES):
            ax = axs[i, j]
            for tb in TBGS:
                for e, ls in (("normal", "-"), ("gl_sc", "--")):
                    f = fits[(g, E, tb, e)]
                    ax.plot(f["tt"] * NS, f["R"] * L_C, ls, color=col[tb], lw=2.0, alpha=0.45)
                    ax.plot(f["tt"] * NS, f["Rmod"] * L_C, ls, color=col[tb], lw=1.0,
                            label=rf"{LABEL[e]}, $T_{{bg}}={tb:g}$")
            ax.set_title(rf"{g}, $\Delta E = {E:g}$ keV", fontsize=10)
            ax.set_xlabel(r"$t$  [ns]")
            ax.set_ylabel(r"$R_{\rm n}$  [$\mu$m]")
            ax.set_ylim(0, None)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(r"Normal radius after $t_{\max}$: simulation (thick, faint) and Gaussian model (thin)")
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_late_fit_R.png"), dpi=130)
    plt.close(fig)

    # profiles: 1 keV, T_bg = 0.7 and 0.9, both EOS, both geometries
    fig, axs = plt.subplots(2, 4, figsize=(18, 8))
    cmap = plt.get_cmap("viridis")
    for i, g in enumerate(GEOMS):
        for j, (tb, e) in enumerate([(0.7, "normal"), (0.7, "gl_sc"), (0.9, "normal"), (0.9, "gl_sc")]):
            ax = axs[i, j]
            f = fits[(g, 1.0, tb, e)]
            for k in range(0, len(f["ts"]), 4):
                c = cmap(k / len(f["ts"]))
                ax.plot(f["r"] * L_C, f["Tp"][k], color=c, lw=2.2, alpha=0.45)
                ax.plot(f["r"] * L_C, T_model(f["p"], f["r"], f["ts"][k], f["n"], tb), color=c, lw=1.0,
                        label=rf"$t = {f['ts'][k] * NS:.3g}$ ns")
            ax.axhline(1.0, color="gray", lw=0.7)
            ax.set_title(rf"{g}, 1 keV, {LABEL[e]}, $T_{{bg}}={tb:g}$", fontsize=9)
            ax.set_xlabel(r"$r$  [$\mu$m]")
            ax.set_ylabel(r"$T/T_c$")
            ax.legend(fontsize=7)
    fig.suptitle(r"Profiles from $t_{\max}$ to $t_{\rm life}$: simulation (thick, faint) and model (thin)")
    fig.tight_layout()
    fig.savefig(figpath("fld_d68_late_fit_T.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    plots(main())
