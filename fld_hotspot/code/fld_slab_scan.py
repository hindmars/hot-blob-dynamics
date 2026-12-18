"""
Hot spots in a slab: cylindrical (2D) version of fld_rmax_scan.py.

Geometry: a slab of thickness d with no heat flow through its top and bottom
faces. The hot spot is a column through the whole thickness, so q = q(r, t)
with r the in-plane (cylindrical) radius, and the FLD equation is
    dq/dt = (1/r) d/dr ( lambda(R) v_F l_c r / (2 q) dq/dr ).
Energy per unit thickness is conserved, and the natural energy parameter is
    Delta Q_2 = Delta E / (C_Vc T_c l_c^2 d)
(Delta E = total excess energy in the column).

Units: lengths in l_c, times in l_c^2/D_c (D_c = 1, v_F = 3).

Initial profile: q(r,0) = q_bg + (q_pk - q_bg) exp(-r^2/r0^2), so
    Delta Q_2 = pi (q_pk - q_bg) r0^2 = (pi/2) (T_pk^2 - T_bg^2) r0^2.

Diffusion limit: no length scale, so R_max ~ Delta Q_2^{1/2} and all times
~ r0^2/D_c ~ Delta Q_2. Energy bound: pi R^2 (1/2)(1 - T_bg^2) <= Delta Q_2.

Besides R_max, t_max and t_life, each run records the collapse phase:
    Q_N(t)    excess energy (per unit thickness, over q_bg) inside R_out
    P(t)      energy flux through the circle R_out, 2 pi R F(R)
    alpha(t)  -d ln q / d ln r at R_out  (P = pi alpha in the diffusion limit)

Usage:
    python fld_slab_scan.py [--tpeak 10] [--tbg 0.7] [--nq 13] [--qmin 1e-6]
                            [--qmax 1e4] [--dr 0.025] [--wall A_D]
--wall A_D adds scattering off the slab faces, 1/l_eff = 1/l + 1/(a d), with
A_D = a d / l_c. This introduces a second length, so the results are no
longer functions of Delta Q_2 alone in units of l_c: they depend on d.
Writes fld_slab_scan_<tag>.txt (table) and fld_slab_scan_<tag>.npz (curves).
"""
import argparse
import numpy as np
from paths import datapath

import fld_hotspot as fh
from fld_radius import hot_radius

fh.DIM = 2
V_F = 3.0                     # v_F in units l_c D_c / l_c^2


def r0_from_dq(dq2, T_pk, T_bg):
    """Gaussian width r0 [l_c] for excess energy per thickness dq2."""
    return np.sqrt(dq2 / (0.5 * np.pi * (fh.t2(T_pk) - fh.t2(T_bg))))


def r_bound_coeff(T_bg):
    """R_max <= c Delta Q_2^{1/2} l_c, with c = [2/(pi (1 - T_bg^2))]^{1/2}."""
    return np.sqrt(2.0 / (np.pi * (1.0 - fh.t2(T_bg))))


def box_radius(T_pk, T_bg, warm_tol=None):
    """Outer radius (in r0) such that the excess spread over the disc
    raises q_bg by at most warm_tol: (q_pk - q_bg)/R^2 <= warm_tol.

    The default tolerance is 0.4% of the gap q_c - q_bg between background
    and T_c (1.0e-3 at T_bg = 0.7, 3.8e-4 at T_bg = 0.9), since it is the
    gap, not q itself, that sets the size of the normal region."""
    if warm_tol is None:
        warm_tol = 4e-3 * (0.5 - fh.q_of_t(T_bg))
    return max(150.0, np.sqrt(0.5 * (fh.t2(T_pk) - fh.t2(T_bg)) / warm_tol))


def uniform_extent(T_pk, T_bg):
    """Fine uniform grid out to 1.25 x the energy-bound radius (in r0)."""
    r_b = np.sqrt((fh.t2(T_pk) - fh.t2(T_bg)) / (1.0 - fh.t2(T_bg)))
    return max(20.0, 1.25 * r_b)


def lam_diffusion(R):
    return np.full_like(np.asarray(R, dtype=float), 1.0 / 3.0)


def edge_diagnostics(rc, q, R_out, eps, q_bg, lamf):
    """Q_N, P, alpha at the edge R_out (all in solver units r0, r0/v_F;
    Q_N is per 2 pi, P is the flux times R, per 2 pi... converted by caller).

    Q_N(t) = int_0^{R_out} (q - q_bg) r dr   (per 2 pi, r in r0)
    flux at faces: lambda(R) eps/(2 q_f) (-dq/dr), in v_F C_Vc T_c
    """
    rf = np.empty(len(rc) + 1)
    rf[0] = 0.0
    for i, c in enumerate(rc):
        rf[i + 1] = 2.0 * c - rf[i]
    nt = q.shape[0]
    QN, P, alpha = np.zeros(nt), np.zeros(nt), np.zeros(nt)
    rface = rf[1:-1]
    for k in range(nt):
        R = R_out[k]
        if R <= 0:
            continue
        qk = q[k]
        # energy inside R: full cells plus fraction of the cell containing R
        cum = np.concatenate([[0.0], np.cumsum((qk - q_bg) * 0.5 * (rf[1:]**2 - rf[:-1]**2))])
        j = np.searchsorted(rf, R) - 1
        QN[k] = cum[j] + (qk[j] - q_bg) * 0.5 * (R**2 - rf[j]**2)
        qn = fh.qn_of_q(qk)                       # quasiparticle energy drives the flux
        dq = np.diff(qn) / np.diff(rc)
        qf = np.sqrt(qn[1:] * qn[:-1])
        ell = fh.mfp(qf, eps)                     # includes walls if fh.WALL
        Rg = ell * np.abs(dq) / qf
        flux = -lamf(Rg) * ell * dq
        # flux and log-slope at R, interpolated between cell centres
        P[k] = R * np.interp(R, 0.5 * (rc[1:] + rc[:-1]), flux)
        slope = -np.diff(np.log(qn)) / np.diff(np.log(rc))
        alpha[k] = np.interp(R, np.sqrt(rc[1:] * rc[:-1]), slope)
    return QN, P, alpha


def run_one(dq2, T_pk, T_bg, nt=600, diffusion=False, dr=0.025):
    r_uni = uniform_extent(T_pk, T_bg)
    r0 = r0_from_dq(dq2, T_pk, T_bg)
    eps = 1.0 / r0
    fh.T_PEAK, fh.T_BG, fh.R_MAX = T_pk, T_bg, box_radius(T_pk, T_bg)
    fh.R_UNI, fh.N = r_uni, int(round(r_uni / dr))
    q_bg = fh.q_of_t(T_bg)
    # first guess: 0.3 Delta Q_2 in l_c^2/D_c (diffusive), in code units
    t_end = 0.3 * dq2 * V_F / r0
    lam_saved = fh.lam
    lamf = lam_diffusion if diffusion else lam_saved
    fh.lam = lamf
    try:
        for attempt in range(8):
            # log-spaced (early growth) + linear (collapse) output times
            t_out = np.unique(np.concatenate([[0.0], np.geomspace(1e-4 * t_end, t_end, nt),
                                              np.linspace(0, t_end, nt)[1:]]))
            rc, t, q, E = fh.solve(eps, t_out)
            T = fh.t_of_q(q)
            R_out, _ = hot_radius(rc, T, 1.0, dim=2)
            alive = np.nonzero(R_out > 0)[0]
            if alive[-1] < len(t) - 1:
                break
            t_end *= 4.0
        else:
            raise RuntimeError(f"DQ2={dq2:g}: normal region survives to t_end")
    finally:
        fh.lam = lam_saved
    # if the region dies in the first ~20% of the run, the collapse is
    # poorly resolved: rerun to ~1.3 t_life
    if t[alive[-1] + 1] < 0.2 * t_end:
        return run_one_fixed(dq2, T_pk, T_bg, 1.3 * t[alive[-1] + 1], nt, diffusion, dr)
    return finish(dq2, r0, eps, rc, t, q, E, R_out, alive, q_bg, lamf, diffusion)


def run_one_fixed(dq2, T_pk, T_bg, t_end, nt, diffusion, dr):
    """Rerun with a given end time (code units)."""
    r0 = r0_from_dq(dq2, T_pk, T_bg)
    eps = 1.0 / r0
    q_bg = fh.q_of_t(T_bg)
    lam_saved = fh.lam
    lamf = lam_diffusion if diffusion else lam_saved
    fh.lam = lamf
    try:
        t_out = np.unique(np.concatenate([[0.0], np.geomspace(1e-4 * t_end, t_end, nt),
                                          np.linspace(0, t_end, nt)[1:]]))
        rc, t, q, E = fh.solve(eps, t_out)
    finally:
        fh.lam = lam_saved
    R_out, _ = hot_radius(rc, fh.t_of_q(q), 1.0, dim=2)
    alive = np.nonzero(R_out > 0)[0]
    if alive[-1] == len(t) - 1:
        raise RuntimeError("rerun too short")
    return finish(dq2, r0, eps, rc, t, q, E, R_out, alive, q_bg, lamf, diffusion)


def finish(dq2, r0, eps, rc, t, q, E, R_out, alive, q_bg, lamf, diffusion):
    QN, P, alpha = edge_diagnostics(rc, q, R_out, eps, q_bg, lamf)
    k = np.argmax(R_out)
    # conversions: r [l_c] = r_code r0; t [l_c^2/D_c] = t_code r0/3;
    # Q_N [C_Vc T_c l_c^2] = 2 pi Q_N_code r0^2;
    # P [C_Vc T_c l_c D_c... per thickness, = d Q/dt]: 2 pi R flux v_F, i.e.
    #   2 pi R_code r0 * flux_code v_F = 2 pi P_code * 3 r0  (= pi alpha if diffusive)
    res = dict(dq2=dq2, r0=r0, eps=eps,
               R_max=R_out[k] * r0, t_max=t[k] * r0 / 3.0,
               t_life=t[alive[-1] + 1] * r0 / 3.0,
               t=t * r0 / 3.0, R_out=R_out * r0,
               QN=2 * np.pi * QN * r0**2, P=2 * np.pi * P * V_F * r0, alpha=alpha,
               dE_drift=abs(E[-1] - E[0]) / E[0])
    print(f"{'diff' if diffusion else 'FLD '} DQ2 = {dq2:9.4g}  r0 = {r0:.4g}  "
          f"R_max = {res['R_max']:.4g}  t_max = {res['t_max']:.4g}  "
          f"t_life = {res['t_life']:.4g}  drift = {res['dE_drift']:.1e}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tpeak", type=float, default=10.0)
    ap.add_argument("--tbg", type=float, default=0.7)
    ap.add_argument("--nq", type=int, default=11)
    ap.add_argument("--qmin", type=float, default=1e-6)
    ap.add_argument("--qmax", type=float, default=1e4)
    ap.add_argument("--dr", type=float, default=0.025)
    ap.add_argument("--wall", type=float, default=None,
                    help="wall-scattering length a*d in l_c (default: no walls)")
    ap.add_argument("--eos", default="normal", choices=fh.seos.EOS_NAMES,
                    help="equation of state below T_c (superfluid_eos.py)")
    a = ap.parse_args()
    fh.EOS = a.eos
    fh.PROGRESS = False
    fh.WALL = a.wall
    dqs = np.geomspace(a.qmin, a.qmax, a.nq)
    wtag = "" if a.wall is None else f"_wall{a.wall:.4g}"
    if a.eos != "normal":
        wtag += f"_{a.eos}"
    tag = f"Tp{a.tpeak:g}_Tb{a.tbg:g}{wtag}_dq{a.qmin:g}-{a.qmax:g}"
    fld = [run_one(dq, a.tpeak, a.tbg, dr=a.dr) for dq in dqs]
    dif = [run_one(dq, a.tpeak, a.tbg, diffusion=True, dr=a.dr) for dq in dqs]
    get = lambda res, key: np.array([r[key] for r in res])
    np.savetxt(datapath(f"fld_slab_scan_{tag}.txt"),
               np.column_stack([dqs, get(fld, "r0"), get(fld, "eps"),
                                get(fld, "R_max"), get(dif, "R_max"),
                                get(fld, "t_max"), get(dif, "t_max"),
                                get(fld, "t_life"), get(dif, "t_life")]),
               header="Delta_Q2  r0[l_c]  l_c/r0  R_max_FLD[l_c]  R_max_diff[l_c]  "
                      "t_max_FLD  t_max_diff  t_life_FLD  t_life_diff  "
                      "(slab, cylindrical; times in l_c^2/D_c)", fmt="%.6g")
    curves = {}
    for lab, res in (("fld", fld), ("dif", dif)):
        for j, r in enumerate(res):
            for key in ("t", "R_out", "QN", "P", "alpha"):
                curves[f"{lab}{j}_{key}"] = r[key]
    np.savez(datapath(f"fld_slab_scan_{tag}.npz"), dqs=dqs, T_pk=a.tpeak, T_bg=a.tbg, **curves)
    print(f"saved fld_slab_scan_{tag}.txt/.npz")
