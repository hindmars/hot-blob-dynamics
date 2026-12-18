"""
Exact GL critical B bubble in metastable A, p = 5.5 bar, GL strong coupling
(he3_tools defaults: RWS19 + WS15 T dependence), optional magnetic field H [tesla]
along z (g_H H^2 and g_z H terms in the bulk free energy). Newton-Krylov solution of
the radial field equations (he3_tools.he3_wall.field_eqn, dim = 3) on N = 1600 points
over [0, 2 R_thin]. No thin-wall approximation, no sigma_AB prefactor assumption.

The bulk A and B order parameters are the in-field minima (he3_magnetic.find_mag_phase).
The first temperature starts from a tanh profile at 0.75 R_thin; each later one by
continuation from the previous solution, its B-to-A profile radially rescaled by the
ratio of thin-wall radii (needed near T_c in field, where a cold start stalls).

For each t it records
    R_mid : radius where the order parameter is halfway from B to A,
            |A(r) - A_A| = |A_B - A_A|/2 (Frobenius norm),
    R_E   : energy radius, from E_c = (2 pi/3) (f_A - f_B) R_E^3 (thin-wall relation),
    R_thin: thin-wall R_c with sigma_AB = 0.95 |f_B| xi_GL(T) (he3_magnetic.critical_radius),
    sigma_eff = (f_A - f_B) R_E / 2  in units |f_B| xi_GL(T),
    sigma_Thuneberg (1991, zero-field formula, he3_wall.thuneberg_formula_calc), for comparison,
    residual and convergence flag.

At H = 0.03 T the A-B equilibrium is at t_AB = 0.9965 (he3_magnetic.tAB_mag); R_c
diverges there, and the bubble tends to the thin-wall one.

Writes fld_d68_rcrit_gl_bubble.txt (H = 0) or fld_d68_rcrit_gl_bubble_H<H>.txt.
Needs pandas: run with the spyder-forge python. ~10-20 min per field.

Usage:
    python fld_d68_rcrit_gl_bubble.py [H_tesla]
"""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/hindmars/physics/He3/code/he3_tools")
import numpy as np
from paths import datapath
import scipy.optimize as so
import he3_tools as h
import he3_tools.he3_wall as hw
import he3_tools.he3_magnetic as hm

P = 5.5
N = 1600
TS = [0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.985, 0.99, 0.9925, 0.995]


def norm(A):
    return np.sqrt(np.real(h.tr(A @ h.hconj(A))))


def bubble(t, H, prev):
    x0 = h.xi(0, P)
    Rthin = hm.critical_radius(t, P, H, dim=3) / x0
    AA, AB = hm.find_mag_phase("A", t, P, H), hm.find_mag_phase("B", t, P, H)
    fA, fB = hm.f_phase_mag_norm("A", t, P, H), hm.f_phase_mag_norm("B", t, P, H)
    pot = hw.quartic_potential(t, P, H)
    gr = hw.grid_1d(N, 2 * Rthin, dim=3, bcs=[hw.bc_neu, hw.bc_neu])
    if prev is None:
        A0 = hw.initial_condition_bubble(pot, gr, inside_phase=AB, outside_phase=AA, xscale=0.75)
    else:
        xp, sp, Rp = prev
        s0 = np.interp(gr.x * Rp / Rthin, xp, sp, right=0.0)
        A0 = AA + np.multiply.outer(s0, AB - AA)
    try:
        A = so.newton_krylov(lambda a: hw.field_eqn(a, pot, gr), A0, maxiter=600,
                             method="lgmres", f_tol=1e-6)
    except so.NoConvergence as e:
        A = e.args[0]
    res = np.abs(hw.field_eqn(A, pot, gr)).max()
    s = norm(A - AA) / norm(AB - AA)
    ok = res < 2e-5 and s[0] > 0.95 and s[-1] < 1e-3
    i = np.where(s < 0.5)[0][0]
    Rmid = np.interp(0.5, s[i:i - 2:-1], gr.x[i:i - 2:-1])
    eden = hw.energy_density(A, pot, gr)[0]
    E = 4 * np.pi * np.trapz((eden - fA) * gr.x**2, gr.x)        # units f xi0^3
    RE = (3 * E / (2 * np.pi * (fA - fB)))**(1 / 3)              # xi0
    sig = (fA - fB) * RE / 2 / (abs(fB) * h.xi(t, P) / x0)
    thu = hw.thuneberg_formula_calc(t, P) / (abs(fB) * h.xi(t, P))
    row = (Rmid * x0 / 1e3, RE * x0 / 1e3, Rthin * x0 / 1e3, sig, thu, res, ok)
    return row, (gr.x, s, Rthin)


def main(H=0.0):
    rows, prev = [], None
    for t in TS:
        t0 = time.time()
        r, prev = bubble(t, H, prev)
        rows.append((t,) + r)
        print(f"t={t:6.4f} R_mid={r[0]:.3f} R_E={r[1]:.3f} R_thin={r[2]:.3f} um  sigma_eff={r[3]:.3f} "
              f"Thuneberg={r[4]:.3f} res={r[5]:.1e} ok={r[6]} ({time.time() - t0:.0f} s)", flush=True)
    out = "fld_d68_rcrit_gl_bubble" + (f"_H{H:g}" if H else "") + ".txt"
    with open(datapath(out), "w") as fo:
        fo.write(f"# exact GL critical B bubble in A, p = {P} bar, H = {H:g} T, GL strong coupling (he3_tools)\n"
                 "# t  R_mid[um]  R_E[um]  R_c_thin(sigma=0.95)[um]  sigma_eff  sigma_Thuneberg  residual  ok\n")
        for r in rows:
            fo.write(f"{r[0]:6.4f} {r[1]:8.4f} {r[2]:8.4f} {r[3]:8.4f} {r[4]:6.3f} {r[5]:6.3f} "
                     f"{r[6]:.1e} {int(r[7])}\n")
    print("wrote", out)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.0)
