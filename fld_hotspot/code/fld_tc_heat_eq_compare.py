"""
Ordinary heat equation (constant heat capacity C, constant diffusivity D_h, point
source in n dimensions) matched to the simulated R_max and collapse time
t_coll = t_life - t_max, compared with the Gaussian model of fld_tc_background.tex
(parameters read from its tables tab:fl and tab:sf).

  D_h = (e-1) R_max^2 / (2 n t_coll)
  heat content Q_h = C (T_c - T_bg) (2 pi e / n)^(n/2) R_max^n   (depends on R_max only)

Q_h is printed with C = C_Vc, in units of the deposited energy
E_dep = Delta E / (C_Vc T_c) [/ d for the column]. C_eff = C_Vc E_dep/Q_h is the constant
heat capacity that makes the heat equation carry the deposited energy; Cbar is the mean
heat capacity from T_bg to T_c of the equation of state, [q(T_c) - q(T_bg)]/(T_c - T_bg).

Q_h is also printed in keV (C = C_Vc; times d for the column).

Usage:
    python fld_tc_heat_eq_compare.py
"""
import numpy as np
from paths import texpath
import superfluid_eos as se

E_ = np.e
CVT = 11.7      # C_Vc T_c [eV/um^3], 5.5 bar
D_SLAB = 6.8    # um
D_T = 0.0558    # um^2/ns


def rows(tab):
    txt = open(texpath("fld_tc_background.tex")).read()
    blk = txt[:txt.index(r"\label{%s}" % tab)].rsplit(r"\midrule", 1)[1].split(r"\bottomrule")[0]
    for line in blk.strip().splitlines():
        f = [x.strip() for x in line.rstrip("\\").split("&")]
        yield (f[0],) + tuple(map(float, f[1:9]))


def main():
    print("bg  geom   dE   Tbg | D_h    D      D_h/D  D_h/D_T | Phi/Edep Qh/Edep  C_eff  Cbar  [C_Vc] | Q_h [keV]")
    for lab, tab, eos in (("FL", "tab:fl", "normal"), ("SF", "tab:sf", "gl_sc")):
        for g, E, tb, tm, tl, Rm, Phi, D, t0 in rows(tab):
            n = 3 if g == "sphere" else 2
            tc = tl - tm
            Dh = (E_ - 1) * Rm**2 / (2 * n * tc)
            Edep = E * 1e3 / CVT / (1 if n == 3 else D_SLAB)
            Qh = (1 - tb) * (2 * np.pi * E_ / n)**(n / 2) * Rm**n
            Cbar = float(se.q_of_t(1.0, eos) - se.q_of_t(tb, eos)) / (1 - tb)
            print(f"{lab}  {g:6s} {E:4g} {tb:4.1f} | {Dh:.4f} {D:.4f} {Dh / D:5.2f} {Dh / D_T:6.2f}  | "
                  f"{Phi / Edep:6.2f} {Qh / Edep:7.2f} {Edep / Qh:7.2f} {Cbar:5.2f}  | {Qh / Edep * E:.3g}")

if __name__ == "__main__":
    main()
