"""
Approximate formula for the maximum normal radius against deposited energy,
6.8 um slab, FLD:

    R_max ~ kappa * R_E,
    R_E   = radius of the region the deposit could heat from T_bg to T_c:
            sphere  Delta E = (4 pi/3) R_E^3      C_Vc T_c Delta q
            column  Delta E =  pi      R_E^2  d   C_Vc T_c Delta q
    Delta q = q(T_c) - q(T_bg)  (energy per C_Vc T_c per volume; includes the
              condensation energy for a superfluid background)

so  R_max ~ A_3 (Delta E / 1 keV)^(1/3)  (sphere),  A_2 (Delta E / 1 keV)^(1/2)  (column).

Reads the scan tables, writes fld_d68_rmax_formula.txt with Delta q, kappa at
10 keV, the range of kappa over 100 eV - 10 keV and 10 eV - 10 keV, and the
prefactors A (for kappa at 10 keV), for walls a = 1, 2 and T_pk = 10 (30 for
normal and gl_sc, a = 1).

Usage:
    python fld_d68_rmax_formula.py
"""
import os
import numpy as np
from paths import datapath
import superfluid_eos as seos
from fld_d68_lowE import EU, L_C

TBGS = [0.7, 0.8, 0.9]
EOSS = ["normal", "gl_sc", "bcs"]
WALLS = {1: "1.048", 2: "2.096"}
# R_E in um for Delta E = 1 keV, Delta q = 1
RE1 = {"sphere": L_C * (3.0 / (4.0 * np.pi * EU["sphere"]))**(1 / 3),
       "column": L_C * (1.0 / (np.pi * EU["column"]))**0.5}
POW = {"sphere": 1 / 3, "column": 1 / 2}


def fname(geom, tp, tb, a, eos):
    w = f"_wall{WALLS[a]}" + ("" if eos == "normal" else f"_{eos}")
    if geom == "column":
        return f"fld_slab_scan_Tp{tp:g}_Tb{tb:g}{w}_dq0.00299201-2.99201.txt"
    return f"fld_rmax_scan_Tp{tp:g}_Tb{tb:g}{w}_dq0.00313493-3.13493_compare.txt"


def kappa(geom, tp, tb, a, eos):
    d = np.loadtxt(datapath(fname(geom, tp, tb, a, eos)))
    E = d[:, 0] * EU[geom]                      # keV
    dq = 0.5 - seos.q_of_t(tb, eos)
    RE = RE1[geom] * (E / dq)**POW[geom]        # um
    return E, d[:, 3] * L_C / RE, dq


def main():
    with open(datapath("fld_d68_rmax_formula.txt"), "w") as fo:
        fo.write(f"# R_max ~ kappa R_E, R_E = {RE1['sphere']:.3f} um (dE[keV]/dq)^(1/3) sphere, "
                 f"{RE1['column']:.3f} um (dE[keV]/dq)^(1/2) column\n"
                 "# A = kappa(10 keV) * R_E(1 keV) [um]: R_max ~ A (dE/keV)^(1/n)\n"
                 "# geom   a T_pk T_bg eos     dq     k10keV  k(0.1-10keV)  k(0.01-10keV)  A[um]\n")
        for g in ("sphere", "column"):
            for a in WALLS:
                for tp in (10.0, 30.0):
                    for eos in EOSS:
                        for tb in TBGS:
                            if not os.path.exists(datapath(fname(g, tp, tb, a, eos))):
                                continue
                            E, k, dq = kappa(g, tp, tb, a, eos)
                            m = E >= 0.1 * 0.999
                            A = k[-1] * RE1[g] / dq**POW[g]
                            fo.write(f"{g:6s} {a} {tp:4g} {tb:4g} {eos:6s} {dq:6.3f}  {k[-1]:.3f}   "
                                     f"{k[m].min():.3f}-{k[m].max():.3f}   {k.min():.3f}-{k.max():.3f}   "
                                     f"{A:.3f}\n")
    print(open(datapath("fld_d68_rmax_formula.txt")).read())


if __name__ == "__main__":
    main()
