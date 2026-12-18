"""
Thin-wall critical radius of a B-phase bubble in metastable A phase,
he3_tools.critical_radius (he3_magnetic.py: R_c = (dim-1) sigma_AB / (f_A - f_B),
sigma_AB = sigma |f_B| xi(t,p)/xi(0,p), default sigma = 0.95, H = 0), at
p = 5.5 bar on a grid of t = T/T_c. Writes fld_d68_rcrit.txt (t, R_c [um] for
dim = 3 and dim = 2).

Needs pandas (he3_tools): run with /opt/miniconda3/envs/spyder-forge/bin/python
    python fld_d68_rcrit_table.py
"""
import sys
import numpy as np
from paths import datapath
sys.path.insert(0, "/Users/hindmars/physics/He3/code/he3_tools")
import he3_tools as h3t

P_BAR = 5.5
tt = np.unique(np.round(np.concatenate([np.linspace(0.68, 0.99, 63), [0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995]]), 6))
R3 = np.array([h3t.critical_radius(t, P_BAR, dim=3) for t in tt]) * 1e-3   # nm -> um
R2 = np.array([h3t.critical_radius(t, P_BAR, dim=2) for t in tt]) * 1e-3
np.savetxt(datapath("fld_d68_rcrit.txt"), np.column_stack([tt, R3, R2]), fmt="%.6g",
           header=f"p = {P_BAR} bar, H = 0, sigma = {h3t.DEFAULT_SIGMA}; he3_tools.critical_radius\n"
                  "t  R_c(dim=3)[um]  R_c(dim=2)[um]")
print("saved fld_d68_rcrit.txt")
