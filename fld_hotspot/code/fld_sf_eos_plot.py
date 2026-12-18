"""Plot the superfluid equations of state of superfluid_eos.py:
energy density q(t) and heat capacity C/C_N(T_c), writes fld_sf_eos.png."""
import numpy as np
from paths import figpath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import superfluid_eos as se

t = np.linspace(0.3, 1.4, 1101)
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for e, st, lab in (("normal", "k-", "Fermi liquid"), ("gl_wc", "C0--", "GL weak coupling"),
                   ("gl_sc", "C1:", "GL strong coupling (5.5 bar)"), ("bcs", "C3-", "BCS weak coupling")):
    q = se.q_of_t(t, e)
    axs[0].plot(t, q, st, label=lab)
    lo, hi = t < 1, t >= 1
    for m in (lo, hi):
        axs[1].plot(t[m], np.gradient(q[m], t[m]), st, label=lab if m is lo else None)
axs[0].set_xlabel(r"$T/T_c$"); axs[0].set_ylabel(r"$q = u/(C_{Vc}T_c)$")
axs[0].axhline(0.5, color="gray", lw=0.7); axs[0].legend(fontsize=8)
axs[1].set_xlabel(r"$T/T_c$"); axs[1].set_ylabel(r"$C_V/C_{Vc}$")
axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(figpath("fld_sf_eos.png"), dpi=130)
print("saved fld_sf_eos.png")
