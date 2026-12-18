"""
Thermal averages of the Bogoliubov group velocity v_g = v_F |xi|/E,
E = sqrt(xi^2 + Delta^2), for the weak-coupling BCS gap Delta(T) (and the
GL strong-coupling gap of superfluid_eos for comparison near T_c).

Averages (units k_B = T_c = 1, x = xi):
  <v>_C   = int E^2 (-df/dE) (x/E) / int E^2 (-df/dE)    heat-capacity weighted
  <v>_E   = int E f (x/E) / int E f                        energy weighted
  r_fs    = int x f(E) / int x f(x)      free-streaming energy flux, SF / normal, same T
  r_kappa = int E^2 (-df/dE)(x/E) / int x^2 (-df/dx)  kappa_s/kappa_N at fixed mean free path
Writes fld_vgroup.txt.
"""
import numpy as np
from paths import datapath
from scipy.integrate import quad
from scipy.optimize import brentq

WD = 50.0  # cutoff for gap equation (in T_c), result insensitive


def gap_bcs(t):
    if t >= 1: return 0.0
    def g(D):
        f = lambda x: np.tanh(np.hypot(x, D) / (2 * t)) / np.hypot(x, D) - np.tanh(x / 2) / x
        return quad(f, 0, WD, limit=400)[0]
    return brentq(g, 1e-6, 2.0)


def avgs(t, D):
    E = lambda x: np.hypot(x, D)
    f = lambda e: 1 / (np.exp(e / t) + 1)
    mfp = lambda e: np.exp(e / t) / t / (np.exp(e / t) + 1) ** 2
    I = lambda h: quad(h, 0, 60 * t, limit=400)[0]
    C = I(lambda x: E(x) ** 2 * mfp(E(x)))
    vC = I(lambda x: E(x) * x * mfp(E(x))) / C
    vE = I(lambda x: x * f(E(x))) / I(lambda x: E(x) * f(E(x)))
    rfs = I(lambda x: x * f(E(x))) / I(lambda x: x * f(x))
    rk = I(lambda x: E(x) * x * mfp(E(x))) / I(lambda x: x * x * mfp(x))
    return vC, vE, rfs, rk


with open(datapath("fld_vgroup.txt"), "w") as fo:
    fo.write("# BCS weak-coupling gap. v in units of v_F.\n# t   Delta/kTc  Delta/T  <v>_C  <v>_E  r_fs  r_kappa\n")
    for t in [0.99, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7]:
        D = gap_bcs(t)
        v = avgs(t, D)
        line = f"{t:4.2f} {D:7.3f} {D / t:7.3f} " + " ".join(f"{x:6.3f}" for x in v)
        print(line); fo.write(line + "\n")
