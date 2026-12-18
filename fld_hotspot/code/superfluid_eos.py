"""
Equilibrium energy density of superfluid 3He-B below T_c, for the FLD
hot-spot solver (see hot_blob_lagging_order_parameter.tex).

Dimensionless units as in fld_hotspot.py: t = T/T_c and
    q = u / (C_N(T_c) T_c),
with u the energy density, zero for the normal Fermi liquid at T = 0, so that
the normal phase has q_N(t) = t^2/2 and q = 1/2 at T_c. Below T_c the
equilibrium superfluid has q_s(t) < t^2/2: the difference is the condensation
energy eps(t), released on cooling (the gap follows T: equilibrium limit).

Models (EOS name):
    "normal"  q = t^2/2 at all t (Fermi liquid; previous behaviour)
    "gl_wc"   Ginzburg-Landau, weak coupling, b_B = 5/3
              q_s = t^2/2 - eps(t),  eps = r (1-t) [1 - (b_wc/2b)(1-t)],
              r = 20/(7 zeta(3) b);  jump Delta C/C_N = 1.426
    "gl_sc"   GL with Wiman-Sauls strong coupling b = 5/3 - 0.169 t (5.5 bar);
              jump 1.587
    "bcs"     weak-coupling BCS (isotropic B-phase gap), from the entropy
              s(t) = (6/pi^2) int_0^inf dxi sigma(f(E/t)),  E = sqrt(xi^2 + Delta^2),
              sigma(f) = -f ln f - (1-f) ln(1-f),  energies in k_B T_c,
              q_s(t) = t s(t) - 1/2 + int_t^1 s dt'   (continuous at T_c).
              jump 1.426, condensation energy q_s(0) = -0.236

All models use the normal conductivity (heat carried by quasiparticles with
the Fermi-liquid mean free path): the solver uses q_N(t) = t^2/2 in the flux.

Public functions (vectorised):
    q_of_t(t, eos)   energy density at temperature t
    t_of_q(q, eos)   inverse
The inverse below T_c is a cubic spline of t against q on a dense table
(smooth, so the implicit solver sees no kinks except the physical one at
T_c, where C_V jumps).

Run as a script to print checks against Table 1 of the lagging-gap note.
"""
import os
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import quad, cumulative_trapezoid
from scipy.optimize import brentq

ZETA3 = 1.2020569031595942
B_WC = 5.0 / 3.0
B_SC_55 = -0.169                  # Wiman-Sauls strong-coupling b_B at 5.5 bar
T_MIN = 0.2                       # table range t in [T_MIN, 1]
EOS_NAMES = ("normal", "gl_wc", "gl_sc", "bcs")
_HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------- GL ----------------
def eps_gl(t, b_sc):
    """GL condensation energy in units of C_N(T_c) T_c (eq. eps of the note)."""
    t = np.asarray(t, dtype=float)
    b = B_WC + b_sc * t
    r = 20.0 / (7.0 * ZETA3 * b)
    return r * (1.0 - t) * (1.0 - B_WC / (2.0 * b) * (1.0 - t))


# ---------------- BCS ----------------
def _gap_eq(D, t):
    """int_0^inf [tanh(E/2t)/E - tanh(xi/2)/xi] dxi; zero at the BCS gap."""
    f = lambda x: (np.tanh(np.sqrt(x * x + D * D) / (2 * t)) / np.sqrt(x * x + D * D)
                   - (np.tanh(x / 2) / x if x > 0 else 0.5))
    # integrand decays like exp(-x/t) beyond a few t; split for accuracy
    return quad(f, 0, 50, limit=400)[0] + quad(f, 50, np.inf, limit=200)[0]


def bcs_gap(t):
    """Weak-coupling BCS gap Delta(t) in units of k_B T_c (Delta(0) = 1.764)."""
    if t >= 1.0:
        return 0.0
    return brentq(_gap_eq, 1e-10, 2.0, args=(t,), xtol=1e-13)


def _sigma(f):
    f = np.clip(f, 1e-300, 1.0)
    g = np.clip(1.0 - f, 1e-300, 1.0)
    return -f * np.log(f) - g * np.log(g)


def bcs_entropy(t, D):
    """s(t) = S / C_N(T_c), with S = 4 N_F k_B int_0^inf sigma dxi."""
    def integrand(x):
        E = np.sqrt(x * x + D * D)
        return _sigma(1.0 / (np.exp(min(E / t, 700.0)) + 1.0))
    val = quad(integrand, 0, 60 * t + 5 * D, limit=400, epsabs=1e-13)[0]
    return 6.0 / np.pi**2 * val


def bcs_table(n=500, cache=True):
    """Tabulate (t, Delta, s, q_s) on t in [T_MIN, 1]; cached to bcs_table.npz."""
    fn = os.path.join(_HERE, "data", "eos", "bcs_table.npz")
    if cache and os.path.exists(fn):
        d = np.load(fn)
        if len(d["t"]) == n:
            return d["t"], d["D"], d["s"], d["q"]
    # points dense near T_c, where Delta ~ (1-t)^{1/2} varies fastest
    u = np.linspace(0.0, 1.0, n)
    t = 1.0 - (1.0 - T_MIN) * u**2
    t = t[::-1]                                   # increasing, t[-1] = 1
    D = np.array([bcs_gap(x) for x in t])
    s = np.array([bcs_entropy(x, d) for x, d in zip(t, D)])
    # q_s(t) = t s(t) - 1/2 + int_t^1 s dt'  (spline integral of s)
    S = CubicSpline(t, s)
    I = np.array([S.integrate(x, 1.0) for x in t])
    q = t * s - 0.5 + I
    if cache:
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        np.savez(fn, t=t, D=D, s=s, q=q)
    return t, D, s, q


# ---------------- tables and inverse ----------------
_TABLES = {}


def _table(eos):
    """(t, q) on [T_MIN, 1] and spline t(q) for the superfluid branch."""
    if eos in _TABLES:
        return _TABLES[eos]
    if eos == "bcs":
        t, _, _, q = bcs_table()
    else:
        b_sc = {"gl_wc": 0.0, "gl_sc": B_SC_55}[eos]
        t = np.linspace(T_MIN, 1.0, 4001)
        q = 0.5 * t**2 - eps_gl(t, b_sc)
    if np.any(np.diff(q) <= 0):
        raise ValueError(f"q_s(t) not monotonic for eos={eos}")
    fwd = CubicSpline(t, q)
    inv = CubicSpline(q, t)
    _TABLES[eos] = (t, q, fwd, inv)
    return _TABLES[eos]


def q_of_t(t, eos="normal"):
    t = np.asarray(t, dtype=float)
    if eos == "normal":
        return 0.5 * t**2
    tt, qq, fwd, inv = _table(eos)
    if np.any(t < tt[0]):
        raise ValueError(f"t below table range {tt[0]}")
    return np.where(t >= 1.0, 0.5 * t**2, fwd(np.minimum(t, 1.0)))


def t_of_q(q, eos="normal"):
    q = np.asarray(q, dtype=float)
    if eos == "normal":
        return np.sqrt(2.0 * np.maximum(q, 0.0))
    tt, qq, fwd, inv = _table(eos)
    # below the table (should not happen: q >= q_bg) clamp to T_MIN
    qc = np.clip(q, qq[0], 0.5)
    return np.where(q >= 0.5, np.sqrt(2.0 * np.maximum(q, 0.5)), inv(qc))


if __name__ == "__main__":
    print("condensation energy eps(t) = t^2/2 - q_s(t) and reheating t_f")
    print("(compare Table 1 of hot_blob_lagging_order_parameter.tex)")
    print("   t    eps_glwc eps_glsc eps_bcs   tf_glwc  tf_glsc  tf_bcs")
    for t in (0.6, 0.7, 0.8, 0.9):
        eps = [0.5 * t**2 - q_of_t(t, e) for e in ("gl_wc", "gl_sc", "bcs")]
        tf = [float(t_of_q(0.5 * t**2, e)) for e in ("gl_wc", "gl_sc", "bcs")]
        print(f"  {t:.1f}  " + "  ".join(f"{x:7.3f}" for x in eps)
              + "  " + "  ".join(f"{x:7.3f}" for x in tf))
    tt, D, s, q = bcs_table()
    C = np.gradient(q, tt)
    print(f"BCS: Delta(0.2) = {D[0]:.4f} (expect ~1.764), "
          f"C_s/C_N(T_c-) = {C[-2]:.3f} (expect 2.43), q_s(0.2) = {q[0]:.4f} (q_s(0) = -0.236)")
    print("energy to heat t0 -> 1, relative to normal:")
    for t0 in (0.7, 0.8, 0.9):
        print(f"  t0 = {t0}: " + "  ".join(
            f"{e} {(0.5 - q_of_t(t0, e)) / (0.5 - 0.5 * t0**2):.3f}"
            for e in ("gl_wc", "gl_sc", "bcs")))
