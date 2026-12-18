"""
Weak-coupling BCS free energies of the A and B phases against weak-coupling GL,
t = T/T_c = 0.66 - 1. Gap equations solved directly (A phase: |f|^2 = 3/2 sin^2 theta,
Gauss-Legendre in cos theta); F_s - F_n = int_t^1 (S_s - S_n) dt', S from the
quasiparticle entropy. GL weak coupling: f_B = -(6/(7 zeta3)) (1-t)^2, f_A = 5/6 f_B.

Used for the beyond-GL bulk correction to the critical radius,
R_c ~ sigma / (f_A - f_B):  factor (f_A - f_B)_GL / (f_A - f_B)_BCS  (sigma unchanged).

Writes fld_d68_bcs_ab.txt.  Usage: python fld_d68_bcs_ab.py
"""
import numpy as np
from paths import datapath
from scipy.integrate import quad, cumulative_trapezoid
from scipy.optimize import brentq
ZETA3 = 1.2020569031595942
mu, wmu = np.polynomial.legendre.leggauss(32); mu = 0.5 * (mu + 1); wmu = 0.5 * wmu
FA = 1.5 * (1 - mu**2)                       # A phase |f(k)|^2, <|f|^2> = 1

def G(D2, t):
    f = lambda x: np.tanh(np.sqrt(x*x + D2) / (2*t)) / np.sqrt(x*x + D2) - (np.tanh(x/2)/x if x > 0 else 0.5)
    return quad(f, 0, 50, limit=400)[0] + quad(f, 50, np.inf, limit=200)[0]
gapB = lambda t: brentq(lambda D: G(D*D, t), 1e-6, 2.5, xtol=1e-12)
gapA = lambda t: brentq(lambda D: np.dot(wmu, FA * np.array([G(D*D*a + 1e-30, t) for a in FA])), 1e-6, 3.0, xtol=1e-12)

def sig(f):
    f = np.clip(f, 1e-300, 1); g = np.clip(1 - f, 1e-300, 1); return -f*np.log(f) - g*np.log(g)
def S(D2, t):   # entropy / C_N(T_c); S_N = t
    return 6/np.pi**2 * quad(lambda x: sig(1/(np.exp(min(np.sqrt(x*x + D2)/t, 700)) + 1)), 0, 60*t + 5*np.sqrt(D2), limit=400, epsabs=1e-13)[0]

u = np.linspace(0, 1, 70); ts = np.sort(1 - 0.34*u**2)          # 0.66 .. 1, dense near 1
dB, dA = [], []
for t in ts:
    if t >= 1: dB.append(0.0); dA.append(0.0); continue
    DB, DA = gapB(t), gapA(t)
    dB.append(S(DB*DB, t) - t)
    dA.append(np.dot(wmu, [S(DA*DA*a, t) for a in FA]) - t)
dB, dA = np.array(dB), np.array(dA)
# F_s - F_n = -int_t^1 (S_s - S_n) dt' (S_s < S_n, so F_s < F_n)
FB = -cumulative_trapezoid(dB[::-1], ts[::-1], initial=0)[::-1]
FA_ = -cumulative_trapezoid(dA[::-1], ts[::-1], initial=0)[::-1]
a = 6 / (7 * ZETA3)                                   # GL wc: f_B = -a (1-t)^2, Delta C_B/C_N = 2a = 1.426
for tq in [0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]:
    fB, fA = np.interp(tq, ts, FB), np.interp(tq, ts, FA_)
    gB = -a*(1 - tq)**2; gA = 5/6*gB
    print(f"t={tq:4.2f}  f_B BCS/GL={fB/gB:5.3f}  f_A BCS/GL={fA/gA:5.3f}  (fA-fB) BCS/GL={(fA-fB)/(gA-gB):5.3f}  fA/fB BCS={fA/fB:5.3f} (GL 0.833)")

with open(datapath("fld_d68_bcs_ab.txt"), "w") as fo:
    fo.write("# weak-coupling BCS / weak-coupling GL;  t  f_B ratio  f_A ratio  (f_A-f_B) ratio  f_A/f_B(BCS)\n")
    for t, fB, fA in zip(ts, FB, FA_):
        if t >= 1: continue
        gB = -a*(1 - t)**2; gA = 5/6*gB
        fo.write(f"{t:.5f} {fB/gB:.5f} {fA/gA:.5f} {(fA-fB)/(gA-gB):.5f} {fA/fB:.5f}\n")
