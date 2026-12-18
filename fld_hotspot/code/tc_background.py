"""
Temperature background near T_c after maximum radius, for order-parameter
(TDGL) simulations: hot spot in a 6.8 um 3He slab (walls a = 1, FLD),
deposited energy 0.1, 1, 10 keV, background T_bg = 0.7, 0.8, 0.9 T_c, point
deposit ("sphere", r = distance from the deposit) or column across the slab
("column", r = distance from the axis), and two backgrounds:

  "fl"  Fermi-liquid background (no condensation energy in the heat equation)
  "sf"  equilibrium superfluid background (GL strong coupling, 5.5 bar):
        condensation energy released as soon as T falls below T_c

Valid for t_max <= t <= t_life (from maximum normal radius to disappearance).
Units: r in um, t in ns (time since the deposit), T in units of T_c.

Two representations:
  T_gauss(case, r, t)  three-parameter spreading Gaussian,
        T^2 = T_bg^2 + 2 Phi / (pi w^2)^(n/2) exp(-r^2/w^2),  w^2 = 4 D (t - t0)
  T_table(case, r, t)  interpolation of the simulated profiles (65 times
        from t_max to t_life); T_bg beyond the tabulated range in r

and the Gaussian's analytic near-T_c quantities R_out, grad_Tc, quench_rate.

Usage:
    import tc_background as tb
    c = tb.case("column", 1.0, 0.8, "sf")     # geometry, Delta E [keV], T_bg, background
    print(c["t_max"], c["t_life"], c["R_max"], c["Phi"], c["D"], c["t0"])
    T = tb.T_gauss(c, r, t)                    # numpy broadcasting over r, t
    T = tb.T_table(c, r, t)

Data: tc_background_data.npz (written by fld_tc_background_build.py).
"""
import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tc_background",
                     "tc_background_data.npz")
_d = None
_cache = {}


def _load():
    global _d
    if _d is None:
        _d = np.load(_DATA)
    return _d


def cases():
    """List of (geometry, Delta E [keV], T_bg, background) available."""
    d = _load()
    keys = {tuple(k.split("__")[0].split("_")) for k in d.files}
    return sorted((g, float(E), float(T), bg) for g, E, T, bg in keys)


def case(geom, E, Tbg, bg):
    """Parameters and tables of one case, as a dict (units um, ns, T_c)."""
    key = f"{geom}_{E:g}_{Tbg:g}_{bg}"
    if key in _cache:
        return _cache[key]
    d = _load()
    c = {k.split("__")[1]: d[k] for k in d.files if k.startswith(key + "__")}
    if not c:
        raise KeyError(f"no case {key}; see cases()")
    c = {k: (float(v) if v.ndim == 0 else v) for k, v in c.items()}
    c.update(geom=geom, E=E, Tbg=Tbg, bg=bg, n=3 if geom == "sphere" else 2, key=key)
    c["interp"] = RegularGridInterpolator((c["t_tab"], c["r_tab"]), c["T_tab"],
                                          bounds_error=False, fill_value=None)
    _cache[key] = c
    return c


def _w2(c, t):
    return 4.0 * c["D"] * np.maximum(np.asarray(t, float) - c["t0"], 1e-30)


def T_gauss(c, r, t):
    """Three-parameter Gaussian model T(r, t) / T_c."""
    w2 = _w2(c, t)
    phi = c["Phi"] / (np.pi * w2)**(c["n"] / 2) * np.exp(-np.asarray(r, float)**2 / w2)
    return np.sqrt(c["Tbg"]**2 + 2.0 * phi)


def T_table(c, r, t):
    """Simulated T(r, t) / T_c, linear interpolation; T_bg beyond the table in r."""
    r, t = np.broadcast_arrays(np.asarray(r, float), np.asarray(t, float))
    tt = np.clip(t, c["t_tab"][0], c["t_tab"][-1])
    out = c["interp"](np.stack([tt.ravel(), r.ravel()], axis=-1)).reshape(r.shape)
    return np.where(r > c["r_tab"][-1], c["Tbg"], out)


def phi_c(c):
    return (1.0 - c["Tbg"]**2) / 2.0


def R_out(c, t):
    """Gaussian model: radius where T = T_c [um] (0 when the normal region has gone)."""
    w2 = _w2(c, t)
    A = c["Phi"] / (np.pi * w2)**(c["n"] / 2)
    return np.sqrt(np.maximum(w2 * np.log(np.maximum(A / phi_c(c), 1e-300)), 0.0))


def grad_Tc(c, t):
    """Gaussian model: |dT/dr| at T = T_c [T_c/um]."""
    return 2.0 * R_out(c, t) * phi_c(c) / _w2(c, t)


def quench_rate(c, t):
    """Gaussian model: cooling rate -dT/dt at T = T_c, at the moving T_c contour [T_c/ns]."""
    w2 = _w2(c, t)
    return phi_c(c) * 4.0 * c["D"] / w2 * (c["n"] / 2.0 - R_out(c, t)**2 / w2)


def t_life_gauss(c):
    """Gaussian model: time at which the normal region disappears [ns]."""
    wl2 = (c["Phi"] / phi_c(c))**(2.0 / c["n"]) / np.pi
    return c["t0"] + wl2 / (4.0 * c["D"])
