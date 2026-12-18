"""
Densely sampled profiles for fitting a simple model of T(r, t):
6.8 um slab, walls a = 1, T_pk = 10 T_c, FLD; Delta E = 0.1, 1, 10 keV,
T_bg = 0.7, 0.8, 0.9, sphere and column, EOS normal and gl_sc.

Profiles at 25 times log-spaced from 0.005 t_life to t_life, plus t_max
(fld_d68_profile_runs.npz), and with --late at 17 times evenly spaced from
t_max to t_life (fld_d68_profile_late.npz; t_max, t_life taken from the first file);
with --late --nlate N, N times instead (fld_d68_profile_late<N>.npz).
Keys <geom>_<E>_<Tbg>_<eos>__<field>.

Usage:
    python fld_d68_profile_runs.py [--late [--nlate N]]
"""
from multiprocessing import Pool
import numpy as np
from paths import datapath
import fld_d68_sf_profiles as P

ES = [0.1, 1.0, 10.0]
TBGS = [0.7, 0.8, 0.9]
EOSS = ["normal", "gl_sc"]
NT = 25


def main(late=False, nlate=17):
    cases = [(g, E, tb, e) for g in P.GEOMS for E in ES for tb in TBGS for e in EOSS]
    with Pool(7) as pool:
        if late:
            d = np.load(datapath("fld_d68_profile_runs.npz"))
            tp = []
            for g, E, tb, e in cases:
                key = f"{g}_{E:g}_{tb:g}_{e}"
                tm, tl = float(d[f"{key}__t_max"]), float(d[f"{key}__t_life"])
                tp.append(tm + np.linspace(0.0, 1.0, nlate) * (tl - tm))
        else:
            first = pool.map(P.run, [c + (None,) for c in cases])
            tp = [np.sort(np.append(np.geomspace(0.005, 1.0, NT) * r["t_life"], r["t_max"]))
                  for r in first]
        rest = pool.map(P.run, [c + (t,) for c, t in zip(cases, tp)])
    out = {}
    for r in rest:
        key = f"{r['geom']}_{r['E']:g}_{r['tb']:g}_{r['eos']}"
        for k, v in r.items():
            if k not in ("geom", "eos"):
                out[f"{key}__{k}"] = v
    name = ("fld_d68_profile_late.npz" if nlate == 17 else f"fld_d68_profile_late{nlate}.npz") \
        if late else "fld_d68_profile_runs.npz"
    np.savez(datapath(name), **out)


if __name__ == "__main__":
    import sys
    nl = int(sys.argv[sys.argv.index("--nlate") + 1]) if "--nlate" in sys.argv else 17
    main(late="--late" in sys.argv, nlate=nl)
