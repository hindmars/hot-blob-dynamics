# Code

Flux-limited diffusion (FLD) simulations of hot spots in ³He at 5.5 bar, and the analysis
behind the notes in `../latex`. Each script begins with a docstring giving its equations,
its outputs and its usage. This file is an overview.

**Running.** Scripts can be run from any directory. `paths.py` resolves the paths:
- data files go in `data/<group>/`;
- figures go in `../latex/figures/`;
- LaTeX files are read from and written to `../latex/`.

**Requirements.** Python 3 with numpy, scipy and matplotlib. Two scripts also need
he3_tools and pandas; they are marked below.

**Units.** Inside the solver, lengths are in l_c (the mean free path at T_c) and times in
l_c²/D_c, so D_c = 1. The energy is a dimensionless excess:
- sphere: ΔQ₀ = ΔE/(C_Vc T_c l_c³);
- column: ΔQ₂ = ΔE/(C_Vc T_c l_c² d).

The `fld_d68_*` scripts convert to µm, ns and keV for the 6.8 µm slab, using
l_c = 6.49 µm, T_c = 1.52 mK and D_c = v_F l_c/3.

**Geometries.**
- *Sphere*: a point deposit with spherical spreading.
- *Column*: the deposit spread across the slab thickness, with cylindrical spreading in
  the plane.

**Backgrounds.**
- FL (EOS `normal`): Fermi liquid.
- SF: the equilibrium superfluid, `gl_sc` (GL strong coupling), `gl_wc` or `bcs`. Its
  condensation energy is released as T falls below T_c.

## Core modules

| File | What it does |
|---|---|
| `fld_hotspot.py` | The FLD solver. Conservative finite volumes on spherical shells (`DIM = 3`) or cylindrical annuli (`DIM = 2`), with the Levermore–Pomraning flux limiter. Time stepping is scipy BDF. Supports optional wall scattering (1/ℓ_eff = 1/ℓ + 1/(a d)) and a superfluid equation of state. Run on its own, it does single runs and writes `.npz` profiles. |
| `superfluid_eos.py` | Equations of state q(T) for the FL and for the superfluid backgrounds (`gl_wc`, `gl_sc`, `bcs`), and their inverse T(q). Caches the BCS table in `data/eos/bcs_table.npz`. |
| `tc_background.py` | **For TDGL simulations.** The temperature background T(r, t) near T_c, from maximum radius to disappearance, for the FL and SF backgrounds. 0.1–10 keV, T_bg = 0.7–0.9 T_c, sphere or column; r in µm, t in ns. Two forms: `T_gauss` (Gaussian model) and `T_table` (interpolated simulations). Reads `data/tc_background/tc_background_data.npz`. |
| `paths.py` | Directory layout. `datapath()` puts each data file in its group by file-name prefix (`DATA_GROUPS`), `figpath()` builds figure paths and `texpath()` builds LaTeX paths. |

## Parameter scans (dimensionless units)

| File | What it does |
|---|---|
| `fld_rmax_scan.py` | Sphere: R_max, t_max and t_life against ΔQ₀ at fixed peak and background temperature. With `--compare` it also runs pure diffusion (λ = 1/3) for each case. Writes `data/rmax_scan/`. |
| `fld_slab_scan.py` | Column version of `fld_rmax_scan.py`: energy ΔQ₂ per unit slab thickness; FLD and pure diffusion. Writes `data/slab_scan/`. |
| `fld_slab_collapse.py` | Column: reruns each case with output times concentrated between t_max and t_life, so the collapse is resolved even when free streaming makes it very short. Writes `data/slab_collapse/` and profile figures. |
| `run_sf_scans.sh` | Runs the scans for the 6.8 µm slab in parallel: 10 eV–10 keV, T_pk = 10 T_c, T_bg = 0.7/0.8/0.9, walls a = 1 and 2, EOS `gl_wc`, `gl_sc` and `bcs`, both geometries. |
| `run_sf_scans_tp30.sh` | The same at T_pk = 30 T_c (a = 1 only). |
| `run_tbg_hi_scans.sh` | Extra background temperatures (0.85, 0.95, 0.97, 0.99), FL and `gl_sc`, for the R_max formula. |

The three `.sh` scripts call a fixed Python path (`PY=` at the top). They write their logs
to `logs_*` folders in the current directory.

## Plots of the dimensionless scans

| File | What it does |
|---|---|
| `fld_radius.py` | Normal radius against time from `fld_hotspot.py` output: outermost crossing R_out, and the equal-volume radius R_vol. |
| `fld_compare_tpeak.py` | Sphere scans at several peak temperatures. Plots compensated R_max/ΔQ₀^{1/3}, and FLD/diffusion against ℓ_c/R_max. |
| `fld_slab_plots.py` | Column scans: compensated R_max, t_max and t_life; comparison of peak temperatures; collapse duration. |
| `fld_sf_eos_plot.py` | Energy density and heat capacity of each equation of state. |
| `fld_vgroup.py` | Thermal averages of the Bogoliubov group velocity: how much slower superfluid quasiparticles carry heat. Writes `data/eos/fld_vgroup.txt`. |

## The 6.8 µm slab (physical units)

These read the scan tables and convert them to µm, ns and keV. All use T_pk = 10 T_c and
walls a = 1 unless stated otherwise.

| File | What it does |
|---|---|
| `fld_slab_d68.py` | Column in the slab: R_max, t_max and t_life against ΔE; wall-scattering comparison; a few resolved R_out(t) runs. |
| `fld_d68_lowE.py` | 10 eV–10 keV, sphere and column, without walls and with a = 1, 2. R_max, t_max and t_life tables and figures, including the collapse. `--no-runs` skips the extra R_out(t) runs. |
| `fld_d68_fld_vs_diff.py` | Ratios FLD/pure diffusion of R_max, t_max, t_coll and t_life, for FL and SF backgrounds. |
| `fld_d68_collapse.py` | Collapse time t_coll = t_life − t_max against ΔE, compared with a constant-diffusivity point source (t_coll/t_max = e − 1). |
| `fld_d68_sf_compare.py` | Effect of the superfluid equation of state: ratios SF/FL of R_max, t_max and t_life. |
| `fld_d68_sf_profiles.py` | Temperature profiles and R_out(t) for FL, `gl_sc` and `bcs` at equal physical times. Also the energy split at t_max between the region inside R_out and the warm halo. `--replot` plots from saved data. |
| `fld_d68_tpeak_compare.py` | Peak temperature 10 against 30 T_c over 10 eV–10 keV: R_max, t_max, t_life and their ratios. |
| `fld_d68_tpeak_Rt.py` | R_out against t − t_max for T_pk = 10 and 30 T_c (1 keV, T_bg = 0.8), with the ordinary heat-equation curve that has the same R_max and collapse time, and its heat content Q_h. One figure per geometry. |
| `fld_d68_rmax_formula.py` | R_max ≈ κ R_E, where R_E is the radius the deposit could heat to T_c. Tabulates κ. |
| `fld_d68_rmax_fit.py` | Fit formula R_max = ξ(t) R_E with ξ = ξ₁(1 − c√(1 − t)), for T_bg = 0.7–0.99. Writes the coefficients used by `fld_d68_rmax_vs_t.py`. |
| `fld_d68_rmax_vs_t.py` | R_max against T_bg at 0.1 and 1 keV: simulation points and fit-formula lines. |

## Near-T_c backgrounds for TDGL

| File | What it does |
|---|---|
| `fld_d68_profile_runs.py` | Densely sampled profiles T(r, t) for 0.1, 1 and 10 keV, T_bg = 0.7–0.9, sphere and column, FL and `gl_sc`. With `--late --nlate N` it gives N times between t_max and t_life. Writes `data/profiles/`. |
| `fld_d68_late_fit.py` | Fits the three-parameter Gaussian model T² = T_bg² + 2Φ/(πw²)^{n/2} e^{−r²/w²}, w² = 4D(t − t₀), to the late profiles. |
| `fld_tc_background_build.py` | Builds the data for `tc_background.py` from the 65-time profiles: fit parameters, tables, the LaTeX table rows for `fld_tc_background.tex`, and its figures. `--slides` makes slide versions. |
| `fld_tc_heat_eq_compare.py` | The ordinary heat equation matched to each simulated R_max and collapse time: diffusivity D_h and heat content Q_h, compared with the Gaussian model and the deposited energy. Reads the parameter tables from `../latex/fld_tc_background.tex`. |

## Critical bubble

| File | What it does |
|---|---|
| `fld_d68_rcrit_table.py` | Thin-wall critical radius of a B bubble in A at 5.5 bar (he3_tools, σ_AB = 0.95). **Needs he3_tools and pandas.** |
| `fld_d68_rcrit_gl_bubble.py` | Exact GL critical bubble (Newton–Krylov, continuation in t), optional magnetic field: `python fld_d68_rcrit_gl_bubble.py [H_tesla]`. **Needs he3_tools and pandas.** The he3_tools path is set near the top of both scripts. |
| `fld_d68_bcs_ab.py` | Weak-coupling BCS free energies of A and B against GL. The ratio corrects R_c for bulk effects beyond GL. |
| `fld_d68_rmax_rcrit.py` | R_max of the hot spot against the critical-bubble band 2R_c. **Caution:** the current version is set up for H = 0.03 T, but its field input (`fld_d68_rcrit_gl_bubble_H0.03.txt`) is stale above t = 0.98. Rerun `fld_d68_rcrit_gl_bubble.py 0.03` before running it. |

## Data (`data/`)

| Subdirectory | Written by |
|---|---|
| `rmax_scan/`, `slab_scan/`, `slab_collapse/` | the scans |
| `slab_d68/`, `d68_tables/` | the `fld_slab_d68.py` and `fld_d68_*` analysis scripts |
| `profiles/` | `fld_d68_profile_runs.py`, `fld_d68_sf_profiles.py`, `fld_d68_tpeak_Rt.py`, `fld_hotspot.py` |
| `tc_background/` | `fld_tc_background_build.py` |
| `critical_bubble/` | the critical-bubble scripts |
| `eos/` | `superfluid_eos.py`, `fld_vgroup.py` |
