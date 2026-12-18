# Flux-limited diffusion hot spots in superfluid ³He

Flux-limited diffusion (FLD) simulations of the hot spot left by an energy deposit of
0.01–10 keV in ³He at 5.5 bar. The main geometry is a slab 6.8 µm thick. The simulations
track how far the normal region (T > T_c) grows and how long it takes to collapse, for a
Fermi-liquid background and for an equilibrium-superfluid background. They also provide
near-T_c temperature backgrounds for order-parameter (TDGL) simulations.

## Layout

| Directory | Contents |
|---|---|
| `code/` | Python scripts and the shell scripts for the parameter scans |
| `code/data/` | Data written and read by the scripts, in groups (below) |
| `latex/` | Notes and slides (`.tex`, `.bib`) and their PDFs |
| `latex/figures/` | Figures, written there by the scripts |

Data groups in `code/data/`:

| Subdirectory | Contents |
|---|---|
| `rmax_scan/` | Sphere scans of R_max and lifetime against deposited energy (`fld_rmax_scan.py`) |
| `slab_scan/` | Column (slab) scans (`fld_slab_scan.py`) |
| `slab_collapse/` | Collapse of the column (`fld_slab_collapse.py`) |
| `slab_d68/` | 6.8 µm slab summaries (`fld_slab_d68.py`) |
| `d68_tables/` | Result tables for the 6.8 µm slab: low energy, collapse, R_max fits, FLD vs diffusion, superfluid comparison |
| `profiles/` | Temperature profiles T(r, t) and normal-radius histories (`.npz`) |
| `tc_background/` | Near-T_c backgrounds: `tc_background_data.npz` and the fit parameters |
| `critical_bubble/` | Critical-bubble radii and BCS A–B free energies |
| `eos/` | BCS table and quasiparticle group velocities |

## Running

Scripts can be run from any directory. `code/paths.py` resolves all paths:
- `datapath()` puts each data file in its group by file-name prefix;
- `figpath()` writes figures to `latex/figures/`;
- `texpath()` reads and writes files in `latex/`.

`tc_background.py` and `superfluid_eos.py` find their data relative to their own location,
so they can be imported from elsewhere.

- **Requirements:** Python 3 with numpy, scipy and matplotlib.
- **Critical-bubble scripts:** `fld_d68_rcrit_table.py` and `fld_d68_rcrit_gl_bubble.py`
  also need he3_tools and pandas. They look for he3_tools at a fixed local path
  (`sys.path.insert` near the top), which you need to edit.
- **Scan scripts:** the `.sh` scan scripts write their logs to `logs_*` folders in the
  current directory.
- **Builds:** build the notes in `latex/` with `pdflatex`. Every `.tex` file sets
  `\graphicspath{{figures/}}`.

## Main pieces

- **Solver:** `fld_hotspot.py` (FLD solver, spherical or cylindrical) and
  `superfluid_eos.py` (the superfluid equations of state).
- **Near-T_c backgrounds:** `tc_background.py` and `data/tc_background/tc_background_data.npz`. The
  background T(r, t) after maximum radius, as a Gaussian model or interpolated simulations.
  They are built by `fld_tc_background_build.py` and described in
  `latex/fld_tc_background.tex`.
- **Notes:**
  - `latex/fermi_liquid_fld.tex` and `latex/fermi_liquid_fld_slab.tex`: the Fermi-liquid
    model, and the slab geometry;
  - `latex/fld_superfluid_background.tex`: the superfluid background;
  - `latex/fld_tc_background.tex` and `latex/fld_tc_background_slides.tex`: the near-T_c
    backgrounds, with slides.
- **Scripts:** `code/README.md` describes every script. Each script also starts with a docstring that says what it computes, what it writes, and
  which figure in the notes it makes.
