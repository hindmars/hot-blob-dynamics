"""
Directory layout of fld_hotspot:
    code/                 scripts (run them from anywhere; paths are resolved here)
    code/data/<group>/    data written and read by the scripts (see DATA_GROUPS)
    latex/                notes and slides
    latex/figures/        figures written by the scripts

datapath(name) puts a bare file name into its group directory by its prefix;
a name that already contains a directory is returned unchanged.
"""
import os

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CODE_DIR, "data")
TEX_DIR = os.path.normpath(os.path.join(CODE_DIR, "..", "latex"))
FIG_DIR = os.path.join(TEX_DIR, "figures")

# (file-name prefix, subdirectory of data/); first match wins
DATA_GROUPS = [
    ("fld_rmax_scan_", "rmax_scan"),            # sphere scans (fld_rmax_scan.py)
    ("fld_slab_scan_", "slab_scan"),            # column scans (fld_slab_scan.py)
    ("fld_slab_collapse_", "slab_collapse"),    # fld_slab_collapse.py
    ("fld_slab_d68", "slab_d68"),               # fld_slab_d68.py
    ("fld_d68_profile_", "profiles"),           # T(r, t) runs
    ("fld_d68_sf_profiles", "profiles"),
    ("fld_d68_tpeak_Rt", "profiles"),
    ("fld_hotspot_", "profiles"),               # single runs of fld_hotspot.py
    ("fld_d68_rcrit", "critical_bubble"),       # critical bubble and BCS A-B
    ("fld_d68_bcs_ab", "critical_bubble"),
    ("tc_background_data", "tc_background"),    # near-T_c backgrounds
    ("fld_tc_background_", "tc_background"),
    ("bcs_table", "eos"),                       # equation of state
    ("fld_vgroup", "eos"),
    ("fld_d68_", "d68_tables"),                 # other 6.8 um slab result tables
]


def datapath(name):
    """Path of a data file: data/<group>/<name> for a bare name; other paths unchanged."""
    if os.path.dirname(name):
        return name
    sub = next((d for p, d in DATA_GROUPS if name.startswith(p)), "")
    folder = os.path.join(DATA_DIR, sub)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


def figpath(name):
    """Path for a figure written by a script (any directory part of name is dropped)."""
    os.makedirs(FIG_DIR, exist_ok=True)
    return os.path.join(FIG_DIR, os.path.basename(name))


def texpath(name):
    """Path for a LaTeX file read or written by a script."""
    return os.path.join(TEX_DIR, name)
