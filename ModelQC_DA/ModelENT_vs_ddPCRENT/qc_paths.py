"""Folders of the shared QC code, found from this folder (~/modelQC_DA/ModelENT_vs_ddPCRENT).

Home directory: ../../modelQC/ModelENT_vs_ddPCRENT and ../../modelQC/Dye_vs_ddPCRENT.
PFM repository (ModelQC_DA/ModelENT_vs_ddPCRENT): ../../ModelQC/ModelENT_vs_ddPCRENT and ../../ddPCR_ENT.
Both go on sys.path; this module also stands in for their own qc_paths when their code imports it.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _first(*options):
    for parts in options:
        p = os.path.normpath(os.path.join(HERE, *parts))
        if os.path.isdir(p):
            return p
    raise SystemExit(f"none of these folders exist: {options}")


# model ENT code (make_ent_backcalc_csv.py: alpha_series; plot_ent_ddpcr.py: stats, bands, fits)
MODEL_ENT = _first(("..", "..", "modelQC", "ModelENT_vs_ddPCRENT"), ("..", "..", "ModelQC", "ModelENT_vs_ddPCRENT"))
# dye vs ddPCR code (plot_dye_ddpcr.py)
DYE_DDPCR = _first(("..", "..", "modelQC", "Dye_vs_ddPCRENT"), ("..", "..", "ddPCR_ENT"))
for _p in (DYE_DDPCR, MODEL_ENT):
    if _p not in sys.path:
        sys.path.insert(1, _p)
