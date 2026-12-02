"""Folder of the shared dye vs ddPCR code, found next to this folder.

Home directory (~/modelQC/ModelENT_vs_ddPCRENT): ../Dye_vs_ddPCRENT.
PFM repository (ModelQC/ModelENT_vs_ddPCRENT): ../../ddPCR_ENT.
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


# dye vs ddPCR code (plot_dye_ddpcr.py, update_cache.py)
DYE_DDPCR = _first(("..", "Dye_vs_ddPCRENT"), ("..", "..", "ddPCR_ENT"))
if DYE_DDPCR not in sys.path:
    sys.path.insert(0, DYE_DDPCR)
