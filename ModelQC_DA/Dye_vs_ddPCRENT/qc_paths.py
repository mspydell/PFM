"""Folders of the shared QC code, found from this folder (~/modelQC_DA/Dye_vs_ddPCRENT).

Home directory: ../../modelQC/Dye_vs_ddPCRENT; PFM repository (ModelQC_DA/Dye_vs_ddPCRENT): ../../ddPCR_ENT.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _first(*options):
    for parts in options:
        p = os.path.normpath(os.path.join(HERE, '..', '..', *parts))
        if os.path.isdir(p):
            return p
    raise SystemExit(f'none of these folders exist: {options}')


# dye vs ddPCR code (plot_dye_ddpcr.py, station_dye.py)
DYE_DDPCR = _first(('ddPCR_ENT',), ('modelQC', 'Dye_vs_ddPCRENT'))
