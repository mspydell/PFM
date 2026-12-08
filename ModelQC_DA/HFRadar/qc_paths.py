"""Folders of the shared QC code, found from this folder (~/modelQC_DA/HFRadar).

Home directory: ../../modelQC/HFRadar; PFM repository (ModelQC_DA/HFRadar): ../../ModelQC/HFRadar.
That folder goes on sys.path (plot_model_vs_hfr.py finds ../Moorings/common itself).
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


HFRADAR = _first(("..", "..", "modelQC", "HFRadar"), ("..", "..", "ModelQC", "HFRadar"))
if HFRADAR not in sys.path:
    sys.path.insert(1, HFRADAR)
