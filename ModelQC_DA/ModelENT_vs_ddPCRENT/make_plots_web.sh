#!/bin/bash
# QC-website plots from the first DA run (2026-10-19) for the PFM DA run into plots_web/ (fixed names, overwritten each run),
# the DA versions of ~/modelQC/ModelENT_vs_ddPCRENT/plots_web:
#   ENTdye_ddPCR_DA.png      model ENT (Ent_dye, day 1) ops vs DA, with ddPCR ENT
#   ENTdye_ddPCR_DA_scatter.png  ddPCR (x) vs model ENT (y), all three beaches in one panel, ops vs DA
#   dye_ENTdye_ddPCR_DA.png  SD County style: dye and Ent_dye (day 1), ops solid / DA dashed, with ddPCR
# Ent_dye = back-calculated alpha x day-1 dye, each run with its own dye (make_da_ent_csv.py).
# Reads the caches in /dataSIO/PFM_Simulations/cache/DA (da_station_dye.csv updated daily by the swell cron);
# run ../Dye_vs_ddPCRENT/extract_da_dye.py first to include today's DA run if the cron has not picked it up yet.
# Usage: ./make_plots_web.sh     (PYTHON=~/anaconda3/bin/python)
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
OUT=plots_web
mkdir -p "$OUT"
"$PY" make_da_ent_csv.py
"$PY" plot_da_ent_ddpcr.py --web --start 2026-10-19 --end today --out "$OUT/ENTdye_ddPCR_DA.png"
"$PY" plot_da_county_dye_ent.py --start 2026-10-19 --end today --no-note --out "$OUT/dye_ENTdye_ddPCR_DA.png"
# dye vs ddPCR website plots of the neighbouring folder (from 2026-10-19)
(cd ../Dye_vs_ddPCRENT && "$PY" plot_da_dye_ddpcr.py 2026-10-19 > /dev/null && echo "wrote ../Dye_vs_ddPCRENT/plots_web/da_dye_ddpcr_{timeseries,scatter}.png")
