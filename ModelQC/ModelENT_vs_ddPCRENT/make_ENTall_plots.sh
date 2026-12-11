#!/bin/bash
# 40-day QC-website plots into plots_web/ (fixed names, overwritten each run):
#   ENTdye_ddPCR_40days.png      model ENT (day 1/5) vs ddPCR, + 5 forecast days
#   dye_ENTdye_ddPCR_40days.png  SD County style: dye and Ent_dye (day 1/5) vs ddPCR, + 5 forecast days
# Updates the model ENT caches first (issued from the web files, and the back-calculation). Model ENT is the
# issued one from the 2026-11-14 run on and the back-calculated one (frozen in the archive) before it
# (--fill-backcalc), so both plots always cover 40 days.
# Scatter, alpha and components plots: run plot_ent_ddpcr_range.py / plot_alpha.py by hand (plots/).
# Usage: ./make_plots_web.sh [--update]   (--update: download new ddPCR into the shared cache first)
#set -e

source /home/ffeddersen/.bashrc

set -a
source /home/ffeddersen/PFM_NEW/.env
set +a



#Initialize conda, needed for conda activate to work
eval "$(conda shell.bash hook)"
# Activate the desired environment
conda activate PHM-env

cd /home/ffeddersen/PFM_NEW/ModelQC/ModelENT_vs_ddPCRENT

PY=${PYTHON:-python}
OUT=plots_web
mkdir -p "$OUT"
"$PY" make_ent_csv.py
"$PY" make_ent_backcalc_csv.py
"$PY" archive_ent_dye.py          # append-only Ent_dye archive from 2025-01-01 (sites_Ent_dye_archive.csv)

"$PY" plot_ent_ddpcr_range.py --end today --duration 40 --no-scatter --fill-backcalc --out "$OUT/ENTdye_ddPCR_40days.png" "$@"
#"$PY" plot_county_dye_ent.py --end today --duration 40 --fill-backcalc --out "$OUT/dye_ENTdye_ddPCR_40days.png"

mv plots_web/*.png  /projects/www-users/falk/PFM_Forecast/Plots
