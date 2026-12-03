#!/bin/bash
# 40-day QC-website plots into plots_web/ (fixed names, overwritten each run):
#   ENTdye_ddPCR_40days.png      model ENT (day 1/5) vs ddPCR, + 5 forecast days
#   dye_ENTdye_ddPCR_40days.png  SD County style: dye and Ent_dye (day 1/5) vs ddPCR, + 5 forecast days
# Updates the model ENT cache from the web files first. Model ENT starts with the 2026-11-14 run, so until
# 40 days of it exist ENTdye_ddPCR_40days.png is shorter (the dye plot always covers 40 days).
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
echo $PY
OUT=plots_web
mkdir -p "$OUT"
"$PY" make_ent_csv.py
echo "done with make_ent_csv.py"
"$PY" plot_ent_ddpcr_range.py --end today --duration 40 --no-scatter --out "$OUT/ENTdye_ddPCR_40days.png" "$@"
"$PY" plot_county_dye_ent.py --end today --duration 40 --out "$OUT/dye_ENTdye_ddPCR_40days.png"

mv plots_web/*.png  /projects/www-users/falk/PFM_Forecast/Plots
