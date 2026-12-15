source /home/ffeddersen/.bashrc

set -a
source /home/ffeddersen/PFM_NEW/.env
set +a

# check to see what git branch we are on
EXPECTED_BRANCH="main" # Or "master", "develop", etc.

current_branch=$(git rev-parse --abbrev-ref HEAD)
echo "Current branch is: $current_branch"

if [ "$current_branch" != "$EXPECTED_BRANCH" ]; then
  echo "Not on the '$EXPECTED_BRANCH' branch (on '$current_branch'), switching..."
  # the switch used to be "git switch $EXCPECTED_BRANCH" -- a typo, so the
  # variable was empty and the switch silently did nothing. nothing checked
  # afterwards either, and the exit was commented out, so a failed switch ran
  # the whole forecast from whatever branch happened to be checked out.
  if ! git switch "$EXPECTED_BRANCH"; then
    echo "FATAL: could not switch to '$EXPECTED_BRANCH'. Not running from an"
    echo "unknown branch -- fix the working tree and rerun."
    exit 1
  fi
  current_branch=$(git rev-parse --abbrev-ref HEAD)
  if [ "$current_branch" != "$EXPECTED_BRANCH" ]; then
    echo "FATAL: switch reported success but we are on '$current_branch'."
    exit 1
  fi
  echo "Current branch is now: $current_branch"
fi
echo "Successfully on the '$EXPECTED_BRANCH' branch. Proceeding with script..."

#########
#Initialize conda, needed for conda activate to work
eval "$(conda shell.bash hook)"
# Activate the desired environment
conda activate PHM-env

# the caches in /dataSIO/PFM_Simulations/cache are shared with backwash: keep new files group-writable
umask 002

########

dateZ=$(date '+%Y%m%d')
fstdout=/home/ffeddersen/PFM_NEW/ModelQC_DA/stdout.log
fstdout=/home/ffeddersen/PFM_NEW/ModelQC_DA/stderr.log

cd /home/ffeddersen/PFM_NEW/ModelQC_DA/Dye_vs_ddPCRENT
python3 -u -W "ignore"  extract_da_dye.py  >> ${fstdout}  2> >(tee -a ${fstderr} >&2)

python3 -u -W "ignore"  plot_da_dye_ddpcr.py  >> ${fstdout}  2> >(tee -a ${fstderr} >&2)

mv  plots_web/da_dye*.png  /projects/www-users/falk/PFM_Forecast/Plots

cd /home/ffeddersen/PFM_NEW/ModelQC_DA/ModelENT_vs_ddPCRENT
#python3 -u -W "ignore"  extract_da_dye.py  >> ${fstdout}  2> >(tee -a ${fstderr} >&2)
python3 -u -W "ignore"  plot_da_ent_ddpcr.py  >> ${fstdout}  2> >(tee -a ${fstderr} >&2)

mv  plots/da_ent_ddpcr_*_scatter.png  /projects/www-users/falk/PFM_Forecast/Plots/da_ent_ddpcr_scatter.png
mv  plots/da_ent_ddpcr_*.png  /projects/www-users/falk/PFM_Forecast/Plots/da_ent_ddpcr.png

##

cd /home/ffeddersen/PFM_NEW/ModelQC_DA/SBOO_currents

python3 -u -W "ignore"  extract_da_sboo.py  >> ${fstdout}  2> >(tee -a ${fstderr} >&2) 
python3 -u -W "ignore"  plot_da_sboo_currents.py >> ${fstdout}  2> >(tee -a ${fstderr} >&2) 

#transfer image
mv  plots_web/SBOO_currents_DA*.png  /projects/www-users/falk/PFM_Forecast/Plots/SBOO_currents_DA_3weeks.png


cd  /home/ffeddersen/PFM_NEW/ModelQC_DA/HFRadar
python3 -u -W "ignore"  plot_da_vs_hfr.py  >> ${fstdout}  2> >(tee -a ${fstderr} >&2) 

mv plots_web/Compare_ops_DA_HFR6km_LV3*.png  /projects/www-users/falk/PFM_Forecast/Plots/Compare_ops_DA_HFR6km_LV3.png
mv plots_web/Compare_ops_DA_HFR6km_LV4*.png  /projects/www-users/falk/PFM_Forecast/Plots/Compare_ops_DA_HFR6km_LV4.png

mv plots_web/Compare_ops_DA_HFR2km_LV3*.png  /projects/www-users/falk/PFM_Forecast/Plots/Compare_ops_DA_HFR2km_LV3.png
mv plots_web/Compare_ops_DA_HFR2km_LV4*.png  /projects/www-users/falk/PFM_Forecast/Plots/Compare_ops_DA_HFR2km_LV4.png

mv plots_web/Model_vs_HFR6km_LV3*.png  /projects/www-users/falk/PFM_Forecast/Plots/Model_vs_HFR6km_LV3_DA.png
mv plots_web/Model_vs_HFR6km_LV4*.png  /projects/www-users/falk/PFM_Forecast/Plots/Model_vs_HFR6km_LV4_DA.png
mv plots_web/Model_vs_HFR2km_LV3*.png  /projects/www-users/falk/PFM_Forecast/Plots/Model_vs_HFR2km_LV3_DA.png
mv plots_web/Model_vs_HFR2km_LV4*.png  /projects/www-users/falk/PFM_Forecast/Plots/Model_vs_HFR2km_LV4_DA.png


