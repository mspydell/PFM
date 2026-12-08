# PFM DA vs operational: SBOO currents

PFM data-assimilation (DA) test run vs the operational Day 1 run and the SBOO mooring ADCP, from 2026-10-19: the QC website SBOO currents figure with the DA run added (green) and its own statistics line.

Run with `~/anaconda3/bin/python`:

1. `extract_da_sboo.py` — Day 1 (records 0–23) currents from the DA his files `/dataSIO/PFM_Simulations/Archive/DA/PFM_testing/LV4_His/LV4_ocean_his_YYYYMMDD0000_testing.nc`, computed as the QC mooring model series (`Moorings/common/extract_model.py`: same grid point, rotation, depths): u/v top (2.83–5.83 m) and depth average (3.43 m to 0.92 × 31.48 m) -> `/dataSIO/PFM_Simulations/cache/DA/da_sboo_currents.csv` (only new files are read). Falk's cron on swell runs this daily.
2. `plot_da_sboo_currents.py [--update]` — `--update` downloads new SBOO obs first -> `plots_web/SBOO_currents_DA_<start>_<end>.png` (only the latest is kept; older figures in `plots/`).

`qc_paths.py` finds the mooring code: `../../modelQC/Moorings/common` in the home directory, `../../ModelQC/Moorings/common` (or `Hydro_QC`) in the PFM repository. `HYDRO_QC_DATA` overrides `/dataSIO/PFM_Simulations/cache`.

Not on a cron here: run by hand when needed.
