# PFM DA vs operational: shoreline dye vs ddPCR ENT

PFM data-assimilation (DA) test run vs the operational Day 1 run: shoreline total dye (dye_01 + dye_02) against ddPCR Enterococcus at Imperial Beach Pier (EH-030), Silver Strand (IB-068) and Avenida Lunar (IB-079), from 2026-10-19.

Run with `~/anaconda3/bin/python`:

1. `extract_da_dye.py` — Day 1 (records 0–23) shoreline dye from the DA his files `/dataSIO/PFM_Simulations/Archive/DA/PFM_testing/LV4_His/LV4_ocean_his_YYYYMMDD0000_testing.nc` (shoreline-cell method of `station_dye.py`; eta rows IB-079 1034, IB-068 910, IB Pier 748) -> `/dataSIO/PFM_Simulations/cache/DA/da_station_dye.csv` (only new files are read). Falk's cron on swell runs this daily (~07:50, after the DA his lands ~07:46).
2. `plot_da_dye_ddpcr.py [start]` — reads the caches only -> `plots_web/`:
   - `da_dye_ddpcr_timeseries.png` — 3 panels, dye (left) / ENT (right, 1413 ↔ dye 1e-5), risk bands, r (log10) per run; weekly date labels (Mondays), daily ticks
   - `da_dye_ddpcr_scatter.png` — one panel, all three stations (marker = station), ddPCR (x) vs dye (y), r and log-log fit per run
   - `da_dye_ddpcr_samples.csv` (in the DA cache) — the matched samples

Operational Day 1 dye and ddPCR come from the shared cache `/dataSIO/PFM_Simulations/cache/Dye_ddPCRENT` (`station_dye01_dye02_day1.csv`, `ddpcr_ent_recent.csv`, refreshed 07:01). `HYDRO_QC_DATA` overrides `/dataSIO/PFM_Simulations/cache`.

`qc_paths.py` finds the dye vs ddPCR code (`plot_dye_ddpcr.py`, `station_dye.py`): `../../modelQC/Dye_vs_ddPCRENT` in the home directory, `../../ddPCR_ENT` in the PFM repository.

No DA his file for 2026-12-03 (gap in the DA series).
