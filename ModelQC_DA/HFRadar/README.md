# PFM DA vs HF radar: surface currents

The operational QC analysis of `~/modelQC/HFRadar` (PFM surface currents vs HF radar 6, 2 and 1 km and the mooring ADCP top layer, every 6 h, Pacific time) made for the PFM DA test run. `plot_da_vs_hfr.py` imports `plot_model_vs_hfr.py` (found by `qc_paths.py`: `../../modelQC/HFRadar`, or `../../ModelQC/HFRadar` in the PFM repository) and only swaps the model files, so panels, depth (top 2 m), interpolation, arrows, HFR sources, moorings and stats are identical. See that folder's README for the method.

- Model: `/dataSIO/PFM_Simulations/Archive/DA/PFM_testing/<LV>_His/<LV>_ocean_his_YYYYMMDD0000_testing.nc`, LV3 and LV4, daily 00 UTC runs from 2026-10-19. Day 1 of the DA run for each panel's UTC date, else day 2 of the previous DA run (marked in the title).
- The DA runs are 1-day runs again (25 records; 5-day runs only 2026-11-03..), so today's 18:00 and 00:00 panels show "no DA run". No DA run for 2026-12-03.
- Model arrows cached in `/dataSIO/PFM_Simulations/cache/HFRadar` as `model_<LV>_DA<YYYYMMDD>_rec...npz` (never mixed with the operational ones); weights shared.

```bash
~/anaconda3/bin/python plot_da_vs_hfr.py                     # website: 6, 2, 1 km on LV3 and LV4 -> plots_web/
~/anaconda3/bin/python plot_da_vs_hfr.py --res 6 --level LV4
~/anaconda3/bin/python plot_da_vs_hfr.py --date 2026-11-20   # rows 18-20 Nov (kept)
~/anaconda3/bin/python plot_da_vs_hfr.py --start 2026-10-19 --end today --res 6   # 3-day pages -> plots/
```

Two figures (`--figure da compare`, default both):
- **da** — DA vs HF radar and moorings, the operational figure with the DA run.
- **compare** — operational (orange) and DA (blue) model arrows, HF radar (red) and moorings (SBOO purple, PLOO green, Del Mar pink) in the same panels; titles: n HFR cells, mean speed DA/ops/HFR, RMS vector difference vs HFR for DA and ops. Files `Compare_ops_DA_HFR<res>km_<LV>_...`.

- `plots_web/Model_vs_HFR<res>km_<LV>_DA_<YYYYMMDD>.png` — rows: day before yesterday, yesterday, today; a normal run removes the older copies. Daily cron 08:35 on backwash (after the DA his lands ~07:46), log `logs/daily.log`.
- `plots_web/Compare_ops_DA_HFR<res>km_<LV>_<YYYYMMDD>.png` — the same for the comparison.
- `plots/<name>_<first>_<last>.png` — one page per 3 days from `--start` (not before 2026-10-19).
