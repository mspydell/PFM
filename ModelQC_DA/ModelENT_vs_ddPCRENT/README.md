# PFM DA vs operational: model ENT (back-calculated alpha) vs ddPCR

The alpha analysis of `~/modelQC/ModelENT_vs_ddPCRENT` (back-calculated alpha) applied to the PFM DA test run, compared with the operational Day 1 run, at the three beaches (IB Pier EH-030, Silver Strand IB-068, Avenida Lunar IB-079), from 2026-10-19.

- Alpha of each daily (00 UTC) run = geometric mean of ddPCR ENT / day-1 dye over the 30 days before the run at the beach's own ddPCR station, each sample paired with the mean dye within ±3 h, at least 5 pairs (else 1.413e8). Model ENT = alpha × day-1 dye. Uses `alpha_series` of `make_ent_backcalc_csv.py`.
- Each run gets alpha from its own dye: DA from `da_station_dye.csv` (DA cache), ops from `station_dye01_dye02_day1.csv` (Dye_ddPCRENT cache).
- DA dye starts 2026-10-19, so the DA alpha is the constant until 5 pairs exist (runs Oct 19–23) and its window is shorter than 30 days until 2026-11-18. Statistics start at the first run where both are fitted (grey shading before it).
- Day 1 only (the DA dye cache holds records 0–23 of each DA run).

```bash
~/anaconda3/bin/python make_da_ent_csv.py        # -> cache/DA/da_Ent_backcalc_day1.csv, da_alpha_backcalc_runs.csv
~/anaconda3/bin/python plot_da_ent_ddpcr.py      # 2026-10-19 to today -> plots/
~/anaconda3/bin/python plot_da_ent_ddpcr.py --start 2026-11-01 --end 2026-11-30
```

`plot_da_county_dye_ent.py [--start | --duration N] [--end]` (default: past 40 days) makes the SD County style plot (`~/Python_files/DataForSDCounty/plot_county_dye_ent.py`): dye on the left axis, Ent_dye (back-calculated alpha × dye) and ddPCR on the right, operational day 1 solid and DA day 1 dashed, r of each in the panel titles -> `plots/da_county_dye_ent_ddpcr_<start>_<end>.png`.

DA dye: `../Dye_vs_ddPCRENT/extract_da_dye.py` (run daily by Falk's swell cron; run it by hand first if the newest DA day is missing). Caches in `/dataSIO/PFM_Simulations/cache/DA` (`HYDRO_QC_DATA` overrides the parent). Plots (in `plots/`): `da_ent_ddpcr_<start>_<end>.png` (time series), `..._scatter.png` (2×2, 1:1 line, log-log fit), `da_alpha_<start>_<end>.png` (alpha of each run with each sample's ddPCR/dye, pairs in fit).

`qc_paths.py` finds `../../modelQC/ModelENT_vs_ddPCRENT` and `../../modelQC/Dye_vs_ddPCRENT` (or `ModelQC/ModelENT_vs_ddPCRENT` and `ddPCR_ENT` in the PFM repository).

## QC website (`plots_web/`, daily cron 08:30 on backwash)

`make_plots_web.sh` (PYTHON=~/anaconda3/bin/python) reruns `make_da_ent_csv.py` and writes, from 2026-10-19 to today:
- `ENTdye_ddPCR_DA.png` — `plot_da_ent_ddpcr.py --web`: ops and DA Ent_dye with ddPCR, ENT axis fixed 1.413e1–1.413e6, r + same category per source (no bias), no footnote; statistics from 2026-10-19 (all samples, incl. the DA runs of Oct 19-23 with the constant alpha).
- `ENTdye_ddPCR_DA_scatter.png` — written with the time series: one panel, all three beaches (marker = beach), ops vs DA, 1:1 line, log-log fit, r / bias / same category from 2026-10-19.
- `dye_ENTdye_ddPCR_DA.png` — `plot_da_county_dye_ent.py --no-note`: SD County layout, ops solid / DA dashed.
It reads `da_station_dye.csv` as updated by the swell cron (~07:50); log in `make_plots_web.log`. No DA his for 2026-12-03 (gap).
