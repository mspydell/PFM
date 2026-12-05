# PFM model-derived ENT vs ddPCR Enterococcus

QC plots of the PFM model Enterococcus (the website's Ent-calibrated dye) against ddPCR Enterococcus at the same three beaches as `../Dye_vs_ddPCRENT`, with the same plots: the daily 2-week/month/year time series, any date range, and the scatter.

| Panel | Website site | ddPCR station |
|---|---|---|
| Imperial Beach Pier | `IB_pier` | EH-030 |
| Silver Strand (Guard Shack) | `SilverStrand` | IB-068 |
| Coronado (Avenida Lunar) | `Coronado_AvLunar` | IB-079 |

## Model ENT

Model ENT = `sites_Ent_dye` in the web files: alpha × total dye (copies/100 ml), from `web_util/ent_alpha.py`. Alpha is the geometric mean of ddPCR ENT / dye over the 30 days before the run, at every ocean-side ddPCR station with at least 5 pairs, log10-interpolated along the shoreline. It is in the web files from the 2026-11-14 run on; older files are skipped, and every plot starts at the first model ENT (an earlier `--start` is moved up to it). Nothing is recalculated here: model ENT, alpha and pair counts are read from the web files.

Alpha is fitted to the same ddPCR samples it is then compared with (the 30 days before each run), so the statistics are not fully independent of the data.

## Back-calculated alpha (from 2025-01-01, `plots/` only)

`make_ent_backcalc_csv.py` back-calculates alpha and model ENT for every day from 2025-01-01, so the comparison covers more than the issued period. Plots made with `--backcalc` have the same names as the issued ones (`ent_ddpcr_<start>_<end>.png`, `alpha_…`, `ent_components_…`; the back-calculated ones start 20250101 or 20260101) and go only to `plots/`; `plots_web/` stays on the issued values.

- Alpha of each daily (00 UTC) run = geometric mean of ddPCR ENT / day-1 dye over the 30 days before the run, each sample paired with the mean dye within ±3 h, at least 5 pairs (else 1.413e8), as `ent_alpha.py`.
- Differences from the website: the dye is the LV4 history-file shoreline dye (`station_dye01_dye02_day1/5.csv` in `../Dye_ddPCRENT`, from 2025-01-01; the web files only start 2025-04-12), and alpha is fitted at each beach's own ddPCR station instead of interpolated along the shoreline. Day 5 uses the alpha of the run 4 days earlier. ddPCR is today's cache, so late-reported samples count as on time.
- Check against the issued alpha, 2026-11-14 to 11-30 (back-calculated / issued): Silver Strand 0.98–1.02, Avenida Lunar 0.97–1.00, IB Pier 0.99–1.26 (median 1.03; its website point lies between stations).
- The first 6 runs (2025-01-01 to 01-06) have fewer than 5 pairs and use the constant alpha.

```bash
python make_ent_backcalc_csv.py
python plot_ent_ddpcr_range.py --backcalc --start 2025-01-01 --end today   # + scatter
python plot_alpha.py --backcalc --start 2025-01-01                          # alpha (issued alpha as open circles) + components
```

## Files

| File | What it does |
|---|---|
| `make_ent_csv.py` | Builds the model ENT and alpha CSVs in the cache from the web files in `/dataSIO/PFM_Simulations/Archive/web` that have `sites_Ent_dye`. |
| `plot_ent_ddpcr.py` | QC-website plot: past 2 weeks, month or year plus the next 5 days. Refreshes the ddPCR cache first unless `--no-update`. Holds the shared plotting code. |
| `plot_ent_ddpcr_range.py` | The same for any start and end dates, plus the scatter (`<name>_scatter.png`). |
| `plot_alpha.py` | Alpha plots for a window (default: from the first run with alpha to today): `alpha_<start>_<end>.png`, alpha of each run at the three beaches and the pairs behind each fit; `ent_components_<start>_<end>.png`, per beach model dye, model ENT, ddPCR ENT (top) and alpha with each sample's ddPCR/dye (bottom). |
| `plot_county_dye_ent.py` | SD County style plot (as `~/Python_files/DataForSDCounty/plot_county_dye_ent.py`): dye day 1/5 on the left axis (from 1e-7), Ent_dye day 1/5 and ddPCR on the right, r(dye) and r(Ent_dye) in the panel titles; default the past 40 days + 5 forecast days -> `plots/county_dye_ent_ddpcr_<start>_<end>.png`. `--backcalc`: back-calculated Ent_dye with the history-file dye, from 2025-01-01. |
| `plot_dye_ent_scatter.py` | 1x2 scatter, day 1, default the past 40 days: model dye vs ddPCR ENT (left; dye axis = ENT axis / 1.413e8, grey line = constant alpha, dye category bands) and model ENT (Ent_dye) vs ddPCR ENT (right; 1:1, ENT bands), the three beaches, r / bias / same category and the log-log fit. Ent_dye as `--fill-backcalc` (issued from 2026-11-14, back-calculated before) -> `plots/dye_ent_scatter_<start>_<end>.png`; `--start`, `--end`, `--duration`. |
| `make_plots_web.sh` | QC-website plots: updates the model ENT caches and the archive, then writes two 40-day plots (+ 5 forecast days) to `plots_web/` with fixed names (overwritten each run): `ENTdye_ddPCR_40days.png` (model ENT vs ddPCR) and `dye_ENTdye_ddPCR_40days.png` (SD County style dye + Ent_dye, `plot_county_dye_ent.py`). Both use `--fill-backcalc`: the issued model ENT from the 2026-11-14 run on and, before it, the back-calculated one from the archive (no line marks the switch), so they always cover 40 days. `--update` downloads new ddPCR first; `PYTHON=` picks the interpreter. Scatter, alpha and components plots are made by hand into `plots/`. |
| `make_ent_backcalc_csv.py` | Back-calculated alpha and model ENT from 2025-01-01 (see Back-calculated alpha). |
| `archive_ent_dye.py` | Append-only archive of hourly Ent_dye day 1/5 at the three beaches from 2025-01-01 (`sites_Ent_dye_archive.csv`): back-calculated before the first issued run (2026-11-14), issued after. Rows are never rewritten; each run appends the hours before the newest issued run. |
| `qc_paths.py` | Finds `../Dye_vs_ddPCRENT` (or the repo's `ddPCR_ENT`). |

## Running

```bash
./make_plots_web.sh                                       # 40-day plots -> plots_web/
python make_ent_csv.py                                   # new web files -> cache
python plot_ent_ddpcr.py                                 # plots/ent_ddpcr_<YYYYMMDD>_2weeks.png
python plot_ent_ddpcr.py --period month                  # 2weeks | month | year
python plot_ent_ddpcr_range.py --end today --duration 40 --out plots/ent_ddpcr_40day.png
python plot_ent_ddpcr_range.py                           # from the first model ENT to today, + scatter
python plot_alpha.py                                     # from the first model ENT: alpha + components
python plot_alpha.py --duration 14 --only components
```

In the components plot the dye axis (right) is the ENT axis divided by 1.413e8, so the blue dye line lies on the orange model ENT line when alpha is the constant value; the gap between them is alpha's departure from it.

## Plot

- One log axis, ENT copies/100 ml: time series fixed at 1.413e1–1.413e6 (higher peaks cut off; the dye axis of `plot_county_dye_ent.py` is the same axis / 1.413e8 = 1e-7–1e-2, so ENT 1413 lines up with dye 1e-5); scatter and components from 10¹ to 10⁶ or the decade above the largest value, for both the model and ddPCR. Bands: green < 1413, yellow 1413 to 1e5, red ≥ 1e5 (the website's `shoreline_risk_alpha`).
- Blue: day-1 model ENT (lead hours 1–24); dashed purple: day 5 (97–120). Dotted grey: now.
- Panel titles (day 1): Pearson r of log10(model) and log10(ddPCR), bias = mean log10(model/ddPCR), and the share of samples in the same risk band. Each sample is paired with the mean model ENT within ±3 h.
- Scatter: ddPCR on x, model on y, 1:1 line, least-squares log-log fit per beach and for all three.

## Cache

`/dataSIO/PFM_Simulations/cache/ModelENT_ddPCRENT/` (group `feddersen-lab`, group-writable, `HYDRO_QC_DATA` overrides the parent):

| File | Contents |
|---|---|
| `sites_Ent_day1_day5_<YYYYMMDDHH>.csv` | Hourly model ENT, `<site>_day1`, `<site>_day5`. UTC. Only the newest is kept. |
| `sites_Ent_backcalc_day1_day5.csv`, `sites_alpha_backcalc_runs.csv` | The back-calculation: hourly model ENT day 1/day 5 at the three beaches; per run alpha, pairs and status (ok / constant). |
| `sites_Ent_dye_archive.csv` | Archive (append-only) of hourly Ent_dye from 2025-01-01: `<site>_day1`, `<site>_day5` for IB_pier, SilverStrand, Coronado_AvLunar, and `source` (backcalc before 2026-11-14 01 UTC, issued from it). UTC. Written by `archive_ent_dye.py`; the 40-day website plots read the back-calculated part from it. |
| `sites_alpha_runs.csv` | Per run, from the web file: `alpha_status`, `alpha_<site>` (shoreline_alpha at the site), `alpha_<station>` and `n_<station>` (alpha_stations, alpha_stations_npairs) at EH-030, IB-068, IB-079. |

ddPCR comes from `../Dye_ddPCRENT/ddpcr_ent_recent.csv`; model dye in the components plot from `../Dye_ddPCRENT/sites_dye_tot_day1_day5_*.csv`.
