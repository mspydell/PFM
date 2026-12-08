#!/usr/bin/env python3
"""Back-calculated Ent calibration alpha and model ENT (day 1) for the PFM DA test run and the operational run.

Same recipe as ../../modelQC/ModelENT_vs_ddPCRENT/make_ent_backcalc_csv.py (its alpha_series is used):

  alpha(run) = 10 ** mean( log10 ENT - log10 dye )   over the ddPCR samples at the beach's station
               in the 30 days before the run, each paired with the mean day-1 dye within +-3 h;
               at least 5 pairs, otherwise the constant 1.413e8
  model ENT  = alpha x dye     (day 1 = that day's 00 UTC run)

  DA:  dye = da_station_dye.csv (DA cache, extract_da_dye.py), from 2026-10-19 only. Alpha uses DA dye
       only, so the window has fewer than 30 days of pairs until 2026-11-18 and the first runs use
       the constant alpha.
  ops: dye = station_dye01_dye02_day1.csv (Dye_ddPCRENT cache), full 30-day window, as the ops
       back-calculation.
Only day 1 (the DA dye cache holds records 0-23 of each DA run).

Output, in $HYDRO_QC_DATA/DA:
  da_Ent_backcalc_day1.csv          datetime_utc, <site>_ops, <site>_da (UTC, copies/100 ml)
  da_alpha_backcalc_runs.csv        run, alpha_<site>_<src>, n_<station>_<src>, status_<site>_<src>
"""
import os

import pandas as pd

import qc_paths  # noqa: F401  (puts ModelENT_vs_ddPCRENT and Dye_vs_ddPCRENT on sys.path)
from make_ent_backcalc_csv import DDPCR_CSV, SITES, WINDOW_DAYS, alpha_series, total_dye

CACHE_ROOT = os.environ.get("HYDRO_QC_DATA", "/dataSIO/PFM_Simulations/cache")
DA_CACHE = os.path.join(CACHE_ROOT, "DA")
DA_DYE = os.path.join(DA_CACHE, "da_station_dye.csv")
ENT_OUT = os.path.join(DA_CACHE, "da_Ent_backcalc_day1.csv")
ALPHA_OUT = os.path.join(DA_CACHE, "da_alpha_backcalc_runs.csv")
START = pd.Timestamp("2026-10-19")           # first DA run


def da_dye():
    d = pd.read_csv(DA_DYE, parse_dates=["time"], index_col="time")
    return pd.DataFrame({s: d[f"ptb_{st.replace('-', '')}"] + d[f"tjre_{st.replace('-', '')}"]
                         for s, st in SITES.items()})


def main():
    os.umask(0o002)
    ent = pd.read_csv(DDPCR_CSV, parse_dates=["time_utc"])
    ent = ent[ent["station"].isin(SITES.values()) & (ent["ent"] > 0)].dropna(subset=["time_utc"])
    ent = ent.sort_values("time_utc")
    dye = {"ops": total_dye(1), "da": da_dye()}
    last = min(dye["da"].index.max(), dye["ops"].index.max())
    runs = pd.date_range(START, last.normalize(), freq="D")
    res = pd.DataFrame(index=pd.date_range(START, last, freq="h"))
    run1 = res.index.normalize()
    alphas = []
    for src, d in dye.items():
        a = alpha_series(ent, d[d.index >= START - pd.Timedelta(days=WINDOW_DAYS)], runs)
        a.columns = [f"{c}_{src}" for c in a.columns]
        alphas.append(a)
        for site in SITES:
            res[f"{site}_{src}"] = d[site].reindex(res.index).to_numpy() * \
                a[f"alpha_{site}_{src}"].reindex(run1).to_numpy()
    a = pd.concat(alphas, axis=1)
    res.index.name = "datetime_utc"
    res.to_csv(ENT_OUT + ".tmp", date_format="%Y-%m-%d %H:%M", float_format="%.5g")
    os.replace(ENT_OUT + ".tmp", ENT_OUT)
    a.to_csv(ALPHA_OUT + ".tmp", date_format="%Y-%m-%d %H:%M", float_format="%.4g")
    os.replace(ALPHA_OUT + ".tmp", ALPHA_OUT)
    print("wrote", ENT_OUT, res.shape)
    print("wrote", ALPHA_OUT, len(a), "runs; constant alpha:",
          {f"{s}_{src}": int((a[f'status_{s}_{src}'] == 'constant').sum()) for s in SITES for src in dye})


if __name__ == "__main__":
    main()
