#!/usr/bin/env python3
"""Back-calculation of the Ent calibration alpha and model ENT at the three beaches, from 2025-01-01.

The website's Ent-calibrated dye (web_util/ent_alpha.py) starts with the 2026-11-14 run. This
back-calculates it for every day before (and after, for comparison) with the same recipe:

  alpha(run) = 10 ** mean( log10 ENT - log10 dye )   over the ddPCR samples at the beach's station
               in the 30 days before the run, each paired with the mean day-1 dye within +-3 h;
               at least 5 pairs, otherwise the constant 1.413e8 (1413 <-> dye 1e-5)
  model ENT  = alpha x dye

Differences from the website:
  - dye is the LV4 history-file shoreline dye (dye_01 + dye_02) of Dye_vs_ddPCRENT's cache
    (station_dye01_dye02_day1/5.csv, from 2025-01-01), not the web files' sites_dye_tot (which
    start 2025-04-12); the two agree closely (log r 0.975-0.995).
  - alpha is fitted at each beach's own ddPCR station (EH-030, IB-068, IB-079), not interpolated
    along the shoreline between all fitted stations.
  - one run per day at 00 UTC: day 1 = that day's alpha x day-1 dye; day 5 = alpha of the run 4 days
    earlier x day-5 dye.
  - ddPCR is today's cache, so samples reported late count as if they had been on time.

Output, in $HYDRO_QC_DATA/ModelENT_ddPCRENT:
  sites_Ent_backcalc_day1_day5.csv   datetime_utc, <site>_day1, <site>_day5 (UTC)
  sites_alpha_backcalc_runs.csv      run, alpha_<site>, n_<station>, status_<site> (ok | constant)
"""
import os

import numpy as np
import pandas as pd

CACHE_ROOT = os.environ.get("HYDRO_QC_DATA", "/dataSIO/PFM_Simulations/cache")
DYE_DIR = os.path.join(CACHE_ROOT, "Dye_ddPCRENT")
DDPCR_CSV = os.path.join(DYE_DIR, "ddpcr_ent_recent.csv")
OUT_DIR = os.path.join(CACHE_ROOT, "ModelENT_ddPCRENT")
ENT_OUT = os.path.join(OUT_DIR, "sites_Ent_backcalc_day1_day5.csv")
ALPHA_OUT = os.path.join(OUT_DIR, "sites_alpha_backcalc_runs.csv")

SITES = {"IB_pier": "EH-030", "SilverStrand": "IB-068", "Coronado_AvLunar": "IB-079"}
WINDOW_DAYS = 30                 # as ent_alpha.py
PAIR_HOURS = 3
MIN_PAIRS = 5
ALPHA0 = 1413.0 / 1.0e-5
START = pd.Timestamp("2025-01-01")
DAY5_LAG = pd.Timedelta(days=4)  # day-5 hours come from the run 4 days earlier


def total_dye(day):
    d = pd.read_csv(os.path.join(DYE_DIR, f"station_dye01_dye02_day{day}.csv"), parse_dates=["time"],
                    index_col="time")
    return pd.DataFrame({s: d[f"ptb_{s}"] + d[f"tjre_{s}"] for s in SITES})


def alpha_series(ent, dye1, runs):
    """DataFrame indexed by run: alpha_<site>, n_<station>, status_<site>."""
    hw = np.timedelta64(PAIR_HOURS, "h")
    out = pd.DataFrame(index=runs)
    for site, st in SITES.items():
        e = ent[ent["station"] == st]
        ds = dye1[site].dropna()
        ds = ds[ds > 0]
        td, vd = ds.index.to_numpy(), ds.to_numpy()
        ts = e["time_utc"].to_numpy()
        lo, hi = np.searchsorted(td, ts - hw, "left"), np.searchsorted(td, ts + hw, "right")
        dye_at = np.array([vd[a:b].mean() if b > a else np.nan for a, b in zip(lo, hi)])
        lr = np.log10(e["ent"].to_numpy()) - np.log10(dye_at)        # log10(ENT/dye) of each sample
        a, n = [], []
        for run in runs:
            ok = (ts >= np.datetime64(run - pd.Timedelta(days=WINDOW_DAYS))) & (ts < np.datetime64(run)) \
                & np.isfinite(lr)
            n.append(int(ok.sum()))
            a.append(10 ** lr[ok].mean() if ok.sum() >= MIN_PAIRS else ALPHA0)
        out[f"alpha_{site}"] = a
        out[f"n_{st}"] = n
        out[f"status_{site}"] = np.where(np.array(n) >= MIN_PAIRS, "ok", "constant")
    out.index.name = "run"
    return out


def main():
    os.umask(0o002)
    ent = pd.read_csv(DDPCR_CSV, parse_dates=["time_utc"])
    ent = ent[ent["station"].isin(SITES.values()) & (ent["ent"] > 0)].dropna(subset=["time_utc"])
    ent = ent.sort_values("time_utc")
    dye1, dye5 = total_dye(1), total_dye(5)
    last = max(dye1.index.max(), dye5.index.max())
    runs = pd.date_range(START, last.normalize(), freq="D")
    a = alpha_series(ent, dye1[dye1.index >= START - pd.Timedelta(days=WINDOW_DAYS)], runs)

    res = pd.DataFrame(index=pd.date_range(START, last, freq="h"))
    run1 = res.index.normalize()                                   # day 1: that day's 00 UTC run
    run5 = (res.index - DAY5_LAG).normalize()                      # day 5: the run 4 days earlier
    for site in SITES:
        al = a[f"alpha_{site}"]
        res[f"{site}_day1"] = dye1[site].reindex(res.index).to_numpy() * al.reindex(run1).to_numpy()
        res[f"{site}_day5"] = dye5[site].reindex(res.index).to_numpy() * al.reindex(run5).to_numpy()
    res.index.name = "datetime_utc"
    res.to_csv(ENT_OUT + ".tmp", date_format="%Y-%m-%d %H:%M", float_format="%.5g")
    os.replace(ENT_OUT + ".tmp", ENT_OUT)
    a.to_csv(ALPHA_OUT + ".tmp", date_format="%Y-%m-%d %H:%M", float_format="%.4g")
    os.replace(ALPHA_OUT + ".tmp", ALPHA_OUT)
    print("wrote", ENT_OUT, res.shape)
    print("wrote", ALPHA_OUT, len(a), "runs;",
          {s: int((a[f'status_{s}'] == 'constant').sum()) for s in SITES}, "constant")


if __name__ == "__main__":
    main()
