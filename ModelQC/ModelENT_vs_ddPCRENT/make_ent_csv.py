#!/usr/bin/env python3
"""Hourly CSV of the website's model-derived Enterococcus at the website sites, day 1 and day 5.

Model ENT = sites_Ent_dye in the web files (alpha x sites_dye_tot, copies/100 ml, from
web_util/ent_alpha.py). Only web files that carry it are read: from the 2026-11-14 run on.
Nothing is recalculated here.

day1 = lead hours 1-24, day5 = lead hours 97-120; if two runs cover the same hour the newer wins
(as make_forecast_csv.py in Dye_vs_ddPCRENT).

Output, in $HYDRO_QC_DATA/ModelENT_ddPCRENT (default /dataSIO/PFM_Simulations/cache/ModelENT_ddPCRENT):
  sites_Ent_day1_day5_<YYYYMMDDHH>.csv  datetime_utc, <site>_day1, <site>_day5 (UTC); named after the
                                        newest run, only the newest is kept
  sites_alpha_runs.csv                  per run: alpha_status, alpha_<site> (shoreline_alpha at the
                                        site's shoreline point), alpha_<station> and n_<station>
                                        (alpha_stations, alpha_stations_npairs) for the three ddPCR stations
"""
import glob
import os
import sys

import netCDF4 as nc
import numpy as np
import pandas as pd

NC_DIR = "/dataSIO/PFM_Simulations/Archive/web"
OUT_DIR = os.path.join(os.environ.get("HYDRO_QC_DATA", "/dataSIO/PFM_Simulations/cache"), "ModelENT_ddPCRENT")
OUT_PREFIX = os.path.join(OUT_DIR, "sites_Ent_day1_day5")
ALPHA_OUT = os.path.join(OUT_DIR, "sites_alpha_runs.csv")

EPOCH = pd.Timestamp("1999-01-01")
DAY1_HOURS = range(1, 25)
DAY5_HOURS = range(97, 121)
SITES = {                                        # as Dye_vs_ddPCRENT/make_forecast_csv.py
    "PlayasTijuana":    (32.51998, -117.12480),
    "IB_pier":          (32.58008, -117.13338),
    "SilverStrand":     (32.62492, -117.13978),
    "Coronado_AvLunar": (32.67415, -117.17386),
}
STATIONS = ("EH-030", "IB-068", "IB-079")        # ddPCR stations of the plotted beaches
TOL = 1e-3


def read(path):
    """(hourly DataFrame of the run, alpha record) or None if the file has no Ent."""
    with nc.Dataset(path) as d:
        if "sites_Ent_dye" not in d.variables:
            return None
        t = np.ma.filled(d["time"][:].astype(float), np.nan)
        ent = np.ma.filled(d["sites_Ent_dye"][:].astype(float), np.nan)
        slat, slon = np.asarray(d["sites_lat"][:]), np.asarray(d["sites_lon"][:])
        sh_lat = np.asarray(d["shoreline_lat"][:], float).ravel()
        sh_lon = np.asarray(d["shoreline_lon"][:], float).ravel()
        a_sh = np.ma.filled(d["shoreline_alpha"][:].astype(float), np.nan)
        st_names = [s.strip() for s in d.getncattr("alpha_stations").split(",")]
        st_alpha = np.ma.filled(d["alpha_stations"][:].astype(float), np.nan)
        st_n = np.asarray(d["alpha_stations_npairs"][:])
        status = d.getncattr("alpha_status") if "alpha_status" in d.ncattrs() else ""
    valid = (EPOCH + pd.to_timedelta(t, "D")).round("h")
    df = pd.DataFrame({"run": valid[0], "lead_hr": np.arange(len(t)), "valid": valid})
    rec = {"run": valid[0], "alpha_status": status}
    for s, (la, lo) in SITES.items():
        i = np.where((np.abs(slat - la) < TOL) & (np.abs(slon - lo) < TOL))[0]
        if len(i):
            df[s] = ent[:, i[0]]
            j = int(np.argmin((sh_lat - slat[i[0]]) ** 2 + (sh_lon - slon[i[0]]) ** 2))   # as web_functions.py
            rec[f"alpha_{s}"] = a_sh[j]
        else:
            df[s] = np.nan
            rec[f"alpha_{s}"] = np.nan
    for st in STATIONS:
        k = st_names.index(st) if st in st_names else None
        rec[f"alpha_{st}"] = st_alpha[k] if k is not None else np.nan
        rec[f"n_{st}"] = int(st_n[k]) if k is not None else 0
    return df[df["lead_hr"].isin(set(DAY1_HOURS) | set(DAY5_HOURS))], rec


def main():
    os.umask(0o002)
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, alphas, n_skip = [], [], 0
    for f in sorted(glob.glob(os.path.join(NC_DIR, "web_data_*.nc"))):
        try:
            r = read(f)
        except Exception as e:                    # e.g. file still being written
            print("skip", os.path.basename(f), e, file=sys.stderr)
            continue
        if r is None:
            n_skip += 1
            continue
        rows.append(r[0])
        alphas.append(r[1])
    if not rows:
        raise SystemExit("no web file has sites_Ent_dye")
    print(f"read {len(rows)} web files with Ent ({n_skip} older files without it skipped)")

    cache = pd.concat(rows, ignore_index=True).sort_values("run", kind="stable")
    sites = list(SITES)
    out = []
    for label, hours in (("day1", DAY1_HOURS), ("day5", DAY5_HOURS)):
        sub = cache[cache["lead_hr"].isin(hours)].drop_duplicates("valid", keep="last").set_index("valid")
        out.append(sub[sites].add_suffix(f"_{label}"))
    res = pd.concat(out, axis=1, sort=True)
    res = res.reindex(pd.date_range(res.index.min(), res.index.max(), freq="h"))
    res.index.name = "datetime_utc"
    res = res[[f"{s}_{l}" for s in sites for l in ("day1", "day5")]]

    last_run = cache["run"].max()
    out_csv = f"{OUT_PREFIX}_{last_run:%Y%m%d%H}.csv"
    res.to_csv(out_csv + ".tmp", date_format="%Y-%m-%d %H:%M", float_format="%.5g")
    os.replace(out_csv + ".tmp", out_csv)
    print("wrote", out_csv, res.shape)
    for old in glob.glob(f"{OUT_PREFIX}_??????????.csv"):
        if old != out_csv:
            os.remove(old)

    a = pd.DataFrame(alphas).sort_values("run")
    a.to_csv(ALPHA_OUT + ".tmp", index=False, date_format="%Y-%m-%d %H:%M", float_format="%.4g")
    os.replace(ALPHA_OUT + ".tmp", ALPHA_OUT)
    print("wrote", ALPHA_OUT, len(a), "runs")


if __name__ == "__main__":
    main()
