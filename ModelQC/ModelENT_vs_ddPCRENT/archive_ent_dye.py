#!/usr/bin/env python3
"""Archive of hourly model Ent_dye (day 1 / day 5) at the three beaches from 2025-01-01, append-only.

  before the first issued run (2026-11-14 00 UTC): back-calculated Ent_dye (make_ent_backcalc_csv.py),
                                                  source = backcalc, frozen when first archived
  from it on: the issued Ent_dye (website sites_Ent_dye, make_ent_csv.py), source = issued

Rows already in the archive are never changed; each run only appends the new hours before the newest
issued run's start time (their day-1 and day-5 values are final by then). Run make_ent_csv.py and
make_ent_backcalc_csv.py first (make_plots_web.sh does).

Output: $HYDRO_QC_DATA/ModelENT_ddPCRENT/sites_Ent_dye_archive.csv
        datetime_utc, <site>_day1, <site>_day5 (copies/100 ml) for IB_pier, SilverStrand, Coronado_AvLunar, source
"""
import glob
import os

import pandas as pd

CACHE = os.path.join(os.environ.get("HYDRO_QC_DATA", "/dataSIO/PFM_Simulations/cache"), "ModelENT_ddPCRENT")
ISSUED_GLOB = os.path.join(CACHE, "sites_Ent_day1_day5_??????????.csv")
BACKCALC_CSV = os.path.join(CACHE, "sites_Ent_backcalc_day1_day5.csv")
ARCHIVE = os.path.join(CACHE, "sites_Ent_dye_archive.csv")
COLS = [f"{s}_day{d}" for s in ("IB_pier", "SilverStrand", "Coronado_AvLunar") for d in (1, 5)]


def read(path):
    return pd.read_csv(path, parse_dates=["datetime_utc"], index_col="datetime_utc")


def main():
    os.umask(0o002)
    issued_path = max(glob.glob(ISSUED_GLOB))
    run = pd.to_datetime(os.path.basename(issued_path)[-14:-4], format="%Y%m%d%H")   # newest issued run
    issued = read(issued_path)[COLS]
    first_issued = issued.index.min()
    back = read(BACKCALC_CSV)[COLS]
    new = pd.concat([back[back.index < first_issued].assign(source="backcalc"),
                     issued.assign(source="issued")])
    new = new[new.index < run]                                    # only hours whose values are final
    new.index.name = "datetime_utc"

    if os.path.exists(ARCHIVE):
        last = read(ARCHIVE).index.max()
        new = new[new.index > last]
        if new.empty:
            print("archive up to date:", last)
            return
        new.to_csv(ARCHIVE, mode="a", header=False, date_format="%Y-%m-%d %H:%M", float_format="%.5g")
        print(f"appended {len(new)} hours to {ARCHIVE} ({new.index.min()} .. {new.index.max()})")
    else:
        new.to_csv(ARCHIVE + ".tmp", date_format="%Y-%m-%d %H:%M", float_format="%.5g")
        os.replace(ARCHIVE + ".tmp", ARCHIVE)
        print(f"wrote {ARCHIVE}: {len(new)} hours, {new.index.min()} .. {new.index.max()}, "
              f"{(new['source'] == 'backcalc').sum()} back-calculated, {(new['source'] == 'issued').sum()} issued")


if __name__ == "__main__":
    main()
