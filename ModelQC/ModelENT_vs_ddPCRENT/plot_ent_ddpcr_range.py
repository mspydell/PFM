#!/usr/bin/env python3
"""3-panel PFM model ENT (day1/day5) vs ddPCR Enterococcus plot for any start/end date, plus its scatter.

Same options as Dye_vs_ddPCRENT/plot_dye_ddpcr_range.py. Dates are Pacific local days, both inclusive.
  python plot_ent_ddpcr_range.py                     # from the first model ENT (2026-11-14 run) to today
  python plot_ent_ddpcr_range.py --end today --duration 40 --out plots/ent_ddpcr_40day.png
--end takes a date or 'today'; --duration N plots the N days ending on --end (not with --start).
With --end today the plot also shows the next 5 days of forecast.
Output: plots/ent_ddpcr_<start>_<end>.png (or --out PATH) and <name>_scatter.png next to it.
Run make_ent_csv.py first for the newest forecast; --update downloads new ddPCR samples first.
"""
import argparse
import os

import pandas as pd

from plot_ent_ddpcr import (FUTURE_DAYS, PLOT_DIR, SRC, TZ, first_date, plot_scatter, plot_window, use_backcalc,
                            use_fill_backcalc)

START = None   # default: the first day with model ENT (2026-11-14 run)
END = "today"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", help="Start date YYYY-MM-DD (Pacific, default: first day with model ENT); not with --duration")
    p.add_argument("--end", default=END, help=f"End date YYYY-MM-DD or 'today', inclusive (default {END})")
    p.add_argument("--duration", type=int, help="Number of days to plot, ending on --end (both days included)")
    p.add_argument("--out", help="Output PNG path (default: plots/ent_ddpcr_<start>_<end>.png)")
    p.add_argument("--update", action="store_true", help="Download new ddPCR samples into the cache first")
    p.add_argument("--fill-backcalc", action="store_true",
                   help="Issued model ENT, and the back-calculated one before the first issued run (2026-11-14)")
    p.add_argument("--no-scatter", action="store_true", help="Time series only, no scatter plot")
    p.add_argument("--backcalc", action="store_true",
                   help="Back-calculated model ENT from 2025-01-01 (plots/ent_ddpcr_*.png)")
    args = p.parse_args()
    if args.backcalc:
        use_backcalc()
    elif args.fill_backcalc:
        use_fill_backcalc()
    if args.update:
        from update_cache import update_ddpcr
        os.umask(0o002)
        update_ddpcr()

    end = pd.Timestamp.now(TZ).tz_localize(None).normalize() if args.end == "today" else pd.Timestamp(args.end)
    if args.duration is not None:
        if args.start:
            p.error("use --start or --duration, not both")
        if args.duration < 1:
            p.error("--duration must be at least 1 day")
        start = end - pd.Timedelta(days=args.duration - 1)
    else:
        start = pd.Timestamp(args.start or START or first_date())
    start = max(start, first_date())          # no model ENT before its first day
    start, end = start.tz_localize(TZ), end.tz_localize(TZ)
    if end < start:
        p.error("--end must be on or after --start")
    t1 = end + pd.Timedelta(days=1)
    ahead = f", and the {FUTURE_DAYS}-day forecast" if args.end == "today" else ""
    if ahead:
        t1 += pd.Timedelta(days=FUTURE_DAYS)

    out_path = args.out or os.path.join(PLOT_DIR, f"{SRC['prefix']}ent_ddpcr_{start:%Y%m%d}_{end:%Y%m%d}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plot_window(start, t1, out_path,
                f"PFM model ENT forecast vs ddPCR Enterococcus — {start:%Y-%m-%d} to {end:%Y-%m-%d}{ahead}")
    if not args.no_scatter:
        plot_scatter(start, t1, os.path.splitext(out_path)[0] + "_scatter.png",
                     f"PFM model ENT vs ddPCR Enterococcus, scatter — {start:%Y-%m-%d} to {end:%Y-%m-%d}")


if __name__ == "__main__":
    main()
