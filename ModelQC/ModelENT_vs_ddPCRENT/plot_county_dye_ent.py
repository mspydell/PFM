#!/usr/bin/env python3
"""SD County style time series: PFM dye and model Ent_dye (day 1 / day 5) vs ddPCR Enterococcus.

Same plot as ~/Python_files/DataForSDCounty/plot_county_dye_ent.py (Imperial Beach Pier, Silver Strand,
Avenida Lunar):
  left axis  total dye (log, ENT axis / 1.413e8, ~1e-7..1e-2) with green/yellow/red bands; blue day-1 dye, dashed blue day-5 dye
  right axis ENT (copies/100 ml, same limits as ent_ddpcr_*.png): ddPCR samples (red > 1413, else black) and the model Ent_dye = alpha x dye,
             orange day 1 and dashed orange day 5
Panel titles: Pearson r of log10(day-1 dye) and of log10(day-1 Ent_dye) with log10(ddPCR), each sample paired
with the mean model value within +-3 h.

Default: the issued Ent_dye (website sites_Ent_dye, from the 2026-11-14 run on; earlier dates have dye only)
with the website dye (sites_dye_tot). --backcalc: the back-calculated Ent_dye of make_ent_backcalc_csv.py
(from 2025-01-01) with the history-file dye it was fitted to. --fill-backcalc: the issued Ent_dye, and before the
first issued run the back-calculated one; dye stays the website dye.

Data (caches, not refreshed here; run make_ent_csv.py / make_ent_backcalc_csv.py first):
  dye     Dye_ddPCRENT/sites_dye_tot_day1_day5_<run>.csv  (--backcalc: station_dye01_dye02_day1/5.csv)
  Ent_dye ModelENT_ddPCRENT/sites_Ent_day1_day5_<run>.csv (--backcalc: sites_Ent_backcalc_day1_day5.csv)
  ddPCR   Dye_ddPCRENT/ddpcr_ent_recent.csv (--update downloads new samples first)

Usage:
  python plot_county_dye_ent.py                                  # past 40 days to today + 5 forecast days
  python plot_county_dye_ent.py --end today --duration 14
  python plot_county_dye_ent.py --backcalc --start 2026-01-01 --end 2026-11-30
Output: plots/county_dye_ent_ddpcr_<start>_<end>.png (or --out PATH).
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import qc_paths  # noqa: F401,E402  (puts Dye_vs_ddPCRENT on sys.path)
from plot_dye_ddpcr import (DYE_CSV_GLOB, ENT_THRESHOLD, FUTURE_DAYS, PAIR_HOURS,  # noqa: E402
                            SITES, TZ, Y0, Y1, Y2, auto_ticks, dye_ent_corr, load_ddpcr)
from plot_ent_ddpcr import (PLOT_DIR, SRC, TS_DECADES, ent_lims, first_date, read_model,  # noqa: E402
                            use_backcalc, use_fill_backcalc)

# ENT axis as ent_ddpcr_*.png (ent_lims of the same Ent_dye + ddPCR, fixed 1.413e1..1.413e6, higher peaks
# cut off); the dye axis is the ENT axis / ALPHA0 = 1e-7..1e-2, so ENT 1413 lines up with dye 1e-5
ALPHA0 = ENT_THRESHOLD / Y1
DEFAULT_DAYS = 40
C_ENT = "tab:orange"
SITES = dict(SITES)
SITES["Coronado_AvLunar"] = ("Avenida Lunar", "IB-079")   # County name of the beach
HIS_DYE = os.path.join(os.path.dirname(DYE_CSV_GLOB), "station_dye01_dye02_day{}.csv")


def load(t0, t1):
    """(dye, Ent_dye, ddPCR) of t0..t1; dye and Ent_dye with columns <site>_day1, <site>_day5, UTC index."""
    if SRC["name"] == "backcalc":                 # the history-file dye the back-calculation used
        dye = pd.DataFrame()
        for d in (1, 5):
            h = pd.read_csv(HIS_DYE.format(d), parse_dates=["time"], index_col="time")
            for s in SITES:
                dye[f"{s}_day{d}"] = h[f"ptb_{s}"] + h[f"tjre_{s}"]
    else:
        f = max(glob.glob(DYE_CSV_GLOB))
        print("reading", os.path.basename(f))
        dye = pd.read_csv(f, parse_dates=["datetime_utc"], index_col="datetime_utc")
    dye.index = dye.index.tz_localize("UTC")
    if glob.glob(SRC["ent_csv"]):
        ent = read_model().loc[t0:t1]
    else:
        print("no Ent_dye cache file; plotting without Ent_dye", file=sys.stderr)
        ent = pd.DataFrame()
    return dye.loc[t0:t1], ent, load_ddpcr(t0, min(t1, pd.Timestamp.now(TZ)))


def r_text(model, e, col, name):
    r, n = dye_ent_corr(model, e, col) if col in model else (np.nan, 0)
    return f"r({name}) = {r:.2f} (n={n})" if np.isfinite(r) else ""


def plot_window(t0, t1, out_path, title):
    locator, tick_fmt = auto_ticks((t1 - t0).days)
    now = pd.Timestamp.now(TZ)
    dye, ent, obs = load(t0, t1)
    ms = 1.0 if (t1 - t0).days <= 31 else 0.35
    # same ENT limits as ent_ddpcr_*.png: from Ent_dye and ddPCR, both from the first model ENT on
    t_ent = max(t0, first_date().tz_localize(TZ))
    cols = [f"{p}_day{d}" for p in SITES for d in (1, 5)]
    ENT_LO, ENT_HI = ent_lims(ent[cols] if not ent.empty else ent, obs.loc[obs["station"].isin([s for _, s in SITES.values()])
                                           & (obs["time"] >= t_ent), "value"], decades=TS_DECADES)
    DYE_LO, DYE_HI = ENT_LO / ALPHA0, ENT_HI / ALPHA0

    fig, axes = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True)
    for ax, (prefix, (site_name, station)) in zip(axes, SITES.items()):
        ax.axhspan(Y0, Y1, color="green", alpha=0.2, lw=0)
        ax.axhspan(Y1, Y2, color="yellow", alpha=0.3, lw=0)
        ax.axhspan(Y2, 1.0, color="red", alpha=0.2, lw=0)
        ax.plot(dye.index, dye[f"{prefix}_day1"], color="tab:blue", lw=1.5, label="Dye day 1")
        ax.plot(dye.index, dye[f"{prefix}_day5"], color="tab:blue", lw=1.5, ls="--", label="Dye day 5")
        ax.axvline(now, color="gray", lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(DYE_LO, DYE_HI)
        ax.set_ylabel("Total dye")

        axr = ax.twinx()
        if not ent.empty:
            axr.plot(ent.index, ent[f"{prefix}_day1"], color=C_ENT, lw=1.5, label="Ent_dye day 1")
            axr.plot(ent.index, ent[f"{prefix}_day5"], color=C_ENT, lw=1.5, ls="--", label="Ent_dye day 5")
        e = obs[obs["station"] == station]
        hi, lo = e[e["value"] > ENT_THRESHOLD], e[e["value"] <= ENT_THRESHOLD]
        axr.scatter(lo["time"], lo["value"], s=25 * ms, c="black", zorder=3, label=f"ddPCR ENT ≤ {ENT_THRESHOLD}")
        axr.scatter(hi["time"], hi["value"], s=70 * ms, c="red", edgecolors="black", linewidths=0.8 * ms,
                    zorder=4, label=f"ddPCR ENT > {ENT_THRESHOLD}")
        axr.axhline(ENT_THRESHOLD, color="red", lw=0.8, ls=":")
        axr.text(0.995, ENT_THRESHOLD, f"ddPCR ENT = {ENT_THRESHOLD}", color="red", fontsize=8,
                 va="bottom", ha="right", zorder=5, transform=axr.get_yaxis_transform())
        axr.set_yscale("log")
        axr.set_ylim(ENT_LO, ENT_HI)
        axr.set_ylabel("ENT (copies/100 ml)")

        rs = [s for s in (r_text(dye, e, f"{prefix}_day1", "dye"),
                          r_text(ent, e, f"{prefix}_day1", "Ent_dye")) if s]
        ax.set_title(f"{site_name} ({station})" + (", " + ", ".join(rs) if rs else ""), loc="left", fontsize=11)

    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 0.965), fontsize=8, ncol=6,
               frameon=False)
    has = dye.dropna(how="all").index
    xmax = min(t1, has.max().tz_convert(TZ).ceil("D")) if len(has) else t1
    axes[-1].set_xlim(t0, max(xmax, min(t1, now)))
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter(tick_fmt, tz=TZ))
    axes[-1].set_xlabel("Date (Pacific time, PDT/PST)")
    fig.suptitle(SRC["title"] + title, fontsize=11 if SRC["title"] else None)
    what = {"issued": "website model ENT = alpha x dye (alpha: 30-day fit to ddPCR), from the 2026-11-14 run on",
            "backcalc": "alpha x history-file dye, alpha back-calculated (make_ent_backcalc_csv.py), from 2025-01-01",
            "fill": "website model ENT = alpha x dye (alpha: 30-day fit to ddPCR) from the 2026-11-14 run on; before "
                    "it alpha back-calculated\nat each beach's ddPCR station x history-file "
                    "dye (make_ent_backcalc_csv.py)"}[SRC["name"]]
    fig.text(0.01, 0.005, f"Ent_dye: {what}. Grey dotted line: now; model after it is forecast.\nr: Pearson "
             f"correlation of log10(day-1 model) and log10(ddPCR ENT); each sample paired with the mean model value "
             f"within ±{PAIR_HOURS} h, past samples in the window.", fontsize=8)
    fig.tight_layout(rect=(0, 0.035 if SRC["name"] == "fill" else 0.025, 1, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("wrote", out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", help="Start date YYYY-MM-DD (Pacific); not with --duration")
    p.add_argument("--end", default="today", help="End date YYYY-MM-DD or 'today', inclusive (default today)")
    p.add_argument("--duration", type=int, help=f"Days to plot, ending on --end (default {DEFAULT_DAYS} unless --start)")
    p.add_argument("--out", help="Output PNG (default: plots/county_dye_ent_ddpcr_<start>_<end>.png)")
    p.add_argument("--update", action="store_true", help="Download new ddPCR samples into the cache first")
    p.add_argument("--backcalc", action="store_true", help="Back-calculated Ent_dye from 2025-01-01")
    p.add_argument("--fill-backcalc", action="store_true",
                   help="Issued Ent_dye, and the back-calculated one before the first issued run (2026-11-14)")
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
    if args.duration is None and not args.start:
        args.duration = DEFAULT_DAYS
    if args.duration is not None:
        if args.start:
            p.error("use --start or --duration, not both")
        start = end - pd.Timedelta(days=args.duration - 1)
    else:
        start = pd.Timestamp(args.start)
    start, end = start.tz_localize(TZ), end.tz_localize(TZ)
    if end < start:
        p.error("--end must be on or after --start")
    t1 = end + pd.Timedelta(days=1)
    ahead = f", and the {FUTURE_DAYS}-day forecast" if args.end == "today" else ""
    if ahead:
        t1 += pd.Timedelta(days=FUTURE_DAYS)

    out = args.out or os.path.join(PLOT_DIR, f"county_dye_ent_ddpcr_{start:%Y%m%d}_{end:%Y%m%d}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    plot_window(start, t1, out, f"PFM dye and Ent_dye forecast vs ddPCR Enterococcus — "
                                f"{start:%Y-%m-%d} to {end:%Y-%m-%d}{ahead}")


if __name__ == "__main__":
    main()
