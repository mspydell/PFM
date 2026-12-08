#!/usr/bin/env python3
"""SD County style time series for PFM DA vs operational: dye and Ent_dye (day 1) vs ddPCR Enterococcus.

Same layout as ~/Python_files/DataForSDCounty/plot_county_dye_ent.py (Imperial Beach Pier, Silver Strand,
Avenida Lunar), with the operational run solid and the DA run dashed (instead of day 1 / day 5; the DA cache
has day 1 only):
  left axis  total dye (log, 1e-7..1e-2) with green/yellow/red bands; blue: day-1 dye
  right axis ENT (copies/100 ml): ddPCR samples (red > 1413, else black) and orange: day-1 Ent_dye =
             back-calculated alpha x dye, each run with its own alpha (make_da_ent_csv.py)
Panel titles: Pearson r of log10(day-1 model) with log10(ddPCR), each sample paired with the mean model value
within +-3 h, for ops and DA dye and Ent_dye.

Data (caches, not refreshed here; run ../Dye_vs_ddPCRENT/extract_da_dye.py and make_da_ent_csv.py first):
  ops dye /dataSIO/PFM_Simulations/cache/Dye_ddPCRENT/station_dye01_dye02_day1.csv
  DA dye  /dataSIO/PFM_Simulations/cache/DA/da_station_dye.csv
  Ent_dye /dataSIO/PFM_Simulations/cache/DA/da_Ent_backcalc_day1.csv
  ddPCR   /dataSIO/PFM_Simulations/cache/Dye_ddPCRENT/ddpcr_ent_recent.csv

Usage:
  python plot_da_county_dye_ent.py                                  # past 40 days to today
  python plot_da_county_dye_ent.py --end today --duration 14
  python plot_da_county_dye_ent.py --start 2026-10-19 --end 2026-11-30
Output: plots/da_county_dye_ent_ddpcr_<start>_<end>.png (or --out PATH).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import qc_paths  # noqa: F401,E402
from plot_dye_ddpcr import (DYE_HI, ENT_THRESHOLD, PAIR_HOURS, SITES, TZ, Y0, Y1, Y2, Y3,  # noqa: E402
                            auto_ticks, dye_ent_corr, load_ddpcr)
from make_ent_backcalc_csv import total_dye  # noqa: E402
from make_da_ent_csv import ENT_OUT, START, da_dye  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DYE_LO = 1e-7                                    # as the County plot: 5 decades
ENT_LO, ENT_HI = DYE_LO * ENT_THRESHOLD / Y1, DYE_HI * ENT_THRESHOLD / Y1
DEFAULT_DAYS = 40
C_DYE, C_ENT = "tab:blue", "tab:orange"
RUNS = {"ops": ("Ops", "-"), "da": ("DA", "--")}
SITES = dict(SITES)
SITES["Coronado_AvLunar"] = ("Avenida Lunar", "IB-079")   # County name of the beach


def load(t0, t1):
    """dye and Ent_dye with columns <site>_<src> (tz-aware UTC index), and the ddPCR samples."""
    dye = pd.concat({src: d for src, d in (("ops", total_dye(1)), ("da", da_dye()))}, axis=1)
    dye.columns = [f"{site}_{src}" for src, site in dye.columns]
    dye.index = dye.index.tz_localize("UTC")
    ent = pd.read_csv(ENT_OUT, parse_dates=["datetime_utc"], index_col="datetime_utc")
    ent.index = ent.index.tz_localize("UTC")
    return dye.loc[t0:t1], ent.loc[t0:t1], load_ddpcr(t0, min(t1, pd.Timestamp.now(TZ)))


def r_text(model, e, col, name):
    r, n = dye_ent_corr(model, e, col)
    return f"{name} {r:.2f}" if np.isfinite(r) else "", n


def plot_window(t0, t1, out_path, title, note=True):
    locator, tick_fmt = auto_ticks((t1 - t0).days)
    if (t1 - t0).days > 20:                  # weekly labels (Mondays) and daily ticks, not crowded
        locator, tick_fmt = mdates.WeekdayLocator(byweekday=mdates.MO, tz=TZ), "%b %d"
    dye, ent, obs = load(t0, t1)
    ms = 1.0 if (t1 - t0).days <= 31 else 0.35

    fig, axes = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True)
    for ax, (site, (site_name, station)) in zip(axes, SITES.items()):
        ax.axhspan(Y0, Y1, color="green", alpha=0.2, lw=0)
        ax.axhspan(Y1, Y2, color="yellow", alpha=0.3, lw=0)
        ax.axhspan(Y2, Y3, color="red", alpha=0.2, lw=0)
        axr = ax.twinx()
        e = obs[obs["station"] == station]
        rs, n = [], 0
        for src, (lab, ls) in RUNS.items():
            ax.plot(dye.index, dye[f"{site}_{src}"], color=C_DYE, lw=1.5, ls=ls, label=f"{lab} dye day 1")
            axr.plot(ent.index, ent[f"{site}_{src}"], color=C_ENT, lw=1.5, ls=ls, label=f"{lab} Ent_dye day 1")
            for model, kind in ((dye, "dye"), (ent, "Ent_dye")):
                s, n = r_text(model, e, f"{site}_{src}", f"{lab} {kind}")
                rs.append(s)
        ax.set_yscale("log")
        ax.set_ylim(DYE_LO, DYE_HI)
        ax.set_ylabel("Total dye")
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
        rs = [s for s in rs if s]
        ax.set_title(site_name, loc="left", fontsize=11)
        if rs:
            ax.set_title("r: " + ", ".join(rs) + f" (n={n})", loc="right", fontsize=8.5)

    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 0.965), fontsize=8, ncol=6,
               frameon=False)
    has = dye.dropna(how="all").index
    axes[-1].set_xlim(t0, min(t1, has.max().tz_convert(TZ).ceil("D")) if len(has) else t1)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_minor_locator(mdates.DayLocator(tz=TZ))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter(tick_fmt, tz=TZ))
    axes[-1].set_xlabel("Date (Pacific time, PDT/PST)")
    fig.suptitle(title)
    if note:
        fig.text(0.01, 0.005, "Solid: operational Day 1; dashed: PFM DA (day 1). Ent_dye = alpha x dye, alpha back-calculated "
                 "for each run from its own dye (30-day geometric mean of ddPCR/dye; DA from DA dye only,\nconstant "
                 "1.413e8 for the runs of Oct 19-23). r: Pearson correlation of log10(day-1 model) and log10(ddPCR ENT); "
                 f"each sample paired with the mean model value within ±{PAIR_HOURS} h.", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("wrote", out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", help="Start date YYYY-MM-DD (Pacific); not with --duration")
    p.add_argument("--end", default="today", help="End date YYYY-MM-DD or 'today', inclusive (default today)")
    p.add_argument("--duration", type=int, help=f"Days to plot, ending on --end (default {DEFAULT_DAYS} unless --start)")
    p.add_argument("--no-note", action="store_true", help="No footnote (QC website)")
    p.add_argument("--out", help="Output PNG (default: plots/da_county_dye_ent_ddpcr_<start>_<end>.png)")
    args = p.parse_args()
    end = pd.Timestamp.now(TZ).tz_localize(None).normalize() if args.end == "today" else pd.Timestamp(args.end)
    if args.duration is None and not args.start:
        args.duration = DEFAULT_DAYS
    if args.duration is not None:
        if args.start:
            p.error("use --start or --duration, not both")
        start = end - pd.Timedelta(days=args.duration - 1)
    else:
        start = pd.Timestamp(args.start)
    start = max(start, START)                    # no DA before its first run
    t0, t1 = start.tz_localize(TZ), (end + pd.Timedelta(days=1)).tz_localize(TZ)
    if t1 <= t0:
        p.error("--end must be on or after --start")
    out = args.out or os.path.join(HERE, "plots", f"da_county_dye_ent_ddpcr_{start:%Y%m%d}_{end:%Y%m%d}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    plot_window(t0, t1, out, f"PFM operational vs DA dye and Ent_dye (day 1) vs ddPCR Enterococcus — "
                             f"{start:%Y-%m-%d} to {end:%Y-%m-%d}", note=not args.no_note)


if __name__ == "__main__":
    main()
