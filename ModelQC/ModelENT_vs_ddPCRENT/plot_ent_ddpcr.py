#!/usr/bin/env python3
"""Daily 3-panel plot of the PFM model-derived Enterococcus (day 1 / day 5) vs ddPCR Enterococcus.

Same layout as Dye_vs_ddPCRENT/plot_dye_ddpcr.py, but model and ddPCR share one axis in copies/100 ml,
with the ENT risk bands (green < 1413, yellow 1413-1e5, red >= 1e5, as the website's shoreline_risk_alpha).
Window: past 2 weeks (default), month, or year, through the next 5 days (forecast).

Data:
  model ENT: the newest sites_Ent_day1_day5_<YYYYMMDDHH>.csv in $HYDRO_QC_DATA/ModelENT_ddPCRENT
             (make_ent_csv.py): the website's sites_Ent_dye, which starts with the 2026-11-14 run.
  ddPCR:     Dye_vs_ddPCRENT's shared cache ddpcr_ent_recent.csv, refreshed first unless --no-update.
--backcalc: the back-calculated model ENT from 2025-01-01 instead (make_ent_backcalc_csv.py), plots named
            ent_ddpcr_*.png.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import qc_paths  # noqa: F401  (puts Dye_vs_ddPCRENT on sys.path)
from plot_dye_ddpcr import (ENT_THRESHOLD, FUTURE_DAYS, PAIR_HOURS, PERIODS, SITES, TZ, auto_ticks,
                            load_ddpcr)

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.environ.get("HYDRO_QC_DATA", "/dataSIO/PFM_Simulations/cache"), "ModelENT_ddPCRENT")
ENT_CSV_GLOB = os.path.join(CACHE, "sites_Ent_day1_day5_??????????.csv")
PLOT_DIR = os.path.join(HERE, "plots")

# data source: the website's issued model ENT (default) or the back-calculation (use_backcalc())
SRC = {
    "name": "issued",
    "ent_csv": ENT_CSV_GLOB,
    "alpha_csv": os.path.join(CACHE, "sites_alpha_runs.csv"),
    "prefix": "",                    # output file name prefix
    "title": "",                     # title prefix
    "note": "(web_util/ent_alpha.py), as in the web files from the 2026-11-14 run on.",
}


def use_backcalc():
    """Switch every plot to the back-calculated model ENT and alpha (make_ent_backcalc_csv.py)."""
    SRC.update(name="backcalc",
               ent_csv=os.path.join(CACHE, "sites_Ent_backcalc_day1_day5.csv"),
               alpha_csv=os.path.join(CACHE, "sites_alpha_backcalc_runs.csv"),
               prefix="", title="Back-calculated alpha: ",
               note="back-calculated (make_ent_backcalc_csv.py)\nat each beach's ddPCR station with the LV4 "
                    "history-file dye; one run per day, day 5 with the alpha of the run 4 days earlier.")



def use_fill_backcalc():
    """Issued model ENT from the first issued run (2026-11-14) on, the back-calculated one before it, so windows
    reaching before 2026-11-14 are full. The back-calculated values come from the frozen archive
    sites_Ent_dye_archive.csv (archive_ent_dye.py), else from make_ent_backcalc_csv.py's output."""
    arch = os.path.join(CACHE, "sites_Ent_dye_archive.csv")
    SRC.update(name="fill",
               fill_csv=arch if os.path.exists(arch) else os.path.join(CACHE, "sites_Ent_backcalc_day1_day5.csv"),
               note="(web_util/ent_alpha.py), as in the web files from the 2026-11-14 run on;\nbefore it back-calculated at each beach's ddPCR station with the LV4 history-file dye "
                    "(make_ent_backcalc_csv.py).")


def read_model():
    """Hourly model ENT (<site>_day1/_day5, tz-aware UTC index) of SRC; with use_fill_backcalc() the back-calculated
    values before the first issued hour. SRC['split'] = first issued hour (fill only)."""
    path = max(glob.glob(SRC["ent_csv"]))
    print("reading", os.path.basename(path))
    m = pd.read_csv(path, parse_dates=["datetime_utc"], index_col="datetime_utc")
    if SRC["name"] == "fill":
        b = pd.read_csv(SRC["fill_csv"], parse_dates=["datetime_utc"], index_col="datetime_utc")
        b = b[[c for c in b.columns if c in m.columns]]          # drop the archive's source column
        SRC["split"] = m.index.min().tz_localize("UTC")
        m = pd.concat([b[b.index < m.index.min()], m])
    m.index = m.index.tz_localize("UTC")
    return m


ENT_HIGH = 1e5                       # ent_alpha.THRESH_ENT[1]
ENT_LO, ENT_HI = 1e1, 1e6            # ENT axis: lower fixed, upper at least ENT_HI (ent_lims())


def ent_lims(*values, decades=None):
    """ENT axis limits: lower fixed at ENT_LO (user), upper at least ENT_HI, raised to the decade above the
    largest value so every peak fits. With decades (time series: TS_DECADES, user 2026-12-01) the axis is
    fixed at TS_ENT_LO..TS_ENT_LO*10**decades = 1.413e1..1.413e6 (dye 1e-7..1e-2 x 1.413e8, so ENT 1413 lines
    up with dye 1e-5) and higher peaks are cut off."""
    if decades:
        return TS_ENT_LO, TS_ENT_LO * 10.0 ** decades
    v = np.concatenate([np.asarray(x, dtype=float).ravel() for x in values] or [np.array([])])
    v = v[np.isfinite(v) & (v > 0)]
    return ENT_LO, (max(ENT_HI, 10.0 ** np.ceil(np.log10(v.max()))) if len(v) else ENT_HI)


TS_DECADES = 5                       # time-series ENT axes (this plot and plot_county_dye_ent.py):
TS_ENT_LO = 1e-7 * ENT_THRESHOLD / 1e-5   # 1.413e1..1.413e6 = dye 1e-7..1e-2 x 1.413e8
BAND_LO, BAND_HI = 1e-3, 1e12        # band extents beyond the axis


def load_window(t0, t1):
    """(model ENT, ddPCR) of the window t0..t1 (tz-aware); ddPCR up to min(t1, now)."""
    return read_model().loc[t0:t1], load_ddpcr(t0, min(t1, pd.Timestamp.now(TZ)))


def pairs(model, e, col):
    """(ddPCR ENT, model ENT) of each sample in e, model the mean of col within +-PAIR_HOURS h; both > 0."""
    win = pd.Timedelta(hours=PAIR_HOURS)
    p = [(v, model[col].loc[t - win:t + win].mean()) for t, v in zip(e["time"], e["value"])]
    x, y = np.array(p, float).reshape(-1, 2).T
    ok = (x > 0) & (y > 0)
    return x[ok], y[ok]


def category(v):
    return np.digitize(v, [ENT_THRESHOLD, ENT_HIGH])     # 0 green, 1 yellow, 2 red


def stats(x, y):
    """dict(n, r, bias, hit) of log10 model vs log10 ddPCR: Pearson r, mean log10(model/ddPCR), and
    the fraction of samples in the same risk category; None with fewer than 3 pairs."""
    if x.size < 3:
        return None
    lx, ly = np.log10(x), np.log10(y)
    return dict(n=x.size, r=np.corrcoef(lx, ly)[0, 1], bias=(ly - lx).mean(),
                hit=(category(x) == category(y)).mean())


def stats_text(s):
    return (f"r = {s['r']:.2f}, bias = {s['bias']:+.2f} log10 (x{10 ** s['bias']:.2g}), "
            f"same category {100 * s['hit']:.0f}% (n={s['n']})")


def loglog_fit(x, y):
    """Least-squares log10(y) = m log10(x) + c: (m, c, 'model = 10^c ENT^m' with standard errors)."""
    lx, ly = np.log10(x), np.log10(y)
    n = lx.size
    if n < 3:
        return None
    mx, my = lx.mean(), ly.mean()
    sxx, sxy, syy = ((lx - mx) ** 2).sum(), ((lx - mx) * (ly - my)).sum(), ((ly - my) ** 2).sum()
    m = sxy / sxx
    c = my - m * mx
    s2 = (syy - m * sxy) / (n - 2)
    sm, sc = np.sqrt(s2 / sxx), np.sqrt(s2 * (1 / n + mx * mx / sxx))
    pm = lambda v: f"(\\pm{v:.3f})" if v < 0.1 else f"(\\pm{v:.2f})"
    return m, c, f"model = 10$^{{{c:.2f}{pm(sc)}}}$ ENT$^{{{m:.2f}{pm(sm)}}}$"


def bands(ax, horizontal=True, scale=1.0):
    """ENT risk bands; scale converts ENT to the axis' units (e.g. 1/alpha for a dye axis)."""
    span = ax.axhspan if horizontal else ax.axvspan
    span(BAND_LO * scale, ENT_THRESHOLD * scale, color="green", alpha=0.2, lw=0)
    span(ENT_THRESHOLD * scale, ENT_HIGH * scale, color="yellow", alpha=0.3, lw=0)
    span(ENT_HIGH * scale, BAND_HI * scale, color="red", alpha=0.2, lw=0)


def first_date():
    """First Pacific day with model ENT in the cache (plain date, no time zone)."""
    if SRC["name"] == "fill":
        path = SRC["fill_csv"]
    else:
        path = max(glob.glob(SRC["ent_csv"]))
    m = pd.read_csv(path, usecols=["datetime_utc"], parse_dates=["datetime_utc"])
    return m["datetime_utc"].min().tz_localize("UTC").tz_convert(TZ).tz_localize(None).normalize()


def plot_window(t0, t1, out_path, title, locator=None, tick_fmt=None):
    """3-panel time series for any window t0..t1 (tz-aware), starting no earlier than the first model ENT."""
    t0 = max(t0, first_date().tz_localize(TZ))
    span_days = (t1 - t0).days
    if locator is None:
        locator, tick_fmt = auto_ticks(span_days)
    now = pd.Timestamp.now(TZ)
    model, ent = load_window(t0, t1)
    ms = 1.0 if span_days <= 31 else 0.35
    lo_lim, hi_lim = ent_lims(model[[f"{p}_day{d}" for p in SITES for d in (1, 5)]],
                              ent.loc[ent["station"].isin([s for _, s in SITES.values()]), "value"], decades=TS_DECADES)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for ax, (prefix, (site_name, station)) in zip(axes, SITES.items()):
        bands(ax)
        ax.plot(model.index, model[f"{prefix}_day1"], color="tab:blue", lw=1.5, label="Model ENT day 1")
        ax.plot(model.index, model[f"{prefix}_day5"], color="tab:purple", lw=1.5, ls="--", label="Model ENT day 5")
        e = ent[ent["station"] == station]
        hi, lo = e[e["value"] > ENT_THRESHOLD], e[e["value"] <= ENT_THRESHOLD]
        ax.scatter(lo["time"], lo["value"], s=25 * ms, c="black", zorder=3, label=f"ddPCR ENT ≤ {ENT_THRESHOLD}")
        ax.scatter(hi["time"], hi["value"], s=70 * ms, c="red", edgecolors="black", linewidths=0.8 * ms,
                   zorder=4, label=f"ddPCR ENT > {ENT_THRESHOLD}")
        ax.axhline(ENT_THRESHOLD, color="red", lw=0.8, ls=":")
        ax.axvline(now, color="gray", lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(lo_lim, hi_lim)
        ax.set_ylabel("ENT (copies/100 ml)")
        s = stats(*pairs(model, e, f"{prefix}_day1"))
        ax.set_title(f"{site_name} ({station})", loc="left", fontsize=11)
        if s:
            ax.set_title("Day 1: " + stats_text(s), loc="right", fontsize=9, color="tab:blue")

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.965), fontsize=8, ncol=4, frameon=False)
    has = model.dropna(how="all").index
    xmax = min(t1, has.max().tz_convert(TZ).ceil("D")) if len(has) else t1
    axes[-1].set_xlim(t0, max(xmax, min(t1, now)))
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter(tick_fmt, tz=TZ))
    axes[-1].set_xlabel("Date (Pacific time, PDT/PST)")
    fig.suptitle(SRC["title"] + title)
    fig.text(0.01, 0.005, "Model ENT = alpha x total dye, alpha the 30-day trailing geometric mean of ddPCR ENT/dye "
             + SRC["note"] +
             f"\nr, bias: log10(model) vs log10(ddPCR), each past sample paired with the mean model ENT within "
             f"±{PAIR_HOURS} h; same category: both green, both yellow or both red.", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.025 if SRC["name"] == "issued" else 0.035, 1, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("wrote", out_path)


def plot_scatter(t0, t1, out_path, title):
    """Model ENT vs ddPCR ENT, day 1 and day 5 panels, the three beaches with their own marker; 1:1 line."""
    model, ent = load_window(t0, t1)
    pts = [pairs(model, ent[ent["station"] == st], f"{p}_day{d}") for p, (_, st) in SITES.items() for d in (1, 5)]
    lo_lim, hi_lim = ent_lims(*[a for xy in pts for a in xy])
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.0), sharex=True, sharey=True)
    for ax, (day, color) in zip(axes, ((1, "tab:blue"), (5, "tab:purple"))):
        bands(ax)
        ax.axvline(ENT_THRESHOLD, color="red", lw=0.8, ls=":")
        ax.axvline(ENT_HIGH, color="red", lw=0.8, ls=":")
        ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color="gray", lw=1, zorder=2)
        xs, ys = [], []
        for (prefix, (site_name, station)), marker in zip(SITES.items(), ("o", "s", "^")):
            x, y = pairs(model, ent[ent["station"] == station], f"{prefix}_day{day}")
            xs.append(x)
            ys.append(y)
            label = f"{site_name} ({station})"
            s = stats(x, y)
            if s:
                label += f": r = {s['r']:.2f}, bias {s['bias']:+.2f}, same cat. {100 * s['hit']:.0f}%, " \
                         f"{loglog_fit(x, y)[2]}"
            ax.scatter(x, y, s=55, c=color, marker=marker, edgecolors="black",
                       linewidths=0.6, zorder=3, label=label)
        x, y = np.concatenate(xs), np.concatenate(ys)
        head = f"Model ENT day {day}"
        s = stats(x, y)
        if s:
            b, a, eq = loglog_fit(x, y)
            xf = np.array([x.min(), x.max()])
            ax.plot(xf, 10 ** (a + b * np.log10(xf)), color=color, lw=1.8, ls="--", zorder=2)
            head += f", all three: r = {s['r']:.2f}, bias {s['bias']:+.2f}, same cat. {100 * s['hit']:.0f}% (n={s['n']})"
            ax.text(0.02, 0.03, f"Fit, all three: {eq}", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=9, zorder=5, bbox=dict(facecolor="white", alpha=0.85, edgecolor="black"))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo_lim, hi_lim)
        ax.set_ylim(lo_lim, hi_lim)
        ax.set_aspect("equal")
        ax.set_xlabel("ddPCR ENT (copies/100 ml)")
        ax.set_title(head, loc="left", fontsize=10)
        ax.grid(True, which="major", color="gray", lw=0.6, alpha=0.5)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=8, frameon=False)
    axes[0].set_ylabel("Model ENT (copies/100 ml)")
    fig.suptitle(SRC["title"] + title)
    fig.text(0.01, 0.01, f"Each past ddPCR sample paired with the mean model ENT within ±{PAIR_HOURS} h. r: Pearson "
             f"correlation of the log10 values; bias: mean log10(model/ddPCR); same cat.: same risk band "
             f"(<{ENT_THRESHOLD}, {ENT_THRESHOLD}-1e5, ≥1e5).\nGrey: 1:1; dashed: least-squares line of the three "
             f"beaches in log-log space, (±) standard errors. Bands: model ENT category; dotted: ddPCR category limits.",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("wrote", out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--date", help="Plot date YYYY-MM-DD (default: today)")
    p.add_argument("--period", choices=PERIODS, default="2weeks", help="How far back to plot (default: 2weeks)")
    p.add_argument("--no-update", action="store_true", help="Plot the cached ddPCR without downloading new samples")
    p.add_argument("--backcalc", action="store_true", help="Back-calculated model ENT from 2025-01-01")
    args = p.parse_args()
    if args.backcalc:
        use_backcalc()
    if not args.no_update:
        from update_cache import update_ddpcr
        os.umask(0o002)
        update_ddpcr()
    today = pd.Timestamp(args.date).tz_localize(TZ) if args.date else pd.Timestamp.now(TZ).normalize()
    past_days, locator, tick_fmt = PERIODS[args.period]
    t0 = today - pd.Timedelta(days=past_days)
    t1 = today + pd.Timedelta(days=FUTURE_DAYS + 1)
    label = "2 weeks" if args.period == "2weeks" else args.period
    os.makedirs(PLOT_DIR, exist_ok=True)
    suffix = f"_{args.period}"
    out_path = os.path.join(PLOT_DIR, f"{SRC['prefix']}ent_ddpcr_{today:%Y%m%d}{suffix}.png")
    plot_window(t0, t1, out_path, f"PFM model ENT forecast vs ddPCR Enterococcus — {today:%Y-%m-%d} (past {label})",
                locator, tick_fmt)
    if not args.date:                              # daily run: keep only the newest plot of this period
        for old in glob.glob(os.path.join(PLOT_DIR, f"{SRC['prefix']}ent_ddpcr_{'[0-9]' * 8}{suffix}.png")):
            if old != out_path:
                os.remove(old)
                print("removed", os.path.basename(old))


if __name__ == "__main__":
    main()
