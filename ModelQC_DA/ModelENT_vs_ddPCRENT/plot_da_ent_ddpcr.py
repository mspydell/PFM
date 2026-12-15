#!/usr/bin/env python3
"""Operational vs PFM DA model ENT (back-calculated alpha x day-1 dye) vs ddPCR Enterococcus.

Reads the DA cache written by make_da_ent_csv.py and the ddPCR cache of Dye_vs_ddPCRENT. Plots, in plots/:
  da_ent_ddpcr_<start>_<end>.png           3 panels (one per beach): ops and DA model ENT, ddPCR samples,
                                           ENT risk bands; r / bias / same category per source
  da_ent_ddpcr_<start>_<end>_scatter.png   2x2 (three beaches + all): ddPCR (x) vs model ENT (y), 1:1 line,
                                           log-log fit per source
  da_alpha_<start>_<end>.png               per beach: alpha of each run (ops, DA) with each sample's
                                           ddPCR / dye; bottom: pairs behind each fit
Statistics use only samples on or after the first day both alphas are fitted (>= 5 pairs); before that the
DA alpha is the constant 1.413e8 (grey shading).

  python plot_da_ent_ddpcr.py                       # 2026-10-19 to today
  python plot_da_ent_ddpcr.py --start 2026-11-01 --end 2026-11-30
  python plot_da_ent_ddpcr.py --web --duration 40 --start 2026-10-19 --out plots_web/ENTdye_ddPCR_DA.png
      QC-website style, statistics and scatter from --start (all samples, no grey shading) (as ~/modelQC/ModelENT_vs_ddPCRENT/plots_web/ENTdye_ddPCR_40days.png): time series
      (+ <out>_scatter.png: one panel, all three beaches, ops vs DA, with bias), ENT axis fixed 1.413e1..1.413e6, r + same category per source (no bias), no footnote
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import qc_paths  # noqa: F401
from plot_dye_ddpcr import ENT_THRESHOLD, PAIR_HOURS, SITES, TZ, auto_ticks, load_ddpcr
from plot_ent_ddpcr import ENT_HIGH, TS_DECADES, bands, ent_lims, loglog_fit, pairs, stats, stats_text

SITES = dict(SITES)
SITES["Coronado_AvLunar"] = ("Avenida Lunar", "IB-079")   # plots show beach names, not station codes
HERE = os.path.dirname(os.path.abspath(__file__))
DA_CACHE = os.path.join(os.environ.get("HYDRO_QC_DATA", "/dataSIO/PFM_Simulations/cache"), "DA")
ENT_CSV = os.path.join(DA_CACHE, "da_Ent_backcalc_day1.csv")
ALPHA_CSV = os.path.join(DA_CACHE, "da_alpha_backcalc_runs.csv")
PLOT_DIR = os.path.join(HERE, "plots")
SOURCES = {"ops": ("Operational Day 1", "#eb6834", "o"), "da": ("PFM DA", "#2a78d6", "^")}  # as ../Dye_vs_ddPCRENT/plot_da_dye_ddpcr.py
ALPHA0 = ENT_THRESHOLD / 1e-5
NOTE = ("Model ENT = alpha × day-1 total dye; alpha of each daily run = geometric mean of ddPCR ENT / dye over the "
        "30 days before the run at the beach's station\n(≥ 5 pairs, else 1.413e8), each run with its own dye "
        "(make_da_ent_csv.py). DA alpha uses DA dye only (from 2026-10-19), so its window is shorter "
        "until 2026-11-18.")


def load(t0, t1):
    m = pd.read_csv(ENT_CSV, parse_dates=["datetime_utc"], index_col="datetime_utc")
    m.index = m.index.tz_localize("UTC")
    a = pd.read_csv(ALPHA_CSV, parse_dates=["run"], index_col="run")
    a.index = a.index.tz_localize("UTC")
    return m.loc[t0:t1], a.loc[t0:t1], load_ddpcr(t0, min(t1, pd.Timestamp.now(TZ)))


def fitted_from(a):
    """First run at which every alpha (ops and DA, all beaches) is fitted, i.e. not the constant."""
    ok = (a[[c for c in a if c.startswith("status_")]] == "ok").all(axis=1)
    return ok.idxmax() if ok.any() else a.index.max()


def text_stats(s):
    return f"r = {s['r']:.2f}, bias {s['bias']:+.2f}, same cat. {100 * s['hit']:.0f}% (n={s['n']})"


def time_axis(ax, t0, t1):
    locator, fmt = auto_ticks((t1 - t0).days)
    if (t1 - t0).days > 20:                  # weekly labels (Mondays) and daily ticks, not crowded
        locator, fmt = mdates.WeekdayLocator(byweekday=mdates.MO, tz=TZ), "%b %d"
        ax.xaxis.set_minor_locator(mdates.DayLocator(tz=TZ))
    ax.set_xlim(t0, t1)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt, tz=TZ))
    ax.set_xlabel("Date (Pacific time, PDT/PST)")


def plot_timeseries(m, ent, tf, t0, t1, out, span, web=False):
    lo, hi = ent_lims(m, ent["value"], decades=TS_DECADES if web else None)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10.5), sharex=True)
    for ax, (site, (name, st)) in zip(axes, SITES.items()):
        bands(ax)
        if tf > t0:
            ax.axvspan(t0, tf, color="gray", alpha=0.25, lw=0, zorder=1)
        e = ent[ent["station"] == st]
        for k, (src, (label, color, _)) in enumerate(SOURCES.items()):
            ax.plot(m.index, m[f"{site}_{src}"], color=color, lw=1.5, label=f"{label} model ENT")
            s = stats(*pairs(m, e[e["time"] >= tf], f"{site}_{src}"))
            if s:
                txt = stats_text(s) if web else text_stats(s)
                ax.text(1.0, 1.02 + 0.09 * (1 - k), f"{label}: {txt}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=8.5, color=color, fontweight="bold")
        h, l_ = e[e["value"] > ENT_THRESHOLD], e[e["value"] <= ENT_THRESHOLD]
        ax.scatter(l_["time"], l_["value"], s=25, c="black", zorder=4, label=f"ddPCR ENT ≤ {ENT_THRESHOLD}")
        ax.scatter(h["time"], h["value"], s=60, c="red", edgecolors="black", lw=0.8, zorder=5,
                   label=f"ddPCR ENT > {ENT_THRESHOLD}")
        ax.axhline(ENT_THRESHOLD, color="red", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_ylabel("ENT (copies/100 ml)")
        ax.set_title(name, loc="left", fontsize=11)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, fontsize=8, frameon=False)
    time_axis(axes[-1], t0, t1)
    fig.suptitle(f"Back-calculated alpha: model ENT, operational Day 1 vs PFM DA, with ddPCR ENT — {span}")
    if web:
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("wrote", out)
        return
    fig.text(0.01, 0.005, NOTE + f"\nGrey: DA alpha still constant; statistics from {tf.tz_convert(TZ):%Y-%m-%d} "
             f"(log10 model vs ddPCR, each sample paired with the mean model ENT within ±{PAIR_HOURS} h).",
             fontsize=7.5)
    fig.tight_layout(rect=(0, 0.045, 1, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def plot_scatter(m, ent, tf, out, span):
    ent = ent[ent["time"] >= tf]
    pts = {(site, src): pairs(m, ent[ent["station"] == st], f"{site}_{src}")
           for site, (_, st) in SITES.items() for src in SOURCES}
    lo, hi = ent_lims(*[v for xy in pts.values() for v in xy])
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 11.5), sharex=True, sharey=True)
    for ax, site in zip(axes.flat, list(SITES) + ["all"]):
        bands(ax)
        ax.axvline(ENT_THRESHOLD, color="red", lw=0.8, ls=":")
        ax.axvline(ENT_HIGH, color="red", lw=0.8, ls=":")
        ax.plot([lo, hi], [lo, hi], color="gray", lw=1, zorder=2)
        for src, (label, color, marker) in SOURCES.items():
            xy = [pts[(s, src)] for s in SITES] if site == "all" else [pts[(site, src)]]
            x, y = np.concatenate([p[0] for p in xy]), np.concatenate([p[1] for p in xy])
            s = stats(x, y)
            lab = f"{label}: " + (text_stats(s) if s else f"n={x.size}")
            ax.scatter(x, y, s=45, c=color, marker=marker, edgecolors="black", lw=0.5, zorder=3, label=lab)
            fit = loglog_fit(x, y)
            if fit:
                b, c, eq = fit
                xf = np.array([x.min(), x.max()])
                ax.plot(xf, 10 ** (c + b * np.log10(xf)), color=color, lw=1.8, ls="--", zorder=3,
                        label="  " + eq)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.grid(True, color="gray", lw=0.5, alpha=0.4)
        ax.set_title("All three beaches" if site == "all" else SITES[site][0], fontsize=11)
        ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    for ax in axes[1]:
        ax.set_xlabel("ddPCR ENT (copies/100 ml)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Model ENT, day 1 (copies/100 ml)")
    fig.suptitle(f"Back-calculated alpha: model ENT vs ddPCR ENT, operational Day 1 vs PFM DA — "
                 f"{tf.tz_convert(TZ):%Y-%m-%d} to {span.split(' to ')[1]}")
    fig.text(0.01, 0.005, NOTE + "\nGrey: 1:1; dashed: log-log least-squares fit, (±) standard errors. Bands: model "
             "ENT category; dotted: ddPCR category limits.", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


STATION_MARKERS = ("o", "^", "s")


def plot_scatter_web(m, ent, tf, out, span):
    """QC website: one panel, all three beaches together, ops vs DA (marker = beach), 1:1 line, log-log fit."""
    ent = ent[ent["time"] >= tf]
    pts = {(site, src): pairs(m, ent[ent["station"] == st], f"{site}_{src}")
           for site, (_, st) in SITES.items() for src in SOURCES}
    lo, hi = ent_lims(*[v for xy in pts.values() for v in xy])
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    bands(ax)
    ax.axvline(ENT_THRESHOLD, color="red", lw=0.8, ls=":")
    ax.axvline(ENT_HIGH, color="red", lw=0.8, ls=":")
    ax.plot([lo, hi], [lo, hi], color="gray", lw=1, zorder=2, label="1:1")
    for src, (label, color, _) in SOURCES.items():
        x = np.concatenate([pts[(s, src)][0] for s in SITES])
        y = np.concatenate([pts[(s, src)][1] for s in SITES])
        for (site, (name, st)), mk in zip(SITES.items(), STATION_MARKERS):
            ax.scatter(*pts[(site, src)], s=50, c=color, marker=mk, edgecolors="black", lw=0.5, zorder=3,
                       label=f"{label}, {name}")
        st_ = stats(x, y)
        fit = loglog_fit(x, y)
        if fit:
            b, c, eq = fit
            xf = np.array([x.min(), x.max()])
            ax.plot(xf, 10 ** (c + b * np.log10(xf)), color=color, lw=1.8, ls="--", zorder=3,
                    label=f"{label} fit: {eq}")
        if st_:
            ax.text(0.99, 0.02 + 0.045 * (src == "ops"), f"{label}: {text_stats(st_)}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=9, color=color, fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.8, lw=0))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(True, color="gray", lw=0.5, alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    ax.set_xlabel("ddPCR ENT (copies/100 ml)")
    ax.set_ylabel("Model ENT, day 1 (copies/100 ml)")
    ax.set_title("Back-calculated alpha: model ENT vs ddPCR ENT, all three beaches\n"
                 f"operational Day 1 vs PFM DA — {tf.tz_convert(TZ):%Y-%m-%d} to {span.split(' to ')[1]}",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def plot_alpha(m, a, ent, t0, t1, out, span):
    fig, axes = plt.subplots(4, 1, figsize=(12, 11.5), sharex=True, height_ratios=(1.6, 1.6, 1.6, 1))
    win = pd.Timedelta(hours=PAIR_HOURS)
    for ax, (site, (name, st)) in zip(axes, SITES.items()):
        e = ent[ent["station"] == st]
        vals = [ALPHA0]
        for src, (label, color, marker) in SOURCES.items():
            al = a[f"alpha_{site}_{src}"]
            ax.step(al.index, al, where="post", color=color, lw=1.8, label=f"{label} alpha")
            d = m[f"{site}_{src}"] / al.reindex(m.index.normalize()).to_numpy()   # dye = ENT / alpha
            imp = [(t, v / d.loc[t - win:t + win].mean()) for t, v in zip(e["time"], e["value"])]
            imp = [(t, v) for t, v in imp if np.isfinite(v) and v > 0]
            if imp:
                ti, vi = zip(*imp)
                ax.scatter(ti, vi, s=22, c=color, marker=marker, edgecolors="black", lw=0.4, alpha=0.75, zorder=3,
                           label=f"ddPCR ENT / {label} dye (each sample)")
                vals += list(vi)
            vals += list(al)
        ax.axhline(ALPHA0, color="gray", ls="--", lw=1, label=f"constant alpha {ALPHA0:.3g}")
        ax.set_yscale("log")
        v = np.array(vals, float)
        ax.set_ylim(min(1e6, 10 ** np.floor(np.log10(v.min()))), max(1e10, 10 ** np.ceil(np.log10(v.max()))))
        ax.set_ylabel("alpha")
        ax.grid(True, color="gray", lw=0.5, alpha=0.4)
        ax.set_title(name, loc="left", fontsize=11)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, fontsize=8, frameon=False)
    axn = axes[-1]
    for (site, (_, st)), w, c in zip(SITES.items(), (4.5, 2.8, 1.2), ("tab:blue", "tab:orange", "tab:green")):
        axn.step(a.index, a[f"n_{st}_da"], where="post", color=c, lw=w, label=f"DA {SITES[site][0]}")
        axn.step(a.index, a[f"n_{st}_ops"], where="post", color=c, lw=1, ls=":", label=f"ops {SITES[site][0]}")
    axn.axhline(5, color="red", ls=":", lw=1, label="5 pairs needed")
    axn.set_ylim(bottom=0)
    axn.set_ylabel("pairs in fit")
    axn.grid(True, color="gray", lw=0.5, alpha=0.4)
    axn.legend(fontsize=7.5, ncol=4, loc="lower right")
    time_axis(axn, t0, t1)
    fig.suptitle(f"Back-calculated alpha, operational Day 1 vs PFM DA — {span}")
    fig.text(0.01, 0.005, NOTE + "\nDots: each sample's ddPCR ENT / mean day-1 dye within "
             f"±{PAIR_HOURS} h; alpha of a run is the geometric mean of the dots of the 30 days before it.",
             fontsize=7.5)
    fig.tight_layout(rect=(0, 0.045, 1, 0.945))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", help="Start date YYYY-MM-DD (Pacific, default 2026-10-19); not with --duration")
    p.add_argument("--end", default="today", help="End date YYYY-MM-DD or 'today', inclusive")
    p.add_argument("--duration", type=int, help="Days to plot, ending on --end")
    p.add_argument("--outdir", default=PLOT_DIR)
    p.add_argument("--web", action="store_true", help="QC-website time series only (needs --out)")
    p.add_argument("--out", help="Output PNG for --web")
    args = p.parse_args()
    end = pd.Timestamp.now(TZ).tz_localize(None).normalize() if args.end == "today" else pd.Timestamp(args.end)
    if args.duration is not None:
        if args.start:
            p.error("use --start or --duration, not both")
        start = end - pd.Timedelta(days=args.duration - 1)
    else:
        start = pd.Timestamp(args.start or "2026-10-19")
    start = max(start, pd.Timestamp("2026-10-19"))
    if args.web and not args.out:
        p.error("--web needs --out")
    t0, t1 = start.tz_localize(TZ), (end + pd.Timedelta(days=1)).tz_localize(TZ)
    m, a, ent = load(t0, t1)
    tf = t0 if args.web else max(fitted_from(a), t0)   # website: every sample from the start (2026-10-19)
    os.makedirs(args.outdir, exist_ok=True)
    tag, span = f"{start:%Y%m%d}_{end:%Y%m%d}", f"{start:%Y-%m-%d} to {end:%Y-%m-%d}"
    if args.web:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        plot_timeseries(m, ent, tf, t0, t1, args.out, span, web=True)
        plot_scatter_web(m, ent, tf, os.path.splitext(args.out)[0] + "_scatter.png", span)
        return
    plot_timeseries(m, ent, tf, t0, t1, os.path.join(args.outdir, f"da_ent_ddpcr_{tag}.png"), span)
    plot_scatter(m, ent, tf, os.path.join(args.outdir, f"da_ent_ddpcr_{tag}_scatter.png"), span)
    plot_alpha(m, a, ent, t0, t1, os.path.join(args.outdir, f"da_alpha_{tag}.png"), span)
    for site, (_, st) in SITES.items():           # summary for the terminal
        e = ent[(ent["station"] == st) & (ent["time"] >= tf)]
        print(st, " | ".join(f"{src}: {text_stats(s)}" for src in SOURCES
                             if (s := stats(*pairs(m, e, f'{site}_{src}')))))
    e = ent[ent["time"] >= tf]
    for src in SOURCES:
        xy = [pairs(m, e[e["station"] == st], f"{site}_{src}") for site, (_, st) in SITES.items()]
        s = stats(np.concatenate([p[0] for p in xy]), np.concatenate([p[1] for p in xy]))
        print("all", src, text_stats(s) if s else "")


if __name__ == "__main__":
    main()
