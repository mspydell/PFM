#!/usr/bin/env python3
"""Plots of the Ent calibration alpha (model ENT = alpha x dye) for a date window.

  alpha_<start>_<end>.png           alpha of each run at the three beaches, and the number of
                                    ddPCR/dye pairs behind each station's 30-day fit
  ent_components_<start>_<end>.png  per beach: model dye, alpha, model ENT and ddPCR ENT (day 1)

  python plot_alpha.py                                  # from the first run with alpha to today, both plots
  python plot_alpha.py --duration 14                    # the last 14 days
  python plot_alpha.py --end 2026-11-30 --duration 14 --only components
Alpha is in the web files from the 2026-11-14 run on. Dates are Pacific local days, both inclusive. Reads the caches written by make_ent_csv.py (alpha,
model ENT) and Dye_vs_ddPCRENT (website dye, ddPCR); run make_ent_csv.py first for the newest run.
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

import qc_paths  # noqa: F401
from plot_dye_ddpcr import DYE_CSV_GLOB, ENT_THRESHOLD, PAIR_HOURS, SITES, TZ, auto_ticks
from plot_ent_ddpcr import PLOT_DIR, ent_lims, SRC, bands, first_date, load_window, use_backcalc
from plot_ent_ddpcr import CACHE

ISSUED_ALPHA_CSV = os.path.join(CACHE, "sites_alpha_runs.csv")
HIS_DYE = os.path.join(os.path.dirname(DYE_CSV_GLOB), "station_dye01_dye02_day1.csv")
ALPHA0 = ENT_THRESHOLD / 1e-5                    # ent_alpha.ALPHA0: 1413 <-> dye 1e-5
BEACH_COLORS = ("tab:blue", "tab:orange", "tab:green")


def load_alpha(t0, t1, path=None):
    a = pd.read_csv(path or SRC["alpha_csv"], parse_dates=["run"])
    a["run"] = a["run"].dt.tz_localize("UTC")
    return a[(a["run"] >= t0) & (a["run"] <= t1)].set_index("run")


def load_dye(t0, t1):
    """Day-1 total dye as <site>_day1: the website dye, or for the back-calculation the history-file dye it used."""
    if SRC["name"] == "backcalc":
        h = pd.read_csv(HIS_DYE, parse_dates=["time"], index_col="time")
        d = pd.DataFrame({f"{s}_day1": h[f"ptb_{s}"] + h[f"tjre_{s}"] for s in SITES})
    else:
        d = pd.read_csv(max(glob.glob(DYE_CSV_GLOB)), parse_dates=["datetime_utc"], index_col="datetime_utc")
    d.index = d.index.tz_localize("UTC")
    return d.loc[t0:t1]


def time_axis(ax, t0, t1):
    locator, fmt = auto_ticks((t1 - t0).days)
    ax.set_xlim(t0, t1)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt, tz=TZ))
    ax.set_xlabel("Date (Pacific time, PDT/PST)")


def plot_alpha_history(t0, t1, out_path, span):
    a = load_alpha(t0, t1)
    fig, (ax, axn) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, height_ratios=(2.2, 1))
    for (prefix, (name, station)), c, w in zip(SITES.items(), BEACH_COLORS, (4.5, 2.8, 1.2)):
        ax.plot(a.index, a[f"alpha_{prefix}"], color=c, lw=1.6, marker="o", ms=2.5, label=f"{name} ({station})")
        # widths differ so identical counts at the three stations stay visible
        axn.plot(a.index, a[f"n_{station}"], color=c, lw=w, drawstyle="steps-post", label=station)
    ax.axhline(ALPHA0, color="gray", ls="--", lw=1, label=f"constant alpha {ALPHA0:.3g} (1413 ↔ dye 1e-5)")
    for x in (ax, axn):
        x.grid(True, color="gray", lw=0.5, alpha=0.4)
    if SRC["name"] == "backcalc":
        bad = (a[[f"status_{s}" for s in SITES]] != "ok").any(axis=1)
        iss = load_alpha(t0, t1, ISSUED_ALPHA_CSV) if os.path.exists(ISSUED_ALPHA_CSV) else None
        if iss is not None and len(iss):            # the website's own alpha, for comparison
            for prefix, c in zip(SITES, BEACH_COLORS):
                ax.scatter(iss.index, iss[f"alpha_{prefix}"], s=22, facecolors="none", edgecolors=c, lw=1.2,
                           zorder=5)
            ax.scatter([], [], s=22, facecolors="none", edgecolors="k", label="issued alpha (web files)")
    else:
        bad = a["alpha_status"].astype(str).str.split().str[0] != "ok"
    other = a.index[bad]
    if len(other):
        ax.scatter(other, np.full(len(other), ALPHA0), marker="x", c="k", zorder=4,
                   label="too few pairs: constant (or last good) alpha")
    ax.set_yscale("log")
    ax.set_ylabel("alpha (copies/100 ml per unit dye)")
    ax.set_title("Alpha of each run at the website sites (30-day trailing geometric mean of ddPCR ENT / dye)",
                 loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    axn.axhline(5, color="red", ls=":", lw=1, label="5 pairs needed to fit")
    axn.set_ylabel("pairs in fit")
    axn.set_ylim(bottom=0)
    axn.legend(fontsize=8, loc="lower center", ncol=4)
    time_axis(axn, t0, t1)
    fig.suptitle(f"{SRC['title']}PFM Ent calibration alpha — {span}")
    note = ("Alpha as in the web files (shoreline_alpha at each site's shoreline point; alpha_stations_npairs). "
            "Alpha at a site: log10-linear between the fitted stations." if SRC["name"] != "backcalc" else
            "Back-calculated alpha (make_ent_backcalc_csv.py): 30-day trailing geometric mean of ddPCR ENT / history-file "
            "day-1 dye at each beach's own ddPCR station,\none run per day; open circles: the website's issued alpha.")
    fig.text(0.01, 0.005, note, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("wrote", out_path)


def plot_components(t0, t1, out_path, span):
    model, ent = load_window(t0, t1)
    dye = load_dye(t0, t1)
    ms = 1.0 if (t1 - t0).days <= 31 else 0.4
    cols = [f"{p}_day1" for p in SITES]
    lo_lim, hi_lim = ent_lims(model[cols], dye[cols].to_numpy() * ALPHA0,     # dye shown on the ENT/ALPHA0 axis
                              ent.loc[ent["station"].isin([s for _, s in SITES.values()]), "value"])
    fig, axes = plt.subplots(6, 1, figsize=(11, 14), sharex=True, height_ratios=(2.2, 1) * 3)
    for k, (prefix, (name, station)) in enumerate(SITES.items()):
        ax, axa = axes[2 * k], axes[2 * k + 1]
        m, d = model[f"{prefix}_day1"], dye[f"{prefix}_day1"].reindex(model.index)
        axd = ax.twinx()                         # dye axis tied to ENT by the constant alpha
        bands(axd, scale=1 / ALPHA0)             # on the back axis, so they don't tint the dye line
        axd.plot(d.index, d, color="tab:blue", lw=1.4, label="Model dye (right axis)")
        axd.set_yscale("log")
        axd.set_ylim(lo_lim / ALPHA0, hi_lim / ALPHA0)
        axd.set_ylabel("Total dye")
        ax.plot(m.index, m, color="tab:orange", lw=1.6, label="Model ENT = alpha × dye")
        e = ent[ent["station"] == station]
        hi, lo = e[e["value"] > ENT_THRESHOLD], e[e["value"] <= ENT_THRESHOLD]
        ax.scatter(lo["time"], lo["value"], s=25 * ms, c="black", zorder=4, label=f"ddPCR ENT ≤ {ENT_THRESHOLD}")
        ax.scatter(hi["time"], hi["value"], s=70 * ms, c="red", edgecolors="black", linewidths=0.8 * ms, zorder=5,
                   label=f"ddPCR ENT > {ENT_THRESHOLD}")
        ax.axhline(ENT_THRESHOLD, color="red", lw=0.8, ls=":")
        ax.set_zorder(axd.get_zorder() + 1)      # ENT and samples above the dye line
        ax.patch.set_visible(False)
        ax.set_yscale("log")
        ax.set_ylim(lo_lim, hi_lim)
        ax.set_ylabel("ENT (copies/100 ml)")
        ax.set_title(f"{name} ({station})", loc="left", fontsize=11)

        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = m / d                        # alpha of the run behind each day-1 hour
        axa.plot(alpha.index, alpha, color="tab:green", lw=1.6, label="alpha (day 1)")
        axa.axhline(ALPHA0, color="gray", ls="--", lw=1, label=f"constant alpha {ALPHA0:.3g}")
        # alpha implied by each sample: ddPCR / model dye, as the fit averages
        win = pd.Timedelta(hours=PAIR_HOURS)
        imp = [(t, v / d.loc[t - win:t + win].mean()) for t, v in zip(e["time"], e["value"])]
        if imp:
            ti, vi = zip(*imp)
            axa.scatter(ti, vi, s=18 * ms, c="tab:green", edgecolors="black", linewidths=0.5, alpha=0.7, zorder=3,
                        label="ddPCR ENT / model dye (each sample)")
        axa.set_yscale("log")
        av = np.concatenate([alpha.to_numpy(dtype=float), np.asarray(vi if imp else [], dtype=float)])
        av = av[np.isfinite(av) & (av > 0)]
        axa.set_ylim(min(1e6, 10.0 ** np.floor(np.log10(av.min()))) if len(av) else 1e6,
                     max(1e10, 10.0 ** np.ceil(np.log10(av.max()))) if len(av) else 1e10)   # every value inside
        axa.set_ylabel("alpha")
        axa.grid(True, color="gray", lw=0.5, alpha=0.4)
        if k == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = axd.get_legend_handles_labels()
            h3, l3 = axa.get_legend_handles_labels()
            fig.legend(h2 + h1 + h3, l2 + l1 + l3, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=4,
                       fontsize=8, frameon=False)
    time_axis(axes[-1], t0, t1)
    fig.suptitle(f"{SRC['title']}Model dye, alpha, model ENT and ddPCR ENT (day 1) — {span}")
    fig.text(0.01, 0.004, f"Right (dye) axis = left (ENT) axis / {ALPHA0:.3g}, so the dye line sits on the model ENT "
             "line when alpha is the constant value; the gap between them is log10(alpha / 1.413e8).\nAlpha panels: "
             "model ENT / dye of the run behind each day-1 hour; dots: each sample's ddPCR ENT / mean model dye within "
             f"±{PAIR_HOURS} h.\nAlpha is the geometric mean of these dots over the 30 days before a run, at the "
             "ddPCR stations.",
             fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("wrote", out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", help="Start date YYYY-MM-DD (Pacific); not with --duration")
    p.add_argument("--end", default="today", help="End date YYYY-MM-DD or 'today', inclusive (default today)")
    p.add_argument("--duration", type=int, help="Days ending on --end (default: from the first run with alpha)")
    p.add_argument("--only", choices=("alpha", "components"), help="Make only one of the two plots")
    p.add_argument("--outdir", default=PLOT_DIR, help="Output folder (default plots/)")
    p.add_argument("--tag", help="File name tag instead of <start>_<end>, e.g. 40day -> alpha_40day.png")
    p.add_argument("--backcalc", action="store_true",
                   help="Back-calculated alpha and model ENT from 2025-01-01 (same names as the issued plots)")
    args = p.parse_args()
    if args.backcalc:
        use_backcalc()
    end = pd.Timestamp.now(TZ).tz_localize(None).normalize() if args.end == "today" else pd.Timestamp(args.end)
    if args.start and args.duration:
        p.error("use --start or --duration, not both")
    start = (pd.Timestamp(args.start) if args.start else
             end - pd.Timedelta(days=args.duration - 1) if args.duration else first_date())
    start = max(start, first_date())          # no alpha before its first day
    t0, t1 = start.tz_localize(TZ), (end + pd.Timedelta(days=1)).tz_localize(TZ)
    if t1 <= t0:
        p.error("--end must be on or after --start")
    os.makedirs(args.outdir, exist_ok=True)
    tag = args.tag or f"{start:%Y%m%d}_{end:%Y%m%d}"
    span = f"{start:%Y-%m-%d} to {end:%Y-%m-%d}"
    if args.only != "components":
        plot_alpha_history(t0, t1, os.path.join(args.outdir, f"{SRC['prefix']}alpha_{tag}.png"), span)
    if args.only != "alpha":
        plot_components(t0, t1, os.path.join(args.outdir, f"{SRC['prefix']}ent_components_{tag}.png"), span)


if __name__ == "__main__":
    main()
