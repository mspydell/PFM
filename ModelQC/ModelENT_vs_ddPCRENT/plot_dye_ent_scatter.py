#!/usr/bin/env python3
"""1x2 scatter, day 1: model dye vs ddPCR ENT (left) and model-derived ENT (Ent_dye) vs ddPCR ENT (right).

Default: the past 40 days (Pacific, both days included). Ent_dye is the issued one from the 2026-11-14 run on
and the back-calculated one before it (as the 40-day website plots, --fill-backcalc). Dye is the website
sites_dye_tot (Dye_ddPCRENT cache). Each past ddPCR sample is paired with the mean day-1 model value within
+-PAIR_HOURS h. The dye axis is the ENT axis / 1.413e8, so the grey line (dye = ENT / 1.413e8, the constant
alpha) is the diagonal of the left panel, as the 1:1 line is of the right one.
  python plot_dye_ent_scatter.py                       # -> plots/dye_ent_scatter_<start>_<end>.png
  python plot_dye_ent_scatter.py --start 2026-11-14 --end 2026-11-30
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_county_dye_ent import ALPHA0, load  # noqa: E402
from plot_dye_ddpcr import ENT_THRESHOLD, PAIR_HOURS, SITES, TZ, Y0, Y1, Y2  # noqa: E402
from plot_ent_ddpcr import (ENT_HIGH, PLOT_DIR, bands, ent_lims, loglog_fit, pairs, stats,  # noqa: E402
                            use_fill_backcalc)

DEFAULT_DAYS = 40
COLORS = ("tab:blue", "tab:orange", "tab:green")
MARKERS = ("o", "s", "^")
plt.rcParams.update({"font.size": 14, "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.labelsize": 15})


def r_n(x, y):
    if x.size < 3:
        return None
    return np.corrcoef(np.log10(x), np.log10(y))[0, 1], x.size


def panel(ax, model, obs, ylabel, kind):
    """Scatter of every beach on ax; kind 'dye' (dye categories, constant-alpha line) or 'ent' (1:1, ENT stats)."""
    xs, ys = [], []
    for (prefix, (site_name, station)), c, m in zip(SITES.items(), COLORS, MARKERS):
        x, y = pairs(model, obs[obs["station"] == station], f"{prefix}_day1")
        xs.append(x)
        ys.append(y)
        label = f"{site_name} ({station})"
        if kind == "ent" and stats(x, y):
            s = stats(x, y)
            label += f":\nr = {s['r']:.2f}, bias {s['bias']:+.2f}, same cat. {100 * s['hit']:.0f}% (n={s['n']})"
        elif r_n(x, y):
            label += ": r = {:.2f} (n={})".format(*r_n(x, y))
        ax.scatter(x, y, s=80, c=c, marker=m, edgecolors="black", linewidths=0.6, zorder=3, label=label)
    x, y = np.concatenate(xs), np.concatenate(ys)
    head = "Model dye, day 1" if kind == "dye" else "Model ENT (Ent_dye = alpha x dye), day 1"
    if kind == "ent" and stats(x, y):
        s = stats(x, y)
        head += f"\nall three: r = {s['r']:.2f}, bias {s['bias']:+.2f}, same cat. {100 * s['hit']:.0f}% (n={s['n']})"
    elif r_n(x, y):
        head += "\nall three: r = {:.2f} (n={})".format(*r_n(x, y))
    fit = loglog_fit(x, y)
    if fit:
        b, a, eq = fit
        xf = np.array([x.min(), x.max()])
        ax.plot(xf, 10 ** (a + b * np.log10(xf)), color="black", lw=1.5, ls="--", zorder=2)
        ax.text(0.02, 0.03, "Fit, all three: " + eq.replace("model", "dye" if kind == "dye" else "model"),
                transform=ax.transAxes, ha="left", va="bottom", fontsize=13, zorder=5,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="black"))
    ax.set_title(head, loc="left", fontsize=15)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", fontsize=12, framealpha=0.9)
    return x, y


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", help="Start date YYYY-MM-DD (Pacific); not with --duration")
    p.add_argument("--end", default="today", help="End date YYYY-MM-DD or 'today', inclusive (default today)")
    p.add_argument("--duration", type=int, help=f"Days, ending on --end (default {DEFAULT_DAYS} unless --start)")
    p.add_argument("--out", help="Output PNG (default: plots/dye_ent_scatter_<start>_<end>.png)")
    args = p.parse_args()
    use_fill_backcalc()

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
    t1 = end + pd.Timedelta(days=1)

    dye, ent, obs = load(start, t1)
    obs = obs[obs["time"] < min(t1, pd.Timestamp.now(TZ))]
    fig, (axd, axe) = plt.subplots(1, 2, figsize=(17, 10.5))

    xd, yd = panel(axd, dye, obs, "Model total dye (day 1)", "dye")
    xe, ye = panel(axe, ent, obs, "Model ENT, Ent_dye (copies/100 ml, day 1)", "ent")
    lo, hi = ent_lims(xd, xe, ye, yd * ALPHA0)
    lo = min(lo, 10.0 ** np.floor(np.log10(min(np.concatenate([xd, xe, ye, yd * ALPHA0]).min(), lo))))

    # left: dye categories as bands, grey = constant alpha (dye = ENT / 1.413e8)
    axd.axhspan(Y0 / 100, Y1, color="green", alpha=0.2, lw=0)
    axd.axhspan(Y1, Y2, color="yellow", alpha=0.3, lw=0)
    axd.axhspan(Y2, 1.0, color="red", alpha=0.2, lw=0)
    axd.plot([lo, hi], [lo / ALPHA0, hi / ALPHA0], color="gray", lw=1, zorder=2)
    axd.set_ylim(lo / ALPHA0, hi / ALPHA0)
    # right: ENT categories, 1:1
    bands(axe)
    axe.plot([lo, hi], [lo, hi], color="gray", lw=1, zorder=2)
    axe.set_ylim(lo, hi)
    for ax in (axd, axe):
        ax.axvline(ENT_THRESHOLD, color="red", lw=0.8, ls=":")
        ax.axvline(ENT_HIGH, color="red", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_box_aspect(1)
        ax.set_xlabel("ddPCR ENT (copies/100 ml)")
        ax.grid(True, which="major", color="gray", lw=0.6, alpha=0.5)
        ax.set_axisbelow(True)

    fig.suptitle(f"PFM model dye and model ENT vs ddPCR Enterococcus, day 1 — "
                 f"{start:%Y-%m-%d} to {end:%Y-%m-%d}", fontsize=18)
    fig.text(0.01, 0.01, f"Each ddPCR sample paired with the mean day-1 model value within ±{PAIR_HOURS} h. r: Pearson "
             f"correlation of the log10 values; bias: mean log10(model/ddPCR); same cat.: same risk band "
             f"(<{ENT_THRESHOLD}, {ENT_THRESHOLD}-1e5, ≥1e5).\nLeft: dye axis = ENT axis / 1.413e8, grey line "
             f"dye = ENT / 1.413e8 (constant alpha), bands = dye categories (1e-5, 1e-3).\nRight: grey 1:1, bands = "
             f"ENT categories; Ent_dye issued from the 2026-11-14 run on, back-calculated alpha before it.\n"
             f"Dashed: least-squares line of the three beaches in log-log space, (±) standard errors. "
             f"Dotted: ddPCR category limits.", fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    out = args.out or os.path.join(PLOT_DIR, f"dye_ent_scatter_{start:%Y%m%d}_{end:%Y%m%d}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
