#!/usr/bin/env python3
"""PFM DA test run surface currents (LV3 or LV4, top 2 m) vs HF radar 6, 2 or 1 km, every 6 hours.

The operational QC-website figure of ~/modelQC/HFRadar/plot_model_vs_hfr.py (same panels, model depth,
interpolation, arrows, HFR sources, moorings and stats; its code is imported, not copied), with the model
taken from the PFM DA test run instead of the operational run:

  /dataSIO/PFM_Simulations/Archive/DA/PFM_testing/<LV>_His/<LV>_ocean_his_YYYYMMDD0000_testing.nc
  (daily 00 UTC runs from 2026-10-19; 1-day runs until 2026-11-02, 5-day runs after)

Each panel: day 1 of the DA run for the panel's UTC date, else day 2 of the previous DA run (marked in the
title, e.g. 2026-12-03 has no DA file). Model arrows are cached as for the operational run, with run label
DA<YYYYMMDD> so they never mix with the operational ones.

Two figures (--figure da compare; default both):
  da       DA vs HFR and moorings, as the operational figure:     Model_vs_HFR<res>km_<LV>_DA_...
  compare  operational (orange) and DA (blue) model arrows with HFR (red) and moorings in the same panels;
           titles: n HFR cells, mean speed DA/ops/HFR, RMS vector difference vs HFR of each run:
                                                                  Compare_ops_DA_HFR<res>km_<LV>_...
Website (plots_web/, only the newest kept): <name>_<YYYYMMDD>.png; date range (plots/, 3-day pages):
<name>_<first>_<last>.png

  python plot_da_vs_hfr.py                               # all 6 figures, rows: day before yesterday .. today
  python plot_da_vs_hfr.py --res 6 --level LV4
  python plot_da_vs_hfr.py --date 2026-11-20             # rows 18-20 Nov, kept (not removed)
  python plot_da_vs_hfr.py --start 2026-10-19 --end today --res 6   # 3-day pages into plots/
"""
import argparse
import datetime as DT
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import qc_paths  # noqa: F401,E402  (puts ~/modelQC/HFRadar on sys.path)
import plot_model_vs_hfr as H  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_WEB = os.path.join(HERE, "plots_web")
OUT_RANGE = os.path.join(HERE, "plots")
DA_DIR = "/dataSIO/PFM_Simulations/Archive/DA/PFM_testing/{lv}_His"
FIRST_DA = DT.date(2026, 10, 19)


def da_history_files(lv, day):
    """[(start, path)] of the DA run started on this UTC date (00 UTC only)."""
    f = os.path.join(DA_DIR.format(lv=lv), f"{lv}_ocean_his_{day:%Y%m%d}0000_testing.nc")
    return [(DT.datetime.combine(day.date() if isinstance(day, DT.datetime) else day, DT.time()), f)] \
        if os.path.exists(f) else []


def da_run_id(lv, f):
    """Run label and cache key: DA<YYYYMMDD> (never the same as an operational run's)."""
    return "DA" + os.path.basename(f)[len(lv) + 11:len(lv) + 19]


# the operational code looks these up at call time: point it at the DA (or operational) files
OPS = (H.history_files, H.run_id)
DA = (da_history_files, da_run_id)


def use(src):
    H.history_files, H.run_id = src


use(DA)

# comparison figure: operational orange, DA blue, HF radar red; moorings recoloured away from blue
CMP_COLOR = {"ops": "#f39c12", "da": "#1f6fd6"}   # ops orange (not the red-orange of the other DA plots: HFR is red)
CMP_LW = {"ops": 0.9, "da": 1.0}
CMP_ALPHA = 0.55       # DA arrows see-through: the operational ones under them stay visible
CMP_MOOR = {"SBOO": "#8e44ad", "PLOO": "#009e73", "DelMar": "#e377c2"}


def plot_level(lv, end_day, out_dir, name, res=6):
    """H.plot_level with DA labels: last panel end_day 00:00 local, into out_dir/<name>.png."""
    C, P = H.prepare(lv, H.panels(lv, end_day), None, res)
    xlim, ylim = C["xlim"], C["ylim"]
    sp = [np.hypot(p["mu"], p["mv"]).ravel() for p in P if p["run"]] + \
         [np.hypot(*p["h"]).ravel() for p in P if p.get("h") is not None] + \
         [np.array([np.hypot(u, v) for _, _, u, v in p["moor"].values()]) for p in P]
    qscale = H.qscale_for(C, np.nanpercentile(np.concatenate(sp), 95))
    aspect = (ylim[1] - ylim[0]) * H.KM_LAT / C["width_km"]
    pw = H.PANEL_IN.get((lv, res), 4.6)
    fs = pw / 4.6
    fig, axes = plt.subplots(3, 4, figsize=(4 * pw, 3 * pw * aspect + 1.6 * fs), sharex=True, sharey=True)
    for ax, p in zip(axes.ravel(), P):
        H.draw_panel(ax, p, C, qscale, fontsize=11 * fs)
        if p["run"] is None:                       # "no LV4 run" -> "no DA run"
            for t in ax.texts:
                t.set_text(f"no DA {lv} run")
    H.speed_key(axes[0, 0], qscale, C, fontsize=10.5 * fs)
    for r in range(3):
        axes[r, 0].set_ylabel("latitude", fontsize=12 * fs)
    for c in range(4):
        axes[-1, c].set_xlabel("longitude", fontsize=12 * fs)
    for ax in axes.ravel():
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(labelsize=11 * fs)
    handles = H.legend_handles(C)
    handles[0].set_label(handles[0].get_label().replace(f"PFM {lv}", f"PFM DA {lv}"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=12 * fs,
               title="Circle with no arrow = no mooring data that hour", title_fontsize=11 * fs)
    fig.suptitle(f"Surface currents: PFM DA {lv} vs HF radar {res} km and moorings, every 6 h, local time, "
                 f"{P[0]['tl']:%d %b %H:%M} to {P[-1]['tl']:%d %b %H:%M %Z}\nModel: day 1 of the DA run for each "
                 f"panel's UTC date (day 2 of the previous DA run if marked).  Titles: HFR cells with both, "
                 f"mean speed model/HFR, RMS vector difference", fontsize=14 * fs)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=2.5 * fs)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("wrote", out)


def plot_compare(lv, end_day, out_dir, name, res=6):
    """Operational and DA model arrows with HF radar and moorings in the same panels (same layout as
    plot_level); titles: n HFR cells, mean speed DA / ops / HFR and RMS vector difference of each run."""
    use(OPS)
    C, P_ops = H.prepare(lv, H.panels(lv, end_day), None, res)
    use(DA)
    _, P_da = H.prepare(lv, H.panels(lv, end_day), None, res)
    xlim, ylim = C["xlim"], C["ylim"]
    sp = [np.hypot(p["mu"], p["mv"]).ravel() for p in P_ops + P_da if p["run"]] + \
         [np.hypot(*p["h"]).ravel() for p in P_ops + P_da if p.get("h") is not None] + \
         [np.array([np.hypot(u, v) for _, _, u, v in p["moor"].values()]) for p in P_ops]
    qscale = H.qscale_for(C, np.nanpercentile(np.concatenate(sp), 95))
    aspect = (ylim[1] - ylim[0]) * H.KM_LAT / C["width_km"]
    pw = H.PANEL_IN.get((lv, res), 4.6)
    fs = pw / 4.6
    moor0, model0 = dict(H.MOOR_COLOR), dict(H.MODEL_COLOR)
    H.MOOR_COLOR.update(CMP_MOOR)
    fig, axes = plt.subplots(3, 4, figsize=(4 * pw, 3 * pw * aspect + 1.9 * fs), sharex=True, sharey=True)
    try:
        for ax, po, pd_ in zip(axes.ravel(), P_ops, P_da):
            # background, moorings, HFR and the first run's arrows from the operational code
            base, other = ("ops", "da") if po["run"] else ("da", "ops")
            pb, pt = (po, pd_) if base == "ops" else (pd_, po)
            H.MODEL_COLOR[lv] = CMP_COLOR[base]
            H.draw_panel(ax, pb, C, qscale, fontsize=10 * fs)
            if pt["run"]:
                g = np.isfinite(pt["mu"])
                H.open_arrows(ax, C, C["lon_a"][g], C["lat_a"][g], pt["mu"][g], pt["mv"][g], qscale,
                              colors=CMP_COLOR[other], linewidths=CMP_LW[other] * C["thin"], zorder=5.5,
                              alpha=CMP_ALPHA if other == "da" else 1)
            for t in list(ax.texts):                 # "no LV4 run" text of the base panel
                t.remove()
            title = f"{po['tl']:%a %d %b %H:%M %Z}"
            day2 = [k for k, p in (("ops", po), ("DA", pd_)) if p["fc_day"] == 2]
            missing = [k for k, p in (("ops", po), ("DA", pd_)) if p["run"] is None]
            if day2:
                title += "  (" + ", ".join(day2) + " day 2)"
            if missing:
                title += "  (no " + ", ".join(missing) + " run)"
            if "stats" in po or "stats" in pd_:
                n, sh = (po.get("stats") or pd_["stats"])[0], (po.get("stats") or pd_["stats"])[2]
                sd = f"{pd_['stats'][1]:.2f}" if "stats" in pd_ else "-"
                so = f"{po['stats'][1]:.2f}" if "stats" in po else "-"
                rd = f"{pd_['stats'][3]:.2f}" if "stats" in pd_ else "-"
                ro = f"{po['stats'][3]:.2f}" if "stats" in po else "-"
                title += f"\nn={n}  speed DA/ops/HFR {sd}/{so}/{sh:.2f}\nrms diff DA {rd}, ops {ro} m/s"
            else:
                title += "\n" + ("no HFR yet" if po["t"] > H.now_utc() else "no HFR in domain") + "\n"
            ax.set_title(title, fontsize=10 * fs)
        H.speed_key(axes[0, 0], qscale, C, fontsize=10.5 * fs)
        for r in range(3):
            axes[r, 0].set_ylabel("latitude", fontsize=12 * fs)
        for c in range(4):
            axes[-1, c].set_xlabel("longitude", fontsize=12 * fs)
        for ax in axes.ravel():
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=11 * fs)
        sp_km = C["every"] * C["F"].dx_m / 1e3
        handles = [plt.Line2D([], [], color=CMP_COLOR["ops"], lw=1.4, label=f"PFM operational {lv}"),
                   plt.Line2D([], [], color=CMP_COLOR["da"], lw=1.4, alpha=CMP_ALPHA, label=f"PFM DA {lv}"),
                   plt.Line2D([], [], color=H.HFR_COLOR, lw=H.HFR_LW[lv] * C["thin"] + 0.4,
                              label=f"HF radar {res} km")]
        handles += [plt.Line2D([], [], color=H.MOOR_COLOR[s], lw=H.MOOR_LW, alpha=H.MOOR_ALPHA, marker="o",
                               mfc="none", label=f"{H.MOOR_NAME[s]} ADCP top layer (observed)") for s in H.MOORINGS[lv]]
        fig.legend(handles=handles, loc="lower center", ncol=3 + len(H.MOORINGS[lv]), frameon=False,
                   fontsize=12 * fs, title=f"Model: top {H.SURFACE_M:g} m mean, interpolated to ~100 m, arrows every "
                   f"{sp_km:.0f} km. Circle with no arrow = no mooring data that hour", title_fontsize=11 * fs)
        fig.suptitle(f"Surface currents: PFM operational vs PFM DA {lv} vs HF radar {res} km and moorings, every 6 h, "
                     f"local time, {P_ops[0]['tl']:%d %b %H:%M} to {P_ops[-1]['tl']:%d %b %H:%M %Z}\nModel: day 1 of "
                     f"each run for the panel's UTC date (day 2 of the previous run if marked).  Titles: HFR cells "
                     f"with all, mean speed, RMS vector difference vs HFR", fontsize=14 * fs)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=4.5 * fs)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"{name}.png")
        fig.savefig(out, dpi=130)
        print("wrote", out)
    finally:
        plt.close(fig)
        H.MOOR_COLOR.clear(); H.MOOR_COLOR.update(moor0)
        H.MODEL_COLOR.clear(); H.MODEL_COLOR.update(model0)
        use(DA)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--date", help="website figure: local date of the last row, YYYY-MM-DD (default today)")
    p.add_argument("--start", help="date range into plots/: first day YYYY-MM-DD (Pacific)")
    p.add_argument("--end", default="today", help="date range: last day, included, YYYY-MM-DD or 'today'")
    p.add_argument("--level", choices=H.LEVELS, nargs="+", default=list(H.LEVELS))
    p.add_argument("--res", type=int, choices=H.RES, nargs="+", default=list(H.RES),
                   help="HFR products, km (default all: 6, 2 and 1)")
    p.add_argument("--update-moorings", action="store_true", help="download new mooring obs from SIO first")
    p.add_argument("--figure", choices=("da", "compare"), nargs="+", default=["da", "compare"],
                   help="da: DA vs HFR (Model_vs_HFR..._DA); compare: operational + DA + HFR "
                        "(Compare_ops_DA_HFR...); default both")
    a = p.parse_args()
    if a.update_moorings:
        H.update_moorings(a.level)
    today = DT.datetime.now(H.LOCAL_TZ).date()
    for res in a.res:
        for lv in (lv for lv in a.level if lv in H.RES_LEVELS[res]):
            for kind in a.figure:
                base = f"Model_vs_HFR{res}km_{lv}_DA" if kind == "da" else f"Compare_ops_DA_HFR{res}km_{lv}"
                plot = plot_level if kind == "da" else plot_compare
                if a.start:                              # 3-day pages, as plot_model_vs_hfr_range.py
                    first = max(DT.datetime.strptime(a.start, "%Y-%m-%d").date(), FIRST_DA)
                    last = today if a.end == "today" else DT.datetime.strptime(a.end, "%Y-%m-%d").date()
                    while first <= last:
                        end_day = first + DT.timedelta(days=H.NROW)
                        plot(lv, end_day, OUT_RANGE, res=res,
                             name=f"{base}_{first:%Y%m%d}_{end_day - DT.timedelta(days=1):%Y%m%d}")
                        first = end_day
                    continue
                day = DT.datetime.strptime(a.date, "%Y-%m-%d").date() if a.date else today
                plot(lv, day + DT.timedelta(days=1), OUT_WEB, name=f"{base}_{day:%Y%m%d}", res=res)
                if not a.date:                           # daily run: keep only the newest for the website
                    for old in glob.glob(os.path.join(OUT_WEB, f"{base}_{'[0-9]' * 8}.png")):
                        if os.path.basename(old) != f"{base}_{day:%Y%m%d}.png":
                            os.remove(old)
                            print("removed", os.path.basename(old))

if __name__ == "__main__":
    main()
