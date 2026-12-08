#!/usr/bin/env python3
"""Images for the LV4 forecast movies: surface dye_01, dye_02 and temperature with surface current
vectors, and Hwave with wave-direction arrows.

The LV4 counterpart of sdpm_py_util/generate_PFM_images_LV123.py: it only makes the images (the
movies are made elsewhere, make_movies.sh). Same file names as before, so make_movies.sh and
copy_forecast_to_dataSIO.sh need no change:
    <out>/his_<var>_LV4_<YYYYMMDDHH of the run>_<hhh>hr.png     var = dye_01, dye_02, tempuv, Hwave
one every --every hours (default 2) from hour 0 to the end of the run.

- Maps are in lon/lat with the true aspect ratio (1 km is the same length east-west and north-south).
- Colours: the top model layer (dye as log10 of the fraction, temperature in C) and Hwave (m).
- Current vectors: the top-layer velocity rotated to east/north and averaged over --dx km boxes
  (default 1 km) of wet cells; boxes less than half wet get no arrow. One arrow scale for the whole
  movie, with a key arrow.
- Every image of a variable has the same size in pixels, both even (ffmpeg libx264 / yuv420p).
- Times are the run's UTC times shown in Pacific time (PDT/PST).

  python generate_PFM_images_LV4.py                         # from the forecast pickle, as the LV123 script
  python generate_PFM_images_LV4.py --his /dataSIO/PFM_Simulations/Archive/LV4_His/LV4_ocean_his_202611300000.nc \\
      --out images                                          # any history file (testing)
  python generate_PFM_images_LV4.py --his ... --out images --vars dye_01 --hours 60 --dx 2
"""
import argparse
import datetime as DT
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

try:                                              # cmocean colour maps; turbo if cmocean is missing
    import cmocean  # noqa: E402
    # thermal without its near-black end, so the black current arrows stay visible
    CMAP_TEMP, CMAP_HS = cmocean.tools.crop_by_percent(cmocean.cm.thermal, 15, which="min"), cmocean.cm.amp
except ImportError:
    CMAP_TEMP = CMAP_HS = plt.get_cmap("turbo")

PKL = "/scratch/PFM_Simulations/forecast_info.pkl"
GRID = "/dataSIO/PFM_Simulations/Grid/GRID_SDTJRE_LV4_mss_oct2024.nc"   # default without the pickle
TZ = ZoneInfo("America/Los_Angeles")
VARS = ("dye_01", "dye_02", "tempuv", "Hwave")
NAMES = {"dye_01": "dye_01 (Punta Bandera)", "dye_02": "dye_02 (Tijuana River)",
         "tempuv": "temperature", "Hwave": "significant wave height H$_s$"}
VECTORS = ("dye_01", "dye_02", "tempuv")          # images with current vectors
DYE_LEVELS = np.arange(-5.5, -0.99, 0.5)          # log10 dye, as the earlier LV4 images
KM_LAT = 110.57                                   # km per degree latitude
FIG_W, DPI = 7.2, 150                             # figure width (in) and resolution; height from the domain
ISOBATHS = (10, 20, 50)                           # m, as in the HF radar figures
ISO_COLOR = "0.25"
TEMP_DEPTH = 10                                   # m: temperature colour range from water this deep
QKEY = 0.5                                        # key arrow, m/s
ARROW_SPAN = 1.2                                  # the 95th percentile speed is drawn this many boxes long
LAND, DRY = "#d9d4cc", "#ece8e1"                  # land (grid mask) and dry intertidal cells
ARROW_COLOR = "0.05"
FS_TITLE, FS_LABEL, FS_TICK, FS_KEY = 13, 12, 11, 11  # font sizes (pt)
ARROW_STYLE = dict(width=0.0026, headwidth=5, headlength=6, headaxislength=5.5)  # heads in shaft widths
WAVE_SPAN = 0.8                                   # wave-direction arrows (all one length): this many boxes long
WAVE_MIN_HS = 0.2                                 # m: no wave-direction arrow where the box-mean Hs is lower (bay)
# surfzone currents (dye and temperature images): transects along the open coast, method of
# Hydro_QC/Surfzone_Shelf_Currents_Dye (shoreline to the first Hs maximum, depth-averaged current)
SZ_STATIONS = {"IB Pier": (-117.133, 32.5787), "Guard shack": (-117.1398, 32.6249),   # as in that QC code
               "Avenida Lunar": (-117.1723, 32.674066)}
SZ_BEND_LAT = 32.655                              # coast north-south below this latitude, east-west (Coronado) above
SZ_WEST_LON = -117.215                            # Coronado coast ends here (west: the bay entrance)
SZ_DS, SZ_LAND, SZ_MAX, SZ_K = 7.0, 100.0, 800.0, 4  # m spacing, m onshore, m offshore, nearest cells
# zoom panels, right of the full map at its height: lon, lat limits, title, key arrow position (axes, on a
# white box). They overlap at 32.54-32.57 N, so both hold the whole Tijuana River mouth (32.555-32.56 N).
ZOOMS = (dict(tag="A", lon=(-117.195, -117.115), lat=(32.54, 32.685), key=(0.85, 0.935),
              title="A: Avenida Lunar to the border"),
         dict(tag="B", lon=(-117.16, -117.08), lat=(32.42, 32.57), key=(0.85, 0.15),
              title="B: Tijuana River mouth to south end"))
SZ_SKIP = ((-117.128, 32.557, 500.0),)           # lon, lat, radius m: no regular surfzone point (Tijuana River mouth)
SZ_STYLE = dict(color="white", edgecolor="black", linewidth=0.6)          # surfzone arrows
SZ_STATION_STYLE = dict(color="#29c4e6", edgecolor="black", linewidth=0.6)  # station arrows


def km_lon(lat):
    return KM_LAT * np.cos(np.radians(lat))


def load_grid(path):
    with nc.Dataset(path) as g:
        G = {k: np.asarray(g[k][:], float) for k in ("lon_rho", "lat_rho", "angle", "mask_rho", "h")}
    G["wet"] = G["mask_rho"] == 1
    return G


class Boxes:
    """--dx km boxes on a regular lon/lat grid over the domain; each wet rho point belongs to one."""

    def __init__(self, G, dx_km):
        self.dx_km = dx_km
        lon, lat = G["lon_rho"], G["lat_rho"]
        lat0 = lat.mean()
        self.dlon, self.dlat = dx_km / km_lon(lat0), dx_km / KM_LAT
        self.lon0, self.lat0 = lon.min(), lat.min()
        ni = int(np.ceil((lon.max() - self.lon0) / self.dlon))
        nj = int(np.ceil((lat.max() - self.lat0) / self.dlat))
        i = np.clip(((lon - self.lon0) / self.dlon).astype(int), 0, ni - 1)
        j = np.clip(((lat - self.lat0) / self.dlat).astype(int), 0, nj - 1)
        self.box = (j * ni + i).ravel()
        self.n = ni * nj
        self.shape = (nj, ni)
        self.cells = np.bincount(self.box, minlength=self.n)            # rho points per box (wet or not)
        self.lon = self.lon0 + (np.arange(ni) + 0.5) * self.dlon
        self.lat = self.lat0 + (np.arange(nj) + 0.5) * self.dlat
        # nearest rho point to each box centre (flat index), distances in km
        from scipy.spatial import cKDTree
        kl = km_lon(lat0)
        X, Y = np.meshgrid(self.lon, self.lat)
        _, self.centre = cKDTree(np.column_stack([lon.ravel() * kl, lat.ravel() * KM_LAT])).query(
            np.column_stack([X.ravel() * kl, Y.ravel() * KM_LAT]))

    def mean(self, f, wet):
        """Box means of f over the wet cells; NaN where under half of the box's cells are wet."""
        ok = (wet & np.isfinite(f)).ravel()
        cnt = np.bincount(self.box[ok], minlength=self.n)
        s = np.bincount(self.box[ok], weights=f.ravel()[ok], minlength=self.n)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(cnt >= 0.5 * np.maximum(self.cells, 1), s / cnt, np.nan)
        return m.reshape(self.shape)


def surface_uv(d, rec, G):
    """Top-layer east/north velocity (m/s) at rho points; NaN on the edge rows/columns."""
    u = np.ma.filled(d["u"][rec, -1].astype(float), np.nan)
    v = np.ma.filled(d["v"][rec, -1].astype(float), np.nan)
    ur = np.full(G["angle"].shape, np.nan)
    vr = np.full(G["angle"].shape, np.nan)
    ur[:, 1:-1] = 0.5 * (u[:, :-1] + u[:, 1:])
    vr[1:-1, :] = 0.5 * (v[:-1, :] + v[1:, :])
    ca, sa = np.cos(G["angle"]), np.sin(G["angle"])
    return ur * ca - vr * sa, ur * sa + vr * ca


# ----------------------------------------------------------------------------- surfzone currents
def _opening(a, n=13):
    """Running minimum then running maximum over n points: removes landward bumps narrower than n
    points, where a ray runs up an inlet (Tijuana River mouth), and keeps the rest of the coast."""
    def run(f, x):
        return f(np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2, mode="edge"), n), axis=1)
    return run(np.max, run(np.min, a))


def open_coast(G, step_m=25.0):
    """Points (lon, lat) along the open-ocean coast, south to north and then west along Coronado: the
    first land met by eastward rays (south of SZ_BEND_LAT) and by northward rays (Coronado, east of
    SZ_WEST_LON), filtered (_opening) so the Tijuana River mouth and other inlets do not pull the line inland."""
    from scipy.spatial import cKDTree
    lon, lat, wet = G["lon_rho"], G["lat_rho"], G["wet"]
    clat = np.cos(np.radians(lat.mean()))
    tree = cKDTree(np.column_stack([lon.ravel() * clat, lat.ravel()]))
    dl = step_m / 1000 / KM_LAT                                  # ray step in degrees latitude

    def first_land(x, y):                                        # rays: rows of points, first land point of each
        d, i = tree.query(np.column_stack([x.ravel() * clat, y.ravel()]))
        land = (~wet.ravel()[i] & (d < 2 * dl)).reshape(x.shape)
        k = np.argmax(land, axis=1)
        return np.where(land.any(axis=1), k, -1)

    # eastward rays, south of the bend
    la = np.arange(lat.min() + 2 * dl, SZ_BEND_LAT, dl * 4)
    lo = np.arange(lon.min(), lon.max(), dl / clat)
    k = first_land(np.broadcast_to(lo, (len(la), len(lo))), np.broadcast_to(la[:, None], (len(la), len(lo))))
    ok = k > 0
    east = np.column_stack([_opening(lo[k[ok]]), la[ok]])
    # northward rays along Coronado, from the bend westward
    lo2 = np.arange(east[-1, 0] - dl / clat * 4, SZ_WEST_LON, -dl / clat * 4)
    la2 = np.arange(SZ_BEND_LAT - 0.03, lat.max(), dl)
    k2 = first_land(np.broadcast_to(lo2[:, None], (len(lo2), len(la2))), np.broadcast_to(la2, (len(lo2), len(la2))))
    ok2 = k2 > 0
    north = np.column_stack([lo2[ok2], _opening(la2[k2[ok2]])])
    north = north[north[:, 1] > SZ_BEND_LAT - 0.005]              # only where the coast runs east-west
    return np.vstack([east, north])


def surfzone_transects(G, spacing_km, stations=None):
    """Cross-shore transects every spacing_km along the open coast (plus the named stations): for each,
    the transect points (offshore distance s, m), their K nearest rho cells and weights, the nearest
    cell (wet/dry) and the lon/lat of the points. Normal to the smoothed coast; offshore = deeper side."""
    from scipy.spatial import cKDTree
    stations = SZ_STATIONS if stations is None else stations
    lon, lat, h, wet = G["lon_rho"], G["lat_rho"], G["h"], G["wet"]
    lat0 = lat.mean()
    mx, my = km_lon(lat0) * 1000, KM_LAT * 1000                  # m per degree
    coast = open_coast(G)
    xy = np.column_stack([(coast[:, 0] - coast[0, 0]) * mx, (coast[:, 1] - coast[0, 1]) * my])
    # smooth the coast (about 500 m) before taking directions
    n = max(3, int(round(500 / np.median(np.hypot(*np.diff(xy, axis=0).T)))) | 1)
    ker = np.ones(n) / n
    sm = np.column_stack([np.convolve(np.pad(xy[:, c], n // 2, mode="edge"), ker, "valid") for c in (0, 1)])
    dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(sm, axis=0).T))])
    pick = list(np.arange(spacing_km * 500, dist[-1], spacing_km * 1000))   # first point half a spacing in
    for slon, slat, rad in SZ_SKIP:                              # inlets: transects would run up the channel
        x0, y0 = (slon - coast[0, 0]) * mx, (slat - coast[0, 1]) * my
        pick = [d for d in pick if np.hypot(np.interp(d, dist, sm[:, 0]) - x0, np.interp(d, dist, sm[:, 1]) - y0) > rad]
    names = [None] * len(pick)
    tree_c = cKDTree(sm)
    for name, (slon, slat) in stations.items():                  # the stations, at their nearest coast point
        pick.append(dist[tree_c.query([(slon - coast[0, 0]) * mx, (slat - coast[0, 1]) * my])[1]])
        names.append(name)
    tree = cKDTree(np.column_stack([(lon.ravel() - coast[0, 0]) * mx, (lat.ravel() - coast[0, 1]) * my]))
    s = np.arange(-SZ_LAND, SZ_MAX + SZ_DS / 2, SZ_DS)
    out = []
    for d0, name in zip(pick, names):
        p0 = np.array([np.interp(d0, dist, sm[:, 0]), np.interp(d0, dist, sm[:, 1])])
        t = np.array([np.interp(d0 + 100, dist, sm[:, c]) - np.interp(d0 - 100, dist, sm[:, c]) for c in (0, 1)])
        t /= np.hypot(*t)
        off = np.array([t[1], -t[0]])

        def side(sign):                                         # summed wet depth 100-600 m to one side
            i = tree.query(p0 + np.arange(100, 601, 100)[:, None] * sign * off)[1]
            return np.where(wet.ravel()[i], h.ravel()[i], 0).sum()
        if side(-1) > side(1):
            off = -off
        pts = p0 + s[:, None] * off
        dd, idx = tree.query(pts, k=SZ_K)
        out.append(dict(name=name, spacing=spacing_km, s=s, idx=np.unravel_index(idx, lon.shape), w=1 / np.maximum(dd, 1) ** 2,
                        near=np.unravel_index(idx[:, 0], lon.shape),
                        lon=pts[:, 0] / mx + coast[0, 0], lat=pts[:, 1] / my + coast[0, 1]))
    return out


def depth_avg_uv(d, rec, G):
    """Depth-averaged east/north velocity (ubar, vbar; m/s) at rho points, mean of the wet faces only."""
    def faces(var, mask):
        a = np.ma.filled(d[var][rec].astype(float), np.nan)
        return np.where(np.asarray(d[mask][rec]) > 0, a, np.nan)

    def fmean(a, b):
        n = np.isfinite(a).astype(float) + np.isfinite(b)
        with np.errstate(invalid="ignore"):
            return np.where(n > 0, (np.nan_to_num(a) + np.nan_to_num(b)) / n, np.nan)
    u, v = faces("ubar", "wetdry_mask_u"), faces("vbar", "wetdry_mask_v")
    ur = np.full(G["angle"].shape, np.nan)
    vr = np.full(G["angle"].shape, np.nan)
    ur[:, 1:-1] = fmean(u[:, :-1], u[:, 1:])
    vr[1:-1, :] = fmean(v[:-1, :], v[1:, :])
    ca, sa = np.cos(G["angle"]), np.sin(G["angle"])
    return ur * ca - vr * sa, ur * sa + vr * ca


def surfzone_currents(trs, ue, vn, hs, wet):
    """Mean depth-averaged east/north current over the surfzone of each transect: from the shoreline
    (last wet point of the wet run from offshore) to the first local Hs maximum going offshore (higher
    than the points 2 before and 2 after it; else the largest Hs), as in
    Hydro_QC/Surfzone_Shelf_Currents_Dye. -> lon, lat (middle of the surfzone), u, v, names."""
    res = []
    for tr in trs:
        jj, ii = tr["idx"]

        def idw(f):
            v = f[jj, ii]
            w = np.where(np.isfinite(v), tr["w"], 0)
            with np.errstate(invalid="ignore"):
                return np.where(w.sum(1) > 0, (np.nan_to_num(v) * w).sum(1) / w.sum(1), np.nan)
        wt = wet[tr["near"]]
        run = np.flip(np.cumprod(np.flip(wt))).astype(bool)
        if not run.any():
            continue
        k0 = int(np.argmax(run))
        hsn = idw(hs)[k0:]
        km = next((k for k in range(2, len(hsn) - 2) if hsn[k] > hsn[k - 2] and hsn[k] > hsn[k + 2]), None)
        if km is None:
            if not np.isfinite(hsn).any():
                continue
            km = int(np.nanargmax(hsn))
        seg = slice(k0, k0 + km + 1)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            u, v = np.nanmean(idw(ue)[seg]), np.nanmean(idw(vn)[seg])
        if np.isfinite(u) and np.isfinite(v):
            mid = k0 + km // 2
            res.append((tr["lon"][mid], tr["lat"][mid], u, v, tr["name"]))
    return res


def run_times(path):
    with nc.Dataset(path) as d:
        t = nc.num2date(d["ocean_time"][:], d["ocean_time"].units, only_use_cftime_datetimes=False)
    # to the nearest minute: some runs store 00:59:59.9999 for 01:00
    return [DT.datetime(x.year, x.month, x.day, x.hour, x.minute, tzinfo=DT.timezone.utc)
            + DT.timedelta(minutes=round((x.second + x.microsecond / 1e6) / 60)) for x in t]


def percentiles(path, var, recs, lo=1, hi=99, where=None):
    """lo-th and hi-th percentile of the top layer (or 2-D var) over the wet cells of the records (and
    where `where`, a boolean rho-point array, is True)."""
    vals = []
    with nc.Dataset(path) as d:
        for r in recs:
            x = d[var][r] if d[var].ndim == 3 else d[var][r, -1]
            w = np.asarray(d["wetdry_mask_rho"][r]) > 0
            if where is not None:
                w &= where
            x = np.ma.filled(x.astype(float), np.nan)[w]
            vals.append(x[np.isfinite(x)])
    return np.percentile(np.concatenate(vals), [lo, hi])


def nice(lo, hi, n=20):
    """Round colour levels from lo to hi, about n steps."""
    raw = (hi - lo) / n
    e = 10 ** np.floor(np.log10(raw))
    step = next(m * e for m in (1, 2, 2.5, 5, 10) if m * e >= raw)
    return np.arange(np.floor(lo / step) * step, np.ceil(hi / step) * step + step / 2, step)


def layout(G, zooms=ZOOMS):
    """Figure size (in), the axes boxes of the full map and of the zooms (figure fractions), and the
    lon/lat limits of the map, for the true aspect ratio; the zooms have the map's height, to its right."""
    lon, lat = G["lon_rho"], G["lat_rho"]
    xlim, ylim = (lon.min(), lon.max()), (lat.min(), lat.max())
    c = km_lon(np.mean(ylim)) / KM_LAT                            # east-west km per north-south km of a degree
    left, gap, ylab, top, bottom = 1.0, 0.25, 0.95, 1.05, 1.95   # margins (in): ticks, gap, zoom lat labels, title, colour bar
    map_w = FIG_W - 1.3
    map_h = map_w * (ylim[1] - ylim[0]) / ((xlim[1] - xlim[0]) * c)
    zw = [map_h * (z["lon"][1] - z["lon"][0]) * c / (z["lat"][1] - z["lat"][0]) for z in zooms]
    fig_w = left + map_w + (sum(gap + w + ylab for w in zw) if zooms else 0.3)
    fig_w = np.ceil(fig_w * DPI / 2) * 2 / DPI                   # even numbers of pixels
    fig_h = np.ceil((map_h + top + bottom) * DPI / 2) * 2 / DPI
    main = [left / fig_w, bottom / fig_h, map_w / fig_w, map_h / fig_h]
    zooms, x = [], left + map_w
    for w in zw:
        zooms.append([(x + gap) / fig_w, bottom / fig_h, w / fig_w, map_h / fig_h])
        x += gap + w + ylab
    return (fig_w, fig_h), main, zooms, (xlim, ylim)


def panel(ax, var, G, wet, f, cmap, norm, P, xlim, ylim, tick, zoom, key=(0.92, 0.07, 0.075)):
    """One map: colours f, land, isobaths and the arrows of P (dict: B, Bw, scale, sz, ue, vn, dw) in
    xlim, ylim. Returns the colour mesh."""
    lon, lat = G["lon_rho"], G["lat_rho"]
    if zoom:                                                     # only the cells near the zoom area
        pad = 0.01
        jj, ii = np.nonzero((lon >= xlim[0] - pad) & (lon <= xlim[1] + pad) & (lat >= ylim[0] - pad) & (lat <= ylim[1] + pad))
        sl = (slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1))
    else:
        sl = (slice(None), slice(None))
    lo, la, gw, w, ff = lon[sl], lat[sl], G["wet"][sl], wet[sl], f[sl]
    ax.set_facecolor("white")
    ax.pcolormesh(lo, la, np.where(gw, np.nan, 1.0), cmap=ListedColormap([LAND]), shading="nearest", rasterized=True)
    ax.pcolormesh(lo, la, np.where(gw & ~w, 1.0, np.nan), cmap=ListedColormap([DRY]), shading="nearest", rasterized=True)
    m = ax.pcolormesh(lo, la, ff, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    ax.contour(lo, la, G["mask_rho"][sl], [0.5], colors="0.35", linewidths=0.6)
    iso = ax.contour(lo, la, np.where(gw, G["h"][sl], np.nan), ISOBATHS, colors=ISO_COLOR, linewidths=0.5, zorder=3)
    ax.clabel(iso, fmt="%g m", fontsize=8, inline=True, inline_spacing=2)
    cosl = np.cos(np.radians(np.mean(ylim)))       # v times cos(lat): a degree of latitude is drawn 1/cos(lat) longer

    def inside(X, Y):
        return (X >= xlim[0]) & (X <= xlim[1]) & (Y >= ylim[0]) & (Y <= ylim[1])

    if var in VECTORS:
        B = P["B"]
        um, vm = B.mean(P["ue"], wet), B.mean(P["vn"], wet)
        X, Y = np.meshgrid(B.lon, B.lat)
        k = inside(X, Y)
        q = ax.quiver(X[k], Y[k], um[k], vm[k] * cosl, angles="xy", scale_units="xy", scale=P["scale"],
                      color=ARROW_COLOR, zorder=4, **ARROW_STYLE)
        sz = [p for p in P["sz"] if inside(p[0], p[1])]
        for named, style in ((False, SZ_STYLE), (True, SZ_STATION_STYLE)):
            pts = [p for p in sz if (p[4] is not None) == named]  # surfzone, same scale; stations in blue
            if pts:
                x, y, u, v, _ = map(np.array, zip(*pts))
                ax.quiver(x, y, u, v * cosl, angles="xy", scale_units="xy", scale=P["scale"], pivot="tail",
                          zorder=5, **{**ARROW_STYLE, "width": 0.0034}, **style)
        for x, y, _, _, name in sz:
            if name:
                ax.annotate(name, (x, y), xytext=(14, 0), textcoords="offset points", fontsize=FS_KEY - 2,
                            va="center", ha="left", zorder=6, color="black",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        # key arrow (key: axes position), on a white box
        qk = ax.quiverkey(q, key[0], key[1], QKEY, f"{QKEY:g} m/s", labelpos="N",
                          coordinates="axes", fontproperties={"size": FS_KEY})
        qk.set_zorder(9)
        hw = key[2] if len(key) > 2 else 0.13                    # half width of the white box (axes)
        ax.add_patch(plt.Rectangle((key[0] - hw, key[1] - 0.022), 2 * hw, 0.065, transform=ax.transAxes,
                                   fc="white", ec="0.4", lw=0.6, alpha=0.85, zorder=8))
    if var == "Hwave":
        # direction of travel (Dwave + 180), box mean of unit vectors, drawn all one length
        Bw = P["Bw"]
        um, vm = Bw.mean(-np.sin(P["dw"]), wet), Bw.mean(-np.cos(P["dw"]), wet)
        r = np.hypot(um, vm)
        with np.errstate(invalid="ignore", divide="ignore"):
            um, vm = um / r, vm / r
            small = Bw.mean(f, wet) < WAVE_MIN_HS
            # also none where the box centre (the arrow's position) is land, dry or calm: boxes that straddle
            # the coast, the TJ estuary or the bay mouth get their mean from the ocean cells beside it
            hc = np.where(wet.ravel()[Bw.centre], f.ravel()[Bw.centre], np.nan).reshape(Bw.shape)
            small |= ~(hc >= WAVE_MIN_HS)
        um[small] = vm[small] = np.nan
        X, Y = np.meshgrid(Bw.lon, Bw.lat)
        k = inside(X, Y)
        ax.quiver(X[k], Y[k], um[k], vm[k] * cosl, angles="xy", scale_units="xy", scale=1 / (WAVE_SPAN * Bw.dlon),
                  pivot="middle", color=ARROW_COLOR, zorder=4, **ARROW_STYLE)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1 / cosl)
    ax.set_xticks(np.arange(np.ceil(xlim[0] / tick - 1e-9) * tick, xlim[1] + 1e-9, tick))
    ax.set_yticks(np.arange(np.ceil(ylim[0] / tick - 1e-9) * tick, ylim[1] + 1e-9, tick))
    ax.xaxis.set_major_formatter(lambda x, _: f"{-x:.2f}°W")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.2f}°N")
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(True, color="0.6", lw=0.4, alpha=0.6)
    return m


_S = {}                                           # grid, boxes, transects, arrow scales: set once per worker


def _init_worker(S):
    _S.update(S)


def frame(job):
    """Draw and save one image: the full map and, to its right, the zoom on the surfzone."""
    (var, rec, path, out, run, t, levels) = job
    S = _S
    G = S["G"]
    P, Z = dict(B=S["B"], Bw=S["Bw"], scale=S["scale"], sz=[]), dict(B=S["Bz"], scale=S["scale_z"], sz=[])
    with nc.Dataset(path) as d:
        wet = (np.asarray(d["wetdry_mask_rho"][rec]) > 0) & G["wet"]
        if var == "Hwave":
            f = np.ma.filled(d["Hwave"][rec].astype(float), np.nan)
            # Dwave: nautical direction the waves come FROM, geographic (checked against the Stokes drift)
            P["dw"] = np.radians(np.ma.filled(d["Dwave"][rec].astype(float), np.nan))
        else:
            f = np.ma.filled(d["temp" if var == "tempuv" else var][rec, -1].astype(float), np.nan)
        if var in VECTORS:
            P["ue"], P["vn"] = Z["ue"], Z["vn"] = surface_uv(d, rec, G)
            if S["trs"] or S["trs_z"]:
                ub, vb = depth_avg_uv(d, rec, G)
                hs = np.where(wet, np.ma.filled(d["Hwave"][rec].astype(float), np.nan), np.nan)
                P["sz"] = surfzone_currents(S["trs"], ub, vb, hs, wet)
                Z["sz"] = surfzone_currents(S["trs_z"], ub, vb, hs, wet)
    if var in ("dye_01", "dye_02"):
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.log10(np.where(f > 0, f, np.nan))
        f = np.where(np.isfinite(f), f, levels[0] - 1)            # no dye: the lowest colour
    f = np.where(wet, f, np.nan)
    if var in ("dye_01", "dye_02"):
        cmap = plt.get_cmap("magma_r")
        label = f"Surface {NAMES[var]}, log$_{{10}}$ of the fraction"
    elif var == "tempuv":
        cmap = CMAP_TEMP
        label = "Surface temperature (°C)"
    else:
        cmap = CMAP_HS
        label = "Significant wave height H$_s$ (m)"
    norm = BoundaryNorm(levels, cmap.N, extend="both")

    zooms = ZOOMS if S["zooms"] and var != "Hwave" else ()        # zooms only with --zooms, never on the wave images
    size, box, zboxes, (xlim, ylim) = layout(G, zooms)
    fig = plt.figure(figsize=size, dpi=DPI)
    ax = fig.add_axes(box)
    m = panel(ax, var, G, wet, f, cmap, norm, P, xlim, ylim, 0.05, zoom=False)
    for zm, zbox in zip(zooms, zboxes):
        (x0, x1), (y0, y1) = zm["lon"], zm["lat"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="black", lw=1.2, ls="--", zorder=7))
        ax.text(x0, (y0 + y1) / 2, zm["tag"] + " ", ha="right", va="center", fontsize=FS_TITLE, fontweight="bold",
                zorder=7, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        az = fig.add_axes(zbox)
        panel(az, var, G, wet, f, cmap, norm, Z, zm["lon"], zm["lat"], 0.02, zoom=True, key=zm["key"])
        az.yaxis.tick_right()
        for sp in az.spines.values():
            sp.set_linestyle("--")
            sp.set_linewidth(1.2)
        az.set_title(zm["title"], fontsize=FS_KEY + 1, loc="right", pad=6)

    tl = t.astimezone(TZ)
    hour = round((t - run).total_seconds() / 3600)
    what = {"tempuv": "Surface temperature and currents", "Hwave": "Significant wave height and direction",
            "dye_01": "Surface dye_01 (Punta Bandera) and currents",
            "dye_02": "Surface dye_02 (Tijuana River) and currents"}[var]
    ax.set_title(f"PFM LV4  {what}\n{tl:%a %Y-%m-%d %H:%M} {tl.tzname()}   (hour {hour:03d} of run "
                 f"{run:%Y-%m-%d %H} UTC)", fontsize=FS_TITLE, loc="left", pad=8)
    cax = fig.add_axes([box[0], 1.0 / size[1], (zboxes[-1][0] + zboxes[-1][2] if zboxes else box[0] + box[2]) - box[0], 0.2 / size[1]])
    cb = fig.colorbar(m, cax=cax, orientation="horizontal")
    extra = ""
    if var in VECTORS:
        zb = f" (zoom {S['Bz'].dx_km * 1000:g} m)" if zooms else ""
        zs = f" (zoom {S['trs_z'][0]['spacing'] * 1000:g} m)" if zooms and S["trs_z"] else ""
        extra = f"\nblack arrows: top-layer current, {S['B'].dx_km:g} km means{zb}"
        if S["trs"]:
            extra += (f"\nwhite: surfzone current (depth-averaged), every {S['trs'][0]['spacing']:g} km"
                      f"{zs}; blue: stations")
    elif var == "Hwave":
        extra = f"\narrows: mean wave direction (travelling), {S['Bw'].dx_km:g} km means"
    cb.set_label(label + extra, fontsize=FS_LABEL)
    if var != "dye_01" and var != "dye_02":                       # round ticks, step >= 0.1
        step = next(s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10) if (levels[-1] - levels[0]) / s <= 7)
        tk = np.round(np.arange(np.ceil(levels[0] / step), np.floor(levels[-1] / step) + 1) * step, 1)
        cb.set_ticks(tk[(tk >= levels[0] - 1e-9) & (tk <= levels[-1] + 1e-9)])
    cb.ax.xaxis.set_major_formatter(lambda x, _: f"{x:.1f}")      # one decimal on every colour bar
    cb.ax.tick_params(labelsize=FS_TICK)
    name = os.path.join(out, f"his_{var}_LV4_{run:%Y%m%d%H}_{hour:03d}hr.png")
    fig.savefig(name, dpi=DPI)
    plt.close(fig)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pkl", default=PKL, help=f"forecast info pickle (default {PKL}); used when --his is not given")
    p.add_argument("--his", help="LV4 history file (default: lv4_his_name_full from the pickle)")
    p.add_argument("--grid", help="LV4 grid file (default: lv4_grid_file from the pickle, else the standard grid)")
    p.add_argument("--out", help="output folder (default: lv4_plot_dir from the pickle)")
    p.add_argument("--vars", nargs="+", choices=VARS, default=list(VARS))
    p.add_argument("--every", type=int, default=2, help="hours between images (default 2)")
    p.add_argument("--hours", type=int, nargs="+", help="only these forecast hours")
    p.add_argument("--dx", type=float, default=1.0, help="current-vector box size, km (default 1)")
    p.add_argument("--dxw", type=float, default=1.0, help="wave-direction arrow box size, km (default 1)")
    p.add_argument("--szdx", type=float, default=1.0,
                   help="surfzone-current spacing along the coast, km (default 1; 0: no surfzone arrows)")
    p.add_argument("--zooms", action="store_true",
                   help="add the two zoom panels (ZOOMS) to the dye and temperature images (default: full map only)")
    p.add_argument("--zdx", type=float, default=0.5,
                   help="zoom: current box size, km (default 0.5)")
    p.add_argument("--zszdx", type=float, default=0.5, help="zoom: surfzone-current spacing, km (default 0.5)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    his, grid, out = args.his, args.grid, args.out
    if his is None or out is None:
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, here)
        for up in (("..",), ("..", "..")):                       # sdpm_py_util/ or ModelQC/ForecastMovies/
            sys.path.insert(0, os.path.join(here, *up, "sdpm_py_util"))
        import init_funs_forecast as initfuns
        PFM = initfuns.get_model_info(args.pkl)
        his = his or PFM["lv4_his_name_full"]
        out = out or PFM["lv4_plot_dir"]
        grid = grid or PFM["lv4_grid_file"]
    grid = grid or GRID
    os.makedirs(out, exist_ok=True)

    G = load_grid(grid)
    B = Boxes(G, args.dx)
    Bw = Boxes(G, args.dxw)
    want_sz = args.szdx > 0 and any(v in VECTORS for v in args.vars)
    trs = surfzone_transects(G, args.szdx) if want_sz else []
    trs_z = [tr for tr in surfzone_transects(G, args.zszdx) if any(
             z["lon"][0] <= tr["lon"][0] <= z["lon"][1] and z["lat"][0] <= tr["lat"][0] <= z["lat"][1] for z in ZOOMS)
             ] if want_sz and args.zooms else []
    S = dict(G=G, B=B, Bw=Bw, Bz=Boxes(G, args.zdx) if args.zooms else B, trs=trs, trs_z=trs_z,
             scale=None, scale_z=None, zooms=args.zooms)
    times = run_times(his)
    run = times[0]
    recs = [r for r, t in enumerate(times)
            if round((t - run).total_seconds() / 3600) % args.every == 0
            and (args.hours is None or round((t - run).total_seconds() / 3600) in args.hours)]
    print(f"{os.path.basename(his)}: run {run:%Y-%m-%d %H} UTC, {len(times)} records, {len(recs)} images per variable")

    # one colour scale and one arrow scale per movie
    sample = recs[::3] or recs
    levels = {"dye_01": DYE_LEVELS, "dye_02": DYE_LEVELS}
    if "tempuv" in args.vars:
        # from water >= TEMP_DEPTH m deep: the bay and the estuary would stretch the scale past the ocean
        levels["tempuv"] = nice(*percentiles(his, "temp", sample, 2, 98, G["h"] >= TEMP_DEPTH), n=25)
    if "Hwave" in args.vars:
        levels["Hwave"] = nice(0, percentiles(his, "Hwave", sample)[1], n=20)
    if any(v in VECTORS for v in args.vars):
        speeds = []
        with nc.Dataset(his) as d:
            for r in sample:
                wet = (np.asarray(d["wetdry_mask_rho"][r]) > 0) & G["wet"]
                ue, vn = surface_uv(d, r, G)
                s = np.hypot(B.mean(ue, wet), B.mean(vn, wet))
                speeds.append(s[np.isfinite(s)])
        s95 = np.percentile(np.concatenate(speeds), 95)
        S["scale"] = s95 / (ARROW_SPAN * B.dlon)                  # m/s per degree of longitude
        S["scale_z"] = s95 / (ARROW_SPAN * S["Bz"].dlon)           # zoom: the same speed spans as many boxes
        print(f"surface current: 95th percentile {s95:.2f} m/s in {args.dx:g} km boxes")

    jobs = [(v, r, his, out, run, times[r], levels.get(v)) for v in args.vars for r in recs]
    # the shared setup goes to each worker once (initializer), not with every job
    with ProcessPoolExecutor(max(1, min(args.workers, len(jobs))), initializer=_init_worker, initargs=(S,)) as ex:
        for n, name in enumerate(ex.map(frame, jobs, chunksize=2), 1):
            if n % 20 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} {os.path.basename(name)}", flush=True)


if __name__ == "__main__":
    main()
