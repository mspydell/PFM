#!/usr/bin/env python3
"""
fetch_hfr_nrt.py — near-real-time HF radar for one DA window.

HFR is the ONE input PFM_DA has to fetch itself.  Everything else (atm, ocean BC,
the initial condition) is produced by the forecast cycle and is already on disk;
PFM does not use HF radar at all, so nothing fetches it for us.  That makes
downloading here the normal path, not the exception it is for ECMWF and HYCOM.

It still only fetches the GAP: any hour already cached is skipped, so a re-run
after a partial failure costs only the missing hours.

OUTPUT SCHEMA -- deliberately NCEI's, not the NRT feed's.
`make_obs_from_hfr.py` already reads the NCEI retrospective cache: one file per
hour, variables `lat`/`lon`/`u`/`v`, `u` and `v` shaped (1, lat, lon), int16
packed with scale_factor=0.01 and _FillValue=-32767.  NDBC's aggregation uses the
same variable names and the same packing (verified 2026-10-06), differing only in
that its `u`/`v` span many times instead of one.  So this writes per-hour files in
NCEI's exact layout and the whole downstream obs pipeline -- the 3x3 stencil, the
Helmholtz decomposition, the coast and boundary culls, the 1-in-2 thinning, the
error ellipse -- runs unchanged.  That pipeline is the carefully tuned part; it
would be a poor trade to perturb it for the sake of a nicer file format.

SOURCES.  NDBC OPeNDAP is primary: all resolutions sit at the same newest hour,
the names and packing already match, and subsetting one day to the LV1 box takes
a couple of seconds.  CoastWatch ERDDAP serves the same product and is the
fallback -- it is flakier (individual resolutions 404 for minutes while ERDDAP
reloads) and its resolutions often sit at different hours.  Both of those
behaviours, and the retry/backoff they need, were established in
roms_fourdvar/LV3_direct/ipynb_files/explore_hfr_nearrealtime.ipynb.

    python fetch_hfr_nrt.py 2026-10-06 --res 2km --outdir DIR
"""
from __future__ import annotations

import argparse
import datetime as DT
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import netCDF4 as nc

EPOCH = DT.datetime(1970, 1, 1)

NDBC_URL = "https://dods.ndbc.noaa.gov/thredds/dodsC/hfradar_uswc_{res}"
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
ERDDAP_ID = {"1km": "ucsdHfrW1", "2km": "ucsdHfrW2", "6km": "ucsdHfrW6"}

# LV1 plus a margin.  make_obs_from_hfr culls to LV1's polygon + a 12 km buffer
# itself, so this only has to be generous enough not to clip that buffer.
LAT_LO, LAT_HI = 28.0, 37.0
LON_LO, LON_HI = -124.5, -115.0

# 25 hourly surveys: start 00Z through next-day 00Z inclusive, matching the DA
# window and make_obs_from_hfr's expectation.
WINDOW_HOURS = 24

FILL_I2 = -32767
SCALE = 0.01

# ERDDAP circuit breaker.  None = not yet probed, True/False = the verdict.
_ERDDAP_UP: bool | None = None
# How long one probe of ERDDAP may take before it counts as unreachable.
ERDDAP_PROBE_TIMEOUT = 20

# NDBC rebuilds its aggregation in place, so a single read of the time axis can
# land mid-rebuild and report a horizon hours short of the truth.  Read it up to
# this many times and keep the one that reaches furthest.  See ndbc_sync.
NDBC_TIME_READS = 3
# Seconds between those reads.  Long enough that a rebuild in progress has moved
# on, short enough to be noise next to a 4 h cycle.
NDBC_TIME_PAUSE = 5.0

# An hour can EXIST upstream with nothing in it: NDBC publishes the timestamp
# before the radials are assembled.  Measured 2026-10-07, 6 km's newest hour was
# 0.0% covered and the one before it 8.8% against a ~21% steady state.  Writing
# such an hour would make it count as cached, pass the survey-count test, and
# contribute no observations -- so it is reported MISSING instead, and a later run
# picks it up once it has filled.  Well below both products' steady state so a
# genuinely sparse hour still counts.
MIN_COVERAGE = 0.005


def hour_filename(t: DT.datetime, res: str) -> str:
    """NCEI-style name, so make_obs_from_hfr's `*_s{stamp}_*.nc` glob finds it.

    'nrt' replaces NCEI's 'uwls' processing tag so the provenance of a file is
    visible from its name -- near-real-time and retrospective data for the same
    hour are not identical, and when something looks odd it matters which was
    used.
    """
    stamp = t.strftime("%Y%m%d%H%M%S") + "0"
    return f"rtv-uswc-{res}-nrt_v1r0_hfr_s{stamp}_e{stamp}_c{stamp}.nc"


def already_cached(t: DT.datetime, caches: list[Path], res: str) -> Path | None:
    """Any cache already holding this hour AT THIS RESOLUTION.

    Globs the same way make_obs_from_hfr does -- including the resolution token --
    so 'cached' here means exactly 'the obs builder will find this hour'.  Without
    the token a 2 km file satisfied a 6 km fetch: the fetch reported 25 hours
    already cached, downloaded nothing, and the obs builder then quietly used the
    2 km data.
    """
    stamp = t.strftime("%Y%m%d%H%M%S") + "0"
    for c in caches:
        hits = sorted(c.glob(f"*-{res}-*_s{stamp}_*.nc")) if c.is_dir() else []
        if hits:
            return hits[0]
    return None


def _write_hour(out: Path, t: DT.datetime, lat: np.ndarray, lon: np.ndarray,
                u: np.ndarray, v: np.ndarray, source: str) -> None:
    """One hour, in NCEI's layout: u/v int16 (1, lat, lon), scale 0.01.

    Written to a .tmp and renamed, so an interrupted fetch cannot leave a
    half-written file that the obs builder would happily read.
    """
    tmp = out.with_suffix(".tmp")
    with nc.Dataset(tmp, "w", format="NETCDF4") as d:
        d.createDimension("time", 1)
        d.createDimension("lat", lat.size)
        d.createDimension("lon", lon.size)
        tv = d.createVariable("time", "f8", ("time",))
        tv.units = "seconds since 1970-01-01"
        tv[:] = [(t - EPOCH).total_seconds()]
        d.createVariable("lat", "f4", ("lat",))[:] = lat
        d.createVariable("lon", "f4", ("lon",))[:] = lon
        for nm, arr in (("u", u), ("v", v)):
            var = d.createVariable(nm, "i2", ("time", "lat", "lon"),
                                   fill_value=np.int16(FILL_I2), zlib=True,
                                   complevel=4)
            var.scale_factor = SCALE
            var.units = "m s-1"
            # Assign PHYSICAL values as a masked array and let netCDF4 pack them.
            #
            # Do NOT hand-pack to int16 here.  netCDF4-python's
            # auto-maskandscale applies scale_factor on WRITE as well as read, so
            # pre-packed integers get divided by 0.01 a SECOND time -- and the
            # -32767 sentinel is rescaled with them, destroying the missing-data
            # mask.  That bug produced files reading -81..56 m/s at 100% finite,
            # against a real NCEI file's -0.88..0.74 m/s at 8.9% finite.  Both
            # symptoms were visible only by looking at the values; the file count
            # and the schema were perfect.
            var[0] = np.ma.masked_invalid(arr)
        d.source = source
        d.note = ("near-real-time HFR written in the NCEI retrospective layout "
                  "so make_obs_from_hfr.py reads it unchanged")
    tmp.replace(out)


# ---------------------------------------------------------------------------
# NDBC (primary)
# ---------------------------------------------------------------------------
_NDBC: dict = {}


def _ndbc_open(res: str) -> dict:
    """One independent read of the aggregation: handle, axes and the LV1 slice.

    The full grid is large (2 km is 1099 x 700) but OPeNDAP ships only the box we
    ask for, so the cost is this one metadata read.  Split out of ndbc_meta so
    ndbc_sync can take several reads and keep the best one.
    """
    d = nc.Dataset(NDBC_URL.format(res=res))
    lat = np.asarray(d.variables["lat"][:], float)
    lon = np.asarray(d.variables["lon"][:], float)
    tv = d.variables["time"]
    times = np.array([x.replace(microsecond=0) for x in nc.num2date(
        np.asarray(tv[:], float), tv.units,
        only_use_cftime_datetimes=False)])
    jj = np.where((lat >= LAT_LO) & (lat <= LAT_HI))[0]
    ii = np.where((lon >= LON_LO) & (lon <= LON_HI))[0]
    if not jj.size or not ii.size:
        d.close()
        raise RuntimeError(
            f"the LV1 box ({LAT_LO}..{LAT_HI} N, {LON_LO}..{LON_HI} E) does "
            f"not intersect the NDBC {res} grid")
    return dict(ds=d, times=times, lat=lat[jj], lon=lon[ii],
                jsl=slice(int(jj[0]), int(jj[-1]) + 1),
                isl=slice(int(ii[0]), int(ii[-1]) + 1))


def _ndbc_close(meta: dict) -> None:
    """Close a read we are not keeping."""
    try:
        meta["ds"].close()
    except Exception:  # noqa: BLE001
        pass


def ndbc_meta(res: str) -> dict:
    """The memoised read of the NDBC aggregation, opening it if need be."""
    if res not in _NDBC:
        _NDBC[res] = _ndbc_open(res)
    return _NDBC[res]


def ndbc_sync(res: str, need: DT.datetime | None = None,
              reads: int = NDBC_TIME_READS,
              pause: float = NDBC_TIME_PAUSE) -> DT.datetime | None:
    """Read the time axis up to `reads` times; keep the read reaching furthest.

    NDBC rebuilds hfradar_uswc_* in place, and a read landing mid-rebuild reports
    a time axis hours shorter than reads taken either side of it.  Measured
    2026-12-15: a read at 06:12 gave a newest hour of 2026-12-15T02:00Z and one
    at 06:16 gave 2026-12-14T21:00Z -- five hours BACKWARDS in four minutes.  The
    window fetched in between cached 22 of 25 hours when all 25 existed upstream,
    and on 2026-12-14 the same oscillation ran 19Z -> 16Z -> 20Z -> 17Z -> 22Z
    across a morning.  A short read is not a different dataset, it is this one
    caught half-written, so the longest of several reads is the honest answer and
    the short ones carry nothing worth keeping.

    Why this keeps a whole read rather than a maximum.  The obvious shape -- take
    max() over several time axes and hold one handle -- would be WRONG.
    fetch_hour_ndbc turns an hour into a POSITION in its handle's time dimension,
    so the axis and the handle it indexes have to come from the same read; a
    union of axes would index the live handle at offsets that do not mean what
    they say.  So each read is kept or discarded whole, and the winner is what
    gets memoised for the fetch that follows.

    `need` is the last hour the caller actually wants.  A read that already
    reaches it ends the loop: a healthy night pays for exactly one read, and only
    a window that looks short pays for the rest.  Returns the best horizon seen,
    or None if every read failed.
    """
    best_t, best = None, None
    seen = []
    for n in range(max(1, reads)):
        if n:
            time.sleep(pause)
        _NDBC.pop(res, None)
        try:
            cand = _ndbc_open(res)
        except Exception as e:  # noqa: BLE001
            print(f"    NDBC {res} time-axis read {n+1}/{reads} FAILED: "
                  f"{type(e).__name__}: {str(e)[:60]}")
            continue
        newest = max(cand["times"]) if len(cand["times"]) else None
        seen.append(newest)
        if newest is None:
            _ndbc_close(cand)
            continue
        if best_t is None or newest > best_t:
            if best is not None:
                _ndbc_close(best)
            best_t, best = newest, cand
        else:
            _ndbc_close(cand)
        if need is not None and best_t >= need:
            break

    if best is None:
        print(f"    NDBC {res}: no read of the time axis succeeded")
        return None
    _NDBC[res] = best
    if len(seen) > 1:
        spread = [f"{t:%m-%dT%H}Z" if t else "none" for t in seen]
        print(f"    NDBC {res} time axis read {len(seen)}x: {', '.join(spread)} "
              f"-- keeping {best_t:%Y-%m-%dT%H:%M}Z")
        if any(t is not None and t < best_t for t in seen):
            print(f"      (the reads DISAGREE -- the aggregation is being "
                  f"rebuilt; a single read would have under-reported it)")
    return best_t


def fetch_hour_ndbc(t: DT.datetime, res: str) -> tuple | None:
    M = ndbc_meta(res)
    k = np.where(M["times"] == t)[0]
    if not k.size:
        return None
    i = int(k[0])
    ds = M["ds"]
    u = np.ma.filled(ds.variables["u"][i, M["jsl"], M["isl"]].astype(float),
                     np.nan)
    v = np.ma.filled(ds.variables["v"][i, M["jsl"], M["isl"]].astype(float),
                     np.nan)
    return M["lat"], M["lon"], u, v


# ---------------------------------------------------------------------------
# CoastWatch ERDDAP (fallback)
# ---------------------------------------------------------------------------
def _get(url: str, tries: int = 6, pause: int = 20, timeout: int = 300) -> bytes:
    """GET with growing backoff.

    ERDDAP reloads these near-real-time datasets constantly, and a request
    landing mid-reload returns 404 ('Currently unknown datasetID') or 500
    ('partialResults[0] was not as expected').  Both are transient, but a single
    dataset can also stay down for minutes.
    """
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            if k < tries - 1:
                time.sleep(pause * (1 + k // 3))
    raise RuntimeError(f"{type(last).__name__}: {last}  <- {url[:110]}")


def erddap_up(res: str) -> bool:
    """Is ERDDAP reachable AT ALL?  Probed once per process, then remembered.

    Without this the fallback costs an hour whenever ERDDAP is unreachable
    rather than merely reloading.  _get retries 6 times with growing pauses --
    about 100 s -- and fetch_window calls it once per missing hour, so a window
    with 18 hours NDBC does not have burns ~30 min discovering 18 times over
    that the same host is unreachable.  That is exactly how the 2026-12-14 cycle
    died: NDBC had published nothing past 2026-12-13 06Z, every later hour fell
    through to the fallback, and lv1_obs hit its 3600 s ceiling before 4D-Var.
    The retry budget is right for a dataset mid-reload and wrong for a dead
    host, and only one probe is needed to tell those apart.

    What ERDDAP was actually doing on 2026-12-14, since the mode matters more
    than the verdict: three probes of ucsdHfrW6.das from this cluster gave
    http=000 at 10.0 s, then 404 at 20.7 s, then 404 at 35.6 s, every one with
    an empty body, against remote_ip 132.239.2.228.  So the host answers -- it
    is not a routing failure -- but it is slow and inconsistent and the dataset
    id reads as unknown.  Whether ucsdHfrW6 was renamed or ERDDAP is simply
    degraded is not something this function can tell, and it does not need to:
    either way the fallback is unusable, and the point is to find that out once
    in 20 s instead of 18 times in 30 min.

    A 404 is deliberately treated as down here even though _get's docstring
    rightly calls it transient for a dataset mid-reload.  A reload clears in
    minutes; this did not.  The cost of the wrong call is one window's fallback,
    and the probe runs afresh in the next process.
    """
    global _ERDDAP_UP
    if _ERDDAP_UP is None:
        url = f"{ERDDAP}/{ERDDAP_ID[res]}.das"
        t0 = time.time()
        try:
            with urllib.request.urlopen(url, timeout=ERDDAP_PROBE_TIMEOUT):
                _ERDDAP_UP = True
            print(f"    ERDDAP reachable ({time.time()-t0:.1f}s) -- fallback armed")
        except Exception as e:  # noqa: BLE001
            _ERDDAP_UP = False
            print(f"    ERDDAP UNREACHABLE after {time.time()-t0:.1f}s "
                  f"({type(e).__name__}: {str(e)[:60]}) -- skipping the fallback "
                  f"for every hour in this window rather than retrying per hour")
    return _ERDDAP_UP


def ndbc_newest(res: str) -> DT.datetime | None:
    """The newest hour NDBC's aggregation actually holds, or None if unreadable.

    This is the number that explains a short window, and it is nearly free --
    ndbc_meta has already read the time axis.
    """
    try:
        times = ndbc_meta(res)["times"]
    except Exception:  # noqa: BLE001
        return None
    return max(times) if len(times) else None


def fetch_hour_erddap(t: DT.datetime, res: str) -> tuple | None:
    # ERDDAP does NOT clamp time constraints: asking for an hour it does not have
    # yet returns a 404 that reads exactly like a mid-reload failure.
    sel = (f"%5B({t:%Y-%m-%d}T{t:%H}:00:00Z):1:({t:%Y-%m-%d}T{t:%H}:00:00Z)%5D"
           f"%5B({LAT_LO:.4f}):1:({LAT_HI:.4f})%5D"
           f"%5B({LON_LO:.4f}):1:({LON_HI:.4f})%5D")
    blob = _get(f"{ERDDAP}/{ERDDAP_ID[res]}.nc?water_u{sel},water_v{sel}")
    tmp = Path("/tmp") / f".hfr_erddap_{res}_{t:%Y%m%d%H}.nc"
    tmp.write_bytes(blob)
    try:
        with nc.Dataset(tmp) as d:
            lat = np.asarray(d.variables["latitude"][:], float)
            lon = np.asarray(d.variables["longitude"][:], float)
            u = np.ma.filled(d.variables["water_u"][0].astype(float), np.nan)
            v = np.ma.filled(d.variables["water_v"][0].astype(float), np.nan)
    finally:
        tmp.unlink(missing_ok=True)
    return lat, lon, u, v


# ---------------------------------------------------------------------------
def fetch_window(start_date: str, res: str, outdir: Path,
                 caches: list[Path] | None = None,
                 source: str = "ndbc") -> dict:
    """Cache the 25 hourly surveys for [start 00Z, next-day 00Z].

    Returns {'present', 'fetched', 'missing'} -- counts, plus the missing hours.
    A missing hour is NOT fatal here: make_obs_from_hfr tolerates gaps (the NCEI
    catalog has permanent ones), and a DA cycle with 23 of 25 surveys is still a
    good cycle.  The caller decides how many gaps are too many.
    """
    t0 = DT.datetime.strptime(start_date, "%Y-%m-%d")
    hours = [t0 + DT.timedelta(hours=h) for h in range(WINDOW_HOURS + 1)]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    caches = [outdir] + list(caches or [])

    # Settle the time axis BEFORE deciding which hours exist.  fetch_hour_ndbc
    # silently returns None for an hour the axis does not list, so a read caught
    # mid-rebuild does not fail loudly -- it quietly turns hours that are on the
    # server into "missing", and the window comes up short for no visible reason.
    # Stops at the first read that already covers the window.
    synced = ndbc_sync(res, need=hours[-1]) if source == "ndbc" else None

    present, fetched, missing, coverage = 0, 0, [], []
    for t in hours:
        hit = already_cached(t, caches, res)
        if hit is not None:
            present += 1
            continue
        try:
            got = (fetch_hour_ndbc(t, res) if source == "ndbc"
                   else fetch_hour_erddap(t, res))
        except Exception as e:  # noqa: BLE001
            print(f"    {t:%Y-%m-%d %H}Z  {source} FAILED: "
                  f"{type(e).__name__}: {str(e)[:70]}")
            _NDBC.pop(res, None)        # drop a stale handle so the next hour reopens
            got = None
        if got is None and source == "ndbc" and erddap_up(res):
            # fall back to ERDDAP for this hour only
            try:
                got = fetch_hour_erddap(t, res)
                if got is not None:
                    print(f"    {t:%Y-%m-%d %H}Z  via ERDDAP fallback")
            except Exception as e:  # noqa: BLE001
                print(f"    {t:%Y-%m-%d %H}Z  ERDDAP fallback FAILED: "
                      f"{str(e)[:70]}")
                got = None
        if got is None:
            missing.append(t)
            continue
        lat, lon, u, v = got
        frac = float(np.isfinite(u).mean())
        if frac < MIN_COVERAGE:
            print(f"    {t:%Y-%m-%d %H}Z  only {100*frac:.2f}% covered "
                  f"(< {100*MIN_COVERAGE:.1f}%) -- treating as NOT YET AVAILABLE "
                  f"rather than caching an empty hour")
            missing.append(t)
            continue
        _write_hour(outdir / hour_filename(t, res), t, lat, lon, u, v, source)
        fetched += 1
        coverage.append((t, frac))

    if coverage:
        fr = [f for _, f in coverage]
        print(f"    coverage of the fetched hours: "
              f"{100*min(fr):.1f}%..{100*max(fr):.1f}% of the LV1 box "
              f"(mean {100*sum(fr)/len(fr):.1f}%)")

    # Say WHY the window is short.  "18 missing" invites a hunt for a broken
    # fetch; "upstream stops at 12-13 06Z" ends the question.  The marker line
    # is parsed by stage_lv1_obs, so keep its shape.
    newest = ndbc_newest(res) if source == "ndbc" else None
    # A hard read inside the loop (the stale-handle path) can have reopened the
    # aggregation onto a shorter axis since the sync.  Report the furthest
    # horizon this run ever saw, not the last one it happened to read: that is
    # both the honest number and the safe one, because a LARGER horizon makes the
    # "upstream simply has not published these" verdict HARDER to reach.
    if synced is not None and (newest is None or synced > newest):
        newest = synced
    if newest is not None:
        print(f"    UPSTREAM-HORIZON {newest:%Y-%m-%dT%H:%M}Z  "
              f"(newest hour NDBC {res} holds)")
        beyond = [t for t in missing if t > newest]
        if beyond:
            print(f"    {len(beyond)} of the {len(missing)} missing hour(s) are "
                  f"AFTER that horizon: upstream has not published them, so no "
                  f"amount of retrying will find them")
    return {"present": present, "fetched": fetched, "missing": missing,
            "n_hours": len(hours), "coverage": coverage,
            "upstream_last": newest}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("start_date", help="YYYY-MM-DD, the 00Z start of the window")
    ap.add_argument("--res", default="2km", choices=sorted(ERDDAP_ID))
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--also-cache", action="append", default=[], type=Path,
                    help="another cache to treat as already-having an hour "
                         "(repeatable); the retrospective NCEI cache belongs here")
    ap.add_argument("--source", default="ndbc", choices=("ndbc", "coastwatch"))
    a = ap.parse_args()
    r = fetch_window(a.start_date, a.res, a.outdir, a.also_cache, a.source)
    print(f"  HFR {a.res} {a.start_date}: {r['present']} already cached, "
          f"{r['fetched']} fetched, {len(r['missing'])} missing "
          f"of {r['n_hours']} hours")
    for t in r["missing"]:
        print(f"    missing: {t:%Y-%m-%d %H}Z")
    # Exit 3 == "upstream simply does not have these yet", which is a different
    # thing from a fetch that failed, and the caller should not read it as one.
    nl = r.get("upstream_last")
    if r["missing"] and nl is not None and all(t > nl for t in r["missing"]):
        print(f"  every missing hour is after the upstream horizon "
              f"{nl:%Y-%m-%dT%H:%M}Z -- nothing here failed, the data does not "
              f"exist yet")
        return 3
    return 0 if not r["missing"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
