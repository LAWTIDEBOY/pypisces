"""NSIDC-0051 v2: daily and monthly sea-ice concentration maps (25 km).

*Sea Ice Concentrations from Nimbus-7 SMMR and DMSP SSM/I-SSMIS Passive
Microwave Data, Version 2* (DiGirolamo et al. 2022, doi:10.5067/MPYG15WAA4WX),
NASA Team algorithm, 26 Oct 1978 - 31 Dec 2025 (forward processing has
stopped; NSIDC-0803 continues it).

* Access needs a free NASA Earthdata Login account
  (https://urs.earthdata.nasa.gov). Files are found and downloaded with the
  ``earthaccess`` client (``pip install earthaccess``); credentials come from
  ``~/.netrc``, the ``EARTHDATA_USERNAME``/``EARTHDATA_PASSWORD`` environment
  variables, or an interactive prompt.
* Files: ``NSIDC0051_SEAICE_PS_{N,S}25km_YYYYMMDD_v2.0.nc`` (daily) and
  ``..._YYYYMM_v2.0.nc`` (monthly), polar stereographic grids EPSG:3411
  (north, 448 x 304) and EPSG:3412 (south, 332 x 316).
* Variable ``<SENSOR>_ICECON`` (N07, F08, F11, F13, F17), one byte: 0-250 =
  0-100 %, 251 pole hole, 252 missing, 253 coast, 254 land. A missing day has
  no ICECON variable.

Everything goes to ``<data>/obs/nsidc0051/<hemisphere>/<frequency>/`` by
default (:mod:`pypisces.paths`).
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

SHORT_NAME = "NSIDC-0051"
VERSION = "2"
DOI = "10.5067/MPYG15WAA4WX"
CITATION = ("DiGirolamo, N., Parkinson, C. L., Cavalieri, D. J., Gloersen, P. and Zwally, H. J. (2022). "
            "Sea Ice Concentrations from Nimbus-7 SMMR and DMSP SSM/I-SSMIS Passive Microwave Data, "
            "Version 2. NASA NSIDC DAAC, Boulder, Colorado. https://doi.org/10.5067/MPYG15WAA4WX")
START, END = "1978-10-26", "2025-12-31"

#: Grid of each hemisphere: EPSG code, shape, and cell-centre coordinates of
#: the first row/column (m), 25 km spacing (x eastward, y decreasing).
GRIDS = {
    "north": dict(epsg=3411, shape=(448, 304), x0=-3850e3 + 12.5e3, y0=5850e3 - 12.5e3, letter="N"),
    "south": dict(epsg=3412, shape=(332, 316), x0=-3950e3 + 12.5e3, y0=4350e3 - 12.5e3, letter="S"),
}
CELL = 25e3
FLAGS = {251: "pole_hole", 252: "missing", 253: "coast", 254: "land"}
SENSORS = ("N07", "F08", "F11", "F13", "F17")      # oldest to newest
#: Arctic pole hole (latitude poleward of which there are no data), by period.
POLE_HOLE = (("1978-10-26", "1987-06-30", 84.5), ("1987-07-01", "2007-12-31", 87.2), ("2008-01-01", None, 89.18))


def _hemi(h):
    h = str(h).lower()
    if h in ("n", "north", "nh", "arctic"):
        return "north"
    if h in ("s", "south", "sh", "antarctic"):
        return "south"
    raise ValueError(f"hemisphere must be 'north' or 'south', not {h!r}")


def _freq(f):
    f = str(f).lower()
    if f in ("monthly", "month", "m"):
        return "monthly"
    if f in ("daily", "day", "d"):
        return "daily"
    raise ValueError(f"frequency must be 'monthly' or 'daily', not {f!r}")


def filename_regex(hemisphere="north", frequency="monthly"):
    """Regular expression matching the netCDF files of one hemisphere and
    frequency (the date is group 1)."""
    letter = GRIDS[_hemi(hemisphere)]["letter"]
    nd = 6 if _freq(frequency) == "monthly" else 8
    return re.compile(rf"NSIDC0051_SEAICE_PS_{letter}25km_(\d{{{nd}}})_v2\.0\.nc$")


def nsidc0051_dir(hemisphere="north", frequency="monthly", create=True):
    """Default folder: ``<data>/obs/nsidc0051/<hemisphere>/<frequency>``."""
    from .paths import obs_dir
    return obs_dir("nsidc0051", _hemi(hemisphere), _freq(frequency), create=create)


def _file_date(path, frequency):
    m = re.search(r"_(\d{6,8})_v2\.0", os.path.basename(path))
    if m is None:
        raise ValueError(f"not an NSIDC-0051 v2 file name: {path}")
    d = m.group(1)
    if len(d) == 6:   # monthly: stamp on the 15th, like the other monthly series of pypisces
        return pd.Timestamp(int(d[:4]), int(d[4:6]), 15)
    return pd.Timestamp(int(d[:4]), int(d[4:6]), int(d[6:]))


# ---------------------------------------------------------------- download
def nsidc0051_login(strategy="all", persist=False):
    """Log in to NASA Earthdata with ``earthaccess`` (``strategy``: "all",
    "netrc", "environment" or "interactive"; ``persist=True`` writes
    ``~/.netrc`` so the next sessions log in silently)."""
    ea = _earthaccess()
    auth = ea.login(strategy=strategy, persist=persist)
    if auth is None or not getattr(auth, "authenticated", True):
        raise RuntimeError("NASA Earthdata login failed: create a free account at https://urs.earthdata.nasa.gov "
                           "and put it in ~/.netrc, or set EARTHDATA_USERNAME / EARTHDATA_PASSWORD")
    return auth


def _earthaccess():
    try:
        import earthaccess
    except ImportError as err:
        raise ImportError("NSIDC-0051 downloads need the earthaccess client: pip install earthaccess "
                          "(or pip install 'pypisces[nsidc]')") from err
    return earthaccess


def nsidc0051_search(hemisphere="north", frequency="monthly", start=START, end=END):
    """URLs of the NSIDC-0051 v2 netCDF files of one hemisphere and frequency
    between ``start`` and ``end`` (CMR search, no login needed)."""
    ea = _earthaccess()
    h, f = _hemi(hemisphere), _freq(frequency)
    letter = GRIDS[h]["letter"]
    date = "??????" if f == "monthly" else "????????"
    results = ea.search_data(short_name=SHORT_NAME, version=VERSION, temporal=(str(start), str(end)),
                             granule_name=f"NSIDC0051_SEAICE_PS_{letter}25km_{date}_v2.0*")
    rx = filename_regex(h, f)
    urls = []
    for g in results:
        for link in g.data_links(access="external"):
            if rx.search(link.split("?")[0]):
                urls.append(link)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    keep = sorted({u for u in urls if t0.to_period("M").start_time <= _file_date(u, f) <= t1 + pd.offsets.MonthEnd(0)},
                  key=lambda u: os.path.basename(u))
    return keep


def download_nsidc0051(hemispheres=("north", "south"), frequency="monthly", start=START, end=END,
                       directory=None, login="all", threads=8, overwrite=False, dry_run=False, verbose=True,
                       source="repository"):
    """Download NSIDC-0051 v2 sea-ice concentration maps (once).

    Parameters
    ----------
    hemispheres : "north", "south" or both.
    frequency : "monthly" (~564 files per hemisphere, ~45 MB each
        hemisphere) or, from NASA Earthdata only, "daily" (~16 000 files per
        hemisphere, ~2.5 GB).
    start, end : dates (default: the whole record, 1978-10-26 to 2025-12-31).
    directory : default ``<data>/obs/nsidc0051/<hemisphere>/<frequency>``.
    source : "repository" (default): the monthly maps deposited in the
        pypisces data repository (original NSIDC files, no account needed;
        the drive lists the files at download time). "earthdata": NASA
        Earthdata through ``earthaccess`` (optional: a free account, ``pip
        install earthaccess``, and a network that reaches NASA; some HPC
        networks block it).
    login : Earthdata only: earthaccess login strategy ("all" tries
        ~/.netrc, the environment, then asks), or False if already logged in.
    overwrite : download again files already present.
    dry_run : only list what would be downloaded.

    Returns ``{hemisphere: [paths]}`` of all the files of the period present
    in the folder (already there or newly downloaded).
    """
    if isinstance(hemispheres, str):
        hemispheres = (hemispheres,)
    f = _freq(frequency)
    if source == "repository":
        if f != "monthly":
            raise ValueError("the pypisces data repository holds the monthly NSIDC-0051 maps only: "
                             "daily maps need source='earthdata' (NASA Earthdata account)")
        from .datarepo import download_repo_folder
        t0, t1 = pd.Timestamp(start).strftime("%Y%m"), pd.Timestamp(end).strftime("%Y%m")

        def keep(fn):
            m = re.search(r"_(\d{6})_v", fn)
            return fn.endswith(".nc") and (m is None or t0 <= m.group(1) <= t1)
        out = {}
        for hemi in map(_hemi, hemispheres):
            folder = nsidc0051_dir(hemi, f) if directory is None else os.path.join(os.fspath(directory), hemi, f)
            out[hemi] = download_repo_folder(f"nsidc0051/{hemi}/{f}", folder, keep=keep, overwrite=overwrite,
                                             dry_run=dry_run, verbose=verbose, threads=threads)
        return out
    if source != "earthdata":
        raise ValueError("source: 'repository' or 'earthdata'")
    ea = _earthaccess()
    if login and not dry_run:
        nsidc0051_login(login)
    out = {}
    for hemi in map(_hemi, hemispheres):
        folder = nsidc0051_dir(hemi, f) if directory is None else os.path.join(os.fspath(directory), hemi, f)
        os.makedirs(folder, exist_ok=True)
        urls = nsidc0051_search(hemi, f, start, end)
        todo = [u for u in urls if overwrite or not os.path.exists(os.path.join(folder, os.path.basename(u.split("?")[0])))]
        if verbose:
            print(f"NSIDC-0051 {hemi} {f}: {len(urls)} files, {len(todo)} to download -> {folder}")
        if todo and not dry_run:
            ea.download(todo, local_path=folder, threads=threads, force=overwrite, show_progress=verbose)
        files = [os.path.join(folder, os.path.basename(u.split("?")[0])) for u in urls]
        out[hemi] = files if dry_run else [p for p in files if os.path.exists(p)]
        if not dry_run and verbose and len(out[hemi]) < len(urls):
            print(f"  {len(urls) - len(out[hemi])} files missing: run again to retry")
    return out


# -------------------------------------------------------------------- read
def nsidc0051_grid(hemisphere="north", x=None, y=None):
    """Longitudes, latitudes and true cell areas (m2) of a polar
    stereographic grid (``x``, ``y`` cell centres in m; default: the full
    25 km grid). The area is 625 km2 divided by the areal scale factor of the
    projection (about 6 % smaller at the pole than at 70°)."""
    import pyproj
    h = _hemi(hemisphere)
    g = GRIDS[h]
    if x is None:
        x = g["x0"] + CELL * np.arange(g["shape"][1])
    if y is None:
        y = g["y0"] - CELL * np.arange(g["shape"][0])
    x, y = np.asarray(x, float), np.asarray(y, float)
    X, Y = np.meshgrid(x, y)
    crs = pyproj.CRS.from_epsg(g["epsg"])
    lon, lat = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(X, Y)
    dx = abs(float(np.median(np.diff(x)))) if x.size > 1 else CELL
    dy = abs(float(np.median(np.diff(y)))) if y.size > 1 else CELL
    k = pyproj.Proj(crs).get_factors(lon, lat).areal_scale
    area = dx * dy / np.asarray(k)
    return lon, lat, area


def _decode(raw):
    """Packed values (0-250 = 0-100 %, flags 251-254) -> (fraction, flag).
    Also accepts values already scaled to a fraction (flags then 1.004-1.016)."""
    raw = np.asarray(raw)
    if np.issubdtype(raw.dtype, np.integer):
        r = raw.astype(int)
    else:
        finite = raw[np.isfinite(raw)]
        scaled = finite.size > 0 and finite.max() <= 1.02
        r = np.rint(np.nan_to_num(raw * (250.0 if scaled else 1.0), nan=252)).astype(int)
    frac = np.where(r <= 250, r / 250.0, np.nan).astype("float32")
    flag = np.where(r > 250, np.clip(r, 0, 255), 0).astype("uint8")
    return frac, flag


def _icecon_var(ds):
    names = [v for v in ds.data_vars if v.upper().endswith("_ICECON")]
    if not names:
        return None
    order = {s: i for i, s in enumerate(SENSORS)}
    return max(names, key=lambda v: order.get(v.split("_")[0].upper(), -1))   # newest sensor


def _read_file(path, frequency):
    with xr.open_dataset(path, mask_and_scale=False, decode_times=False) as d:
        v = _icecon_var(d)
        x = d["x"].values if "x" in d else None
        y = d["y"].values if "y" in d else None
        if v is None:
            return None, None, x, y, None
        raw = np.squeeze(d[v].values)
        if raw.ndim != 2:
            raw = raw.reshape(raw.shape[-2:])
        frac, flag = _decode(raw)
        return frac, flag, x, y, v.split("_")[0].upper()


def nsidc0051_files(hemisphere="north", frequency="monthly", directory=None, start=None, end=None):
    """Sorted list of the NSIDC-0051 files of one hemisphere and frequency in
    ``directory`` (default ``<data>/obs/nsidc0051/<hemisphere>/<frequency>``,
    searched recursively), optionally between ``start`` and ``end``."""
    h, f = _hemi(hemisphere), _freq(frequency)
    directory = nsidc0051_dir(h, f, create=False) if directory is None else os.fspath(directory)
    rx = filename_regex(h, f)
    files = sorted(p for p in glob.glob(os.path.join(directory, "**", "*.nc"), recursive=True) if rx.search(p))
    if start is not None or end is not None:
        t0 = pd.Timestamp(start) if start is not None else pd.Timestamp.min
        t1 = pd.Timestamp(end) + pd.offsets.MonthEnd(0) if end is not None else pd.Timestamp.max
        t0 = t0.to_period("M").start_time if f == "monthly" and start is not None else t0
        files = [p for p in files if t0 <= _file_date(p, f) <= t1]
    return files


def open_nsidc0051(paths=None, hemisphere="north", frequency="monthly", start=None, end=None,
                   pole_hole="nan", coast="nan", monthly_means=False, dtype="float32", verbose=False):
    """Read NSIDC-0051 v2 maps into a Dataset on the native polar
    stereographic grid.

    Parameters
    ----------
    paths : list of files, a folder, or None for the default folder
        (``<data>/obs/nsidc0051/<hemisphere>/<frequency>``).
    start, end : optional period.
    pole_hole : "nan" (no data, default) or "ice" (concentration 1, the
        convention of the Sea Ice Index for extent) for the Arctic pole hole.
    coast : "nan" (default) or "zero" for coastal flagged cells.
    monthly_means : with daily files, average them into monthly means while
        reading (memory of one month only; time stamped on the 15th). The
        whole daily record otherwise needs ~9 GB per hemisphere: restrict
        ``start``/``end``.

    Returns
    -------
    Dataset with ``siconc`` (time, y, x) as a fraction 0-1 (NaN on land and
    missing data), ``sensor`` (time; for monthly means: of the last day),
    ``n_days`` (monthly means of daily files), the masks ``land``, ``coast``
    and ``pole_hole`` (bool), and 2-D ``lon``, ``lat`` and ``area`` (m2),
    with ``x``/``y`` in metres and the projection in ``attrs["crs"]``.
    """
    h, f = _hemi(hemisphere), _freq(frequency)
    if paths is None or (isinstance(paths, (str, os.PathLike)) and os.path.isdir(paths)):
        files = nsidc0051_files(h, f, paths, start, end)
    else:
        files = [os.fspath(p) for p in ([paths] if isinstance(paths, (str, os.PathLike)) else paths)]
        if start is not None or end is not None:
            t0 = pd.Timestamp(start) if start is not None else pd.Timestamp.min
            t1 = pd.Timestamp(end) + pd.offsets.MonthEnd(0) if end is not None else pd.Timestamp.max
            files = [p for p in files if t0.to_period("M").start_time <= _file_date(p, f) <= t1]
    if not files:
        raise FileNotFoundError(f"no NSIDC-0051 {h} {f} files found: run pp.download_nsidc0051() first "
                                f"(folder {nsidc0051_dir(h, f, create=False)})")
    files = sorted(files, key=lambda p: _file_date(p, f))
    aggregate = monthly_means and f == "daily"
    fields, times, sensors, ndays, hole_lats = [], [], [], [], []
    land = coastm = hole = None
    x0 = y0 = None
    glat = None
    month = None                    # monthly aggregation state
    acc = cnt = None
    nday, msensor, mhole = 0, "", np.nan

    def flush():
        times.append(pd.Timestamp(month.year, month.month, 15))
        if acc is None:
            fields.append(None)
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                fields.append(np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).astype(dtype))
        ndays.append(nday)
        sensors.append(msensor)
        hole_lats.append(mhole)

    for p in files:
        date = _file_date(p, f)
        frac, flag, x, y, sensor = _read_file(p, f)
        hlat = np.nan
        if frac is not None:
            if land is None:
                land = np.zeros(frac.shape, bool)
                coastm, hole = land.copy(), land.copy()
                x0, y0 = x, y
                if x0 is None:
                    g = GRIDS[h]
                    x0 = g["x0"] + CELL * np.arange(frac.shape[1])
                    y0 = g["y0"] - CELL * np.arange(frac.shape[0])
                glat = nsidc0051_grid(h, x0, y0)[1]
            if (flag == 251).any():
                hlat = float(np.abs(glat[flag == 251]).min())
            land |= flag == 254
            coastm |= flag == 253
            hole |= flag == 251
            if pole_hole == "ice":
                frac = np.where(flag == 251, 1.0, frac)
            if coast == "zero":
                frac = np.where(flag == 253, 0.0, frac)
        elif verbose:
            print("no data:", os.path.basename(p))
        if not aggregate:
            fields.append(None if frac is None else frac.astype(dtype))
            times.append(date)
            sensors.append(sensor or "")
            hole_lats.append(hlat)
            continue
        if month is None or date.to_period("M") != month:
            if month is not None:
                flush()
            month, acc, cnt, nday, msensor, mhole = date.to_period("M"), None, None, 0, "", np.nan
        mhole = np.fmin(mhole, hlat)
        if frac is not None:
            if acc is None:
                acc, cnt = np.zeros(frac.shape), np.zeros(frac.shape, int)
            ok = np.isfinite(frac)
            acc[ok] += frac[ok]
            cnt += ok
            nday += 1
            msensor = sensor or msensor
    if aggregate and month is not None:
        flush()
    if land is None:
        raise ValueError("none of the files contains an *_ICECON variable")
    shape = land.shape
    data = np.stack([np.full(shape, np.nan, dtype) if a is None else a for a in fields])
    if x0 is None:
        g = GRIDS[h]
        x0 = g["x0"] + CELL * np.arange(shape[1])
        y0 = g["y0"] - CELL * np.arange(shape[0])
    lon, lat, area = nsidc0051_grid(h, x0, y0)
    variables = {
        "siconc": (("time", "y", "x"), data, {"long_name": "sea-ice concentration", "units": "1",
                                               "source": f"NSIDC-0051 v2 ({'monthly means of daily' if aggregate else f})",
                                               "pole_hole": pole_hole}),
        "sensor": (("time",), np.array(sensors, dtype=object)),
        "pole_hole_lat": (("time",), np.array(hole_lats, "float32"),
                          {"long_name": "lowest |latitude| of the pole-hole cells (NaN: no pole hole)",
                           "units": "degrees"}),
        "land": (("y", "x"), land, {"long_name": "land (flag 254)"}),
        "coast": (("y", "x"), coastm, {"long_name": "coast (flag 253)"}),
        "pole_hole": (("y", "x"), hole, {"long_name": "cells flagged as pole hole at least once (251)"})}
    if aggregate:
        variables["n_days"] = (("time",), np.array(ndays, "int16"), {"long_name": "days averaged"})
    ds = xr.Dataset(
        variables,
        coords={"time": pd.DatetimeIndex(times), "y": ("y", np.asarray(y0, float), {"units": "m"}),
                "x": ("x", np.asarray(x0, float), {"units": "m"}),
                "lon": (("y", "x"), lon, {"units": "degrees_east"}), "lat": (("y", "x"), lat, {"units": "degrees_north"}),
                "area": (("y", "x"), area, {"units": "m2", "long_name": "true cell area"})},
        attrs={"title": "NSIDC-0051 v2 sea-ice concentration", "hemisphere": h,
               "frequency": "monthly" if aggregate else f, "crs": f"EPSG:{GRIDS[h]['epsg']}",
               "doi": DOI, "citation": CITATION})
    ds = ds.set_coords(["land", "coast", "pole_hole"])      # carried by every field (maps draw the land)
    return ds.isel(time=~ds.indexes["time"].duplicated(keep="last"))


# ---------------------------------------------------------- diagnostics
def nsidc0051_area_extent(ds, threshold=0.15, pole_hole_in_extent=True):
    """Sea-ice extent and area (10^6 km2) from NSIDC-0051 maps, with the
    Sea Ice Index conventions: extent = area of the cells >= ``threshold``,
    with the Arctic pole hole counted as ice when ``pole_hole_in_extent``;
    area = sum of concentration x cell area over the same cells, pole hole
    excluded. Works for maps read with ``pole_hole="nan"`` (hole cells
    missing) or ``"ice"`` (hole cells set to 1), and for climatologies."""
    c = ds["siconc"]
    cell = ds["area"]
    if "pole_hole_lat" in ds and "time" in c.dims:      # pole hole of each date (it shrinks in 1987 and 2008)
        hole = (np.abs(ds["lat"]) >= ds["pole_hole_lat"] - 1e-6) & ds["pole_hole_lat"].notnull()
        if "pole_hole" in ds:
            hole = hole & ds["pole_hole"]
    else:
        hole = ds["pole_hole"] if "pole_hole" in ds else xr.zeros_like(cell, dtype=bool)
    filled = c.attrs.get("pole_hole", ds.attrs.get("pole_hole")) == "ice"
    ice = (c >= threshold)
    if filled:
        if not pole_hole_in_extent:
            ice = ice & ~hole
    elif pole_hole_in_extent:
        ice = ice | (hole & c.isnull())
    extent = (ice * cell).sum(("y", "x")) / 1e12
    ca = c.where(c >= threshold, 0.0).fillna(0.0)
    if filled:
        ca = ca.where(~hole, 0.0)
    area = (ca * cell).sum(("y", "x")) / 1e12
    has_data = c.notnull().any(("y", "x"))          # dates without any data (missing files) -> NaN
    extent, area = extent.where(has_data), area.where(has_data)
    return xr.Dataset({"extent": extent.assign_attrs(units="10^6 km2", long_name=f"sea-ice extent (>= {threshold:g})"),
                       "area": area.assign_attrs(units="10^6 km2", long_name="sea-ice area (pole hole excluded)")},
                      attrs={"hemisphere": ds.attrs.get("hemisphere", ""), "source": "NSIDC-0051 v2"})


def nsidc0051_climatology(ds, period=("1991", "2020"), stats=("mean", "std"), threshold=0.15, min_years=None):
    """Monthly climatology of NSIDC-0051 concentration maps.

    Parameters
    ----------
    ds : Dataset from :func:`open_nsidc0051` (monthly, or daily: averaged to
        monthly means first) or the ``siconc`` DataArray.
    period : (first year, last year), inclusive; None for all the data.
    stats : any statistics of :func:`pypisces.climatology` ("mean", "std",
        "median", "q10", "min", "max"...).
    threshold : concentration for the ice-occurrence frequency.
    min_years : minimum number of valid years for a value (default: half of
        the years of the period); fewer gives NaN.

    Returns
    -------
    Dataset (month, y, x): one variable per statistic (``siconc_mean``,
    ``siconc_std``...), ``ice_frequency`` (fraction of the years with a
    monthly mean >= ``threshold``), ``n_years``, and the coordinates and
    masks of the input. The climatological sea-ice edge is the
    ``threshold`` contour of ``siconc_mean`` (or 0.5 of ``ice_frequency``).
    """
    from .diagnostics import climatology
    from .seaice import to_monthly
    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset(name="siconc")
    c = ds["siconc"]
    if period is not None:
        c = c.sel(time=slice(str(period[0]), f"{period[1]}-12-31"))
    if c.sizes["time"] == 0:
        raise ValueError(f"no data in the period {period}")
    if ds.attrs.get("frequency") == "daily" or (c.sizes["time"] > 1 and
                                                 np.median(np.diff(c["time"].values)).astype("timedelta64[D]") < np.timedelta64(20, "D")):
        c = to_monthly(c.to_dataset(name="siconc"))["siconc"]
    years = np.unique(c["time"].dt.year.values)
    min_years = int(np.ceil(len(years) / 2)) if min_years is None else min_years
    n = c.notnull().groupby("time.month").sum("time")
    out = climatology(c, stat=list(stats))
    if isinstance(out, xr.DataArray):
        out = out.to_dataset(name=stats[0])
    ph = c.attrs.get("pole_hole", ds.attrs.get("pole_hole", "nan"))
    res = xr.Dataset({f"siconc_{s}": out[s].where(n >= min_years).astype("float32").assign_attrs(
        long_name=f"sea-ice concentration, monthly {s}", units="1", pole_hole=ph) for s in out.data_vars})
    freq = (c >= threshold).where(c.notnull()).groupby("time.month").mean("time")
    res["ice_frequency"] = freq.where(n >= min_years).astype("float32").assign_attrs(
        long_name=f"fraction of years with monthly concentration >= {threshold:g}", units="1")
    res["n_years"] = n.astype("int16").assign_attrs(long_name="number of valid years")
    for v in ("land", "coast", "pole_hole"):
        if v in ds:
            res = res.assign_coords({v: ds[v].drop_vars([c for c in ds[v].coords if c not in ("y", "x")])})
    for v in ("lon", "lat", "area"):
        if v in ds.coords:
            res = res.assign_coords({v: ds[v]})
    first, last = int(years.min()), int(years.max())
    res.attrs.update(ds.attrs)
    res.attrs.update(title=f"NSIDC-0051 v2 sea-ice concentration climatology {first}-{last}",
                     period=f"{first}-{last}", n_years_period=len(years), threshold=threshold,
                     frequency="monthly climatology")
    return res


def model_on_nsidc0051(conc, grid, obs, method="nearest", max_dist_km=None):
    """Put a model concentration field (ORCA grid, any leading dims) on the
    NSIDC-0051 polar stereographic grid of ``obs`` (land and coast of the
    observations masked), to map biases or compute statistics cell by cell.

    ``max_dist_km``: observation cells farther than this from any model ocean
    cell get NaN. Default: the size of the largest model ocean cell in the
    hemisphere of ``obs``, so a coarse model (ORCA2) covers the 25 km grid
    without holes while observed ocean far from any model ocean stays empty."""
    from .regrid import PointInterpolator
    src_valid = grid.mask2d.values.astype(bool) if hasattr(grid, "mask2d") else None
    if max_dist_km is None:
        north = float(obs["lat"].mean()) > 0
        lat = grid.lat.values
        sel = (lat > 30) if north else (lat < -30)
        if src_valid is not None:
            sel &= src_valid
        max_dist_km = float(np.sqrt(np.nanmax(np.where(sel, grid.area.values, np.nan)))) / 1e3
    it = PointInterpolator(grid.lon.values, grid.lat.values, obs["lon"].values, obs["lat"].values,
                           method=method, max_dist_km=max_dist_km, src_valid=src_valid)
    c = conc
    try:
        if float(c.max()) > 1.5:
            c = c / 100.0
    except Exception:  # pragma: no cover
        pass
    c = grid.wet(c) if hasattr(grid, "wet") else c
    out = it(c.drop_vars([v for v in ("lon", "lat") if v in c.coords], errors="ignore"), ("y_obs", "x_obs"))
    out = out.rename(y_obs="y", x_obs="x").assign_coords(y=obs["y"], x=obs["x"], lon=obs["lon"], lat=obs["lat"])
    mask = ~(obs["land"] | obs["coast"]) if "land" in obs else True
    out = out.where(mask)
    for v in ("land", "coast"):
        if v in obs:
            out = out.assign_coords({v: obs[v].drop_vars([c for c in obs[v].coords if c not in ("y", "x")])})
    return out.assign_attrs(conc.attrs, units="1", grid="NSIDC-0051 polar stereographic")


# --------------------------------------------------------------- plots
def nsidc0051_projection(hemisphere="north"):
    """Cartopy projection of the NSIDC polar stereographic grids
    (true scale at 70°, Hughes 1980 ellipsoid)."""
    import cartopy.crs as ccrs
    globe = ccrs.Globe(semimajor_axis=6378273.0, semiminor_axis=6356889.449)
    if _hemi(hemisphere) == "north":
        return ccrs.NorthPolarStereo(central_longitude=-45, true_scale_latitude=70, globe=globe)
    return ccrs.SouthPolarStereo(central_longitude=0, true_scale_latitude=-70, globe=globe)


def plot_nsidc0051(da, hemisphere=None, ax=None, fig=None, figsize=(7, 7), cmap="Blues_r", vmin=0, vmax=1,
                   edge=0.15, title=None, colorbar=True, land_color=None, coastlines=None, **kwargs):
    """Map of a field on the NSIDC-0051 grid (concentration, climatology,
    model-minus-obs...) in its own polar stereographic projection, with the
    ``edge`` contour (None to skip). Land and missing cells show in
    ``land_color`` (default ``pp.plotting.MAP_DEFAULTS["land_color"]``).
    ``coastlines`` (default ``MAP_DEFAULTS["coastlines"]``, False): "auto"
    draws the Natural Earth coastlines when the shapefile is on disk.
    Returns ``(fig, ax, mesh)``."""
    import matplotlib.pyplot as plt
    from .plotting import get_fig_ax
    hemisphere = _hemi(hemisphere or da.attrs.get("hemisphere") or ("north" if float(da["lat"].mean()) > 0 else "south"))
    proj = nsidc0051_projection(hemisphere)
    fig, ax = get_fig_ax(ax, fig, figsize, projection=proj)
    x, y = da["x"].values, da["y"].values
    dx, dy = np.diff(x).mean(), np.diff(y).mean()
    xe = np.r_[x - dx / 2, x[-1] + dx / 2]
    ye = np.r_[y - dy / 2, y[-1] + dy / 2]
    m = ax.pcolormesh(xe, ye, np.ma.masked_invalid(da.values), transform=proj, cmap=cmap, vmin=vmin, vmax=vmax,
                      shading="flat", **kwargs)
    if edge is not None and np.isfinite(da.values).any():
        ax.contour(x, y, np.ma.masked_invalid(da.values), levels=[edge], colors="tab:red", linewidths=1.2,
                   transform=proj)       # land/missing masked: the edge does not follow the coast
    ax.set_extent([xe.min(), xe.max(), ye.min(), ye.max()], crs=proj)
    from .plotting import add_land_and_coastlines, MAP_DEFAULTS
    # land: the NSIDC land and coast flags carried by the field (when present), then Natural Earth on top
    # (MAP_DEFAULTS["land"], "auto": when on disk); cells without value elsewhere stay "no data" (white)
    lm = None
    for v in ("land", "coast"):
        if v in da.coords and da[v].dims == ("y", "x"):
            lm = da[v].values.astype(bool) if lm is None else lm | da[v].values.astype(bool)
    if lm is not None and lm.any():
        from matplotlib.colors import ListedColormap
        col = MAP_DEFAULTS["land_color"] if land_color is None else land_color
        ax.pcolormesh(xe, ye, np.ma.masked_where(~lm, np.ones(lm.shape)), cmap=ListedColormap([col]),
                      transform=proj, shading="flat", zorder=1.4)
    add_land_and_coastlines(ax, land=None, coastlines=coastlines, extent_deg=80, land_color=land_color,
                            coast_kwargs=dict(linewidth=0.4), land_mask_drawn=lm is not None and lm.any(),
                            land_zorder=1.5)
    ax.gridlines(linewidth=0.3, color="0.5", alpha=0.6)
    if colorbar:
        plt.colorbar(m, ax=ax, shrink=0.75, label=da.attrs.get("long_name", da.name or ""))
    if title:
        ax.set_title(title)
    return fig, ax, m
