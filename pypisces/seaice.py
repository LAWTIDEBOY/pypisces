"""
Sea-ice area and extent: model diagnostics, NSIDC Sea Ice Index
observations (G02135 v4) and model-observation comparison.

Definitions (as in the NSIDC Sea Ice Index):

* **extent** = total area of the cells with concentration >= 15 %;
* **area**   = sum of concentration x cell area over the same cells
  (concentrations below 15 % count as open water, as in the Sea Ice Index;
  ``area_threshold=0`` for the plain sum).

Both in 10^6 km2, per hemisphere (or region). On the ORCA grid the true cell
areas (``e1t * e2t``) are used.

Observations (``download_observations(..., nsidc=True)``):

* daily extent, ``N_seaice_extent_daily_v4.0.csv`` /
  ``S_seaice_extent_daily_v4.0.csv`` (every other day before 20 Aug 1987,
  no data 3 Dec 1987 - 13 Jan 1988);
* monthly extent **and area**, ``N_MM_extent_v4.0.csv`` (one file per month);
  NSIDC monthly values are averages of the daily values.

Caveats when comparing with a model: the Arctic **pole hole** is counted as
ice in the observed extent but excluded from the observed area (its size
changes with the sensors, which creates steps in the area series in 1987 and
2008), and passive-microwave concentrations underestimate area in summer
(melt ponds). Monthly-mean model concentrations give slightly different
extents from the average of daily extents.
"""
from __future__ import annotations

import glob as _glob
import os

import numpy as np
import pandas as pd
import xarray as xr

NSIDC_BASE = "https://noaadata.apps.nsidc.org/NOAA/G02135"
CONC_NAMES = ("siconc", "ice_conc", "iceconc", "ileadfra", "soicecov", "sic", "aice", "fice")


# ------------------------------------------------------------------ model
def find_concentration(ds):
    """Name of the sea-ice concentration variable in a model Dataset."""
    for n in CONC_NAMES:
        if n in ds:
            return n
    for v in ds.data_vars:
        sn = ds[v].attrs.get("standard_name", "")
        if sn in ("sea_ice_area_fraction", "sea_ice_fraction"):
            return v
    raise KeyError(f"no sea-ice concentration variable among {list(ds.data_vars)}")


def sea_ice_area_extent(conc, grid=None, threshold=0.15, hemispheres=("north", "south"), regions=None,
                        daily_to_monthly=False, area_threshold=None):
    """Sea-ice area and extent (10^6 km2) from a concentration field.

    Parameters
    ----------
    conc : DataArray (time, y, x) on the ORCA grid (or (time, lat, lon) on a
        regular grid with ``grid=None``), fraction 0-1 or percent (detected).
    threshold : extent cutoff (0.15).
    area_threshold : concentrations below it are ignored in the area
        (default: ``threshold``, as NSIDC; 0 for the plain sum).
    hemispheres : "north" / "south" (by latitude of the cells).
    regions : optional ``{name: boolean mask}`` or a :class:`RegionMask`
        (e.g. WWF Arctic regions) to compute per region instead.
    daily_to_monthly : average daily values to monthly means afterwards
        (as NSIDC does).

    Returns a Dataset with ``area`` and ``extent`` (dims ``hemisphere`` or
    ``region``, then ``time``).
    """
    from .diagnostics import regular_area
    from .regions import RegionMask

    c = conc.drop_vars([v for v in ("lon", "lat") if v in conc.coords and conc[v].ndim > 1], errors="ignore")
    try:
        cmax = float(c.max())
    except Exception:  # pragma: no cover
        cmax = 1.0
    if cmax > 1.5:  # percent
        c = c / 100.0
    if grid is not None:
        cell = (grid.area * grid.mask2d).drop_vars(["lon", "lat"], errors="ignore")
        lat = grid.lat.drop_vars(["lon", "lat"], errors="ignore")
        hdims = ("y", "x")
    else:
        cell = regular_area(conc)
        lat = conc["lat"] * xr.ones_like(conc["lon"], dtype=float)
        hdims = ("lat", "lon")
    if isinstance(regions, RegionMask):
        regions = {r: regions.mask(r).drop_vars(["lon", "lat"], errors="ignore") for r in regions.regions}
    if regions is None:
        masks = {h: (lat >= 0) if h == "north" else (lat < 0) for h in hemispheres}
        dim = "hemisphere"
    else:
        masks = dict(regions)
        dim = "region"
    c = c.fillna(0.0).clip(0, 1)
    at = threshold if area_threshold is None else area_threshold
    ca = c.where(c >= at, 0.0) if at > 0 else c
    out_a, out_e = [], []
    for name, m in masks.items():
        w = cell.where(m, 0.0)
        out_a.append((ca * w).sum(hdims) / 1e12)
        out_e.append(((c >= threshold) * w).sum(hdims) / 1e12)
    area = xr.concat(out_a, dim=dim).assign_coords({dim: list(masks)})
    extent = xr.concat(out_e, dim=dim).assign_coords({dim: list(masks)})
    ds = xr.Dataset({"area": area.assign_attrs(units="10^6 km2", long_name="sea-ice area"),
                     "extent": extent.assign_attrs(units="10^6 km2", long_name=f"sea-ice extent (>= {threshold:g})")})
    if daily_to_monthly and "time" in ds.dims:
        ds = to_monthly(ds)
    return ds


def to_monthly(ds):
    """Monthly means (time stamped on the 15th), keeping attributes."""
    m = ds.resample(time="1MS").mean(keep_attrs=True)
    return m.assign_coords(time=m["time"] + np.timedelta64(14, "D"))


# ------------------------------------------------------------ observations
def nsidc_sources(hemispheres=("north", "south"), daily=True, monthly=True):
    """Download list (:class:`ObsSource`) of the NSIDC Sea Ice Index v4 CSV files."""
    from .observations import ObsSource
    out = []
    for h in hemispheres:
        H = h[0].upper()
        if daily:
            fn = f"{H}_seaice_extent_daily_v4.0.csv"
            out.append(ObsSource(name=f"nsidc_{h}_daily", url=f"{NSIDC_BASE}/{h}/daily/data/{fn}",
                                 filename=os.path.join("nsidc", fn), group="NSIDC", expect_netcdf=False,
                                 description=f"NSIDC Sea Ice Index v4 daily extent, {h}",
                                 citation="Fetterer et al., Sea Ice Index, Version 4, NSIDC, doi:10.7265/a98x-0f50"))
        if monthly:
            for m in range(1, 13):
                fn = f"{H}_{m:02d}_extent_v4.0.csv"
                out.append(ObsSource(name=f"nsidc_{h}_{m:02d}", url=f"{NSIDC_BASE}/{h}/monthly/data/{fn}",
                                     filename=os.path.join("nsidc", fn), group="NSIDC", expect_netcdf=False,
                                     description=f"NSIDC Sea Ice Index v4 monthly extent and area, {h}, month {m}",
                                     citation="Fetterer et al., Sea Ice Index, Version 4, NSIDC, doi:10.7265/a98x-0f50"))
    return out


def open_nsidc_daily(path):
    """Daily extent (10^6 km2) from ``N/S_seaice_extent_daily_v4.0.csv``
    (two header lines; rows Year, Month, Day, Extent, Missing, Source)."""
    rows = []
    with open(path) as f:
        for line in f:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                y, m, d, e = int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])
            except ValueError:
                continue                                       # header lines
            miss = float(parts[4]) if len(parts) > 4 and parts[4].replace(".", "", 1).isdigit() else np.nan
            rows.append((y, m, d, e, miss))
    df = pd.DataFrame(rows, columns=["year", "month", "day", "extent", "missing"])
    t = pd.to_datetime(df[["year", "month", "day"]])
    ext = xr.DataArray(np.where(df["extent"].values < 0, np.nan, df["extent"].values), dims="time",
                       coords={"time": t.values}, name="extent",
                       attrs={"units": "10^6 km2", "long_name": "sea-ice extent (NSIDC Sea Ice Index v4, daily)"})
    ext = ext.where(ext.time != np.datetime64("1984-09-14"))   # flagged bad day
    return ext.assign_coords(missing=("time", df["missing"].values))


def open_nsidc_monthly(paths):
    """Monthly extent and area (10^6 km2) from the ``N/S_MM_extent_v4.0.csv``
    files (any number; concatenated and sorted). -9999 -> NaN."""
    files = sorted(_glob.glob(paths)) if isinstance(paths, (str, os.PathLike)) else list(paths)
    frames = [pd.read_csv(f, skipinitialspace=True) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"mo": "month"})
    t = pd.to_datetime(dict(year=df["year"], month=df["month"], day=15))
    out = xr.Dataset({k: ("time", np.where(df[k].values < -900, np.nan, df[k].values.astype(float)),
                          {"units": "10^6 km2", "long_name": f"sea-ice {k} (NSIDC Sea Ice Index v4, monthly)"})
                      for k in ("extent", "area")}, coords={"time": t.values})
    return out.sortby("time")


def load_nsidc(directory=None, hemispheres=("north", "south")):
    """All NSIDC series found in ``directory`` (default ``<data>/obs/nsidc``,
    as written by ``download_observations``): Dataset with ``extent_daily`` (daily),
    ``extent`` and ``area`` (monthly), dim ``hemisphere``."""
    if directory is None:
        from .paths import obs_dir
        directory = obs_dir("nsidc", create=False)
    daily, monthly = [], []
    for h in hemispheres:
        H = h[0].upper()
        d = os.path.join(directory, f"{H}_seaice_extent_daily_v4.0.csv")
        daily.append(open_nsidc_daily(d).drop_vars("missing").rename(time="time_daily")
                     if os.path.exists(d) else None)
        mf = sorted(_glob.glob(os.path.join(directory, f"{H}_[01][0-9]_extent_v4.0.csv")))
        monthly.append(open_nsidc_monthly(mf) if mf else None)
    out = xr.Dataset()
    if all(m is not None for m in monthly):
        mm = xr.concat(monthly, dim="hemisphere", join="outer").assign_coords(hemisphere=list(hemispheres))
        out["extent"], out["area"] = mm["extent"], mm["area"]
    if all(d is not None for d in daily):
        dd = xr.concat(daily, dim="hemisphere", join="outer").assign_coords(hemisphere=list(hemispheres))
        out["extent_daily"] = dd
        if "extent" not in out:  # monthly means of daily values (NSIDC method)
            m = to_monthly(dd.rename(time_daily="time").to_dataset(name="extent"))["extent"]
            out["extent"] = m
    out.attrs["source"] = "NSIDC Sea Ice Index v4 (G02135), doi:10.7265/a98x-0f50"
    return out


# --------------------------------------------------------------- comparison
def _trend_per_decade(s):
    t = (s["time"] - s["time"][0]) / np.timedelta64(1, "D") / 3652.5
    ok = np.isfinite(s.values)
    if ok.sum() < 24:
        return np.nan
    return float(np.polyfit(t.values[ok], s.values[ok], 1)[0])


def _monthly_key(da, label):
    """``da`` with one value per month, indexed by year * 100 + month
    (monthly means of sub-monthly or duplicated time steps)."""
    key = (da.time.dt.year * 100 + da.time.dt.month).values
    out = da.assign_coords(time=key)
    n_dup = key.size - np.unique(key).size
    if n_dup:
        times = np.asarray(da.time.values)
        exact = times.size - np.unique(times).size
        why = (f"{exact} repeated time stamps (overlapping files?) and " if exact else "") + \
            "several values per month averaged to monthly means"
        print(f"compare_sea_ice: {label}: {key.size} time steps -> {np.unique(key).size} months ({why})")
        out = out.groupby("time").mean()
    return out


def compare_sea_ice(model, obs, variable="extent", period=None, verbose=True):
    """Model vs observed monthly sea-ice ``variable`` ("extent" or "area"),
    per hemisphere, over the common period (or ``period=("1990", "2014")``).
    The model and observation periods and their common months are printed;
    with no month in common a WARNING is printed and None is returned.

    Returns a Dataset with: mean model/obs, ``bias``, ``rmse``, ``corr``
    (monthly series), ``corr_anom`` (anomalies w.r.t. each mean seasonal
    cycle), seasonal ``amplitude`` (max - min of the mean cycle) model/obs,
    months of the ``min``/``max``, March and September means, and linear
    ``trend`` (10^6 km2 per decade; needs >= 2 years).
    """
    m = model[variable]
    o = obs[variable]
    if period is not None:
        m, o = m.sel(time=slice(*period)), o.sel(time=slice(*period))
    # compare month by month (time stamps may differ within the month); several values in a month
    # (5-day or daily output, overlapping files) are averaged into one monthly value
    mk, ok_ = _monthly_key(m, "model"), _monthly_key(o, "observations")
    from .periods import check_overlap
    common = check_overlap(m, o, f"sea-ice {variable}", verbose=verbose)
    mk, ok_ = xr.align(mk, ok_, join="inner")
    if (common is not None and common.size == 0) or mk.sizes["time"] == 0:
        return None
    month = (mk.time % 100).values
    mk, ok_ = mk.assign_coords(month=("time", month)), ok_.assign_coords(month=("time", month))
    cm, co = mk.groupby("month").mean(), ok_.groupby("month").mean()
    am, ao = mk.groupby("month") - cm, ok_.groupby("month") - co
    valid = mk.notnull() & ok_.notnull()

    def corr(a, b):
        a, b = a.where(valid), b.where(valid)
        return xr.corr(a, b, dim="time")

    tm = mk.assign_coords(time=pd.to_datetime({"year": mk.time.values // 100, "month": mk.time.values % 100, "day": 15}).values)
    to = ok_.assign_coords(time=tm.time)
    res = xr.Dataset({
        "mean_model": mk.where(valid).mean("time").drop_vars("month", errors="ignore"),
        "mean_obs": ok_.where(valid).mean("time").drop_vars("month", errors="ignore"),
        "bias": (mk - ok_).mean("time").drop_vars("month", errors="ignore"),
        "rmse": np.sqrt(((mk - ok_) ** 2).mean("time")).drop_vars("month", errors="ignore"),
        "corr": corr(mk, ok_), "corr_anom": corr(am, ao),
        "amplitude_model": cm.max("month") - cm.min("month"), "amplitude_obs": co.max("month") - co.min("month"),
        "month_min_model": cm.idxmin("month"), "month_min_obs": co.idxmin("month"),
        "month_max_model": cm.idxmax("month"), "month_max_obs": co.idxmax("month"),
        "march_model": cm.sel(month=3, drop=True), "march_obs": co.sel(month=3, drop=True),
        "september_model": cm.sel(month=9, drop=True), "september_obs": co.sel(month=9, drop=True),
        "n_months": valid.sum("time"),
    })
    dims = [d for d in mk.dims if d != "time"]
    if mk.sizes["time"] >= 24:
        def trend(s):
            if dims:
                return xr.DataArray([_trend_per_decade(s.sel({dims[0]: k})) for k in s[dims[0]].values],
                                    dims=dims, coords={dims[0]: s[dims[0]]})
            return _trend_per_decade(s)
        res["trend_model"] = trend(tm)
        res["trend_obs"] = trend(to)
    res.attrs.update(variable=variable, units="10^6 km2 (trend: per decade)",
                     period=f"{str(tm.time.values[0])[:7]} to {str(tm.time.values[-1])[:7]}")
    return res


# -------------------------------------------------------------------- plots
_HEMI_TITLE = {"north": "Arctic", "south": "Antarctic"}


def plot_sea_ice(model=None, obs=None, variables=("extent", "area"), hemispheres=("north", "south"), axes=None,
                 fig=None, obs_daily=True, clim_period=None, model_label="model", obs_label="NSIDC",
                 colors=("tab:red", "k"), figsize=None):
    """Sea-ice diagnostics panel (one row per hemisphere and variable):

    1. monthly time series (model, observations; daily observed extent in
       light grey when available),
    2. mean seasonal cycle with the observed interannual range (min-max) and
       +/-1 std band,
    3. anomalies w.r.t. each mean seasonal cycle.

    ``model``: Dataset from :func:`sea_ice_area_extent`; ``obs``: from
    :func:`load_nsidc` (either may be None). The observed seasonal cycle and
    anomalies are computed over ``clim_period`` (default: the model period
    when a model is given, else the whole record). ``model`` may also be a dict
    ``{label: Dataset}`` to overlay several runs. Returns ``fig, axes``
    (``axes=`` a (n_rows, 3) array of existing axes, or ``fig=``).
    """
    import matplotlib.pyplot as plt

    models = model if isinstance(model, dict) else ({model_label: model} if model is not None else {})
    rows = [(h, v) for h in hemispheres for v in variables
            if (obs is not None and v in obs) or any(v in m for m in models.values())]
    disjoint = False
    if obs is not None and models:
        from .periods import check_overlap
        ov = [v for v in variables if v in obs]
        disjoint = bool(ov) and all(check_overlap(m, obs[ov[0]], f"sea ice, {name}", verbose=True).size == 0
                                    for name, m in models.items())   # warned: still plotted, own periods
        fig = fig or plt.figure(figsize=figsize or (18, 3.6 * len(rows)))
        axes = np.array(fig.subplots(len(rows), 3, gridspec_kw={"width_ratios": [2.2, 1, 1.6]}, squeeze=False))
    else:
        axes = np.atleast_2d(axes)
        fig = fig or axes.flat[0].figure
    mcols = plt.get_cmap("tab10")
    if clim_period is None and models and not disjoint:
        # observed climatology and anomalies over the model period (common period), so that a
        # long-term trend in the observations does not offset the comparison
        tt = np.concatenate([m[k].time.values for m in models.values() for k in variables if k in m])
        clim_period = (str(tt.min())[:10], str(tt.max())[:10])
    for r, (h, v) in enumerate(rows):
        a_ts, a_sc, a_an = axes[r]
        title = f"{_HEMI_TITLE.get(h, h)} sea-ice {v}"
        if obs is not None and v in obs and h in obs[v].hemisphere:
            o = obs[v].sel(hemisphere=h)
            if obs_daily and v == "extent" and "extent_daily" in obs:
                od = obs["extent_daily"].sel(hemisphere=h)
                a_ts.plot(od["time_daily"].values, od.values, color="0.75", lw=0.9, label=f"{obs_label} daily")
            a_ts.plot(o.time.values, o.values, color=colors[1], lw=1.8, label=f"{obs_label} monthly")
            oc = o.sel(time=slice(*clim_period)) if clim_period else o
            g = oc.groupby("time.month")
            mean, sd, lo, hi = g.mean(), g.std(), g.min(), g.max()
            mo = mean.month.values
            a_sc.fill_between(mo, lo, hi, color="0.85", label=f"{obs_label} min–max")
            a_sc.fill_between(mo, mean - sd, mean + sd, color="0.6", alpha=0.6, label=f"{obs_label} ±1σ")
            a_sc.plot(mo, mean, color=colors[1], lw=2.2, label=f"{obs_label} mean")
            an = o.groupby("time.month") - mean
            a_an.plot(an.time.values, an.values, color=colors[1], lw=1.5, label=obs_label)
            if clim_period:
                a_sc.set_title(f"mean seasonal cycle ({clim_period[0][:4]}–{clim_period[1][:4]})")
        for k, (lab, mds) in enumerate(models.items()):
            if v not in mds or h not in mds[v].coords.get("hemisphere", []):
                continue
            col = colors[0] if len(models) == 1 else mcols(k)
            s = mds[v].sel(hemisphere=h)
            a_ts.plot(s.time.values, s.values, color=col, lw=2.0, label=lab)
            gm = s.groupby("time.month")
            a_sc.plot(gm.mean().month, gm.mean(), color=col, lw=2.6, marker="o", ms=5, label=lab)
            an = s.groupby("time.month") - gm.mean()
            a_an.plot(an.time.values, an.values, color=col, lw=1.8, label=lab)
        units = "10⁶ km²"
        a_ts.set_title(title)
        a_ts.set_ylabel(f"{v} [{units}]")
        if not a_sc.get_title():
            a_sc.set_title("mean seasonal cycle")
        a_sc.set_xticks(range(1, 13))
        a_sc.set_xticklabels(list("JFMAMJJASOND"))
        a_an.set_title("anomalies")
        a_an.axhline(0, color="0.5", lw=1.0)
        for a in (a_ts, a_sc, a_an):
            a.grid(alpha=0.3)
        a_ts.legend(fontsize="small", loc="upper right")
        a_sc.legend(fontsize="small", loc="best", markerscale=2)
        # zoom the time axes on the model period when both are shown (not when they do not overlap)
        if models and obs is not None and not disjoint:
            t0 = min(m[v].time.values.min() for m in models.values() if v in m)
            t1 = max(m[v].time.values.max() for m in models.values() if v in m)
            pad = np.timedelta64(365, "D")
            for a in (a_ts, a_an):
                a.set_xlim(t0 - pad, t1 + pad)
    fig.tight_layout()
    return fig, axes


def plot_sea_ice_edge(conc, grid=None, hemisphere="north", ax=None, fig=None, threshold=0.15, cmap="Blues_r",
                      edge_color="tab:red", obs_edge=None, title=None, **kwargs):
    """Polar map of sea-ice concentration with the ``threshold`` (15 %) ice
    edge contour (optionally a second, observed concentration field
    ``obs_edge`` drawn as a dashed contour)."""
    import cartopy.crs as ccrs

    from .plotting import plot_map
    c = conc / 100.0 if float(conc.max()) > 1.5 else conc
    c = c.assign_attrs(long_name="sea-ice concentration", units="1")
    fig, ax, _ = plot_map(c, ax=ax, fig=fig, polar=hemisphere, lat_limit=kwargs.pop("lat_limit", None),
                          cmap=cmap, vmin=0, vmax=1, robust=False,
                          title=title or f"Sea-ice concentration and {threshold:.0%} edge", **kwargs)

    def _edge(field, color, ls):
        lon, lat = field["lon"].values, field["lat"].values
        if lon.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)
        vals = np.asarray(field.values, float)
        keep = lat > 0 if hemisphere == "north" else lat < 0
        rows = np.flatnonzero(keep.any(axis=1))
        lon, lat, vals = lon[rows], lat[rows], np.where(keep[rows], vals[rows], np.nan)
        lon, lat = np.concatenate([lon, lon[:, :1]], 1), np.concatenate([lat, lat[:, :1]], 1)
        vals = np.concatenate([vals, vals[:, :1]], 1)
        xyz = ax.projection.transform_points(ccrs.PlateCarree(), lon, lat)
        ax.contour(xyz[..., 0], xyz[..., 1], np.ma.masked_invalid(vals), levels=[threshold], colors=[color],
                   linewidths=1.8, linestyles=ls, transform=ax.projection, zorder=6)

    _edge(c, edge_color, "-")
    if obs_edge is not None:
        oc = obs_edge / 100.0 if float(obs_edge.max()) > 1.5 else obs_edge
        _edge(oc, "k", "--")
    return fig, ax
