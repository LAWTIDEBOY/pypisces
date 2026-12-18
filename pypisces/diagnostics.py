"""
Grid-aware diagnostics on the native ORCA grid.

Every reduction takes a ``stat`` argument: ``"mean"`` (default),
``"integral"``, ``"sum"``, ``"std"``, ``"var"``, ``"rms"``, ``"min"``,
``"max"``, ``"median"``, ``"qNN"`` (weighted quantile, e.g. ``"q90"``),
``"count"`` or ``"weight"`` (see :mod:`pypisces.stats`); a list of
statistics returns a Dataset with one variable per statistic.

Weights are the true cell areas (``e1t*e2t``), volumes
(``e1t*e2t*e3t``, partial cells at the layer limits) or thicknesses, and
the land/sea mask is applied, so results are correct on the curvilinear,
anisotropic ORCA mesh. Functions also accept data on a regular lon/lat grid
(e.g. WOA) when ``grid=None`` (cos(lat) area weights).
"""
from __future__ import annotations

import numpy as np
import xarray as xr

from .grid import EARTH_RADIUS_KM, wrap_lon
from .stats import reduce_axes, reduce_groups


# ------------------------------------------------------------------ weights
def _mask_for(da, grid):
    m = grid.mask if "depth" in da.dims else grid.mask2d
    if "depth" in da.dims and "depth" in da.coords:
        m = m.sel(depth=da["depth"])
    return m


def regular_area(da):
    """Cell areas (m2) of a regular lon/lat grid."""
    lat = da["lat"]
    dlon = np.deg2rad(np.abs(np.diff(da["lon"].values)).mean())
    dlat = np.deg2rad(np.abs(np.diff(lat.values)).mean())
    a = (EARTH_RADIUS_KM * 1e3) ** 2 * dlon * dlat * np.cos(np.deg2rad(lat))
    return (a * xr.ones_like(da["lon"], dtype=float)).rename("area")


def area_weights(da, grid, region=None):
    """Area weights (m2) matching ``da`` (0 on land / outside region).
    With ``grid=None``, ``da`` must be on a regular lon/lat grid."""
    if grid is None:
        w = regular_area(da)
    else:
        w = grid.area * _mask_for(da, grid)
    if region is not None:
        w = w * region
    return w.fillna(0.0)


def layer_thickness(grid, zmin=None, zmax=None):
    """Thickness (m) of each wet cell inside the layer [zmin, zmax]."""
    top = grid.ds["depth_w"]
    bot = top + grid.e3t
    zmin = 0.0 if zmin is None else zmin
    zmax = np.inf if zmax is None else zmax
    th = (np.minimum(bot, zmax) - np.maximum(top, zmin)).clip(min=0.0)
    return (th * grid.mask).rename("thickness")


def _regular_thickness(da, zmin=None, zmax=None):
    z = da["depth"].values
    edges = np.concatenate([[0.0], 0.5 * (z[1:] + z[:-1]), [z[-1] + 0.5 * (z[-1] - z[-2])]])
    zmin = 0.0 if zmin is None else zmin
    zmax = np.inf if zmax is None else zmax
    th = np.clip(np.minimum(edges[1:], zmax) - np.maximum(edges[:-1], zmin), 0, None)
    return xr.DataArray(th, dims="depth", coords={"depth": da["depth"]})


def thickness_weights(da, grid, zmin=None, zmax=None):
    if grid is None:
        return _regular_thickness(da, zmin, zmax)
    th = layer_thickness(grid, zmin, zmax)
    if "depth" in da.coords:
        th = th.sel(depth=da["depth"])
    return th


def volume_weights(da, grid, region=None, zmin=None, zmax=None):
    """Volume weights (m3) matching ``da``."""
    if grid is None:
        w = regular_area(da) * _regular_thickness(da, zmin, zmax)
    else:
        w = grid.area * thickness_weights(da, grid, zmin, zmax)
    if region is not None:
        w = w * region
    return w.fillna(0.0)


def _hdims(da):
    return ("y", "x") if "y" in da.dims else ("lat", "lon")


# ------------------------------------------------------------ reductions
def horizontal_stat(da, grid, stat="mean", region=None):
    """Area-weighted statistic(s) over the horizontal, per level / time
    step (dims ``(time, depth)`` whichever exist).

    ``region``: boolean 2-D mask (``grid.region_mask(...)``, ``RegionMask.mask(...)``).
    """
    return reduce_axes(da, area_weights(da, grid, region), _hdims(da), stat, "m2")


def horizontal_mean(da, grid, region=None):
    """Area-weighted horizontal mean (shortcut for ``horizontal_stat(..., "mean")``)."""
    return horizontal_stat(da, grid, "mean", region)


def volume_stat(da, grid, stat="mean", region=None, zmin=None, zmax=None):
    """Volume-weighted statistic(s) over a region and depth layer
    (partial cells at ``zmin``/``zmax`` count with their overlap).
    ``stat="integral"`` gives the volume integral (units of da x m3)."""
    return reduce_axes(da, volume_weights(da, grid, region, zmin, zmax), ("depth",) + _hdims(da), stat, "m3")


def volume_mean(da, grid, region=None, zmin=None, zmax=None):
    """Volume-weighted mean over the region and the ``zmin``-``zmax`` layer (shortcut of :func:`volume_stat`)."""
    return volume_stat(da, grid, "mean", region, zmin, zmax)


def vertical_stat(da, grid, stat="mean", zmin=None, zmax=None):
    """Thickness-weighted statistic(s) along depth for each water column
    (maps): ``"mean"``, ``"integral"`` (sum(x dz), units da x m), ``"max"``
    (e.g. subsurface maximum), ``"std"``, ``"median"``...  Land is NaN."""
    out = reduce_axes(da, thickness_weights(da, grid, zmin, zmax), ("depth",), stat, "m")
    if grid is not None:
        out = out.where(grid.mask2d)
    return out


def vertical_mean(da, grid, zmin=None, zmax=None):
    """Thickness-weighted mean of each water column between ``zmin`` and ``zmax`` (shortcut of :func:`vertical_stat`)."""
    return vertical_stat(da, grid, "mean", zmin, zmax)


def vertical_integral(da, grid, zmin=None, zmax=None):
    """``sum(da * dz)`` between ``zmin`` and ``zmax`` (units da x m; x1e3 for
    mol/L -> mol/m2)."""
    return vertical_stat(da, grid, "integral", zmin, zmax)


def total(da, grid, region=None, zmin=None, zmax=None):
    """Volume (3-D) or area (2-D) integral ``sum(da * dV)`` in units of
    da x m3 (or da x m2). For a tracer in mol/L multiply by 1e3 to get mol."""
    if "depth" in da.dims:
        return volume_stat(da, grid, "integral", region, zmin, zmax)
    return horizontal_stat(da, grid, "integral", region)


# ------------------------------------------------------- binned (zonal) stats
def _key_lonlat(da, grid):
    if grid is not None:
        return grid.lon.values, grid.lat.values
    lon, lat = np.meshgrid(da["lon"].values, da["lat"].values)
    return lon, lat


def _binned(da, grid, key, bins, dim_name, stat, region):
    nb = len(bins) - 1
    idx = np.digitize(np.ravel(key), bins) - 1
    idx = np.where((idx >= 0) & (idx < nb) & np.isfinite(np.ravel(key)), idx, -1)
    w = area_weights(da, grid, region)
    da = da.drop_vars(["lon", "lat"], errors="ignore") if grid is not None else da
    w = w.drop_vars(["lon", "lat"], errors="ignore") if grid is not None else w
    centers = 0.5 * (np.asarray(bins[:-1]) + np.asarray(bins[1:]))
    hd = _hdims(da)
    if grid is None:  # the binned coordinate itself is a dimension: rename the input
        da = da.rename({d: f"_{d}" for d in hd})
        w = w.rename({d: f"_{d}" for d in hd})
        hd = tuple(f"_{d}" for d in hd)
    return reduce_groups(da, w, hd, idx, nb, (dim_name,), (nb,), {dim_name: centers}, stat, "m2")


def zonal_stat(da, grid, stat="mean", dlat=1.0, lat_bins=None, region=None):
    """Area-weighted statistic(s) in latitude bands of width ``dlat``.

    On the curvilinear grid each cell is binned by its own latitude (grid
    rows are not latitude circles). ``region`` restricts the computation
    (e.g. Atlantic basin). Returns dims ``(..., depth, lat)``.
    """
    bins = np.arange(-90, 90 + dlat, dlat) if lat_bins is None else np.asarray(lat_bins)
    _, lat = _key_lonlat(da, grid)
    return _binned(da, grid, lat, bins, "lat", stat, region)


def zonal_mean(da, grid, dlat=1.0, lat_bins=None, region=None):
    """Area-weighted mean in latitude bands of ``dlat`` degrees (shortcut of :func:`zonal_stat`)."""
    return zonal_stat(da, grid, "mean", dlat, lat_bins, region)


def meridional_stat(da, grid, stat="mean", dlon=1.0, lon_bins=None, region=None, lon0=-180.0):
    """Area-weighted statistic(s) in longitude bands (e.g. a lon-depth
    section of the values between two latitudes given through ``region``).
    Returns dims ``(..., depth, lon)``; longitudes in [lon0, lon0+360)."""
    bins = np.arange(lon0, lon0 + 360 + dlon, dlon) if lon_bins is None else np.asarray(lon_bins)
    lon, _ = _key_lonlat(da, grid)
    return _binned(da, grid, wrap_lon(lon, lon0), bins, "lon", stat, region)


def meridional_mean(da, grid, dlon=1.0, lon_bins=None, region=None, lon0=-180.0):
    """Area-weighted mean in longitude bands of ``dlon`` degrees (shortcut of :func:`meridional_stat`)."""
    return meridional_stat(da, grid, "mean", dlon, lon_bins, region, lon0)


# --------------------------------------------------- profiles / hovmoller
def profile(da, grid, lon=None, lat=None, region=None, stat="mean"):
    """Vertical profile at the nearest ocean point to (lon, lat), or the
    area-weighted statistic(s) profile over ``region`` (``stat="std"``,
    ``["q10", "median", "q90"]``...)."""
    if lon is not None and lat is not None:
        return grid.sel_point(da, lon, lat)
    return horizontal_stat(da, grid, stat, region)


def hovmoller(da, grid, lon=None, lat=None, region=None, stat="mean"):
    """Depth-time array (dims ``(depth, time)``) at a point or for a
    statistic over a region, for :func:`pypisces.plotting.plot_hovmoller`."""
    out = profile(da, grid, lon=lon, lat=lat, region=region, stat=stat)
    return out.transpose("depth", "time", ...)


def lat_time_hovmoller(da, grid, dlat=1.0, region=None, stat="mean"):
    """Latitude-time diagram of a 2-D (surface) field (zonal statistic)."""
    return zonal_stat(da, grid, stat, dlat=dlat, region=region).transpose("lat", "time", ...)


# ------------------------------------------------------------------- time
_TIME_STATS = {"mean", "sum", "std", "var", "min", "max", "median", "count"}


def time_stat(da, stat="mean", dim="time"):
    """Statistic(s) along time (unweighted): mean, sum, std, var, min, max,
    median, count or qNN."""
    from .stats import _quantile_of, parse_stats
    stats, single = parse_stats(stat)
    out = {}
    for s in stats:
        q = _quantile_of(s)
        if s in _TIME_STATS:
            r = getattr(da, s)(dim)
        elif q is not None:
            r = da.quantile(q, dim).drop_vars("quantile")
        else:
            raise ValueError(f"{s!r} is not available along time")
        out[s] = r.assign_attrs(da.attrs, statistic=s)
    return out[stats[0]] if single else xr.Dataset(out)


def climatology(da, freq="month", stat="mean"):
    """Seasonal cycle statistic(s) (``freq`` = "month" or "season"), e.g.
    ``stat=["mean", "std"]`` for the mean seasonal cycle and its
    interannual spread."""
    from .stats import _quantile_of, parse_stats
    stats, single = parse_stats(stat)
    g = da.groupby(f"time.{freq}")
    out = {}
    for s in stats:
        q = _quantile_of(s)
        if s in _TIME_STATS:
            r = getattr(g, s)("time")
        elif q is not None:
            r = g.quantile(q, "time").drop_vars("quantile")
        else:
            raise ValueError(f"{s!r} is not available along time")
        out[s] = r.assign_attrs(da.attrs, statistic=s)
    return out[stats[0]] if single else xr.Dataset(out)


def anomaly(da, freq="month"):
    """Anomalies relative to the mean seasonal cycle."""
    return (da.groupby(f"time.{freq}") - da.groupby(f"time.{freq}").mean("time")).assign_attrs(da.attrs)


def annual_mean(da):
    """Annual means (weighted by month length when time is monthly)."""
    try:
        dpm = da["time"].dt.days_in_month
        w = dpm.groupby("time.year") / dpm.groupby("time.year").sum()
        return (da * w).groupby("time.year").sum("time", min_count=1).assign_attrs(da.attrs)
    except (AttributeError, TypeError):
        return da.groupby("time.year").mean("time").assign_attrs(da.attrs)
