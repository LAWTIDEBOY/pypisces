"""General assessment of a model run against observations: one set of figures per variable.

For every variable the same views are produced on the observation grid:

* :func:`map_comparison`: three maps in one figure, model, observations and
  model minus observations (common mask, shared colour scale, symmetric
  difference scale, statistics in the titles);
* :func:`plot_taylor`: Taylor diagram, global and per ocean (RECCAP2 basins);
* :func:`plot_basin_profiles`: mean vertical profiles per ocean (Atlantic,
  Pacific, Indian, Arctic, Southern; RECCAP2 ``open_ocean`` mask);
* :func:`plot_series_comparison`: time series, interannual (monthly and
  annual means) and seasonal cycle, when the observations have a time axis;
* :func:`plot_zonal_comparison`: latitudinal distribution (zonal means).

:func:`assess_field` runs the climatological ones (maps, Taylor, profiles,
zonal means) for one variable and returns its statistics;
:func:`summary_table` gathers them. The model is put on the observation grid
with :func:`on_obs_grid` (horizontal regridding with reusable weights,
vertical interpolation to the observed levels, observation mask).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["on_obs_grid", "time_mean", "map_comparison", "basin_masks", "basin_profiles", "plot_basin_profiles",
           "zonal_comparison", "plot_zonal_comparison", "plot_series_comparison", "plot_taylor", "assess_field",
           "summary_table", "area_mean_series", "area_series",
           "TRANSECTS", "section_on_obs", "transect_comparison", "plot_transect_taylor"]

_RG = {}
_BASINS = {}
TIME_DIMS = ("time", "month", "season")


def _regridder(grid, lon, lat):
    from .regrid import RegularRegridder
    key = (id(grid), lon.size, lat.size, float(lon[0]), float(lon[-1]), float(lat[0]), float(lat[-1]))
    if key not in _RG:
        if len(_RG) > 8:
            _RG.clear()
        _RG[key] = RegularRegridder(grid, lon=lon, lat=lat)
    return _RG[key]


def time_mean(da, month=None):
    """Mean over the time-like dims (``time``, ``month``, ``season``), or the
    calendar ``month`` (1-12) of a monthly series or climatology."""
    if month is not None:
        if "month" in da.dims:
            return da.sel(month=month)
        if "time" in da.dims:
            return da.sel(time=da.time.dt.month == month).mean("time", keep_attrs=True)
    for d in TIME_DIMS:
        if d in da.dims:
            da = da.mean(d, keep_attrs=True)
    return da


def _is_native(da):
    return "lon" in da.coords and np.ndim(da["lon"]) == 2


def _same_grid(m, o):
    """True when ``m`` is already on the grid of ``o`` (same horizontal coordinates)."""
    if "lon" not in m.coords or "lon" not in o.coords:
        return False
    return np.shape(m["lon"]) == np.shape(o["lon"]) and np.allclose(
        np.asarray(m["lon"].values, float), np.asarray(o["lon"].values, float), equal_nan=True)




def on_obs_grid(model, grid, obs, mask=True, depth=True):
    """``model`` on the grid of ``obs`` (regular lon/lat, optional depth).

    A native ORCA field is regridded (weights built once per grid pair and
    reused) and, when both have a depth axis, interpolated to the observed
    levels. ``mask``: keep only the points where the observations have data
    (any time step). A model already on the observation grid is returned
    (masked) as is."""
    from .regrid import interp_depth
    if "y" in model.dims and "x" in model.dims and "lon" not in model.coords and grid is not None:
        model = model.assign_coords(lon=grid.lon, lat=grid.lat)              # native field without coordinates
    if _is_native(model) and not _same_grid(model, obs):
        out = _regridder(grid, np.asarray(obs["lon"].values), np.asarray(obs["lat"].values))(model)
    else:
        out = model
    if depth and "depth" in out.dims and "depth" in obs.dims and (
            out.sizes["depth"] != obs.sizes["depth"] or not np.allclose(out.depth.values, obs.depth.values)):
        out = interp_depth(out, obs.depth.values)
    if mask:
        m = obs.notnull()
        for d in [d for d in m.dims if d not in out.dims]:
            m = m.any(d)
        if not set(m.dims) <= set(out.dims):
            raise ValueError(f"on_obs_grid: the model {tuple(out.dims)} is not on the observation grid "
                             f"{tuple(obs.dims)} (a native field needs its grid=)")
        out = out.where(m)
    out.attrs = dict(model.attrs)
    return out


def _cos_w(da):
    """Horizontal weights: the ``area`` coordinate if any (e.g. NSIDC-0051),
    cos(lat) on a regular grid, uniform on other 2-D grids."""
    if "area" in da.coords:
        return da["area"].astype(float)
    if np.ndim(da["lat"]) == 2:
        return xr.ones_like(da["lat"], dtype=float)
    return np.cos(np.deg2rad(da["lat"])) * xr.ones_like(da["lon"], dtype=float)


def _stats(m, o):
    m, o = xr.align(m, o, join="inner")
    ok = np.isfinite(m) & np.isfinite(o)
    w = (_cos_w(o) * xr.ones_like(o)).where(ok, 0.0)
    sw = float(w.sum())
    if sw == 0:
        return dict(n=0, mean_model=np.nan, mean_obs=np.nan, bias=np.nan, rmse=np.nan, corr=np.nan,
                    std_ratio=np.nan)
    mm, om = float((m.fillna(0) * w).sum()) / sw, float((o.fillna(0) * w).sum()) / sw
    dm, do = (m - mm).where(ok, 0), (o - om).where(ok, 0)
    cov = float((w * dm * do).sum()) / sw
    sm, so = np.sqrt(float((w * dm ** 2).sum()) / sw), np.sqrt(float((w * do ** 2).sum()) / sw)
    return dict(n=int(ok.sum()), mean_model=mm, mean_obs=om, bias=mm - om,
                rmse=float(np.sqrt(float((w * (m - o).where(ok, 0) ** 2).sum()) / sw)),
                corr=float(cov / (sm * so)) if sm > 0 and so > 0 else np.nan,
                std_ratio=float(sm / so) if so > 0 else np.nan)


def _fmt(v):
    if not np.isfinite(v):
        return "nan"
    a = abs(v)
    return f"{v:.3g}" if a < 1e4 else f"{v:.3e}"


def _depth_label(da):
    if "depth" in da.coords and da["depth"].size == 1:
        return f"{float(da['depth']):.0f} m"
    return ""


def map_comparison(model, obs, grid=None, depth=None, month=None, name=None, units=None, cmap="viridis",
                   diff_cmap="RdBu_r", vmin=None, vmax=None, dmax=None, levels=None, projection=None,
                   central_longitude=0.0, polar=None, lat_limit=None, extent=None, common=True, log=False,
                   figsize=None, model_label="Model", obs_label="Observations", title=None, **map_kw):
    """Three maps in one figure: model, observations, model - observations.

    ``model``: native ORCA field (regridded to the observation grid with
    ``grid``) or a field already on the observation grid; ``obs``: regular
    lon/lat field. Both may have depth and time-like dims: ``depth`` selects
    a level (the model is interpolated to it), ``month`` a calendar month,
    otherwise time-like dims are averaged. ``common`` (default): only points
    where both have data. The model and observation maps share the colour
    scale (2-98 % of both, or ``vmin``/``vmax``, ``levels``); the difference
    scale is symmetric (98 % of |difference|, or ``dmax``). ``log``: maps of
    log10 values (chlorophyll, NPP), difference as log10(model/obs).

    The area-weighted means are in the titles; bias, RMSE, correlation and
    std ratio in the figure title. Returns ``(fig, axes, stats)``."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from .plotting import plot_map, _robust_limits
    m, o = time_mean(model, month), time_mean(obs, month)
    if depth is not None:
        from .regrid import interp_depth
        if "depth" in o.dims:
            o = o.sel(depth=depth, method="nearest")
        dsel = float(o["depth"]) if "depth" in o.coords else depth
        if "depth" in m.dims:
            m = interp_depth(m, [dsel]).isel(depth=0) if _is_native(m) else m.sel(depth=dsel, method="nearest")
    if _is_native(m) and not _same_grid(m, o):
        if grid is None:
            raise ValueError("map_comparison: a native ORCA model field needs grid=")
        m = on_obs_grid(m, grid, o, mask=False, depth=False)
    m, o = xr.align(m.squeeze(drop=True), o.squeeze(drop=True), join="inner")
    m, o = m.compute(), o.compute()
    if common:
        ok = np.isfinite(m) & np.isfinite(o)
        m, o = m.where(ok), o.where(ok)
    if log:
        m, o = np.log10(m.where(m > 0)), np.log10(o.where(o > 0))
    d = m - o
    st = _stats(m, o)
    if vmin is None or vmax is None:
        lo, hi = _robust_limits(np.concatenate([np.ravel(m.values), np.ravel(o.values)]), vmin, vmax, True)
        vmin, vmax = (lo if vmin is None else vmin), (hi if vmax is None else vmax)
    if dmax is None:
        a = np.abs(d.values[np.isfinite(d.values)])
        dmax = float(np.percentile(a, 98)) if a.size else 1.0
        dmax = dmax if dmax > 0 else 1.0
    name = name or model.attrs.get("long_name") or model.name or "field"
    units = units if units is not None else model.attrs.get("units", obs.attrs.get("units", ""))
    lab = f"log10({units})" if log else units
    if projection is None and polar is None:
        projection = ccrs.Robinson(central_longitude=central_longitude) if extent is None else \
            ccrs.PlateCarree(central_longitude=central_longitude)
    figsize = figsize or ((19, 6.2) if polar else (21, 4.6))
    fig, axs = plt.subplots(1, 3, figsize=figsize)
    kw = dict(polar=polar, lat_limit=lat_limit, extent=extent, robust=False, **map_kw)
    if polar is None:
        kw["projection"] = projection
    mean_word = "geometric mean" if log else "mean"
    axes = []
    for k, (fld, t, cm, lim) in enumerate((
            (m, f"{model_label}: {mean_word} {_fmt(10 ** st['mean_model'] if log else st['mean_model'])}", cmap,
             (vmin, vmax)),
            (o, f"{obs_label}: {mean_word} {_fmt(10 ** st['mean_obs'] if log else st['mean_obs'])}", cmap,
             (vmin, vmax)),
            (d, f"{model_label} - {obs_label}" if not log else f"log10({model_label} / {obs_label})", diff_cmap,
             (-dmax, dmax)))):
        _, ax, _ = plot_map(fld, ax=axs[k], fig=fig, cmap=cm, vmin=lim[0], vmax=lim[1],
                            levels=levels if k < 2 else None, title=t, cbar_label=lab, **kw)
        axes.append(ax)
    where = _depth_label(o) or _depth_label(m)
    import calendar
    when = f", {calendar.month_name[int(month)]}" if month is not None else ""
    lg = "log10 " if log else ""
    fig.suptitle(title or (f"{name}{' at ' + where if where else ''}{when} [{units}]: {lg}bias {_fmt(st['bias'])}, "
                           f"{lg}RMSE {_fmt(st['rmse'])}, r = {_fmt(st['corr'])}, std ratio {_fmt(st.get('std_ratio', np.nan))}"
                           f" (n = {st['n']})"), fontsize="large")
    return fig, axes, st


# ---------------------------------------------------------------- basins
def basin_masks(target):
    """RECCAP2 ``open_ocean`` RegionMask (Atlantic, Pacific, Indian, Arctic,
    Southern) on ``target`` (an observation DataArray/grid), cached."""
    from .regions import reccap2_masks
    lat, lon = np.asarray(target["lat"].values), np.asarray(target["lon"].values)
    key = (lat.shape, lon.shape, float(lat.ravel()[0]), float(lon.ravel()[0]))
    if key not in _BASINS:
        tgt = target.isel({d: 0 for d in target.dims if d not in ("lat", "lon")}) if hasattr(target, "dims") else target
        _BASINS[key] = reccap2_masks(target=tgt, variables=("open_ocean",))["open_ocean"]
    return _BASINS[key]


def basin_profiles(model, obs, regions=None, basins=None):
    """Mean profiles per ocean basin: Dataset ``model``, ``obs``
    (region, depth), area-weighted over the points where both have data.
    ``model`` and ``obs`` on the same regular grid (see :func:`on_obs_grid`);
    time-like dims are averaged. ``regions`` default: :func:`basin_masks`."""
    m, o = time_mean(model), time_mean(obs)
    m, o = xr.align(m, o, join="inner")
    ok = m.notnull() & o.notnull()
    regions = basin_masks(o) if regions is None else regions
    pm = regions.stat(m.where(ok), None, "mean", regions=basins)
    po = regions.stat(o.where(ok), None, "mean", regions=basins)
    return xr.Dataset({"model": pm, "obs": po})


def plot_basin_profiles(model, obs, regions=None, depth_max=None, name=None, units=None, log_depth=False,
                        xlog=False, model_label="Model", obs_label="Observations", figsize=None, title=None,
                        basins=None):
    """One panel per ocean basin: mean profile of the model and the
    observations (same points). Returns ``(fig, axes, profiles)``."""
    import matplotlib.pyplot as plt
    pr = basin_profiles(model, obs, regions, basins).compute()
    regs = list(pr.region.values)
    fig, axes = plt.subplots(1, len(regs), figsize=figsize or (max(3.4 * len(regs), 4.5), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    units = units if units is not None else model.attrs.get("units", "")
    for ax, r in zip(axes, regs):
        for v, lab, c in (("obs", obs_label, "k"), ("model", model_label, "tab:red")):
            p = pr[v].sel(region=r)
            ax.plot(p.values, p.depth.values, color=c, lw=2.5 if v == "model" else 1.4,
                    ls="-" if v == "model" else "--", label=lab)
        ax.set_title(str(r).split("/")[-1])
        ax.set_xlabel(units)
        ax.grid(alpha=0.3)
        if xlog:
            ax.set_xscale("log")
    axes[0].invert_yaxis() if not axes[0].yaxis_inverted() else None
    if log_depth:
        axes[0].set_yscale("symlog", linthresh=50)
    if depth_max is not None:
        axes[0].set_ylim(depth_max, 0)
    axes[0].set_ylabel("depth [m]")
    axes[0].legend(fontsize="small")
    fig.suptitle(title or f"{name or model.attrs.get('long_name') or model.name}: mean profile per ocean "
                          "(RECCAP2 basins, common points)")
    fig.tight_layout()
    return fig, axes, pr


# ---------------------------------------------------------------- zonal means
def zonal_comparison(model, obs, depth=None, month=None, dlat=1.0):
    """Zonal means (mean over longitude of the common points) of a 2-D
    field, or of a 3-D field at ``depth``: Dataset ``model``, ``obs``, ``n``
    (lat). On a 2-D grid (e.g. NSIDC-0051) the points are averaged in
    ``dlat`` latitude bands."""
    m, o = time_mean(model, month), time_mean(obs, month)
    if depth is not None:
        m = m.sel(depth=depth, method="nearest") if "depth" in m.dims else m
        o = o.sel(depth=depth, method="nearest") if "depth" in o.dims else o
    m, o = xr.align(m.squeeze(drop=True), o.squeeze(drop=True), join="inner")
    ok = m.notnull() & o.notnull()
    if "lon" in m.dims:
        return xr.Dataset({"model": m.where(ok).mean("lon"), "obs": o.where(ok).mean("lon"), "n": ok.sum("lon")})
    lat = np.ravel(o["lat"].values)
    okv = np.ravel(ok.values)
    edges = np.arange(np.floor(np.nanmin(lat[okv]) if okv.any() else -90), 90 + dlat, dlat)
    idx = np.digitize(lat, edges) - 1
    nb = len(edges) - 1
    out = {}
    for k, a in (("model", m), ("obs", o)):
        v = np.ravel(a.values)
        good = okv & (idx >= 0) & (idx < nb)
        s_ = np.bincount(idx[good], v[good], nb)
        c_ = np.bincount(idx[good], None, nb)
        out[k] = ("lat", np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan))
        out["n"] = ("lat", c_)
    return xr.Dataset(out, coords={"lat": 0.5 * (edges[:-1] + edges[1:])})


def plot_zonal_comparison(model, obs, depth=None, months=None, name=None, units=None, ax=None, xlim=None,
                          model_label="Model", obs_label="Observations", title=None, ylog=False):
    """Latitudinal distribution: zonal mean of the model and of the
    observations (same points), at ``depth`` for 3-D fields. ``months``:
    a dict ``{label: month or list of months}`` draws one pair of curves per
    period (e.g. ``{"March": 3, "September": 9}``); default: the time mean.
    Returns ``(fig, ax, zonal)``."""
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4.2))
    else:
        fig = ax.figure
    periods = {"": None} if not months else months
    out = {}
    colors = plt.get_cmap("tab10").colors
    for k, (lab, mo) in enumerate(periods.items()):
        if isinstance(mo, (list, tuple)):
            mm = xr.concat([time_mean(model, x) for x in mo], "p").mean("p")
            oo = xr.concat([time_mean(obs, x) for x in mo], "p").mean("p")
            z = zonal_comparison(mm, oo, depth)
        else:
            z = zonal_comparison(model, obs, depth, mo)
        z = z.compute()
        out[lab or "mean"] = z
        c = colors[k % 10] if months else "tab:red"
        ax.plot(z.lat, z.model, color=c, lw=2.5, label=f"{model_label} {lab}".strip())
        ax.plot(z.lat, z.obs, color=c if months else "k", lw=2.0, ls="--", label=f"{obs_label} {lab}".strip())
    units = units if units is not None else model.attrs.get("units", "")
    ax.set_xlabel("latitude")
    ax.set_ylabel(units)
    if ylog:
        ax.set_yscale("log")
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(alpha=0.3)
    ax.legend(fontsize="small", ncol=2 if months else 1)
    where = f" at {float(model['depth'].sel(depth=depth, method='nearest')):.0f} m" if (
        depth is not None and "depth" in model.dims) else ""
    ax.set_title(title or f"{name or model.attrs.get('long_name') or model.name}{where}: zonal mean (common points)")
    return fig, ax, out


# ---------------------------------------------------------------- time series
def area_mean_series(da, grid=None, region=None):
    """Area-weighted mean over space of a ([time], y, x) ORCA field (cell
    areas of ``grid``) or of a field on an observation grid (cos(lat), or
    its ``area`` coordinate). ``region``: boolean mask on the same grid."""
    if grid is not None and _is_native(da) and np.shape(da["lon"]) == np.shape(grid.lon):
        w = grid.area.where(grid.mask2d, 0.0)
        dims = ("y", "x")
    else:
        w = _cos_w(da)
        dims = tuple(da["lat"].dims) if np.ndim(da["lat"]) == 2 else ("lat", "lon")
    ok = da.notnull() if region is None else da.notnull() & region
    w = w.where(ok, 0.0)
    out = (da.fillna(0) * w).sum(dims) / w.sum(dims)
    return out.where(w.sum(dims) > 0).assign_attrs(da.attrs)


def area_series(model, grid, obs, depth=None, region=None):
    """Area-mean series of the model and the observations over their common
    points: the model (native ORCA, any number of time steps) is put on the
    observation grid, masked where the observations have no data (the same
    calendar month for a monthly climatology ``obs(month, ...)``), and the
    observations are masked where the model never has data. ``depth``:
    level (nearest) of 3-D fields; ``region``: boolean mask on the
    observation grid (e.g. ``basin_masks(obs).mask("Atlantic")``).
    Returns ``(model_series, obs_series)``."""
    m, o = model, obs
    if depth is not None:
        m = m.sel(depth=depth, method="nearest") if "depth" in m.dims else m
        o = o.sel(depth=depth, method="nearest") if "depth" in o.dims else o
    m = on_obs_grid(m, grid, o, mask=False, depth=False)
    if "month" in o.dims and "time" in m.dims:
        om = o.notnull().sel(month=m["time"].dt.month.values).rename(month="time").assign_coords(time=m["time"])
        m = m.where(om)
    elif "time" in o.dims and "time" in m.dims:
        m = m.where(o.notnull().any("time"))
    else:
        m = m.where(o.notnull().any([d for d in o.dims if d in TIME_DIMS]) if any(
            d in o.dims for d in TIME_DIMS) else o.notnull())
    seen = m.notnull()
    for d in [d for d in seen.dims if d in TIME_DIMS]:
        seen = seen.any(d)
    o = o.where(seen)
    if region is not None:
        region = region.astype(bool)
    return (area_mean_series(m, region=region).compute().assign_attrs(model.attrs),
            area_mean_series(o, region=region).compute().assign_attrs(obs.attrs))


def plot_series_comparison(model, obs, name=None, units=None, model_label="Model", obs_label="Observations",
                           title=None, figsize=(17, 4.2), annual=True, xlim="model"):
    """Time series model vs observations: left, the monthly series (thin)
    and annual means (thick) over the whole records, common period shaded
    (interannual); right, the mean seasonal cycle (± 1 std of the monthly
    values) over the common years. ``obs`` may be a monthly climatology
    (``month`` dim): then only the seasonal panel compares them.
    Returns ``(fig, axes, stats)`` with the statistics of the common months
    (bias, RMSE, correlation of the monthly series and of their anomalies).
    ``xlim``: "model" (default: the model period, one year on each side),
    "all" (whole records) or a (start, end) pair of dates."""
    import matplotlib.pyplot as plt
    from .periods import check_overlap
    model, obs = model.compute(), obs.compute()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [2.6, 1]})
    units = units if units is not None else model.attrs.get("units", "")
    name = name or model.attrs.get("long_name") or model.name or "series"
    stats = {}
    if "time" in model.dims:
        a1.plot(model.time, model, color="tab:red", lw=1.1, alpha=0.6)
        if annual and model.sizes["time"] >= 12:
            ya = model.groupby("time.year").mean()
            a1.plot(pd.to_datetime([f"{y}-07-01" for y in ya.year.values]), ya, color="tab:red", lw=2.8,
                    marker="o", ms=5, label=f"{model_label} (annual)")
    if "time" in obs.dims:
        a1.plot(obs.time, obs, color="k", lw=1.1, alpha=0.6)
        if annual and obs.sizes["time"] >= 12:
            yo = obs.groupby("time.year").mean()
            a1.plot(pd.to_datetime([f"{y}-07-01" for y in yo.year.values]), yo, color="k", lw=2.8, marker="o",
                    ms=5, label=f"{obs_label} (annual)")
        if "time" in model.dims:
            check_overlap(model, obs, f"{name}: {model_label} vs {obs_label}", verbose=True)
            mi = pd.DatetimeIndex(model.time.values).to_period("M")
            oi = pd.DatetimeIndex(obs.time.values).to_period("M")
            common = mi.intersection(oi)
            if len(common):
                a1.axvspan(common.min().to_timestamp(), common.max().to_timestamp(how="end"), color="0.9", zorder=0)
                ms = pd.Series(model.values, index=mi).groupby(level=0).mean().loc[common]
                os_ = pd.Series(obs.values, index=oi).groupby(level=0).mean().loc[common]
                am = ms - ms.groupby(ms.index.month).transform("mean")
                ao = os_ - os_.groupby(os_.index.month).transform("mean")
                stats = dict(n_months=len(common), bias=float((ms - os_).mean()),
                             rmse=float(np.sqrt(((ms - os_) ** 2).mean())), corr=float(ms.corr(os_)),
                             corr_anomalies=float(am.corr(ao)) if len(common) > 12 else np.nan)
    elif "month" in obs.dims and "time" in model.dims:          # climatology: repeated over the model years
        rep = obs.sel(month=model["time"].dt.month.values)
        a1.plot(model.time, rep.values, color="k", lw=1.5, ls="--", label=f"{obs_label} (climatology, repeated)")
        a1.text(0.01, 0.02, f"{obs_label}: climatology only (no interannual series)", transform=a1.transAxes,
                ha="left", va="bottom", color="0.4", fontsize="small")
    disjoint = "time" in model.dims and "time" in obs.dims and not stats.get("n_months")
    if disjoint:                                       # no common month: both whole records, each own cycle
        a1.text(0.01, 0.97, "no common month: each record over its own period", transform=a1.transAxes,
                ha="left", va="top", color="tab:red", fontsize="small")
    if xlim == "model" and "time" in model.dims and model.sizes["time"] > 1 and not disjoint:
        t = pd.DatetimeIndex(model.time.values)
        a1.set_xlim(t.min() - pd.Timedelta(days=365), t.max() + pd.Timedelta(days=365))
    elif isinstance(xlim, (tuple, list)):
        a1.set_xlim(pd.Timestamp(xlim[0]), pd.Timestamp(xlim[1]))
    a1.set_ylabel(units)
    a1.grid(alpha=0.3)
    a1.legend(fontsize="small")
    a1.set_title("Interannual: monthly values (thin) and annual means")

    def _cycle(da, common_years=None):
        if "month" in da.dims:
            return da.values, None
        t = pd.DatetimeIndex(da.time.values)
        s = pd.Series(da.values, index=t)
        if common_years is not None:
            s = s[s.index.year.isin(common_years)]
        g = s.groupby(s.index.month)
        return g.mean().reindex(range(1, 13)).values, g.std().reindex(range(1, 13)).values

    yrs = None
    if "time" in model.dims and "time" in obs.dims:
        yrs = sorted(set(pd.DatetimeIndex(model.time.values).year) & set(pd.DatetimeIndex(obs.time.values).year))
        yrs = yrs or None
    mon = np.arange(1, 13)
    for da, lab, c in ((model, model_label, "tab:red"), (obs, obs_label, "k")):
        mean, std = _cycle(da, yrs)
        a2.plot(mon, mean, color=c, lw=2.5, marker="o", ms=5, label=lab)
        if std is not None:
            a2.fill_between(mon, mean - std, mean + std, color=c, alpha=0.12)
    if True:                                           # seasonal-cycle statistics (also without common months)
        mc, _ = _cycle(model, yrs)
        oc, _ = _cycle(obs, yrs)
        ok = np.isfinite(mc) & np.isfinite(oc)
        if ok.sum() > 2:
            stats.setdefault("seasonal_corr", float(np.corrcoef(mc[ok], oc[ok])[0, 1]))
            stats.setdefault("seasonal_bias", float(np.mean(mc[ok] - oc[ok])))
    a2.set_xticks(mon)
    a2.set_xticklabels(list("JFMAMJJASOND"))
    a2.set_title("Seasonal cycle" + (f" ({min(yrs)}-{max(yrs)})" if yrs else
                                     (" (each over its own period)" if "time" in model.dims and "time" in obs.dims
                                      else "")))
    a2.grid(alpha=0.3)
    a2.legend(fontsize="small")
    nice = {"bias": "bias", "rmse": "RMSE", "corr": "r", "corr_anomalies": "r (anomalies)",
            "seasonal_corr": "r (seasonal cycle)", "seasonal_bias": "mean bias (seasonal cycle)"}
    txt = ", ".join(f"{nice.get(k, k)} {_fmt(v)}" for k, v in stats.items() if k != "n_months")
    fig.suptitle(title or f"{name} [{units}]" + (f": {txt} ({stats.get('n_months')} common months)" if stats.get(
        "n_months") else (f": {txt}" if txt else "")))
    fig.tight_layout()
    return fig, (a1, a2), stats


# ---------------------------------------------------------------- Taylor
def plot_taylor(model, obs, regions=None, weights="area", name=None, title=None, basins=True, **kw):
    """Taylor diagram of ``model`` (on the observation grid) against ``obs``:
    one point for the global ocean and, with ``basins``, one per RECCAP2
    basin (statistics over all levels and months present, area- or
    volume-weighted). ``basins``: True (the five RECCAP2 basins), a list of
    basin names (e.g. ``["Arctic"]``) or False (global only). Returns
    ``(fig, diagram, stats)``."""
    from .taylor import taylor_diagram
    m, o = xr.align(model, obs, join="inner")
    if isinstance(weights, str) and ("area" in o.coords or np.ndim(o["lat"]) == 2):
        w = _cos_w(o)
        if weights == "volume" and "depth" in o.dims:
            from .diagnostics import volume_weights
            w = volume_weights(o, None)
        weights = xr.broadcast(w, o)[0]
        basins = basins if "lat" in o.dims else False
    models = {"Global": m}
    if basins:
        regions = basin_masks(o) if regions is None else regions
        for r in (regions.regions if basins is True else basins):
            models[str(r).split("/")[-1]] = regions.where(m, r)
    out = taylor_diagram(models, o, weights=weights,
                         title=title or f"{name or model.attrs.get('long_name') or model.name}: Taylor diagram",
                         **kw)
    return out


# ---------------------------------------------------------------- sections (3-D fields)
#: Default sections of :func:`transect_comparison` for 3-D fields: meridional
#: lines through the three ocean basins (close to the GO-SHIP A16, P16 and
#: I07 lines), as way-points (lon, lat).
TRANSECTS = {"Atlantic 25°W": [(-25.0, -60.0), (-25.0, 65.0)],
             "Pacific 150°W": [(-150.0, -67.0), (-150.0, 58.0)],
             "Indian 60°E": [(60.0, -65.0), (60.0, 24.0)]}


def section_on_obs(da, path, step=None):
    """Values of a regular-grid field (``lat``, ``lon``, optional ``depth``)
    along a path, nearest grid point every ``step`` degrees (default the grid
    spacing) between the way-points ``[(lon, lat), ...]`` (straight lines in
    lon/lat), or the zonal mean over a basin when ``path`` is a boolean mask
    on the grid (e.g. ``basin_masks(obs).mask("Atlantic")``). Returns a
    DataArray (``[depth,] point``) with the coordinates ``lon``, ``lat`` and
    ``distance`` (km) along ``point``; a zonal mean has dims (``[depth,] lat``)."""
    da = time_mean(da)
    if isinstance(path, xr.DataArray):
        return da.where(path.values if path.dims == ("lat", "lon") else path).mean("lon")
    pts = [tuple(map(float, p)) for p in path]
    if step is None:
        step = float(abs(np.median(np.diff(da["lat"].values))))
    lons, lats = [], []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(max(abs(x1 - x0), abs(y1 - y0)) / step)), 1)
        f = np.linspace(0, 1, n, endpoint=False)
        lons.append(x0 + f * (x1 - x0))
        lats.append(y0 + f * (y1 - y0))
    lons.append([pts[-1][0]])
    lats.append([pts[-1][1]])
    lon, lat = np.concatenate(lons), np.concatenate(lats)
    lon_w = (lon + 180) % 360 - 180 if float(da["lon"].min()) < 0 else lon % 360
    out = da.sel(lon=xr.DataArray(lon_w, dims="point"), lat=xr.DataArray(lat, dims="point"), method="nearest")
    rad = np.deg2rad
    dist = np.concatenate([[0.0], np.cumsum(6371.0 * np.arccos(np.clip(
        np.sin(rad(lat[:-1])) * np.sin(rad(lat[1:])) + np.cos(rad(lat[:-1])) * np.cos(rad(lat[1:]))
        * np.cos(rad(lon[1:] - lon[:-1])), -1, 1)))])
    return out.drop_vars(["lon", "lat"]).assign_coords(lon=("point", lon), lat=("point", lat),
                                                       distance=("point", dist)).assign_attrs(da.attrs)


def _section_x(sec):
    if "point" not in sec.dims:
        return "lat", sec["lat"].values, "latitude"
    lon = sec["lon"].values
    if np.ptp(lon) < 1e-6:
        return "lat", sec["lat"].values, "latitude"
    if np.ptp(sec["lat"].values) < 1e-6:
        return "lon", lon, "longitude"
    return "distance", sec["distance"].values, "distance along the section [km]"


def _taylor_section_stats(m, o):
    """Thickness-weighted statistics of two sections (depth x point)."""
    m, o = xr.align(m, o, join="inner")
    ok = np.isfinite(m) & np.isfinite(o)
    if "depth" in o.dims and o.sizes["depth"] > 1:
        z = o["depth"].values
        edges = np.concatenate([[z[0]], 0.5 * (z[1:] + z[:-1]), [z[-1] + 0.5 * (z[-1] - z[-2])]])
        w = xr.DataArray(np.diff(edges), dims="depth", coords={"depth": o["depth"]}) * xr.ones_like(o)
    else:
        w = xr.ones_like(o)
    if "lat" in o.dims:                                         # zonal mean: cos(lat) too
        w = w * np.cos(np.deg2rad(o["lat"]))
    w = w.where(ok, 0.0)
    sw = float(w.sum())
    if sw == 0:
        return dict(n=0, bias=np.nan, rmse=np.nan, corr=np.nan, std_ratio=np.nan, mean_model=np.nan,
                    mean_obs=np.nan)
    mm, om = float((m.fillna(0) * w).sum()) / sw, float((o.fillna(0) * w).sum()) / sw
    dm, do = (m - mm).where(ok, 0), (o - om).where(ok, 0)
    sm, so = np.sqrt(float((w * dm ** 2).sum()) / sw), np.sqrt(float((w * do ** 2).sum()) / sw)
    cov = float((w * dm * do).sum()) / sw
    return dict(n=int(ok.sum()), mean_model=mm, mean_obs=om, bias=mm - om,
                rmse=float(np.sqrt(float((w * (m - o).where(ok, 0) ** 2).sum()) / sw)),
                corr=float(cov / (sm * so)) if sm > 0 and so > 0 else np.nan,
                std_ratio=float(sm / so) if so > 0 else np.nan, crmse_n=float(np.sqrt(max(
                    sm ** 2 + so ** 2 - 2 * cov, 0.0)) / so) if so > 0 else np.nan)


def transect_comparison(model, obs, path=None, name=None, units=None, grid=None, cmap="viridis",
                        diff_cmap="RdBu_r", vmin=None, vmax=None, dmax=None, depth_max=None, log=False,
                        model_label="Model", obs_label="Observations", title=None, figsize=None,
                        section_name=None, upper=1000.0):
    """Three depth sections in one figure: model, observations, model -
    observations, along ``path`` (way-points ``[(lon, lat), ...]``, or a
    boolean basin mask on the observation grid for a basin zonal mean; see
    :func:`section_on_obs`). ``model`` on the observation grid (or native ORCA
    with ``grid``; time-like dims are averaged). Common points only, shared
    colour scale, symmetric difference scale; thickness-weighted bias, RMSE,
    r and std ratio in the title. ``upper`` (m): each panel is split in two,
    0-``upper`` (stretched) above ``upper``-bottom (``None``: one linear
    depth axis). Returns ``(fig, axes, stats, sections)``
    with ``sections = (model_section, obs_section)``."""
    import matplotlib.pyplot as plt
    from .plotting import _robust_limits
    path = TRANSECTS["Atlantic 25°W"] if path is None else path
    m = model
    if _is_native(m) and not _same_grid(m, obs):
        if grid is None:
            raise ValueError("transect_comparison: a native ORCA model field needs grid=")
        m = on_obs_grid(time_mean(m), grid, obs)
    ms, os_ = section_on_obs(m, path).compute(), section_on_obs(obs, path).compute()
    ms, os_ = xr.align(ms, os_, join="inner")
    ok = np.isfinite(ms) & np.isfinite(os_)
    ms, os_ = ms.where(ok), os_.where(ok)
    if log:
        ms, os_ = np.log10(ms.where(ms > 0)), np.log10(os_.where(os_ > 0))
    d = ms - os_
    st = _taylor_section_stats(ms, os_)
    if vmin is None or vmax is None:
        lo, hi = _robust_limits(np.concatenate([np.ravel(ms.values), np.ravel(os_.values)]), vmin, vmax, True)
        vmin, vmax = (lo if vmin is None else vmin), (hi if vmax is None else vmax)
    if dmax is None:
        a = np.abs(d.values[np.isfinite(d.values)])
        dmax = float(np.percentile(a, 98)) if a.size else 1.0
        dmax = dmax if dmax > 0 else 1.0
    xname, x, xlabel = _section_x(os_)
    units = units if units is not None else model.attrs.get("units", obs.attrs.get("units", ""))
    lab = f"log10({units})" if log else units
    z = os_["depth"].values
    zmax = depth_max if depth_max is not None else float(z.max())
    split = upper is not None and zmax > upper * 1.2
    fig = plt.figure(figsize=figsize or (21, 5.6 if split else 4.4))
    gs = fig.add_gridspec(2 if split else 1, 3, height_ratios=[1, 1] if split else [1], hspace=0.04, wspace=0.12)
    axes = []
    for k, (fld, t, cm, lim) in enumerate((
            (ms, model_label, cmap, (vmin, vmax)), (os_, obs_label, cmap, (vmin, vmax)),
            (d, f"{model_label} - {obs_label}" if not log else f"log10({model_label} / {obs_label})", diff_cmap,
             (-dmax, dmax)))):
        dimx = "point" if "point" in fld.dims else "lat"
        vals = fld.transpose("depth", dimx).values
        rows = [(0, upper), (upper, zmax)] if split else [(0, zmax)]
        col = []
        for r, (z0, z1) in enumerate(rows):
            ax = fig.add_subplot(gs[r, k], sharey=axes[0][r] if axes else None)
            pm = ax.pcolormesh(x, z, vals, cmap=cm, vmin=lim[0], vmax=lim[1], shading="nearest")
            ax.grid(False)
            ax.set_facecolor("0.6")                               # below the sea floor / no data
            ax.set_ylim(z1, z0)
            if r < len(rows) - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(xlabel)
            if k > 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("depth [m]")
            col.append(ax)
        col[0].set_title(t)
        good = np.isfinite(vals).any(axis=0)
        if good.any():
            for ax in col:
                pad = 0.02 * (np.nanmax(x[good]) - np.nanmin(x[good]) + 1e-9)
                ax.set_xlim(np.nanmin(x[good]) - pad, np.nanmax(x[good]) + pad)
        fig.colorbar(pm, ax=col, label=lab, extend="both", pad=0.02, fraction=0.05)
        axes.append(col)
    sname = section_name or ("basin zonal mean" if isinstance(path, xr.DataArray) else
                             " → ".join(f"({p[0]:g}, {p[1]:g})" for p in (path[0], path[-1])))
    lg = "log10 " if log else ""
    fig.suptitle(title or f"{name or model.attrs.get('long_name') or model.name}, {sname} [{units}]: "
                          f"{lg}bias {_fmt(st['bias'])}, {lg}RMSE {_fmt(st['rmse'])}, r = {_fmt(st['corr'])}, "
                          f"std ratio {_fmt(st['std_ratio'])}")
    return fig, axes, st, (ms, os_)


def plot_transect_taylor(sections, name=None, title=None, obs_label="Observations", **kw):
    """Taylor diagram of the sections of :func:`transect_comparison`: one
    point per section (``{section name: (model_section, obs_section)}``),
    each normalised by the observed std of its own section, thickness-weighted.
    Returns ``(fig, diagram, stats)`` (DataFrame, one row per section)."""
    from .taylor import TaylorDiagram
    import matplotlib.pyplot as plt
    rows = {k: _taylor_section_stats(m, o) for k, (m, o) in sections.items()}
    df = pd.DataFrame(rows).T
    neg = bool((df["corr"] < 0).any())
    dia = TaylorDiagram(std_ref=1.0, negative=neg, ref_label=obs_label,
                        title=title or f"{name or ''}: Taylor diagram of the sections (thickness-weighted)")
    fig = dia.fig
    markers = "osD^vP*Xh"
    colors = plt.get_cmap("tab10").colors
    for i, (k, r) in enumerate(df.iterrows()):
        if np.isfinite(r["std_ratio"]) and np.isfinite(r["corr"]):
            dia.add_sample(r["std_ratio"], r["corr"], label=k, marker=markers[i % len(markers)],
                           color=colors[i % 10])
    dia.legend()
    return fig, dia, df


# ---------------------------------------------------------------- one variable
def assess_field(model, obs, grid, name, units=None, depths=(0,), months=None, regions=None, cmap="viridis",
                 diff_cmap="RdBu_r", vmin=None, vmax=None, dmax=None, depth_max=None, log=False, taylor=True,
                 profiles=True, zonal=None, zonal_depth=None, zonal_months=None, polar=None, lat_limit=None,
                 extent=None, transects=None, basin_sections=("Atlantic", "Pacific"), basins=None, model_label="Model",
                 obs_label="Observations", show=True):
    """All the climatological figures of one variable.

    * :func:`map_comparison` at each of ``depths`` (3-D fields) and each
      calendar month of ``months``;
    * :func:`plot_taylor` (global and RECCAP2 basins; ``basins``: a list of
      basin names, e.g. ``["Arctic"]``, also for the profiles);
    * 3-D fields: :func:`plot_basin_profiles`, then :func:`transect_comparison`
      along each section of ``transects`` (default :data:`TRANSECTS`:
      Atlantic 25°W, Pacific 150°W, Indian 60°E) and the zonal mean of each
      basin of ``basin_sections``, and :func:`plot_transect_taylor` of all
      these sections;
    * 2-D (surface) fields: :func:`plot_zonal_comparison` (latitudinal
      distribution; ``zonal_months`` for one curve per period). ``zonal=True``
      draws it for 3-D fields too (at ``zonal_depth``).

    ``model``: native ORCA field; ``obs``: observation field in the same
    units. Returns a dict with the model on the observation grid
    (``on_obs``) and the global statistics (``stats``, for
    :func:`summary_table`)."""
    import matplotlib.pyplot as plt
    try:
        from IPython.display import display
    except ImportError:                          # outside Jupyter / IPython
        display = print
    on = on_obs_grid(model, grid, obs).compute()
    obs = obs.compute()
    units = units if units is not None else model.attrs.get("units", "")
    three_d = "depth" in on.dims and "depth" in obs.dims and obs.sizes.get("depth", 1) > 1
    tbasins = (True if basins is None else list(basins)) if "lat" in obs.dims else False   # RECCAP2: regular grids
    res = {"on_obs": on, "figures": []}
    for dz in (depths if three_d else [None]):
        for mo in (months or [None]):
            f, _, st = map_comparison(on, obs, depth=dz, month=mo, name=name, units=units, cmap=cmap,
                                      diff_cmap=diff_cmap, vmin=vmin, vmax=vmax, dmax=dmax, log=log, polar=polar,
                                      lat_limit=lat_limit, extent=extent, model_label=model_label,
                                      obs_label=obs_label)
            res["figures"].append(f)
            if show:
                plt.show()
    if taylor:
        ot, oo = time_mean(on), time_mean(obs)
        if log:
            ot, oo = np.log10(ot.where(ot > 0)), np.log10(oo.where(oo > 0))
        fig, dia, tst = plot_taylor(ot, oo, regions=regions, weights="volume" if three_d else "area",
                                    name=name + (" (log10)" if log else ""), basins=tbasins)
        res["taylor"] = tst
        res["figures"].append(fig)
        if show:
            plt.show()
    if profiles and three_d and "lat" in obs.dims:
        f, _, pr = plot_basin_profiles(on, obs, regions=regions, depth_max=depth_max, name=name, units=units,
                                       model_label=model_label, obs_label=obs_label, basins=basins)
        res["profiles"] = pr
        res["figures"].append(f)
        if show:
            plt.show()
    if three_d and "lat" in obs.dims and (transects is None or transects):
        secs = {}
        paths = dict(TRANSECTS if transects is None else transects)
        if basin_sections:
            bm = basin_masks(obs) if regions is None else regions
            for b in basin_sections:
                paths[f"{b} zonal mean"] = bm.mask(b)
        for k, path in paths.items():
            f, _, sst, sec = transect_comparison(on, obs, path, name=name, units=units, cmap=cmap,
                                                 diff_cmap=diff_cmap, vmin=vmin, vmax=vmax, dmax=dmax,
                                                 depth_max=depth_max, log=log, model_label=model_label,
                                                 obs_label=obs_label, section_name=k)
            secs[k] = sec
            res["figures"].append(f)
            if show:
                plt.show()
        if taylor and secs:
            f, _, tst = plot_transect_taylor(secs, name=name, obs_label=obs_label)
            res["transect_taylor"] = tst
            res["figures"].append(f)
            if show:
                plt.show()
        res["transects"] = secs
    if zonal is None:
        zonal = not three_d
    if zonal:
        zd = zonal_depth if zonal_depth is not None else (depths[0] if three_d else None)
        f, _, z = plot_zonal_comparison(on, obs, depth=zd, months=zonal_months, name=name, units=units,
                                        model_label=model_label, obs_label=obs_label)
        res["zonal"] = z
        res["figures"].append(f)
        if show:
            plt.show()
    m3, o3 = time_mean(on), time_mean(obs)
    st = _stats(m3, o3)
    st.update(variable=name, units=units, observations=obs_label)
    res["stats"] = st
    if show:
        display(pd.DataFrame([st]).set_index("variable")[["units", "observations", "mean_model", "mean_obs", "bias",
                                                           "rmse", "corr", "std_ratio", "n"]].round(3))
    return res


def summary_table(results):
    """One row per variable from the ``stats`` of :func:`assess_field`
    results (dict or list)."""
    rows = [r["stats"] if isinstance(r, dict) and "stats" in r else r
            for r in (results.values() if isinstance(results, dict) else results)]
    cols = ["units", "observations", "mean_model", "mean_obs", "bias", "rmse", "corr", "std_ratio", "n"]
    df = pd.DataFrame(rows).set_index("variable")
    return df[[c for c in cols if c in df.columns]]
