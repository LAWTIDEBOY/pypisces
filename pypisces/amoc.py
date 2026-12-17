"""Atlantic meridional overturning circulation (AMOC).

Two sources of the overturning stream function ψ(z, y) (Sv):

* **online**, from the NEMO diagnostic ``diaptr`` (``zomsfatl`` for the
  Atlantic, ``zomsfglo`` global...), read by :func:`open_moc`;
* **offline**, from the meridional velocity at V points (:func:`moc_offline`),
  as in NEMO ``diaptr`` and the NEMO cookbook depth-space recipe: along each
  grid row j the transport ``v e1v e3v`` is summed over the basin, then
  accumulated from the surface downward,

      ψ(z_w[k], j) = Σ_{k' < k} Σ_i v e1v e3v   (top of cell k)

  which equals NEMO's ``-Σ_{k' >= k}`` (from the bottom) when the net
  transport across the row is zero. Positive ψ = clockwise cell (northward
  above, southward below), the usual sign of the AMOC. The latitude of a row
  is the mean latitude of its basin V points (rows follow latitude circles
  south of ~20°N on ORCA grids, and stay close to them in the North Atlantic).

From ψ: :func:`moc_at` (profile at one latitude), :func:`amoc_strength`
(maximum over depth and its depth, e.g. at 26.5°N, the RAPID array), and the
plots :func:`plot_moc` (latitude-depth section), :func:`plot_moc_profile`,
:func:`plot_amoc_timeseries`. :func:`open_rapid` reads the RAPID 26°N
transports (``moc_transports.nc``, https://rapid.ac.uk, download needs a
registration: put the file in ``<data>/obs/rapid``).

Like METRIC (Danabasoglu et al. 2021), compare the model with RAPID at the
array latitude and over the same years; the "model truth" from the velocities
(this module) is the reference against which RAPID-style geostrophic
estimates are judged.
"""
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["atlantic_mask", "moc_offline", "open_moc", "moc_at", "amoc_strength", "open_rapid",
           "plot_moc", "plot_moc_profile", "plot_amoc_timeseries", "RAPID_LAT", "MOC_VARIABLES"]

#: Latitude of the RAPID-MOCHA array.
RAPID_LAT = 26.5
#: NEMO diaptr stream functions (Sv).
MOC_VARIABLES = {"zomsfatl": "Atlantic", "zomsfglo": "global", "zomsfpac": "Pacific", "zomsfind": "Indian",
                 "zomsfipc": "Indo-Pacific", "zomsfatl_eiv": "Atlantic (eddy-induced)"}
_V_NAMES = ("vomecrty", "vo", "voce", "vocetr_eff")
_SV = 1e6


# --------------------------------------------------------------- basin mask
def _wrap(lon):
    return (np.asarray(lon, float) + 180) % 360 - 180


def atlantic_mask(grid, south=-34.0, mediterranean=False, arctic=True, seed=(-40.0, 25.0)):
    """Atlantic basin on the T points of ``grid`` (bool DataArray (y, x)),
    found by flooding the ocean from ``seed`` (lon, lat) with barriers:
    south of ``south`` (the AMOC southern limit, 34°S as SAMBA), the Bering
    Strait (no passage to the Pacific north of 55°N), and, unless
    ``mediterranean``, the Mediterranean and Black Seas (east of 5.6°W,
    30–48°N, west of 45°E). ``arctic=False`` stops at 66°N (Atlantic only).

    Works on any grid without a sub-basin file; with one, use
    ``grid.load_basins("subbasins.nc")`` and ``basin=grid.basins["atlmsk"]``."""
    from scipy import ndimage
    lon, lat = _wrap(grid.lon.values), grid.lat.values
    ocean = grid.mask2d.values.astype(bool) & (lat >= south)
    pac = (lat > 55) & ((lon > 140) | (lon < -140))
    ocean &= ~pac
    if not mediterranean:
        ocean &= ~((lon > -5.6) & (lon < 45) & (lat > 30) & (lat < 48))
    if not arctic:
        ocean &= lat <= 66
    # periodic in x: label a copy padded on both sides
    pad = np.concatenate([ocean[:, -1:], ocean, ocean[:, :1]], axis=1)
    lab, _ = ndimage.label(pad, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    lab = lab[:, 1:-1]
    # merge labels touching across the periodic edge
    for a, b in zip(lab[:, 0], lab[:, -1]):
        if a and b and a != b:
            lab[lab == b] = a
    d = (_wrap(lon - seed[0])) ** 2 + (lat - seed[1]) ** 2
    d[~ocean] = np.inf
    j, i = np.unravel_index(np.argmin(d), d.shape)
    if not np.isfinite(d[j, i]):
        raise ValueError("no ocean point near the seed: give seed=(lon, lat) in the Atlantic")
    m = lab == lab[j, i]
    return xr.DataArray(m, dims=("y", "x"), coords={"lon": grid.lon, "lat": grid.lat}, name="atlantic").assign_attrs(
        long_name="Atlantic basin (flood fill)", south=south, mediterranean=int(mediterranean), arctic=int(arctic))


def _vpoint_basin(basin):
    """A V point is in the basin when both T points around it are."""
    b = np.asarray(basin, bool)
    north = np.concatenate([b[1:], np.zeros_like(b[:1])], axis=0)
    return b & north


def _e3v(grid):
    """Thickness of V cells: min of the two T cells (partial steps), as NEMO."""
    e3 = grid.e3t.values
    north = np.concatenate([e3[:, 1:], e3[:, -1:]], axis=1)
    return xr.DataArray(np.minimum(e3, north), dims=("depth", "y", "x"))


# ----------------------------------------------------------------- offline
def moc_offline(v, grid, basin="atlantic", e3v=None, extra=None, name=None):
    """Overturning stream function (Sv) from the meridional velocity.

    ``v``: DataArray at V points (``open_nemo(gridV, grid=grid)``, dims
    (time, depth, y, x), m/s), or the gridV Dataset (``vomecrty``/``vo``/
    ``voce`` is taken). ``basin``: ``"atlantic"`` (:func:`atlantic_mask`),
    ``"global"``, or a bool mask (y, x) at T points (e.g. ``atlmsk`` of a
    sub-basin file). ``e3v``: V-cell thicknesses (time-varying with vvl:
    the ``e3v`` output of grid_V); default the static min of the adjacent T
    cells. ``extra``: an eddy-induced velocity to add (e.g. ``voce_eiv``).

    Returns DataArray ``moc`` (time, depth, y) at the W levels (top of each
    cell, ψ = 0 at the surface), with the row latitude ``lat`` (y); lazy if
    ``v`` is. See the module docstring for the convention."""
    if isinstance(v, xr.Dataset):
        if e3v is None and "e3v" in v:
            e3v = v["e3v"]
        vn = next((n for n in _V_NAMES if n in v), None)
        if vn is None:
            raise KeyError(f"no meridional velocity in the dataset (looked for {_V_NAMES})")
        v = v[vn]
    if extra is not None:
        v = v + extra
    if isinstance(basin, str):
        label = basin.capitalize()
        if basin.lower().startswith("atl"):
            bT = atlantic_mask(grid).values
        elif basin.lower().startswith("glo"):
            bT = grid.mask2d.values.astype(bool)
        else:
            if basin not in getattr(grid, "basins", {}):
                raise KeyError(f"unknown basin {basin!r}: 'atlantic', 'global', or load_basins() names")
            bT = np.asarray(grid.basins[basin], bool)
    else:
        label = getattr(basin, "name", None) or "basin"
        bT = np.asarray(getattr(basin, "values", basin), bool)
    bV = _vpoint_basin(bT)
    vm = grid.vmask.values.astype(bool) & bV[None]
    e1v = grid.ds["e1v"].values
    e3 = _e3v(grid) if e3v is None else e3v
    w = xr.DataArray(np.where(vm, 1.0, 0.0) * e1v[None], dims=("depth", "y", "x"))
    vv = v.drop_vars([c for c in v.coords if c not in v.dims], errors="ignore")
    trans = (vv.fillna(0) * e3 * w).sum("x")                       # m3/s per level and row
    psi = (trans.cumsum("depth") - trans) / _SV                     # exclusive cumsum: top of each cell
    zw = grid.ds["depth_w"]
    zw = zw.max(("y", "x")) if zw.ndim == 3 else zw
    psi = psi.assign_coords(depth=("depth", np.asarray(zw.values, float), {"units": "m", "positive": "down"}))
    latv = grid.ds["lat_v"].where(bV & grid.vmask.isel(depth=0).values.astype(bool)).mean("x")
    rows = np.isfinite(latv.values)
    psi = psi.assign_coords(lat=("y", latv.values)).isel(y=np.flatnonzero(rows))
    # cells below the deepest wet level of a row: keep the bottom value (NEMO keeps 0 there)
    return psi.rename(name or "moc").assign_attrs(
        long_name=f"meridional overturning stream function ({label}), from velocities", units="Sv",
        source="offline", basin=label)


# ------------------------------------------------------------------ online
def open_moc(path, var="zomsfatl", grid=None, **kwargs):
    """NEMO ``diaptr`` stream function (``zomsfatl`` Atlantic by default,
    ``zomsfglo``, ``zomsfpac``...): DataArray (time, depth, y) in Sv with
    the row latitude ``lat``. ``path``: file, pattern or list (diaptr output,
    e.g. ``*_diaptr.nc``). ``grid``: removes the halo rows when the file has
    the full j range. Rows that are zero at every depth and time (outside
    the basin) are dropped."""
    from .io import open_nemo
    ds = open_nemo(path, **kwargs) if not isinstance(path, xr.Dataset) else path
    if var not in ds:
        cand = [v for v in ds.data_vars if v.startswith(("zomsf", "msft"))]
        raise KeyError(f"{var!r} not in the file; stream functions found: {cand}")
    da = ds[var]
    ren = {d: "depth" for d in da.dims if d.startswith("depth") or d in ("deptht", "depthw", "lev", "z")}
    ren.update({d: "time" for d in da.dims if d in ("time_counter", "t")})
    da = da.rename(ren)
    if "x" in da.dims and da.sizes["x"] == 1:
        da = da.isel(x=0, drop=True)
    lat = None
    for n in ("lat", "nav_lat", "gphiv", "latitude"):
        if n in da.coords or n in ds:
            c = (da.coords[n] if n in da.coords else ds[n])
            c = c.isel(x=0) if "x" in c.dims else c
            c = c.isel(time=0) if "time" in c.dims else c
            lat = np.asarray(c.values, float).reshape(-1)
            break
    da = da.drop_vars([c for c in da.coords if c not in da.dims and c != "time"], errors="ignore")
    if grid is not None and "y" in da.dims and da.sizes["y"] == getattr(grid, "ny_full", -1):
        da = da.isel(y=grid.yslice)
        lat = lat[grid.yslice] if lat is not None else None
    if lat is None and grid is not None:
        lat = grid.ds["lat_v"].max("x").values
    if lat is None:
        raise ValueError("no latitude in the file: give grid=")
    lat = np.where(lat == 0, np.nan, lat) if np.nanmax(np.abs(lat)) > 0 else lat
    da = da.assign_coords(lat=("y", lat))
    keep = (da.fillna(0) != 0).any([d for d in da.dims if d != "y"]).values & np.isfinite(lat)
    da = da.isel(y=np.flatnonzero(keep))
    if np.nanmax(np.abs(da.values)) > 1e4:                            # written in m3/s
        da = da / _SV
    return da.rename(var).assign_attrs(long_name=f"meridional overturning stream function "
                                                 f"({MOC_VARIABLES.get(var, var)}), NEMO diaptr",
                                       units="Sv", source="online", basin=MOC_VARIABLES.get(var, var))


# --------------------------------------------------------------- reductions
def _row(psi, lat):
    la = psi["lat"].values
    if not np.isfinite(la).any():
        raise ValueError("no latitude on the stream function")
    j = int(np.nanargmin(np.abs(np.where(np.isfinite(la), la, np.inf) - lat)))
    return j, float(la[j])


def moc_at(psi, lat=RAPID_LAT):
    """Stream function profile (time, depth) on the row nearest ``lat``
    (``attrs["row_lat"]`` gives the row latitude)."""
    j, la = _row(psi, lat)
    return psi.isel(y=j).assign_attrs(psi.attrs, row_lat=la, requested_lat=lat)


def amoc_strength(psi, lat=RAPID_LAT, zmin=None, zmax=None):
    """AMOC strength at ``lat``: maximum of ψ over depth (between ``zmin``
    and ``zmax`` m if given) for every time step. Returns a Dataset with
    ``max`` (Sv) and ``depth_of_max`` (m)."""
    prof = moc_at(psi, lat)
    z = prof["depth"]
    sel = prof.where((z >= (zmin if zmin is not None else -1)) & (z <= (zmax if zmax is not None else 1e9)))
    sel = sel.compute() if hasattr(sel.data, "dask") else sel
    mx = sel.max("depth")
    zm = sel.fillna(-np.inf).idxmax("depth")
    return xr.Dataset({"max": mx.assign_attrs(units="Sv", long_name=f"AMOC maximum at {prof.attrs['row_lat']:.1f}°N"),
                       "depth_of_max": zm.assign_attrs(units="m")},
                      attrs={"row_lat": prof.attrs["row_lat"], "source": psi.attrs.get("source", "")})


# ------------------------------------------------------------------- RAPID
#: variables of the RAPID files, in order of preference, for each output name
RAPID_VARIABLES = {
    "moc": ("amoc_depth_1m", "moc_mar_hc10", "moc", "MOC"),
    "gulf_stream": ("t_gs10", "gulf_stream_1m", "florida_current_1m"),
    "ekman": ("t_ek10", "ekman_1m"),
    "upper_mid_ocean": ("t_umo10", "umo_1m"),
}


def _rapid_file(path):
    """The RAPID file: ``path`` (file or folder) or, by default, the
    repository file ``RAPID_transports_v2024-2.nc`` (``<data>/obs/pypisces_data/amoc``),
    else a ``moc_transports*.nc`` in ``<data>/obs/rapid``."""
    from .paths import obs_dir
    if path is None:
        from .datarepo import RAPID_FILE, repo_path
        cands = [os.path.join(obs_dir(create=False), repo_path(RAPID_FILE)), obs_dir("rapid", create=False)]
    else:
        cands = [os.fspath(path)]
    for c in cands:
        if os.path.isfile(c):
            return c
        if os.path.isdir(c):
            files = sorted(f for f in os.listdir(c) if f.endswith(".nc")
                           and ("rapid" in f.lower() or "moc" in f.lower()))
            files.sort(key=lambda f: (not f.lower().startswith("rapid_transports"), f))   # repository file first
            if files:
                return os.path.join(c, files[0])
    from .datarepo import REPO_FOLDER_URL
    raise FileNotFoundError(f"no RAPID file in {cands}: run pp.download_observations(pypisces_data=['amoc']) or "
                            f"put RAPID_transports_v2024-2.nc from {REPO_FOLDER_URL} in <data>/obs/pypisces_data/amoc")


def open_rapid(path=None, monthly=True, variable=None):
    """RAPID-MOCHA 26.5°N transports, Sv: Dataset with ``moc`` and, when
    the file has them, ``gulf_stream`` (Florida Current), ``ekman`` and
    ``upper_mid_ocean``, on a monthly time axis (15th of each month).

    Default file: ``RAPID_transports_v2024-2.nc`` of the pypisces data
    repository (``<data>/obs/pypisces_data/amoc``, fetched by
    ``pp.download_observations``), whose monthly overturning in depth space
    ``amoc_depth_1m`` is ``moc``; else ``moc_transports.nc`` from
    rapid.ac.uk in ``<data>/obs/rapid`` (12-hourly ``moc_mar_hc10``,
    averaged by month with ``monthly=True``). ``path``: a file or folder.
    ``variable``: the variable to use as ``moc`` (default: the first of
    :data:`RAPID_VARIABLES` ``["moc"]`` present)."""
    path = _rapid_file(path)
    ds = xr.open_dataset(path)
    names = dict(RAPID_VARIABLES)
    if variable is not None:
        names["moc"] = (variable,)
    out, used = {}, {}
    for k, cands in names.items():
        n = next((c for c in cands if c in ds.data_vars), None)
        if n is not None:
            out[k], used[k] = ds[n].astype(float), n
    if "moc" not in out:
        raise KeyError(f"no overturning variable ({', '.join(names['moc'])}) in {path}; variables: "
                       f"{list(ds.data_vars)}")
    tdim = next((d for d in out["moc"].dims if "time" in d.lower()), out["moc"].dims[0])
    out = {k: v for k, v in out.items() if v.dims == out["moc"].dims}      # same time axis as the AMOC only
    extra = [d for d in out["moc"].dims if d != tdim]
    if extra:
        raise ValueError(f"{used['moc']} has dims {out['moc'].dims}: expected a time series")
    res = xr.Dataset(out)
    if tdim != "time":
        res = res.rename({tdim: "time"})
    res = res.drop_vars([c for c in res.coords if c != "time"])
    t = pd.DatetimeIndex(res.time.values)
    step = np.median(np.diff(t.values).astype("timedelta64[h]").astype(float)) if t.size > 1 else 720.0
    if monthly and step < 24 * 25:                 # sub-monthly (12-hourly moc_transports.nc): monthly means
        res = res.resample(time="1MS").mean()
        res = res.assign_coords(time=res.time + pd.Timedelta(days=14))
    elif monthly:                                  # already monthly: stamp on the 15th, like the model
        res = res.assign_coords(time=t.to_period("M").to_timestamp() + pd.Timedelta(days=14))
    res["moc"].attrs.update(units="Sv", long_name="AMOC at 26.5°N (RAPID)", rapid_variable=used["moc"])
    t = pd.DatetimeIndex(res.time.values)
    print(f"RAPID: {os.path.basename(path)}, {used['moc']} -> moc, {t.min():%Y-%m} – {t.max():%Y-%m} "
          f"({t.size} months), mean {float(res['moc'].mean()):.1f} Sv")
    return res.assign_attrs(source_file=path, rapid_variable=used["moc"],
                            time_coverage=f"{t.min():%Y-%m} – {t.max():%Y-%m}",
                            citation="RAPID-MOCHA-WBTS 26.5°N array (Moat et al.), https://rapid.ac.uk")


# ------------------------------------------------------------------- plots
def plot_moc(psi, ax=None, lat_range=(-34, 70), depth_max=None, levels=None, title=None, mark_lat=RAPID_LAT,
             cmap="RdBu_r"):
    """Latitude-depth section of the (time-mean) stream function, filled
    contours every 2 Sv with labelled lines, and the RAPID latitude
    (``mark_lat``) dashed. Returns ``(fig, ax)``."""
    from .plotting import get_fig_ax
    fig, ax = get_fig_ax(ax, figsize=(9, 4.5))
    p = psi.mean("time") if "time" in psi.dims else psi
    p = p.compute() if hasattr(p.data, "dask") else p
    p = p.sortby("lat")
    p = p.isel(y=np.flatnonzero((p.lat.values >= lat_range[0]) & (p.lat.values <= lat_range[1])))
    if levels is None:
        vmax = float(np.nanmax(np.abs(p.values))) if p.size else 1
        step = 2 if vmax > 6 else 0.5
        top = step * np.ceil(vmax / step)
        levels = np.arange(-top, top + step / 2, step)
    lat2, z2 = np.meshgrid(p.lat.values, p.depth.values)
    cf = ax.contourf(lat2, z2, p.values, levels=levels, cmap=cmap, extend="both")
    ax.grid(False)
    cs = ax.contour(lat2, z2, p.values, levels=levels[::2], colors="k", linewidths=0.8)
    ax.clabel(cs, fmt="%g", fontsize="x-small")
    if mark_lat is not None:
        ax.axvline(mark_lat, color="k", ls="--", lw=1.5)
    ax.set_ylim(depth_max or float(p.depth.max()), 0)
    ax.set_xlabel("latitude [°N]")
    ax.set_ylabel("depth [m]")
    fig.colorbar(cf, ax=ax, label="Sv")
    ax.set_title(title or psi.attrs.get("long_name", "overturning stream function"), fontsize="medium")
    return fig, ax


def plot_moc_profile(psis, lat=RAPID_LAT, ax=None, depth_max=None, title=None):
    """Stream function profiles at ``lat`` (time mean, shaded ± one standard
    deviation of the monthly values) for one or several stream functions
    (``{"online": psi_on, "offline": psi_off}``). Returns ``(fig, ax)``."""
    from .plotting import get_fig_ax
    fig, ax = get_fig_ax(ax, figsize=(4.5, 6))
    if not isinstance(psis, dict):
        psis = {psis.attrs.get("source", "model"): psis}
    for k, psi in psis.items():
        prof = moc_at(psi, lat)
        prof = prof.compute() if hasattr(prof.data, "dask") else prof
        m = prof.mean("time") if "time" in prof.dims else prof
        line, = ax.plot(m, m.depth, label=f"{k} ({prof.attrs['row_lat']:.1f}°N)")
        if "time" in prof.dims and prof.sizes["time"] > 1:
            s = prof.std("time")
            ax.fill_betweenx(m.depth, m - s, m + s, color=line.get_color(), alpha=0.2, lw=0)
    ax.axvline(0, color="0.5", lw=1.2)
    ax.set_ylim(depth_max or float(m.depth.max()), 0)
    ax.set_xlabel("ψ [Sv]")
    ax.set_ylabel("depth [m]")
    ax.legend(fontsize="small")
    ax.set_title(title or f"Overturning at {lat}°N", fontsize="medium")
    return fig, ax


def plot_amoc_timeseries(series, obs=None, ax=None, annual=True, title=None, label="AMOC"):
    """Time series of the AMOC maximum (Sv): ``series`` a DataArray or a
    dict of them (e.g. ``amoc_strength(psi)["max"]`` for online and offline),
    monthly (thin) and annual means (thick); ``obs``: RAPID monthly
    ``moc`` (:func:`open_rapid`), drawn in black over the common period,
    which is printed (:func:`pypisces.check_overlap`). Returns ``(fig, ax)``."""
    from .periods import check_overlap
    from .plotting import get_fig_ax
    fig, ax = get_fig_ax(ax, figsize=(10, 4))
    if not isinstance(series, dict):
        series = {series.attrs.get("source", "model"): series}
    for k, s in series.items():
        s = s.compute() if hasattr(s.data, "dask") else s
        line, = ax.plot(s.time, s, lw=1.2, alpha=0.6, label=f"{k} (monthly)")
        if annual and s.sizes.get("time", 0) >= 12:
            a = s.resample(time="YS").mean()
            ax.plot(a.time + pd.Timedelta(days=182), a, "-o", ms=5, lw=2.6, color=line.get_color(),
                    label=f"{k} (annual)")
        if obs is not None:
            check_overlap(s, obs, label=f"{label} {k} vs RAPID")
    if obs is not None:
        ax.plot(obs.time, obs, color="k", lw=1.2, label="RAPID 26.5°N (monthly)")
    ax.set_ylabel(f"{label} [Sv]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize="small", ncol=2)
    ax.set_title(title or f"{label} maximum at {RAPID_LAT}°N", fontsize="medium")
    return fig, ax
