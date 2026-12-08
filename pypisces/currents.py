"""
Ocean currents on the NEMO C-grid (U/V points) and comparison with
altimetry-derived currents.

NEMO stores velocities on the Arakawa C-grid, along the *grid* axes:
``u`` at U points (east face of T cell ``i``) along the local i direction,
``v`` at V points (north face of T cell ``j``) along the local j direction.
On the curvilinear ORCA grid these axes are rotated with respect to
east/north (strongly north of ~20°N, near the tripolar fold). Before any
comparison with observations the velocities must be

1. brought to the T points (:func:`uv_to_t`, mask-aware average of the two
   neighbouring faces), and
2. rotated to geographic east/north components (:func:`rotate_to_geo`,
   using the local grid directions computed from the mesh).

:func:`geo_currents` does both. Altimetry gives *geostrophic* surface
currents (e.g. CMEMS/DUACS L4 ``ugos``/``vgos``, anomalies ``ugosa``/``vgosa``),
so the most consistent comparison uses the model geostrophic currents
computed from the model sea-surface height (:func:`geostrophic_from_ssh`);
the model total surface velocity also contains Ekman and other ageostrophic
parts. Both are provided.

Diagnostics: speed, direction, mean and eddy kinetic energy
(:func:`kinetic_energy`), vector statistics (:func:`vector_stats`: complex
correlation and veering angle, RMS vector difference, speed bias...),
regridding of vector fields (:func:`regrid_vectors`), and maps with arrows
(:func:`plot_currents`). Component-wise statistics, Taylor diagrams and the
multi-model benchmark work on the regridded ``u``, ``v``, ``speed``, ``EKE``.
"""
from __future__ import annotations

import glob as _glob

import numpy as np
import xarray as xr

G = 9.80665          # m s-2
OMEGA = 7.2921e-5    # s-1


# ------------------------------------------------------------- C-grid to T
def _shift(da, dim, k, periodic):
    """Value at index i-k along ``dim`` (k=1: previous point)."""
    if periodic:
        return da.roll({dim: k}, roll_coords=False)
    return da.shift({dim: k})


def uv_to_t(u, v, grid, periodic=True):
    """Velocities from U/V points to T points (still along the grid axes).

    ``u_T(i) = mean of the wet faces u(i-1), u(i)`` and likewise for ``v``
    with ``j-1, j``; land faces are ignored (a T cell with only one wet
    face takes its value). Inputs are U/V DataArrays aligned on the grid
    (``open_nemo(..., grid=grid)`` on the grid_U / grid_V files).
    """
    def _avg(a, mask, dim, per):
        a = a.drop_vars(["lon", "lat"], errors="ignore")
        if "depth" not in a.dims:
            mask = mask.isel(depth=0, drop=True)
        elif a.sizes["depth"] != mask.sizes["depth"]:
            mask = mask.sel(depth=a["depth"])
        a = a.where(mask)
        prev = _shift(a, dim, 1, per)
        out = xr.concat([a, prev], dim="_f").mean("_f", skipna=True)
        return out

    ut = _avg(u, grid.umask, "x", periodic)
    vt = _avg(v, grid.vmask, "y", False)
    ut, vt = grid.wet(ut, "T"), grid.wet(vt, "T")
    ut = ut.assign_coords(lon=grid.lon, lat=grid.lat).assign_attrs(u.attrs, grid_point="T")
    vt = vt.assign_coords(lon=grid.lon, lat=grid.lat).assign_attrs(v.attrs, grid_point="T")
    return ut, vt


def rotate_to_geo(ui, vj, grid):
    """Grid-relative components at T points -> (eastward, northward)."""
    ie, iN = grid.ds["i_east"], grid.ds["i_north"]
    je, jN = grid.ds["j_east"], grid.ds["j_north"]
    ue = ui * ie + vj * je
    vn = ui * iN + vj * jN
    return (ue.assign_attrs(ui.attrs, long_name="Eastward velocity", standard_name="eastward_sea_water_velocity"),
            vn.assign_attrs(vj.attrs, long_name="Northward velocity", standard_name="northward_sea_water_velocity"))


def rotate_to_grid(ue, vn, grid):
    """Inverse of :func:`rotate_to_geo` (east/north -> grid i/j at T points),
    for orthogonal grids (ORCA)."""
    ie, iN = grid.ds["i_east"], grid.ds["i_north"]
    je, jN = grid.ds["j_east"], grid.ds["j_north"]
    det = ie * jN - je * iN
    return (ue * jN - vn * je) / det, (vn * ie - ue * iN) / det


def _finish(ue, vn, units="m/s"):
    for a in (ue, vn):
        a.attrs.setdefault("units", units)
    speed = np.hypot(ue, vn).assign_attrs(long_name="Current speed", units=ue.attrs.get("units", units))
    direction = (np.rad2deg(np.arctan2(ue, vn)) % 360).assign_attrs(
        long_name="Current direction (towards, clockwise from north)", units="degree")
    return xr.Dataset({"u": ue, "v": vn, "speed": speed, "direction": direction})


def geo_currents(u, v, grid, periodic=True):
    """Model velocities on U/V points -> Dataset of eastward ``u``,
    northward ``v``, ``speed`` and ``direction`` at T points."""
    ui, vj = uv_to_t(u, v, grid, periodic)
    ue, vn = rotate_to_geo(ui, vj, grid)
    return _finish(ue.rename("u"), vn.rename("v"))


# ----------------------------------------------------- geostrophic currents
def _gradient_en(eta, grid, periodic=True):
    """(d eta / d east, d eta / d north) at T points (centred differences
    on the curvilinear grid, one-sided next to land)."""
    from .grid import EARTH_RADIUS_KM, lonlat_to_xyz
    lon, lat = grid.lon.values, grid.lat.values
    p = lonlat_to_xyz(lon, lat) * EARTH_RADIUS_KM * 1e3

    def dist(a, b):
        return np.linalg.norm(a - b, axis=-1)

    nb = {}
    if periodic:
        nb["ip"], nb["im"] = np.roll(p, -1, 1), np.roll(p, 1, 1)
    else:
        nb["ip"] = np.concatenate([p[:, 1:], p[:, -1:]], 1)
        nb["im"] = np.concatenate([p[:, :1], p[:, :-1]], 1)
    nb["jp"] = np.concatenate([p[1:], p[-1:]], 0)
    nb["jm"] = np.concatenate([p[:1], p[:-1]], 0)
    dip, dim_, djp, djm = (xr.DataArray(dist(nb[k], p), dims=("y", "x")) for k in ("ip", "im", "jp", "jm"))
    e = eta.drop_vars(["lon", "lat"], errors="ignore")
    if periodic:
        e_ip, e_im = e.roll(x=-1, roll_coords=False), e.roll(x=1, roll_coords=False)
    else:
        e_ip, e_im = e.shift(x=-1), e.shift(x=1)
    e_jp, e_jm = e.shift(y=-1), e.shift(y=1)

    def deriv(fp, fm, dp, dm):
        c = (fp - fm) / (dp + dm)
        fwd = (fp - e) / dp
        bwd = (e - fm) / dm
        return xr.where(fp.notnull() & fm.notnull(), c, xr.where(fp.notnull(), fwd, bwd))

    d_i = deriv(e_ip, e_im, dip, dim_)            # along the grid i direction
    d_j = deriv(e_jp, e_jm, djp, djm)
    ie, iN = grid.ds["i_east"], grid.ds["i_north"]
    je, jN = grid.ds["j_east"], grid.ds["j_north"]
    det = ie * jN - je * iN                       # solve grad . e_i = d_i, grad . e_j = d_j
    gx = (d_i * jN - d_j * iN) / det
    gy = (d_j * ie - d_i * je) / det
    return gx, gy


def geostrophic_from_ssh(ssh, grid, lat_min=5.0, periodic=True):
    """Surface geostrophic currents from the model sea-surface height
    (``zos`` / ``sossheig`` / ``ssh``, m), at T points, east/north:

        u_g = -(g / f) d(eta)/dy,   v_g = (g / f) d(eta)/dx

    computed on the native curvilinear grid. Within ``lat_min`` degrees of
    the equator (f -> 0) the values are masked, as altimetry products use
    a different (beta-plane) formulation there.
    """
    eta = grid.wet(ssh, "T") if "y" in ssh.dims else ssh
    gx, gy = _gradient_en(eta, grid, periodic)
    f = grid.f.drop_vars(["lon", "lat"], errors="ignore")
    ug = (-G / f * gy).where(np.abs(grid.lat) >= lat_min)
    vg = (G / f * gx).where(np.abs(grid.lat) >= lat_min)
    ug = ug.assign_coords(lon=grid.lon, lat=grid.lat).assign_attrs(
        long_name="Eastward geostrophic velocity", units="m/s", grid_point="T")
    vg = vg.assign_coords(lon=grid.lon, lat=grid.lat).assign_attrs(
        long_name="Northward geostrophic velocity", units="m/s", grid_point="T")
    return _finish(ug.rename("u"), vg.rename("v"))


def geostrophic_from_adt(adt, lat_min=5.0):
    """Geostrophic currents from absolute dynamic topography on a regular
    lon/lat grid (e.g. to recompute ``ugos``/``vgos`` consistently)."""
    from .grid import EARTH_RADIUS_KM
    R = EARTH_RADIUS_KM * 1e3
    lat = np.deg2rad(adt["lat"])
    lon = np.deg2rad(adt["lon"])
    deta_dlon = adt.differentiate("lon") / np.deg2rad(1.0)
    deta_dlat = adt.differentiate("lat") / np.deg2rad(1.0)
    f = 2 * OMEGA * np.sin(lat)
    ug = (-G / (f * R) * deta_dlat).where(np.abs(adt["lat"]) >= lat_min)
    vg = (G / (f * R * np.cos(lat)) * deta_dlon).where(np.abs(adt["lat"]) >= lat_min)
    del lon
    return _finish(ug.rename("u").assign_attrs(units="m/s"), vg.rename("v").assign_attrs(units="m/s"))


# ---------------------------------------------------------------- altimetry
_ALT_RENAME = {"latitude": "lat", "longitude": "lon", "LATITUDE": "lat", "LONGITUDE": "lon"}


def open_altimetry(paths, u="ugos", v="vgos", extra=("adt", "sla", "ugosa", "vgosa"), lon0=-180.0,
                   monthly=False, chunks=None):
    """Open gridded altimetry currents (CMEMS/DUACS SEALEVEL_GLO_PHY_L4:
    ``ugos``/``vgos`` absolute geostrophic velocity, ``ugosa``/``vgosa``
    anomalies, ``adt``, ``sla``; or any product with other names, e.g.
    OSCAR ``u``/``v``, GlobCurrent ``uo``/``vo``).

    Returns a Dataset with ``u``, ``v``, ``speed``, ``direction`` (east/north)
    plus the ``extra`` variables found, dims ``(time, lat, lon)``, longitudes
    in [lon0, lon0+360). ``monthly=True`` averages daily maps to monthly
    means (to match monthly model output).
    """
    import os
    if isinstance(paths, os.PathLike):
        paths = os.fspath(paths)
    files = sorted(_glob.glob(paths)) if isinstance(paths, str) else list(paths)
    files = files or [paths]
    ds = xr.open_mfdataset(files, chunks=chunks or {}) if len(files) > 1 or chunks else xr.open_dataset(files[0])
    ds = ds.rename({k: w for k, w in _ALT_RENAME.items() if k in ds.dims or k in ds.coords})
    for d in [d for d in ds.dims if d not in ("time", "lat", "lon")]:
        if ds.sizes[d] == 1:
            ds = ds.isel({d: 0}, drop=True)
    from .grid import wrap_lon
    ds = ds.assign_coords(lon=wrap_lon(ds["lon"], lon0)).sortby("lon").sortby("lat")
    if monthly and "time" in ds.dims:
        ds = ds.resample(time="1MS").mean()
        ds = ds.assign_coords(time=ds["time"] + np.timedelta64(14, "D"))
    out = _finish(ds[u].rename("u").assign_attrs(ds[u].attrs), ds[v].rename("v").assign_attrs(ds[v].attrs))
    for k in extra:
        if k in ds:
            out[k] = ds[k]
    return out


# --------------------------------------------------------- regridding
def regrid_vectors(cur, grid, target=None, regridder=None, **kwargs):
    """Regrid an east/north current Dataset (from :func:`geo_currents` or
    :func:`geostrophic_from_ssh`) from the ORCA grid to a regular grid
    (``target``'s lon/lat, e.g. the altimetry grid). East/north components
    are regridded separately (valid away from the poles); speed and
    direction are recomputed afterwards."""
    from .regrid import RegularRegridder
    rg = regridder or RegularRegridder(grid, lon=target["lon"].values, lat=target["lat"].values, **kwargs)
    u, v = rg(cur["u"]), rg(cur["v"])
    out = _finish(u, v)
    if target is not None and "u" in target:
        m = target["u"].notnull()
        for d in [d for d in m.dims if d not in out["u"].dims]:
            m = m.any(d)
        out = out.where(m)
    return out


# ------------------------------------------------------------- diagnostics
def kinetic_energy(cur, dim="time"):
    """Mean and eddy kinetic energy (m2/s2) from a time series of currents:
    ``MKE = 0.5 (mean(u)^2 + mean(v)^2)``,
    ``EKE = 0.5 (var(u) + var(v))`` (deviations from the time mean).

    Note: EKE from monthly-mean model output misses the sub-monthly
    variability present in daily altimetry maps; compare like with like
    (``open_altimetry(..., monthly=True)``)."""
    um, vm = cur["u"].mean(dim), cur["v"].mean(dim)
    mke = (0.5 * (um ** 2 + vm ** 2)).assign_attrs(long_name="Mean kinetic energy", units="m2/s2")
    eke = (0.5 * (cur["u"].var(dim) + cur["v"].var(dim))).assign_attrs(long_name="Eddy kinetic energy", units="m2/s2")
    return xr.Dataset({"MKE": mke, "EKE": eke, "EKE_over_MKE": (eke / mke).assign_attrs(units="1")})


def vector_stats(model, obs, dims=None, weights="area"):
    """Statistics of model vs observed vector fields (east/north Datasets
    with ``u`` and ``v`` on the same grid).

    Returns a Dataset with:

    * ``vcorr``: magnitude of the complex (vector) correlation of
      w = u + i v (Kundu 1976), 1 = perfect, rotation-invariant;
    * ``veering``: its phase, the mean angle (degrees, counter-clockwise)
      from the observed to the modelled vectors;
    * ``rmsvd``: RMS vector difference sqrt(mean(|w_m - w_o|^2)) (m/s);
    * ``speed_bias`` (m/s), ``speed_ratio`` (mean speed model / obs);
    * ``corr_u``, ``corr_v``: component correlations;
    * ``ke_ratio``: total kinetic energy model / obs.

    The complex correlation is computed on deviations from the mean over
    ``dims`` (default: all dims), area-weighted (cos(lat) on regular grids).
    """
    model, obs = xr.align(model, obs, join="inner")
    dims = list(obs["u"].dims) if dims is None else list(dims)
    valid = model["u"].notnull() & model["v"].notnull() & obs["u"].notnull() & obs["v"].notnull()
    if weights == "area":
        w = np.cos(np.deg2rad(obs["lat"])) if "lat" in obs["u"].dims else xr.ones_like(obs["u"])
    elif weights is None:
        w = xr.ones_like(obs["u"])
    else:
        w = weights
    w = (w * xr.ones_like(obs["u"])).where(valid, 0.0)
    sw = w.sum(dims)

    def wmean(a):
        return (a.where(valid, 0.0) * w).sum(dims) / sw

    wm = model["u"] + 1j * model["v"]
    wo = obs["u"] + 1j * obs["v"]
    am, ao = wm - wmean(wm), wo - wmean(wo)
    cov = wmean(np.conj(ao) * am)
    vm, vo = wmean(np.abs(am) ** 2), wmean(np.abs(ao) ** 2)
    rho = cov / np.sqrt(vm * vo)

    def corr(a, b):
        a, b = a - wmean(a), b - wmean(b)
        return wmean(a * b) / np.sqrt(wmean(a * a) * wmean(b * b))

    sm, so = np.hypot(model["u"], model["v"]), np.hypot(obs["u"], obs["v"])
    out = xr.Dataset({
        "vcorr": np.abs(rho).assign_attrs(long_name="vector correlation (Kundu 1976)"),
        "veering": xr.apply_ufunc(np.angle, rho, kwargs={"deg": True}, dask="allowed").assign_attrs(units="degree"),
        "rmsvd": np.sqrt(wmean(np.abs(wm - wo) ** 2)).assign_attrs(units="m/s"),
        "speed_bias": (wmean(sm) - wmean(so)).assign_attrs(units="m/s"),
        "speed_ratio": wmean(sm) / wmean(so),
        "corr_u": corr(model["u"], obs["u"]),
        "corr_v": corr(model["v"], obs["v"]),
        "ke_ratio": wmean(np.abs(wm) ** 2) / wmean(np.abs(wo) ** 2),
        "n": valid.sum(dims),
    })
    return out.drop_vars([c for c in out.coords if c not in out.dims])


# ------------------------------------------------------------------ plots
def plot_currents(cur, ax=None, fig=None, background="speed", step=None, n_arrows=45, scale=None,
                  color="k", cmap="viridis", vmin=0, vmax=None, key=None, title=None, **map_kwargs):
    """Map of currents: a background field (speed by default, any
    variable of ``cur`` or a DataArray, or None) with arrows.

    Works on the native ORCA grid (2-D lon/lat) and on regular grids, in
    any projection (``projection=``, ``polar="north"``...: see
    :func:`plot_map`). Arrows use east/north components and are rotated by
    cartopy into the map projection. About ``n_arrows`` arrows across the
    map: on polar/azimuthal maps the vectors are resampled on an even grid
    in map space (grid lines converge near the pole), elsewhere the grid is
    subsampled every ``step`` points. Arrow length: the 95th-percentile
    speed spans about one arrow spacing (or set ``scale``); ``key`` draws a
    reference arrow of that speed (m/s).
    """
    import cartopy.crs as ccrs

    from .plotting import plot_map
    bg = cur[background] if isinstance(background, str) else background
    if bg is not None:
        vmax = vmax if vmax is not None else float(np.nanpercentile(bg.values, 98))
        fig, ax, _ = plot_map(bg, ax=ax, fig=fig, cmap=cmap, vmin=vmin, vmax=vmax, robust=False,
                              title=title or "Currents", **map_kwargs)
    else:
        fig, ax, _ = plot_map(xr.full_like(cur["u"], np.nan), ax=ax, fig=fig, colorbar=False,
                              title=title or "Currents", **map_kwargs)
    u, v = cur["u"], cur["v"]
    lon, lat = u["lon"].values, u["lat"].values
    if lon.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    uu, vv = np.asarray(u.values, float), np.asarray(v.values, float)
    polar = map_kwargs.get("polar")
    if polar:
        lim = map_kwargs.get("lat_limit") or (50.0 if polar == "north" else -50.0)
        keep = lat >= lim if polar == "north" else lat <= lim
        uu, vv = np.where(keep, uu, np.nan), np.where(keep, vv, np.nan)
    azimuthal = polar or type(ax.projection).__name__ in ("NorthPolarStereo", "SouthPolarStereo", "Orthographic",
                                                            "Stereographic", "LambertAzimuthalEqualArea")
    kw = {}
    if azimuthal and step is None:
        # grid lines converge near the pole: thin the arrows evenly in map space, keeping for each
        # node of a regular map grid the nearest ocean cell (no interpolation, no arrows on land)
        from scipy.spatial import cKDTree
        ok = np.isfinite(uu) & np.isfinite(vv)
        xyz = ax.projection.transform_points(ccrs.PlateCarree(), lon[ok], lat[ok])
        x, y = xyz[:, 0], xyz[:, 1]
        x0, x1, y0, y1 = ax.get_extent()
        spacing = (x1 - x0) / n_arrows
        gx, gy = np.meshgrid(np.arange(x0 + spacing / 2, x1, spacing), np.arange(y0 + spacing / 2, y1, spacing))
        d, k = cKDTree(np.column_stack([x, y])).query(np.column_stack([gx.ravel(), gy.ravel()]))
        k = np.unique(k[d < 0.6 * spacing])
        lon_q, lat_q, u_q, v_q = lon[ok][k], lat[ok][k], uu[ok][k], vv[ok][k]
    else:
        step = step or max(1, int(round(lon.shape[1] / n_arrows)))
        sl = (slice(None, None, step), slice(None, None, step))
        lon_q, lat_q, u_q, v_q = lon[sl], lat[sl], uu[sl], vv[sl]
    if scale is None:  # 95th-percentile speed drawn about one arrow spacing long
        sp = np.hypot(u_q, v_q)
        p95 = np.nanpercentile(sp, 95) if np.isfinite(sp).any() else 1.0
        scale = p95 * n_arrows / 1.1
    q = ax.quiver(lon_q, lat_q, u_q, v_q, transform=ccrs.PlateCarree(), color=color, scale=scale,
                  scale_units="width", width=0.0022, headwidth=3.5, zorder=5, **kw)
    if key:
        kx, ky = (0.05, 0.02) if azimuthal else (0.9, -0.08)
        ax.quiverkey(q, kx, ky, key, f"{key:g} m/s", labelpos="E", coordinates="axes", fontproperties={"size": 8})
    return fig, ax, q
