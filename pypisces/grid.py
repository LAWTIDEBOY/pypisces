"""
ORCA grid geometry (mesh_mask) handling.

The :class:`ORCAGrid` object reads a NEMO ``mesh_mask.nc`` (or ``mesh_hgr`` /
``mesh_zgr`` / ``mask`` files merged together), removes the periodic halo
columns of the ORCA grid, and exposes everything needed to compute properly
weighted diagnostics on the native curvilinear grid:

* 2-D longitude / latitude of T points (and F points when available),
* horizontal cell area ``e1t * e2t`` (m2),
* vertical cell thickness ``e3t`` (m, partial steps included if present),
* 3-D land/sea mask ``tmask``,
* depth of T points and of the top (W points) of each cell,
* a KD-tree on the sphere to find nearest grid points.

All arrays use the standard dimension names ``("depth", "y", "x")``.
"""
from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0

# Dimension names found in NEMO / XIOS output files and mesh masks, mapped to
# the standard names used throughout pypisces.
DIM_ALIASES = {
    "time": ("time_counter", "t", "time"),
    "depth": ("deptht", "depthu", "depthv", "depthw", "olevel", "nav_lev", "z", "lev", "depth"),
    "y": ("y", "j", "nj"),
    "x": ("x", "i", "ni"),
}


def standardize_dims(obj):
    """Rename NEMO/XIOS dimension names to ``time``, ``depth``, ``y``, ``x``."""
    rename = {}
    for std, aliases in DIM_ALIASES.items():
        if std in obj.dims:
            continue
        for alias in aliases:
            if alias in obj.dims:
                rename[alias] = std
                break
    if rename:
        # renames the dimensions and the coordinate variables carrying them
        # (e.g. deptht(deptht) -> depth(depth))
        obj = obj.rename(rename)
    return obj


def lonlat_to_xyz(lon, lat):
    """Convert lon/lat in degrees to unit-sphere cartesian coordinates (..., 3)."""
    lon = np.deg2rad(np.asarray(lon, dtype=float))
    lat = np.deg2rad(np.asarray(lat, dtype=float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def wrap_lon(lon, lon0=-180.0):
    """Wrap longitudes to the interval [lon0, lon0 + 360)."""
    return (np.asarray(lon) - lon0) % 360.0 + lon0


def _first(ds, *names):
    for n in names:
        if n in ds.variables:
            return ds[n]
    return None


def _sphere_mid(lon1, lat1, lon2, lat2):
    """Great-circle midpoint (degrees)."""
    p = lonlat_to_xyz(lon1, lat1) + lonlat_to_xyz(lon2, lat2)
    p /= np.linalg.norm(p, axis=-1, keepdims=True)
    return np.rad2deg(np.arctan2(p[..., 1], p[..., 0])), np.rad2deg(np.arcsin(np.clip(p[..., 2], -1, 1)))


def _gc_dist(lon1, lat1, lon2, lat2):
    d = np.linalg.norm(lonlat_to_xyz(lon1, lat1) - lonlat_to_xyz(lon2, lat2), axis=-1)
    return 2 * EARTH_RADIUS_KM * 1e3 * np.arcsin(np.clip(d / 2, 0, 1))


def _is_periodic(lon, lat):
    """True if the first and last columns are neighbours (global grid in x)."""
    seam = np.nanmedian(_gc_dist(lon[:, 0], lat[:, 0], lon[:, -1], lat[:, -1]))
    step = np.nanmedian(_gc_dist(lon[:, 0], lat[:, 0], lon[:, 1], lat[:, 1]))
    return bool(np.isfinite(seam) and seam < 2.5 * step)


def _add_uvf_geometry(ds, m, tmask):
    """U, V, F point coordinates, scale factors and masks (NEMO C-grid:
    U(i) on the east face of T(i), V(j) on the north face, F at the NE corner).
    Read from the mesh mask when present, else derived from the T grid."""
    lon, lat = ds["lon"].values, ds["lat"].values
    lon_e, lat_e = np.roll(lon, -1, axis=-1), np.roll(lat, -1, axis=-1)          # T(i+1) (halo makes it periodic)
    lon_n = np.concatenate([lon[1:], 2 * lon[-1:] - lon[-2:-1]], axis=0)         # T(j+1), extrapolated at the top
    lat_n = np.concatenate([lat[1:], np.minimum(2 * lat[-1:] - lat[-2:-1], 89.999)], axis=0)
    derived = {}
    derived["lon_u"], derived["lat_u"] = _sphere_mid(lon, lat, lon_e, lat_e)
    derived["lon_v"], derived["lat_v"] = _sphere_mid(lon, lat, lon_n, lat_n)
    lne, lte = np.roll(lon_n, -1, axis=-1), np.roll(lat_n, -1, axis=-1)
    derived["lon_f"], derived["lat_f"] = _sphere_mid(*_sphere_mid(lon, lat, lne, lte), *_sphere_mid(lon_e, lat_e, lon_n, lat_n))
    names = {"lon_u": "glamu", "lat_u": "gphiu", "lon_v": "glamv", "lat_v": "gphiv", "lon_f": "glamf", "lat_f": "gphif"}
    for out, nemo in names.items():
        src = m[nemo].values if nemo in m else derived[out]
        ds[out] = (("y", "x"), np.asarray(src, float))
    # scale factors (m)
    lu, pu, lv, pv = (ds[k].values for k in ("lon_u", "lat_u", "lon_v", "lat_v"))
    e1t = ds["e1t"].values
    e2t = ds["e2t"].values
    approx = {"e1u": _gc_dist(lon, lat, lon_e, lat_e), "e2u": 0.5 * (e2t + np.roll(e2t, -1, axis=-1)),
              "e1v": 0.5 * (e1t + np.concatenate([e1t[1:], e1t[-1:]], axis=0)), "e2v": _gc_dist(lon, lat, lon_n, lat_n)}
    for k, v in approx.items():
        ds[k] = (("y", "x"), np.asarray(m[k].values if k in m else v, float))
    # masks: a U (V) point is wet if both neighbouring T cells are wet
    t = np.asarray(tmask.values, bool)
    um = m["umask"].values.astype(bool) if "umask" in m else t & np.roll(t, -1, axis=-1)
    vm = m["vmask"].values.astype(bool) if "vmask" in m else \
        t & np.concatenate([t[:, 1:], np.zeros_like(t[:, :1])], axis=1)
    ds["umask"] = (("depth", "y", "x"), um)
    ds["vmask"] = (("depth", "y", "x"), vm)


def _add_local_basis(ds, periodic=True):
    """Unit vectors of the grid i and j directions at T points, in local
    (east, north) components, from the positions of the neighbouring T
    points (works on any curvilinear grid, incl. the tripolar north fold)."""
    lon, lat = ds["lon"].values, ds["lat"].values
    p = lonlat_to_xyz(lon, lat)
    if periodic:
        di = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
    else:
        di = np.gradient(p, axis=1)
    dj = np.gradient(p, axis=0)
    lam, phi = np.deg2rad(lon), np.deg2rad(lat)
    east = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)], -1)
    north = np.stack([-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)], -1)
    for name, d in (("i", di), ("j", dj)):
        e, n = (d * east).sum(-1), (d * north).sum(-1)
        norm = np.hypot(e, n)
        norm = np.where(norm > 0, norm, 1.0)
        ds[f"{name}_east"] = (("y", "x"), e / norm)
        ds[f"{name}_north"] = (("y", "x"), n / norm)


class ORCAGrid:
    """Geometry of a NEMO ORCA grid.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with variables ``lon, lat, e1t, e2t, e3t, tmask, depth_t,
        depth_w`` and coordinate ``depth`` (1-D nominal level depths).
        Normally built with :meth:`ORCAGrid.from_meshmask`.
    xslice : slice
        Slice applied along ``x`` to remove the periodic halo.
    nx_full : int
        Size of ``x`` in the original files (with halo).
    """

    def __init__(self, ds, xslice=slice(None), nx_full=None, yslice=slice(None), ny_full=None):
        self.ds = ds
        self.xslice = xslice
        self.yslice = yslice
        self.nx_full = nx_full if nx_full is not None else ds.sizes["x"]
        self.ny_full = ny_full if ny_full is not None else ds.sizes["y"]
        self._tree = None
        self._tree_all = None
        self.basins = {}

    # ------------------------------------------------------------------ I/O
    @classmethod
    def from_meshmask(cls, path, drop_halo="auto", drop_fold_row=False):
        """Read a NEMO mesh mask file (or list of files: mesh_hgr, mesh_zgr, mask).

        Parameters
        ----------
        path : str or list of str
        drop_halo : {"auto", True, False}
            Remove the first and last ``x`` columns, which duplicate the
            opposite edge of the grid in ORCA configurations. ``"auto"``
            checks the longitudes to decide.
        drop_fold_row : bool
            Also drop the last ``y`` row (duplicated by the north fold).
        """
        if isinstance(path, (list, tuple)):
            m = xr.merge([xr.open_dataset(p) for p in path], compat="override")
        else:
            m = xr.open_dataset(path)
        m = standardize_dims(m)
        if "time" in m.dims:
            m = m.isel(time=0)

        lon = _first(m, "glamt", "nav_lon")
        lat = _first(m, "gphit", "nav_lat")
        if lon is None or lat is None:
            raise KeyError("mesh mask must contain glamt/gphit (or nav_lon/nav_lat)")
        e1t = _first(m, "e1t")
        e2t = _first(m, "e2t")
        tmask = _first(m, "tmask")
        if tmask is None:
            raise KeyError("mesh mask must contain tmask")
        nz = tmask.sizes["depth"]

        # nominal 1-D depth of levels
        d1 = _first(m, "gdept_1d", "gdept_0", "nav_lev")
        if d1 is not None and d1.ndim == 3:
            d1 = d1.where(tmask > 0).max(("y", "x"))
        if d1 is None:
            raise KeyError("mesh mask must contain gdept_1d or gdept_0")
        depth1d = np.asarray(d1.values, dtype=float).reshape(-1)[:nz]

        # cell thickness (partial steps if e3t_0 is 3-D)
        e3t = _first(m, "e3t_0", "e3t")
        if e3t is None or e3t.ndim == 1:
            e3t_1d = _first(m, "e3t_1d", "e3t_0", "e3t")
            if e3t_1d is None:
                gw = _first(m, "gdepw_1d")
                e3t_1d = xr.DataArray(np.diff(np.append(gw.values, 2 * depth1d[-1] - gw.values[-1])), dims="depth")
            e3t = xr.DataArray(np.asarray(e3t_1d.values).reshape(-1)[:nz], dims="depth") * xr.ones_like(tmask, dtype=float)

        # depth of T points and of the top of each cell
        gdept = _first(m, "gdept_0", "gdept")
        if gdept is None or gdept.ndim == 1:
            gdept = xr.DataArray(depth1d, dims="depth") * xr.ones_like(tmask, dtype=float)
        gdepw = _first(m, "gdepw_0", "gdepw")
        if gdepw is None or gdepw.ndim == 1:
            gdepw = e3t.cumsum("depth") - e3t

        ds = xr.Dataset(
            {
                "e1t": e1t.astype(float),
                "e2t": e2t.astype(float),
                "e3t": e3t.astype(float),
                "tmask": tmask.astype(bool),
                "depth_t": gdept.astype(float),
                "depth_w": gdepw.astype(float),
            },
            coords={"lon": lon.astype(float), "lat": lat.astype(float), "depth": ("depth", depth1d)},
        )
        _add_uvf_geometry(ds, m, tmask)
        for name in ("mbathy", "bathy_metry", "mbkt"):
            if name in m:
                ds[name] = m[name]
        ds = ds.drop_vars([v for v in ds.coords if v not in ("lon", "lat", "depth")])

        nx_full, ny_full = ds.sizes["x"], ds.sizes["y"]
        if drop_halo == "auto":
            lo = ds["lon"].values
            drop_halo = nx_full > 3 and np.allclose(wrap_lon(lo[:, 0]), wrap_lon(lo[:, -2]), atol=1e-3) \
                and np.allclose(wrap_lon(lo[:, -1]), wrap_lon(lo[:, 1]), atol=1e-3)
        xslice = slice(1, -1) if drop_halo else slice(None)
        yslice = slice(None, -1) if drop_fold_row else slice(None)
        ds = ds.isel(x=xslice, y=yslice)
        _add_local_basis(ds, periodic=bool(drop_halo) or _is_periodic(ds["lon"].values, ds["lat"].values))
        return cls(ds, xslice=xslice, nx_full=nx_full, yslice=yslice, ny_full=ny_full)

    # ------------------------------------------------------------ properties
    @property
    def lon(self):
        return self.ds["lon"]

    @property
    def lat(self):
        return self.ds["lat"]

    @property
    def depth(self):
        return self.ds["depth"]

    @property
    def mask(self):
        """3-D ocean mask (True = ocean)."""
        return self.ds["tmask"]

    @property
    def mask2d(self):
        """Surface ocean mask (True = ocean)."""
        return self.ds["tmask"].isel(depth=0, drop=True)

    @property
    def area(self):
        """Horizontal area of T cells (m2)."""
        return (self.ds["e1t"] * self.ds["e2t"]).rename("area")

    @property
    def e3t(self):
        return self.ds["e3t"]

    @property
    def volume(self):
        """Volume of wet T cells (m3), zero on land."""
        return (self.area * self.e3t * self.mask).rename("volume")

    @property
    def bathymetry(self):
        """Ocean depth (m) computed from the cell thicknesses."""
        return (self.e3t * self.mask).sum("depth").where(self.mask2d).rename("bathymetry").assign_attrs(
            long_name="Ocean depth", units="m")

    @property
    def umask(self):
        """3-D mask of U points (True = ocean)."""
        return self.ds["umask"]

    @property
    def vmask(self):
        """3-D mask of V points (True = ocean)."""
        return self.ds["vmask"]

    @property
    def f(self):
        """Coriolis parameter at T points (1/s)."""
        return (2 * 7.2921e-5 * np.sin(np.deg2rad(self.lat))).rename("f")

    def lonlat(self, point="T"):
        """(lon, lat) DataArrays of T, U, V or F points."""
        point = point.upper()
        if point == "T":
            return self.lon, self.lat
        return self.ds[f"lon_{point.lower()}"], self.ds[f"lat_{point.lower()}"]

    def point_mask(self, point="T", surface=False):
        m = {"T": self.mask, "U": self.umask, "V": self.vmask}[point.upper()]
        return m.isel(depth=0, drop=True) if surface else m

    @property
    def nominal_resolution_km(self):
        return float(np.sqrt(self.area.where(self.mask2d)).median()) / 1e3

    # ------------------------------------------------------------- aligning
    def align(self, obj, point="T"):
        """Make a NEMO output DataArray/Dataset consistent with the grid.

        Renames dimensions, removes the halo, replaces ``nav_lon``/``nav_lat``
        by the mesh-mask lon/lat of the ``point`` type ("T", "U", "V" or "F"),
        and sets the 1-D ``depth`` coordinate.
        """
        obj = standardize_dims(obj)
        if "x" in obj.dims and obj.sizes["x"] == self.nx_full:
            obj = obj.isel(x=self.xslice)
        if "y" in obj.dims and obj.sizes["y"] == self.ny_full:
            obj = obj.isel(y=self.yslice)
        for dim in ("y", "x"):
            if dim in obj.dims and obj.sizes[dim] != self.ds.sizes[dim]:
                raise ValueError(f"size of '{dim}' ({obj.sizes[dim]}) does not match the grid ({self.ds.sizes[dim]})")
        drop = [c for c in ("nav_lon", "nav_lat", "lon", "lat", "glamt", "gphit") if c in obj.coords]
        obj = obj.drop_vars(drop)
        if isinstance(obj, xr.Dataset):
            obj = obj.drop_vars([v for v in ("nav_lon", "nav_lat") if v in obj.data_vars])
        if "y" in obj.dims and "x" in obj.dims:
            lo, la = self.lonlat(point)
            obj = obj.assign_coords(lon=lo.rename(None), lat=la.rename(None))
            obj.attrs["grid_point"] = point.upper()
        if "depth" in obj.dims and obj.sizes["depth"] == self.ds.sizes["depth"]:
            attrs = obj["depth"].attrs if "depth" in obj.coords else {}
            obj = obj.assign_coords(depth=("depth", self.depth.values, {"units": "m", "positive": "down", **attrs}))
        return obj

    def wet(self, da, point=None):
        """Mask land points (NaN) using the 3-D or surface mask of the
        ``point`` type (default: the ``grid_point`` attribute, else T)."""
        point = (point or da.attrs.get("grid_point", "T")).upper()
        m = self.point_mask(point, surface="depth" not in da.dims)
        if "depth" in da.dims and "depth" in da.coords and da.sizes["depth"] != m.sizes["depth"]:
            m = m.sel(depth=da["depth"])
        return da.where(m.drop_vars([c for c in m.coords if c not in m.dims]))   # keep da's coordinates

    # --------------------------------------------------------------- regions
    def region_mask(self, lon_min=-180.0, lon_max=180.0, lat_min=-90.0, lat_max=90.0, basin=None):
        """Boolean 2-D mask of a lon/lat box (handles dateline crossing,
        e.g. ``lon_min=120, lon_max=-70`` for the Pacific), optionally
        intersected with a named basin (see :meth:`load_basins`)."""
        lon = wrap_lon(self.lon)
        lmin, lmax = wrap_lon(lon_min), wrap_lon(lon_max)
        if lon_max - lon_min >= 360:
            inlon = xr.ones_like(self.lon, dtype=bool)
        elif lmin <= lmax:
            inlon = (lon >= lmin) & (lon <= lmax)
        else:
            inlon = (lon >= lmin) | (lon <= lmax)
        m = inlon & (self.lat >= lat_min) & (self.lat <= lat_max) & self.mask2d
        if basin is not None:
            m = m & self.basins[basin]
        return m.rename("region")

    def load_basins(self, path, names=None):
        """Load sub-basin masks (e.g. ``subbasins.nc`` with ``atlmsk``,
        ``pacmsk``, ``indmsk``...). Stored in ``self.basins``."""
        b = self.align(xr.open_dataset(path))
        names = names or [v for v in b.data_vars if b[v].dims[-2:] == ("y", "x")]
        for n in names:
            da = b[n]
            if "time" in da.dims:
                da = da.isel(time=0)
            self.basins[n] = (da > 0).drop_vars([c for c in da.coords if c not in ("lon", "lat")])
        return self.basins

    # --------------------------------------------------------- nearest point
    def _kdtree(self, ocean_only=True):
        if ocean_only:
            if self._tree is None:
                m = self.mask2d.values.ravel()
                xyz = lonlat_to_xyz(self.lon.values.ravel()[m], self.lat.values.ravel()[m])
                self._tree = (cKDTree(xyz), np.flatnonzero(m))
            return self._tree
        if self._tree_all is None:
            xyz = lonlat_to_xyz(self.lon.values.ravel(), self.lat.values.ravel())
            self._tree_all = (cKDTree(xyz), np.arange(xyz.shape[0]))
        return self._tree_all

    def nearest(self, lon, lat, ocean_only=True):
        """Return the (j, i) indices of the nearest grid point(s).

        Also returns the great-circle distance in km.
        """
        tree, index = self._kdtree(ocean_only)
        d, k = tree.query(lonlat_to_xyz(lon, lat))
        flat = index[k]
        j, i = np.unravel_index(flat, self.lon.shape)
        dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(d / 2, 0, 1))
        return j, i, dist

    def sel_point(self, da, lon, lat):
        """Extract the nearest ocean column of ``da`` to (lon, lat)."""
        j, i, dist = self.nearest(lon, lat)
        out = da.isel(y=int(j), x=int(i))
        out.attrs = dict(da.attrs, distance_to_request_km=float(dist))
        return out

    def __repr__(self):
        s = self.ds.sizes
        return (f"<ORCAGrid ny={s['y']} nx={s['x']} nz={s['depth']} "
                f"(~{self.nominal_resolution_km:.0f} km, halo removed: {self.xslice != slice(None)})>")
