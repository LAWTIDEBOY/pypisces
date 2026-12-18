"""
Interpolation from the curvilinear ORCA grid to regular lon/lat grids and back
(e.g. World Ocean Atlas 1deg / 0.25deg) and to standard depth levels.

The default backend is pure numpy/scipy: a KD-tree on the unit sphere
(3-D cartesian coordinates, so the dateline, the poles and the north fold
are handled naturally) with nearest-neighbour or inverse-distance
weighting. Weights are computed once and reused for every level / time
step. Land points of the source are excluded and the weights renormalised.

If ``xesmf`` is installed, ``method="bilinear"`` / ``"patch"`` /
``"nearest_s2d"`` use ESMF instead.
"""
from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

from .grid import EARTH_RADIUS_KM, lonlat_to_xyz, wrap_lon

#: The 102 standard depth levels (m) of the World Ocean Atlas 2018 / 2023.
WOA_DEPTHS = np.concatenate([
    np.arange(0, 100 + 1, 5), np.arange(125, 500 + 1, 25),
    np.arange(550, 2000 + 1, 50), np.arange(2100, 5500 + 1, 100),
]).astype(float)


class PointInterpolator:
    """Reusable horizontal interpolator from scattered source points
    (flattened ``y, x``) to arbitrary target points.

    Parameters
    ----------
    src_lon, src_lat : array (ny, nx)
    dst_lon, dst_lat : array, any shape
    method : {"nearest", "idw"}
    k : int, number of neighbours for "idw"
    power : float, IDW exponent
    max_dist_km : float or None
        Targets farther than this from any source point get NaN.
    src_valid : bool array (ny, nx), optional
        Only these source points are used (e.g. ocean points).
    nearest_mask : bool
        A target whose nearest source point has no value (e.g. below the sea
        floor at that depth: the shelf on a map at 100 m) is left empty,
        instead of being filled from farther neighbours. Default True.
    """

    def __init__(self, src_lon, src_lat, dst_lon, dst_lat, method="idw", k=4, power=2.0,
                 max_dist_km=None, src_valid=None, nearest_mask=True):
        src_lon = np.asarray(src_lon)
        self.src_shape = src_lon.shape
        self.dst_shape = np.shape(dst_lon)
        sel = np.ones(src_lon.size, bool) if src_valid is None else np.asarray(src_valid).ravel()
        self.src_index = np.flatnonzero(sel)
        xyz = lonlat_to_xyz(src_lon.ravel()[sel], np.asarray(src_lat).ravel()[sel])
        tree = cKDTree(xyz)
        k = 1 if method == "nearest" else k
        d, i = tree.query(lonlat_to_xyz(np.ravel(dst_lon), np.ravel(dst_lat)), k=k)
        d, i = d.reshape(-1, k), i.reshape(-1, k)
        dist_km = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(d / 2, 0, 1))
        if method == "nearest":
            w = np.ones_like(dist_km)
        elif method == "idw":
            w = 1.0 / np.maximum(dist_km, 1e-6) ** power
        else:
            raise ValueError(f"unknown method {method!r}")
        if max_dist_km is not None:
            w = np.where(dist_km <= max_dist_km, w, 0.0)
        self.idx = self.src_index[i]          # indices into the flattened source
        self.w = w
        self.method = method
        self.nearest_mask = nearest_mask

    @property
    def matrix(self):
        """Sparse (targets, sources) weight matrix (built once)."""
        if getattr(self, "_W", None) is None:
            from scipy import sparse
            M, k = self.idx.shape
            rows = np.repeat(np.arange(M), k)
            keep = self.w.ravel() > 0
            n_src = int(np.prod(self.src_shape))
            self._W = sparse.csr_matrix((self.w.ravel()[keep], (rows[keep], self.idx.ravel()[keep])),
                                        shape=(M, n_src))
        return self._W

    def apply_numpy(self, values, block_elements=2 ** 22):
        """values: (..., ny, nx) -> (..., *dst_shape). Weighted mean of the
        valid neighbours as two sparse matrix products (values and validity),
        by blocks of levels / time steps to bound memory."""
        lead = values.shape[:-2]
        n = values.shape[-2] * values.shape[-1]
        v = np.asarray(values).reshape(-1, n)
        W = self.matrix
        out = np.empty((v.shape[0], W.shape[0]))
        step = max(1, block_elements // max(n, 1))
        for a in range(0, v.shape[0], step):
            blk = np.asarray(v[a:a + step], float)
            ok = np.isfinite(blk)
            num = np.asarray(W @ np.where(ok, blk, 0.0).T).T
            den = np.asarray(W @ ok.T.astype(float)).T
            with np.errstate(invalid="ignore", divide="ignore"):
                res = np.where(den > 0, num / den, np.nan)
            if self.nearest_mask:                 # nearest source empty (below the sea floor...) -> empty
                res = np.where(ok[:, self.idx[:, 0]], res, np.nan)
            out[a:a + step] = res
        return out.reshape(lead + self.dst_shape)

    def __call__(self, da, out_dims, out_coords=None):
        out = xr.apply_ufunc(
            self.apply_numpy, da,
            input_core_dims=[["y", "x"]], output_core_dims=[list(out_dims)],
            dask="parallelized", output_dtypes=[float],
            dask_gufunc_kwargs={"output_sizes": dict(zip(out_dims, self.dst_shape))},
        )
        if out_coords:
            out = out.assign_coords(out_coords)
        return out.assign_attrs(da.attrs)


def regular_axes(dlon=1.0, dlat=1.0, lon0=-180.0):
    """Cell-centre axes of a global regular grid (WOA convention for 1deg:
    lon = -179.5..179.5, lat = -89.5..89.5)."""
    lon = np.arange(lon0 + dlon / 2, lon0 + 360, dlon)
    lat = np.arange(-90 + dlat / 2, 90, dlat)
    return lon, lat


class RegularRegridder:
    """Regrid ORCA fields to a regular lon/lat grid, reusing the weights.

    Examples
    --------
    >>> rg = RegularRegridder(grid, dlon=1, dlat=1)          # WOA 1deg
    >>> no3_1deg = rg(ds.NO3)
    >>> rg = RegularRegridder(grid, lon=woa.lon, lat=woa.lat)  # exactly the obs grid

    ``nearest_mask`` (default True): a target point whose nearest model ocean
    cell has no value at that level (below the sea floor, e.g. the shelf at
    100 m) stays empty instead of being filled from deeper neighbours.
    """

    def __init__(self, grid, lon=None, lat=None, dlon=1.0, dlat=1.0, method="idw", k=4,
                 max_dist_km="auto", lon0=-180.0, nearest_mask=True):
        if lon is None or lat is None:
            lon, lat = regular_axes(dlon, dlat, lon0)
        self.lon = np.asarray(lon, float)
        self.lat = np.asarray(lat, float)
        self.method = method
        self.grid = grid
        if method in ("nearest", "idw"):
            if max_dist_km == "auto":
                max_dist_km = 1.5 * max(grid.nominal_resolution_km, _spacing_km(self.lon, self.lat))
            LON, LAT = np.meshgrid(self.lon, self.lat)
            self._interp = PointInterpolator(grid.lon.values, grid.lat.values, LON, LAT, method=method, k=k,
                                             max_dist_km=max_dist_km, src_valid=grid.mask2d.values,
                                             nearest_mask=nearest_mask)
        else:
            self._interp = _xesmf_regridder(grid, self.lon, self.lat, method)

    def __call__(self, da):
        coords = {"lat": ("lat", self.lat, {"units": "degrees_north"}),
                  "lon": ("lon", self.lon, {"units": "degrees_east"})}
        da = self.grid.wet(da).drop_vars(["lon", "lat"], errors="ignore")
        if self.method in ("nearest", "idw"):
            return self._interp(da, ("lat", "lon"), coords)
        ds_in = da.assign_coords(lon=self.grid.lon, lat=self.grid.lat)
        return self._interp(ds_in, skipna=True, na_thres=0.5).assign_attrs(da.attrs)


class OrcaRegridder:
    """Regrid fields of a regular lon/lat grid (an atlas, a satellite product)
    onto the ORCA grid, reusing the weights: the reverse of
    :class:`RegularRegridder`.

    Each ORCA cell takes the inverse-distance weighted mean of the ``k``
    nearest source points (``method="idw"``) or the nearest one
    (``"nearest"``); source NaN (land, no data) are skipped and the weights
    renormalised, so coastal model cells are filled from the nearest ocean
    points. The result is masked with the ORCA mask of ``point`` (T, U or V)
    and, with ``depth=True``, interpolated to the model levels first.

    Examples
    --------
    >>> og = OrcaRegridder(woa.lon, woa.lat, grid)       # weights once
    >>> no3_orca = og(woa_no3)                           # (depth, y, x) on the model levels
    >>> og(woa_t.isel(depth=0), depth=False)             # 2-D field
    """

    def __init__(self, lon, lat, grid, method="idw", k=4, max_dist_km="auto", point="T", power=2.0):
        self.lon = np.asarray(lon, float)
        self.lat = np.asarray(lat, float)
        self.grid, self.point = grid, point.upper()
        if self.lon.ndim == 1:
            LON, LAT = np.meshgrid(self.lon, self.lat)
        else:
            LON, LAT = self.lon, self.lat
        if max_dist_km == "auto":
            sp = _spacing_km(self.lon, self.lat) if self.lon.ndim == 1 else grid.nominal_resolution_km
            max_dist_km = 2.5 * max(grid.nominal_resolution_km, sp)
        dlon, dlat = grid.lonlat(self.point)
        self._interp = PointInterpolator(LON, LAT, dlon.values, dlat.values, method=method, k=k, power=power,
                                         max_dist_km=max_dist_km, nearest_mask=False)

    def __call__(self, da, depth=True):
        ydim, xdim = ("lat", "lon") if "lat" in da.dims else da.dims[-2:]
        src = da.rename({ydim: "y", xdim: "x"}).drop_vars(["lon", "lat", "y", "x"], errors="ignore")
        out = self._interp(src, ("y_orca", "x_orca")).rename({"y_orca": "y", "x_orca": "x"})
        lo, la = self.grid.lonlat(self.point)
        out = out.assign_coords(lon=(("y", "x"), lo.values), lat=(("y", "x"), la.values))
        if depth and "depth" in out.dims and "depth" in da.coords:
            out = out.assign_coords(depth=da["depth"].values)
            out = interp_depth(out, self.grid.depth.values).assign_coords(depth=self.grid.depth.values)
        if "depth" not in out.dims or out.sizes["depth"] == self.grid.ds.sizes["depth"]:
            out = self.grid.wet(out.assign_attrs(grid_point=self.point), self.point)
        return out.assign_attrs(da.attrs, grid_point=self.point)


def regrid_to_orca(da, grid, lon=None, lat=None, method="idw", depth=True, **kwargs):
    """One-shot helper around :class:`OrcaRegridder` (regular grid -> ORCA)."""
    lon = da["lon"].values if lon is None else lon
    lat = da["lat"].values if lat is None else lat
    return OrcaRegridder(lon, lat, grid, method=method, **kwargs)(da, depth=depth)


def _spacing_km(lon, lat):
    dlon = np.abs(np.diff(lon)).mean() if len(lon) > 1 else 1.0
    dlat = np.abs(np.diff(lat)).mean() if len(lat) > 1 else 1.0
    return np.deg2rad(max(dlon, dlat)) * EARTH_RADIUS_KM


def _xesmf_regridder(grid, lon, lat, method):
    try:
        import xesmf as xe
    except ImportError as err:  # pragma: no cover
        raise ImportError(f"method={method!r} requires xesmf; use 'idw' or 'nearest'") from err
    src = xr.Dataset(coords={"lon": grid.lon, "lat": grid.lat})
    src["mask"] = grid.mask2d.astype(int)
    dst = xr.Dataset(coords={"lon": ("lon", lon), "lat": ("lat", lat)})
    return xe.Regridder(src, dst, method, periodic=True, ignore_degenerate=True, unmapped_to_nan=True)


def regrid_to_regular(da, grid, dlon=1.0, dlat=1.0, lon=None, lat=None, method="idw", **kwargs):
    """One-shot helper around :class:`RegularRegridder`."""
    return RegularRegridder(grid, lon=lon, lat=lat, dlon=dlon, dlat=dlat, method=method, **kwargs)(da)


def regrid_like(da, grid, target, method="idw", **kwargs):
    """Regrid ``da`` horizontally onto the lon/lat axes of ``target`` (e.g. a
    WOA DataArray) and, if both have a depth axis, vertically onto its levels.
    The target's land mask (NaN) is applied."""
    out = RegularRegridder(grid, lon=target["lon"].values, lat=target["lat"].values, method=method, **kwargs)(da)
    if "depth" in out.dims and "depth" in target.dims:
        out = interp_depth(out, target["depth"].values)
    mask = target.notnull()
    for d in [d for d in mask.dims if d not in out.dims]:
        mask = mask.any(d)
    return out.where(mask)


def interp_depth(da, depths, extrapolate_surface=True):
    """Linear interpolation onto new depth levels (e.g. :data:`WOA_DEPTHS`).

    NEMO's first T level is a few metres deep; with
    ``extrapolate_surface=True`` the shallower target levels (e.g. 0 m) take
    the value of the first model level. Below the deepest wet level the
    result is NaN.
    """
    depths = np.asarray(depths, float)
    out = da.interp(depth=depths, method="linear")
    if extrapolate_surface:
        z0 = float(da["depth"].min())
        top = da.isel(depth=0, drop=True)
        out = xr.where(out["depth"] < z0, top, out).transpose(*out.dims)
    return out.assign_attrs(da.attrs)
