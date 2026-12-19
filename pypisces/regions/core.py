"""RegionMask: integer region codes on a grid and region-by-region diagnostics."""
from __future__ import annotations
import json
import os
import urllib.parse
import urllib.request
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from ..grid import EARTH_RADIUS_KM, ORCAGrid, lonlat_to_xyz, wrap_lon


# ----------------------------------------------------------------- targets
def _bare(m):
    """A mask without its non-dimension coordinates (lon, lat...), so that
    ``da.where(_bare(m))`` keeps the coordinates of ``da``."""
    return m.drop_vars([c for c in m.coords if c not in m.dims])


def _target(target):
    """Return lon2d, lat2d, valid2d, dims, coords for an ORCAGrid or a
    DataArray/Dataset on a regular grid with 1-D ``lon``/``lat``."""
    if isinstance(target, ORCAGrid):
        return (target.lon.values, target.lat.values, target.mask2d.values, ("y", "x"),
                {"lon": target.lon, "lat": target.lat})
    lon, lat = np.asarray(target["lon"]), np.asarray(target["lat"])
    if lon.ndim == 1:
        LON, LAT = np.meshgrid(lon, lat)
        valid = np.ones(LON.shape, bool)
        if isinstance(target, xr.DataArray) and {"lat", "lon"} <= set(target.dims):
            v = target.notnull()
            for d in [d for d in v.dims if d not in ("lat", "lon")]:
                v = v.any(d)
            valid = v.transpose("lat", "lon").values
        return LON, LAT, valid, ("lat", "lon"), {"lat": target["lat"], "lon": target["lon"]}
    raise TypeError("target must be an ORCAGrid or have 1-D 'lon' and 'lat' coordinates")


def _fill_nearest(codes, lon, lat, valid, max_dist_km, coast_only=False):
    """Give unassigned valid cells the code of the nearest assigned cell
    (with ``coast_only``, only the cells within ``max_dist_km`` of land)."""
    todo = valid & (codes == 0)
    if coast_only and (~valid).any():
        land_tree = cKDTree(lonlat_to_xyz(lon[~valid], lat[~valid]))
        dl, _ = land_tree.query(lonlat_to_xyz(lon[todo], lat[todo]))
        near_land = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(dl / 2, 0, 1)) <= max_dist_km
        t = np.zeros_like(todo)
        t[todo] = near_land
        todo = t
    done = codes > 0
    if not todo.any() or not done.any():
        return codes
    tree = cKDTree(lonlat_to_xyz(lon[done], lat[done]))
    d, i = tree.query(lonlat_to_xyz(lon[todo], lat[todo]))
    dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(d / 2, 0, 1))
    ok = dist <= max_dist_km
    out = codes.copy()
    idx = np.flatnonzero(todo)[ok]
    out.flat[idx] = codes[done][i[ok]]
    return out


def _extend_offshore(codes, geometries, geom_codes, lon, lat, valid, km, crs=None, island_km=None):
    """Give unassigned ocean cells within ``km`` of the coast (nearest land
    cell, on the sphere) the code of the nearest polygon, found through the
    polygon vertices (also within ``km``). Used for MEOW ecoregions, which
    extend 200 nautical miles offshore in their original definition but stop
    at the shelf edge in the UNEP-WCMC MEOW/PPOW layer."""
    import shapely
    todo = valid & (codes == 0)
    if not todo.any() or valid.all():
        return codes
    xy, cv = [], []
    for g, c in zip(geometries, geom_codes):
        if g is None or g.is_empty:
            continue
        v = shapely.get_coordinates(g)
        xy.append(v)
        cv.append(np.full(len(v), c, "int32"))
    if not xy:
        return codes
    xy, cv = np.concatenate(xy), np.concatenate(cv)
    vx, vy = xy[:, 0], xy[:, 1]
    if crs is not None:
        from pyproj import Transformer
        vx, vy = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(vx, vy)
    ok = np.isfinite(vx) & np.isfinite(vy)
    land = ~valid & np.isfinite(lon) & np.isfinite(lat)
    if not ok.any():
        return codes
    if island_km is None:                               # ~ two cells of the grid
        island_km = 2 * float(np.nanmedian(np.abs(np.diff(lat, axis=0)))) * 111.2 if lat.ndim == 2 and lat.shape[0] > 1 \
            else 200.0
    if not land.any():
        lon, lat, land = np.array([0.0]), np.array([-90.0]), np.array([True])   # no land: polygons only
    chord = lambda d: 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(d / 2, 0, 1))      # noqa: E731
    pts = lonlat_to_xyz(lon[todo], lat[todo])
    land_tree = cKDTree(lonlat_to_xyz(lon[land], lat[land]))
    vxyz = lonlat_to_xyz(vx[ok], vy[ok])
    # coast = model land, plus the polygon vertices far from model land (small islands are not land on a
    # 1-2° grid, but their shelf polygons are there)
    island = chord(land_tree.query(vxyz)[0]) > island_km
    coast = np.concatenate([lonlat_to_xyz(lon[land], lat[land]), vxyz[island]])
    d_coast = chord(cKDTree(coast).query(pts)[0])
    d_poly, i = cKDTree(vxyz).query(pts)
    hit = (d_coast <= km) & (chord(d_poly) <= km)
    out = codes.copy()
    out.flat[np.flatnonzero(todo)[hit]] = cv[ok][i[hit]]
    return out


def _resolution_km(target, lon):
    if isinstance(target, ORCAGrid):
        return target.nominal_resolution_km
    return np.deg2rad(np.abs(np.diff(np.asarray(target["lon"]))).mean()) * EARTH_RADIUS_KM


# --------------------------------------------------------------- RegionMask
class RegionMask:
    """Integer region codes on a grid + names.

    Parameters
    ----------
    codes : DataArray of int, dims ``(y, x)`` (ORCA) or ``(lat, lon)``; 0 = no region.
    names : dict {code: name}
    name : str, name of the region set (e.g. "reccap2_atlantic").
    """

    def __init__(self, codes, names, name="regions", ocean=None):
        self.codes = codes.astype("int32").rename(name)
        self.names = {int(k): str(v) for k, v in sorted(names.items())}
        self.name = name
        #: boolean ocean mask of the grid (to tell "ocean outside every region" from land in maps)
        self.ocean = ocean

    # ------------------------------------------------------------ building
    @classmethod
    def from_regular(cls, codes, target, names=None, name=None, fill_coast=True, max_dist_km=None):
        """Map an integer mask given on a regular lon/lat grid (any lon
        convention, ascending or descending lat) onto ``target`` (ORCAGrid or
        regular-grid DataArray).

        Each target cell takes the code of the source cell that contains its
        centre. With ``fill_coast`` the target ocean cells that fall on source
        land (coastlines differ between grids) take the code of the nearest
        assigned cell within ``max_dist_km`` (default: 1.5 x the coarser
        resolution).
        """
        src = codes.sortby("lat")
        slon, slat = src["lon"].values, src["lat"].values
        dlon, dlat = np.abs(np.diff(slon)).mean(), np.abs(np.diff(slat)).mean()
        lon, lat, valid, dims, coords = _target(target)
        lon0 = slon.min() - dlon / 2
        order = np.argsort(wrap_lon(slon, lon0))
        vals = src.fillna(0).values.astype(int)[:, order]
        ii = np.clip(np.floor((wrap_lon(lon, lon0) - lon0) / dlon), 0, vals.shape[1] - 1).astype(int)
        jj = np.floor((lat - (slat.min() - dlat / 2)) / dlat)
        inside = (jj >= 0) & (jj < vals.shape[0])
        jj = np.clip(jj, 0, vals.shape[0] - 1).astype(int)
        out = np.where(inside & valid, vals[jj, ii], 0)
        if fill_coast:
            if max_dist_km is None:
                max_dist_km = 1.5 * max(_resolution_km(target, lon), np.deg2rad(dlon) * EARTH_RADIUS_KM)
            # nearest *source* cell with a code (better than nearest target cell)
            todo = valid & (out == 0)
            if todo.any():
                sl, sa = np.meshgrid(slon[order], slat)
                good = vals > 0
                tree = cKDTree(lonlat_to_xyz(sl[good], sa[good]))
                d, k = tree.query(lonlat_to_xyz(lon[todo], lat[todo]))
                dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(d / 2, 0, 1))
                fill = np.where(dist <= max_dist_km, vals[good][k], 0)
                out[todo] = fill
        if names is None:
            names = {int(c): f"{codes.name or 'region'} {int(c)}" for c in np.unique(vals) if c > 0}
        da = xr.DataArray(out, dims=dims, coords=coords)
        return cls(da, names, name or codes.name or "regions", ocean=xr.DataArray(valid, dims=dims, coords=coords))

    @classmethod
    def from_polygons(cls, geometries, labels, target, name="regions", fill_coast=False, max_dist_km=None, crs=None,
                      offshore_km=None):
        """Rasterise polygons onto ``target``.

        ``labels`` gives the region name of each geometry; several geometries
        may share a label. A cell belongs to the first polygon containing its
        centre.

        ``crs``: coordinate system of the polygons (anything pyproj accepts,
        e.g. ``"EPSG:3995"`` or a proj string). None means lon/lat WGS84.
        With a projected ``crs`` the grid cell centres are projected and the
        test is done in that plane, which is exact for polygons containing a
        pole or crossing the dateline (no reprojection of the polygons).

        ``fill_coast``: assign unclassified ocean cells to the nearest
        classified cell within ``max_dist_km`` (default one grid cell):
        True for all such cells, ``"coast"`` only for cells next to land
        (fixes coarse model coastlines without pushing open-ocean region
        boundaries outward).
        ``offshore_km``: ocean cells outside every polygon but within this
        distance of the coast take the nearest polygon (e.g. 370 km = 200
        nautical miles for MEOW ecoregions clipped at the shelf edge).
        """
        import shapely

        lon, lat, valid, dims, coords = _target(target)
        uniq = list(dict.fromkeys(labels))
        code_of = {lab: k + 1 for k, lab in enumerate(uniq)}
        out = np.zeros(lon.shape, "int32")
        if crs is not None:
            from pyproj import Transformer
            px, py = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(wrap_lon(lon, -180), lat)
            px = np.where(np.isfinite(px), px, np.nan)
            py = np.where(np.isfinite(py), py, np.nan)
        else:
            lon180 = wrap_lon(lon, -180)
        for geom, lab in zip(geometries, labels):
            if geom is None or geom.is_empty:
                continue
            if not geom.is_valid:                       # e.g. self-intersections after simplification
                geom = shapely.make_valid(geom)
            minx, miny, maxx, maxy = geom.bounds
            if crs is not None:
                tries = [(px, py)]
            else:
                # any longitude convention ([-180, 180], [0, 360], polygons crossing +/-180 on either side):
                # each cell centre is tested at lon, lon + 360 and lon - 360 (and further for very wide polygons)
                k0, k1 = int(np.floor((minx + 180) / 360)), int(np.floor((maxx + 180) / 360))
                tries = [(lon180 + 360 * k, lat) for k in range(k0, k1 + 1)]
            shapely.prepare(geom)
            for xs, ys in tries:
                with np.errstate(invalid="ignore"):
                    sel = (out == 0) & valid & (xs >= minx) & (xs <= maxx) & (ys >= miny) & (ys <= maxy)
                if not sel.any():
                    continue
                inside = shapely.contains_xy(geom, xs[sel], ys[sel]) | shapely.intersects_xy(geom, xs[sel], ys[sel])
                out.flat[np.flatnonzero(sel)[inside]] = code_of[lab]
        if offshore_km:
            out = _extend_offshore(out, geometries, [code_of[lab] for lab in labels], lon, lat, valid,
                                   float(offshore_km), crs)
        if fill_coast:
            out = _fill_nearest(out, lon, lat, valid, max_dist_km or 1.0 * _resolution_km(target, lon),
                                coast_only=(fill_coast == "coast"))
        da = xr.DataArray(out, dims=dims, coords=coords)
        return cls(da, {c: lab for lab, c in code_of.items()}, name, ocean=xr.DataArray(valid, dims=dims, coords=coords))

    # ------------------------------------------------------------ querying
    @property
    def regions(self):
        """Region names, ordered by code."""
        return list(self.names.values())

    def code(self, key):
        """Code of a region given by code or name (case-insensitive, exact
        match first, then unique sub-string)."""
        if isinstance(key, (int, np.integer)):
            if int(key) not in self.names:
                raise KeyError(f"no region with code {key}")
            return int(key)
        k = str(key).lower()
        exact = [c for c, n in self.names.items() if n.lower() == k]
        if exact:
            return exact[0]
        part = [c for c, n in self.names.items() if k in n.lower()]
        if len(part) == 1:
            return part[0]
        raise KeyError(f"region {key!r} not found or ambiguous ({[self.names[c] for c in part]}); "
                       f"available: {self.regions}")

    def mask(self, *keys):
        """Boolean mask of one region or of the union of several regions
        (no argument: all regions)."""
        if not keys:
            return (self.codes > 0).rename(self.name)
        codes = [self.code(k) for k in keys]
        label = "+".join(self.names[c] for c in codes)
        return self.codes.isin(codes).rename(label)

    __getitem__ = mask

    def where(self, da, *keys):
        """Mask ``da`` outside the selected region(s) (NaN). ``da`` keeps its own
        coordinates: the mask's lon/lat are not compared with them (xarray drops
        coordinates that differ, e.g. float32 file values vs float64 grid)."""
        return da.where(_bare(self.mask(*keys)))

    def masks(self, regions=None):
        """Stack of boolean masks with a ``region`` dimension."""
        regions = regions or self.regions
        return xr.concat([self.mask(r) for r in regions], dim="region").assign_coords(region=list(regions))

    def area(self, grid=None):
        """Area of each region (km2)."""
        a = _area(self.codes, grid)
        return xr.DataArray([float(a.where(self.mask(r)).sum()) / 1e6 for r in self.regions],
                            dims="region", coords={"region": self.regions}, attrs={"units": "km2"})

    # --------------------------------------------------------- diagnostics
    def apply(self, func, da, grid=None, regions=None, **kwargs):
        """Run ``func(da, grid, region=mask, **kwargs)`` for each region and
        concatenate along a new ``region`` dimension.

        ``func`` is any pypisces diagnostic taking a ``region`` keyword, e.g.
        ``rm.apply(pp.zonal_stat, da, grid, stat=["mean", "std"])``.
        """
        regions = regions or self.regions
        out = [func(da, grid, region=self.mask(r), **kwargs) for r in regions]
        return xr.concat(out, dim="region").assign_coords(region=list(regions)).assign_attrs(da.attrs)

    def stat(self, da, grid=None, stat="mean", kind=None, regions=None, zmin=None, zmax=None):
        """Weighted statistic(s) for every region in a single pass.

        Parameters
        ----------
        da : DataArray on the ORCA grid (``y, x``) or on a regular grid
            (``lat, lon``; then ``grid=None`` and the weights are the
            cos(lat) cell areas). The mask must be on the same grid.
        stat : str or list
            "mean", "integral", "sum", "std", "var", "rms", "min", "max",
            "median", "qNN", "count", "weight" (see :mod:`pypisces.stats`).
        kind : "area" or "volume"
            "area" (default for 2-D fields, and for 3-D fields when no depth
            layer is given) reduces each level separately -> profiles
            ``(region, [time], depth)``; "volume" pools all levels of the
            layer [zmin, zmax] -> ``(region, [time])``.
        regions : list of names/codes, optional
        """
        from ..diagnostics import _hdims, area_weights, volume_weights
        from ..stats import reduce_groups

        if kind is None:
            kind = "volume" if ("depth" in da.dims and (zmin is not None or zmax is not None)) else "area"
        hd = _hdims(da)
        if tuple(self.codes.dims) != hd:
            raise ValueError(f"mask dims {self.codes.dims} do not match data dims {hd}: "
                             "build the RegionMask on the same grid as the data")
        codes = [self.code(r) for r in regions] if regions else list(self.names)
        labels = [self.names[c] for c in codes]
        lut = np.full(max(self.names) + 1, -1)
        lut[codes] = np.arange(len(codes))
        group = lut[self.codes.values]
        if grid is not None:
            da = da.drop_vars(["lon", "lat"], errors="ignore")
        if kind == "area":
            w, dims, units = area_weights(da, grid), hd, "m2"
        elif kind == "volume":
            w, dims, units = volume_weights(da, grid, None, zmin, zmax), ("depth",) + hd, "m3"
            group = np.broadcast_to(group, (da.sizes["depth"],) + group.shape)
        else:
            raise ValueError("kind must be 'area' or 'volume'")
        if grid is not None:
            w = w.drop_vars(["lon", "lat"], errors="ignore")
        out = reduce_groups(da, w, dims, group, len(codes), ("region",), (len(codes),),
                            {"region": labels}, stat, units)
        return out.transpose("region", ...)

    def mean(self, da, grid=None, regions=None):
        """Area-weighted mean per region (dims ``region, [time], [depth]``):
        mean vertical profiles / time series of every region."""
        return self.stat(da, grid, "mean", "area", regions)

    profiles = mean

    def volume_mean(self, da, grid=None, regions=None, zmin=None, zmax=None):
        """Volume-weighted mean per region over a depth layer."""
        return self.stat(da, grid, "mean", "volume", regions, zmin, zmax)

    def total(self, da, grid=None, regions=None, zmin=None, zmax=None):
        """Volume (3-D) or area (2-D) integral per region (da x m3 or m2)."""
        kind = "volume" if "depth" in da.dims else "area"
        return self.stat(da, grid, "integral", kind, regions, zmin, zmax)

    # ------------------------------------------------------------- misc
    def combine(self, other, name=None, prefix=True):
        """Merge with another non-overlapping RegionMask (codes are shifted).
        Cells already assigned in ``self`` are kept."""
        off = max(self.names) if self.names else 0
        codes = xr.where(self.codes > 0, self.codes, xr.where(other.codes > 0, other.codes + off, 0))
        names = dict(self.names)
        for c, n in other.names.items():
            names[c + off] = f"{other.name}/{n}" if prefix else n
        if prefix:
            names = {c: (n if c > off else f"{self.name}/{n}") for c, n in names.items()}
        return RegionMask(codes, names, name or f"{self.name}+{other.name}", ocean=self.ocean)

    def merge(self, groups, name=None, keep_others=True):
        """Group regions: ``groups = {new_name: [names or codes]}``. Regions not
        listed are kept (``keep_others=True``) or dropped. Returns a new
        RegionMask with codes in the order: groups first, then the others."""
        old_to_new, names = {}, {}
        k = 0
        for new, members in groups.items():
            k += 1
            names[k] = new
            for m in members:
                old_to_new[self.code(m)] = k
        if keep_others:
            for c, n in self.names.items():
                if c not in old_to_new:
                    k += 1
                    names[k] = n
                    old_to_new[c] = k
        lut = np.zeros(max(self.names) + 1, "int32")
        for o, n in old_to_new.items():
            lut[o] = n
        return RegionMask(self.codes.copy(data=lut[self.codes.values]), names, name or self.name, ocean=self.ocean)

    def to_netcdf(self, path):
        """Save (e.g. to avoid rasterising polygons again)."""
        ds = self.codes.to_dataset(name="codes")
        ds["codes"].attrs["region_names"] = ", ".join(f"{c}.{n}" for c, n in self.names.items())
        if self.ocean is not None:
            ds["ocean"] = self.ocean.astype("i1")
        ds.attrs["name"] = self.name
        ds.drop_vars(["lon", "lat"] if "y" in ds.dims else []).to_netcdf(path)

    @classmethod
    def from_netcdf(cls, path, grid=None):
        ds = xr.open_dataset(path)
        codes = ds["codes"].load()
        if grid is not None and "y" in codes.dims:
            codes = codes.assign_coords(lon=grid.lon, lat=grid.lat)
        ocean = None
        if "ocean" in ds:
            ocean = ds["ocean"].astype(bool).load()
            if grid is not None and "y" in ocean.dims:
                ocean = ocean.assign_coords(lon=grid.lon, lat=grid.lat)
        return cls(codes, _parse_names(codes.attrs["region_names"]), ds.attrs.get("name", "regions"), ocean=ocean)

    def plot(self, ax=None, labels=True, cmap="tab20", **kwargs):
        """Categorical map of the regions."""
        from ..plotting import plot_regions
        return plot_regions(self, ax=ax, labels=labels, cmap=cmap, **kwargs)

    def __repr__(self):
        n = len(self.names)
        show = ", ".join(self.regions[:8]) + (", ..." if n > 8 else "")
        return f"<RegionMask '{self.name}' {n} regions on {dict(self.codes.sizes)}: {show}>"


def _area(codes, grid):
    if grid is not None:
        return grid.area
    lat = codes["lat"]
    dlon = np.deg2rad(np.abs(np.diff(codes["lon"].values)).mean())
    dlat = np.deg2rad(np.abs(np.diff(lat.values)).mean())
    return (EARTH_RADIUS_KM * 1e3) ** 2 * dlon * dlat * np.cos(np.deg2rad(lat)) * xr.ones_like(codes, dtype=float)


def _parse_names(s):
    out = {}
    for item in s.split(","):
        item = item.strip()
        if "." in item:
            c, n = item.split(".", 1)
            if c.strip().isdigit():
                out[int(c)] = n.strip()
    return out


# ------------------------------------------------------------------ RECCAP2
def _need_target(target):
    if target is None:
        raise TypeError("target is required: an ORCAGrid or a regular-grid DataArray/Dataset")
