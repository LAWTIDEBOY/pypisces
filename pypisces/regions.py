"""
Regional masks on the ORCA grid (or on any regular lon/lat grid) and
region-by-region diagnostics.

Two external region sets are supported out of the box:

* **RECCAP2-ocean** regions (1deg netCDF, Fay & McKinley 2014 biomes per basin):
  ``RECCAP2_region_masks_all_v20221025.nc`` from
  https://github.com/RECCAP2-ocean/R2-shared-resources (data/regions).
  See :func:`reccap2_masks` and :func:`reccap2_subregions`.
* **MEOW / PPOW** - Marine Ecoregions of the World (Spalding et al. 2007,
  232 coastal ecoregions, 62 provinces, 12 realms; shelf to 200 m) and
  Pelagic Provinces of the World (Spalding et al. 2012, 37 provinces,
  4 realms, 7 biomes), UNEP-WCMC dataset WCMC036: one shapefile (269
  features, attribute TYPE = "MEOW" or "PPOW") in ``<data>/masks/meow_ppow/``.
  See :func:`download_meow_ppow`, :func:`meow_masks` and :func:`ppow_masks`.

Any other gridded mask (:meth:`RegionMask.from_regular`) or polygon set
(:meth:`RegionMask.from_polygons`, GeoJSON / shapefile / GeoPackage) can be
used the same way.

A :class:`RegionMask` stores one integer code per grid cell (0 = no region)
and the code -> name table. It gives boolean masks for one or several
regions, masks data, and runs any pypisces diagnostic region by region,
returning a ``region`` dimension (e.g. mean profiles of every biome in one
call).
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

from .grid import EARTH_RADIUS_KM, ORCAGrid, lonlat_to_xyz, wrap_lon

RECCAP2_URL = ("https://raw.githubusercontent.com/RECCAP2-ocean/R2-shared-resources/master/data/regions/"
               "RECCAP2_region_masks_all_v20221025.nc")
MEOW_PPOW_URL = ("https://data-gis.unep-wcmc.org/server/rest/services/Bio-geographicalRegions/"
                 "WCMC036_MEOW_PPOW_2007_2012/FeatureServer/0")
RECCAP2_BASINS = ("atlantic", "pacific", "indian", "arctic", "southern")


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
        from .diagnostics import _hdims, area_weights, volume_weights
        from .stats import reduce_groups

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
        from .plotting import plot_regions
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


def _download(url, path, expect_netcdf=False):
    if not os.path.exists(path):
        from .observations import download_file
        print(f"downloading {os.path.basename(path)} -> {os.path.dirname(path)}")
        download_file(url, path, expect_netcdf=expect_netcdf, progress=False)
    return path


def download_reccap2(path=None, url=RECCAP2_URL):
    """Download the RECCAP2-ocean region mask file (if not already there),
    by default to ``<data>/masks/`` (:func:`pypisces.paths.mask_path`)."""
    if path is None:
        from .paths import mask_path
        path = mask_path("reccap2")
    return _download(url, os.fspath(path), expect_netcdf=True)


def _shapefile_in(folder):
    """The ``.shp`` file of ``folder`` (first in alphabetical order), or None."""
    if not os.path.isdir(folder):
        return None
    shps = sorted(f for f in os.listdir(folder) if f.lower().endswith(".shp"))
    return os.path.join(folder, shps[0]) if shps else None


def _feature_types(shp):
    """Counts of the TYPE attribute ("MEOW", "PPOW") of a shapefile; a file
    without TYPE (original WWF/TNC MEOW) counts as MEOW."""
    import collections
    import shapefile
    with shapefile.Reader(os.path.splitext(shp)[0], encodingErrors="replace") as r:
        names = [f[0].upper() for f in r.fields[1:]]
        if "TYPE" not in names:
            return collections.Counter({"MEOW": len(r)})
        k = names.index("TYPE")
        return collections.Counter(str(rec[k]).strip().upper() for rec in r.iterRecords())


def _fetch_wcmc036(url=MEOW_PPOW_URL, page_size=20, timeout=300, simplify=0.01, precision=5, retries=3,
                   verbose=True):
    """All features (GeoJSON dicts, WGS84) of the UNEP-WCMC WCMC036 layer,
    through its ArcGIS REST API, page by page, with a progress line
    (polygons, MB, elapsed time).

    ``simplify``: tolerance (degrees) of the server-side generalisation
    (``maxAllowableOffset``); 0.01° (~1 km) is far below an ORCA cell and
    makes the download many times smaller; None for full resolution.
    ``precision``: decimals kept in the coordinates (5 ≈ 1 m)."""
    import ssl
    import sys
    import time
    from . import observations as _obs
    ctx = None if _obs.CHECK_CERTIFICATE else ssl._create_unverified_context()

    def get(params, label=""):
        q = urllib.parse.urlencode({"where": "1=1", "f": "geojson" if "returnCountOnly" not in params else "json",
                                    **params})
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(f"{url}/query?{q}", timeout=timeout, context=ctx) as r:
                    buf = bytearray()
                    while True:
                        block = r.read(1 << 18)
                        if not block:
                            break
                        buf += block
                        if label:
                            show(label, len(buf))
                    return json.loads(bytes(buf))
            except Exception as err:
                if attempt == retries - 1:
                    raise
                if verbose:
                    print(f"\n  retrying ({type(err).__name__}: {err})", flush=True)
                time.sleep(2 * (attempt + 1))

    t0, done_bytes, done = time.time(), [0], [0]
    total = None

    def show(label, page_bytes):
        if verbose:
            mb = (done_bytes[0] + page_bytes) / 1e6
            frac = done[0] / total if total else 0
            bar = "#" * int(30 * frac) + "-" * (30 - int(30 * frac))
            sys.stdout.write(f"\r  MEOW/PPOW [{bar}] {done[0]}/{total or '?'} polygons, {mb:.1f} MB, "
                             f"{time.time() - t0:.0f} s {label}   ")
            sys.stdout.flush()

    try:
        total = int(get({"returnCountOnly": "true"})["count"])
    except Exception:
        total = None
    geo = {"outFields": "*", "outSR": 4326, "orderByFields": "objectid", "geometryPrecision": precision}
    if simplify:
        geo["maxAllowableOffset"] = simplify
    feats, offset = [], 0
    while True:
        batch = get({**geo, "resultOffset": offset, "resultRecordCount": page_size},
                    label=f"(page {offset // page_size + 1})")
        batch = batch.get("features", [])
        feats += batch
        done[0] = len(feats)
        done_bytes[0] += len(json.dumps(batch)) if batch else 0
        show("", 0)
        if len(batch) < page_size or (total and len(feats) >= total):
            break
        offset += page_size
    if verbose:
        print(f"\n  {len(feats)} polygons downloaded in {time.time() - t0:.0f} s", flush=True)
    return feats


def write_shapefile(path, features):
    """Write GeoJSON-like polygon features (lon/lat WGS84) to an ESRI
    shapefile (``.shp .shx .dbf .prj .cpg``) with pyshp; no GDAL needed.
    Attribute names are cut to the 10 characters allowed by the format."""
    import shapefile
    from pyproj import CRS
    stem = os.path.splitext(os.fspath(path))[0]
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    keys = []
    for f in features:
        for k in (f.get("properties") or {}):
            if k not in keys and not k.lower().startswith("shape_"):
                keys.append(k)
    names, used = {}, set()
    for k in keys:
        n = k[:10]
        i = 1
        while n.upper() in used:
            n = f"{k[:8]}{i:02d}"
            i += 1
        used.add(n.upper())
        names[k] = n

    def numeric(k):
        vals = [(f.get("properties") or {}).get(k) for f in features]
        vals = [v for v in vals if v is not None]
        return bool(vals) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
    num = {k: numeric(k) for k in keys}
    with shapefile.Writer(stem, shapeType=shapefile.POLYGON, encoding="utf-8") as w:
        for k in keys:
            if num[k]:
                isint = all(float(v).is_integer() for f in features
                            if (v := (f.get("properties") or {}).get(k)) is not None)
                w.field(names[k], "N", 18, 0 if isint else 8)
            else:
                w.field(names[k], "C", 254)
        for f in features:
            w.shape(f["geometry"])
            p = f.get("properties") or {}
            w.record(*[p.get(k) if num[k] else ("" if p.get(k) is None else str(p.get(k)).strip()) for k in keys])
    with open(stem + ".prj", "w") as fh:
        fh.write(CRS.from_epsg(4326).to_wkt("WKT1_ESRI"))
    with open(stem + ".cpg", "w") as fh:
        fh.write("UTF-8")
    return stem + ".shp"


def find_meow_ppow(verbose=True):
    """The MEOW/PPOW shapefile already on disk, without any download, or None.

    Looks in ``<data>/masks/meow_ppow/`` (any file name). Files left by
    earlier pypisces versions are moved there: a shapefile in ``masks/meow/``
    or ``masks/ppow/`` holding both MEOW and PPOW features, or the combined
    ``masks/meow_ppow.geojson`` (converted to a shapefile)."""
    from .paths import mask_path, masks_dir
    folder = os.path.dirname(mask_path("meow_ppow"))
    found = _shapefile_in(folder)
    if found:
        return found
    empty = masks_dir("ppow", create=False)            # empty folder left by pypisces 0.22
    if os.path.isdir(empty) and not os.listdir(empty):
        os.rmdir(empty)
    for old in ("meow", "ppow"):                        # pypisces <= 0.22 layout
        d = masks_dir(old, create=False)
        shp = _shapefile_in(d)
        n = _feature_types(shp) if shp else {}
        if shp and ({"MEOW", "PPOW"} <= set(n) or sum(n.values()) > 232):   # 269 = 232 MEOW + 37 PPOW
            stem = os.path.splitext(os.path.basename(shp))[0]
            for f in os.listdir(d):
                if os.path.splitext(f)[0] == stem:
                    os.replace(os.path.join(d, f), os.path.join(folder, f))
            if verbose:
                print(f"MEOW/PPOW shapefile moved from masks/{old}/ to masks/meow_ppow/")
            return os.path.join(folder, os.path.basename(shp))
    legacy = masks_dir("meow_ppow.geojson", create=False)
    if os.path.exists(legacy):
        with open(legacy) as fh:
            feats = json.load(fh)["features"]
        out = write_shapefile(mask_path("meow_ppow"), feats)
        os.remove(legacy)
        if verbose:
            print("masks/meow_ppow.geojson converted to masks/meow_ppow/ (shapefile)")
        return out
    return None


def download_meow_ppow(url=MEOW_PPOW_URL, page_size=20, timeout=300, verbose=True, simplify=0.01):
    """MEOW + PPOW shapefile (UNEP-WCMC WCMC036, 269 features: 232 MEOW
    coastal ecoregions and 37 PPOW pelagic provinces, attribute TYPE) in
    ``<data>/masks/meow_ppow/``. The data folder is checked first
    (:func:`find_meow_ppow`); the layer is downloaded only if no shapefile is
    there, with a progress line. ``simplify`` (degrees, default 0.01 ≈ 1 km,
    far below an ORCA cell) generalises the polygons on the server, which
    makes the download many times smaller; None for full resolution. Returns
    the ``.shp`` path. Check the UNEP-WCMC General Data License before
    redistributing."""
    from .paths import mask_path
    from .observations import DownloadError
    found = find_meow_ppow(verbose=verbose)
    if found:
        return found
    folder = os.path.dirname(mask_path("meow_ppow"))
    if verbose:
        print(f"downloading UNEP-WCMC MEOW/PPOW (WCMC036, 269 polygons) -> {folder}"
              + (f" (simplified to {simplify}°)" if simplify else " (full resolution)"), flush=True)
    try:
        feats = _fetch_wcmc036(url, page_size, timeout, simplify=simplify, verbose=verbose)
    except Exception as err:
        from .paths import masks_dir
        meow_only = _shapefile_in(masks_dir("meow", create=False))
        if meow_only:                                   # MEOW-only shapefile of an earlier version
            if verbose:
                print(f"UNEP-WCMC unreachable: using {meow_only} (MEOW only, no PPOW provinces)")
            return meow_only
        raise DownloadError(f"UNEP-WCMC server unreachable ({err}). Copy the MEOW/PPOW shapefile "
                            f"(.shp, .shx, .dbf, .prj) into {folder}") from err
    out = write_shapefile(mask_path("meow_ppow"), feats)
    if verbose:
        print(f"  saved {out}", flush=True)
    return out


def mask_status():
    """Table of the region masks: name, file, ``present`` / ``to download``
    and content, read from the data folder without downloading anything."""
    import pandas as pd
    from .paths import mask_path
    rows = []
    for name, what in (("wwf_arctic", "WWF Arctic ecoregions (custom, versioned)"),
                       ("reccap2", "RECCAP2-ocean regions (netCDF)"),
                       ("meow_ppow", "MEOW coastal ecoregions + PPOW pelagic provinces (shapefile)")):
        path = find_meow_ppow(verbose=False) if name == "meow_ppow" else mask_path(name, create=False)
        present = bool(path) and os.path.exists(path)
        if name == "meow_ppow" and present:
            n = _feature_types(path)
            what += f": {n.get('MEOW', 0)} MEOW + {n.get('PPOW', 0)} PPOW"
        rows.append({"mask": name, "file": path or os.path.dirname(mask_path(name, create=False)),
                     "status": "present" if present else "to download", "content": what})
    return pd.DataFrame(rows).set_index("mask")


def download_masks(verbose=True):
    """The region masks, checking the data folder first and downloading only
    those missing (nothing is downloaded when all are there):

    * ``wwf_arctic``: WWF Arctic marine ecoregions (central basins included),
      part of the repository (``masks/WWF_Arctic.geojson``);
    * ``reccap2``: RECCAP2-ocean regions, netCDF (``masks/RECCAP2_...nc``);
    * ``meow_ppow``: one shapefile with the MEOW coastal ecoregions and the
      PPOW pelagic provinces (``masks/meow_ppow/``); :func:`meow_masks` and
      :func:`ppow_masks` select each.

    If a server is unreachable (HPC node...), a one-line message is printed
    and the entry is None. Returns ``{name: path or None}``."""
    from .paths import mask_path
    out = {"wwf_arctic": mask_path("wwf_arctic", create=False)}
    for key, func in (("reccap2", download_reccap2), ("meow_ppow", lambda: download_meow_ppow(verbose=verbose))):
        try:
            out[key] = func()
        except Exception as err:
            out[key] = None
            if verbose:
                print(f"{key} mask not available ({err}); continuing without it")
    return out


def _reccap2_names(da, var):
    s = da.attrs.get("region_names", da.attrs.get("region_name"))
    names = _parse_names(s) if s else {}
    for c in np.unique(da.values):
        if c > 0 and int(c) not in names:
            names[int(c)] = f"{var.capitalize()} {int(c)}"
    return names


def reccap2_masks(path=None, target=None, variables=("open_ocean",) + RECCAP2_BASINS + ("coast",), fill_coast=True,
                  names=None):
    """RECCAP2-ocean masks mapped on ``target`` (ORCAGrid or regular grid).

    Returns a dict of :class:`RegionMask`:

    * ``open_ocean``: 1 Atlantic, 2 Pacific, 3 Indian, 4 Arctic, 5 Southern
    * ``atlantic``, ``pacific``, ``indian``, ``arctic``, ``southern``:
      Fay & McKinley (2014) biomes of each basin (names from the file
      attributes, e.g. "NA SPSS", "PEQU-E", "SO ICE"...)
    * ``coast``: coastal-ocean flag (overlaps the open-ocean regions).

    The v20221025 file carries no names for the 10 Arctic sub-regions: they
    are called "Arctic 1" ... "Arctic 10" unless given in ``names``, e.g.
    ``names={"arctic": {1: "...", ...}}``.
    """
    _need_target(target)
    if path is None:
        path = download_reccap2()
    ds = xr.open_dataset(path)
    out = {}
    for var in variables:
        da = ds[var].load()
        nm = _reccap2_names(da, var) if var != "coast" else {1: "coast"}
        if names and var in names:
            nm.update(names[var])
        out[var] = RegionMask.from_regular(da, target, names=nm, name=f"reccap2_{var}",
                                           fill_coast=fill_coast and var != "coast")
    return out


def reccap2_subregions(path=None, target=None, fill_coast=True, names=None):
    """All RECCAP2 biomes of the five basins in a single RegionMask, with
    names like "Atlantic/NA SPSS", "Pacific/PEQU-E", "Southern/SO ICE".
    ``path=None``: the file in ``<data>/masks/`` (downloaded once)."""
    _need_target(target)
    if path is None:
        path = download_reccap2()
    ds = xr.open_dataset(path)
    codes = xr.zeros_like(ds["open_ocean"], dtype="int32")
    nm, off = {}, 0
    for var in RECCAP2_BASINS:
        da = ds[var].fillna(0).astype("int32")
        sub = _reccap2_names(da, var)
        if names and var in names:
            sub.update(names[var])
        codes = xr.where(da > 0, da + off, codes)
        nm.update({c + off: f"{var.capitalize()}/{n}" for c, n in sub.items()})
        off += max(sub) if sub else 0
    codes.name = "reccap2_subregions"
    return RegionMask.from_regular(codes, target, names=nm, name="reccap2_subregions", fill_coast=fill_coast)


# ---------------------------------------------------------------- MEOW/PPOW
def read_polygons(source, layer=None, crs=None):
    """Read polygons and attributes, in lon/lat WGS84.

    GeoJSON needs no extra dependency; shapefiles / GeoPackages use geopandas.
    Projected files are reprojected (``crs=`` gives their CRS when the file
    does not). Returns ``(geometries, list of property dicts with lower-case
    keys)``. For polygons that contain a pole or cross the dateline, prefer
    :func:`read_polygons_native` + ``RegionMask.from_polygons(..., crs=...)``.
    """
    geoms, props, native = read_polygons_native(source, crs=crs, layer=layer)
    if native is not None:
        import shapely
        from pyproj import Transformer
        t = Transformer.from_crs(native, "EPSG:4326", always_xy=True)
        geoms = [None if g is None else shapely.transform(g, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))
                 for g in geoms]
    return geoms, props


def _geojson_crs(fc):
    """CRS declared in a GeoJSON ``crs`` member, if it is a usable coordinate system."""
    name = ((fc.get("crs") or {}).get("properties") or {}).get("name")
    if not name or "CRS84" in name or name.endswith(("EPSG::4326", "EPSG:4326")):
        return None
    try:
        from pyproj import CRS
        c = CRS.from_user_input(name)
    except Exception:
        return "unknown"
    if c.is_geographic:
        return None
    # only a projected (map) CRS can describe planar polygon coordinates: e.g.
    # "EPSG::9001" is meant as the metre unit but resolves to the IGS97
    # geocentric frame, which would silently mirror the hemispheres
    return c.to_wkt() if c.is_projected else "unknown"


def _read_shapefile_pyshp(source, crs=None):
    """Shapefile reader without GDAL (pyshp): (geometries, properties, crs)."""
    import shapefile
    import shapely.geometry
    stem = os.path.splitext(os.fspath(source))[0]
    enc = "utf-8"
    if os.path.exists(stem + ".cpg"):
        with open(stem + ".cpg") as fh:
            enc = fh.read().strip() or enc
    with shapefile.Reader(stem, encoding=enc, encodingErrors="replace") as r:
        geoms = [None if sh.shapeType == shapefile.NULL else shapely.geometry.shape(sh.__geo_interface__)
                 for sh in r.iterShapes()]
        props = [{k.lower(): v for k, v in rec.as_dict().items()} for rec in r.iterRecords()]
    if crs is None and os.path.exists(stem + ".prj"):
        from pyproj import CRS
        with open(stem + ".prj") as fh:
            c = CRS.from_user_input(fh.read())
        crs = None if c.is_geographic else c.to_wkt()
    return geoms, props, crs


def read_polygons_native(source, crs=None, layer=None):
    """Read polygons keeping their native coordinates.

    Returns ``(geometries, properties, crs)`` where ``crs`` is None for
    lon/lat data. For projected GeoJSON files, the CRS is taken from
    ``crs=`` (any pyproj input), else from the file's ``crs`` member; a file
    with projected coordinates and no usable CRS raises an error asking for
    ``crs=``. Use the result with ``RegionMask.from_polygons(..., crs=crs)``,
    which tests points in the native plane (exact near the pole/dateline).
    """
    import shapely.geometry

    if str(source).lower().endswith((".json", ".geojson")):
        with open(source) as f:
            fc = json.load(f)
        geoms = [shapely.geometry.shape(ft["geometry"]) if ft.get("geometry") else None for ft in fc["features"]]
        props = [{k.lower(): v for k, v in (ft.get("properties") or {}).items()} for ft in fc["features"]]
        if crs is None:
            declared = _geojson_crs(fc)
            b = np.array([g.bounds for g in geoms if g is not None])
            projected = b.size and (np.abs(b[:, [0, 2]]).max() > 360 or np.abs(b[:, [1, 3]]).max() > 90)
            if projected:
                if declared in (None, "unknown"):
                    raise ValueError(
                        f"{source}: projected coordinates (metres) without a usable CRS "
                        f"({(fc.get('crs') or {}).get('properties', {}).get('name', 'none')}); pass crs=..., "
                        "e.g. crs=pypisces.regions.WWF_ARCTIC_CRS for the WWF Arctic marine ecoregions")
                crs = declared
        return geoms, props, crs
    try:
        import geopandas as gpd
    except ImportError as err:
        if str(source).lower().endswith(".shp"):
            return _read_shapefile_pyshp(source, crs)
        raise ImportError("reading GeoPackages needs geopandas (shapefiles and GeoJSON do not)") from err
    gdf = gpd.read_file(source, layer=layer)
    if crs is not None:
        gdf = gdf.set_crs(crs, allow_override=True)
    out_crs = None if gdf.crs is None or gdf.crs.is_geographic else gdf.crs.to_wkt()
    props = [{k.lower(): v for k, v in row.items()} for row in gdf.drop(columns="geometry").to_dict("records")]
    return list(gdf.geometry.values), props, out_crs


#: Projection of the WWF Arctic marine ecoregions GeoJSON (``WWF_Arctic.geojson``,
#: 27 regions with ``name``/``Unique_ID``/``Realm``). The file declares
#: "EPSG::9001" (the metre unit, not a coordinate system); this north-polar
#: Lambert azimuthal equal-area projection centred on 90°W was identified by
#: fitting the georeferencing to the real land/sea mask and to the matching
#: MEOW ecoregions. Override with ``crs=`` if your copy differs.
WWF_ARCTIC_CRS = "+proj=laea +lat_0=90 +lon_0=-90 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"


def wwf_arctic_masks(source=None, target=None, crs=None, name_field="name", fill_coast="coast", max_dist_km=None,
                     select=None, merge=None, realm="Marine"):
    """WWF Arctic marine ecoregions (Arctic-only version including the
    central Arctic basins) on ``target`` (ORCAGrid or regular grid).

    The 27 regions cover the whole Arctic Ocean: shelf ecoregions (Barents,
    Kara, Laptev, East Siberian, Chukchi, Beaufort Seas, Canadian
    Archipelago, Hudson, Baffin, Greenland and Iceland shelves...) plus the
    deep basins and gateways absent from MEOW: "Arctic Ocean -- Atlantic
    Basin", "Arctic Ocean -- Pacific Basin", "Fram Strait", "Norwegian Sea",
    "Labrador Sea Basin", "Western Bering Sea".

    Parameters
    ----------
    source : GeoJSON (or shapefile) of the regions.
    crs : projection of the coordinates; default: the file's declared CRS if
        usable, else :data:`WWF_ARCTIC_CRS`.
    fill_coast : "coast" (default) assigns model ocean cells next to land
        that fall outside every polygon (coarse coastline) to the nearest
        region; True fills all such cells within ``max_dist_km``; False none.
    select : callable(properties) -> bool, extra filter.
    merge : optional ``{new_name: [region names]}`` to group regions, e.g.
        ``{"Central Arctic Ocean": ["Arctic Ocean -- Atlantic Basin",
        "Arctic Ocean -- Pacific Basin"]}`` (see :meth:`RegionMask.merge`).
    realm : keep features of this ``Realm`` attribute ("Marine"); None for all.

    ``source`` defaults to ``<data>/masks/WWF_Arctic.geojson``, shipped
    with the repository (:func:`pypisces.paths.mask_path`).
    """
    _need_target(target)
    if source is None:
        from .paths import mask_path
        source = mask_path("wwf_arctic", create=False)
        if not os.path.exists(source):
            raise FileNotFoundError(f"WWF Arctic regions not found: {source} (part of the pypisces repository)")
    try:
        geoms, props, file_crs = read_polygons_native(source, crs=crs)
    except ValueError:
        geoms, props, file_crs = read_polygons_native(source, crs=WWF_ARCTIC_CRS)
    keep_g, labels = [], []
    for g, p in zip(geoms, props):
        if realm is not None and "realm" in p and str(p["realm"]).strip().lower() != realm.lower():
            continue
        if select is not None and not select(p):
            continue
        lab = _prop(p, (name_field.lower(), "name", "ecoregion"))
        if lab:
            keep_g.append(g)
            labels.append(lab)
    rm = RegionMask.from_polygons(keep_g, labels, target, name="wwf_arctic", fill_coast=fill_coast,
                                  max_dist_km=max_dist_km, crs=file_crs)
    srt = sorted(rm.names.items(), key=lambda kv: kv[1])          # alphabetical codes
    lut = np.zeros(max(rm.names) + 1 if rm.names else 1, "int32")
    for new, (old, _) in enumerate(srt):
        lut[old] = new + 1
    rm = RegionMask(rm.codes.copy(data=lut[rm.codes.values]), {k + 1: n for k, (_, n) in enumerate(srt)},
                    "wwf_arctic", ocean=rm.ocean)
    return rm.merge(merge) if merge else rm


_MEOW_LEVELS = {"ecoregion": ("ecoregion",), "province": ("provinc", "province"), "provinc": ("provinc", "province"),
                "realm": ("realm",), "biome": ("biome",), "type": ("type",)}


def _prop(p, names):
    for n in names:
        v = p.get(n)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def meow_ppow_masks(source=None, target=None, level="province", kind=None, fill_coast=None, max_dist_km=None,
                    offshore_km=None,
                    select=None, realm=None, province=None, name=None):
    """MEOW/PPOW regions on ``target`` (ORCAGrid or regular grid).

    Parameters
    ----------
    source : path (shapefile, GeoJSON, GeoPackage) or a list of them (read
        together). Default: the MEOW/PPOW shapefile of
        ``<data>/masks/meow_ppow/`` (:func:`download_meow_ppow`, downloaded
        once if missing).
    level : "ecoregion", "province", "realm", "biome" or "type"
        Attribute used to group polygons. MEOW features have no biome (they
        are labelled "MEOW shelf"); PPOW features without an ecoregion name
        use their province name.
    kind : None, "MEOW" or "PPOW"
        Keep only coastal ecoregions (MEOW, shelf to 200 m) or pelagic
        provinces (PPOW).
    fill_coast : bool
        Assign model ocean cells lying just outside every polygon (coarse
        model coastline) to the nearest region. Default: True unless
        ``kind="MEOW"`` (filling would extend the shelf regions offshore).
    select : callable(props) -> bool, optional
        Extra feature filter on the (lower-case) attributes.
    realm, province : str or list, optional
        Keep only these realms / provinces, e.g. ``realm="Arctic"`` (MEOW
        Arctic realm: 19 ecoregions).

    Works with the UNEP-WCMC MEOW/PPOW layer and with the original WWF/TNC
    MEOW shapefile (``meow_ecos.shp`` / ``Marine_Ecoregions_Of_the_World__MEOW_.shp``:
    no TYPE field, PROVINCE instead of PROVINC; any CRS, reprojected to WGS84).
    Note that MEOW polygons extend ~200 nautical miles offshore (and inland):
    deep basins beyond that (e.g. the central Arctic Ocean) belong to no
    ecoregion.
    """
    _need_target(target)
    if source is None or str(source).lower() in ("meow", "ppow", "meow_ppow", "wwf", "meow_wwf"):
        source = download_meow_ppow()
    sources = [source] if isinstance(source, (str, os.PathLike)) else list(source)
    if len(sources) == 1:
        geoms, props, native_crs = read_polygons_native(sources[0])
    else:                                               # several files: read together, in lon/lat
        geoms, props, native_crs = [], [], None
        for x in sources:
            g, pr = read_polygons(x)
            geoms += g
            props += pr
    fields = _MEOW_LEVELS[level]
    realms = None if realm is None else {r.lower() for r in ([realm] if isinstance(realm, str) else realm)}
    provs = None if province is None else {r.lower() for r in ([province] if isinstance(province, str) else province)}
    keep_g, labels = [], []
    for g, p in zip(geoms, props):
        typ = _prop(p, ("type",)) or ("MEOW" if "eco_code" in p or "ecoregion" in p and "type" not in p else "")
        if kind is not None and typ.upper() != kind.upper():
            continue
        if realms is not None and _prop(p, ("realm",)).lower() not in realms:
            continue
        if provs is not None and _prop(p, ("provinc", "province")).lower() not in provs:
            continue
        if select is not None and not select(p):
            continue
        lab = _prop(p, fields)
        if not lab and fields == ("biome",):
            lab = "MEOW shelf" if typ.upper() == "MEOW" else ""
        if not lab and fields == ("ecoregion",):
            lab = _prop(p, ("provinc", "province"))
        if lab:
            keep_g.append(g)
            labels.append(lab)
    order = range(len(labels))
    if fill_coast is None:
        fill_coast = kind is None or kind.upper() != "MEOW"
    name = f"{(name or kind or 'meow_ppow').lower()}_{level}" + (f"_{'_'.join(sorted(realms))}" if realms else "")
    name = name.replace(" ", "_")
    rm = RegionMask.from_polygons([keep_g[k] for k in order], [labels[k] for k in order], target, name=name,
                                  fill_coast=fill_coast, max_dist_km=max_dist_km, crs=native_crs,
                                  offshore_km=offshore_km)
    # codes in alphabetical order of names for readability
    srt = sorted(rm.names.items(), key=lambda kv: kv[1])
    remap = {old: new + 1 for new, (old, _) in enumerate(srt)}
    lut = np.zeros(max(rm.names) + 1 if rm.names else 1, "int32")
    for old, new in remap.items():
        lut[old] = new
    codes = rm.codes.copy(data=lut[rm.codes.values])
    return RegionMask(codes, {remap[o]: n for o, n in srt}, name, ocean=rm.ocean)


#: MEOW ecoregions extend 200 nautical miles offshore (Spalding et al. 2007)
MEOW_OFFSHORE_KM = 370.4


def meow_masks(target=None, level="ecoregion", realm=None, province=None, path=None, offshore_km=MEOW_OFFSHORE_KM,
               **kw):
    """MEOW coastal regions (Spalding et al. 2007; TYPE = "MEOW" features of
    the MEOW/PPOW shapefile) on ``target``: ``level`` = "ecoregion" (232),
    "province" (62) or "realm" (12). See :func:`meow_ppow_masks`.

    In the UNEP-WCMC layer the MEOW polygons stop at the shelf edge (the PPOW
    provinces cover the ocean beyond), so on a 1-2° grid only a thin coastal
    fringe falls inside them. As in the original definition of MEOW (200
    nautical miles offshore), ocean cells within ``offshore_km`` (default
    370 km) of the coast take the nearest ecoregion. ``offshore_km=0`` keeps
    only the cells inside the polygons."""
    kw.setdefault("fill_coast", False)
    kw["offshore_km"] = offshore_km
    kw.setdefault("name", "meow")
    return meow_ppow_masks(path, target, level=level, kind="MEOW", realm=realm, province=province, **kw)


def ppow_masks(target=None, level="province", realm=None, path=None, **kw):
    """PPOW pelagic regions (Spalding et al. 2012; TYPE = "PPOW" features of
    the MEOW/PPOW shapefile) on ``target``: ``level`` = "province" (37),
    "realm" (4) or "biome" (7). See :func:`meow_ppow_masks`."""
    kw.setdefault("fill_coast", True)
    kw.setdefault("name", "ppow")
    return meow_ppow_masks(path, target, level=level, kind="PPOW", realm=realm, **kw)
