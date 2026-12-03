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
  4 realms, 7 biomes), both from the UNEP-WCMC dataset WCMC036, saved as
  two separate shapefiles, ``<data>/masks/meow/`` and ``<data>/masks/ppow/``.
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
#: UNEP-WCMC WCMC036 layer (MEOW + PPOW features, TYPE = "MEOW" / "PPOW"): the
#: single source of both masks, split into two shapefiles when downloaded.
#: Fallback for MEOW only, if the UNEP-WCMC server is unreachable: the WWF/TNC
#: Marine Ecoregions of the World shapefile (Spalding et al. 2007), official
#: zip linked from the WWF publication page
#: (worldwildlife.org/publications/marine-ecoregions-of-the-world-...):
#: ``MEOW/meow_ecos.{shp,shx,dbf,prj}``, unpacked into ``<data>/masks/meow/``.
MEOW_WWF_URL = "https://c402277.ssl.cf1.rackcdn.com/publications/351/files/original/MEOW_FINAL.zip"
RECCAP2_BASINS = ("atlantic", "pacific", "indian", "arctic", "southern")


# ----------------------------------------------------------------- targets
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
    def from_polygons(cls, geometries, labels, target, name="regions", fill_coast=False, max_dist_km=None, crs=None):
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
            lon180, lon360 = wrap_lon(lon, -180), wrap_lon(lon, 0)
        for geom, lab in zip(geometries, labels):
            if geom is None or geom.is_empty:
                continue
            minx, miny, maxx, maxy = geom.bounds
            if crs is not None:
                xs, ys = px, py
            else:
                xs, ys = (lon360 if maxx > 180 else lon180), lat
            with np.errstate(invalid="ignore"):
                sel = (out == 0) & valid & (xs >= minx) & (xs <= maxx) & (ys >= miny) & (ys <= maxy)
            if not sel.any():
                continue
            shapely.prepare(geom)
            inside = shapely.contains_xy(geom, xs[sel], ys[sel]) | shapely.intersects_xy(geom, xs[sel], ys[sel])
            idx = np.flatnonzero(sel)[inside]
            out.flat[idx] = code_of[lab]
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
        """Mask ``da`` outside the selected region(s) (NaN)."""
        return da.where(self.mask(*keys))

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


def _shapefile_in(folder, default=None):
    """A ``.shp`` file of ``folder`` (``default`` name preferred), or None."""
    if not os.path.isdir(folder):
        return None
    shps = sorted(f for f in os.listdir(folder) if f.lower().endswith(".shp"))
    if not shps:
        return None
    return os.path.join(folder, default if default in shps else shps[0])


def _fetch_wcmc036(url=MEOW_PPOW_URL, page_size=50, timeout=120):
    """All features (GeoJSON dicts, WGS84) of the UNEP-WCMC WCMC036 layer,
    through its ArcGIS REST API (paginated)."""
    import ssl
    from . import observations as _obs
    ctx = None if _obs.CHECK_CERTIFICATE else ssl._create_unverified_context()
    feats, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"where": "1=1", "outFields": "*", "outSR": 4326, "f": "geojson",
                                    "resultOffset": offset, "resultRecordCount": page_size,
                                    "orderByFields": "objectid"})
        with urllib.request.urlopen(f"{url}/query?{q}", timeout=timeout, context=ctx) as r:
            batch = json.load(r).get("features", [])
        feats += batch
        if len(batch) < page_size:
            break
        offset += page_size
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
    with shapefile.Writer(stem, shapeType=shapefile.POLYGON, encoding="utf-8") as w:
        for k in keys:
            if numeric(k):
                isint = all(float(v).is_integer() for f in features
                            if (v := (f.get("properties") or {}).get(k)) is not None)
                w.field(names[k], "N", 18, 0 if isint else 8)
            else:
                w.field(names[k], "C", 254)
        for f in features:
            w.shape(f["geometry"])
            p = f.get("properties") or {}
            w.record(*[p.get(k) if numeric(k) else ("" if p.get(k) is None else str(p.get(k)).strip()) for k in keys])
    with open(stem + ".prj", "w") as fh:
        fh.write(CRS.from_epsg(4326).to_wkt("WKT1_ESRI"))
    with open(stem + ".cpg", "w") as fh:
        fh.write("UTF-8")
    return stem + ".shp"


def download_meow_ppow(meow=True, ppow=True, url=MEOW_PPOW_URL, page_size=50, timeout=120):
    """Download the UNEP-WCMC WCMC036 layer once and save it as two separate
    shapefiles: MEOW coastal ecoregions in ``<data>/masks/meow/`` and PPOW
    pelagic provinces in ``<data>/masks/ppow/`` (features split on their
    ``TYPE`` attribute). A shapefile already in either folder is kept as is
    (whatever its name) and that half is not written again. Returns
    ``{"meow": path, "ppow": path}``. Check the UNEP-WCMC General Data
    License before redistributing."""
    from .paths import mask_path, masks_dir
    wanted = [k for k, on in (("meow", meow), ("ppow", ppow)) if on]
    out = {k: _shapefile_in(os.path.dirname(mask_path(k)), os.path.basename(mask_path(k))) for k in wanted}
    need = [k for k in wanted if out[k] is None]
    legacy = masks_dir("meow_ppow.geojson", create=False)   # combined GeoJSON of pypisces <= 0.21
    if need:
        if os.path.exists(legacy):
            with open(legacy) as fh:
                feats = json.load(fh)["features"]
        else:
            print(f"downloading UNEP-WCMC MEOW/PPOW (WCMC036) -> {masks_dir()}/{{{','.join(need)}}}/")
            feats = _fetch_wcmc036(url, page_size, timeout)
        for k in need:
            sel = [f for f in feats if str((f.get("properties") or {}).get("TYPE", "")).strip().upper() == k.upper()]
            if not sel:
                raise ValueError(f"no {k.upper()} feature (attribute TYPE) in the UNEP-WCMC layer")
            out[k] = write_shapefile(mask_path(k), sel)
    if os.path.exists(legacy) and all(_shapefile_in(os.path.dirname(mask_path(k))) for k in ("meow", "ppow")):
        os.remove(legacy)                              # now stored as meow/ and ppow/
    return out


def download_meow(url=MEOW_PPOW_URL):
    """MEOW coastal ecoregions shapefile in ``<data>/masks/meow/`` (a
    shapefile already there is used as is), downloaded once from UNEP-WCMC
    (:func:`download_meow_ppow`). If that server is unreachable, the WWF/TNC
    zip (:data:`MEOW_WWF_URL`) is tried. Returns the ``.shp`` path."""
    try:
        return download_meow_ppow(ppow=False, url=url)["meow"]
    except Exception as err:
        return _meow_wwf_fallback(err)


def _meow_wwf_fallback(first):
    """MEOW from the WWF/TNC zip, after the UNEP-WCMC download failed with ``first``."""
    from .paths import mask_path
    from .observations import download_file, DownloadError
    folder = os.path.dirname(mask_path("meow"))
    print(f"UNEP-WCMC unreachable ({type(first).__name__}); downloading MEOW_FINAL.zip (WWF) -> {folder}")
    try:
        download_file(MEOW_WWF_URL, os.path.join(folder, "MEOW_FINAL.zip"), expect_netcdf=False, progress=False)
    except Exception as err:
        raise DownloadError(f"MEOW shapefile could not be downloaded (UNEP-WCMC: {first}; WWF: {err}). "
                            f"Copy the shapefile (.shp, .shx, .dbf, .prj) into {folder}") from err
    found = _shapefile_in(folder)
    if not found:
        raise DownloadError(f"no .shp file in the WWF archive; copy the MEOW shapefile into {folder}")
    return found


def download_ppow(url=MEOW_PPOW_URL):
    """PPOW pelagic provinces shapefile in ``<data>/masks/ppow/`` (a
    shapefile already there is used as is), downloaded once from UNEP-WCMC
    (:func:`download_meow_ppow`). Returns the ``.shp`` path."""
    from .paths import mask_path
    from .observations import DownloadError
    try:
        return download_meow_ppow(meow=False, url=url)["ppow"]
    except Exception as err:
        folder = os.path.dirname(mask_path("ppow"))
        raise DownloadError(f"PPOW shapefile could not be downloaded from UNEP-WCMC ({err}). "
                            f"Copy the shapefile (.shp, .shx, .dbf, .prj) into {folder}") from err


def download_masks(verbose=True):
    """The four region masks, downloading once those not shipped with
    pypisces (files already present are not downloaded again):

    * ``wwf_arctic``: WWF Arctic marine ecoregions (central basins included),
      part of the repository (``masks/WWF_Arctic.geojson``);
    * ``reccap2``: RECCAP2-ocean regions, netCDF (``masks/RECCAP2_...nc``);
    * ``meow``: MEOW coastal ecoregions, provinces, realms (``masks/meow/``);
    * ``ppow``: PPOW pelagic provinces, realms, biomes (``masks/ppow/``).

    MEOW and PPOW come from the same UNEP-WCMC download, kept as two
    shapefiles. If a server is unreachable (HPC node...), a one-line message
    is printed and the entry is None. Returns ``{name: path or None}``."""
    from .paths import mask_path
    out = {"wwf_arctic": mask_path("wwf_arctic", create=False), "reccap2": download_reccap2()}
    try:
        out.update(download_meow_ppow())               # one UNEP-WCMC download for both
        return out
    except Exception as err:
        first = err
    for key in ("meow", "ppow"):
        out[key] = _shapefile_in(os.path.dirname(mask_path(key)))
    if out["meow"] is None:                            # MEOW: WWF/TNC zip as fallback
        try:
            out["meow"] = _meow_wwf_fallback(first)
        except Exception as err:
            if verbose:
                print(f"MEOW mask not available ({err}); continuing without it")
    if out["ppow"] is None and verbose:
        print(f"PPOW mask not available: UNEP-WCMC unreachable ({first}). Copy the shapefile "
              f"(.shp, .shx, .dbf, .prj) into {os.path.dirname(mask_path('ppow'))}; continuing without it")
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
                    select=None, realm=None, province=None, name=None):
    """MEOW/PPOW regions on ``target`` (ORCAGrid or regular grid).

    Parameters
    ----------
    source : ``"meow"``, ``"ppow"``, a path (shapefile, GeoJSON,
        GeoPackage) or a list of them (read together). ``"meow"`` and
        ``"ppow"`` are the shapefiles of ``<data>/masks/meow/`` and
        ``<data>/masks/ppow/``, downloaded once (:func:`download_meow_ppow`).
        Default: ``"meow"`` for ``kind="MEOW"``, ``"ppow"`` for
        ``kind="PPOW"``, both otherwise.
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

    Works with the UNEP-WCMC MEOW and PPOW shapefiles and with the original WWF/TNC
    MEOW shapefile (``meow_ecos.shp`` / ``Marine_Ecoregions_Of_the_World__MEOW_.shp``:
    no TYPE field, PROVINCE instead of PROVINC; any CRS, reprojected to WGS84).
    Note that MEOW polygons extend ~200 nautical miles offshore (and inland):
    deep basins beyond that (e.g. the central Arctic Ocean) belong to no
    ecoregion.
    """
    _need_target(target)
    if source is None:
        source = {"MEOW": "meow", "PPOW": "ppow"}.get(str(kind).upper(), ["meow", "ppow"])
    sources = [source] if isinstance(source, (str, os.PathLike)) else list(source)
    sources = [download_meow() if str(x).lower() in ("meow", "wwf", "meow_wwf") else
               download_ppow() if str(x).lower() == "ppow" else x for x in sources]
    if len(sources) == 1:
        geoms, props, native_crs = read_polygons_native(sources[0])
    else:                                               # e.g. MEOW + PPOW: read together, in lon/lat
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
                                  fill_coast=fill_coast, max_dist_km=max_dist_km, crs=native_crs)
    # codes in alphabetical order of names for readability
    srt = sorted(rm.names.items(), key=lambda kv: kv[1])
    remap = {old: new + 1 for new, (old, _) in enumerate(srt)}
    lut = np.zeros(max(rm.names) + 1 if rm.names else 1, "int32")
    for old, new in remap.items():
        lut[old] = new
    codes = rm.codes.copy(data=lut[rm.codes.values])
    return RegionMask(codes, {remap[o]: n for o, n in srt}, name, ocean=rm.ocean)


def meow_masks(target=None, level="ecoregion", realm=None, province=None, path="meow", **kw):
    """MEOW coastal regions (Spalding et al. 2007) on ``target``, from the
    shapefile in ``<data>/masks/meow/``: ``level`` = "ecoregion" (232),
    "province" (62) or "realm" (12). See :func:`meow_ppow_masks`."""
    kw.setdefault("fill_coast", False)
    kw.setdefault("name", "meow")
    return meow_ppow_masks(path, target, level=level, realm=realm, province=province, **kw)


def ppow_masks(target=None, level="province", realm=None, path="ppow", **kw):
    """PPOW pelagic regions (Spalding et al. 2012) on ``target``, from the
    shapefile in ``<data>/masks/ppow/``: ``level`` = "province" (37),
    "realm" (4) or "biome" (7). See :func:`meow_ppow_masks`."""
    kw.setdefault("fill_coast", True)
    kw.setdefault("name", "ppow")
    return meow_ppow_masks(path, target, level=level, realm=realm, **kw)
