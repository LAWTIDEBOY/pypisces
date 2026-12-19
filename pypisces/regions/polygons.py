"""Reading and writing polygon files (GeoJSON, shapefile, GeoPackage) without geopandas."""
from __future__ import annotations
import json
import os
import urllib.parse
import urllib.request
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from ..grid import EARTH_RADIUS_KM, ORCAGrid, lonlat_to_xyz, wrap_lon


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


def _prop(p, names):
    for n in names:
        v = p.get(n)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""
