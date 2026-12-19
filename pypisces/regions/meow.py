"""MEOW (marine ecoregions) and PPOW (pelagic provinces) masks."""
from __future__ import annotations
import json
import os
import urllib.parse
import urllib.request
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from ..grid import EARTH_RADIUS_KM, ORCAGrid, lonlat_to_xyz, wrap_lon
from .core import RegionMask, _need_target
from .polygons import _prop, read_polygons, read_polygons_native
from .download import download_meow_ppow


_MEOW_LEVELS = {"ecoregion": ("ecoregion",), "province": ("provinc", "province"), "provinc": ("provinc", "province"),
                "realm": ("realm",), "biome": ("biome",), "type": ("type",)}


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
