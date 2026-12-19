"""WWF Arctic marine ecoregions."""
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
from .polygons import _prop, read_polygons_native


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
        from ..paths import mask_path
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
