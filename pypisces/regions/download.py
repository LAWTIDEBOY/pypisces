"""Downloading the RECCAP2 masks and the MEOW/PPOW shapefile, status of the mask files."""
from __future__ import annotations
import json
import os
import urllib.parse
import urllib.request
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from ..grid import EARTH_RADIUS_KM, ORCAGrid, lonlat_to_xyz, wrap_lon
from .polygons import _feature_types, _shapefile_in, write_shapefile

RECCAP2_URL = ("https://raw.githubusercontent.com/RECCAP2-ocean/R2-shared-resources/master/data/regions/"
               "RECCAP2_region_masks_all_v20221025.nc")
MEOW_PPOW_URL = ("https://data-gis.unep-wcmc.org/server/rest/services/Bio-geographicalRegions/"
                 "WCMC036_MEOW_PPOW_2007_2012/FeatureServer/0")


def _download(url, path, expect_netcdf=False):
    if not os.path.exists(path):
        from ..observations import download_file
        print(f"downloading {os.path.basename(path)} -> {os.path.dirname(path)}")
        download_file(url, path, expect_netcdf=expect_netcdf, progress=False)
    return path


def download_reccap2(path=None, url=RECCAP2_URL):
    """Download the RECCAP2-ocean region mask file (if not already there),
    by default to ``<data>/masks/`` (:func:`pypisces.paths.mask_path`)."""
    if path is None:
        from ..paths import mask_path
        path = mask_path("reccap2")
    return _download(url, os.fspath(path), expect_netcdf=True)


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
    from .. import observations as _obs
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


def find_meow_ppow(verbose=True):
    """The MEOW/PPOW shapefile already on disk, without any download, or None.

    Looks in ``<data>/masks/meow_ppow/`` (any file name). Files left by
    earlier pypisces versions are moved there: a shapefile in ``masks/meow/``
    or ``masks/ppow/`` holding both MEOW and PPOW features, or the combined
    ``masks/meow_ppow.geojson`` (converted to a shapefile)."""
    from ..paths import mask_path, masks_dir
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
    from ..paths import mask_path
    from ..observations import DownloadError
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
        from ..paths import masks_dir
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
    from ..paths import mask_path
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
    from ..paths import mask_path
    out = {"wwf_arctic": mask_path("wwf_arctic", create=False)}
    for key, func in (("reccap2", download_reccap2), ("meow_ppow", lambda: download_meow_ppow(verbose=verbose))):
        try:
            out[key] = func()
        except Exception as err:
            out[key] = None
            if verbose:
                print(f"{key} mask not available ({err}); continuing without it")
    return out
