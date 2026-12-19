"""RECCAP2-ocean region masks (open-ocean basins, biomes, coast)."""
from __future__ import annotations
import json
import os
import urllib.parse
import urllib.request
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from ..grid import EARTH_RADIUS_KM, ORCAGrid, lonlat_to_xyz, wrap_lon
from .core import RegionMask, _need_target, _parse_names
from .download import download_reccap2
RECCAP2_BASINS = ("atlantic", "pacific", "indian", "arctic", "southern")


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
