"""MAREDAT plankton atlas (MARine Ecosystem DATa; Buitenhuis et al. 2013,
ESSD 5, 227-239, doi:10.5194/essd-5-227-2013): compilations of
abundance and carbon biomass measurements of plankton functional types,
gridded on 1° x 1°, 33 depths (WOA standard levels, 0-5500 m) and 12
climatological months. Data: PANGAEA (http://www.pangaea.de/search?&q=maredat).

The files used here are the MAREDAT netCDF files of the pypisces data
repository (:mod:`pypisces.datarepo`, one per group, 0.8-2 GB each):
``LONGITUDE`` (360), ``LATITUDE`` (180), ``DEPTH`` (33), ``TIME`` (12
months) and, per group, ``BIOMASS`` (mean carbon biomass, µg C L-1),
``MEDIAN_BIOM``, ``STDEV_BIOM``, ``OBSERVATIONS`` (number of measurements in
the cell), the same for the non-zero measurements (``NON_ZERO_*``) and, for
the groups counted as individuals, ``ABUNDANCE`` (L-1). Most cells are
empty: the atlas is a set of scattered points, to be compared with a model
by match-ups (:func:`maredat_points`, :func:`pypisces.matchup`) or as
broad averages.

PISCES counterparts (:data:`MAREDAT_GROUPS`): diatoms -> ``PHY2``,
microzooplankton -> ``ZOO``, mesozooplankton -> ``ZOO2``; coccolithophores
and *Phaeocystis* are part of the PISCES nanophytoplankton (``PHY``),
which also holds every other small phytoplankton, so ``PHY`` is an upper
bound for them; foraminifers and macrozooplankton have no PISCES
counterpart.
"""
import os

import numpy as np
import pandas as pd
import xarray as xr

from .datarepo import MAREDAT_FILES

__all__ = ["open_maredat", "maredat_to_model_units", "maredat_points", "maredat_inventory", "MAREDAT_GROUPS",
           "available_maredat", "C_MOLAR_MASS"]

#: Molar mass of carbon (g/mol): µg C L-1 / 12.011 = mmol C m-3.
C_MOLAR_MASS = 12.011

MAREDAT_GROUPS = {
    "Diatoms": {"pisces": "PHY2", "kind": "phytoplankton", "relation": "equivalent",
                "citation": "Leblanc, K. et al. (2012), ESSD 4, 149-165, doi:10.5194/essd-4-149-2012"},
    "Coccolithophores": {"pisces": "PHY", "kind": "phytoplankton", "relation": "part of",
                         "citation": "O'Brien, C. J. et al. (2013), ESSD 5, 259-276, doi:10.5194/essd-5-259-2013"},
    "Phaeocystis": {"pisces": "PHY", "kind": "phytoplankton", "relation": "part of",
                    "citation": "Vogt, M. et al. (2012), ESSD 4, 107-120, doi:10.5194/essd-4-107-2012"},
    "Microzooplankton": {"pisces": "ZOO", "kind": "zooplankton", "relation": "equivalent",
                         "citation": "Buitenhuis, E. T. et al., MAREDAT microzooplankton database, PANGAEA, "
                                     "doi:10.1594/PANGAEA.779970"},
    "Mesozooplankton": {"pisces": "ZOO2", "kind": "zooplankton", "relation": "equivalent",
                        "citation": "Moriarty, R. and O'Brien, T. D. (2013), ESSD 5, 45-55, "
                                    "doi:10.5194/essd-5-45-2013"},
    "Macrozooplankton": {"pisces": None, "kind": "zooplankton", "relation": "none",
                         "citation": "Moriarty, R. et al. (2013), ESSD 5, 241-257, doi:10.5194/essd-5-241-2013"},
    "Foraminifers": {"pisces": None, "kind": "zooplankton", "relation": "none",
                     "citation": "Schiebel, R. and Movellan, A. (2012), ESSD 4, 75-89, doi:10.5194/essd-4-75-2012"},
}


def _group(group):
    for g in MAREDAT_FILES:
        if g.lower() == str(group).lower() or g.lower().startswith(str(group).lower()):
            return g
    raise KeyError(f"unknown MAREDAT group {group!r}; choose among {list(MAREDAT_FILES)}")


def _file(group, path):
    from .paths import obs_path
    g = _group(group)
    if path is None:
        path = obs_path(f"maredat_{g.lower()}")
    path = os.fspath(path)
    if os.path.isdir(path):
        path = os.path.join(path, MAREDAT_FILES[g])
    return g, path


def available_maredat(directory=None):
    """MAREDAT groups whose file is present (in ``directory``, default the
    download folder)."""
    out = []
    for g in MAREDAT_FILES:
        _, p = _file(g, directory)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            out.append(g)
    return out


def open_maredat(group, path=None, variable="BIOMASS", depth_max=None, load=True):
    """One MAREDAT field as a DataArray (month, depth, lat, lon).

    ``group``: "Diatoms", "Microzooplankton"... (case-insensitive prefix).
    ``path``: the file or its folder (default: the downloaded file).
    ``variable``: "BIOMASS" (µg C L-1, default), "MEDIAN_BIOM",
    "ABUNDANCE", "OBSERVATIONS", "NON_ZERO_BIOM"... ``depth_max``: keep the
    levels down to this depth (m), which avoids reading the whole field.
    Fill values (1e35) become NaN; longitudes in [-180, 180)."""
    g, path = _file(group, path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run pp.download_observations(maredat=[{g!r}]) (file of the "
                                "pypisces data repository, see pp.datarepo)")
    ds = xr.open_dataset(path, decode_times=False, mask_and_scale=True)
    upper = {v.upper(): v for v in ds.data_vars}
    if variable.upper() not in upper:
        raise KeyError(f"{variable!r} not in {path}; variables: {list(ds.data_vars)}")
    name = upper[variable.upper()]
    da = ds[name]
    ren = {}
    for d in da.dims:
        low = d.lower()
        if low.startswith("lon"):
            ren[d] = "lon"
        elif low.startswith("lat"):
            ren[d] = "lat"
        elif low.startswith("dep"):
            ren[d] = "depth"
        elif low in ("time", "month", "t"):
            ren[d] = "month"
    da = da.rename(ren)
    for d in ("lon", "lat", "depth"):
        src = next((k for k, v in ren.items() if v == d), None)
        if src is not None and src in ds.variables:
            da = da.assign_coords({d: ds[src].values.astype(float)})
    if "month" in da.dims:
        da = da.assign_coords(month=np.arange(1, da.sizes["month"] + 1))
    if depth_max is not None and "depth" in da.dims:
        da = da.sel(depth=da["depth"] <= depth_max)
    if load:
        da = da.load()
    da = da.where(np.isfinite(da) & (np.abs(da) < 1e30))
    if "BIOM" in name.upper() or "ABUND" in name.upper():
        da = da.where(da >= 0)
    da = da.assign_coords(lon=(da["lon"] + 180) % 360 - 180).sortby("lon").sortby("lat")
    da = da.transpose(*[d for d in ("month", "depth", "lat", "lon") if d in da.dims])
    units = ds[name].attrs.get("units") or ("ug/L" if "BIOM" in name.upper() else "")
    info = MAREDAT_GROUPS[g]
    return da.rename(f"{g}_{name}").assign_attrs(
        long_name=f"MAREDAT {g} {name.lower().replace('_', ' ')}", units=units, group=g, source_file=path,
        source_variable=name, pisces=info["pisces"] or "", pisces_relation=info["relation"],
        time_coverage="climatological months (measurements of several decades)",
        citation=f"{info['citation']}; Buitenhuis, E. T. et al. (2013), ESSD 5, 227-239, "
                 "doi:10.5194/essd-5-227-2013")


def maredat_to_model_units(da):
    """MAREDAT carbon biomass (µg C L-1 = mg C m-3) in mmol C m-3, the units
    of the PISCES tracers (``PHY``, ``PHY2``, ``ZOO``, ``ZOO2``)."""
    u = str(da.attrs.get("units", "ug/L")).lower().replace(" ", "").replace("µ", "u")
    if u not in ("ug/l", "ugc/l", "ugl-1", "ugcl-1", "mg/m3", "mgc/m3", "mgm-3", "mgcm-3"):
        raise ValueError(f"expected carbon biomass in µg C/L, got units {da.attrs.get('units')!r}")
    return (da / C_MOLAR_MASS).assign_attrs(da.attrs, units="mmol/m3", note="carbon biomass / 12.011 g/mol")


def maredat_points(da, year=2000, name="obs"):
    """The non-empty cells of a MAREDAT field as scattered points (DataFrame
    with ``lon``, ``lat``, ``depth``, ``time`` and ``name``), ready for
    :func:`pypisces.matchup` against a model monthly climatology
    (``pp.climatology(...)``): ``time`` is the 15th of the climatological
    month in ``year`` (only the month is used)."""
    s = da.rename(name).to_dataframe()[[name]].dropna().reset_index()
    if "month" in s.columns:
        s["time"] = pd.to_datetime({"year": np.full(len(s), year), "month": s["month"].values,
                                    "day": np.full(len(s), 15)})
    pts = s[[c for c in ("lon", "lat", "depth", "time") if c in s.columns] + [name]]
    return pts


def maredat_inventory(groups=None, directory=None, depth_max=None):
    """Table of the MAREDAT files present: number of non-empty cells,
    depth range, median and 90th percentile of the biomass (µg C L-1) and
    the PISCES counterpart of each group."""
    rows = []
    for g in groups or available_maredat(directory):
        da = open_maredat(g, directory, depth_max=depth_max)
        v = da.values[np.isfinite(da.values)]
        z = da["depth"].values[np.isfinite(da.values).any(axis=(0, 2, 3))] if "depth" in da.dims else np.array([0])
        rows.append({"group": g, "cells with data": v.size,
                     "depths [m]": f"{z.min():.0f}-{z.max():.0f}" if z.size else "",
                     "median [µg C/L]": float(np.median(v)) if v.size else np.nan,
                     "p90 [µg C/L]": float(np.percentile(v, 90)) if v.size else np.nan,
                     "PISCES": MAREDAT_GROUPS[g]["pisces"] or "-", "relation": MAREDAT_GROUPS[g]["relation"]})
    return pd.DataFrame(rows).set_index("group") if rows else pd.DataFrame()
