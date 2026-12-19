"""Synthetic files of the pypisces data repository (satellite NPP and chlorophyll, MAREDAT)."""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from ..grid import wrap_lon
from ..regrid import WOA_DEPTHS
from ._base import _land_from_seamask
from .analytic import analytic_npp, analytic_plankton


def make_npp_mat_like(path, algorithm="cbpm", seamask=None, seed=21):
    """``CBPM_CLIM.mat`` / ``VGPM_CLIM.mat``-like file: ``NPP_CLIM`` (180
    latitudes from 89.5°S, 360 longitudes from 179.5°W, 12 months), mg C
    m-2 d-1, NaN on land, under the polar night and the sea ice. The two
    algorithms differ as in reality: CbPM lower in the subtropics and higher
    at high latitudes than VGPM."""
    import os
    from scipy.io import savemat
    rng = np.random.default_rng(seed + (algorithm == "vgpm"))
    lon, lat = np.arange(-179.5, 180), np.arange(-89.5, 90)
    LON, LAT = np.meshgrid(lon, lat)
    land = _land_from_seamask(lon[None, :], lat[:, None], seamask) | (LAT < -78)
    out = np.empty((180, 360, 12), "f4")
    for m in range(12):
        npp = analytic_npp(LON, LAT, m + 0.5)
        npp = npp * (1.15 - 0.3 * np.exp(-((np.abs(LAT) - 22) / 12) ** 2) if algorithm == "cbpm"
                     else 0.95 + 0.2 * np.exp(-((np.abs(LAT) - 22) / 12) ** 2))
        npp = npp * np.exp(0.15 * rng.standard_normal(npp.shape))
        decl = 23.4 * np.sin(2 * np.pi * (m + 0.5 - 3.5) / 12)
        dark = np.abs(LAT - decl) > 75                                       # polar night / ice
        out[..., m] = np.where(land | dark, np.nan, npp)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    savemat(path, {"NPP_CLIM": out}, do_compression=True)
    return path


def make_johnson2013_like(directory, seamask=None, high_step=0.25, seed=22):
    """Johnson et al. (2013)-like files: ``Johnson2013_MEAN_1x1_Chl_mg_m3.npy``
    (stored as (lon, lat), 360 x 60, 89.5°S-30.5°S),
    ``Johnson2013_MEAN_Chl_mg_m3.npy`` with ``Johnson2013_lat.npy`` and
    ``Johnson2013_lon.npy`` (``high_step`` degrees instead of 1/12° to keep
    the file small) and ``Johnson2013_timestamps.npy`` (157 monthly
    datetimes, pickled as in the real file)."""
    import datetime as _dt
    import os
    rng = np.random.default_rng(seed)
    os.makedirs(directory, exist_ok=True)

    def field(lon, lat):
        LON, LAT = np.meshgrid(lon, lat)
        chl = 0.25 + 0.6 * np.exp(-((LAT + 52) / 6) ** 2) * (1 + 0.5 * np.cos(np.deg2rad(2 * LON)))
        chl = chl + 1.5 * np.exp(-((LAT + 72) / 3) ** 2)                     # coastal polynyas
        chl = chl * np.exp(0.2 * rng.standard_normal(chl.shape))
        land = _land_from_seamask(lon[None, :], lat[:, None], seamask) | (LAT < -78)
        return np.where(land, np.nan, chl).astype("f4")
    lon1, lat1 = np.arange(-179.5, 180), np.arange(-89.5, -30)
    np.save(os.path.join(directory, "Johnson2013_MEAN_1x1_Chl_mg_m3.npy"), field(lon1, lat1).T)
    lonh = np.arange(-180 + high_step / 2, 180, high_step)
    lath = np.arange(-90 + high_step / 2, -30, high_step)
    np.save(os.path.join(directory, "Johnson2013_MEAN_Chl_mg_m3.npy"), field(lonh, lath))
    np.save(os.path.join(directory, "Johnson2013_lat.npy"), lath)
    np.save(os.path.join(directory, "Johnson2013_lon.npy"), lonh)
    months = [_dt.datetime(1997 + (8 + k) // 12, (8 + k) % 12 + 1, 1) for k in range(157)]
    rng.shuffle(months)
    np.save(os.path.join(directory, "Johnson2013_timestamps.npy"), np.array(months, dtype=object), allow_pickle=True)
    return directory


def make_occci_arctic_like(path, seamask=None, seed=23):
    """``OCCCI_CLIMATOLOGY_2000_2019_May_Sept_Mean_CHL_025deg.nc``-like
    file: ``CHL`` (mg m-3) on a global 0.25° grid (``cdo remapbil,global_0.25``
    layout: lon 0-360), data north of 50°N only."""
    import os
    rng = np.random.default_rng(seed)
    lon, lat = np.arange(0.125, 360, 0.25), np.arange(-89.875, 90, 0.25)
    LON, LAT = np.meshgrid(lon, lat)
    chl = 0.4 + 1.6 * np.exp(-((LAT - 72) / 6) ** 2) * (1 + 0.6 * np.cos(np.deg2rad(LON - 190)))
    chl = chl * np.exp(0.3 * rng.standard_normal(chl.shape))
    land = _land_from_seamask(wrap_lon(lon)[None, :], lat[:, None], seamask)
    chl = np.where(land | (LAT < 50) | (LAT > 85), np.nan, chl).astype("f4")
    ds = xr.Dataset({"CHL": (("time", "lat", "lon"), chl[None], {"units": "milligram m-3", "_FillValue": np.nan})},
                    coords={"time": [np.datetime64("2010-01-01")],
                            "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
                            "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"})},
                    attrs={"CDI": "Climate Data Interface (synthetic look-alike)"})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds.to_netcdf(path, encoding={"CHL": {"zlib": True, "complevel": 4}})
    return path


def make_arctic_npp_like(path, product="lewis", seamask=None, seed=24):
    """``NPP_ARRIGO_2003_2018_reg.npy`` / ``NPP_CMEMS_2003_2018_reg.npy``-like
    array (721 x 1437: latitudes -90..90 every 0.25° from the south, longitudes
    -179.25..179.75 every 0.25°), NaN outside 50-90°N (CMEMS: 50-83°N, open water
    only), mg C m-2 d-1."""
    import os
    rng = np.random.default_rng(seed + (product == "cmems"))
    lat, lon = np.arange(-90, 90.25, 0.25), np.arange(-179.25, 180, 0.25)
    LON, LAT = np.meshgrid(lon, lat)
    shelf = np.exp(-((LAT - 72) / 5) ** 2) * (1 + 0.8 * np.cos(np.deg2rad(LON - 190)))
    npp = 20 + 250 * shelf * np.exp(0.3 * rng.standard_normal(LAT.shape))
    land = _land_from_seamask(lon[None, :], lat[:, None], seamask)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if product == "cmems":
        npp = np.where(land | (LAT < 50) | (LAT > 83), np.nan, 2.2 * npp)
        np.save(path, npp.astype("f8"))
        return path
    npp = np.where(LAT < 50, np.nan, np.where(LAT > 82, 0.0, npp))
    npp = np.where(land & (LAT >= 50), np.nan, npp)
    np.save(path, npp.astype("f4"))
    return path


#: the 33 standard levels of the MAREDAT files (m)
MAREDAT_DEPTHS = (0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200,
                  1300, 1400, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500)


def make_maredat_like(path, group="Diatoms", n=2500, seed=25, bias=1.4):
    """MAREDAT-like netCDF file of one group: ``LONGITUDE`` (360),
    ``LATITUDE`` (180), ``DEPTH`` (33 WOA levels), ``TIME`` (12, seconds since
    0-01-01) and ``OBSERVATIONS``, ``BIOMASS`` (µg C L-1), ``MEDIAN_BIOM``
    with the 1e35 fill value; ``n`` scattered non-empty cells, mostly in the
    upper 200 m, drawn from :func:`analytic_plankton` (times ``bias``) for
    the groups with a PISCES counterpart."""
    import os
    rng = np.random.default_rng(seed + sum(map(ord, group)))
    lon, lat = np.arange(-179.5, 180, 1.0, dtype="f4"), np.arange(-89.5, 90, 1.0, dtype="f4")
    depth = np.array(MAREDAT_DEPTHS, "f4")
    i = rng.integers(0, 360, n)
    j = np.clip((90 + rng.normal(10, 35, n)).astype(int), 0, 179)
    k = np.minimum(rng.geometric(0.25, n) - 1, 32)
    m = rng.integers(0, 12, n)
    key = {"Diatoms": "PHY2", "Microzooplankton": "ZOO", "Mesozooplankton": "ZOO2"}.get(group, "PHY")
    scale = {"Coccolithophores": 0.15}.get(group, 1.0)
    val = np.array([analytic_plankton(lon[a], lat[b], depth[c], d + 0.5)[key] for a, b, c, d in zip(i, j, k, m)])
    val = val * 12.011 * bias * scale * np.exp(0.6 * rng.standard_normal(n))
    fill = np.float32(1e35)
    shape = (12, 33, 180, 360)
    biom, nobs = np.full(shape, fill, "f4"), np.full(shape, fill, "f4")
    biom[m, k, j, i] = val
    nobs[m, k, j, i] = rng.integers(1, 6, n)
    dims = ("TIME", "DEPTH", "LATITUDE", "LONGITUDE")
    enc = {"zlib": True, "complevel": 1, "_FillValue": fill}
    ds = xr.Dataset({"OBSERVATIONS": (dims, nobs), "BIOMASS": (dims, biom, {"units": "ug/L"}),
                     "MEDIAN_BIOM": (dims, biom, {"units": "ug/L"})},
                    coords={"LONGITUDE": ("LONGITUDE", lon, {"units": "degrees"}),
                            "LATITUDE": ("LATITUDE", lat, {"units": "degrees"}),
                            "DEPTH": ("DEPTH", depth, {"units": "meters", "positive": "down"}),
                            "TIME": ("TIME", (np.arange(12) * 30.4 + 15).astype("f4") * 86400,
                                     {"units": "seconds since 0-01-01"})})
    for v in ("OBSERVATIONS", "BIOMASS", "MEDIAN_BIOM"):
        ds[v] = ds[v].where(ds[v] < 1e30)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds.to_netcdf(path, encoding={v: enc for v in ("OBSERVATIONS", "BIOMASS", "MEDIAN_BIOM")})
    return path


def make_datarepo_like(directory, seamask=None, maredat=("Diatoms", "Microzooplankton", "Mesozooplankton",
                                                         "Coccolithophores")):
    """Look-alikes of the files of the pypisces data repository
    (:mod:`pypisces.datarepo`) in ``directory`` with the same sub-folders
    (npp/, chl/, maredat/)."""
    import os
    from ..datarepo import MAREDAT_FILES
    d = lambda *a: os.path.join(directory, *a)                               # noqa: E731
    make_npp_mat_like(d("npp", "CBPM_CLIM.mat"), "cbpm", seamask=seamask)
    make_npp_mat_like(d("npp", "VGPM_CLIM.mat"), "vgpm", seamask=seamask)
    os.makedirs(d("npp"), exist_ok=True)
    make_arctic_npp_like(d("npp", "NPP_ARRIGO_2003_2018_reg.npy"), "lewis", seamask=seamask)
    make_arctic_npp_like(d("npp", "NPP_CMEMS_2003_2018_reg.npy"), "cmems", seamask=seamask)
    make_johnson2013_like(d("chl"), seamask=seamask)
    make_occci_arctic_like(d("chl", "OCCCI_CLIMATOLOGY_2000_2019_May_Sept_Mean_CHL_025deg.nc"), seamask=seamask)
    for g in maredat:
        make_maredat_like(d("maredat", MAREDAT_FILES[g]), g)
    return directory
