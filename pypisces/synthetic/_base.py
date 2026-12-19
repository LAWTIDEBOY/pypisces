"""Shared helpers of the synthetic files: levels, land and bathymetry, sampling, distances."""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from ..grid import wrap_lon
from ..regrid import WOA_DEPTHS


def _levels(nz=31, hmax=5000.0):
    k = np.arange(nz + 1)
    zw = 10.0 * k + (hmax - 10.0 * nz) * (k / nz) ** 3
    zt = 0.5 * (zw[1:] + zw[:-1])
    return zt, zw[:-1], np.diff(zw)


def _land(lon, lat):
    lon = wrap_lon(lon)
    americas = (lon > -110 + 25 * np.clip(lat / 60, -1, 1)) & (lon < -45 - 25 * np.clip(-lat / 55, 0, 1) - 20 * np.clip(lat / 60, 0, 1)) \
        & (lat > -55) & (lat < 72)
    africa_eu = (lon > -15 + 25 * np.clip(-lat / 35, 0, 1)) & (lon < 45 + 100 * np.clip((lat - 10) / 40, 0, 1)) \
        & (lat > -35) & (lat < 75)
    australia = (lon > 115) & (lon < 152) & (lat > -38) & (lat < -12)
    antarctica = lat < -70
    return americas | africa_eu | australia | antarctica


def _bathy(lon, lat):
    lon = wrap_lon(lon)
    h = 4500 + 600 * np.sin(np.deg2rad(3 * lon)) * np.cos(np.deg2rad(2 * lat))
    h -= 2300 * np.exp(-((lon + 30 - 10 * np.sin(np.deg2rad(lat))) / 8) ** 2)   # mid-Atlantic ridge
    return np.clip(h, 200, 5000)


# ------------------------------------------------------- tripolar ORCA-like grid
def _sample_regular_mask(mask, lon, lat):
    """Value of a regular-grid DataArray (lat, lon) at the cells containing (lon, lat)."""
    m = mask.sortby("lat")
    slon, slat = m["lon"].values, m["lat"].values
    dlon, dlat = np.abs(np.diff(slon)).mean(), np.abs(np.diff(slat)).mean()
    lon0 = slon.min() - dlon / 2
    order = np.argsort(wrap_lon(slon, lon0))
    vals = m.values[:, order]
    ii = np.clip(np.floor((wrap_lon(lon, lon0) - lon0) / dlon), 0, vals.shape[1] - 1).astype(int)
    jj = np.clip(np.floor((lat - (slat.min() - dlat / 2)) / dlat), 0, vals.shape[0] - 1).astype(int)
    return vals[jj, ii]


def _haversine(lon1, lat1, lon2, lat2, R=6371e3):
    l1, p1, l2, p2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(h, 0, 1)))



def _land_from_seamask(lon, lat, seamask):
    if seamask is None:
        return np.zeros(np.broadcast_shapes(np.shape(lat), np.shape(lon)), bool)
    sm = seamask.interp(lat=xr.DataArray(np.broadcast_to(lat, np.broadcast_shapes(np.shape(lat), np.shape(lon)))),
                        lon=xr.DataArray(np.broadcast_to(lon, np.broadcast_shapes(np.shape(lat), np.shape(lon)))),
                        method="nearest")
    return np.asarray(sm.values) < 0.5
