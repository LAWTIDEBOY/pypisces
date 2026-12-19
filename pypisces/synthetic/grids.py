"""Synthetic ORCA-like mesh masks (simple and tripolar)."""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from ..grid import wrap_lon
from ..regrid import WOA_DEPTHS
from ._base import _bathy, _haversine, _land, _levels, _sample_regular_mask

def make_meshmask(nx=182, ny=149, nz=31):
    """Return an ORCA2-like mesh mask Dataset with NEMO variable names."""
    i = np.arange(nx)
    j = np.arange(ny)
    dlon = 360.0 / (nx - 2)
    lon1 = 80.0 + (i - 1) * dlon
    s = np.linspace(-1, 1, ny)
    lat1 = 6 + 82 * np.sinh(1.4 * s) / np.sinh(1.4)  # finer near the equator
    LON, LAT = np.meshgrid(lon1, lat1)
    north = np.clip((LAT - 40) / 50, 0, None) ** 2   # curvilinear distortion in the north
    glamt = wrap_lon(LON + 8 * north * np.sin(np.deg2rad(LON)))
    gphit = np.minimum(LAT - 4 * north * np.cos(np.deg2rad(LON)), 89.5)
    glamf = wrap_lon(glamt + dlon / 2)
    gphif = gphit + np.gradient(gphit, axis=0) / 2
    # metrics from finite differences on the sphere
    R = 6371e3
    dy = np.abs(np.gradient(gphit, axis=0)) * np.pi / 180 * R
    dx = np.abs(np.gradient(np.unwrap(np.deg2rad(glamt), axis=1), axis=1)) * R * np.cos(np.deg2rad(gphit))
    zt, zw, e3 = _levels(nz)
    land = _land(glamt, gphit)
    H = np.where(land, 0, _bathy(glamt, gphit))
    tmask = (zt[:, None, None] < H[None]).astype("i1")
    tmask[:, -1, :] = 0                      # closed northern row as in ORCA
    mbathy = tmask.sum(0)
    e3t = np.broadcast_to(e3[:, None, None], tmask.shape).copy()
    gdept = np.broadcast_to(zt[:, None, None], tmask.shape).copy()
    gdepw = np.broadcast_to(zw[:, None, None], tmask.shape).copy()
    dims2, dims3 = ("t", "y", "x"), ("t", "z", "y", "x")
    return xr.Dataset({
        "glamt": (dims2, glamt[None]), "gphit": (dims2, gphit[None]),
        "glamf": (dims2, glamf[None]), "gphif": (dims2, gphif[None]),
        "e1t": (dims2, dx[None]), "e2t": (dims2, dy[None]),
        "e3t_0": (dims3, e3t[None]), "gdept_0": (dims3, gdept[None]), "gdepw_0": (dims3, gdepw[None]),
        "gdept_1d": (("t", "z"), zt[None]), "gdepw_1d": (("t", "z"), zw[None]), "e3t_1d": (("t", "z"), e3[None]),
        "tmask": (dims3, tmask[None]), "mbathy": (dims2, mbathy[None].astype("i2")),
        "nav_lon": (("y", "x"), glamt.astype("f4")), "nav_lat": (("y", "x"), gphit.astype("f4")),
    })


def tripolar_lonlat(dlon=2.0, phi_c=50.0, lon_pole=-100.0, lat_min=-78.0):
    """Lon/lat of a tripolar ORCA-like grid (T points, no halo).

    South of ``phi_c``: isotropic Mercator grid (dlat = dlon cos(lat)).
    North of ``phi_c``: Murray (1996) bipolar cap, built with conformal
    bipolar coordinates in the north-polar stereographic plane: grid
    "meridians" converge to two poles on the ``phi_c`` parallel at
    ``lon_pole`` and ``lon_pole + 180`` (Canada and Siberia by default, on
    land as in ORCA), grid "parallels" are circles through both poles, and
    the last row closes on the north fold between them.
    """
    nx = int(round(360 / dlon))
    th = np.deg2rad((np.arange(nx) + 0.5) * dlon)              # angle from the first pole
    # Mercator part, from phi_c southwards
    lats, lat = [], phi_c
    while True:
        step = dlon * np.cos(np.deg2rad(lat))
        c = lat - step / 2
        if c < lat_min:
            break
        lats.append(c)
        lat -= step
    lats = np.array(lats[::-1])
    lon_m = wrap_lon(lon_pole + np.rad2deg(th))
    LONm, LATm = np.meshgrid(lon_m, lats)
    # bipolar cap
    a = np.tan(np.deg2rad(90 - phi_c) / 2)
    nrow = int(round(90 / dlon))
    sig = np.pi / 2 + (np.arange(nrow) + 0.5) * np.deg2rad(dlon)
    tau = np.log(np.abs(1 / np.tan(th / 2)))
    sgn = np.where(th < np.pi, 1.0, -1.0)
    S, TAU = np.meshgrid(sig, tau, indexing="ij")
    z = a * 1j / np.tan((S * sgn[None] + 1j * TAU) / 2) * np.exp(1j * np.deg2rad(lon_pole))
    LATc = 90 - np.rad2deg(2 * np.arctan(np.abs(z)))
    LONc = wrap_lon(np.rad2deg(np.angle(z)))
    return np.vstack([LONm, LONc]), np.vstack([LATm, LATc])


def make_tripolar_meshmask(seamask=None, dlon=2.0, phi_c=50.0, lon_pole=-100.0, nz=31):
    """ORCA2-like tripolar mesh mask (NEMO variable names, periodic halo).

    ``seamask``: optional regular-grid DataArray (lat, lon), 1 = ocean (e.g.
    the ``seamask`` variable of the RECCAP2 region file), giving realistic
    coastlines; otherwise the analytic continents are used. Cells next to
    the coast are given shelf depths (~200 m), then a slope (~1500 m).
    """
    lon, lat = tripolar_lonlat(dlon, phi_c, lon_pole)
    lon = np.concatenate([lon[:, -1:], lon, lon[:, :1]], axis=1)       # ORCA halo columns
    lat = np.concatenate([lat[:, -1:], lat, lat[:, :1]], axis=1)
    ny, nx = lon.shape
    # metrics from distances between neighbours
    e1 = 0.5 * (_haversine(lon[:, :-2], lat[:, :-2], lon[:, 1:-1], lat[:, 1:-1]) +
                _haversine(lon[:, 1:-1], lat[:, 1:-1], lon[:, 2:], lat[:, 2:]))
    e1 = np.concatenate([e1[:, -1:], e1, e1[:, :1]], axis=1)
    d2 = _haversine(lon[:-1], lat[:-1], lon[1:], lat[1:])
    e2 = np.vstack([d2[:1], 0.5 * (d2[:-1] + d2[1:]), d2[-1:]])
    if seamask is not None:
        ocean = _sample_regular_mask(seamask.fillna(0), lon, lat) > 0.5
    else:
        ocean = ~_land(lon, lat)
    ocean[lat < -78] = False
    # shelf / slope next to the coast (index-space neighbours, periodic in x)
    land = ~ocean

    def near(n):  # land within n cells (periodic in x, not in y)
        pad = np.pad(land, ((n, n), (0, 0)), constant_values=False)
        out = np.zeros_like(land)
        for dj in range(-n, n + 1):
            for di in range(-n, n + 1):
                out |= np.roll(pad, di, 1)[n + dj: n + dj + land.shape[0]]
        return out

    near1, near2 = near(1), near(2)
    H = np.where(near1, 200.0, np.where(near2, 1500.0, _bathy(lon, lat)))
    H = np.where(ocean, H, 0.0)
    zt, zw, e3 = _levels(nz)
    tmask = (zt[:, None, None] < H[None]).astype("i1")    # last row is interior ocean (no fold duplicate)
    shape3 = tmask.shape
    dims2, dims3 = ("t", "y", "x"), ("t", "z", "y", "x")
    return xr.Dataset({
        "glamt": (dims2, lon[None]), "gphit": (dims2, lat[None]),
        "e1t": (dims2, e1[None]), "e2t": (dims2, e2[None]),
        "e3t_0": (dims3, np.broadcast_to(e3[:, None, None], shape3)[None].copy()),
        "gdept_0": (dims3, np.broadcast_to(zt[:, None, None], shape3)[None].copy()),
        "gdepw_0": (dims3, np.broadcast_to(zw[:, None, None], shape3)[None].copy()),
        "gdept_1d": (("t", "z"), zt[None]), "gdepw_1d": (("t", "z"), zw[None]), "e3t_1d": (("t", "z"), e3[None]),
        "tmask": (dims3, tmask[None]), "mbathy": (dims2, tmask.sum(0)[None].astype("i2")),
        "nav_lon": (("y", "x"), lon.astype("f4")), "nav_lat": (("y", "x"), lat.astype("f4")),
    }, attrs={"title": f"synthetic tripolar ORCA-like grid, {dlon} deg, poles at {phi_c}N, {lon_pole}E/{lon_pole + 180}E"})
