"""Vertical sections (transects) along arbitrary great-circle paths."""
from __future__ import annotations

import numpy as np
import xarray as xr

from .grid import EARTH_RADIUS_KM, lonlat_to_xyz
from .regrid import PointInterpolator


def great_circle_path(points, npts=200):
    """Sample a polyline of (lon, lat) way-points along great circles.

    Returns lon, lat (degrees) and the along-track distance (km).
    """
    pts = np.asarray(points, float)
    xyz = lonlat_to_xyz(pts[:, 0], pts[:, 1])
    ang = np.array([np.arccos(np.clip(np.dot(a, b), -1, 1)) for a, b in zip(xyz[:-1], xyz[1:])])
    nseg = np.maximum(2, np.round(npts * ang / ang.sum()).astype(int))
    out, dist, d0 = [], [], 0.0
    for s, (a, b, om) in enumerate(zip(xyz[:-1], xyz[1:], ang)):
        t = np.linspace(0, 1, nseg[s], endpoint=(s == len(ang) - 1))
        if om < 1e-12:
            p = np.repeat(a[None], t.size, 0)
        else:  # spherical linear interpolation
            p = (np.sin((1 - t) * om)[:, None] * a + np.sin(t * om)[:, None] * b) / np.sin(om)
        out.append(p)
        dist.append(d0 + t * om * EARTH_RADIUS_KM)
        d0 += om * EARTH_RADIUS_KM
    p = np.concatenate(out)
    lon = np.rad2deg(np.arctan2(p[:, 1], p[:, 0]))
    lat = np.rad2deg(np.arcsin(np.clip(p[:, 2], -1, 1)))
    return lon, lat, np.concatenate(dist)


def section(da, grid, points, npts=200, method="nearest", k=4, max_dist_km="auto"):
    """Extract a vertical section of ``da`` along great circles joining
    ``points`` = [(lon0, lat0), (lon1, lat1), ...].

    ``method="nearest"`` picks the nearest model cell (land cells included,
    so continents appear as gaps); ``"idw"`` uses inverse-distance weighting
    of the ``k`` nearest wet cells. Returns dims ``(..., depth, distance)``
    with coordinates ``lon``, ``lat`` along the track and ``distance`` (km).
    """
    lon, lat, dist = great_circle_path(points, npts)
    if max_dist_km == "auto":
        max_dist_km = 1.5 * grid.nominal_resolution_km
    interp = PointInterpolator(grid.lon.values, grid.lat.values, lon, lat, method=method, k=k,
                               max_dist_km=max_dist_km)
    da = grid.wet(da).drop_vars(["lon", "lat"], errors="ignore")
    out = interp(da, ("distance",), {"distance": ("distance", dist, {"units": "km"}),
                                     "lon": ("distance", lon), "lat": ("distance", lat)})
    return out


def zonal_section(da, grid, lat, lon_min=-180, lon_max=180, npts=360, **kw):
    """Section along a parallel (approximated by short great-circle legs)."""
    lons = np.linspace(lon_min, lon_max, 37)
    return section(da, grid, [(lo, lat) for lo in lons], npts=npts, **kw)


def meridional_section(da, grid, lon, lat_min=-80, lat_max=90, npts=300, **kw):
    """Section along a meridian."""
    return section(da, grid, [(lon, lat_min), (lon, lat_max)], npts=npts, **kw)
