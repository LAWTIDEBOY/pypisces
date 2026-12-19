"""
Synthetic ORCA2-like files for testing and demonstration.

The fake grid mimics the features that matter for post-processing: 2-D
curvilinear lon/lat (distorted in the north), longitudes starting at ~78E
and wrapping through the dateline, two periodic halo columns, z-levels with
increasing thickness, a land/sea mask with continents and bathymetry.
Fields are analytic, so results can be checked.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from .grid import wrap_lon
from .regrid import WOA_DEPTHS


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


def analytic_no3(lon, lat, z, month=6.5):
    """NO3 in umol/L: depleted at the surface of the tropics, with a seasonal
    cycle at high latitudes and a nutricline."""
    lat_r = np.deg2rad(lat)
    season = np.cos(2 * np.pi * (month - 2) / 12) * np.sign(lat)
    surf = 25 * (np.abs(np.sin(lat_r)) ** 2) * (1 + 0.3 * season)
    deep = 35 + 5 * np.cos(np.deg2rad(wrap_lon(lon)))
    return surf * np.exp(-z / 150) + deep * (1 - np.exp(-z / 400))


def analytic_o2(lon, lat, z):
    """O2 in umol/L with a tropical oxygen-minimum zone near 400 m."""
    sat = 210 + 120 * np.abs(np.sin(np.deg2rad(lat)))
    omz = 170 * np.exp(-((z - 400) / 250) ** 2) * np.exp(-(lat / 15) ** 2)
    return sat - omz - 30 * (1 - np.exp(-z / 1000))


def analytic_pt(lon, lat, z, month=6.5):
    """Potential temperature (°C): warm tropical surface, thermocline, cold deep water."""
    season = 2 * np.cos(2 * np.pi * (month - 2) / 12) * np.sign(lat) * np.abs(np.sin(np.deg2rad(lat)))
    ts = -1.0 + 29 * np.cos(np.deg2rad(lat)) ** 2 + season * np.exp(-z / 50)
    deep = 1.5 + 1.0 * np.exp(-z / 2000)
    return np.maximum(deep + (ts - deep) * np.exp(-z / 500), -1.9)


def analytic_sp(lon, lat, z):
    """Practical salinity: salty subtropics, fresh high latitudes, an
    intermediate-water salinity minimum near 800 m, 34.7 at depth."""
    lat_r = np.deg2rad(lat)
    surf = 34.2 + 2.2 * np.exp(-((np.abs(lat) - 25) / 12) ** 2) - 0.6 * np.exp(-(lat / 6) ** 2) \
        + 0.4 * (wrap_lon(lon) > -80) * (wrap_lon(lon) < 20) * (np.abs(lat) < 45)
    aaiw = -0.35 * np.exp(-((z - 800) / 300) ** 2) * (np.cos(lat_r) ** 2)
    return 34.7 + (surf - 34.7) * np.exp(-z / 300) + aaiw


def analytic_po4(lon, lat, z, month=6.5):
    """PO4 in umol/L: Redfield-like NO3/16 with a small excess (N* < 0)."""
    return analytic_no3(lon, lat, z, month) / 15.0 + 0.08


def analytic_si(lon, lat, z, month=6.5):
    """Silicate in umol/L: Southern Ocean surface maximum, North Pacific deep maximum."""
    lon = wrap_lon(np.asarray(lon, float))
    so = 60 * np.exp(-((lat + 62) / 9) ** 2) * (1 + 0.2 * np.cos(2 * np.pi * (month - 9) / 12))
    npac = 80 * np.exp(-((lat - 30) / 25) ** 2) * ((lon > 120) | (lon < -110))
    deep = 30 + 90 * (lat < 40) * np.exp(-((lat - 10) / 60) ** 2) + npac
    return so * np.exp(-z / 200) + 1.5 + deep * (1 - np.exp(-z / 900))


def analytic_nh4(lon, lat, z, month=6.5):
    """NH4 in umol/L: subsurface maximum (~0.3) near 50 m, larger in summer."""
    season = 1 + 0.5 * np.cos(2 * np.pi * (month - 7) / 12) * np.sign(lat) * np.abs(np.sin(np.deg2rad(lat)))
    return 0.02 + 0.3 * season * np.exp(-((z - 50) / 40) ** 2) * (0.5 + 0.5 * np.cos(np.deg2rad(lat)) ** 2)


def analytic_dic(lon, lat, z, month=6.5):
    """DIC in umol/kg: low warm surface waters, +~260 at depth."""
    season = 15 * np.cos(2 * np.pi * (month - 2) / 12) * np.sign(lat) * np.abs(np.sin(np.deg2rad(lat)))
    surf = 2100 - 140 * np.cos(np.deg2rad(lat)) ** 2 + season
    return surf * np.exp(-z / 300) + (2280 - 30 * (lat > 40)) * (1 - np.exp(-z / 300))


def analytic_alk(lon, lat, z):
    """Total alkalinity in umol/kg, ~ proportional to salinity."""
    return 2300 / 35.0 * analytic_sp(lon, lat, z) + 60 * (1 - np.exp(-z / 1000))


def add_bgc_to_ptrc(path, bias=1.02, seed=21):
    """Add PO4, Si, NH4, DIC and Alkalini (mmol/m3) to a synthetic ptrc file
    written by :func:`make_ptrc` (rewritten in place); the model is ~2 %
    high (``bias``) relative to the WOA/GLODAP-like analytic fields."""
    import os
    ds = xr.open_dataset(path).load()
    ds.close()
    lon, lat = ds.nav_lon.values.astype(float), ds.nav_lat.values.astype(float)
    z = ds.deptht.values.astype(float)[:, None, None]
    land = ds["NO3"].isel(time_counter=0).values == 0
    rng = np.random.default_rng(seed)
    out = {k: np.empty(ds["NO3"].shape, "f4") for k in ("PO4", "Si", "NH4", "DIC", "Alkalini")}
    for t, ti in enumerate(pd.DatetimeIndex(ds.time_counter.values)):
        m = ti.month + 0.5
        noise = 1 + 0.01 * rng.standard_normal(land.shape)
        out["PO4"][t] = bias * analytic_po4(lon, lat, z, m) * noise
        out["Si"][t] = bias * analytic_si(lon, lat, z, m) * noise
        out["NH4"][t] = analytic_nh4(lon, lat, z, m) * noise
        out["DIC"][t] = 1.025 * (analytic_dic(lon, lat, z, m) + 10) * (1 + 0.002 * rng.standard_normal(land.shape))
        out["Alkalini"][t] = 1.025 * (analytic_alk(lon, lat, z) - 15) * (1 + 0.001 * rng.standard_normal(land.shape))
    names = {"PO4": "Phosphate Concentration", "Si": "Silicate Concentration", "NH4": "Ammonium Concentration",
             "DIC": "Dissolved inorganic Concentration", "Alkalini": "Total Alkalinity Concentration"}
    for k, v in out.items():
        ds[k] = (ds["NO3"].dims, np.where(land[None], 0.0, v).astype("f4"),
                 {"long_name": names[k], "units": "mmol/m3"})
    tmp = path + ".tmp"
    ds.to_netcdf(tmp, encoding={k: {"zlib": True, "complevel": 1} for k in ds.data_vars})
    os.replace(tmp, path)
    return path


def analytic_dfe(lon, lat, z, month=6.5):
    """Dissolved iron (nmol/L): depleted surface (except under the Saharan dust
    plume and near coasts), ~0.6-0.7 nmol/L at depth."""
    lon = wrap_lon(np.asarray(lon, float))
    dust = 0.7 * np.exp(-((lat - 15) / 9) ** 2) * ((lon > -60) & (lon < 15))
    surf = 0.12 + dust + 0.05 * np.cos(2 * np.pi * (month - 3) / 12) * np.exp(-(lat / 40) ** 2)
    deep = 0.6 + 0.1 * np.exp(-((z - 1500) / 800) ** 2)
    return deep + (surf - deep) * np.exp(-z / 250)



def analytic_npp(lon, lat, month=6.5):
    """Net primary production (mg C m-2 d-1): light-limited at high
    latitudes (seasonal), high in the equatorial upwelling and at mid
    latitudes, low in the subtropical gyres."""
    lat = np.asarray(lat, float)
    decl = 23.4 * np.sin(2 * np.pi * (month - 3.5) / 12)
    sun = np.clip(np.cos(np.deg2rad(lat - decl)), 0, None) ** 3
    gyre = 1 - 0.6 * np.exp(-((np.abs(lat) - 22) / 9) ** 2)
    return (60 + 900 * sun * gyre * (0.5 + 0.5 * np.exp(-((np.abs(lat) - 45) / 18) ** 2))
            + 400 * np.exp(-(lat / 4) ** 2)) * (1 + 0 * np.asarray(lon, float))


def analytic_plankton(lon, lat, z, month=6.5):
    """Carbon biomass (mmol C m-3) of the four PISCES plankton groups
    ``PHY`` (nanophytoplankton), ``PHY2`` (diatoms), ``ZOO``
    (microzooplankton), ``ZOO2`` (mesozooplankton), following the surface
    nitrate and the light, decreasing below ~50 m."""
    nut = np.clip(analytic_no3(lon, lat, 0.0, month) / 25, 0, 1)
    light = analytic_npp(lon, lat, month) / 1000
    prof = np.exp(-((np.asarray(z, float) - 20) / 60) ** 2)
    phy = (0.4 + 1.2 * light) * prof
    phy2 = (0.1 + 3.0 * nut * light) * prof
    zoo = 0.35 * (phy + 0.5 * phy2) * (0.8 + 0.2 * prof)
    zoo2 = 0.5 * (0.3 * phy + phy2) * np.exp(-((np.asarray(z, float) - 40) / 120) ** 2)
    return {"PHY": phy, "PHY2": phy2, "ZOO": zoo, "ZOO2": zoo2}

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


def make_ptrc(mesh, nyears=2, start="2000-01-01"):
    """Monthly ptrc_T-like Dataset (NO3, O2 in mmol/m3 as PISCES XIOS outputs; CHL in mg/m3) on the
    mesh, with XIOS dimension names (time_counter, deptht, y, x)."""
    lon, lat = mesh.glamt[0].values, mesh.gphit[0].values
    z = mesh.gdept_1d[0].values
    tmask = mesh.tmask[0].values.astype(bool)
    times = pd.date_range(start, periods=12 * nyears, freq="MS") + pd.Timedelta(days=14)
    rng = np.random.default_rng(0)
    no3 = np.empty((len(times),) + tmask.shape, "f4")
    o2 = np.empty_like(no3)
    for t, ti in enumerate(times):
        m = ti.month + 0.5
        no3[t] = analytic_no3(lon[None], lat[None], z[:, None, None], m) * (1 + 0.02 * rng.standard_normal(tmask.shape))
        o2[t] = analytic_o2(lon[None], lat[None], z[:, None, None]) + 5 * np.cos(2 * np.pi * (m - 3) / 12) * np.exp(-z[:, None, None] / 100)
    chl = 0.05 + 0.6 * np.clip(no3[:, :1], 0, None) / 25 * np.exp(-((z[None, :, None, None] - 40) / 50) ** 2)
    chl = np.broadcast_to(chl, no3.shape) if chl.shape[1] == 1 else chl
    fer = np.stack([1.15e-3 * analytic_dfe(lon[None], lat[None], z[:, None, None], ti.month + 0.5)
                    for ti in times])                                   # mmol/m3 (= µmol/L), ~15 % high
    plk = {k: np.empty_like(no3) for k in ("PHY", "PHY2", "ZOO", "ZOO2")}
    for t, ti in enumerate(times):
        for k, v in analytic_plankton(lon[None], lat[None], z[:, None, None], ti.month + 0.5).items():
            plk[k][t] = v
    plk = {k: np.where(tmask[None], v, 0.0).astype("f4") for k, v in plk.items()}
    no3, o2, chl, fer = [np.where(tmask[None], a, 0.0).astype("f4") for a in (no3, o2, chl, fer)]  # 0 on land
    d4 = ("time_counter", "deptht", "y", "x")
    ds = xr.Dataset(
        {"NO3": (d4, no3, {"long_name": "Nitrate Concentration", "units": "mmol/m3"}),
         "O2": (d4, o2, {"long_name": "Dissolved Oxygen Concentration", "units": "mmol/m3"}),
         "CHL": (d4, chl, {"long_name": "Total chlorophyll", "units": "mg/m3"}),
         "Fer": (d4, fer, {"long_name": "Dissolved Iron Concentration", "units": "mmol/m3"}),
         **{k: (d4, v, {"long_name": n, "units": "mmol/m3"}) for (k, v), n in zip(plk.items(), (
             "(Nano)Phytoplankton Concentration", "Diatoms Concentration", "Zooplankton Concentration",
             "Mesozooplankton Concentration"))}},
        coords={"time_counter": ("time_counter", times), "deptht": ("deptht", z, {"units": "m"}),
                "nav_lon": (("y", "x"), lon.astype("f4")), "nav_lat": (("y", "x"), lat.astype("f4"))},
    )
    ds["time_centered"] = ds["time_counter"]
    return ds.set_coords("time_centered")


def make_gridT(mesh, nyears=2, start="2000-01-01", noise=0.05):
    """Monthly grid_T-like Dataset with potential temperature ``votemper``
    and practical salinity ``vosaline`` (classic NEMO EOS-80 outputs)."""
    lon, lat = mesh.glamt[0].values, mesh.gphit[0].values
    z = mesh.gdept_1d[0].values
    tmask = mesh.tmask[0].values.astype(bool)
    times = pd.date_range(start, periods=12 * nyears, freq="MS") + pd.Timedelta(days=14)
    rng = np.random.default_rng(2)
    pt = np.stack([analytic_pt(lon[None], lat[None], z[:, None, None], t.month + 0.5) for t in times])
    sp = np.broadcast_to(analytic_sp(lon[None], lat[None], z[:, None, None]), pt.shape)
    pt = pt + noise * rng.standard_normal(pt.shape)
    sp = sp + noise / 5 * rng.standard_normal(pt.shape)
    pt, sp = [np.where(tmask[None], a, 0.0).astype("f4") for a in (pt, sp)]
    d4 = ("time_counter", "deptht", "y", "x")
    # NEMO online MLD (0.03 kg/m3 from 10 m), slightly too deep in winter with a 2-week lag
    mld = np.stack([analytic_mld(lon, lat, t.month + 0.5 - 0.5, deep_factor=1.25) for t in times])
    mld = np.where(tmask[0][None], mld * np.exp(0.15 * rng.standard_normal(mld.shape)), 0.0).astype("f4")
    return xr.Dataset(
        {"votemper": (d4, pt, {"standard_name": "sea_water_potential_temperature", "units": "degC"}),
         "vosaline": (d4, sp, {"standard_name": "sea_water_practical_salinity", "units": "1e-3"}),
         "mldr10_3": (("time_counter", "y", "x"), mld, {"long_name": "Mixed Layer Depth (dsigma = 0.03 wrt 10m)",
                                                         "units": "m"})},
        coords={"time_counter": ("time_counter", times), "deptht": ("deptht", z, {"units": "m"}),
                "nav_lon": (("y", "x"), lon.astype("f4")), "nav_lat": (("y", "x"), lat.astype("f4"))})


def analytic_mld(lon, lat, month, deep_factor=1.0):
    """Synthetic mixed-layer depth (m): ~20-40 m in summer and in the
    tropics, deep winter convection in the subpolar North Atlantic
    (Labrador/Irminger seas, up to ~800 m), along the Subantarctic Zone
    (~300 m) and in the North Pacific (~150 m). Winter in March (north) and
    September (south)."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    lon = (lon + 180) % 360 - 180
    north = np.clip(np.cos(2 * np.pi * (month - 3.0) / 12), 0, None) ** 2
    south = np.clip(np.cos(2 * np.pi * (month - 9.0) / 12), 0, None) ** 2
    natl = 700 * np.exp(-((lat - 58) / 6) ** 2) * np.exp(-((lon + 40) / 18) ** 2)
    npac = 130 * np.exp(-((lat - 42) / 6) ** 2) * ((lon > 140) | (lon < -140))
    subp = 150 * np.exp(-((lat - 45) / 10) ** 2)
    saz = 280 * np.exp(-((lat + 50) / 6) ** 2)
    winter = np.where(lat >= 0, (natl + npac + subp) * north, saz * south)
    base = 20 + 25 * (np.abs(lat) / 90) + 15 * np.exp(-(lat / 8) ** 2)
    return base + deep_factor * winter


def _woa_field(var, LON, LAT, Z, month, bias, rng):
    """One month (or the annual mean with month=None) of a synthetic WOA variable."""
    months = range(1, 13) if month is None else [month]
    if var == "n":
        f = np.mean([analytic_no3(LON, LAT, Z, m + 0.5) for m in months], axis=0) / 1.025
        return f + bias + rng.standard_normal(f.shape)
    if var == "o":
        seas = np.mean([5 * np.cos(2 * np.pi * (m + 0.5 - 3) / 12) for m in months]) * np.exp(-Z / 100)
        f = analytic_o2(LON, LAT, Z) + seas
        return f / 1.025 + bias + rng.standard_normal(np.broadcast_shapes(f.shape, LON.shape))
    if var in ("p", "i"):
        fn = analytic_po4 if var == "p" else analytic_si
        f = np.mean([fn(LON, LAT, Z, m + 0.5) for m in months], axis=0) / 1.025
        b = bias / 15.0 if var == "p" else bias
        return np.maximum(f + b + (0.05 if var == "p" else 1.0) * rng.standard_normal(f.shape), 0.0)
    if var in ("A", "O"):                                   # AOU / O2 solubility (µmol/kg)
        import gsw
        pt = np.mean([analytic_pt(LON, LAT, Z, m + 0.5) for m in months], axis=0)
        sp = np.broadcast_to(analytic_sp(LON, LAT, Z), pt.shape)
        p = gsw.p_from_z(-np.broadcast_to(Z, pt.shape), np.broadcast_to(LAT, pt.shape))
        sa = gsw.SA_from_SP(sp, p, LON, LAT)
        sat = gsw.O2sol(sa, gsw.CT_from_pt(sa, pt), p, LON, LAT)
        if var == "O":
            return sat
        o2 = _woa_field("o", LON, LAT, Z, month, bias, rng)
        return sat - o2
    if var in ("t", "s"):
        import gsw
        pt = np.mean([analytic_pt(LON, LAT, Z, m + 0.5) for m in months], axis=0) + 0.3 * bias
        sp = analytic_sp(LON, LAT, Z) + 0.03 * bias
        if var == "s":
            return sp + 0.02 * rng.standard_normal(sp.shape)
        p = gsw.p_from_z(-Z, LAT)
        sa = gsw.SA_from_SP(sp, p, LON, LAT)               # WOA temperature is in situ
        return gsw.t_from_CT(sa, gsw.CT_from_pt(sa, pt), p) + 0.1 * rng.standard_normal(pt.shape)
    raise ValueError(var)


def make_woa(var="n", dlon=1.0, dlat=1.0, bias=2.0, seed=1, monthly=False, seamask=None, depths=None):
    """WOA-like climatology on a regular grid and the WOA levels.

    ``monthly=True`` gives the 12 monthly fields (like the WOA ``*01``-``*12``
    files concatenated, ``time`` = 0.5..11.5 months); otherwise the annual
    mean. ``seamask`` (regular DataArray, 1 = ocean) gives real coastlines.
    """
    lon = np.arange(-180 + dlon / 2, 180, dlon)
    lat = np.arange(-90 + dlat / 2, 90, dlat)
    LON, LAT = np.meshgrid(lon, lat)
    z = WOA_DEPTHS if depths is None else np.asarray(depths, float)
    Z = z[:, None, None]
    months = list(range(1, 13)) if monthly else [None]
    # same noise pattern every month (WOA monthly fields share their spatial structure)
    f = np.stack([_woa_field(var, LON[None], LAT[None], Z, m, bias, np.random.default_rng(seed)) for m in months])
    if seamask is not None:
        surf = _sample_regular_mask(seamask.fillna(0), LON, LAT) > 0.5
        H = np.where(surf, _bathy(LON, LAT), 0.0)
    else:
        surf = ~_land(LON, LAT)
        H = _bathy(LON, LAT)
    ocean = surf[None] & (Z < H[None])
    f = np.where(ocean[None], f, np.nan).astype("f4")
    tvals = np.arange(12) + 0.5 if monthly else [6.0]
    da = xr.DataArray(f, dims=("time", "depth", "lat", "lon"),
                      coords={"time": ("time", tvals, {"units": "months since 1955-01-01 00:00:00"}),
                              "depth": z, "lat": lat, "lon": lon},
                      attrs={"units": {"t": "degrees_celsius", "s": "1"}.get(var, "micromoles_per_kilogram"),
                             "standard_name": {"t": "sea_water_temperature", "s": "sea_water_salinity"}.get(var, ""),
                             "long_name": {"n": "Objectively analyzed mean fields for moles_concentration_of_nitrate",
                                           "o": "Objectively analyzed mean fields for dissolved oxygen",
                                           "t": "Objectively analyzed mean fields for sea_water_temperature",
                                           "s": "Objectively analyzed mean fields for salinity",
                                           "p": "Objectively analyzed mean fields for moles_concentration_of_phosphate",
                                           "i": "Objectively analyzed mean fields for moles_concentration_of_silicate",
                                           "A": "Objectively analyzed mean fields for apparent_oxygen_utilization",
                                           "O": "Objectively analyzed mean fields for oxygen_saturation"}[var]})
    return xr.Dataset({f"{var}_an": da})


def write_demo_files(directory=".", seamask=None, tripolar=None, monthly_obs=True, nyears=2, currents=True):
    """Write a synthetic case study: mesh_mask.nc, ORCA2_1m_ptrc_T.nc,
    ORCA2_1m_grid_T.nc, WOA-like annual ``woa_[n,o,t,s]00.nc`` and (with
    ``monthly_obs``) monthly ``woa_[n,o,t,s]_monthly.nc`` climatologies; with
    ``currents``: grid_U / grid_V velocities, the sea-surface height and a
    CMEMS-like monthly altimetry file.

    With a ``seamask`` (e.g. the RECCAP2 ``seamask``, 1 = ocean) the grid is
    a tripolar ORCA-like grid with real coastlines (``tripolar`` default
    True); otherwise the simple curvilinear grid with analytic continents.
    """
    import os
    os.makedirs(directory, exist_ok=True)
    tripolar = (seamask is not None) if tripolar is None else tripolar
    mesh = make_tripolar_meshmask(seamask=seamask) if tripolar else make_meshmask()
    names = dict(mesh="mesh_mask.nc", ptrc="ORCA2_1m_ptrc_T.nc", gridT="ORCA2_1m_grid_T.nc", woa_n="woa_n00.nc",
                 woa_o="woa_o00.nc", woa_t="woa_t00.nc", woa_s="woa_s00.nc",
                 mld_deboyer="mld_dr003_ref10m_like.nc", mld_sallee="GlobalML_Climato_like.mat",
                 mld_sallee_trend="GlobalML_Trend_like.mat")
    if monthly_obs:
        names.update({f"woa_{v}_monthly": f"woa_{v}_monthly.nc" for v in "nots"})
    if currents:
        names.update(gridU="ORCA2_1m_grid_U.nc", gridV="ORCA2_1m_grid_V.nc", ssh="ORCA2_1m_SSH.nc",
                     altimetry="cmems_like_altimetry_monthly.nc")
    p = {k: os.path.join(directory, v) for k, v in names.items()}
    mesh.to_netcdf(p["mesh"])
    make_ptrc(mesh, nyears=nyears).to_netcdf(p["ptrc"], encoding={k: {"zlib": True, "complevel": 1}
                                                                  for k in ("PHY", "PHY2", "ZOO", "ZOO2")})
    make_gridT(mesh, nyears=nyears).to_netcdf(p["gridT"])
    make_mld_deboyer_like(p["mld_deboyer"], seamask=seamask)
    make_mld_sallee_like(p["mld_sallee"], seamask=seamask)
    make_mld_sallee_trend_like(p["mld_sallee_trend"])
    for v, bias in (("n", 2.0), ("o", -5.0), ("t", 1.0), ("s", 1.0)):
        make_woa(v, bias=bias, seamask=seamask).to_netcdf(p[f"woa_{v}"])
        if monthly_obs:
            zmax = 800 if v in "noapiA" else 1500         # as WOA23: monthly nutrients/O2 to 800 m, T/S to 1500 m
            make_woa(v, bias=bias, seamask=seamask, monthly=True,
                     depths=WOA_DEPTHS[WOA_DEPTHS <= zmax]).to_netcdf(p[f"woa_{v}_monthly"])
    if currents:
        gu, gv, ssh = make_currents(mesh, nyears=nyears)
        gu.to_netcdf(p["gridU"])
        gv.to_netcdf(p["gridV"])
        ssh.to_netcdf(p["ssh"])
        make_altimetry(nyears=nyears, seamask=seamask).to_netcdf(p["altimetry"])
    return p


def make_fake_meow_ppow(path):
    """Tiny GeoJSON mimicking the UNEP-WCMC WCMC036 MEOW/PPOW layer (same
    attribute names: TYPE, REALM, BIOME, PROVINC, ECOREGION), for tests and
    offline demos. NOT the real dataset: use
    :func:`pypisces.download_meow_ppow` for that."""
    import json
    def box(x0, x1, y0, y1):
        return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
    feats = [
        # pelagic provinces (PPOW): equatorial Pacific crosses the dateline -> multipolygon
        {"type": "PPOW", "realm": "Indo-Pacific Warm Water", "biome": "Equatorial", "provinc": "Equatorial Pacific",
         "ecoregion": " ", "geometry": {"type": "MultiPolygon", "coordinates": [box(160, 180, -10, 10)["coordinates"],
                                                                               box(-180, -90, -10, 10)["coordinates"]]}},
        {"type": "PPOW", "realm": "Atlantic Warm Water", "biome": "Gyre", "provinc": "North Atlantic Subtropical Gyre",
         "ecoregion": " ", "geometry": box(-45, -20, 15, 35)},
        {"type": "PPOW", "realm": "Southern Cold Water", "biome": "Polar", "provinc": "Antarctic",
         "ecoregion": " ", "geometry": box(-180, 180, -80, -55)},
        # coastal ecoregion (MEOW): no biome
        {"type": "MEOW", "realm": "Tropical Atlantic", "biome": " ", "provinc": "Tropical Northwestern Atlantic",
         "ecoregion": "Bahamian", "geometry": box(-80, -72, 20, 27)},
    ]
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {k.upper(): v for k, v in f.items() if k != "geometry"},
         "geometry": f["geometry"]} for f in feats]}
    with open(path, "w") as fh:
        json.dump(fc, fh)
    return str(path)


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


# ----------------------------------------------------------------- currents
_G, _OMEGA, _R = 9.80665, 7.2921e-5, 6371e3


def _eddies(n=250, seed=0):
    rng = np.random.default_rng(seed)
    lat = rng.uniform(18, 62, n) * rng.choice([-1, 1], n)
    return dict(lon=rng.uniform(-180, 180, n), lat=lat, amp=rng.choice([-1, 1], n) * rng.uniform(0.06, 0.18, n),
                rad=rng.uniform(1.2, 2.5, n), speed=rng.uniform(0.5, 2.0, n))     # westward drift (deg/month)


def _ssh_and_grad(lon, lat, month=6.5, eddies=None):
    """Synthetic SSH (m) and its exact derivatives (m per degree of lon / lat)."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    sg = np.sign(lat)
    al = np.abs(lat)
    A = 0.55 * np.exp(-((al - 28) / 11) ** 2)
    Bc = 1 + 0.25 * np.cos(np.deg2rad(lon - 150))
    eta = A * Bc
    dlat = A * (-2 * (al - 28) / 121) * sg * Bc
    dlon = A * (-0.25 * np.sin(np.deg2rad(lon - 150)) * np.pi / 180)
    t = -0.45 * np.exp(-((lat - 58) / 7) ** 2)
    eta, dlat = eta + t, dlat + t * (-2 * (lat - 58) / 49)
    t = -0.15 * np.exp(-(lat / 4) ** 2)
    eta, dlat = eta + t, dlat + t * (-2 * lat / 16)
    x = (-lat - 50) / 4
    eta, dlat = eta - 0.55 * (1 + np.tanh(x)), dlat + 0.55 / 4 / np.cosh(x) ** 2
    t = 0.08 * np.cos(2 * np.pi * (month - 3) / 12) * sg * np.exp(-((al - 35) / 15) ** 2)
    eta, dlat = eta + t, dlat + t * (-2 * (al - 35) / 225) * sg
    # Beaufort Gyre high (Canada Basin), Gaussian in chord distance on the sphere (exact near the pole)
    p0, l0, r, amp = np.deg2rad(77.0), np.deg2rad(-150.0), 0.16, 0.35 * (1 + 0.15 * np.cos(2 * np.pi * (month - 10) / 12))
    phi, dl = np.deg2rad(lat), np.deg2rad(lon) - l0
    chord2 = 2 - 2 * (np.cos(phi) * np.cos(p0) * np.cos(dl) + np.sin(phi) * np.sin(p0))
    t = amp * np.exp(-chord2 / r ** 2)
    dc_dphi = -2 * (-np.sin(phi) * np.cos(p0) * np.cos(dl) + np.cos(phi) * np.sin(p0))
    dc_dlam = -2 * (-np.cos(phi) * np.cos(p0) * np.sin(dl))
    eta = eta + t
    dlat = dlat + t * (-dc_dphi / r ** 2) * np.pi / 180
    dlon = dlon + t * (-dc_dlam / r ** 2) * np.pi / 180
    if eddies is not None:
        clon = wrap_lon(eddies["lon"] - eddies["speed"] * month)
        for lo, la, a, r in zip(clon, eddies["lat"], eddies["amp"], eddies["rad"]):
            near = np.abs(lat - la) < 4.5 * r
            if not near.any():
                continue
            cl = np.cos(np.deg2rad(la))
            dx = wrap_lon(lon[near] - lo) * cl
            dy = lat[near] - la
            term = a * np.exp(-(dx ** 2 + dy ** 2) / r ** 2)
            eta[near] += term
            dlon[near] += term * (-2 * dx * cl / r ** 2)
            dlat[near] += term * (-2 * dy / r ** 2)
    return eta, dlon, dlat


def analytic_ssh(lon, lat, month=6.5, eddies=None):
    """Synthetic sea-surface height (m): subtropical gyre highs, subpolar
    lows, an Antarctic Circumpolar Current front, a seasonal cycle and
    westward-drifting mesoscale eddies."""
    return _ssh_and_grad(lon, lat, month, eddies)[0]


def analytic_geostrophy(lon, lat, month=6.5, eddies=None, lat_floor=3.0):
    """Eastward / northward geostrophic velocity (m/s) of :func:`analytic_ssh`
    (exact derivatives; |lat| floored at ``lat_floor`` in the Coriolis
    parameter)."""
    _, dlon, dlat = _ssh_and_grad(lon, lat, month, eddies)
    lat = np.asarray(lat, float)
    phi = np.deg2rad(np.where(np.abs(lat) < lat_floor, np.sign(lat + 1e-9) * lat_floor, lat))
    f = 2 * _OMEGA * np.sin(phi)
    per_rad = 180 / np.pi
    taper = 1 - np.exp(-(lat / 6) ** 2)          # geostrophy breaks down at the equator: keep the flow modest
    ug = -_G / (f * _R) * dlat * per_rad * taper
    vg = _G / (f * _R * np.cos(np.deg2rad(lat))) * dlon * per_rad * taper
    return ug, vg


def _face_direction(lon_a, lat_a, lon_b, lat_b, lon_p, lat_p):
    """Unit vector (east, north) at point p of the direction a -> b."""
    from .grid import lonlat_to_xyz
    dpos = lonlat_to_xyz(lon_b, lat_b) - lonlat_to_xyz(lon_a, lat_a)
    lam, phi = np.deg2rad(lon_p), np.deg2rad(lat_p)
    e = dpos[..., 0] * -np.sin(lam) + dpos[..., 1] * np.cos(lam)
    n = dpos[..., 0] * -np.sin(phi) * np.cos(lam) + dpos[..., 1] * -np.sin(phi) * np.sin(lam) + dpos[..., 2] * np.cos(phi)
    norm = np.hypot(e, n)
    return e / norm, n / norm


def make_currents(mesh, nyears=2, start="2000-01-01", seed=0, ekman=0.04):
    """Synthetic NEMO current files on the C-grid of ``mesh``: returns
    (grid_U, grid_V, ssh) Datasets with ``vozocrtx`` (u along the grid i axis,
    at U points, dims time_counter/depthu/y/x), ``vomecrty`` (v along j, at V
    points) and the sea-surface height ``sossheig`` (T points).

    The flow is geostrophic (from :func:`analytic_ssh`) plus a zonal Ekman
    part at the surface, decaying with depth.
    """
    from .grid import ORCAGrid
    lon_t, lat_t = mesh.glamt[0].values, mesh.gphit[0].values
    z = mesh.gdept_1d[0].values
    tm = mesh.tmask[0].values.astype(bool)
    lon_e, lat_e = np.roll(lon_t, -1, 1), np.roll(lat_t, -1, 1)
    lon_n = np.concatenate([lon_t[1:], 2 * lon_t[-1:] - lon_t[-2:-1]], 0)
    lat_n = np.concatenate([lat_t[1:], np.minimum(2 * lat_t[-1:] - lat_t[-2:-1], 89.999)], 0)
    from .grid import _sphere_mid
    lon_u, lat_u = _sphere_mid(lon_t, lat_t, lon_e, lat_e)
    lon_v, lat_v = _sphere_mid(lon_t, lat_t, lon_n, lat_n)
    iu_e, iu_n = _face_direction(lon_t, lat_t, lon_e, lat_e, lon_u, lat_u)       # grid i axis at U points
    jv_e, jv_n = _face_direction(lon_t, lat_t, lon_n, lat_n, lon_v, lat_v)       # grid j axis at V points
    umask = tm & np.roll(tm, -1, 2)
    vmask = tm & np.concatenate([tm[:, 1:], np.zeros_like(tm[:, :1])], 1)
    times = pd.date_range(start, periods=12 * nyears, freq="MS") + pd.Timedelta(days=14)
    edd = _eddies(seed=seed)
    decay = np.exp(-z / 800.0)[:, None, None]
    ek = np.exp(-z / 30.0)[:, None, None]
    U = np.empty((len(times),) + tm.shape, "f4")
    V = np.empty_like(U)
    SSH = np.empty((len(times),) + tm.shape[1:], "f4")
    for t, ti in enumerate(times):
        m = (ti.year - times[0].year) * 12 + ti.month + 0.5
        ugu, vgu = analytic_geostrophy(lon_u, lat_u, m, edd)
        ugv, vgv = analytic_geostrophy(lon_v, lat_v, m, edd)
        uek_u = -ekman * np.cos(np.deg2rad(3 * lat_u))         # trades westward, westerlies eastward
        uek_v = -ekman * np.cos(np.deg2rad(3 * lat_v))
        u_i = (ugu * iu_e + vgu * iu_n)[None] * decay + (uek_u * iu_e)[None] * ek
        v_j = (ugv * jv_e + vgv * jv_n)[None] * decay + (uek_v * jv_e)[None] * ek
        U[t] = np.where(umask, u_i, 0.0)
        V[t] = np.where(vmask, v_j, 0.0)
        SSH[t] = np.where(tm[0], analytic_ssh(lon_t, lat_t, m, edd), 0.0)
    tc = ("time_counter", times)
    gu = xr.Dataset({"vozocrtx": (("time_counter", "depthu", "y", "x"), U,
                                  {"long_name": "ocean current along i-axis", "units": "m/s"})},
                    coords={"time_counter": tc, "depthu": ("depthu", z, {"units": "m"}),
                            "nav_lon": (("y", "x"), lon_u.astype("f4")), "nav_lat": (("y", "x"), lat_u.astype("f4"))})
    gv = xr.Dataset({"vomecrty": (("time_counter", "depthv", "y", "x"), V,
                                  {"long_name": "ocean current along j-axis", "units": "m/s"})},
                    coords={"time_counter": tc, "depthv": ("depthv", z, {"units": "m"}),
                            "nav_lon": (("y", "x"), lon_v.astype("f4")), "nav_lat": (("y", "x"), lat_v.astype("f4"))})
    ssh = xr.Dataset({"sossheig": (("time_counter", "y", "x"), SSH,
                                   {"long_name": "sea surface height", "units": "m",
                                    "standard_name": "sea_surface_height_above_geoid"})},
                     coords={"time_counter": tc, "nav_lon": (("y", "x"), lon_t.astype("f4")),
                             "nav_lat": (("y", "x"), lat_t.astype("f4"))})
    del ORCAGrid
    return gu, gv, ssh


def make_altimetry(dres=1.0, nyears=2, start="2000-01-01", seed=7, seamask=None, noise=0.01):
    """CMEMS/DUACS-like monthly altimetry file: ``adt``, ``sla``, ``ugos``,
    ``vgos``, ``ugosa``, ``vgosa`` on a regular grid (dims time, latitude,
    longitude), from the same large-scale circulation as the model but a
    different eddy field (as for a real model) plus noise."""
    lon = np.arange(-180 + dres / 2, 180, dres)
    lat = np.arange(-80 + dres / 2, 80, dres)
    LON, LAT = np.meshgrid(lon, lat)
    ocean = (_sample_regular_mask(seamask.fillna(0), LON, LAT) > 0.5) if seamask is not None else ~_land(LON, LAT)
    times = pd.date_range(start, periods=12 * nyears, freq="MS") + pd.Timedelta(days=14)
    edd = _eddies(n=300, seed=seed)
    rng = np.random.default_rng(seed)
    adt = np.empty((len(times),) + LON.shape, "f4")
    ug = np.empty_like(adt)
    vg = np.empty_like(adt)
    for t, ti in enumerate(times):
        m = (ti.year - times[0].year) * 12 + ti.month + 0.5
        adt[t] = analytic_ssh(LON, LAT, m, edd) + 0.3            # different reference level
        u, v = analytic_geostrophy(LON, LAT, m, edd)
        ug[t] = u + noise * rng.standard_normal(u.shape)
        vg[t] = v + noise * rng.standard_normal(v.shape)
    adt, ug, vg = [np.where(ocean[None], a, np.nan).astype("f4") for a in (adt, ug, vg)]
    dims = ("time", "latitude", "longitude")
    ds = xr.Dataset({
        "adt": (dims, adt, {"standard_name": "sea_surface_height_above_geoid", "units": "m"}),
        "ugos": (dims, ug, {"standard_name": "surface_geostrophic_eastward_sea_water_velocity", "units": "m/s"}),
        "vgos": (dims, vg, {"standard_name": "surface_geostrophic_northward_sea_water_velocity", "units": "m/s"}),
    }, coords={"time": times, "latitude": lat, "longitude": lon})
    ds["sla"] = (ds["adt"] - ds["adt"].mean("time")).assign_attrs(units="m")
    ds["ugosa"] = (ds["ugos"] - ds["ugos"].mean("time")).assign_attrs(units="m/s")
    ds["vgosa"] = (ds["vgos"] - ds["vgos"].mean("time")).assign_attrs(units="m/s")
    return ds


# ------------------------------------------------- observation file formats
def make_socat_like(kind="monthly", start_year=2000, nyears=2, seed=3, coverage=0.15):
    """File in the layout of the SOCAT gridded products (dims tmnth / ylat /
    xlon, 0-360 longitudes, variables fco2_ave_weighted, fco2_ave_unwtd,
    fco2_count_nobs...; ``_year`` suffix for the yearly product), with
    sparse ship-track coverage."""
    rng = np.random.default_rng(seed)
    lon = np.arange(0.5, 360, 1.0)
    lat = np.arange(-89.5, 90, 1.0)
    LON, LAT = np.meshgrid(lon, lat)
    if kind == "monthly":
        t = pd.date_range(f"{start_year}-01-01", periods=12 * nyears, freq="MS") + pd.Timedelta(days=14)
        tname, suf = "tmnth", ""
    else:
        t = pd.date_range(f"{start_year}-01-01", periods=nyears, freq="YS") + pd.Timedelta(days=182)
        tname, suf = "tyear", "_year"
    # outgassing in the equatorial band (fCO2 > ~410 µatm), uptake at mid/high latitudes
    base = 385 + 45 * np.exp(-(LAT / 12) ** 2) - 35 * np.exp(-((np.abs(LAT) - 45) / 12) ** 2)
    f = np.stack([base + 2 * k / 12 + 10 * np.cos(2 * np.pi * (ti.month - 2) / 12) * np.sign(LAT)
                  + 5 * rng.standard_normal(base.shape) for k, ti in enumerate(t)])
    seen = rng.random(f.shape) < coverage
    ocean = ~_land(np.where(LON > 180, LON - 360, LON), LAT)
    f = np.where(seen & ocean[None], f, np.nan).astype("f4")
    n = np.where(np.isfinite(f), rng.integers(1, 50, f.shape), 0).astype("i4")
    dims = (tname, "ylat", "xlon")
    return xr.Dataset({f"fco2_ave_weighted{suf}": (dims, f, {"units": "uatm", "long_name": "fCO2 mean - per cruise weighted"}),
                       f"fco2_ave_unwtd{suf}": (dims, f + 0.5, {"units": "uatm", "long_name": "fCO2 mean - unweighted all obs"}),
                       f"fco2_count_nobs{suf}": (dims, n, {"long_name": "Number of fco2 obs"})},
                      coords={tname: t, "ylat": lat, "xlon": lon})


def make_glodap_like(n=20000, prefix="G3", seed=4, depth_max=5000):
    """File in the layout of the GLODAP merged product: one sample dimension
    ``n``, variables ``<prefix>latitude``, ``<prefix>longitude``,
    ``<prefix>depth``, ``<prefix>year`` ..., values with WOCE flags
    ``<prefix><var>f`` (2 = good) and secondary-QC flags ``...qc``; -9999 =
    missing. Values follow the analytic NO3 / O2 / DIC fields."""
    rng = np.random.default_rng(seed)
    lon = rng.uniform(-180, 180, n)
    lat = rng.uniform(-75, 80, n)
    z = rng.uniform(0, depth_max, n) ** 1.0
    year = rng.integers(1990, 2021, n)
    month = rng.integers(1, 13, n)
    no3 = analytic_no3(lon, lat, z, month + 0.5) / 1.025
    o2 = analytic_o2(lon, lat, z) / 1.025
    dic = 2000 + 250 * (1 - np.exp(-z / 800)) - 60 * np.cos(np.deg2rad(lat)) ** 2
    out = {}
    for name, val in (("latitude", lat), ("longitude", lon), ("depth", z), ("pressure", z * 1.01),
                      ("year", year), ("month", month), ("day", rng.integers(1, 28, n)),
                      ("cruise", rng.integers(1, 1200, n))):
        out[prefix + name] = ("n", val)
    for name, val, units in (("nitrate", no3, "umol kg-1"), ("oxygen", o2, "umol kg-1"), ("tco2", dic, "umol kg-1")):
        flag = rng.choice([2, 2, 2, 2, 3, 9], n)
        v = np.where(flag == 9, -9999.0, val + rng.normal(0, 0.5, n))
        out[prefix + name] = ("n", v, {"units": units})
        out[prefix + name + "f"] = ("n", flag)
        out[prefix + name + "qc"] = ("n", rng.choice([0, 1, 1, 1], n))
    return xr.Dataset(out)


# ------------------------------------------------------------------ sea ice
def make_icemod(mesh, nyears=2, start="2000-01-01", seed=5):
    """SI3-like monthly sea-ice output (``siconc``, fraction 0-1, T points,
    dims time_counter/y/x): an ice edge following a seasonal cycle in each
    hemisphere (Arctic edge retreating slowly), concentration rising over
    ~6 degrees poleward of the edge."""
    rng = np.random.default_rng(seed)
    lon, lat = mesh.glamt[0].values, mesh.gphit[0].values
    ocean = mesh.tmask[0, 0].values.astype(bool)
    times = pd.date_range(start, periods=12 * nyears, freq="MS") + pd.Timedelta(days=14)
    out = np.empty((len(times),) + lat.shape, "f4")
    for t, ti in enumerate(times):
        m = ti.month - 0.5
        yrs = (ti.year - 1979) + m / 12
        north_edge = 67.0 + 6.5 * np.cos(2 * np.pi * (m - 8.5) / 12) + 0.06 * yrs       # Sep: ~74N, Mar: ~61N
        north_edge = north_edge + 3 * np.sin(np.deg2rad(2 * (lon + 30)))                 # Atlantic inflow
        south_edge = 65.0 + 5.0 * np.cos(2 * np.pi * (m - 1.8) / 12)                     # Feb: ~70S, Aug: ~60S
        cn = np.clip((lat - north_edge) / 6, 0, 1) * 0.95
        cs = np.clip((-lat - south_edge) / 6, 0, 1) * 0.92
        c = np.where(lat > 0, cn, cs) + 0.03 * rng.standard_normal(lat.shape)
        out[t] = np.where(ocean, np.clip(c, 0, 1), 0.0)
    return xr.Dataset({"siconc": (("time_counter", "y", "x"), out,
                                  {"standard_name": "sea_ice_area_fraction", "long_name": "Sea-ice concentration",
                                   "units": "1"})},
                      coords={"time_counter": ("time_counter", times),
                              "nav_lon": (("y", "x"), lon.astype("f4")), "nav_lat": (("y", "x"), lat.astype("f4"))})


def _nsidc_daily_extent(hemisphere, dates, rng):
    doy = dates.dayofyear.values
    yr = (dates.year.values - 1979) + doy / 365.25
    if hemisphere == "north":
        e = (11.6 - 0.045 * yr) + (4.0 + 0.02 * yr) * np.cos(2 * np.pi * (doy - 70) / 365.25)
    else:
        e = 10.8 + 7.6 * np.cos(2 * np.pi * (doy - 263) / 365.25) - 1.0 * (dates.year.values >= 2016)
    # red noise (weather / interannual variability)
    noise = np.convolve(rng.standard_normal(e.size), np.ones(15) / 15 ** 0.5, mode="same") * 0.12
    return np.round(e + noise, 3)


def make_nsidc_like(directory, start="1978-10-26", end="2024-12-31", seed=6):
    """Write NSIDC Sea Ice Index v4-like CSV files in ``directory``:
    ``N/S_seaice_extent_daily_v4.0.csv`` (two header rows; every other day
    before 20 Aug 1987; no data 3 Dec 1987 - 13 Jan 1988) and
    ``N/S_MM_extent_v4.0.csv`` (monthly extent and area). Returns the paths."""
    import os
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    keep = ~((dates < "1987-08-20") & ((dates - dates[0]).days % 2 == 1))
    keep &= ~((dates >= "1987-12-03") & (dates <= "1988-01-13"))
    paths = []
    for h, H in (("north", "N"), ("south", "S")):
        ext = _nsidc_daily_extent(h, dates, rng)
        p = os.path.join(directory, f"{H}_seaice_extent_daily_v4.0.csv")
        with open(p, "w") as f:
            f.write("Year, Month, Day,     Extent,    Missing, Source Data\n")
            f.write("YYYY,    MM,  DD, 10^6 sq km, 10^6 sq km, Source data product web sites\n")
            for d, e in zip(dates[keep], ext[keep]):
                src = "NSIDC-0051" if d.year < 2025 else "NSIDC-0803"
                f.write(f"{d.year:4d},    {d.month:02d},  {d.day:02d},     {e:6.3f},      0.000, ['{src}']\n")
        paths.append(p)
        s = pd.Series(ext[keep], index=dates[keep])
        mon = s.groupby([s.index.year, s.index.month]).mean()
        pole = np.where(np.array([y for y, _ in mon.index]) < 1988, 1.19, np.where(
            np.array([y for y, _ in mon.index]) < 2008, 0.31, 0.029)) if h == "north" else 0.0
        area = mon.values * (0.82 if h == "north" else 0.84) - pole
        for m in range(1, 13):
            pm = os.path.join(directory, f"{H}_{m:02d}_extent_v4.0.csv")
            with open(pm, "w") as f:
                f.write("year, mo, source_dataset, region, extent, area\n")
                for (y, mm), e, a in zip(mon.index, mon.values, area):
                    if mm == m:
                        bad = (y == 1987 and mm == 12) or (y == 1988 and mm == 1)
                        ev, av = (-9999, -9999) if bad else (round(e, 2), round(a, 2))
                        f.write(f"{y}, {mm:2d}, NSIDC-0051, {H}, {ev}, {av}\n")
            paths.append(pm)
    return paths


def _nsidc0051_sensor(date):
    if date < pd.Timestamp("1987-07-09"):
        return "N07"
    if date < pd.Timestamp("1992-01-01"):
        return "F08"
    if date < pd.Timestamp("1995-10-01"):
        return "F11"
    if date < pd.Timestamp("2008-01-01"):
        return "F13"
    return "F17"


def make_nsidc0051_like(directory, hemispheres=("north", "south"), frequency="monthly",
                        start="1979-01-01", end="2024-12-31", seamask=None, missing=(), seed=7):
    """Write NSIDC-0051 v2-like netCDF maps (same file names, grids,
    ``<SENSOR>_ICECON`` one-byte coding and flags 251-254) in
    ``directory/<hemisphere>/<frequency>/``, to test the readers offline.

    Concentration follows a seasonal ice edge with a decreasing trend.
    Land comes from ``seamask`` (a 1° (lat, lon) 0/1 sea mask, e.g. the
    RECCAP2 ``seamask``) or from a crude analytic coastline; land cells next
    to the ocean are flagged as coast, and the Arctic pole hole follows the
    sensor periods. Dates in ``missing`` get a file without ICECON
    variable (as NSIDC does for missing days). Returns the list of files.
    """
    import os
    from .nsidc0051 import GRIDS, CELL, POLE_HOLE, nsidc0051_grid
    rng = np.random.default_rng(seed)
    if isinstance(hemispheres, str):
        hemispheres = (hemispheres,)
    freq = "MS" if frequency == "monthly" else "D"
    dates = pd.date_range(start, end, freq=freq)
    missing = {pd.Timestamp(m) for m in missing}
    paths = []
    for hemi in hemispheres:
        g = GRIDS[hemi]
        x = g["x0"] + CELL * np.arange(g["shape"][1])
        y = g["y0"] - CELL * np.arange(g["shape"][0])
        lon, lat, _ = nsidc0051_grid(hemi, x, y)
        if seamask is not None:
            sm = seamask
            ilat = np.clip(np.searchsorted(sm["lat"].values, lat) - 1, 0, sm.sizes["lat"] - 1)
            lon360 = np.where(sm["lon"].values.min() >= 0, lon % 360, (lon + 180) % 360 - 180)
            ilon = np.clip(np.searchsorted(sm["lon"].values, lon360) - 1, 0, sm.sizes["lon"] - 1)
            land = np.asarray(sm.values)[ilat, ilon] < 0.5
        else:
            alat = np.abs(lat)
            land = (alat < 70) & (np.cos(np.deg2rad(2 * lon)) > 0.3) if hemi == "north" else (alat > 71 + 4 * np.cos(np.deg2rad(lon)))
        pad = np.pad(~land, 1, constant_values=False)
        near_ocean = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        coast = land & near_ocean
        sub = os.path.join(directory, hemi, frequency)
        os.makedirs(sub, exist_ok=True)
        letter = g["letter"]
        for d in dates:
            t = (d.dayofyear - 1) / 365.25
            yr = d.year + t - 1979
            if hemi == "north":    # edge farthest south in March, farthest north in September
                edge = 70.0 - 7.0 * np.cos(2 * np.pi * (t - 0.17)) + 0.04 * yr
                c = np.clip((lat - edge) / 6.0, 0, 1)
            else:                  # farthest north in September, south in February
                edge = -64.0 + 5.0 * np.cos(2 * np.pi * (t - 0.70)) - 0.01 * yr
                c = np.clip((edge - lat) / 5.0, 0, 1)
            c = np.clip(c * 0.97 + 0.03 * rng.standard_normal(c.shape) * (c > 0), 0, 1)
            raw = np.rint(c * 250).astype("uint8")
            raw[land] = 254
            raw[coast] = 253
            if hemi == "north":
                for a, b, hole_lat in POLE_HOLE:
                    if pd.Timestamp(a) <= d and (b is None or d <= pd.Timestamp(b)):
                        raw[lat >= hole_lat] = 251
            stamp = d.strftime("%Y%m") if frequency == "monthly" else d.strftime("%Y%m%d")
            sensor = _nsidc0051_sensor(d)
            ds = xr.Dataset(coords={"time": ("time", [0.0], {"units": f"days since {d:%Y-%m-%d}"}),
                                    "y": ("y", y, {"units": "meters"}), "x": ("x", x, {"units": "meters"})},
                            attrs={"title": "synthetic NSIDC-0051 v2-like file (pypisces tests)"})
            ds["crs"] = xr.DataArray(np.int32(0), attrs={"grid_mapping_name": "polar_stereographic",
                                                         "epsg": f"EPSG:{g['epsg']}"})
            if d not in missing:
                ds[f"{sensor}_ICECON"] = xr.DataArray(raw[None], dims=("time", "y", "x"),
                                                      attrs={"flag_values": [251, 252, 253, 254],
                                                             "grid_mapping": "crs"})
            p = os.path.join(sub, f"NSIDC0051_SEAICE_PS_{letter}25km_{stamp}_v2.0.nc")
            ds.to_netcdf(p, encoding={v: {"zlib": True} for v in ds.data_vars if v.endswith("ICECON")})
            paths.append(p)
    return paths



def _land_from_seamask(lon, lat, seamask):
    if seamask is None:
        return np.zeros(np.broadcast_shapes(np.shape(lat), np.shape(lon)), bool)
    sm = seamask.interp(lat=xr.DataArray(np.broadcast_to(lat, np.broadcast_shapes(np.shape(lat), np.shape(lon)))),
                        lon=xr.DataArray(np.broadcast_to(lon, np.broadcast_shapes(np.shape(lat), np.shape(lon)))),
                        method="nearest")
    return np.asarray(sm.values) < 0.5


def make_mld_deboyer_like(path, seamask=None, version="v2023", seed=11):
    """Write a file in the format of the de Boyer Montégut MLD climatology
    (``mld_dr003`` (time, lat, lon) float32 with fill value -99999, ``n_obs``,
    ``mask``, time in days since 1-1-1, 1° grid) from :func:`analytic_mld`."""
    import os
    rng = np.random.default_rng(seed)
    lat = np.arange(-89.5, 90, 1.0, dtype="f4")
    lon = np.arange(-179.5, 180, 1.0, dtype="f4")
    LON, LAT = np.meshgrid(lon, lat)
    land = _land_from_seamask(lon[None, :], lat[:, None], seamask) if seamask is not None else (
        (np.abs(LAT) > 78) & (LAT < 0) | ((LAT > 10) & (LAT < 60) & (np.abs(LON + 100) < 20)))
    mld = np.stack([analytic_mld(LON, LAT, m + 0.5) * np.exp(0.1 * rng.standard_normal(LON.shape)) for m in range(12)])
    mld = np.clip(mld, 10.01, None).astype("f4")
    mld[:, land] = np.nan
    mld[:, LAT > 86] = np.nan                         # unsampled central Arctic
    nobs = np.where(np.isnan(mld), 0, rng.poisson(20, mld.shape)).astype("i4")
    ds = xr.Dataset(
        {"mask": (("lat", "lon"), (~land).astype("i2"), {"long_name": "=0 on land, =1 on ocean"}),
         "n_obs": (("time", "lat", "lon"), nobs, {"long_name": "Number of in situ observations", "unit": "n/a"}),
         "mld_dr003": (("time", "lat", "lon"), mld, {"long_name": "Mixed Layer Depth (MLD) 0.03 kg/m3 from 10 m",
                                                      "unit": "m"})},
        coords={"lat": ("lat", lat, {"unit": "degrees_north"}), "lon": ("lon", lon, {"unit": "degrees_east"}),
                "time": ("time", np.array([14, 45, 73, 104, 134, 165, 195, 226, 257, 287, 318, 348], "i4"),
                         {"unit": "days since 1-1-1 0:0:0"})},
        attrs={"title": f"synthetic de Boyer Montégut-like MLD climatology ({version} format)"})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds.to_netcdf(path, encoding={"mld_dr003": {"_FillValue": np.float32(-99999.0)}, "time": {"dtype": "i4"}})
    return path


def _write_mat_struct(path, struct_name, fields, mat_version):
    """Write ``{struct_name: {field: array}}`` as a MATLAB file: v5 (scipy) or
    v7.3 (HDF5 with the MATLAB header, column-major storage). ``fields`` are
    in MATLAB dimension order."""
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if str(mat_version) == "7.3":
        import h5py
        with h5py.File(path, "w", userblock_size=512) as h:
            g = h.create_group(struct_name)
            g.attrs["MATLAB_class"] = np.bytes_("struct")
            for k, v in fields.items():
                g.create_dataset(k, data=np.asarray(v, float).T)        # MATLAB writes column-major
                g[k].attrs["MATLAB_class"] = np.bytes_("double")
        header = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: synthetic HDF5 schema 1.00 ."
        with open(path, "r+b") as f:
            f.write(header.ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02IM" + b"\x00" * (512 - 128))
    else:
        from scipy.io import savemat
        savemat(path, {struct_name: fields})
    return path


def _sallee_grid(resolution):
    lat = np.arange(-78.0, 90.0 + resolution / 2, resolution)          # 337 latitudes at 0.5° (78°S-90°N)
    lon = np.arange(resolution / 2, 360, resolution)                     # 720 longitudes at 0.5°, 0-360
    return lon, lat


def make_mld_sallee_like(path, seamask=None, mat_version="7.3", resolution=0.5, seed=12):
    """MATLAB file with the layout of ``GlobalML_Climato_1970_2018.mat``
    (Sallée et al. 2021): a structure ``MLClimato`` with ``lon`` (720x1),
    ``lat`` (337x1) and monthly fields 12 x 337 x 720: ``ML_depth`` (the
    MLD), ``ML_depth_stderror``, ``ML_temp``, ``ML_psal``, ``medianyear``
    and ``nbobs`` (counts of a few hundred, which must not be taken for the
    MLD). ``mat_version``: "7.3" (HDF5, as the real file) or "5"."""
    rng = np.random.default_rng(seed)
    lon, lat = _sallee_grid(resolution)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    land = _land_from_seamask(((lon + 180) % 360 - 180)[None, :], lat[:, None], seamask) if seamask is not None \
        else np.zeros(LAT.shape, bool)
    mld = np.stack([analytic_mld(LON, LAT, m + 0.5, deep_factor=0.9) * np.exp(0.1 * rng.standard_normal(LAT.shape))
                    for m in range(12)])                                 # (month, lat, lon) = MATLAB 12 x 337 x 720
    mld[:, land] = np.nan
    nb = np.where(np.isnan(mld), np.nan, np.round(rng.uniform(5, 600, mld.shape)))
    fields = {"lon": lon[:, None], "lat": lat[:, None], "ML_temp": 15 + 0 * mld + 10 * np.cos(np.deg2rad(LAT)),
              "ML_depth": mld, "ML_psal": 35 + 0 * mld, "ML_depth_stderror": 0.1 * mld,
              "ML_temp_stderror": 0.2 + 0 * mld, "medianyear": 2005 + 0 * mld, "nbobs": nb}
    return _write_mat_struct(path, "MLClimato", fields, mat_version)


def make_mld_sallee_trend_like(path, mat_version="7.3", resolution=0.5, seed=14):
    """MATLAB file with the layout of ``GlobalML_Trend_1970_2018.mat``: a
    structure ``MLtrend`` (no coordinates) with 12 x 337 x 720 fields
    ``ML_depth_trend``, ``ML_depth_stderror``, ``ML_0_200stratif_trend``..."""
    rng = np.random.default_rng(seed)
    lon, lat = _sallee_grid(resolution)
    LAT = np.meshgrid(lat, lon, indexing="ij")[0]
    tr = np.stack([0.5 * np.sin(np.deg2rad(LAT)) + 0.1 * rng.standard_normal(LAT.shape) for _ in range(12)])
    fields = {"ML_depth_trend": tr, "ML_sal_BaseMLstratif_trend": 0 * tr, "ML_0_200stratif_trend": 0.01 * tr,
              "ML_depth_stderror": 0.2 + 0 * tr, "ML_0_200stratif_stderror": 0.01 + 0 * tr}
    return _write_mat_struct(path, "MLtrend", fields, mat_version)


#: the 33 standard depths of WOA98 / PHC3.0 (m)
PHC_DEPTHS = np.array([0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000, 1100,
                       1200, 1300, 1400, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500], float)


def make_phc_like(path, period="annual", seamask=None):
    """File with the layout guessed for PHC3.0 (``phc3.0_annual.nc`` /
    ``phc3.0_seasonal.nc``): ``temp`` (potential temperature) and ``salt`` on
    1° x 1°, longitudes 0-360, the 33 WOA levels, -99 on land, and a 2-step
    ``time`` axis (winter MAM, summer JAS) for the seasonal file."""
    import os
    lon, lat = np.arange(0.5, 360, 1.0), np.arange(-89.5, 90, 1.0)
    LON, LAT = np.meshgrid(lon, lat)
    Z = PHC_DEPTHS[:, None, None]
    land = _land_from_seamask(((lon + 180) % 360 - 180)[None, :], lat[:, None], seamask) if seamask is not None \
        else np.zeros(LAT.shape, bool)
    deep = Z > (2000 + 3000 * np.cos(np.deg2rad(LAT)) ** 2)[None]
    months = [None] if period == "annual" else [4, 8]
    T = np.stack([analytic_pt(LON[None], LAT[None], Z, 6.5 if m is None else m) + 0.3 for m in months])
    S = np.stack([analytic_sp(LON[None], LAT[None], Z) + 0.02 + 0 * Z for _ in months])
    for a in (T, S):
        a[:, :, land] = -99.0
        a[:, deep] = -99.0
    dims = ("depth", "lat", "lon")
    if period == "annual":
        data = {"temp": (dims, T[0].astype("f4"), {"long_name": "potential temperature", "units": "deg C"}),
                "salt": (dims, S[0].astype("f4"), {"long_name": "salinity", "units": "psu"})}
    else:
        data = {"temp": (("time",) + dims, T.astype("f4"), {"long_name": "potential temperature", "units": "deg C"}),
                "salt": (("time",) + dims, S.astype("f4"), {"long_name": "salinity", "units": "psu"})}
    ds = xr.Dataset(data, coords={"lon": ("lon", lon, {"units": "degrees_east"}),
                                  "lat": ("lat", lat, {"units": "degrees_north"}),
                                  "depth": ("depth", PHC_DEPTHS, {"units": "m"})})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds.to_netcdf(path)
    return path


def make_dfe_like(path, seamask=None, seed=16):
    """File with the layout of ``Monthly_dFe_V2.nc`` (Huang et al. 2022):
    ``dFe_RF`` (nmol L-1) on Month (13: 12 months + annual mean), Depth (31),
    Latitude (147), Longitude (357), with the swapped units attributes of the
    real file and NaN as fill value."""
    import os
    rng = np.random.default_rng(seed)
    lon, lat = np.arange(-178.0, 179.0), np.arange(-77.0, 70.0)
    depth = np.array([0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000, 1250,
                      1500, 1750, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000], float)
    LON, LAT = np.meshgrid(lon, lat)
    land = _land_from_seamask(lon[None, :], lat[:, None], seamask) if seamask is not None else np.zeros(LAT.shape, bool)
    deep = depth[:, None, None] > (2000 + 3000 * np.cos(np.deg2rad(LAT)) ** 2)[None]
    fe = np.stack([analytic_dfe(LON[None], LAT[None], depth[:, None, None], m + 0.5)
                   * np.exp(0.05 * rng.standard_normal((depth.size,) + LAT.shape)) for m in range(12)])
    fe[:, :, land] = np.nan
    fe[:, deep] = np.nan
    fe = np.concatenate([fe, np.nanmean(fe, axis=0, keepdims=True)])
    ds = xr.Dataset({"dFe_RF": (("Month", "Depth", "Latitude", "Longitude"), fe,
                                {"units": "nmol L-1", "long_name": "Monthly dissolved iron simulated from random "
                                 "forest algorithm"})},
                    coords={"Longitude": ("Longitude", lon, {"units": "degree_north", "long_name": "Longitude"}),
                            "Latitude": ("Latitude", lat, {"units": "degree_east", "long_name": "Latitude"}),
                            "Depth": ("Depth", depth, {"units": "meter", "long_name": "Depth"}),
                            "Month": ("Month", np.arange(1, 14))},
                    attrs={"Authors": "Yibin Huang & Nicolas Cassar"})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds.to_netcdf(path)
    return path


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


def overturning_velocity(grid, times, psi0=17.0, seed=31, trend=-0.3):
    """Meridional velocity (time, depth, y, x) on the aligned ``grid`` (V
    points) of a synthetic AMOC: in the Atlantic (:func:`pypisces.amoc.atlantic_mask`),
    on every column deeper than 1500 m, uniform northward flow above 1000 m
    and a compensating southward flow below (zero net transport per column),
    scaled so that the stream function at 1000 m equals
    ``psi(t) * exp(-((lat - 35) / 28)**2)`` (Sv), tapered to 0 at 34°S.
    ``psi(t) = psi0 + 1.5 sin(seasonal) + trend (Sv/yr) + noise``.
    Returns (v, psi_t) with psi_t the prescribed series (Sv) at 1000 m."""
    from .amoc import _e3v, _vpoint_basin, atlantic_mask
    rng = np.random.default_rng(seed)
    bV = _vpoint_basin(atlantic_mask(grid).values)
    vm = grid.vmask.values.astype(bool) & bV[None]
    e3 = _e3v(grid).values
    e1v = grid.ds["e1v"].values
    zc = grid.depth.values
    upper = (zc < 1000)[:, None, None]
    h_up = (e3 * vm * upper).sum(0)
    h_lo = (e3 * vm * ~upper).sum(0)
    ok = vm[0] & (h_up + h_lo > 1500) & (h_lo > 0)
    f = np.where(upper, 1.0, -h_up / np.where(h_lo > 0, h_lo, 1)) * np.ones_like(e3)
    f = np.where(vm & ok[None], f, 0.0)
    latv = grid.ds["lat_v"].values
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row_lat = np.nanmean(np.where(ok, latv, np.nan), axis=1)
    shape = np.exp(-((row_lat - 35) / 28) ** 2) * np.clip((row_lat + 34) / 10, 0, 1)
    width = (e1v * h_up * ok).sum(1)                                   # m2 of upper-layer section per row
    amp = np.where(width > 0, shape * 1e6 / np.where(width > 0, width, 1), 0.0)
    amp = np.nan_to_num(amp)
    years = np.array([(t - times[0]).days / 365.25 for t in times])
    psi_t = psi0 + 1.5 * np.sin(2 * np.pi * (np.array([t.month for t in times]) - 4) / 12) + trend * years \
        + 0.8 * rng.standard_normal(len(times))
    v = psi_t[:, None, None, None] * amp[None, None, :, None] * f[None]
    return v.astype("f4"), psi_t


def add_amoc_to_gridV(gridV_path, mesh_path, diaptr_path=None, psi0=17.0):
    """Add the synthetic AMOC of :func:`overturning_velocity` to the
    ``vomecrty`` of a grid_V file (in place), and write a NEMO ``diaptr``-like
    file (``zomsfatl``, dims time_counter/depthw/y/x=1, ``nav_lat``) computed
    from the same velocities. Returns the prescribed series (Sv)."""
    import os
    from .amoc import moc_offline
    from .grid import ORCAGrid
    from .io import open_nemo
    grid = ORCAGrid.from_meshmask(mesh_path)
    gv = xr.load_dataset(gridV_path)
    times = pd.DatetimeIndex(gv.time_counter.values)
    v, psi_t = overturning_velocity(grid, times, psi0=psi0)
    from .amoc import _e3v, _vpoint_basin, atlantic_mask
    full = gv["vomecrty"].values.copy()
    xs = grid.xslice
    core = full[..., xs]
    # remove the zonal-mean (overturning) part of the background flow in the Atlantic, level by level,
    # so that the stream function is the prescribed one
    bV = _vpoint_basin(atlantic_mask(grid).values)
    w = (grid.vmask.values.astype(bool) & bV[None]) * _e3v(grid).values * grid.ds["e1v"].values[None]
    num = (np.nan_to_num(core) * w[None]).sum(-1, keepdims=True)
    den = w.sum(-1, keepdims=True)[None]
    core -= np.where(w[None] > 0, num / np.where(den > 0, den, 1), 0.0)
    core += v
    full[..., xs] = core
    if xs.start == 1 and full.shape[-1] == core.shape[-1] + 2:           # periodic halo columns
        full[..., 0], full[..., -1] = full[..., -2], full[..., 1]
    gv["vomecrty"] = gv["vomecrty"].copy(data=full)
    tmp = gridV_path + ".tmp"
    gv.to_netcdf(tmp)
    os.replace(tmp, gridV_path)
    if diaptr_path:
        V = open_nemo(gridV_path, grid=grid)
        psi = moc_offline(V, grid).load()
        ny = grid.ds.sizes["y"]
        out = np.zeros((psi.sizes["time"], psi.sizes["depth"], ny, 1), "f4")
        rows = [int(np.flatnonzero(grid.ds.y.values == y)[0]) if "y" in grid.ds.coords else int(y)
                for y in psi.y.values]
        out[:, :, rows, 0] = psi.transpose("time", "depth", "y").values
        lat = np.zeros((ny, 1), "f4")
        lat[rows, 0] = psi.lat.values
        xr.Dataset({"zomsfatl": (("time_counter", "depthw", "y", "x"), out,
                                 {"long_name": "Meridional Stream-Function: Atlantic", "units": "Sv"}),
                    "nav_lat": (("y", "x"), lat)},
                   coords={"time_counter": gv.time_counter.values, "depthw": psi.depth.values}).to_netcdf(diaptr_path)
    return psi_t


def make_rapid_like(path, amoc, seed=33, bias=1.0):
    """RAPID ``moc_transports.nc``-like file (12-hourly ``moc_mar_hc10``,
    ``t_gs10``, ``t_ek10``, ``t_umo10``, Sv) following the monthly series
    ``amoc`` (DataArray with time), plus ``bias`` and noise. Synthetic: the
    real record starts in April 2004."""
    import os
    rng = np.random.default_rng(seed)
    t0, t1 = pd.Timestamp(amoc.time.values[0]).replace(day=1), pd.Timestamp(amoc.time.values[-1])
    t = pd.date_range(t0, t1 + pd.offsets.MonthEnd(0), freq="12h")
    base = np.interp(t.values.astype("datetime64[s]").astype(float),
                     pd.DatetimeIndex(amoc.time.values).values.astype("datetime64[s]").astype(float), amoc.values)
    moc = base + bias + 3.0 * rng.standard_normal(t.size)
    ek = 3.5 + 2 * np.sin(2 * np.pi * (t.dayofyear / 365.25)) + rng.standard_normal(t.size)
    gs = 31 + 2.5 * rng.standard_normal(t.size)
    umo = moc - gs - ek
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    xr.Dataset({"moc_mar_hc10": ("time", moc.astype("f4"), {"units": "Sv"}), "t_gs10": ("time", gs.astype("f4")),
                "t_ek10": ("time", ek.astype("f4")), "t_umo10": ("time", umo.astype("f4"))},
               coords={"time": t}, attrs={"title": "synthetic RAPID-like transports"}).to_netcdf(path)
    return path


def make_rapid_transports_like(path, amoc, seed=34, bias=1.0):
    """Look-alike of ``RAPID_transports_v2024-2.nc`` of the pypisces data
    repository: monthly ``amoc_depth_1m`` (Sv, AMOC in depth space at
    26.5°N) following ``amoc`` (monthly DataArray with time) plus ``bias``
    and noise. Synthetic values."""
    import os
    rng = np.random.default_rng(seed)
    t = pd.DatetimeIndex(amoc.time.values)
    t = t.to_period("M").to_timestamp() + pd.Timedelta(days=14)
    v = np.asarray(amoc.values, float) + bias + 1.5 * rng.standard_normal(t.size)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    xr.Dataset({"amoc_depth_1m": ("time", v.astype("f4"), {"units": "Sv",
                                                           "long_name": "AMOC in depth space, monthly"})},
               coords={"time": t}, attrs={"title": "synthetic RAPID_transports-like file"}).to_netcdf(path)
    return path


def make_datarepo_like(directory, seamask=None, maredat=("Diatoms", "Microzooplankton", "Mesozooplankton",
                                                         "Coccolithophores")):
    """Look-alikes of the files of the pypisces data repository
    (:mod:`pypisces.datarepo`) in ``directory`` with the same sub-folders
    (npp/, chl/, maredat/)."""
    import os
    from .datarepo import MAREDAT_FILES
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


def make_glodap_mapped_like(directory, seamask=None, layout="archive", seed=13):
    """Write GLODAPv2.2016b mapped-like files to test the readers offline.

    ``layout="archive"``: one file per variable named
    ``GLODAPv2.2016b.<var>.nc`` with dims (depth_surface, lat, lon), a
    ``Depth`` variable, longitudes 20.5-379.5 and ``<var>_error`` fields, as
    in the NCEI archive; ``"erddap"``: one file with all variables, dims
    (depth, latitude, longitude) where depth is the surface index 0-32.
    Concentrations in µmol/kg; temperature in situ."""
    import os
    from .glodap_mapped import GLODAP_DEPTHS, GLODAP_MAPPED_VARIABLES
    rng = np.random.default_rng(seed)
    os.makedirs(directory, exist_ok=True)
    lat = np.arange(-89.5, 90, 1.0)
    lon = np.arange(20.5, 380, 1.0)
    Z, LAT, LON = np.meshgrid(GLODAP_DEPTHS, lat, lon, indexing="ij")
    ocean = np.ones(LAT.shape[1:], bool) if seamask is None else ~_land_from_seamask(
        ((lon + 180) % 360 - 180)[None, :], lat[:, None], seamask)
    deep = 1 - np.exp(-Z / 800)
    fields = {
        "temperature": 2 + 24 * np.cos(np.deg2rad(LAT)) ** 2 * np.exp(-Z / 600),
        "salinity": 34.7 + 0.6 * np.cos(np.deg2rad(LAT)) * np.exp(-Z / 1000),
        "oxygen": 250 - 120 * np.exp(-((Z - 700) / 400) ** 2) * np.cos(np.deg2rad(LAT)) ** 2,
        "NO3": 2 + 33 * deep, "PO4": 0.2 + 2.2 * deep, "silicate": 2 + 120 * deep * (LAT < 30),
        "TCO2": 2000 + 260 * deep, "PI_TCO2": 1950 + 300 * deep, "Cant": 50 * np.exp(-Z / 500),
        "TAlk": 2300 + 80 * deep, "pHtsinsitutp": 8.1 - 0.3 * deep, "pHts25p0": 7.95 - 0.35 * deep,
        "OmegaA": 0.5 + 3.5 * np.exp(-Z / 400), "OmegaC": 0.8 + 5 * np.exp(-Z / 600),
    }
    for k in fields:
        fields[k] = np.where(ocean[None], fields[k] * (1 + 0.002 * rng.standard_normal(LAT.shape)), np.nan)
    paths = []
    if layout == "erddap":
        ds = xr.Dataset({k: (("depth", "latitude", "longitude"), v.astype("f4")) for k, v in fields.items()},
                        coords={"depth": ("depth", np.arange(33.0)), "latitude": lat,
                                "longitude": (lon + 180) % 360 - 180})
        ds = ds.sortby("longitude")
        p = os.path.join(directory, "GLODAPv2.2016b_MappedClimatologies.nc")
        ds.to_netcdf(p)
        return [p]
    for k, v in fields.items():
        ds = xr.Dataset({k: (("depth_surface", "lat", "lon"), v.astype("f4"),
                             {"units": GLODAP_MAPPED_VARIABLES[k][1]}),
                         f"{k}_error": (("depth_surface", "lat", "lon"), (0.02 * np.abs(v)).astype("f4")),
                         "Depth": (("depth_surface",), GLODAP_DEPTHS)},
                        coords={"lat": ("lat", lat), "lon": ("lon", lon)})
        p = os.path.join(directory, f"GLODAPv2.2016b.{k}.nc")
        ds.to_netcdf(p, encoding={k: {"zlib": True}, f"{k}_error": {"zlib": True}})
        paths.append(p)
    return paths



def analytic_spco2(lon, lat, t):
    """Synthetic surface pCO2 (µatm) at time ``t`` (pandas Timestamp):
    supersaturated tropics (equatorial Pacific upwelling), undersaturated
    subpolar/temperate oceans with a seasonal cycle, rising ~1.8 µatm/yr."""
    lon = (np.asarray(lon, float) + 180) % 360 - 180
    lat = np.asarray(lat, float)
    m = t.month + 0.5
    yr = t.year + (t.dayofyear - 1) / 365.25 - 2000
    eq = 60 * np.exp(-(lat / 6) ** 2) * np.exp(-((lon + 120) / 45) ** 2)
    subpolar = -45 * np.exp(-((np.abs(lat) - 50) / 12) ** 2)
    seas = 25 * np.sign(lat) * np.cos(2 * np.pi * (m - 8) / 12) * np.clip(np.abs(lat) / 60, 0, 1)
    return 370 + 1.8 * yr + eq + subpolar + seas


def make_chau2022_like(path, start="1995-01", end="2004-12", resolution=1.0, seamask=None, kind="my", seed=14):
    """Write a file in the layout of the Chau et al. (2022) Copernicus Marine
    product (``time``, ``latitude``, ``longitude``; ``spco2`` µatm,
    ``fgco2`` mol C m-2 yr-1 positive into the ocean, and their
    ``_uncertainty``), at a coarse ``resolution`` for tests."""
    import os
    rng = np.random.default_rng(seed)
    lat = np.arange(-90 + resolution / 2, 90, resolution)
    lon = np.arange(-180 + resolution / 2, 180, resolution)
    LON, LAT = np.meshgrid(lon, lat)
    land = _land_from_seamask(lon[None, :], lat[:, None], seamask) if seamask is not None else np.zeros(LAT.shape, bool)
    ice = np.abs(LAT) > 75
    times = pd.date_range(start, end, freq="MS") + pd.Timedelta(days=14)
    sp, fg = [], []
    for t in times:
        p = analytic_spco2(LON, LAT, t) + 5 * rng.standard_normal(LAT.shape)
        patm = 370 + 1.9 * (t.year - 2000)
        k = 0.065 * (1 + 0.5 * np.clip(np.abs(LAT) / 60, 0, 1))                 # mol m-2 yr-1 uatm-1
        f = -k * (p - patm)
        sp.append(np.where(land, np.nan, p))
        fg.append(np.where(land, np.nan, np.where(ice, 0.0, f)))
    sp, fg = np.array(sp, "f4"), np.array(fg, "f4")
    d3 = ("time", "latitude", "longitude")
    ds = xr.Dataset({"spco2": (d3, sp, {"units": "micro atm"}), "spco2_uncertainty": (d3, np.full_like(sp, 15.0)),
                     "fgco2": (d3, fg, {"units": "mol m-2 yr-1"}), "fgco2_uncertainty": (d3, np.abs(fg) * 0.3 + 0.1)},
                    coords={"time": times, "latitude": lat, "longitude": lon},
                    attrs={"title": f"synthetic Chau et al. (2022)-like file ({kind})"})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds.to_netcdf(path)
    return path


def make_takahashi2009_like(path, seamask=None, seed=16):
    """Write a text file in the layout of the LDEO Takahashi et al. (2009)
    annual flux file (``CO2flux2018Takahashi2009.txt``: prose preamble, then
    ``LAT LON DELTA_PCO2 PCO2_SW AREA_MKM2 FLUXM2SW06 FLUXGMSW06 TFLUXSW06``,
    4 x 5° boxes, east longitudes, fluxes **sea-to-air positive**), from the
    annual mean of the synthetic Chau et al.-like fields."""
    import os
    rng = np.random.default_rng(seed)
    lat = np.arange(-76.0, 81.0, 4.0)
    lon = np.arange(2.5, 360.0, 5.0)
    LON, LAT = np.meshgrid(lon, lat)
    lonw = (LON + 180) % 360 - 180
    land = _land_from_seamask(lonw, LAT, seamask) if seamask is not None else np.zeros(LAT.shape, bool)
    ps = np.mean([analytic_spco2(lonw, LAT, pd.Timestamp(2000, m, 15)) for m in range(1, 13)], axis=0)
    ps = ps + 3 * rng.standard_normal(ps.shape)
    dp = ps - 370.0
    k = 0.065 * (1 + 0.5 * np.clip(np.abs(LAT) / 60, 0, 1))
    f_mol = k * dp * 0.9                                     # sea-to-air positive, mol C m-2 yr-1
    area = 6371.0 ** 2 * np.deg2rad(5.0) * (np.sin(np.deg2rad(LAT + 2)) - np.sin(np.deg2rad(LAT - 2))) * 1e-6
    lines = ["In December 2010 our colleague pointed out a problem with the flux data for December.",
             "(synthetic file in the layout of the LDEO Takahashi et al. 2009 climatology)", "",
             "LAT is the latitude of the center of the designated box.  Unit is",
             "  decimal degrees.",
             "LON is the longitude of the center of the designated box.  Unit is",
             "  decimal degrees all in EAST longitude.", "",
             "LAT      LON DELTA_PCO2 PCO2_SW   AREA_MKM2  FLUXM2SW06  FLUXGMSW06    TFLUXSW06"]
    for i in range(lat.size):
        for j in range(lon.size):
            if land[i, j] or abs(lat[i]) > 78:
                continue
            fm = f_mol[i, j]
            lines.append(f"{lat[i]:.0f} {lon[j]:8.1f} {dp[i, j]:10.3f} {ps[i, j]:7.2f} {area[i, j]:11.6f} "
                         f"{fm:11.6f} {fm * 12.011:11.6f} {fm * 12.011 * area[i, j]:12.7f}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def synthetic_limitation(lon, lat, times, tmask):
    """Surface PISCES limitation diagnostics of the synthetic case (online
    ``diad_T`` fields): light (polar winter), iron (Southern Ocean, eastern
    equatorial Pacific, subarctic Pacific), combined nutrients (subtropical
    gyres) for nanophytoplankton (``LN*``) and diatoms (``LD*``), and
    ``Mumax`` (s-1) from an analytic SST."""
    out = {}
    ocean = np.where(tmask, 1.0, np.nan)
    rlat = np.deg2rad(lat)
    sst = np.clip(28 - 30 * np.sin(rlat) ** 2, -1.8, 30)
    hnlc = (np.exp(-((lat + 55) / 12) ** 2) + 0.8 * np.exp(-(lat / 8) ** 2) * np.exp(-((((lon + 360) % 360) - 230) / 35) ** 2)
            + 0.6 * np.exp(-((lat - 50) / 8) ** 2) * (((lon + 360) % 360 > 150) & ((lon + 360) % 360 < 230)))
    gyre = np.exp(-((np.abs(lat) - 25) / 9) ** 2)
    arrays = {k: [] for k in ("LNlight", "LDlight", "LNFe", "LDFe", "LNnut", "LDnut", "Mumax")}
    for t in times:
        decl = 23.44 * np.sin(2 * np.pi * (t.dayofyear - 80) / 365.25)
        par = np.clip(np.cos(np.deg2rad(lat - decl)), 0, None) ** 1.5 * 45
        for L, ik in (("N", 6.0), ("D", 9.0)):
            light = 1 - np.exp(-par / ik)
            fe = np.clip(0.95 - (0.75 if L == "D" else 0.6) * np.minimum(hnlc, 1), 0.05, 1)
            mac = np.clip(0.95 - (0.85 if L == "D" else 0.7) * gyre, 0.05, 1)
            arrays[f"L{L}light"].append(light * ocean)
            arrays[f"L{L}Fe"].append(fe * ocean)
            arrays[f"L{L}nut"].append(np.minimum(fe, mac) * ocean)
        arrays["Mumax"].append(0.8 / 86400 * np.exp(0.063913 * sst) * ocean)
    names = {"light": "Light limitation term in {}", "Fe": "Iron limitation term in {}",
             "nut": "Nutrient limitation term in {}"}
    for k, v in arrays.items():
        if k == "Mumax":
            out[k] = (np.array(v, "f4"), "s-1", "Maximum growth rate")
        else:
            grp = "Nanophyto" if k[1] == "N" else "Diatoms"
            out[k] = (np.array(v, "f4"), "-", names[k[2:]].format(grp))
    return out


def add_pft_to_diad(diad_path, ptrc_path):
    """Add the phytoplankton groups of the synthetic case to ``diad_T``:
    surface chlorophyll ``NCHL`` / ``DCHL`` (the surface ``CHL`` of
    ``ptrc_T`` split between the groups) and integrated production
    ``INTPPPHYN`` / ``INTPPPHYD`` (``INTPP`` split; ``INTPP`` is their sum).
    Diatoms dominate the spring bloom at mid and high latitudes and peak
    about one month before the nanophytoplankton."""
    with xr.open_dataset(diad_path) as d, xr.open_dataset(ptrc_path) as pt:
        d = d.load()
        c = pt["CHL"].isel({[k for k in pt["CHL"].dims if "depth" in k][0]: 0})
        tname = [k for k in c.dims if "time" in k][0]
        cm = c.groupby(f"{tname}.month").mean().load()                  # ptrc may hold fewer years
    lat = d.nav_lat.values
    month = pd.DatetimeIndex(d.time_counter.values).month.values
    chl = cm.sel(month=month).values
    hl = np.clip((np.abs(lat) - 20) / 40, 0, 1)                        # 0 in the tropics, 1 poleward of 60°
    peak = np.where(lat >= 0, 4.5, 10.5)                               # diatom spring peak (month)
    phase = np.cos(2 * np.pi * (month[:, None, None] - peak[None]) / 12)
    fd = np.clip(0.15 + 0.55 * hl[None] * (0.5 + 0.5 * phase), 0.05, 0.85)   # diatom fraction
    d3 = ("time_counter", "y", "x")
    pp_ = d["INTPP"].values
    d["NCHL"] = (d3, ((1 - fd) * chl).astype("f4"), {"units": "mg/m3", "long_name": "Nanophytoplankton chlorophyll"})
    d["DCHL"] = (d3, (fd * chl).astype("f4"), {"units": "mg/m3", "long_name": "Diatoms chlorophyll"})
    d["INTPPPHYN"] = (d3, ((1 - fd) * pp_).astype("f4"), {"units": "mol/m2/s",
                                                          "long_name": "Vertically integrated production of nanophy"})
    d["INTPPPHYD"] = (d3, (fd * pp_).astype("f4"), {"units": "mol/m2/s",
                                                     "long_name": "Vertically integrated production of diatoms"})
    tmp = diad_path + ".tmp"
    d.to_netcdf(tmp)
    os.replace(tmp, diad_path)


def make_diad_co2(mesh, start="1995-01-01", nyears=10, seed=15):
    """Synthetic PISCES ``diad_T``-like Dataset with ``Cflx`` (air-sea CO2
    flux, mol m-2 s-1, positive into the ocean) and ``pCO2sea`` (µatm) on
    the ORCA grid, consistent with :func:`make_chau2022_like` but with a
    stronger Southern Ocean sink."""
    rng = np.random.default_rng(seed)
    lon, lat = mesh.glamt[0].values, mesh.gphit[0].values
    tmask = mesh.tmask[0, 0].values.astype(bool)
    times = pd.date_range(start, periods=12 * nyears, freq="MS") + pd.Timedelta(days=14)
    pc, fl, pp_ = [], [], []
    ocean = np.where(tmask, 1.0, np.nan)
    for t in times:
        pp_.append(0.8 * analytic_npp(lon, lat, t.month + 0.5) * np.exp(0.1 * rng.standard_normal(lat.shape))
                   / (12011.0 * 86400) * ocean)
        p = analytic_spco2(lon, lat, t) - 12 * np.exp(-((lat + 50) / 8) ** 2) + 5 * rng.standard_normal(lat.shape)
        patm = 370 + 1.9 * (t.year - 2000)
        k = 0.065 * (1 + 0.5 * np.clip(np.abs(lat) / 60, 0, 1))
        f = -k * (p - patm) * np.where(np.abs(lat) > 75, 0.0, 1.0) / (365.25 * 86400)
        pc.append(np.where(tmask, p, np.nan))
        fl.append(np.where(tmask, f, np.nan))
    d3 = ("time_counter", "y", "x")
    lim = synthetic_limitation(lon, lat, times, tmask)
    return xr.Dataset({**{k: (d3, v, {"units": u, "long_name": n}) for k, (v, u, n) in lim.items()},
                       "Cflx": (d3, np.array(fl, "f4"), {"units": "mol/m2/s", "long_name": "DIC flux"}),
                       "pCO2sea": (d3, np.array(pc, "f4"), {"units": "uatm"}),
                       "INTPP": (d3, np.array(pp_, "f4"), {"units": "mol/m2/s",
                                                            "long_name": "Vertically integrated primary production"})},
                      coords={"time_counter": times, "nav_lon": (("y", "x"), lon.astype("f4")),
                              "nav_lat": (("y", "x"), lat.astype("f4"))})



def _poc_flux_truth(lat, month, z, scale=0.2, b=0.86):
    """POC flux (mg C m-2 d-1) of the synthetic cases: a fraction of the NPP
    exported at 100 m, Martin attenuation below (constant above)."""
    f100 = scale * analytic_npp(0.0 * np.asarray(lat, float), lat, month)
    return f100 * (np.maximum(np.asarray(z, float), 100.0) / 100.0) ** -b


def add_poc_to_ptrc(path, scale=0.25, b=0.75, seed=41):
    """Add ``POC``, ``GOC`` (mmol/m3) and the online 3-D flux ``EXPC``
    (mol m-2 s-1) to a synthetic ptrc file (rewritten in place). The model
    exports more than the synthetic observations (``scale``) and attenuates
    less (``b``); POC sinks at 2 m/d, GOC at 50 m/d (PISCES defaults), so
    the offline flux equals ``EXPC`` up to a few % of noise."""
    import os
    ds = xr.open_dataset(path).load()
    ds.close()
    lat = ds.nav_lat.values.astype(float)
    z = ds.deptht.values.astype(float)[:, None, None]
    land = ds["NO3"].isel(time_counter=0).values == 0
    rng = np.random.default_rng(seed)
    sh = ds["NO3"].shape
    poc, goc, expc, cal, gsi = (np.empty(sh, "f4") for _ in range(5))
    for t, ti in enumerate(pd.DatetimeIndex(ds.time_counter.values)):
        f = _poc_flux_truth(lat[None], ti.month + 0.5, z, scale, b) * np.exp(0.15 * rng.standard_normal(land.shape))
        small = 0.3 * f * np.exp(-z / 800)                       # small particles: remineralised faster
        big = f - small
        poc[t] = small / 2.0 / 12.011 * (1 + 0.03 * rng.standard_normal(land.shape))
        goc[t] = big / 50.0 / 12.011 * (1 + 0.03 * rng.standard_normal(land.shape))
        expc[t] = f / (12.011e3 * 86400)
        # minerals in the big particles (sinking with GOC): calcite in the subpolar belts, opal in the Southern Ocean
        cal[t] = goc[t] * (0.04 + 0.08 * np.exp(-((np.abs(lat[None]) - 50) / 10) ** 2)) * np.exp(-z / 3000)
        gsi[t] = goc[t] * (0.05 + 0.35 * np.exp(-((lat[None] + 58) / 8) ** 2)) * np.exp(-z / 1500)
    for k, v, u, n in (("CAL", cal, "mmol/m3", "Calcite Concentration"),
                       ("GSI", gsi, "mmol/m3", "Sinking biogenic Silicate Concentration"),
                       ("POC", poc, "mmol/m3", "Small organic carbon Concentration"),
                       ("GOC", goc, "mmol/m3", "Big organic carbon Concentration"),
                       ("EXPC", expc, "mol/m2/s", "Export of carbon particles")):
        ds[k] = (ds["NO3"].dims, np.where(land[None], 0.0, v).astype("f4"), {"long_name": n, "units": u})
    tmp = path + ".tmp"
    ds.to_netcdf(tmp, encoding={k: {"zlib": True, "complevel": 1} for k in ds.data_vars})
    os.replace(tmp, path)
    return path


def make_poc_flux_like(path, mesh=None, n=3000, seed=42, in_period=("2000-01-01", "2001-12-31")):
    """CSV with the layout of the global POC flux database
    (``Global_POC_Database_2026-08-14.csv``): sediment traps (deployment
    windows of 1-400 days, 150-5000 m; moored, drifting or unspecified), 234Th
    fluxes (50-200 m), CTD/rosette, corer and trawl rows (sea floor); 70 % of
    the measurements fall in ``in_period`` (the synthetic run), the others
    in 1990-2012. Flux = :func:`_poc_flux_truth` with log-normal noise."""
    import os
    rng = np.random.default_rng(seed)
    if mesh is not None:
        tm = mesh.tmask[0, 0].values.astype(bool)
        lo, la = mesh.glamt[0].values[tm], mesh.gphit[0].values[tm]
        pick = rng.integers(0, lo.size, n)
        lon = wrap_lon(lo[pick] + rng.uniform(-0.8, 0.8, n))
        lat = np.clip(la[pick] + rng.uniform(-0.8, 0.8, n), -78, 85)
    else:
        lon, lat = rng.uniform(-180, 180, n), np.degrees(np.arcsin(rng.uniform(-0.95, 0.98, n)))
    u = rng.random(n)                       # kinds as in the real database
    kind = np.select([u < 0.55, u < 0.85, u < 0.92, u < 0.97], ["trap", "thorium", "ctd", "core"], "trawl")
    trap = kind == "trap"
    depth = np.select([trap, kind == "thorium", kind == "ctd"],
                      [np.exp(rng.uniform(np.log(150), np.log(5000), n)), rng.uniform(50, 200, n),
                       rng.uniform(50, 300, n)], rng.uniform(1000, 5000, n)).round(0)
    t0, t1 = pd.Timestamp(in_period[0]), pd.Timestamp(in_period[1])
    inside = rng.random(n) < 0.7
    span_in = (t1 - t0).total_seconds()
    start = np.where(inside, t0.value + rng.uniform(0, span_in * 0.95, n) * 1e9,
                     pd.Timestamp("1990-01-01").value + rng.uniform(0, 22 * 365.25 * 86400, n) * 1e9)
    start = pd.to_datetime(start.astype("int64")).floor("D")
    dur = np.where(rng.random(n) < 0.8, rng.uniform(1, 60, n), rng.uniform(60, 400, n)).round(0)
    end = start + pd.to_timedelta(dur, "D")
    mid = start + (end - start) / 2
    month = np.where(trap, mid.month, start.month) + 0.5
    flux = _poc_flux_truth(lat, month, depth) * np.exp(0.35 * rng.standard_normal(n))
    floor = np.isin(kind, ("core", "trawl"))            # sea-floor samples: not a sinking flux (much larger)
    flux = np.where(floor, flux * 20, flux)
    land = rng.random(n) < 0.01
    cat = np.select([trap, kind == "thorium", kind == "ctd", kind == "core"],
                    ["Sediment trap", "Thorium", "CTD/Rosette", "Corer"], "Trawl/sledge/dredge")
    v = rng.random(n)
    instrument = np.select([trap & (v < 0.5), trap & (v < 0.7), trap, kind == "thorium", kind == "ctd",
                            kind == "core"],
                           ["Mooring (long time)", "Drifter, daily", "sediment_trap", "th234", "CTD/Rosette",
                            "Core/grab"], "Trawl/sledge/dredge")
    df = pd.DataFrame({
        "Latitude [°]": lat.round(3), "Longitude [°]": lon.round(3), "Depth [m]": depth,
        "Lat_grid [°]": np.floor(lat), "Lon_grid [°]": np.floor(lon), "Depth_grid [m]": (depth // 50) * 50,
        "Land_flag": land, "Ocean": "Synthetic Ocean", "Elevation": "",
        "Date": start.strftime("%Y-%m-%d %H:%M:%S"),
        "Date_deployment": np.where(trap, start.strftime("%Y-%m-%d %H:%M:%S"), ""),
        "Date_recovery": np.where(trap, end.strftime("%Y-%m-%d %H:%M:%S"), start.strftime("%Y-%m-%d %H:%M:%S")),
        "Duration": np.where(trap, dur.astype(str), "no duration provided"), "Duration_unit": "days",
        "Date_num": start.astype("int64") // 10**9, "Year": start.year.astype(float),
        "Month": start.month.astype(float), "Season": "",
        "POC_converted [mg/m-2/d-1]": flux.round(3), "POC_method": "", "POC_comment": "",
        "Instrument": instrument, "General_category": cat,
        "ID_Publisher": "synthetic", "Reference": "Synthetic, P. (2026). A, test, reference with commas.",
        "Investigator": "", "POC_raw": flux.round(3), "POC_raw_sd": "", "POC_raw_unit": "mg/m**2/day",
        "POC_raw_qc": "", "Flux_total": "", "Flux_total_unit": "", "POC_short_name_PANGAEA": "",
        "POC_name_PANGAEA": "", "ID": np.arange(1, n + 1)})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, index=False)
    return path


def tutorial_files(directory=None, seamask=None, overwrite=False):
    """Synthetic stand-ins for every input of the tutorial notebook, in
    ``directory`` (default ``<data>/synthetic/tutorial``): returns ``(model_files,
    obs_files)`` with the same keys as :func:`pypisces.model_files` and
    :func:`pypisces.obs_files`, so the rest of the notebook is the same for
    synthetic and real data. Files are written once (``overwrite=True`` to
    write them again). ``seamask``: 1° sea mask for real coastlines (e.g.
    the RECCAP2 ``seamask``)."""
    import os
    from .paths import synthetic_dir
    d = synthetic_dir("tutorial") if directory is None else os.fspath(directory)   # own folder: the demo
                                                                                  # writes other files in synthetic/
    os.makedirs(d, exist_ok=True)
    p = lambda *a: os.path.join(d, *a)                                       # noqa: E731
    stamp = p(".tutorial_files_complete_v11")          # v11: limitation diagnostics in diad_T
    if overwrite or not os.path.exists(stamp):
        f = write_demo_files(d, seamask=seamask)                             # grid, ptrc, grid_T/U/V, WOA, MLD...
        mesh = xr.open_dataset(f["mesh"])
        make_icemod(mesh, nyears=10, start="1995-01-01").to_netcdf(p("ORCA2_1m_icemod.nc"))
        make_diad_co2(mesh, start="1995-01-01", nyears=10).to_netcdf(p("ORCA2_1m_diad_T.nc"))
        make_glodap_mapped_like(p("glodap_mapped"), seamask=seamask)
        make_chau2022_like(p("chau2022", "chau2022_my_like.nc"), "1995-01", "2004-12", seamask=seamask)
        make_nsidc_like(p("nsidc"))
        make_nsidc0051_like(p("nsidc0051"), ("north", "south"), "monthly", "1995-01-01", "2004-12-31", seamask=seamask)
        make_socat_like("monthly").to_netcdf(p("SOCAT_like_monthly.nc"))
        make_glodap_like(n=30000).to_netcdf(p("GLODAP_like.nc"))
        make_phc_like(p("phc3.0_annual_like.nc"), "annual", seamask=seamask)
        make_phc_like(p("phc3.0_seasonal_like.nc"), "seasonal", seamask=seamask)
        make_dfe_like(p("Monthly_dFe_V2_like.nc"), seamask=seamask)
        make_datarepo_like(p("pypisces_data"), seamask=seamask)
        psi_t = add_amoc_to_gridV(p("ORCA2_1m_grid_V.nc"), f["mesh"], p("ORCA2_1m_diaptr.nc"))
        gv_t = xr.open_dataset(p("ORCA2_1m_grid_V.nc")).time_counter.values
        make_rapid_like(p("rapid", "moc_transports_like.nc"), xr.DataArray(psi_t, dims="time", coords={"time": gv_t}))
        make_rapid_transports_like(p("pypisces_data", "amoc", "RAPID_transports_v2024-2.nc"),
                                   xr.DataArray(psi_t, dims="time", coords={"time": gv_t}))
        add_bgc_to_ptrc(p("ORCA2_1m_ptrc_T.nc"))
        make_chau2022_like(p("pypisces_data", "co2", "dataset_CO2_Chauetal2020.nc"), "1995-01", "2004-12",
                           seamask=seamask)
        make_takahashi2009_like(p("pypisces_data", "co2", "CO2flux2018Takahashi2009.txt"), seamask=seamask)
        add_poc_to_ptrc(p("ORCA2_1m_ptrc_T.nc"))
        make_poc_flux_like(p("pypisces_data", "poc", "Global_POC_Database_2026-08-14.csv"), mesh=mesh)
        for v in "piA":
            make_woa(v, seamask=seamask).to_netcdf(p(f"woa_{v}00.nc"))
            make_woa(v, seamask=seamask, monthly=True).to_netcdf(p(f"woa_{v}_monthly.nc"))
        open(stamp, "w").write("synthetic tutorial files complete\n")
    pft_stamp = p(".pft_diad_v1")                       # NCHL/DCHL and INTPPPHYN/D in diad_T
    if overwrite or not os.path.exists(pft_stamp):
        add_pft_to_diad(p("ORCA2_1m_diad_T.nc"), p("ORCA2_1m_ptrc_T.nc"))
        open(pft_stamp, "w").write("phytoplankton groups in diad_T\n")
    min_stamp = p(".minerals_v1")                       # CAL and GSI in ptrc_T
    if overwrite or not os.path.exists(min_stamp):
        with xr.open_dataset(p("ORCA2_1m_ptrc_T.nc")) as _pt:
            has = "CAL" in _pt
        if not has:
            add_poc_to_ptrc(p("ORCA2_1m_ptrc_T.nc"))
        open(min_stamp, "w").write("CAL and GSI in ptrc_T\n")
    poc_stamp = p(".poc_flux_v2")                      # v2: every kind of the database (traps, 234Th, cores...)
    if overwrite or not os.path.exists(poc_stamp):
        make_poc_flux_like(p("pypisces_data", "poc", "Global_POC_Database_2026-08-14.csv"),
                           mesh=xr.open_dataset(p("mesh_mask.nc")))
        open(poc_stamp, "w").write("synthetic POC flux database v2\n")
    model = {"mesh": p("mesh_mask.nc"), "ptrc": p("ORCA2_1m_ptrc_T.nc"), "diad": p("ORCA2_1m_diad_T.nc"),
             "gridT": p("ORCA2_1m_grid_T.nc"), "gridU": p("ORCA2_1m_grid_U.nc"), "gridV": p("ORCA2_1m_grid_V.nc"),
             "icemod": p("ORCA2_1m_icemod.nc"), "ssh": p("ORCA2_1m_SSH.nc"), "diaptr": p("ORCA2_1m_diaptr.nc")}
    obs = {"woa_t": p("woa_t00.nc"), "woa_s": p("woa_s00.nc"), "woa_o": p("woa_o00.nc"), "woa_n": p("woa_n00.nc"),
           "woa_p": p("woa_p00.nc"), "woa_i": p("woa_i00.nc"), "woa_A": p("woa_A00.nc"),
           "woa_monthly": {v: p(f"woa_{v}_monthly.nc") for v in "notspiA"},
           "socat": p("SOCAT_like_monthly.nc"), "glodap": p("GLODAP_like.nc"), "glodap_mapped": p("glodap_mapped"),
           "mld_deboyer": p("mld_dr003_ref10m_like.nc"), "mld_sallee": p("GlobalML_Climato_like.mat"),
           "mld_sallee_trend": p("GlobalML_Trend_like.mat"),
           "nsidc": p("nsidc"), "nsidc0051": p("nsidc0051"),
           "chau2022": p("pypisces_data", "co2", "dataset_CO2_Chauetal2020.nc"), "chau2022_cmems": p("chau2022"),
           "takahashi2009": p("pypisces_data", "co2", "CO2flux2018Takahashi2009.txt"),
           "altimetry": p("cmems_like_altimetry_monthly.nc"),
           "phc_annual": p("phc3.0_annual_like.nc"), "phc_seasonal": p("phc3.0_seasonal_like.nc"),
           "dfe": p("Monthly_dFe_V2_like.nc"),
           "npp_cbpm": p("pypisces_data", "npp", "CBPM_CLIM.mat"), "npp_vgpm": p("pypisces_data", "npp", "VGPM_CLIM.mat"),
           "chl_johnson2013": p("pypisces_data", "chl"),
           "chl_occci_arctic": p("pypisces_data", "chl", "OCCCI_CLIMATOLOGY_2000_2019_May_Sept_Mean_CHL_025deg.nc"),
           "npp_arctic_lewis": p("pypisces_data", "npp", "NPP_ARRIGO_2003_2018_reg.npy"),
           "npp_arctic_cmems": p("pypisces_data", "npp", "NPP_CMEMS_2003_2018_reg.npy"),
           "maredat": p("pypisces_data", "maredat"),
           "rapid": p("pypisces_data", "amoc", "RAPID_transports_v2024-2.nc"),
           "poc": p("pypisces_data", "poc", "Global_POC_Database_2026-08-14.csv")}
    return model, obs


def make_cmip6_like(root, mesh, years=(2000, 2001), overwrite=False):
    """Synthetic CMIP6 archive (directory layout of the real one) with two
    models, to test :mod:`pypisces.cmip6` without data:

    * ``FAKE-ORCA`` (institution ``FAKE``, ``r1i1p1f1``, ``gn``): a curvilinear
      grid (every other point of the synthetic ORCA mesh), depth in m,
      ``areacello``; 3-D T, S, NO3, PO4, Si, O2; 2-D NPP, POC / CaCO3 / opal
      export, CO2 flux, pCO2, MLD; ``msftmz`` (Atlantic, global);
    * ``FAKE-REG`` (``r1i1p1f2``, ``gr``): a regular 4° grid, depth in
      **centimetres** (as CESM), chlorophyll in kg m-3, no ``areacello``.

    Values: the analytic fields of this module with a model-specific bias, in
    the CMIP6 units (mol m-3, mol m-2 s-1, kg m-2 s-1, Pa, kg s-1). ``mesh``:
    path of the synthetic mesh mask. Returns ``root``."""
    import os
    stamp = os.path.join(root, ".cmip6_like_v2")
    if os.path.exists(stamp) and not overwrite:
        return root
    from .grid import ORCAGrid
    from .regrid import PointInterpolator
    g = ORCAGrid.from_meshmask(mesh)
    times = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-01", freq="MS") + pd.Timedelta(days=14)
    tunits = dict(units="days since 1850-01-01", calendar="noleap")
    mgc = 12.011e3 * 86400.0

    def write(model, inst, member, grid_label, table, var, da, extra=None):
        exp = "historical" if table != "Ofx" else "piControl"
        d = os.path.join(root, "CMIP", inst, model, exp, member, table, var, grid_label, "v20190101")
        os.makedirs(d, exist_ok=True)
        dates = f"_{years[0]}01-{years[1]}12" if table != "Ofx" else ""
        ds = xr.Dataset({var: da}, coords=extra or {})
        enc = {var: {"zlib": True, "complevel": 1, "dtype": "f4"}}
        if "time" in ds.dims:
            enc["time"] = tunits
        ds.to_netcdf(os.path.join(d, f"{var}_{table}_{model}_{exp}_{member}_{grid_label}{dates}.nc"), encoding=enc)

    # ------------------------------------------------------------ FAKE-ORCA (curvilinear)
    sl = (slice(None, None, 2), slice(None, None, 2))
    lon, lat = g.lon.values[sl], g.lat.values[sl]
    z = g.depth.values
    m3 = g.mask.values[(slice(None),) + sl]
    bathy = g.bathymetry.values[sl]
    zz = z[:, None, None]
    coords2 = {"latitude": (("j", "i"), lat), "longitude": (("j", "i"), lon)}
    coords3 = dict(coords2, lev=("lev", z, {"units": "m", "positive": "down"}))
    rng = np.random.default_rng(3)

    def field3(fun, bias, scale, month=None):
        out = []
        for t in times:
            v = fun(lon[None], lat[None], zz, t.month + 0.5) if month else fun(lon[None], lat[None], zz)
            out.append(np.where(m3, (v * bias + 0.02 * rng.standard_normal(v.shape) * np.abs(v)) * scale, np.nan))
        return np.array(out, "f4")

    def field2(fun, scale, mask=None):
        mk = m3[0] if mask is None else mask
        return np.array([np.where(mk, fun(t) * scale, np.nan) for t in times], "f4")

    d4, d3 = ("time", "lev", "j", "i"), ("time", "j", "i")
    fo = dict(model="FAKE-ORCA", inst="FAKE", member="r1i1p1f1", grid_label="gn")
    mk = lambda arr, dims, units: xr.DataArray(arr, dims=dims, attrs={"units": units})     # noqa: E731
    for var, fun, bias, scale, units, month in (
            ("thetao", analytic_pt, 1.03, 1.0, "degC", True), ("so", analytic_sp, 1.0, 1.0, "0.001", False),
            ("no3", analytic_no3, 1.15, 1e-3, "mol m-3", True), ("po4", analytic_po4, 1.1, 1e-3, "mol m-3", True),
            ("si", analytic_si, 0.9, 1e-3, "mol m-3", True), ("o2", analytic_o2, 0.92, 1e-3, "mol m-3", False)):
        write(table="Omon", var=var, da=mk(field3(fun, bias, scale, month), d4, units), extra=dict(coords3, time=times),
              **fo)
    flux2 = (("intpp", lambda t: 0.9 * analytic_npp(lon, lat, t.month + 0.5) / mgc, "mol m-2 s-1"),
             ("epc100", lambda t: 0.18 * analytic_npp(lon, lat, t.month + 0.5) / mgc, "mol m-2 s-1"),
             ("epcalc100", lambda t: 0.012 * analytic_npp(lon, lat, t.month + 0.5) / mgc, "mol m-2 s-1"),
             ("epsi100", lambda t: 0.02 * analytic_npp(lon, lat, t.month + 0.5) / mgc
              * (1 + 3 * np.exp(-((lat + 58) / 8) ** 2)), "mol m-2 s-1"),
             ("fgco2", lambda t: -0.065 * (analytic_spco2(lon, lat, t) - 370) / (365.25 * 86400) * 12.011e-3,
              "kg m-2 s-1"),
             ("spco2", lambda t: analytic_spco2(lon, lat, t) * 0.101325, "Pa"),
             ("mlotst", lambda t: analytic_mld(lon, lat, t.month + 0.5), "m"))
    for var, fun, units in flux2:
        write(table="Omon", var=var, da=mk(field2(fun, 1.0), d3, units), extra=dict(coords2, time=times), **fo)
    from .regrid import EARTH_RADIUS_KM
    area = (EARTH_RADIUS_KM * 1e3 * np.deg2rad(4.0)) ** 2 * np.cos(np.deg2rad(lat))
    write(table="Ofx", var="areacello", da=xr.DataArray(area.astype("f4"), dims=("j", "i"), attrs={"units": "m2"}),
          extra=coords2, **fo)
    blat = np.arange(-34.0, 80.0, 2.0)
    prof = np.sin(np.pi * np.clip(z / 4000.0, 0, 1))[:, None] * np.exp(-((blat - 35) / 25) ** 2)[None]
    psi = np.array([[17e9 * prof, 12e9 * prof] for _ in times], "f4")
    write(table="Omon", var="msftmz",
          da=xr.DataArray(psi, dims=("time", "basin", "lev", "lat"), attrs={"units": "kg s-1"}),
          extra={"time": times, "basin": ("basin", np.array(["atlantic_arctic_ocean", "global_ocean"])),
                 "lev": ("lev", z, {"units": "m"}), "lat": blat}, **fo)

    # ------------------------------------------------------------ FAKE-REG (regular 4°, depth in cm)
    rlon, rlat = np.arange(-178.0, 180.0, 4.0), np.arange(-88.0, 90.0, 4.0)
    LON, LAT = np.meshgrid(rlon, rlat)
    nn = PointInterpolator(g.lon.values, g.lat.values, LON, LAT, method="nearest", src_valid=g.mask2d.values)
    bnear = g.bathymetry.values.ravel()[nn.idx[:, 0]].reshape(LON.shape)
    dist_ok = nn.w[:, 0].reshape(LON.shape) > 0
    zr = np.array([5, 15, 30, 50, 75, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 4000, 5000], float)
    wet = (zr[:, None, None] <= np.where(dist_ok, bnear, -1)[None])
    fr = dict(model="FAKE-REG", inst="FAKE", member="r1i1p1f2", grid_label="gr")
    c3 = {"lat": rlat, "lon": rlon, "lev": ("lev", zr * 100.0, {"units": "centimeters", "positive": "down"})}
    c2 = {"lat": rlat, "lon": rlon}
    for var, fun, bias, scale, units, month in (
            ("thetao", analytic_pt, 0.97, 1.0, "degC", True), ("so", analytic_sp, 1.0, 1.0, "0.001", False),
            ("no3", analytic_no3, 0.85, 1e-3, "mol m-3", True), ("po4", analytic_po4, 0.9, 1e-3, "mol m-3", True),
            ("si", analytic_si, 1.2, 1e-3, "mol m-3", True), ("o2", analytic_o2, 1.05, 1e-3, "mol m-3", False)):
        arr = np.array([np.where(wet, (fun(LON[None], LAT[None], zr[:, None, None], t.month + 0.5) if month
                                       else fun(LON[None], LAT[None], zr[:, None, None])) * bias * scale, np.nan)
                        for t in times], "f4")
        write(table="Omon", var=var, da=xr.DataArray(arr, dims=("time", "lev", "lat", "lon"), attrs={"units": units}),
              extra=dict(c3, time=times), **fr)
    for var, fun, units in (
            ("intpp", lambda t: 1.15 * analytic_npp(LON, LAT, t.month - 0.5) / mgc, "mol m-2 s-1"),
            ("epc100", lambda t: 0.12 * analytic_npp(LON, LAT, t.month - 0.5) / mgc, "mol m-2 s-1"),
            ("chlos", lambda t: 0.3e-6 * (analytic_npp(LON, LAT, t.month + 0.5) / 300) ** 1.2, "kg m-3"),
            ("fgco2", lambda t: -0.05 * (analytic_spco2(LON, LAT, t) - 372) / (365.25 * 86400) * 12.011e-3,
             "kg m-2 s-1"),
            ("mlotst", lambda t: 1.3 * analytic_mld(LON, LAT, t.month + 0.5), "m")):
        arr = np.array([np.where(wet[0], fun(t), np.nan) for t in times], "f4")
        write(table="Omon", var=var, da=xr.DataArray(arr, dims=("time", "lat", "lon"), attrs={"units": units}),
              extra=dict(c2, time=times), **fr)
    open(stamp, "w").write("synthetic CMIP6 archive\n")
    return root
