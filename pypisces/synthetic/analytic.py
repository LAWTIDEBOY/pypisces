"""Analytic fields of the synthetic case (tracers, physics, production, currents, CO2, limitation)."""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from ..grid import wrap_lon
from ..regrid import WOA_DEPTHS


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


def overturning_velocity(grid, times, psi0=17.0, seed=31, trend=-0.3):
    """Meridional velocity (time, depth, y, x) on the aligned ``grid`` (V
    points) of a synthetic AMOC: in the Atlantic (:func:`pypisces.amoc.atlantic_mask`),
    on every column deeper than 1500 m, uniform northward flow above 1000 m
    and a compensating southward flow below (zero net transport per column),
    scaled so that the stream function at 1000 m equals
    ``psi(t) * exp(-((lat - 35) / 28)**2)`` (Sv), tapered to 0 at 34°S.
    ``psi(t) = psi0 + 1.5 sin(seasonal) + trend (Sv/yr) + noise``.
    Returns (v, psi_t) with psi_t the prescribed series (Sv) at 1000 m."""
    from ..amoc import _e3v, _vpoint_basin, atlantic_mask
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



def _poc_flux_truth(lat, month, z, scale=0.2, b=0.86):
    """POC flux (mg C m-2 d-1) of the synthetic cases: a fraction of the NPP
    exported at 100 m, Martin attenuation below (constant above)."""
    f100 = scale * analytic_npp(0.0 * np.asarray(lat, float), lat, month)
    return f100 * (np.maximum(np.asarray(z, float), 100.0) / 100.0) ** -b
