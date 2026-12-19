"""Synthetic observation files with the layout of the real products."""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from ..grid import wrap_lon
from ..regrid import WOA_DEPTHS
from ._base import _bathy, _land, _land_from_seamask, _sample_regular_mask
from .analytic import _eddies, _poc_flux_truth, analytic_dfe, analytic_geostrophy, analytic_mld, analytic_no3, analytic_o2, analytic_po4, analytic_pt, analytic_si, analytic_sp, analytic_spco2, analytic_ssh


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
    from ..nsidc0051 import GRIDS, CELL, POLE_HOLE, nsidc0051_grid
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


def make_glodap_mapped_like(directory, seamask=None, layout="archive", seed=13):
    """Write GLODAPv2.2016b mapped-like files to test the readers offline.

    ``layout="archive"``: one file per variable named
    ``GLODAPv2.2016b.<var>.nc`` with dims (depth_surface, lat, lon), a
    ``Depth`` variable, longitudes 20.5-379.5 and ``<var>_error`` fields, as
    in the NCEI archive; ``"erddap"``: one file with all variables, dims
    (depth, latitude, longitude) where depth is the surface index 0-32.
    Concentrations in µmol/kg; temperature in situ."""
    import os
    from ..glodap_mapped import GLODAP_DEPTHS, GLODAP_MAPPED_VARIABLES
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
