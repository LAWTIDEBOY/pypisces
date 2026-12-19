"""Synthetic CMIP6 archive."""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from ..grid import wrap_lon
from ..regrid import WOA_DEPTHS
from .analytic import analytic_mld, analytic_no3, analytic_npp, analytic_o2, analytic_po4, analytic_pt, analytic_si, analytic_sp, analytic_spco2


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
    from ..grid import ORCAGrid
    from ..regrid import PointInterpolator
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
    from ..regrid import EARTH_RADIUS_KM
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
