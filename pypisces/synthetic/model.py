"""Synthetic NEMO / PISCES output files (ptrc_T, grid_T/U/V, diad_T, icemod)."""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from ..grid import wrap_lon
from ..regrid import WOA_DEPTHS
from .analytic import _eddies, _poc_flux_truth, analytic_alk, analytic_dfe, analytic_dic, analytic_geostrophy, analytic_mld, analytic_nh4, analytic_no3, analytic_npp, analytic_o2, analytic_plankton, analytic_po4, analytic_pt, analytic_si, analytic_sp, analytic_spco2, analytic_ssh, overturning_velocity, synthetic_limitation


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


def _face_direction(lon_a, lat_a, lon_b, lat_b, lon_p, lat_p):
    """Unit vector (east, north) at point p of the direction a -> b."""
    from ..grid import lonlat_to_xyz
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
    from ..grid import ORCAGrid
    lon_t, lat_t = mesh.glamt[0].values, mesh.gphit[0].values
    z = mesh.gdept_1d[0].values
    tm = mesh.tmask[0].values.astype(bool)
    lon_e, lat_e = np.roll(lon_t, -1, 1), np.roll(lat_t, -1, 1)
    lon_n = np.concatenate([lon_t[1:], 2 * lon_t[-1:] - lon_t[-2:-1]], 0)
    lat_n = np.concatenate([lat_t[1:], np.minimum(2 * lat_t[-1:] - lat_t[-2:-1], 89.999)], 0)
    from ..grid import _sphere_mid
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


def add_amoc_to_gridV(gridV_path, mesh_path, diaptr_path=None, psi0=17.0):
    """Add the synthetic AMOC of :func:`overturning_velocity` to the
    ``vomecrty`` of a grid_V file (in place), and write a NEMO ``diaptr``-like
    file (``zomsfatl``, dims time_counter/depthw/y/x=1, ``nav_lat``) computed
    from the same velocities. Returns the prescribed series (Sv)."""
    import os
    from ..amoc import moc_offline
    from ..grid import ORCAGrid
    from ..io import open_nemo
    grid = ORCAGrid.from_meshmask(mesh_path)
    gv = xr.load_dataset(gridV_path)
    times = pd.DatetimeIndex(gv.time_counter.values)
    v, psi_t = overturning_velocity(grid, times, psi0=psi0)
    from ..amoc import _e3v, _vpoint_basin, atlantic_mask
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
