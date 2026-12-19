"""Every input of the tutorial and assessment notebooks, written once."""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from ..grid import wrap_lon
from ..regrid import WOA_DEPTHS
from .model import add_amoc_to_gridV, add_bgc_to_ptrc, add_pft_to_diad, add_poc_to_ptrc, make_currents, make_diad_co2, make_gridT, make_icemod, make_ptrc
from .observations import make_altimetry, make_chau2022_like, make_dfe_like, make_glodap_like, make_glodap_mapped_like, make_mld_deboyer_like, make_mld_sallee_like, make_mld_sallee_trend_like, make_nsidc0051_like, make_nsidc_like, make_phc_like, make_poc_flux_like, make_rapid_like, make_rapid_transports_like, make_socat_like, make_takahashi2009_like, make_woa
from .repository import make_datarepo_like
from .grids import make_meshmask, make_tripolar_meshmask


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


def tutorial_files(directory=None, seamask=None, overwrite=False):
    """Synthetic stand-ins for every input of the tutorial notebook, in
    ``directory`` (default ``<data>/synthetic/tutorial``): returns ``(model_files,
    obs_files)`` with the same keys as :func:`pypisces.model_files` and
    :func:`pypisces.obs_files`, so the rest of the notebook is the same for
    synthetic and real data. Files are written once (``overwrite=True`` to
    write them again). ``seamask``: 1° sea mask for real coastlines (e.g.
    the RECCAP2 ``seamask``)."""
    import os
    from ..paths import synthetic_dir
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


def perturbed_run(directory=None, source=None, overwrite=False):
    """A second synthetic run, for the run comparisons: copies of the
    tutorial ``ptrc_T``, ``grid_T`` and ``diad_T`` (2000–2001) with an
    "experiment" applied: 0.3 °C warmer, deeper mixed layers (+10 %), less
    NO3 and PO4 (−10 %), more iron (+20 %), O2 −8 mmol/m3 below 200 m, more
    diatom production (+15 %), 15 % less POC export, 10 % more CaCO3 and
    opal, CO2 uptake −5 %. The other files (mesh, grid_U/V, icemod...) are
    shared with the tutorial run. ``source``: the model files of
    :func:`tutorial_files` (made if needed). Returns the model files of the
    new run."""
    src = source or tutorial_files()[0]
    d = directory or os.path.join(os.path.dirname(src["ptrc"]), "run_B")
    os.makedirs(d, exist_ok=True)
    out = dict(src)
    stamp = os.path.join(d, ".perturbed_v1")

    def write(kind, fn):
        path = os.path.join(d, os.path.basename(src[kind]))
        out[kind] = path
        if os.path.exists(stamp) and not overwrite:
            return
        with xr.open_dataset(src[kind], chunks={"time_counter": 6}) as ds:
            if "time_counter" in ds.dims:
                ds = ds.sel(time_counter=slice("2000-01-01", "2001-12-31"))
            new = fn(ds)
            enc = {v: {"zlib": True, "complevel": 1} for v in new.data_vars if new[v].dtype.kind == "f"}
            new.to_netcdf(path + ".tmp", encoding=enc)
        os.replace(path + ".tmp", path)

    def ptrc(ds):
        ds = ds.copy()
        z = ds["deptht"] if "deptht" in ds.coords else ds[[c for c in ds.coords if "depth" in c][0]]
        for v, f in (("NO3", 0.9), ("PO4", 0.9), ("Fer", 1.2), ("PHY2", 1.15), ("POC", 0.85), ("GOC", 0.85),
                     ("EXPC", 0.85), ("CAL", 1.1), ("GSI", 1.1)):
            if v in ds:
                ds[v] = (ds[v] * f).assign_attrs(ds[v].attrs)
        if "O2" in ds:
            ds["O2"] = (ds["O2"] - 8.0 * (z > 200)).clip(min=0).where(ds["O2"] != 0, 0.0).assign_attrs(ds["O2"].attrs)
        return ds

    def gridT(ds):
        ds = ds.copy()
        for v in ("votemper", "thetao", "toce"):
            if v in ds:
                ds[v] = (ds[v] + 0.3).where(ds[v] != 0, 0.0).assign_attrs(ds[v].attrs)
        for v in ("mldr10_3", "mldr10_1"):
            if v in ds:
                ds[v] = (ds[v] * 1.1).assign_attrs(ds[v].attrs)
        return ds

    def diad(ds):
        ds = ds.copy()
        for v, f in (("INTPPPHYD", 1.15), ("DCHL", 1.15), ("Cflx", 0.95)):
            if v in ds:
                ds[v] = (ds[v] * f).assign_attrs(ds[v].attrs)
        if "INTPPPHYN" in ds and "INTPPPHYD" in ds and "INTPP" in ds:
            ds["INTPP"] = (ds["INTPPPHYN"] + ds["INTPPPHYD"]).assign_attrs(ds["INTPP"].attrs)
        return ds

    write("ptrc", ptrc)
    write("gridT", gridT)
    write("diad", diad)
    if not os.path.exists(stamp) or overwrite:
        open(stamp, "w").write("perturbed synthetic run\n")
    return out
