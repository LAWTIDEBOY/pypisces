"""Build the general-assessment notebooks of a model run against observations
(run: python build_assessment.py, then execute them with jupyter nbconvert).

1_physics.ipynb            temperature, salinity, mixed-layer depth, sea ice
2_nutrients_oxygen.ipynb   O2, AOU, NO3, PO4, Si, NH4, dFe
3_carbonate.ipynb          DIC, alkalinity, surface pCO2, air-sea CO2 fluxes
4_ecosystem.ipynb          chlorophyll a, net primary production, plankton biomass (MAREDAT)

For each variable: one 3-panel map figure per depth (model, observations,
model - observations: ``pp.map_comparison``), a Taylor diagram (global and per
ocean basin), mean profiles per ocean (RECCAP2 basins), a time series
(interannual and seasonal) when the observations allow it, and the
latitudinal distribution (zonal mean).
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))


class Book:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def write(self, name):
        nb = nbf.v4.new_notebook(cells=self.cells, metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}})
        nbf.write(nb, os.path.join(HERE, name))
        print("written", name, "with", len(self.cells), "cells")


INTRO = r"""
All the figures of one variable follow the same pattern:

| figure | function | what it shows |
|---|---|---|
| maps | `pp.map_comparison` | model, observations and model − observations in one figure, common points only, shared colour scale, symmetric difference scale; bias, RMSE, correlation and std ratio in the title |
| Taylor diagram | `pp.plot_taylor` | global ocean and the five RECCAP2 basins (all levels, volume-weighted for 3-D fields) |
| profiles | `pp.plot_basin_profiles` | mean profile in the Atlantic, Pacific, Indian, Arctic and Southern oceans (RECCAP2 `open_ocean` mask) |
| time series | `pp.area_series` + `pp.plot_series_comparison` | interannual (monthly and annual means) and seasonal cycle, when the observations have a time axis or monthly climatology |
| latitudinal distribution | `pp.plot_zonal_comparison` | zonal means over the common points |

`pp.assess_field(model, obs, grid, name, depths=MAP_DEPTHS)` draws the maps, the Taylor diagram, the profiles and the
zonal mean of one variable in one call and returns its statistics; `pp.summary_table` gathers them at the end. The model
is regridded once onto each observation grid (`pp.on_obs_grid`, weights reused) and interpolated to the observed levels.
The observations are converted to the model units (mmol/m³ for PISCES tracers, with the in-situ density from TEOS-10).
"""

SETUP = r"""
import os, glob, warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from IPython.display import display
import pypisces as pp
from pypisces import synthetic
warnings.filterwarnings("ignore", category=RuntimeWarning)
%matplotlib inline
plt.rcParams["figure.dpi"] = 72                  # keeps the notebooks small; raise it for sharper figures

MACHINE = pp.machine_config()                     # known machine (sxioga, sxest): its run and mesh mask
USE_SYNTHETIC = MACHINE is None                   # True: synthetic test case; False: your own run
if MACHINE is not None:
    RUN, CONFIG, FREQ, MESH = MACHINE["run"], MACHINE["config"], MACHINE["freq"], MACHINE["mesh"]
    print("machine", MACHINE["name"], "->", RUN, "| mesh", MESH)
else:
    RUN, CONFIG, FREQ = "/path/to/my_run/", "ORCA2", "1m"
    MESH = "/path/to/mesh_mask.nc"

YEARS = None                    # e.g. (2010, 2019): model years averaged; None = all years
CACHE = True                    # time means computed once and saved in data/derived
MAP_DEPTHS = (0, 200, 1000)     # depths of the maps of 3-D fields (m)
MODEL_LABEL = "Model"

model_files = pp.model_files(RUN, CONFIG, FREQ, mesh=MESH)
obs_files = pp.obs_files()
mask_files = pp.download_masks()
if USE_SYNTHETIC:                                 # same keys, synthetic files in data/synthetic/tutorial
    model_files, obs_files = synthetic.tutorial_files(seamask=xr.open_dataset(mask_files["reccap2"]).seamask)
grid = pp.ORCAGrid.from_meshmask(model_files["mesh"])
pp.plotting.MAP_DEFAULTS["land_mask"] = grid


def have(path):
    # observation file(s) present: a file, a folder with files, or a list of files
    if isinstance(path, (list, tuple)):
        return len(path) > 0 and all(have(p) for p in path)
    return bool(path) and (os.path.isfile(path) or (os.path.isdir(path) and len(os.listdir(path)) > 0))


results = {}                                      # statistics of every variable (summary table at the end)
print("model:", model_files["mesh"], "| data folder:", pp.data_dir())
"""

SUMMARY = r"""
summary = pp.summary_table(results)
summary.round(3)
"""

# ====================================================================== 1. Physics
b = Book()
b.md(r"""
# General assessment 1: physics

Temperature and salinity (World Ocean Atlas 2023), mixed-layer depth (de Boyer Montégut 2023, Sallée et al. 2021)
and sea ice (NSIDC Sea Ice Index and NSIDC-0051 concentration maps).
""" + INTRO)
b.code(SETUP)
b.md(r"""
## Model fields

The time means are read once (`pp.cached_model`). WOA temperature is in situ: it is converted to potential
temperature (`pp.potential_temperature`, TEOS-10), the variable of NEMO EOS-80 outputs. Salinity is practical
salinity on both sides.
""")
b.code(r"""
T = pp.open_nemo(model_files["gridT"], grid=grid)
TEMP, SAL = pp.find_model_ts(T)
T_mean = pp.cached_model(T[[TEMP, SAL]], "mean", years=YEARS, cache=CACHE)
t_an, s_an = pp.open_woa(obs_files["woa_t"], "t"), pp.open_woa(obs_files["woa_s"], "s")
theta_woa = pp.potential_temperature(t_an, s_an)                   # in situ -> potential temperature
theta_mod = T_mean[TEMP].assign_attrs(units="degC", long_name="Potential temperature")
sal_mod = T_mean[SAL].assign_attrs(units="", long_name="Practical salinity")
sal_woa = s_an.assign_attrs(units="")
""")

b.md("## 1. Potential temperature vs WOA23")
b.code(r"""
results["Temperature"] = pp.assess_field(theta_mod, theta_woa, grid, "Potential temperature", units="°C",
                                         depths=MAP_DEPTHS, cmap="RdYlBu_r", obs_label="WOA23",
                                         model_label=MODEL_LABEL)
""")
b.md(r"""
**Time series.** WOA is a climatology: the model monthly sea-surface temperature (global mean over the points with
observations) is shown over the whole run, and its seasonal cycle against the WOA monthly climatology.
""")
b.code(r"""
woa_monthly = obs_files["woa_monthly"]
if have(woa_monthly["t"]) and have(woa_monthly["s"]):
    tm = pp.open_woa(woa_monthly["t"], "t").sel(depth=0)
    sm = pp.open_woa(woa_monthly["s"], "s").sel(depth=0)
    sst_woa = pp.potential_temperature(tm, sm)
    sst_mod = T[TEMP].isel(depth=0)
    if YEARS:
        sst_mod = sst_mod.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    ms, os_ = pp.area_series(sst_mod, grid, sst_woa)
    fig, axes, st = pp.plot_series_comparison(ms, os_, name="Global mean SST", units="°C", obs_label="WOA23",
                                              model_label=MODEL_LABEL)
    # same in the northern and southern hemispheres
    for hemi, sel in (("north of 30°N", sst_woa.lat > 30), ("south of 30°S", sst_woa.lat < -30)):
        ms, os_ = pp.area_series(sst_mod, grid, sst_woa, region=sel)
        pp.plot_series_comparison(ms, os_, name=f"SST {hemi}", units="°C", obs_label="WOA23", model_label=MODEL_LABEL)
else:
    print("skipped: WOA monthly temperature/salinity not downloaded (download_observations, section 1b of the tutorial)")
""")

b.md("## 2. Salinity vs WOA23")
b.code(r"""
results["Salinity"] = pp.assess_field(sal_mod, sal_woa, grid, "Practical salinity", units="",
                                      depths=MAP_DEPTHS, cmap="viridis", obs_label="WOA23", model_label=MODEL_LABEL)
""")
b.code(r"""
if have(woa_monthly["s"]):
    sss_mod = T[SAL].isel(depth=0)
    if YEARS:
        sss_mod = sss_mod.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    ms, os_ = pp.area_series(sss_mod, grid, sm.assign_attrs(units=""))
    pp.plot_series_comparison(ms, os_, name="Global mean SSS", units="", obs_label="WOA23", model_label=MODEL_LABEL);
""")

b.md(r"""
## 3. Mixed-layer depth vs the observed climatologies

The model MLD (`mldr10_3`: σ0 + 0.03 kg/m³ from 10 m, the atlas criterion; or computed from T/S with
`pp.mixed_layer_depth`) is compared with the de Boyer Montégut (2023) and Sallée et al. (2021) monthly
climatologies: maps in March and September (winter in each hemisphere), Taylor diagram over all months, the seasonal
cycle per hemisphere, and the zonal means in March and September.
""")
b.code(r"""
atlases = {}
if have(obs_files["mld_deboyer"]):
    atlases["de Boyer Montégut (2023)"] = pp.open_mld_deboyer(obs_files["mld_deboyer"]).mld
if have(obs_files["mld_sallee"]):
    atlases["Sallée et al. (2021)"] = pp.open_mld_sallee(obs_files["mld_sallee"]).mld
mld_name = pp.find_model_mld(T)
mld = T[mld_name]
if YEARS:
    mld = mld.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
mld_clim = pp.cached_model(mld, "climatology", cache=CACHE)
mld_clim = (mld_clim[mld_name] if isinstance(mld_clim, xr.Dataset) else mld_clim).assign_attrs(units="m")
print("model MLD:", mld_name, "| atlases:", list(atlases))
""")
b.code(r"""
for k, atl in atlases.items():
    results[f"MLD ({k})"] = pp.assess_field(mld_clim, atl.assign_attrs(units="m"), grid, "Mixed-layer depth", units="m",
                                            months=[3, 9], cmap="viridis_r", zonal_months={"March": 3, "September": 9},
                                            obs_label=k, model_label=MODEL_LABEL, vmin=0, vmax=300)
""")
b.code(r"""
for k, atl in atlases.items():
    for hemi, sel in (("north of 40°N", atl.lat > 40), ("tropics 20°S-20°N", abs(atl.lat) < 20),
                      ("south of 40°S", atl.lat < -40)):
        ms, os_ = pp.area_series(mld, grid, atl, region=sel)
        pp.plot_series_comparison(ms, os_, name=f"MLD {hemi}", units="m", obs_label=k, model_label=MODEL_LABEL)
""")

b.md(r"""
## 4. Sea ice

**Extent and area vs the NSIDC Sea Ice Index** (interannual and seasonal, 10⁶ km²; extent = area of the cells with
at least 15 % ice). **Concentration maps vs NSIDC-0051** (25 km polar stereographic grids, monthly climatology of the
model years): maps in March and September in both hemispheres, Taylor diagram and latitudinal distribution.
""")
b.code(r"""
HAVE_ICE = "icemod" in model_files and bool(glob.glob(model_files["icemod"]) if isinstance(model_files["icemod"], str) else model_files["icemod"])
if HAVE_ICE:
    ice = pp.open_nemo(model_files["icemod"], grid=grid)
    conc = ice[pp.seaice.find_concentration(ice)]
    if YEARS:
        conc = conc.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    si_model = pp.sea_ice_area_extent(conc, grid)
    if have(obs_files["nsidc"]):
        si_obs = pp.load_nsidc(obs_files["nsidc"])
        for var in ("extent", "area"):
            for hemi in ("north", "south"):
                pp.plot_series_comparison(si_model[var].sel(hemisphere=hemi), si_obs[var].sel(hemisphere=hemi),
                                          name=f"Sea-ice {var}, {hemi}", units="10^6 km2",
                                          obs_label="NSIDC Sea Ice Index", model_label=MODEL_LABEL)
    else:
        print("skipped: NSIDC Sea Ice Index not downloaded")
else:
    print("skipped: no icemod file for this run")
""")
b.code(r"""
HAVE_NSIDC0051 = HAVE_ICE and len(pp.nsidc0051_files("north", "monthly", obs_files["nsidc0051"])) > 0
if HAVE_NSIDC0051:
    tm = pp.periods.time_values(conc)
    y0, y1 = str(tm.min())[:4], str(tm.max())[:4]
    for hemi in ("north", "south"):
        obs_h = pp.open_nsidc0051(os.path.join(obs_files["nsidc0051"], hemi, "monthly"), hemi, start=y0, end=f"{y1}-12",
                                  pole_hole="ice")
        if obs_h.sizes.get("time", 0) == 0:
            print(f"no NSIDC-0051 map in {y0}-{y1} ({hemi})")
            continue
        clim_h = pp.nsidc0051_climatology(obs_h, period=None, stats=("mean",)).siconc_mean.assign_attrs(units="1")
        mod_h = pp.model_on_nsidc0051(pp.climatology(conc), grid, obs_h).where(clim_h.notnull())
        lim = 50 if hemi == "north" else -50
        results[f"Sea-ice concentration ({hemi})"] = pp.assess_field(
            mod_h, clim_h, grid, f"Sea-ice concentration, {hemi}", units="1", months=[3, 9], cmap="Blues_r",
            vmin=0, vmax=1, dmax=0.6, polar=hemi, lat_limit=lim, profiles=False,
            zonal_months={"March": 3, "September": 9}, obs_label="NSIDC-0051", model_label=MODEL_LABEL)
else:
    print("skipped: NSIDC-0051 maps not downloaded (USE_EARTHDATA = True in the tutorial, section 1b)")
""")
b.md("## Summary")
b.code(SUMMARY)
b.write("1_physics.ipynb")

# ====================================================================== 2. Nutrients and oxygen
b = Book()
b.md(r"""
# General assessment 2: nutrients and oxygen

O2, AOU, nitrate, phosphate and silicate vs the World Ocean Atlas 2023, ammonium (no global climatology: model only)
and dissolved iron vs Huang et al. (2022).
""" + INTRO + r"""
**Units.** WOA concentrations are in µmol/kg; they are converted to the model units (mmol/m³) with the in-situ density
of the WOA temperature and salinity (`pp.to_model_units`). The model AOU is computed with `pp.aou` from the model
O2, potential temperature and salinity (O2 solubility of Garcia and Gordon 1992, `gsw.O2sol`, converted to mmol/m³
with the in-situ density).
""")
b.code(SETUP)
b.code(r"""
ds = pp.open_nemo(model_files["ptrc"], grid=grid)
T = pp.open_nemo(model_files["gridT"], grid=grid)
TEMP, SAL = pp.find_model_ts(T)
TRACERS = [v for v in ("O2", "NO3", "PO4", "Si", "NH4", "Fer") if v in ds]
print("model tracers:", TRACERS)
ptrc_mean = pp.cached_model(ds[TRACERS], "mean", years=YEARS, cache=CACHE)
T_mean = pp.cached_model(T[[TEMP, SAL]], "mean", years=YEARS, cache=CACHE)
t_an, s_an = pp.open_woa(obs_files["woa_t"], "t"), pp.open_woa(obs_files["woa_s"], "s")


def woa(var):
    # annual WOA field in the model units (mmol/m3), or None when the file is missing
    if not have(obs_files.get(f"woa_{var}")):
        print(f"WOA {var} not downloaded: skipped")
        return None
    return pp.to_model_units(pp.open_woa(obs_files[f"woa_{var}"], var), temp=t_an, sal=s_an)


def woa_monthly_surface(var):
    files = obs_files["woa_monthly"].get(var)
    if not have(files):
        return None
    return pp.to_model_units(pp.open_woa(files, var).sel(depth=0), temp=t_an.sel(depth=0), sal=s_an.sel(depth=0))


def surface_series(name, model_var, obs_var, obs_label="WOA23"):
    # seasonal cycle (and model interannual series) of the surface concentration, global and per hemisphere
    o = woa_monthly_surface(obs_var)
    if o is None:
        print(f"WOA monthly {obs_var} not downloaded: no time series")
        return
    m = ds[model_var].isel(depth=0)
    if YEARS:
        m = m.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    for label, sel in (("global", None), ("north of 30°N", o.lat > 30), ("south of 30°S", o.lat < -30)):
        ms, os_ = pp.area_series(m, grid, o, region=sel)
        pp.plot_series_comparison(ms, os_, name=f"Surface {name}, {label}", units="mmol/m3", obs_label=obs_label,
                                  model_label=MODEL_LABEL)
        plt.show()
""")
for var, w, name, cmap, extra in (
        ("O2", "o", "Dissolved oxygen", "viridis", ""),
        ("NO3", "n", "Nitrate", "viridis", ""),
        ("PO4", "p", "Phosphate", "viridis", ""),
        ("Si", "i", "Silicate", "viridis", "")):
    b.md(f"## {name} ({var}) vs WOA23")
    b.code(rf"""
if "{var}" in ptrc_mean and (obs := woa("{w}")) is not None:
    results["{name}"] = pp.assess_field(ptrc_mean["{var}"], obs, grid, "{name}", units="mmol/m3", depths=MAP_DEPTHS,
                                        cmap="{cmap}", obs_label="WOA23", model_label=MODEL_LABEL)
    surface_series("{name}", "{var}", "{w}")
else:
    print("skipped: {var} not in the model output or WOA {w} missing")
""")
    if var == "O2":
        b.md(r"""
## Apparent Oxygen Utilisation (AOU) vs WOA23

AOU = O2 solubility − O2 (positive where respiration has consumed oxygen since the water left the surface).
""")
        b.code(r"""
if "O2" in ptrc_mean and (obs := woa("A")) is not None:
    aou_mod = pp.aou(ptrc_mean["O2"], T_mean[TEMP], T_mean[SAL])
    results["AOU"] = pp.assess_field(aou_mod, obs, grid, "AOU", units="mmol/m3", depths=MAP_DEPTHS, cmap="magma_r",
                                     obs_label="WOA23", model_label=MODEL_LABEL)
""")
b.md(r"""
## Ammonium (NH4)

There is no global ammonium climatology: the model field is shown alone (maps at the map depths, zonal-mean section and
mean profiles per ocean).
""")
b.code(r"""
if "NH4" in ptrc_mean:
    nh4 = ptrc_mean["NH4"].assign_attrs(units="mmol/m3")
    fig, axes = plt.subplots(1, len(MAP_DEPTHS), figsize=(7 * len(MAP_DEPTHS), 4))
    for ax, z in zip(np.atleast_1d(axes), MAP_DEPTHS):
        pp.plot_map(nh4.sel(depth=z, method="nearest"), ax=ax, cmap="viridis", title=f"Model NH4 at {z} m")
    plt.show()
    masks = pp.reccap2_masks(target=grid, variables=("open_ocean",))["open_ocean"]
    prof = masks.stat(nh4, grid, "mean").compute()
    fig, axes = plt.subplots(1, prof.sizes["region"], figsize=(3.4 * prof.sizes["region"], 4.4), sharey=True)
    for ax, r in zip(axes, prof.region.values):
        ax.plot(prof.sel(region=r), prof.depth, "tab:red"); ax.set_title(str(r)); ax.grid(alpha=0.3)
        ax.set_xlabel("mmol/m3")
    axes[0].set_ylim(500, 0); axes[0].set_ylabel("depth [m]")
    fig.suptitle("Model NH4: mean profile per ocean (no observations)")
    plt.show()
    pp.plot_zonal_mean(pp.zonal_stat(nh4, grid), depth_max=500, title="Model NH4, zonal mean [mmol/m3]")
    plt.show()
else:
    print("NH4 not in the model output")
""")
b.md(r"""
## Dissolved iron vs Huang et al. (2022)

Monthly climatology from a random forest trained on ~32,000 dFe measurements (nmol/L, surface to sea floor). The model
iron is converted to nmol/L (both per volume).
""")
b.code(r"""
if "Fer" in ds and have(obs_files["dfe"]):
    dfe = pp.open_dfe(obs_files["dfe"])                                    # nmol/L (month, depth, lat, lon)
    fe_clim = pp.cached_model(ds[["Fer"]], "climatology", years=YEARS, cache=CACHE)["Fer"]
    fe_mod = pp.convert_units(fe_clim, "nmol/L")
    results["Dissolved iron"] = pp.assess_field(fe_mod, dfe.assign_attrs(units="nmol/L"), grid, "Dissolved iron",
                                                units="nmol/L", depths=MAP_DEPTHS, cmap="viridis", vmin=0, vmax=1.2,
                                                obs_label="Huang et al. (2022)", model_label=MODEL_LABEL)
    fe_t = pp.convert_units(ds["Fer"].isel(depth=0), "nmol/L")
    if YEARS:
        fe_t = fe_t.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    for label, sel in (("global", None), ("Southern Ocean (south of 45°S)", dfe.lat < -45),
                       ("tropics 20°S-20°N", abs(dfe.lat) < 20)):
        ms, os_ = pp.area_series(fe_t, grid, dfe.sel(depth=0), region=sel)
        pp.plot_series_comparison(ms, os_, name=f"Surface dFe, {label}", units="nmol/L",
                                  obs_label="Huang et al. (2022)", model_label=MODEL_LABEL)
        plt.show()
else:
    print("skipped: no Fer in the model output or dFe climatology not downloaded")
""")
b.md("## Summary")
b.code(SUMMARY)
b.write("2_nutrients_oxygen.ipynb")

# ====================================================================== 3. Carbonate system
b = Book()
b.md(r"""
# General assessment 3: carbonate system

DIC and total alkalinity vs the GLODAPv2.2016b mapped climatology (Lauvset et al. 2016; 1°, 33 depth surfaces,
nominal year 2002), surface pCO2 and air–sea CO2 fluxes vs Chau et al. (2022) (CMEMS-LSCE-FFNN, monthly from 1985).
""" + INTRO + r"""
**Units.** GLODAP is in µmol/kg (alkalinity µeq/kg) and is converted to mmol/m³ (meq/m³) with the in-situ density
(`pp.glodap_mapped_in_model_units`, cached). The model pCO2 is in µatm and the fluxes are converted to
mol C m⁻² yr⁻¹, positive into the ocean, the convention of the product (`pp.to_chau_units`).
""")
b.code(SETUP)
b.code(r"""
ds = pp.open_nemo(model_files["ptrc"], grid=grid)
CARB = [v for v in ("DIC", "Alkalini") if v in ds]
print("model carbonate tracers:", CARB)
carb_mean = pp.cached_model(ds[CARB], "mean", years=YEARS, cache=CACHE) if CARB else None
HAVE_GLODAP = have(obs_files["glodap_mapped"])
gl = pp.glodap_mapped_in_model_units(obs_files["glodap_mapped"]) if HAVE_GLODAP else None
""")
for var, gv, name, units in (("DIC", "TCO2", "Dissolved inorganic carbon", "mmol/m3"),
                             ("Alkalini", "TAlk", "Total alkalinity", "meq/m3")):
    b.md(f"## {name} vs GLODAPv2.2016b mapped")
    b.code(rf"""
if carb_mean is not None and "{var}" in carb_mean and gl is not None and "{gv}" in gl:
    results["{name}"] = pp.assess_field(carb_mean["{var}"].assign_attrs(units="{units}"), gl["{gv}"], grid, "{name}",
                                        units="{units}", depths=MAP_DEPTHS, cmap="viridis", obs_label="GLODAPv2.2016b",
                                        model_label=MODEL_LABEL)
    print("GLODAP mapped is a climatology (nominal year 2002): no time series")
else:
    print("skipped: {var} not in the model output or GLODAP mapped not downloaded")
""")
b.md(r"""
## Surface pCO2 and air–sea CO2 fluxes vs Chau et al. (2022)

The product is read at 1° (`coarsen=4` on the real 0.25° product; 2° here for the synthetic one). For both variables:
maps of the mean over the common months, Taylor diagram, zonal means and the time series (global and per basin,
interannual and seasonal), on the common months. The flux budgets (PgC/yr) are integrated globally and per basin.
""")
b.code(r"""
HAVE_CHAU = len(glob.glob(os.path.join(obs_files["chau2022"], "*.nc"))) > 0
if HAVE_CHAU:
    obs_c = pp.open_chau2022(obs_files["chau2022"], coarsen=2 if USE_SYNTHETIC else 4)
    diad = pp.open_nemo(model_files["diad"], grid=grid)
    flux = pp.to_chau_units(diad[pp.find_model_carbon(diad, "fgco2")], "fgco2")    # mol C m-2 yr-1, + into the ocean
    pco2 = pp.to_chau_units(diad[pp.find_model_carbon(diad, "spco2")], "spco2")    # µatm
    if YEARS:
        flux, pco2 = (v.sel(time=slice(str(YEARS[0]), str(YEARS[1]))) for v in (flux, pco2))
    # common months only
    flux_c, fg_c = pp.periods.align_months(flux, obs_c.fgco2, "CO2 flux vs Chau et al. (2022)")
    pco2_c, sp_c = pp.periods.align_months(pco2, obs_c.spco2, "pCO2 vs Chau et al. (2022)")
else:
    print("skipped: Chau et al. (2022) not downloaded (USE_CMEMS = True in the tutorial, section 1b)")
""")
b.code(r"""
if HAVE_CHAU and pco2_c is not None:
    results["Surface pCO2"] = pp.assess_field(pco2_c, sp_c.assign_attrs(units="uatm"), grid, "Surface pCO2",
                                              units="µatm", cmap="RdYlBu_r", months=None,
                                              obs_label="Chau et al. (2022)", model_label=MODEL_LABEL)
    basins = pp.assessment.basin_masks(obs_c.spco2)
    for label, sel in [("global", None)] + [(r, basins.mask(r)) for r in basins.regions]:
        ms, os_ = pp.area_series(pco2, grid, obs_c.spco2, region=sel)
        pp.plot_series_comparison(ms, os_, name=f"Surface pCO2, {label}", units="µatm",
                                  obs_label="Chau et al. (2022)", model_label=MODEL_LABEL)
        plt.show()
""")
b.code(r"""
if HAVE_CHAU and flux_c is not None:
    results["Air-sea CO2 flux"] = pp.assess_field(flux_c, fg_c.assign_attrs(units="mol C m-2 yr-1"), grid,
                                                  "Air-sea CO2 flux (+ into the ocean)", units="mol C m-2 yr-1",
                                                  cmap="RdBu_r", obs_label="Chau et al. (2022)", model_label=MODEL_LABEL)
    # integrated fluxes (PgC/yr): global and per basin, interannual and seasonal
    masks = pp.reccap2_masks(target=grid, variables=("open_ocean",))["open_ocean"]
    bm = pp.co2_flux_budget(flux, grid, regions=masks)
    bo = pp.co2_flux_budget(obs_c.fgco2, regions=pp.assessment.basin_masks(obs_c.fgco2))
    gm, go = pp.co2_flux_budget(flux, grid), pp.co2_flux_budget(obs_c.fgco2)
    for r in gm.region.values:                                # global and latitude bands
        pp.plot_series_comparison(gm.flux.sel(region=r), go.flux.sel(region=r), name=f"CO2 uptake, {r}",
                                  units="PgC/yr", obs_label="Chau et al. (2022)", model_label=MODEL_LABEL)
        plt.show()
    for r in bm.region.values:
        pp.plot_series_comparison(bm.flux.sel(region=r), bo.flux.sel(region=r), name=f"CO2 uptake, {r}",
                                  units="PgC/yr", obs_label="Chau et al. (2022)", model_label=MODEL_LABEL)
        plt.show()
""")
b.md("## Summary")
b.code(SUMMARY)
b.write("3_carbonate.ipynb")

# ====================================================================== 4. Ecosystem
b = Book()
b.md(r"""
# General assessment 4: ecosystem

Surface chlorophyll a (Johnson et al. 2013 in the Southern Ocean, OC-CCI in the Arctic), net primary production
(CbPM and VGPM satellite climatologies, global) and plankton carbon biomass (MAREDAT match-ups).
""" + INTRO + r"""
Chlorophyll and NPP are log-normally distributed: the maps and Taylor diagrams use log10 values (`log=True`), the
difference map is log10(model / observations).
""")
b.code(SETUP)
b.code(r"""
ds = pp.open_nemo(model_files["ptrc"], grid=grid)
diad = pp.open_nemo(model_files["diad"], grid=grid)
chl_mod = pp.model_surface_chl(ds)                                       # mg m-3, (time, y, x)
npp_mod = pp.model_npp(diad, grid)                                       # mg C m-2 d-1, (time, y, x)
if YEARS:
    chl_mod, npp_mod = (v.sel(time=slice(str(YEARS[0]), str(YEARS[1]))) for v in (chl_mod, npp_mod))
chl_clim = pp.climatology(chl_mod).compute().assign_attrs(units="mg/m3")
npp_clim = pp.climatology(npp_mod).compute().assign_attrs(units="mg C m-2 d-1")
""")
b.md(r"""
## 1. Net primary production vs CbPM and VGPM

Monthly satellite climatologies (MODIS 2002–2024, 1°). Satellites see nothing under sea ice and during the polar
night: the model is compared on the same months and places (common points). Maps of the annual mean, Taylor diagram,
zonal mean, and the seasonal cycle per latitude band.
""")
b.code(r"""
for algo in ("cbpm", "vgpm"):
    f = obs_files[f"npp_{algo}"]
    if not have(f):
        print(f"{algo.upper()} not downloaded: skipped")
        continue
    sat = pp.open_npp_satellite(algo, f)
    lab = algo.upper().replace("CBPM", "CbPM")
    results[f"NPP ({lab})"] = pp.assess_field(npp_clim, sat, grid, "Net primary production", units="mg C m-2 d-1",
                                              log=True, cmap="viridis", obs_label=lab, model_label=MODEL_LABEL,
                                              zonal_months={"annual": list(range(1, 13)), "March": 3, "September": 9})
    for label, sel in (("north of 30°N", sat.lat > 30), ("30°S-30°N", abs(sat.lat) <= 30), ("south of 30°S", sat.lat < -30)):
        ms, os_ = pp.area_series(npp_mod, grid, sat, region=sel)
        pp.plot_series_comparison(ms, os_, name=f"NPP {label}", units="mg C m-2 d-1", obs_label=lab,
                                  model_label=MODEL_LABEL)
        plt.show()
""")
b.md(r"""
## 2. Surface chlorophyll a

**Southern Ocean (south of 30°S), Johnson et al. (2013).** Mean of the SeaWiFS months 1997–2010 with the Southern Ocean
algorithm. **Arctic, OC-CCI** (CMEMS), May–September mean 2000–2019: the model mean of the same months.
""")
b.code(r"""
if have(obs_files["chl_johnson2013"]):
    jo = pp.open_chl_johnson2013(obs_files["chl_johnson2013"]).assign_attrs(units="mg/m3")
    results["Chl (Southern Ocean)"] = pp.assess_field(chl_clim, jo, grid, "Surface chlorophyll a", units="mg/m3",
                                                      log=True, polar="south", lat_limit=-30, cmap="viridis",
                                                      obs_label="Johnson et al. (2013)", model_label=MODEL_LABEL)
    print("Johnson et al. (2013) is a single mean field: no time series")
else:
    print("Johnson et al. (2013) not downloaded: skipped")
""")
b.code(r"""
if have(obs_files["chl_occci_arctic"]):
    occ = pp.open_chl_occci_arctic(obs_files["chl_occci_arctic"]).assign_attrs(units="mg/m3")
    summer = chl_clim.sel(month=[5, 6, 7, 8, 9]).mean("month").assign_attrs(units="mg/m3")
    results["Chl (Arctic, May-Sept)"] = pp.assess_field(summer, occ, grid, "Surface chlorophyll a, May-September",
                                                        units="mg/m3", log=True, polar="north", lat_limit=60,
                                                        cmap="viridis", obs_label="OC-CCI", model_label=MODEL_LABEL)
else:
    print("OC-CCI Arctic chlorophyll not downloaded: skipped")
""")
b.md(r"""
## 3. Plankton carbon biomass vs MAREDAT

MAREDAT (Buitenhuis et al. 2013) gridded measurements are mostly empty: each non-empty cell is matched with the model
monthly climatology (same calendar month, nearest wet cell, model interpolated to the sample depth). For each group with
a PISCES counterpart: the match-up scatter, a Taylor diagram of the log10 biomass, the median by depth layer (the
"profile"), the latitudinal distribution (medians in 10° bands) and the seasonal cycle (medians per month, northern
and southern hemispheres).
""")
b.code(r"""
groups = pp.available_maredat(obs_files["maredat"]) if have(obs_files["maredat"]) else []
groups = [g for g in groups if pp.maredat.MAREDAT_GROUPS[g]["pisces"] in ds]
print("MAREDAT groups with a model counterpart:", groups)
pairs = {}
for g in groups:
    tracer = pp.maredat.MAREDAT_GROUPS[g]["pisces"]
    obs_g = pp.maredat_to_model_units(pp.open_maredat(g, obs_files["maredat"], depth_max=200))
    model_clim = pp.climatology(pp.convert_units(ds[tracer], "mmol/m3"))
    mu = pp.matchup(model_clim, grid, "lon", "lat", "depth", "time", obs="obs", data=pp.maredat_points(obs_g),
                    label=f"MAREDAT {g} vs {tracer}", verbose=False)
    mu = mu[np.isfinite(mu["model"]) & np.isfinite(mu["obs"]) & (mu["model"] > 0) & (mu["obs"] > 0)]
    pairs[g] = mu
    results[f"{g} (MAREDAT)"] = {"stats": {"variable": f"{g} (MAREDAT)", "units": "log10 mmol C m-3",
                                            "observations": "MAREDAT", **{k: v for k, v in zip(
        ("mean_model", "mean_obs"), (np.log10(mu["model"]).mean(), np.log10(mu["obs"]).mean()))},
        "bias": float((np.log10(mu["model"]) - np.log10(mu["obs"])).mean()),
        "rmse": float(np.sqrt(((np.log10(mu["model"]) - np.log10(mu["obs"])) ** 2).mean())),
        "corr": float(np.corrcoef(np.log10(mu["model"]), np.log10(mu["obs"]))[0, 1]) if len(mu) > 2 else np.nan,
        "std_ratio": float(np.log10(mu["model"]).std() / np.log10(mu["obs"]).std()) if len(mu) > 2 else np.nan,
        "n": len(mu)}}
""")
b.code(r"""
for g, mu in pairs.items():
    tracer = pp.maredat.MAREDAT_GROUPS[g]["pisces"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    pp.plot_matchup(mu, log=True, ax=axes[0], color_by="depth", units="mmol C m-3", title=f"{g} vs {tracer} (0–200 m)",
                    label_obs=f"MAREDAT {g}", label_model=f"model {tracer}")
    pp.plot_maredat_layers(pp.maredat_layer_stats(ds, grid, g, obs_files["maredat"], verbose=False), ax=axes[1], log=True)
    fig.tight_layout(); plt.show()
    # Taylor diagram of the match-ups (log10), all and per depth layer
    lm, lo = (xr.DataArray(np.log10(mu[k].to_numpy(float)), dims="point") for k in ("model", "obs"))
    lay = {"all": np.ones(len(mu), bool), "0-25 m": mu["depth"].to_numpy() < 25,
           "25-200 m": mu["depth"].to_numpy() >= 25}
    pp.taylor_diagram({k: lm.where(xr.DataArray(v, dims="point")) for k, v in lay.items()}, lo, weights=None,
                      title=f"{g}: Taylor diagram of the match-ups (log10)", ref_label="MAREDAT")
    plt.show()
    # latitudinal distribution and seasonal cycle (medians)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    band = (mu["lat"] // 10) * 10 + 5
    med = mu.groupby(band)[["model", "obs"]].median()
    axes[0].plot(med.index, med["model"], "-o", color="tab:red", label=MODEL_LABEL)
    axes[0].plot(med.index, med["obs"], "--o", color="k", label="MAREDAT")
    axes[0].set_yscale("log"); axes[0].set_xlabel("latitude (10° bands)"); axes[0].set_ylabel("mmol C m-3")
    axes[0].set_title(f"{g}: latitudinal distribution (medians of the match-ups)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    month = pd.DatetimeIndex(mu["time"]).month
    for hemi, sel, ls in (("north", mu["lat"] >= 0, "-"), ("south", mu["lat"] < 0, ":")):
        mm = mu[sel.to_numpy()].groupby(month[sel.to_numpy()])[["model", "obs"]].median().reindex(range(1, 13))
        axes[1].plot(mm.index, mm["model"], ls, marker="o", color="tab:red", label=f"{MODEL_LABEL} ({hemi})")
        axes[1].plot(mm.index, mm["obs"], ls, marker="s", color="k", label=f"MAREDAT ({hemi})")
    axes[1].set_yscale("log"); axes[1].set_xticks(range(1, 13)); axes[1].set_xticklabels(list("JFMAMJJASOND"))
    axes[1].set_title(f"{g}: seasonal cycle (medians per calendar month)"); axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(alpha=0.3)
    fig.tight_layout(); plt.show()
""")
b.md("## Summary")
b.code(SUMMARY)
b.write("4_ecosystem.ipynb")
