"""Build the general-assessment notebooks of a model run against observations
(run: python build_assessment.py, then execute them with jupyter nbconvert).

1_physics.ipynb            temperature, salinity, mixed-layer depth, sea ice
2_nutrients_oxygen.ipynb   O2, AOU, NO3, PO4, Si, OMZ, nutricline, NH4, dFe
3_carbonate.ipynb          DIC, alkalinity, surface pCO2, air-sea CO2 fluxes
4_ecosystem.ipynb          chlorophyll a, net primary production, growth limitation, plankton biomass (MAREDAT), POC fluxes
5_cmip6_benchmark.ipynb    the run among the CMIP6 models: Taylor diagrams, benchmark heat maps, global budgets
6_compare_runs.ipynb       two runs: maps of differences, scores side by side, Taylor diagrams, global budgets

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
| sections (3-D fields) | `pp.transect_comparison` + `pp.plot_transect_taylor` | model, atlas and model − atlas along meridional sections (Atlantic 25°W, Pacific 150°W, Indian 60°E) and the Atlantic and Pacific zonal means, upper 1000 m stretched; one Taylor diagram of all the sections |
| latitudinal distribution (surface fields) | `pp.plot_zonal_comparison` | zonal means over the common points (chlorophyll, NPP, MLD, sea ice, pCO2, CO2 flux) |

`pp.assess_field(model, obs, grid, name, depths=MAP_DEPTHS, transects=SECTIONS, transects=SECTIONS)` draws all the figures of one
variable in one call (maps, Taylor diagram, profiles and sections for 3-D fields; maps, Taylor diagram and
latitudinal distribution for surface fields) and returns its statistics; `pp.summary_table` gathers them at the end. The model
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
# figure style (applied by pypisces at import: 13 pt text, 2 pt lines, ticks, grids); for talks or dense panels:
# pp.set_style(scale=1.2)        # or 0.85; pp.set_style("matplotlib") for the matplotlib defaults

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
SECTIONS = None                 # sections of 3-D fields: None = pp.assessment.TRANSECTS (Atlantic 25°W,
                                # Pacific 150°W, Indian 60°E), or e.g. {"Drake Passage": [(-65, -65), (-65, -55)]}
MODEL_LABEL = "Model"

# parameters given by pypisces-report (environment variables), when set
if os.environ.get("PYPISCES_REPORT_SYNTHETIC") == "1":
    USE_SYNTHETIC = True
elif os.environ.get("PYPISCES_RUN"):
    USE_SYNTHETIC = False
    RUN = os.environ["PYPISCES_RUN"]
    MESH = os.environ.get("PYPISCES_MESH") or None        # None: <run>/mesh_mask.nc
    CONFIG, FREQ = os.environ.get("PYPISCES_CONFIG", CONFIG), os.environ.get("PYPISCES_FREQ", FREQ)
if os.environ.get("PYPISCES_YEARS"):
    YEARS = tuple(int(y) for y in os.environ["PYPISCES_YEARS"].split("-"))
MODEL_LABEL = os.environ.get("PYPISCES_LABEL", MODEL_LABEL)
REPORT_DIR = os.environ.get("PYPISCES_REPORT_DIR")   # set by pypisces-report: tables saved there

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
print("data folder:", pp.data_dir())
with pd.option_context("display.max_colwidth", None):          # model files, full paths
    display(pd.Series(model_files, name="model files").to_frame().style
            .set_properties(**{"text-align": "left"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}]))
"""

SUMMARY = r"""
summary = pp.summary_table(results)
if REPORT_DIR:                                    # pypisces-report: table of this notebook for the report page
    summary.to_csv(os.path.join(REPORT_DIR, f"summary_{os.environ.get('PYPISCES_REPORT_NOTEBOOK', 'notebook')}.csv"))
summary.round(3)
"""

# ====================================================================== 1. Physics
b = Book()
b.md(r"""
# General assessment 1: physics

Temperature and salinity (World Ocean Atlas 2023; PHC3.0 in the Arctic), mixed-layer depth (de Boyer Montégut 2023,
Sallée et al. 2021), sea ice (NSIDC Sea Ice Index and NSIDC-0051 concentration maps) and the AMOC at 26.5°N (RAPID).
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
                                         depths=MAP_DEPTHS, transects=SECTIONS, cmap="RdYlBu_r", obs_label="WOA23",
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
                                      depths=MAP_DEPTHS, transects=SECTIONS, cmap="viridis", obs_label="WOA23", model_label=MODEL_LABEL)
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
## 3. Arctic temperature and salinity vs PHC3.0

PHC3.0 (Steele et al. 2001) is WOA with a better Arctic Ocean (1°, potential temperature, practical salinity). The
comparison is restricted to the Arctic (north of 65°N) and drawn on north-polar maps: the surface, the Atlantic Water
layer (300 m) and 1000 m, the Arctic Taylor diagram and mean profile, and two sections across the Arctic Ocean
through the North Pole. Then the winter (MAM) and summer (JAS) PHC3.0 surface fields against the model mean of the
same months.
""")
b.code(r"""
ARCTIC_LAT = 65
ARCTIC_DEPTHS = (0, 300, 1000)
ARCTIC_SECTIONS = {"Barents Sea 30°E → North Pole → 150°W": [(30, 66), (30, 89.5), (-150, 89.5), (-150, 66)],
                   "Fram Strait 0°E → North Pole → Bering 170°W": [(0, 70), (0, 89.5), (-170, 89.5), (-170, 66)]}
HAVE_PHC = have(obs_files["phc_annual"])
if HAVE_PHC:
    phc = pp.open_phc("annual", obs_files["phc_annual"])
    arctic = phc.lat >= ARCTIC_LAT
    for key, mod, ref, label, cmap, units in (
            ("temp", theta_mod, phc.temp, "Potential temperature", "RdYlBu_r", "°C"),
            ("salt", sal_mod, phc.salt, "Practical salinity", "viridis", "")):
        results[f"{label}, Arctic (PHC3.0)"] = pp.assess_field(
            mod, ref.where(arctic).assign_attrs(units=units), grid, f"{label}, Arctic", units=units,
            depths=ARCTIC_DEPTHS, polar="north", lat_limit=ARCTIC_LAT, cmap=cmap, basins=["Arctic"],
            transects=ARCTIC_SECTIONS, basin_sections=None, depth_max=4000, obs_label="PHC3.0",
            model_label=MODEL_LABEL)
else:
    print("skipped: PHC3.0 not downloaded (download_observations(phc=True))")
""")
b.code(r"""
if HAVE_PHC and have(obs_files["phc_seasonal"]):
    phs = pp.open_phc("seasonal", obs_files["phc_seasonal"])
    for season, months in pp.phc.PHC_SEASON_MONTHS.items():
        sel = T.time.dt.month.isin(months)
        for var, ref, label, cmap, units in ((TEMP, phs.temp, "SST", "RdYlBu_r", "°C"),
                                             (SAL, phs.salt, "SSS", "viridis", "")):
            mod = T[var].isel(depth=0).sel(time=sel).mean("time").assign_attrs(units=units)
            obs = ref.sel(season=season, depth=0).where(phs.lat >= ARCTIC_LAT).assign_attrs(units=units)
            pp.map_comparison(mod, obs, grid, name=f"{label}, {season}", units=units, polar="north",
                              lat_limit=ARCTIC_LAT, cmap=cmap, obs_label="PHC3.0", model_label=MODEL_LABEL)
            plt.show()
""")
b.md(r"""
## 4. Mixed-layer depth vs the observed climatologies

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
## 5. Sea ice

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
    print("skipped: NSIDC-0051 maps not downloaded (pp.download_observations(**pp.download_settings()) or "
          "pp.download_nsidc0051(), from the pypisces data repository)")
""")
b.md(r"""
## 6. Atlantic meridional overturning circulation vs RAPID (26.5°N)

The stream function is computed offline from the monthly meridional velocity (`pp.moc_offline`, Atlantic basin from
`pp.atlantic_mask`) and read from the online NEMO `diaptr` output (`zomsfatl`) when it exists. The AMOC strength is the
maximum over depth on the row nearest 26.5°N (`pp.amoc_strength`), compared with the RAPID-MOCHA monthly
`amoc_depth_1m` (`pp.open_rapid`): interannual series over the common months and seasonal cycle.
""")
b.code(r"""
psis = {}
if glob.glob(model_files["gridV"]):
    V = pp.open_nemo(model_files["gridV"], grid=grid)
    if YEARS:
        V = V.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    psis["offline"] = pp.moc_offline(V, grid, basin=pp.atlantic_mask(grid)).load()
if glob.glob(model_files["diaptr"]):
    psis["online (zomsfatl)"] = pp.open_moc(model_files["diaptr"], grid=grid).load()
try:
    rapid = pp.open_rapid(obs_files["rapid"])["moc"]
except FileNotFoundError as err:
    rapid = None
    print(err)
if psis:
    fig = plt.figure(figsize=(18, 4.8))
    ax1 = fig.add_axes([0.04, 0.12, 0.18, 0.78])
    ax2 = fig.add_axes([0.30, 0.12, 0.68, 0.78])
    pp.plot_moc_profile(psis, lat=26.5, ax=ax1)
    pp.plot_moc(next(iter(psis.values())), ax=ax2, title=f"AMOC stream function, {next(iter(psis))}, time mean")
    plt.show()
    for k, psi in psis.items():
        amoc = pp.amoc_strength(psi, lat=26.5)["max"].assign_attrs(units="Sv")
        if rapid is not None:
            fig, axes, st = pp.plot_series_comparison(amoc, rapid, name=f"AMOC at 26.5°N ({k})", units="Sv",
                                                      obs_label="RAPID", model_label=MODEL_LABEL)
            plt.show()
            results[f"AMOC 26.5°N ({k})"] = {"stats": {"variable": f"AMOC 26.5°N ({k})", "units": "Sv",
                                                       "observations": "RAPID (common months)", **st}}
        else:
            pp.plot_series_comparison(amoc, amoc.groupby("time.month").mean(), name=f"AMOC at 26.5°N ({k})",
                                      units="Sv", obs_label="(no RAPID: model climatology)")
            plt.show()
else:
    print("skipped: no grid_V or diaptr file for this run")
""")
b.md("## Summary")
b.code(SUMMARY)
b.write("1_physics.ipynb")

# ====================================================================== 2. Nutrients and oxygen
b = Book()
b.md(r"""
# General assessment 2: nutrients and oxygen

O2, AOU, nitrate, phosphate and silicate vs the World Ocean Atlas 2023, oxygen minimum zones and nutricline depth,
ammonium (no global climatology: model only) and dissolved iron vs Huang et al. (2022).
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
    results["{name}"] = pp.assess_field(ptrc_mean["{var}"], obs, grid, "{name}", units="mmol/m3", depths=MAP_DEPTHS, transects=SECTIONS,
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
    results["AOU"] = pp.assess_field(aou_mod, obs, grid, "AOU", units="mmol/m3", depths=MAP_DEPTHS, transects=SECTIONS, cmap="magma_r",
                                     obs_label="WOA23", model_label=MODEL_LABEL)
""")
        b.md(r"""
## Oxygen minimum zones vs WOA23

Volume and thickness of the waters with O2 below 20 and 60 µmol/kg, in µmol/kg as WOA (a typical threshold for
hypoxia is ~60 µmol/kg, Gray et al. 2002; suboxic waters, where nitrate replaces O2 in respiration, are below
~5 µmol/kg, the 4.5 µmol/kg of Karstensen et al. 2008; both as reviewed by Keeling et al. 2010):
the model is converted with its own seawater density (`pp.to_obs_units`). Model and WOA are compared on their common
points (model on the WOA grid); the whole-ocean model volume is printed too. Coarse models often have too large or
misplaced OMZs: the thickness maps show where.
""")
        b.code(r"""
OMZ_THRESHOLDS = (20, 60)                                   # µmol/kg
if "O2" in ptrc_mean and have(obs_files.get("woa_o")):
    o2_mod = pp.to_obs_units(ptrc_mean["O2"], temp=T_mean[TEMP], sal=T_mean[SAL])   # µmol/kg
    o2_obs = pp.open_woa(obs_files["woa_o"], "o")                                    # µmol/kg
    omz = pp.omz_comparison(o2_mod, o2_obs, grid, thresholds=OMZ_THRESHOLDS)
    display(omz["table"].round(2))
    print("whole-ocean model volume (10^6 km3):", {f"< {k}": round(v, 2) for k, v in omz["model_volume"].items()})
    for thr in OMZ_THRESHOLDS:
        if float(omz["obs_thickness"][thr].max()) == 0 and float(omz["model_thickness"][thr].max()) == 0:
            print(f"no water below {thr} µmol/kg in the model or WOA (common points)")
            continue
        pp.map_comparison(omz["model_thickness"][thr], omz["obs_thickness"][thr], grid,
                          name=f"Thickness of the waters with O2 < {thr} µmol/kg", units="m", cmap="YlOrRd",
                          vmin=0, dmax=1000, obs_label="WOA23", model_label=MODEL_LABEL)
        plt.show()
else:
    print("skipped: O2 not in the model output or WOA O2 missing")
""")
b.md(r"""
## Nutricline depth vs WOA23

Depth where nitrate first reaches 1 mmol/m3 (0 where the surface is above it), model and WOA23 (in model units), and
the depth of the strongest nitrate gradient in the upper 500 m. A deep nutricline marks the oligotrophic gyres.
""")
b.code(r"""
NUTRICLINE_THRESHOLD = 1.0                                  # mmol/m3 (model units)
if "NO3" in ptrc_mean and (no3_obs := woa("n")) is not None:
    for method in ("threshold", "gradient"):
        nm = pp.nutricline_depth(ptrc_mean["NO3"], NUTRICLINE_THRESHOLD, method=method)
        no = pp.nutricline_depth(no3_obs, NUTRICLINE_THRESHOLD, method=method)
        label = (f"Nutricline depth (NO3 = {NUTRICLINE_THRESHOLD:g} mmol/m3)" if method == "threshold"
                 else "Depth of the strongest NO3 gradient (0-500 m)")
        results[label] = pp.assess_field(nm, no, grid, label, units="m", cmap="viridis_r", vmin=0, vmax=300,
                                         obs_label="WOA23", model_label=MODEL_LABEL, transects=None)
else:
    print("skipped: NO3 not in the model output or WOA NO3 missing")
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
                                                units="nmol/L", depths=MAP_DEPTHS, transects=SECTIONS, cmap="viridis", vmin=0, vmax=1.2,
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
nominal year 2002); surface pCO2 and air–sea CO2 fluxes vs Chau et al. (2022) (CMEMS-LSCE-FFNN, monthly from 1985)
and Takahashi et al. (2009) (LDEO annual climatology, reference year 2000), both from the pypisces data repository.
""" + INTRO + r"""
**Units.** GLODAP is in µmol/kg (alkalinity µeq/kg) and is converted to mmol/m³ (meq/m³) with the in-situ density
(`pp.glodap_mapped_in_model_units`, cached). The model pCO2 is in µatm and the fluxes are converted to
mol C m⁻² yr⁻¹, positive into the ocean, the convention of both products as read by pypisces (`pp.to_chau_units`;
the Takahashi file is sea-to-air positive and is flipped by `pp.open_takahashi2009`).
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
                                        units="{units}", depths=MAP_DEPTHS, transects=SECTIONS, cmap="viridis", obs_label="GLODAPv2.2016b",
                                        model_label=MODEL_LABEL)
    print("GLODAP mapped is a climatology (nominal year 2002): no time series")
else:
    print("skipped: {var} not in the model output or GLODAP mapped not downloaded")
""")
b.md(r"""
## Air–sea CO2 fluxes: model vs Chau et al. (2022) and Takahashi et al. (2009)

Both products come from the pypisces data repository (`pp.download_observations()`), read positive into the ocean
(mol C m⁻² yr⁻¹). The model flux and pCO2 are converted to the same units and sign (`pp.to_chau_units`). First the
integrated fluxes (PgC/yr) of the model and of both products, globally, by latitude band and per RECCAP2 basin, over
the same coverage (`pp.co2_flux_budget_table`: hatched bars = model regridded on the product grid and masked where
the product has no data; red = model over the whole ocean).
""")
b.code(r"""
diad = pp.open_nemo(model_files["diad"], grid=grid)
flux = pp.to_chau_units(diad[pp.find_model_carbon(diad, "fgco2")], "fgco2")    # mol C m-2 yr-1, + into the ocean
pco2 = pp.to_chau_units(diad[pp.find_model_carbon(diad, "spco2")], "spco2")    # µatm
if YEARS:
    flux, pco2 = (v.sel(time=slice(str(YEARS[0]), str(YEARS[1]))) for v in (flux, pco2))
HAVE_CHAU, HAVE_TAKAHASHI = have(obs_files["chau2022"]), have(obs_files["takahashi2009"])
products = {}
if HAVE_CHAU:
    obs_c = pp.open_chau2022(obs_files["chau2022"], coarsen=2 if USE_SYNTHETIC else "auto")   # ~1°
    products["Chau et al. (2022)"] = obs_c.fgco2
if HAVE_TAKAHASHI:
    obs_t = pp.open_takahashi2009(obs_files["takahashi2009"])
    products["Takahashi et al. (2009)"] = obs_t.fgco2
    print("Takahashi et al. (2009), global flux in the file:", round(obs_t.attrs["global_flux_PgC_yr"], 2), "PgC/yr")
if products:
    tab = pp.co2_flux_budget_table(flux, grid, products)
    tab_b = pp.co2_flux_budget_table(flux, grid, products, verbose=False,
                                     regions=lambda t: pp.reccap2_masks(target=t)["open_ocean"])
    display(pd.concat([tab, tab_b]).round(2))
    fig, axes = plt.subplots(1, 2, figsize=(18, 4.6))
    pp.plot_co2_flux_budget_bars(tab, ax=axes[0])
    pp.plot_co2_flux_budget_bars(tab_b, ax=axes[1], title="per RECCAP2 basin")
    fig.tight_layout(); plt.show()
else:
    print("skipped: no CO2 flux product downloaded (pp.download_observations())")
""")
b.md(r"""
### Takahashi et al. (2009): annual mean flux, reference year 2000

LDEO climatology on 4° × 5° boxes (gas transfer of Sweeney et al. 2007). It is an annual mean climatology: the model
mean of all its months is compared on the same boxes (maps, Taylor diagram, latitudinal distribution); no time series.
""")
b.code(r"""
if HAVE_TAKAHASHI:
    fmean = flux.mean("time").assign_attrs(units="mol m-2 yr-1")
    results["CO2 flux (Takahashi et al. 2009)"] = pp.assess_field(
        fmean, obs_t.fgco2, grid, "Air-sea CO2 flux (+ into the ocean)", units="mol m-2 yr-1", cmap="RdBu_r",
        obs_label="Takahashi et al. (2009)", model_label=MODEL_LABEL)
""")
b.md(r"""
### Chau et al. (2022): monthly surface pCO2 and fluxes

Maps of the mean over the common months, Taylor diagram, zonal means and time series (global and per basin,
interannual and seasonal) on the common months; the integrated uptake (PgC/yr) per latitude band and basin.
""")
b.code(r"""
pco2_c = flux_c = None
if HAVE_CHAU and "time" in obs_c.dims:
    # maps over the common months; with no common month (warning), the mean of each record instead,
    # and the time series below are still drawn, each over its own period
    if "spco2" in obs_c:
        pco2_c, sp_c = pp.periods.align_months(pco2, obs_c.spco2, "pCO2 vs Chau et al. (2022)")
        if pco2_c is None:
            pco2_c, sp_c = pco2.mean("time"), obs_c.spco2.mean("time")
    flux_c, fg_c = pp.periods.align_months(flux, obs_c.fgco2, "CO2 flux vs Chau et al. (2022)")
    if flux_c is None:
        print("maps: mean of each record (different periods)")
        flux_c, fg_c = flux.mean("time"), obs_c.fgco2.mean("time")
elif HAVE_CHAU:
    print("the Chau et al. file has no time axis: time-mean comparison only")
    flux_c, fg_c = flux.mean("time"), obs_c.fgco2
    if "spco2" in obs_c:
        pco2_c, sp_c = pco2.mean("time"), obs_c.spco2
""")
b.code(r"""
if pco2_c is not None:
    results["Surface pCO2 (Chau et al. 2022)"] = pp.assess_field(pco2_c, sp_c.assign_attrs(units="uatm"), grid,
                                                                 "Surface pCO2", units="µatm", cmap="RdYlBu_r",
                                                                 obs_label="Chau et al. (2022)", model_label=MODEL_LABEL)
    if "time" in obs_c.dims:
        basins = pp.assessment.basin_masks(obs_c.spco2)
        for label, sel in [("global", None)] + [(r, basins.mask(r)) for r in basins.regions]:
            ms, os_ = pp.area_series(pco2, grid, obs_c.spco2, region=sel)
            pp.plot_series_comparison(ms, os_, name=f"Surface pCO2, {label}", units="µatm",
                                      obs_label="Chau et al. (2022)", model_label=MODEL_LABEL)
            plt.show()
""")
b.code(r"""
if flux_c is not None:
    results["CO2 flux (Chau et al. 2022)"] = pp.assess_field(flux_c, fg_c.assign_attrs(units="mol C m-2 yr-1"), grid,
                                                             "Air-sea CO2 flux (+ into the ocean)",
                                                             units="mol C m-2 yr-1", cmap="RdBu_r",
                                                             obs_label="Chau et al. (2022)", model_label=MODEL_LABEL)
    if "time" in obs_c.dims:            # integrated fluxes (PgC/yr): global, latitude bands and basins, in time
        masks = pp.reccap2_masks(target=grid, variables=("open_ocean",))["open_ocean"]
        bm = pp.co2_flux_budget(flux, grid, regions=masks)
        bo = pp.co2_flux_budget(obs_c.fgco2, regions=pp.assessment.basin_masks(obs_c.fgco2))
        gm, go = pp.co2_flux_budget(flux, grid), pp.co2_flux_budget(obs_c.fgco2)
        for b_m, b_o in ((gm, go), (bm, bo)):
            for r in b_m.region.values:
                pp.plot_series_comparison(b_m.flux.sel(region=r), b_o.flux.sel(region=r), name=f"CO2 uptake, {r}",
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
(CbPM and VGPM satellite climatologies, global), the seasonality and bloom timing of NPP and chlorophyll (total and per
phytoplankton group), the most limiting factor of each phytoplankton group (light,
nitrogen, phosphate, silicate, iron), plankton carbon biomass (MAREDAT match-ups), vertical POC fluxes
(global POC flux database: sediment traps and 234Th, match-ups in space and time), and the carbon export budget
(export at 100 m and below the mixed layer, e-ratio, transfer efficiency, CaCO3 and opal export, published global
estimates).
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
**Global NPP.** Model total and per phytoplankton group (Pg C/yr), and the satellite products integrated over their
own coverage (no data under sea ice and in the polar night: a slight underestimate). Published global estimates:
48.5 Pg C/yr (Field et al. 1998, VGPM-based, including 1 Pg C/yr from macroalgae), ~52 Pg C/yr (Westberry et al. 2008,
CbPM), ~50–60 Pg C/yr (as summarised by Henson et al. 2024).
""")
b.code(r"""
npp_glob = {f"{MODEL_LABEL}, {pp.PFT_LABELS[k]}": float(pp.npp_total(v.mean("time"), area=grid.area))
            for k, v in pp.pft_npp(diad, grid=grid).sel(**({"time": slice(str(YEARS[0]), str(YEARS[1]))} if YEARS else {})).data_vars.items()}
for algo, lab in (("cbpm", "CbPM"), ("vgpm", "VGPM")):
    if have(obs_files[f"npp_{algo}"]):
        npp_glob[f"{lab} (satellite coverage)"] = float(pp.npp_total(pp.open_npp_satellite(algo, obs_files[f"npp_{algo}"]).mean("month")))
display(pd.Series(npp_glob, name="global NPP (Pg C/yr)").round(1).to_frame())
display(pp.literature_table().loc[["NPP"]])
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
## 3. Seasonality of NPP and chlorophyll (phenology)

Seasonal cycles and bloom timing of the model, **total and per phytoplankton group** (nanophytoplankton, diatoms,
picophytoplankton with PISCES-QUOTA): production `INTPPPHYN`, `INTPPPHYD` (or the 3-D `PPPHYN`, `PPPHYD` integrated),
surface chlorophyll `NCHL`, `DCHL`. From each monthly climatology: **peak** month, bloom **start** and **end** (first and
last crossing of the median + 5 %, Siegel et al. 2002) and **duration**. Months are cyclic: a December and a January
peak are one month apart. Months without satellite data (polar night, sea ice) count as no bloom, for the model too
(same months).
""")
b.code(r"""
npp_pft = pp.pft_npp(diad, grid=grid)                                   # total, nano, diatoms (, pico)
chl_pft = pp.pft_surface_chl(ds, diad)
if YEARS:
    npp_pft, chl_pft = (v.sel(time=slice(str(YEARS[0]), str(YEARS[1]))) for v in (npp_pft, chl_pft))
npp_pft_clim = pp.climatology(npp_pft).compute()
chl_pft_clim = pp.climatology(chl_pft).compute()
print("NPP:", list(npp_pft.data_vars), "| chlorophyll:", list(chl_pft.data_vars))
npp_sat = {lab: pp.open_npp_satellite(a, obs_files[f"npp_{a}"]) for a, lab in (("cbpm", "CbPM"), ("vgpm", "VGPM"))
           if have(obs_files[f"npp_{a}"])}
""")
b.md(r"""
**NPP seasonal cycles per latitude band**: model total (black) and groups (colours) on the satellite points and
months, CbPM and VGPM dashed; then the same divided by the annual mean (timing and shape only).
""")
b.code(r"""
for norm in (False, True):
    pp.plot_seasonal_cycles(npp_pft_clim, npp_sat, grid, normalize=norm, units="mg C m-2 d-1",
                            title="Net primary production" + (", normalised" if norm else ""))
    plt.show()
""")
b.code(r"""
# bloom timing of the model total vs each satellite product
phen_stats = {}
for lab, sat in npp_sat.items():
    cmp = pp.phenology_comparison(npp_pft_clim["total"], sat, grid)
    pp.plot_phenology_comparison(cmp, metrics=("peak", "start", "duration"), model_label=MODEL_LABEL, obs_label=lab,
                                 suptitle=f"NPP phenology: {MODEL_LABEL} vs {lab}")
    plt.show()
    phen_stats[lab] = cmp["stats"]
if phen_stats:
    display(pd.concat(phen_stats, names=["product", "metric"]).round(2))
""")
b.code(r"""
# bloom timing of each phytoplankton group (model)
phen_npp = {k: pp.phenology(npp_pft_clim[k]) for k in npp_pft_clim.data_vars}
for metric in ("peak", "start", "duration"):
    pp.plot_phenology(phen_npp, metric, grid, suptitle=f"NPP {metric}, per phytoplankton group")
    plt.show()
if {"nano", "diatoms"} <= set(phen_npp):
    lag = pp.circular_diff(phen_npp["diatoms"].peak, phen_npp["nano"].peak)
    pp.plot_map(lag, cmap="RdBu_r", vmin=-4, vmax=4, land_mask=grid, robust=False,
                title="NPP peak, diatoms − nanophytoplankton (months; < 0: diatoms first)", cbar_label="months")
    plt.show()
""")
b.md(r"""
**Surface chlorophyll.** No monthly chlorophyll climatology is in the data repository: the model is shown alone,
total and per group. To compare, set `CHL_MONTHLY` to a monthly satellite climatology (e.g. OC-CCI or GlobColour from
Copernicus Marine, `pp.cmems_subset`), with dims (month or time, lat, lon) in mg m-3.
""")
b.code(r"""
CHL_MONTHLY = None                    # path of a monthly chlorophyll climatology (lat, lon, month or time), mg m-3
chl_obs = {}
if CHL_MONTHLY and os.path.exists(CHL_MONTHLY):
    c = xr.open_dataset(CHL_MONTHLY)
    c = c[[v for v in c.data_vars if "chl" in v.lower()][0]]
    c = pp.climatology(c) if "time" in c.dims else c
    chl_obs = {"satellite": c.assign_attrs(units="mg/m3")}
pp.plot_seasonal_cycles(chl_pft_clim, chl_obs, grid, normalize=True, log=False,
                        title="Surface chlorophyll, normalised by the annual mean")
plt.show()
pp.plot_seasonal_cycles(chl_pft_clim, chl_obs, grid, units="mg m-3", title="Surface chlorophyll")
plt.show()
phen_chl = {k: pp.phenology(chl_pft_clim[k]) for k in chl_pft_clim.data_vars}
for metric in ("peak", "duration"):
    pp.plot_phenology(phen_chl, metric, grid, suptitle=f"Surface chlorophyll {metric}, per phytoplankton group")
    plt.show()
if chl_obs:
    cmp = pp.phenology_comparison(chl_pft_clim["total"], chl_obs["satellite"], grid)
    pp.plot_phenology_comparison(cmp, model_label=MODEL_LABEL, obs_label="satellite",
                                 suptitle="Surface chlorophyll phenology")
    plt.show()
    display(cmp["stats"].round(2))
""")
b.md(r"""
## 4. Growth limitation of the phytoplankton groups

Which factor limits the growth of each PISCES group most, from the online diagnostics (`diad_T`): light (`LNlight`,
`LDlight`), iron (`LNFe`, `LDFe`) and `Mumax` (temperature). PISCES writes the nutrient terms only as their minimum
(`LNnut`, `LDnut`), so nitrogen (NO3 + NH4), phosphate and silicate (diatoms) are computed from the `ptrc_T`
concentrations with the formulas and half-saturation constants of `p4zlim` (`pp.PISCES_LIM`, set your own with
`constants=`). Each term is between 0 and 1 (1 = not limiting); the most limiting factor is the smallest term, mapped
for the upper 100 m weighted by the biomass of the group, annual mean, then winter and summer of each hemisphere.
**Hatched: no factor strongly limiting (every term > 0.5).** Temperature is mapped but not ranked: PISCES growth
increases with temperature without optimum, so its term is only relative to the warmest water.
""")
b.code(r"""
# PISCES namelists of the run (half-saturation constants): namelist_pisces_ref then _cfg, next to the outputs or
# set by hand, e.g. NAMELIST = ["/path/namelist_pisces_ref", "/path/namelist_pisces_cfg"]; None: pypisces defaults
run_dir = os.path.dirname(model_files["ptrc"])
NAMELIST = [f for f in (os.path.join(run_dir, "namelist_pisces_ref"), os.path.join(run_dir, "namelist_pisces_cfg"))
            if os.path.exists(f)] or None
if NAMELIST:
    pp.pisces_settings(NAMELIST)                               # prints the parameters found
LIM_GROUPS = [g for g in ("nano", "diatoms", "pico") if pp.PHYTO_GROUPS[g]["tracer"] in ds]
lim_layers = {}
for g in LIM_GROUPS:
    try:
        terms = pp.limitation_terms(g, diad, ds, namelist=NAMELIST)
    except ValueError as err:                                  # no online diagnostic and no tracer
        print(err)
        continue
    if YEARS:
        terms = terms.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    biomass = ds[pp.PHYTO_GROUPS[g]["tracer"]]
    lim_layers[g] = pp.limitation_layer(terms, grid, zmax=100, biomass=biomass).compute()
    pp.plot_limitation(lim_layers[g], grid)
    plt.show()
if not lim_layers:
    print("no limitation term available (diad_T without L?light / L?Fe / Mumax, ptrc_T without nutrients)")
""")
b.code(r"""
# most limiting factor by season (December-February and June-August)
if lim_layers:
    import cartopy.crs as ccrs
    seasons = {"Dec-Feb": (12, 1, 2), "Jun-Aug": (6, 7, 8)}
    fig, axes = plt.subplots(len(lim_layers), 2, figsize=(13, 4.2 * len(lim_layers)), squeeze=False,
                             subplot_kw={"projection": ccrs.Robinson()})
    rows = []
    for i, g in enumerate(lim_layers):
        terms = pp.limitation_terms(g, diad, ds, verbose=False, namelist=NAMELIST)
        biomass = ds[pp.PHYTO_GROUPS[g]["tracer"]]
        for j, (lab, months) in enumerate(seasons.items()):
            lay = pp.limitation_layer(terms, grid, zmax=100, biomass=biomass, months=months).compute()
            _, _, code = pp.plot_most_limiting(lay, grid, ax=axes[i, j], legend=(i == len(lim_layers) - 1),
                                               title=f"{pp.PHYTO_GROUPS[g]['label']}, {lab}")
            area = grid.area.where(code.notnull())
            share = {f: float(grid.area.where(code == k).sum() / area.sum()) for k, f in enumerate(code.attrs["factors"])}
            rows.append({"group": pp.PHYTO_GROUPS[g]["label"], "season": lab, **share})
    fig.tight_layout(); plt.show()
    display((pd.DataFrame(rows).set_index(["group", "season"]) * 100).round(1).rename(columns=lambda c: c + " (% area)"))
""")
b.md(r"""
**Check of the offline nutrient terms.** PISCES writes the minimum of its nutrient terms (`LNnut`, `LDnut`), which
holds iron too in some versions: both minima are compared with it. A poor match means other half-saturation constants
(set `NAMELIST`) or nutrients not in the model's own units.
""")
b.code(r"""
for g in lim_layers:
    terms = pp.limitation_terms(g, diad, ds, verbose=False, namelist=NAMELIST)
    if YEARS:
        terms = terms.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    if "online_nut" not in terms:
        print(f"{pp.PHYTO_GROUPS[g]['label']}: no online nutrient term (LNnut / LDnut) to check against")
        continue
    table, fig = pp.check_limitation(terms, grid, biomass=ds[pp.PHYTO_GROUPS[g]["tracer"]])
    plt.show()
    display(table.round(3))
""")
b.md(r"""
## 5. Plankton carbon biomass vs MAREDAT

MAREDAT (Buitenhuis et al. 2013) gridded measurements are mostly empty: each non-empty cell is matched with the model
monthly climatology (same calendar month, nearest wet cell, model interpolated to the sample depth), so model and
observations are averaged over the same places, months and depths. The pairs are grouped by depth layer (0–5, 5–25,
25–100 m and 100 m–bottom): medians with the 25th–75th percentiles (log axis) and the number of pairs per layer, for
each group with a PISCES counterpart (diatoms `PHY2`, microzooplankton `ZOO`, mesozooplankton `ZOO2`; coccolithophores have no
PISCES counterpart).
""")
b.code(r"""
groups = pp.available_maredat(obs_files["maredat"]) if have(obs_files["maredat"]) else []
groups = [g for g in groups if pp.maredat.MAREDAT_GROUPS[g]["pisces"] in ds]
print("MAREDAT groups with a model counterpart:", groups)
if groups:
    fig, axes = plt.subplots(1, len(groups), figsize=(6.8 * len(groups), 4.8), squeeze=False)
    layer_tables = {}
    for ax, g in zip(axes[0], groups):
        layer_tables[g] = pp.maredat_layer_stats(ds, grid, g, obs_files["maredat"])
        pp.plot_maredat_layers(layer_tables[g], ax=ax, log=True)
    fig.tight_layout(); plt.show()
    display(pd.concat({g: t[["n", "obs_median", "model_median", "obs_mean", "model_mean"]]
                       for g, t in layer_tables.items()}).round(3))
else:
    print("no MAREDAT file with a model counterpart (download_observations, section 1b of the tutorial)")
""")
b.md(r"""
## 6. Vertical POC fluxes vs the global POC flux database

Sediment-trap and 234Th fluxes of particulate organic carbon (pypisces data repository,
`Global_POC_Database_2026-08-14.csv`, mg C m⁻² d⁻¹). Each measurement is matched with the model **in space and in
time**: nearest wet model cell, model interpolated to the measurement depth, and the model month of the **same year
and month**; a trap deployment is compared with the model averaged over the months of its deployment window (weighted
by the days of each month). Measurements outside the model run are not compared (set `POC_TIME = "climatology"` to
compare the same calendar months whatever the year).

**Measurements used** (`POC_KINDS`): `"water column"` (default: sediment traps, 234Th, CTD/rosette; sediment cores and
trawls/dredges, which sample the sea floor, are left out), `"all"`, `"traps"`, `"thorium"`, `"ctd"`, or a list such
as `["traps", "thorium"]`; `POC_TRAP_TYPES = "moored"` or `"drifting"` restricts the traps. The inventory of the
database is printed first.

Model fluxes, when available:

* **online**: the 3-D sinking flux written by PISCES (`EXPC`, `diad_T`), or `EPC100` (100 m only);
* **offline**: rebuilt from the concentrations, F = ws_POC POC + ws_GOC GOC, with the PISCES sinking speeds
  (`wsbio` = 2 m/d, `wsbio2` = 50 m/d by default: `pp.pocflux.PISCES_SINKING`; set them from your
  `namelist_pisces_cfg`).

Fluxes span orders of magnitude: statistics on log10 values; Martin et al. (1987) exponent b fitted below 100 m.
""")
b.code(r"""
POC_TIME = "window"          # "window" (same year and month(s)), "month", or "climatology"
POC_KINDS = "water column"   # "all", "traps", "thorium", "ctd", ["traps", "thorium"]...
POC_TRAP_TYPES = None        # None (all traps), "moored", "drifting"
if have(obs_files.get("poc", "")):
    display(pp.poc_flux_inventory(pp.open_poc_flux(obs_files["poc"], kinds="all", verbose=False)))
    poc_obs = pp.open_poc_flux(obs_files["poc"], kinds=POC_KINDS, trap_types=POC_TRAP_TYPES)
    poc_tables = {}
    for method in ("online", "offline"):
        try:
            f = pp.model_poc_flux(ds, diad, method=method)        # mg C m-2 d-1
        except KeyError as err:
            print(f"{method} flux not available: {err}")
            continue
        if YEARS:
            f = f.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
        mu = pp.poc_flux_matchup(f, grid, poc_obs, time=POC_TIME, label=f"POC flux ({method})")
        if mu.attrs["n_matched"] == 0:
            continue
        fig, axes, st = pp.plot_poc_flux_matchup(mu, title=f"POC flux, {f.attrs['method']}")
        plt.show()
        pp.plot_poc_flux_map(mu, title=f"POC flux measurements, log10(model / obs) ({method})")
        plt.show()
        poc_tables[method] = pp.poc_flux_stats(mu, by=("kind", "trap_type"))
    if poc_tables:
        display(pd.concat(poc_tables).round(2))
else:
    print("POC flux database not downloaded (download_observations, section 1b of the tutorial): skipped")
""")
b.md(r"""
## 7. Carbon export and transfer efficiency

Sinking POC flux at 100 m, at the base of the mixed layer (annual maximum of the monthly MLD climatology) and at
1000 m, from the online `EXPC` (offline flux from POC and GOC otherwise); export ratio (e-ratio, export at 100 m / NPP)
and transfer efficiency (flux at 1000 m / flux at 100 m). **CaCO3 and opal**: online `EXPCAL`, `EXPSI` (or `EPCAL100`,
`EPSI100` at 100 m), otherwise the calcite `CAL` and biogenic silica `GSI` sinking at the GOC speed (`p4zsink`); molar
CaCO3 : POC (rain ratio) and Si : C of the export. Budgets in Pg C/yr (opal in Tmol Si/yr), global and per RECCAP2
basin; the published ranges of the global POC and CaCO3 export are shaded on the bar chart.

**Published global estimates** (`pp.literature_table()`):

| quantity | estimate | references |
|---|---|---|
| NPP | 48.5 Pg C/yr (VGPM-based); ~52 (CbPM); ~50–60 | Field et al. (1998); Westberry et al. (2008); Henson et al. (2024) |
| POC export (base of the euphotic zone / 100 m) | ~5–12 Pg C/yr; ~6 | Boyd and Trull (2007); Henson et al. (2011); Siegel et al. (2014); DeVries and Weber (2017) |
| POC sequestration flux | 0.33 Pg C/yr at 2000 m; 0.72 at the top of the permanent pycnocline | Guidi et al. (2015) |
| transfer efficiency to 1000 m | ~0.25 at high latitudes, ~0.05 in the subtropical gyres; ~0.1 for the Martin curve (b = 0.86) | Weber et al. (2016); Martin et al. (1987) |
| CaCO3 export | 0.90 (0.72–1.05) Pg C/yr; published 0.4–1.8; 0.6 at 100 m | Battaglia et al. (2016); Berelson et al. (2007); Buitenhuis et al. (2019) |
| CaCO3 : POC export (rain ratio, 100 m) | 0.06 ± 0.03 (molar) | Sarmiento et al. (2002) |
| biogenic silica production | 240 ± 40 Tmol Si/yr; 255 (update) | Nelson et al. (1995) in Tréguer and De La Rocha (2013); Tréguer et al. (2021) |

The opal export is a fraction of the production that is not well constrained globally: compare the model production
and export with the production estimates, and the Si : C ratio with the diatom-dominated regions.
""")
b.code(r"""
exp_flux = None
for method in ("online", "offline"):
    try:
        exp_flux = pp.model_poc_flux(ds, diad, method=method)
        break
    except KeyError as err:
        print(f"{method} flux not available: {err}")
if exp_flux is not None and "depth" in exp_flux.dims:
    if YEARS:
        exp_flux = exp_flux.sel(time=slice(str(YEARS[0]), str(YEARS[1])))
    exp_mean = exp_flux.mean("time").compute()
    mld_max = None
    if have(model_files.get("gridT", "")):
        Tg = pp.open_nemo(model_files["gridT"], grid=grid)
        if (mv := pp.find_model_mld(Tg)):
            m = Tg[mv].sel(time=slice(str(YEARS[0]), str(YEARS[1]))) if YEARS else Tg[mv]
            mld_max = pp.climatology(m).max("month").compute()
    basins = pp.reccap2_masks(target=grid)["open_ocean"] if have(mask_files.get("reccap2", "")) else None
    minerals = {}
    for mineral in ("caco3", "opal"):
        try:
            m = pp.model_mineral_flux(ds, diad, mineral=mineral)
            if "depth" not in m.dims:
                print(f"{mineral}: 100 m only ({m.attrs['method']}), left out of the budget")
                continue
            m = m.sel(time=slice(str(YEARS[0]), str(YEARS[1]))) if YEARS else m
            minerals[mineral] = m.mean("time").compute()
            print(f"{mineral}: {m.attrs['method']}")
        except KeyError as err:
            print(f"{mineral} flux not available: {err}")
    budget = pp.export_budget(exp_mean, grid, npp=npp_mod.mean("time").compute(), mld=mld_max, regions=basins,
                              caco3=minerals.get("caco3"), opal=minerals.get("opal"))
    display(budget.round(3))
    display(pp.literature_table())
    pp.plot_export_budget(budget, title=f"Global carbon export, {MODEL_LABEL} ({exp_flux.attrs.get('method', '')})")
    plt.show()
    e100 = pp.flux_at_depth(exp_mean, 100)
    maps = {"export at 100 m (mg C m-2 d-1)": (e100, dict(cmap="viridis", log=True)),
            "e-ratio (export 100 m / NPP)": (pp.export_ratio(e100, npp_mod.mean("time").compute()),
                                              dict(cmap="magma", vmin=0, vmax=0.5)),
            "transfer efficiency F(1000 m) / F(100 m)": (pp.transfer_efficiency(exp_mean),
                                                          dict(cmap="cividis", vmin=0, vmax=0.4))}
    if "caco3" in minerals:
        c100 = pp.flux_at_depth(minerals["caco3"], 100)
        maps["CaCO3 export at 100 m (mmol C m-2 d-1)"] = (c100, dict(cmap="viridis", log=True))
        maps["CaCO3 : POC export at 100 m (molar)"] = (c100 * 12.011 / e100.where(e100 > 0),
                                                       dict(cmap="PuOr_r", vmin=0, vmax=0.12))
    if "opal" in minerals:
        o100 = pp.flux_at_depth(minerals["opal"], 100)
        maps["opal export at 100 m (mmol Si m-2 d-1)"] = (o100, dict(cmap="viridis", log=True))
        maps["Si : C export at 100 m (molar)"] = (o100 * 12.011 / e100.where(e100 > 0), dict(cmap="BrBG", vmin=0, vmax=0.3))
    if mld_max is not None:
        maps["export at the maximum MLD (mg C m-2 d-1)"] = (pp.flux_at_depth(exp_mean, mld_max),
                                                            dict(cmap="viridis", log=True))
    for title, (da, kw) in maps.items():
        log = kw.pop("log", False)
        pp.plot_map(np.log10(da.where(da > 0)) if log else da, land_mask=grid, title=("log10 " if log else "") + title,
                    robust=not ("vmax" in kw), **kw)
        plt.show()
else:
    print("no 3-D sinking flux (EXPC, or POC/GOC): export budget skipped")
""")
b.md("## Summary")
b.code(SUMMARY)
b.write("4_ecosystem.ipynb")

# ====================================================================== 5. CMIP6 benchmark
b = Book()
b.md(r"""
# General assessment 5: the run among the CMIP6 models

The NEMO-PISCES run next to the CMIP6 Earth system models with ocean biogeochemistry (`historical`, 1995–2014, first
member of each model), against the same observations: temperature, salinity, nitrate, phosphate, silicate and oxygen
(WOA23), net primary production (CbPM), mixed-layer depth (de Boyer Montégut) and air-sea CO2 flux (Takahashi et al.
2009); Taylor diagrams, benchmark heat maps, and global budgets with the published estimates.
""" + INTRO + r"""
**CMIP6 data.** The models are read from a CMIP6 archive in its directory layout (e.g. the IPSL ESPRI mirror):
`pp.set_cmip6_root(path)`, `$PYPISCES_CMIP6_ROOT` or `cmip6: root:` in `datasets.yaml`. Only their monthly
climatologies on the observation grids are kept (`pp.cmip6_climatology`, cached in `data/derived`): run
`examples/cmip6_preprocess.py` once (batch job) to compute them; this notebook then reads them in seconds. With the
synthetic case, two fake models stand in for the archive.
""")
b.code(SETUP)
b.code(r"""
CMIP6_MODELS = list(pp.CMIP6_MODELS)             # or a subset, e.g. ["CNRM-ESM2-1", "IPSL-CM6A-LR"]
CMIP6_YEARS = pp.CMIP6_PERIOD                     # (1995, 2014)
if USE_SYNTHETIC:
    pp.set_cmip6_root(synthetic.make_cmip6_like(os.path.join(pp.data_dir("synthetic"), "cmip6"), model_files["mesh"]))
    CMIP6_MODELS, CMIP6_YEARS = ["FAKE-ORCA", "FAKE-REG"], (2000, 2001)
# else: pp.set_cmip6_root("/bdd/CMIP6")          # IPSL ESPRI mirror (to confirm), or cmip6: root: in datasets.yaml
CMIP6_ROOT = pp.cmip6_root()
if CMIP6_ROOT is None:
    print("no CMIP6 archive set: the CMIP6 models are left out (pp.set_cmip6_root(path))")
    CMIP6_MODELS = []
else:
    print("CMIP6 archive:", CMIP6_ROOT, "| period", CMIP6_YEARS)
    display(pp.cmip6_inventory(models=CMIP6_MODELS))
""")
b.md(r"""
## Model run and observations

The run is averaged over `YEARS` (monthly climatology for the surface fields) and put on each observation grid
(`pp.on_obs_grid`); the CMIP6 models are read from the cache (computed on first use).
""")
b.code(r"""
run = pp.Run(files=model_files, grid=grid, label=MODEL_LABEL, years=YEARS, cache=CACHE)
OBS = pp.reference_observations(obs_files)      # {variable: (observations, "mean" / "month", label)}
VARIABLES = {}
for var, (obs, kind, lab) in OBS.items():
    try:
        VARIABLES[var] = (run.field(var, kind), obs, kind, lab)
    except (KeyError, FileNotFoundError) as err:
        print(f"{MODEL_LABEL} {var}: {err}")
print("variables:", list(VARIABLES))

fields, obs_fields = {MODEL_LABEL: {}}, {}
for var, (run_field, obs, kind, lab) in VARIABLES.items():
    obs_fields[var] = obs
    fields[MODEL_LABEL][var] = pp.on_obs_grid(run_field, grid, obs).compute()
    for m in CMIP6_MODELS:
        try:
            fields.setdefault(m, {})[var] = pp.cmip6_climatology(var, m, obs, years=CMIP6_YEARS, kind=kind, verbose=False)
        except (FileNotFoundError, ValueError) as err:
            print(f"{m} {var}: {err}")
availability = pd.DataFrame({m: {v: "x" if v in f else "" for v in VARIABLES} for m, f in fields.items()}).T
display(availability)
""")
b.md(r"""
## Taylor diagrams

Normalised Taylor diagrams of the time-mean fields: 3-D tracers volume-weighted, surface fields area-weighted. Colours
are variables, markers models; the run is the first model.
""")
b.code(r"""
three_d = [v for v in ("thetao", "so", "no3", "po4", "si", "o2") if v in VARIABLES]
surface = [v for v in ("intpp", "mlotst", "fgco2") if v in VARIABLES]
tmean = lambda da: da.mean("month") if "month" in da.dims else da
for group, weights in ((three_d, "volume"), (surface, "area")):
    if not group:
        continue
    mods = {m: {v: tmean(f[v]) for v in group if v in f} for m, f in fields.items()}
    pp.taylor_diagram({m: d for m, d in mods.items() if d}, {v: tmean(obs_fields[v]) for v in group}, weights=weights,
                      title=("3-D fields" if weights == "volume" else "surface fields") + " vs observations")
    plt.show()
""")
b.md(r"""
## Benchmark heat maps

Normalised errors of every model and variable (`pp.benchmark`): colours are the error relative to the multi-model
median of each row (blue = better), as in Gleckler et al. (2008). The surface fields with a seasonal cycle add the
temporal modes.
""")
b.code(r"""
for group, modes, weights in ((three_d, ("space",), "volume"), ([v for v in surface if v != "fgco2"], ("space", "time", "time_local"), "area")):
    if not group:
        continue
    mods = {m: {v: f[v] for v in group if v in f} for m, f in fields.items()}
    mods = {m: d for m, d in mods.items() if len(d) == len(group)}
    if len(mods) < 2:
        print("fewer than two models with", group, ": no heat map")
        continue
    score = pp.benchmark(mods, {v: obs_fields[v] for v in group}, modes=modes, weights=weights)
    pp.plot_benchmark(score)
    plt.show()
""")
b.md(r"""
## Global budgets

Run and CMIP6 models (time means; CMIP6 integrals with the model cell areas and volumes), observation-based values
computed from the files of this notebook (dashed lines) and published ranges (shaded): NPP (48.5–60 Pg C/yr: Field
et al. 1998, Westberry et al. 2008, Henson et al. 2024), POC export (~5–12 Pg C/yr: Henson et al. 2011, Siegel et al.
2014, DeVries and Weber 2017), CaCO3 export (0.4–1.8 Pg C/yr, Berelson et al. 2007; 0.90 (0.72–1.05), Battaglia et al.
2016); see `pp.literature_table()`.
""")
b.code(r"""
run_glob = run.global_budgets()                  # NPP, export, CaCO3, opal, CO2 flux, OMZ volumes, AMOC
table = pp.cmip6_global_table(CMIP6_MODELS, years=CMIP6_YEARS, verbose=False, extra={MODEL_LABEL: run_glob}) \
    if CMIP6_MODELS else pd.DataFrame({MODEL_LABEL: run_glob}).T
table = table.loc[[MODEL_LABEL] + [m for m in table.index if m != MODEL_LABEL]]

obs_glob = {}
if have(obs_files["npp_cbpm"]):
    obs_glob["NPP (Pg C/yr)"] = float(pp.npp_total(pp.open_npp_satellite("cbpm", obs_files["npp_cbpm"]).mean("month")))
if have(obs_files["takahashi2009"]):
    obs_glob["air-sea CO2 flux (Pg C/yr, into the ocean)"] = pp.open_takahashi2009(obs_files["takahashi2009"]).attrs["global_flux_PgC_yr"]
if have(obs_files.get("woa_o")):
    o2w = pp.open_woa(obs_files["woa_o"], "o")
    for thr in (60, 20):
        obs_glob[f"O2 < {thr} µmol/kg (10^6 km3)"] = float(pp.volume_below(o2w, thr)) * 1e-15
try:
    obs_glob["AMOC 26.5°N (Sv)"] = float(pp.open_rapid(obs_files["rapid"])["moc"].mean())
except (FileNotFoundError, KeyError):
    pass
display(table.round(2))
display(pd.Series(obs_glob, name="observations").round(2).to_frame())
if REPORT_DIR:
    table.to_csv(os.path.join(REPORT_DIR, "budgets_cmip6.csv"))
    pd.Series(obs_glob, name="observations").to_csv(os.path.join(REPORT_DIR, "budgets_observations.csv"))
pp.plot_cmip6_global(table, highlight=MODEL_LABEL, obs=obs_glob, title="Global budgets: run, CMIP6 models, observations")
plt.show()
display(pp.literature_table())
""")
b.write("5_cmip6_benchmark.ipynb")

# ====================================================================== 6. Comparison of two runs
b = Book()
b.md(r"""
# General assessment 6: comparison of two runs

Two NEMO-PISCES runs (the first is the reference) on the same observations: maps of the difference (second − first)
for each variable, statistics of each run against the observations side by side (bias, RMSE, correlation, normalised
standard deviation and centred RMSE; the best run of each row), normalised Taylor diagrams and global budgets (NPP,
export, CaCO3, opal, CO2 flux, oxygen minimum zones, AMOC) with the published estimates.
""" + INTRO + r"""
**Second run.** Set `RUN_B` (and `MESH_B` when its grid differs; maps of differences need the same grid). With the
synthetic case, a perturbed copy of the synthetic run stands in (warmer, less nitrate, lower export...).
""")
b.code(SETUP)
b.code(r"""
RUN_B = os.environ.get("PYPISCES_RUN_B", "/path/to/my_other_run/")   # outputs of the second run
MESH_B = os.environ.get("PYPISCES_MESH_B") or None                     # None: same mesh mask as the first run
LABEL_A, LABEL_B = MODEL_LABEL, os.environ.get("PYPISCES_LABEL_B", "Run B")
YEARS_B = YEARS                                   # years averaged in the second run
VARIABLES = None                                  # None: every variable with observations; or e.g. ["thetao", "no3", "o2"]
if USE_SYNTHETIC:
    files_b = synthetic.perturbed_run(source=model_files)
    LABEL_A, LABEL_B, YEARS_B = "control", "experiment", YEARS
else:
    files_b = pp.model_files(RUN_B, CONFIG, FREQ, mesh=MESH_B or model_files["mesh"])
run_a = pp.Run(files=model_files, grid=grid, label=LABEL_A, years=YEARS, cache=CACHE)
run_b = pp.Run(files=files_b, grid=grid if MESH_B is None else None, label=LABEL_B, years=YEARS_B, cache=CACHE)
OBS = pp.reference_observations(obs_files)
print(run_a, run_b, "| observations:", list(OBS))
""")
b.md(r"""
## Maps of differences, scores and Taylor diagrams

For each variable: the second run, the first run and their difference (surface, 200 m and 1000 m for 3-D fields).
""")
b.code(r"""
res = pp.compare_runs([run_a, run_b], OBS, variables=VARIABLES, depths=MAP_DEPTHS, budgets=False)
""")
b.md("## Scores against the observations")
b.code(r"""
if res["scores"] is not None:
    sc = res["scores"]
    display(sc.style.format({c: "{:.3f}" for c in sc.columns if c != "best"})
              .apply(lambda r: ["font-weight: bold" if c == r["best"] else "" for c in r.index], axis=1))
    if REPORT_DIR:
        sc.to_csv(os.path.join(REPORT_DIR, "scores_runs.csv"))
    wins = sc["best"].value_counts()
    print("rows where each run is best:", wins.to_dict())
""")
b.md("## Global budgets")
b.code(r"""
budgets = pd.DataFrame({r.label: r.global_budgets() for r in (run_a, run_b)}).T
display(budgets.round(3))
if REPORT_DIR:
    budgets.to_csv(os.path.join(REPORT_DIR, "budgets_runs.csv"))
diff = (budgets.loc[LABEL_B] - budgets.loc[LABEL_A]).to_frame(f"{LABEL_B} − {LABEL_A}")
diff["relative (%)"] = 100 * diff.iloc[:, 0] / budgets.loc[LABEL_A].abs()
display(diff.round(2))
pp.plot_cmip6_global(budgets, highlight=LABEL_B, title="Global budgets of the two runs")
plt.show()
display(pp.literature_table())
""")
b.write("6_compare_runs.ipynb")
