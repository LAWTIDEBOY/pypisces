"""Build examples/pypisces_tutorial.ipynb (run: python build_notebook.py)."""
import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# pypisces: tutorial covering every feature

**pypisces** post-processes NEMO-PISCES outputs on the original curvilinear **ORCA** grid:

| # | Section | Main functions |
|---|---|---|
| **1** | **Setup and data** | |
| 1a | Input files | `model_files`, `obs_files`, `download_masks`, `synthetic.tutorial_files`, `download_natural_earth`, `data_dir` |
| 1b | Download the observational atlases once | `observation_status`, `download_settings`, `download_observations` |
| 1c | Grid geometry | `ORCAGrid` (halo, area, volume, masks, nearest point, regions) |
| 1d | Reading outputs | `open_nemo` |
| **2** | **Basic plots and analysis** | |
| 2a | Maps | `plot_map` |
| 2b | Sections / transects | `section`, `zonal_section`, `meridional_section`, `plot_section` |
| 2c | Profiles, Hovmöller, time series | `profile`, `hovmoller`, `lat_time_hovmoller`, `plot_profile`, `plot_hovmoller`, `plot_timeseries` |
| 2d | Zonal / meridional means | `zonal_stat`, `meridional_stat`, `plot_zonal_mean`, `plot_meridional_mean` |
| 2e | Polar maps | `plot_map(polar="north")` |
| **3** | **Diagnostics and analysis** | |
| 3a | Statistics other than the mean | `stat=` everywhere: `horizontal_stat`, `volume_stat`, `vertical_stat`, `time_stat`, `climatology` |
| 3b | Regridding and WOA comparison | `RegularRegridder`, `regrid_like`, `interp_depth`, `open_woa`, `to_model_units`, `to_obs_units`, `seawater_density`, `compare`, `plot_comparison` |
| 3c | Regional masks: RECCAP2, MEOW/PPOW, MEOW Arctic realm, WWF Arctic ecoregions with central basins | `reccap2_masks`, `reccap2_subregions`, `meow_masks`, `ppow_masks`, `meow_masks(realm="Arctic")`, `wwf_arctic_masks`, `RegionMask`, `RegionMask.merge` |
| 3d | TEOS-10 Θ–S_A diagrams | `to_teos10`, `sigma`, `freezing_temperature`, `plot_ts` |
| 3e | Taylor diagrams | `taylor_stats`, `taylor_diagram`, `TaylorDiagram` |
| 3f | Multi-model benchmark heat map | `benchmark`, `plot_benchmark`, `benchmark_table`, `rank_models` |
| **4** | **Comparison with atlases and observations** | |
| 4a | SOCAT fCO2 and air–sea CO2 fluxes (bulk formula) | `open_socat`, `co2_flux`, `fco2_from_pco2`, `points_from_grid`, `matchup` |
| 4b | GLODAP bottles and mapped climatology | `open_glodap`, `glodap_to_grid`, `sample_model_at`, `glodap_mapped_in_model_units` |
| 4c | Sea-ice area and extent vs NSIDC | `sea_ice_area_extent`, `load_nsidc`, `compare_sea_ice`, `plot_sea_ice`, `plot_sea_ice_edge` |
| 4d | Sea-ice concentration maps (NSIDC-0051) | `download_nsidc0051`, `open_nsidc0051`, `nsidc0051_climatology`, `model_on_nsidc0051`, `nsidc0051_area_extent`, `plot_nsidc0051` |
| 4e | Mixed-layer depth vs atlases | `open_mld_deboyer`, `open_mld_sallee`, `find_model_mld`, `mixed_layer_depth`, `compare_mld`, `plot_mld_maps`, `plot_mld_zonal`, `plot_mld_seasonal` |
| 4f | Air–sea CO2 fluxes and pCO2 vs Chau et al. (2022) and Takahashi et al. (2009) | `open_chau2022`, `open_takahashi2009`, `to_chau_units`, `co2_flux_budget`, `co2_flux_budget_table`, `plot_co2_flux_budget_bars`, `compare_surface_carbon`, `map_comparison` |
| 4g | Match-ups with scattered observations | `matchup`, `matchup_stats`, `plot_matchup` |
| 4h | Currents on U/V points vs altimetry (optional Copernicus Marine file) | `geo_currents`, `geostrophic_from_ssh`, `open_altimetry`, `regrid_vectors`, `vector_stats`, `kinetic_energy`, `plot_currents` |
| 4i | Temperature and salinity vs PHC3.0 (Arctic, seasons) | `open_phc`, `RegularRegridder`, `compare` |
| 4j | Dissolved iron vs Huang et al. (2022) | `open_dfe`, `convert_units`, `compare`, `plot_comparison` |
| 4k | Satellite NPP (CbPM, VGPM, Arctic) and chlorophyll (Southern Ocean, Arctic) | `open_npp_satellite`, `open_npp_arctic`, `open_chl_johnson2013`, `open_chl_occci_arctic`, `model_npp`, `model_surface_chl`, `npp_total` |
| 4l | Plankton biomass vs MAREDAT (match-ups, bars by depth layer) | `open_maredat`, `maredat_inventory`, `maredat_to_model_units`, `maredat_points`, `matchup`, `maredat_layer_stats`, `plot_maredat_layers` |
| 4m | AMOC: stream function (online `zomsfatl` / offline from v), profile and maximum at 26.5°N vs RAPID | `atlantic_mask`, `moc_offline`, `open_moc`, `amoc_strength`, `open_rapid`, `plot_moc`, `plot_moc_profile`, `plot_amoc_timeseries` |
| 4n | Vertical POC fluxes vs the global POC flux database (traps, 234Th...; selection by kind), match-ups in space and time | `open_poc_flux` (`kinds=`, `trap_types=`), `poc_flux_inventory`, `model_poc_flux` (online `EXPC` / offline POC, GOC and sinking speeds), `pisces_goc_sinking`, `poc_flux_matchup`, `poc_flux_stats`, `martin_b`, `plot_poc_flux_matchup`, `plot_poc_flux_map` |
| **5** | **Composing figures** | `ax=` / `fig=` on every plot, `get_fig_ax` |
| **6** | **Large datasets** | dask, reusing weights, saving masks |

By default the notebook runs on **synthetic files** created on the fly on a tripolar ORCA2-like grid
(2°, north poles over Canada and Siberia, real coastlines from the RECCAP2 sea mask), so it works anywhere.
To use your own run, set `USE_SYNTHETIC = False` and `RUN`, `CONFIG`, `FREQ` in the setup cell (section 1a).
""")

md("## 1. Setup and data")
code(r"""
import glob
import os
import warnings

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import pandas as pd
import pypisces as pp
from pypisces import synthetic

warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN slices over land
plt.rcParams.update({"figure.dpi": 80})
# figure style (applied by pypisces at import: 13 pt text, 2 pt lines, ticks, grids); for talks or dense panels:
# pp.set_style(scale=1.2)        # or 0.85; pp.set_style("matplotlib") for the matplotlib defaults
print("pypisces", pp.__version__)
""")
md(r"""
### 1a. Input files

**Model outputs.** NEMO writes its outputs through XIOS, one file per output frequency and grid point type, named
`<CONFIG>_<freq>_<start>_<end>_<type>.nc`, e.g. `ORCA2_1m_20000101_20001231_ptrc_T.nc`:

| part | meaning |
|---|---|
| `ORCA2` | configuration (grid and resolution: ORCA2 ≈ 2°, ORCA1, ORCA025 ≈ 1/4°...) |
| `1m` | output frequency: `1m` monthly means, `1d` daily, `5d`, `1y` yearly |
| `20000101_20001231` | period covered by the file (one file per year or chunk) |
| `ptrc_T`, `diad_T`, `grid_T`... | file type, ending with the point of the Arakawa C-grid where the fields live |

The `*` in a pattern such as `ORCA2_1m_*_ptrc_T.nc` stands for the dates, so the pattern matches every file
of the run; `pp.open_nemo` opens them all as one time series (lazily, with dask).

| file type | content | point |
|---|---|---|
| `ptrc_T` | **p**assive **tr**a**c**ers: the PISCES state variables (NO3, PO4, Si, O2, DIC, Alkalini, Fer, CHL, PHY, ZOO, POC...) | T (cell centre) |
| `diad_T` | PISCES **diag**nostics: air–sea CO2 flux (`Cflx`), pCO2, primary production, export, rates... | T |
| `grid_T` | physics at cell centres: temperature (`votemper`/`thetao`), salinity (`vosaline`/`so`), SSH (`sossheig`/`zos`), mixed-layer depth (`mldr10_3`)... | T |
| `grid_U`, `grid_V` | zonal / meridional velocities (`vozocrtx`, `vomecrty`), on the cell faces | U, V |
| `grid_W` | vertical velocity, vertical diffusivity | W |
| `icemod` | sea ice (SI3: `siconc`, thickness...) | T |
| `mesh_mask.nc` | static grid geometry (positions, cell sizes `e1t`/`e2t`/`e3t`, land–sea masks, depths), written once by NEMO | all |

The exact variables and files depend on the XML output settings of the run (`field_def`, `file_def`).

These patterns, and the locations of the downloaded observations, are written once in `pypisces/datasets.yaml`:
`pp.model_files(RUN, CONFIG, FREQ, mesh=MESH)` fills in the patterns for your run (the mesh mask can be elsewhere), `pp.obs_files()` gives the observation
files in the data folder (`data/obs`, downloaded in section 1b), and `pp.download_masks()` the region masks.
The observation paths never change; to adapt a pattern or a location, copy only the entries to change into
`~/.config/pypisces/datasets.yaml`. With `USE_SYNTHETIC = True`, `synthetic.tutorial_files()` returns the same
dictionaries pointing to synthetic files in `data/synthetic/tutorial`, so the rest of the notebook is identical.
""")
code(r"""
MACHINE = pp.machine_config()                     # known machine (sxioga, sxest): its run and mesh mask
USE_SYNTHETIC = MACHINE is None                   # True: synthetic test case; False: your own run
if MACHINE is not None:                           # datasets.yaml "machines": e.g. .../Arctic_seaice_v1/*ptrc_T.nc
    RUN, CONFIG, FREQ, MESH = MACHINE["run"], MACHINE["config"], MACHINE["freq"], MACHINE["mesh"]
    print("machine", MACHINE["name"], "->", RUN, "| mesh", MESH)
else:
    RUN, CONFIG, FREQ = "/path/to/my_run/", "ORCA2", "1m"   # CONFIG = FREQ = "": any file, RUN/*ptrc_T.nc
    MESH = "/path/to/mesh_mask.nc"                # often shared by several runs (None: in RUN)

print("data folder:", pp.data_dir())              # checked first: everything below is read from / written to it
with pd.option_context("display.max_colwidth", None):       # region masks already there (nothing downloaded yet)
    display(pp.mask_status())

model_files = pp.model_files(RUN, CONFIG, FREQ, mesh=MESH)   # NEMO output patterns (pypisces/datasets.yaml)
obs_files = pp.obs_files()                        # downloaded observations in data/obs (section 1b)
mask_files = pp.download_masks()                  # downloads only the missing masks (silent when all are present)
try:
    pp.download_natural_earth()                   # land on the maps, only if not on disk
except Exception as err:
    print("Natural Earth not available:", err)
if USE_SYNTHETIC:                                 # same keys, synthetic files in data/synthetic/tutorial
    model_files, obs_files = synthetic.tutorial_files(seamask=xr.open_dataset(mask_files["reccap2"]).seamask)
files_table = pd.Series(model_files, name="model files").to_frame()
with pd.option_context("display.max_colwidth", None):          # full paths, no "..." truncation
    display(files_table.style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}]))
""")
md(r"""
### 1b. Download the observational atlases once

`download_observations` fetches everything needed for the evaluation into `data/obs/` (with a `manifest.json`:
URL, size, SHA-256, date). Already-present files are skipped, interrupted transfers resume, zip/gzip/tar
archives are unpacked, failures are reported without stopping the others, and a second call only retries what is
missing.

| source | content |
|---|---|
| World Ocean Atlas 2023 | T, S, O2, O2 saturation, AOU, NO3, PO4, Si; annual / seasonal / monthly; 5°, 1° or 0.25° |
| SOCAT v2026 gridded | surface fCO2, 1° monthly / yearly / decadal (fluxes: `pp.co2_flux`, section 4a) |
| GLODAPv3 merged product | ~1.5 million bottle samples 1972–2023 (DIC, TA, nutrients, O2...), point data |
| GLODAPv2.2016b mapped (optional) | 1° climatology on 33 depth surfaces (EMODnet ERDDAP mirror) |
| NSIDC Sea Ice Index v4 | Arctic / Antarctic daily extent and monthly extent and area (CSV), 1978–present |
| pypisces data repository | pre-processed atlases: NPP, chlorophyll, MAREDAT, RAPID, air–sea CO2 fluxes (Chau et al. 2022, Takahashi et al. 2009) |
| Copernicus Marine (optional) | any dataset via the official toolbox, e.g. DUACS altimetry (free account; not needed for the diagnostics) |

The first cell lists **every file the evaluation needs** (the `download` section of `pypisces/datasets.yaml`:
WOA23 temperature, salinity, O2, nitrate, phosphate, silicate and AOU, annual, seasonal and monthly; SOCAT; GLODAP; NSIDC;
MLD atlases; NSIDC-0051 sea-ice maps) and whether it is already in `data/obs`. With `USE_SYNTHETIC = False` the next cell **downloads the
missing ones**; files already present are skipped, so after the first run (about 5 GB, mostly WOA fields)
this takes a second. The air–sea CO2 flux products (Chau et al. 2022, Takahashi et al. 2009) and the NSIDC-0051
monthly sea-ice maps come from the pypisces data repository with the rest: no account is needed. The sections that
need a dataset that is not available are skipped with a message.
""")
code(r"""
DOWNLOAD = not USE_SYNTHETIC   # your own run: fetch the observations (only the missing files)

# every file the evaluation needs (download section of pypisces/datasets.yaml) and whether it is already there
status = pp.observation_status()
print(status.status.value_counts().to_dict())
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):   # full names and paths
    display(status[["group", "name", "description", "file", "status", "size_MB"]].style
            .set_properties(**{"text-align": "left"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}]))
""")
code(r"""
if DOWNLOAD:
    obs = pp.download_observations(
        **pp.download_settings(),      # incl. NSIDC-0051 monthly maps and CO2 fluxes (pypisces data repository)
        verbose=True)                  # one line per file: present / downloaded / failed (False: summary only)
    failed = obs["_failed"]
    print(f"{len(obs) - 1 - len(failed)} files available, {len(failed)} failed", *sorted(failed)[:8],
          "..." if len(failed) > 8 else "", "(run again to retry; details in obs['_failed'])" if failed else "")
else:
    print("synthetic case: nothing to download")

# what is available for the sections that need these datasets
HAVE_ALTIMETRY = os.path.exists(obs_files["altimetry"])
HAVE_NSIDC0051 = len(pp.nsidc0051_files("north", "monthly", obs_files["nsidc0051"])) > 0
HAVE_CHAU = os.path.isfile(obs_files["chau2022"])
HAVE_TAKAHASHI = os.path.isfile(obs_files["takahashi2009"])
print("NSIDC-0051:", HAVE_NSIDC0051, "| Chau et al. (2022):", HAVE_CHAU, "| Takahashi et al. (2009):", HAVE_TAKAHASHI,
      "| altimetry (optional):", HAVE_ALTIMETRY)
""")
md(r"""
**Optional: Copernicus Marine.** No diagnostic needs it. With a free account (`pp.cmems_login()` once, on a machine
that can reach Copernicus Marine), any dataset can be subset with `pp.cmems_subset(dataset_id, variables,
start_datetime, end_datetime, bbox=(lon_min, lon_max, lat_min, lat_max), depth=(zmin, zmax))`, opened lazily with
`pp.cmems_open(...)`, or found with `pp.cmems_find("keyword", ...)` (wrappers of `copernicusmarine.subset`,
`open_dataset` and `describe`). The altimetry of section 4h is such a dataset:
`pp.download_observations(cmems=[pp.cmems.ALTIMETRY_MONTHLY_REQUEST])` (into `data/obs/cmems`); the monthly Chau et
al. files can also be fetched with `pp.download_chau2022()` and read with `pp.open_chau2022(pp.obs_dir("cmems",
"chau2022"))`.
""")

md(r"""
### 1c. Grid geometry: `ORCAGrid`

`from_meshmask` reads `glamt/gphit`, `e1t/e2t`, `e3t_0` (partial steps), `tmask`, `gdept_0/gdepw_0`,
detects and removes the two periodic **halo** columns of ORCA grids, and builds a KD-tree on the sphere
(dateline, poles and north fold are handled).
""")
code(r"""
grid = pp.ORCAGrid.from_meshmask(model_files["mesh"])
pp.plotting.MAP_DEFAULTS["land_mask"] = grid     # maps of native fields: model land in grey, "no data" in white
grid
""")
code(r"""
print("ocean surface area: %.1f 10^6 km2" % (float(grid.area.where(grid.mask2d).sum()) / 1e12))
print("ocean volume      : %.3f 10^9 km3" % (float(grid.volume.sum()) / 1e18))
j, i, dist = grid.nearest(-140, 0)
print("nearest ocean point to 140W,0N: j=%d i=%d (%.0f km away)" % (j, i, dist))

# lon/lat boxes, also across the dateline (lon_min > lon_max)
eqpac = grid.region_mask(lon_min=120, lon_max=-70, lat_min=-10, lat_max=10)
natl  = grid.region_mask(-50, -10, 45, 65)
fig, ax, _ = pp.plot_map(grid.bathymetry, cmap="Blues", title="Model bathymetry [m] (from e3t and tmask)")
""")

md(r"""
### 1d. Reading model outputs: `open_nemo`

Renames XIOS dimensions to `time, depth, y, x`, removes the halo, attaches the mesh-mask lon/lat and
masks land (NEMO writes 0 there). Pass `chunks={"time": 12}` for dask-backed lazy loading of many files.
""")
code(r"""
ds = pp.open_nemo(model_files["ptrc"], grid=grid)
T  = pp.open_nemo(model_files["gridT"], grid=grid)
TEMP, SAL = pp.find_model_ts(T)                   # names in your files: votemper/vosaline, thetao/so, toce/soce...
ds
""")

md(r"""
**Fast mode: compute the time means once.** On a real run every `.mean("time")` reads all the files again.
`pp.cached_model` reads them once (all variables in one pass), keeps the result in memory and saves it in
`data/derived/`; the next session reads that small file instead (it is rebuilt automatically when a run file
is newer, or when the variables / years change). The rest of the tutorial uses these shared fields.
On HPC, `pp.start_cluster()` (section 6) also reads the files in parallel.
""")
code(r"""
YEARS = None    # e.g. (2010, 2019) to restrict every model time mean below; None = all years
CACHE = True    # False: compute in memory only, write nothing

chl_vars = ["CHL"] if "CHL" in ds else [v for v in ("NCHL", "DCHL", "PCHL") if v in ds]   # total, or sum of groups
ptrc_mean = pp.cached_model(ds[["NO3", "O2", *chl_vars]], "mean", years=YEARS, cache=CACHE)  # the fields used below
T_mean    = pp.cached_model(T[[TEMP, SAL]], "mean", years=YEARS, cache=CACHE)         # model T and S
ptrc_clim = pp.cached_model(ds[["NO3", "O2", "Fer"]], "climatology", years=YEARS, cache=CACHE)  # monthly
""")
code(r"""
no3 = ds["NO3"].assign_attrs(long_name="Nitrate")   # model units, kept as is (mmol/m3; observations are converted)
clim = ptrc_mean["NO3"].assign_attrs(no3.attrs)     # mean over all time steps (cached)
no3
""")

md(r"""
## 2. Basic plots and analysis

Maps, sections, profiles, Hovmöller diagrams, time series, zonal and meridional means and polar maps of the
model fields.

### 2a. Maps: `plot_map`

Native-grid maps draw each ORCA cell with its true footprint (`pcolormesh` on 2-D lon/lat);
the same function plots regular-grid fields. Any cartopy projection, discrete `levels`, regional `extent`.
""")
code(r"""
fig, ax, _ = pp.plot_map(clim.isel(depth=0), title="Surface NO3 (native grid)")
""")
code(r"""
import cartopy.crs as ccrs

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
pp.plot_map(clim.sel(depth=100, method="nearest"), ax=axes[0], central_longitude=-160,
            levels=np.arange(0, 32, 2), cmap="viridis", title="NO3 at 100 m, Pacific-centred, discrete levels")
pp.plot_map(clim.isel(depth=0), ax=axes[1], projection=ccrs.PlateCarree(), extent=[-80, 20, 0, 70],
            title="North Atlantic (PlateCarree, extent)");
""")

md(r"""
### 2b. Sections along any path

`section` samples great circles between way-points (any number, can cross the dateline) with
nearest-cell or inverse-distance interpolation; continents appear as gaps.
""")
code(r"""
sec_atl = pp.section(clim, grid, [(-30, -70), (-30, 65)], npts=250)
sec_pac = pp.section(clim, grid, [(150, 0), (-100, 0)], npts=300)      # crosses the dateline
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
pp.plot_section(sec_atl, x="lat", ax=axes[0], contours=[5, 10, 20, 30], title="Section along 30°W")
pp.plot_section(sec_pac, x="distance", ax=axes[1], depth_max=1000, kind="contourf",
                title="Equatorial Pacific, 150°E → 100°W");
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
pp.plot_section(pp.zonal_section(clim, grid, lat=-40), x="lon", ax=axes[0], title="Along 40°S")
pp.plot_section(pp.meridional_section(clim, grid, lon=-150), x="lat", ax=axes[1], title="Along 150°W");
""")

md("### 2c. Profiles, Hovmöller diagrams and time series")
code(r"""
t_an, s_an = pp.open_woa(obs_files["woa_t"], "t"), pp.open_woa(obs_files["woa_s"], "s")   # WOA in-situ T, practical S
woa = pp.to_model_units(pp.open_woa(obs_files["woa_n"], "n"), temp=t_an, sal=s_an)        # µmol/kg -> mmol/m3 (TEOS-10 ρ)
fig, ax = pp.plot_profile(
    [pp.profile(clim, grid, lon=-140, lat=0), pp.profile(clim, grid, region=eqpac),
     woa.sel(lon=-140, lat=0, method="nearest")],
    labels=["model at 140°W,0°N", "model, eq. Pacific mean", "WOA at 140°W,0°N"],
    styles=[{}, {"ls": "--"}, {"marker": ".", "ls": "none"}], depth_max=2000)
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(20, 4.2))
pp.plot_hovmoller(pp.hovmoller(no3, grid, region=natl), ax=axes[0], depth_max=500,
                  title="North Atlantic NO3: depth × time")
pp.plot_hovmoller(pp.hovmoller(no3, grid, lon=-30, lat=55), ax=axes[1], depth_max=500,
                  title="At 30°W, 55°N")
pp.plot_hovmoller(pp.lat_time_hovmoller(no3.isel(depth=0), grid, dlat=3), y="lat", ax=axes[2],
                  title="Surface NO3: latitude × time");
""")
code(r"""
fig, ax = pp.plot_timeseries([pp.volume_mean(no3, grid, zmax=100), pp.volume_mean(no3, grid, region=natl, zmax=100)],
                             labels=["global 0–100 m", "N. Atlantic 0–100 m"])
""")

md(r"""
### 2d. Zonal and meridional means

Each cell is binned by **its own** latitude/longitude (ORCA rows are not latitude circles); area-weighted.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
pp.plot_zonal_mean(pp.zonal_mean(clim, grid, dlat=2), ax=axes[0], contours=[5, 15, 25, 35],
                   title="Global zonal mean NO3")
pp.plot_meridional_mean(pp.meridional_mean(clim, grid, dlon=2, region=eqpac, lon0=0), ax=axes[1],
                        depth_max=1500, title="Mean over 10°S–10°N in the Pacific (lon × depth)");
# the meridional mean only has values at the longitudes of the region (here 120–290°E): the axis is cropped to them
""")

md(r"""
### 2e. Polar maps

`plot_map(..., polar="north")` (or `"south"`) draws a polar stereographic map poleward of `lat_limit`, with a
round boundary. The ORCA cells are drawn in projected coordinates, which are continuous across the pole and the
north fold of the tripolar grid. The Arctic ecoregion maps are in section 3c.3–3c.4.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
pp.plot_map(clim.isel(depth=0), ax=axes[0], polar="north", lat_limit=50, title="Surface NO3, north of 50°N")
pp.plot_map(grid.bathymetry, ax=axes[1], polar="south", lat_limit=-50, cmap="Blues", title="Bathymetry, south of 50°S");
""")
md(r"""
## 3. Diagnostics and analysis

Statistics, regridding and comparison with the World Ocean Atlas, regional masks, TEOS-10 Θ–S_A diagrams, Taylor
diagrams and the multi-model benchmark.

### 3a. Statistics other than the mean: `stat=`

Every reduction accepts `stat=` (one name, or a list, which returns a Dataset):

| stat | meaning (w = area, volume or thickness) |
|---|---|
| `mean` | weighted mean |
| `integral` | Σ w·x (area / volume / depth integral) |
| `sum` | unweighted sum |
| `std`, `var` | weighted standard deviation / variance (ddof = 0) |
| `rms` | weighted root mean square |
| `min`, `max` | extremes |
| `median`, `q10`, `q90`, `q2.5`… | weighted quantiles |
| `count` | number of valid cells |
| `weight` | total area / volume / thickness of the valid cells |
""")
code(r"""
h = pp.horizontal_stat(clim, grid, ["mean", "std", "min", "q10", "median", "q90", "max", "integral", "weight"],
                       region=eqpac)
h.sel(depth=[5, 100, 500, 1000], method="nearest").to_dataframe().round(2)
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(20, 4.5))
pp.plot_profile([h["mean"], h["median"]], labels=["mean", "median"], ax=axes[0], depth_max=2000,
                envelopes=[(h["q10"], h["q90"]), None], title="Eq. Pacific: mean, median, q10–q90")
pp.plot_zonal_mean(pp.zonal_stat(clim, grid, "std", dlat=2), ax=axes[1], cmap="magma", title="Zonal std")
pp.plot_meridional_mean(pp.meridional_stat(clim, grid, "max", dlon=5, region=eqpac, lon0=0), ax=axes[2],
                        depth_max=1000, title="Meridional max, 10°S–10°N Pacific");
""")
code(r"""
# per water column (maps): integral over a layer, subsurface maximum, depth of ... any stat
chl = sum(ptrc_mean[v] for v in chl_vars).assign_attrs(ds[chl_vars[0]].attrs, long_name="Chlorophyll")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.3))
inv = pp.vertical_stat(pp.to_mol_m3(ptrc_mean["NO3"]), grid, "integral", zmax=200)   # mol/m3 * m = mol/m2
pp.plot_map(inv.assign_attrs(units="mol m-2", long_name="NO3 0–200 m"), ax=axes[0], title="NO3 inventory 0–200 m")
pp.plot_map(pp.vertical_stat(chl, grid, "max", zmax=300), ax=axes[1], cmap="YlGn", title="Max Chl in 0–300 m");
""")
code(r"""
# volume statistics (global or per region / layer) and inventories
o2_ok = pp.time_has_data(ds["O2"])           # O2 may be missing from some files: those time steps are all NaN
if not o2_ok.all():
    print(f"O2 has no data at {int((~o2_ok).sum())} of {o2_ok.size} time steps: left out")
o2 = ds["O2"].isel(time=np.flatnonzero(o2_ok.values))
print("O2 units in the file:", o2.attrs.get("units", "none (taken as %s)" % pp.obs.MODEL_UNITS))
v = pp.volume_stat(o2, grid, ["mean", "std"], zmax=1000)                       # in the file units
inv = pp.volume_stat(pp.to_mol_m3(o2), grid, "integral", zmax=1000)            # mol/m3 * m3 = mol, any file units
print("O2 inventory 0-1000 m, %s: %.4g Pmol" % (str(o2.time.values[0])[:10], float(inv.isel(time=0)) / 1e15))
v.isel(time=slice(0, 3)).to_dataframe()
""")
code(r"""
# statistics along time
sd = pp.climatology(no3.isel(depth=0), stat="std")              # interannual std of each calendar month
amp = pp.time_stat(pp.climatology(no3.isel(depth=0)), ["min", "max"], dim="month")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.3))
pp.plot_map((amp["max"] - amp["min"]).assign_attrs(units=no3.attrs["units"]), ax=axes[0], cmap="plasma",
            title="Amplitude of the surface NO3 seasonal cycle")
pp.plot_map(pp.time_stat(no3.isel(depth=0), "q90"), ax=axes[1], title="90th percentile in time, surface NO3");
""")

md(r"""
### 3b. Regridding and comparison with the World Ocean Atlas

* `RegularRegridder`: KD-tree on the sphere, inverse-distance (or nearest), land excluded, weights reused.
* `interp_depth`: vertical interpolation onto the 102 WOA levels (`pp.WOA_DEPTHS`).
* `regrid_like`: both at once onto an observation DataArray, with its land mask.
""")
code(r"""
rg = pp.RegularRegridder(grid, lon=woa.lon, lat=woa.lat)                 # weights computed once
model_on_woa = pp.interp_depth(rg(clim), woa.depth.values).where(woa.notnull())
# same as: pp.regrid_like(clim, grid, woa)
pp.periods.climatology_note("NO3 vs WOA23 annual", no3, woa)    # model years averaged vs the years WOA represents
stats = pp.compare(model_on_woa, woa)
stats.sel(depth=[0, 100, 500, 1000, 3000]).to_dataframe().round(3)
""")
md(r"""
**Units: the observations are converted to the model units.** WOA (and GLODAP) concentrations are per mass
(µmol/kg), PISCES outputs per volume (mmol/m³ = µmol/L; read from the `units` attribute, `pp.obs.MODEL_UNITS` if
absent). `pp.to_model_units(obs, temp=, sal=)` multiplies by the seawater density of each cell, computed (TEOS-10)
from the WOA temperature and salinity (in-situ density by default, `density_kind="potential"` for ρ at 0 dbar);
without `temp`/`sal` it uses 1025 kg/m³: 1 µmol/kg = 1.025 mmol/m³. `units="mol/L"` gives other model units.
`woa_in_model_units("n", "00", "01")` does it for a downloaded WOA file and keeps the result in `data/derived`.
The reverse, `to_obs_units(model, temp=, sal=)`, converts the model to µmol/kg with the model T/S.
""")
code(r"""
woa_umolkg = pp.open_woa(obs_files["woa_n"], "n")                            # as distributed: µmol/kg
rho = pp.seawater_density(t_an, s_an)                                        # kg/m3, (depth, lat, lon)
print(woa.attrs["unit_conversion"])                                          # woa (section 3b): mmol/m3, actual ρ
ratio = (woa / pp.to_model_units(woa_umolkg)).mean(("lat", "lon"))          # vs constant 1025 kg/m3
print("actual / constant density:", ratio.sel(depth=[0, 1000, 2000, 4000, 5500], method="nearest").round(4).values)
print("surface mean: %.2f µmol/kg -> %.2f %s" % (float(woa_umolkg.isel(depth=0).mean()),
                                                 float(woa.isel(depth=0).mean()), woa.attrs["units"]))
no3_umolkg = pp.to_obs_units(ds["NO3"], temp=T[TEMP], sal=T[SAL])          # the reverse: model -> µmol/kg (model T/S)
""")
code(r"""
fig, axes = plt.subplots(2, 3, figsize=(18, 8.5))
pp.plot_comparison(model_on_woa.sel(depth=0), woa.sel(depth=0), axes=axes[0], cbar_label="NO3 [mmol/m³]",
                   titles=("Model (1°)", "WOA", "Model − WOA"))
pp.plot_comparison(model_on_woa.mean("lon"), woa.mean("lon"), axes=axes[1], cbar_label="NO3 [mmol/m³]",
                   titles=("Model zonal mean", "WOA zonal mean", "Model − WOA"))
fig.tight_layout()
""")

md(r"""
### 3c. Regional masks

#### 3c.1 RECCAP2-ocean
5 basins (`open_ocean`), the Fay & McKinley biomes of each basin, and a coastal flag. Each ORCA cell takes the
region of the 1° cell containing its centre; model ocean cells on the mask's land get the nearest region.
""")
code(r"""
masks = pp.reccap2_masks(mask_files["reccap2"], grid)
for k, m in masks.items():
    print(m)
sub = pp.reccap2_subregions(mask_files["reccap2"], grid)          # 29 biomes in one mask: "Atlantic/NA SPSS", ...
fig, ax, _ = sub.plot(title="RECCAP2 biomes on the ORCA grid")
""")
code(r"""
oo = masks["open_ocean"]
print(oo.area(grid).round(-3))                     # km2 per basin
eq = sub.where(clim, "PEQU-E")                     # masked data (NaN elsewhere); names: exact or unique sub-string
both = sub.mask("PEQU-E", "PEQU-W")                # boolean union, usable as region=...
print(both.name, float(pp.volume_mean(clim, grid, region=both, zmax=200)))
""")
code(r"""
# any statistic, every region, in a single pass
regions = ["Pacific/PEQU-E", "Atlantic/NA SPSS", "Indian/Arabian Sea", "Southern/SO ICE"]
q = ["median", "q10", "q90"]
pm = sub.stat(clim, grid, q, regions=regions)
sub_obs = pp.reccap2_subregions(mask_files["reccap2"], woa)                # same biomes on the WOA grid
po = sub_obs.stat(woa, None, q, regions=regions)            # grid=None: regular grid, cos(lat) weights
fig, axes = plt.subplots(1, 4, figsize=(18, 5), sharey=True)
for r, ax in zip(regions, axes):
    pp.plot_profile([pm["median"].sel(region=r), po["median"].sel(region=r)], labels=["model", "WOA"], ax=ax,
                    envelopes=[(pm["q10"].sel(region=r), pm["q90"].sel(region=r)),
                               (po["q10"].sel(region=r), po["q90"].sel(region=r))], depth_max=2000, title=r)
""")
code(r"""
# time series and inventories per basin; any diagnostic per region with .apply
ts_basin = oo.volume_mean(no3, grid, zmax=100)                         # (region, time)
inv_basin = oo.total(pp.to_mol_m3(o2), grid) / 1e15                    # mol -> Pmol; o2: time steps with data
fig, ax = pp.plot_timeseries([ts_basin.sel(region=r) for r in oo.regions], labels=oo.regions,
                             title="0–100 m NO3 per basin")
zs = sub.apply(pp.zonal_stat, clim, grid, regions=["Atlantic/NA SPSS", "Atlantic/NA STSS"], stat="max", dlat=2)
print("O2 inventory (Pmol):", inv_basin.isel(time=0).to_series().map("{:.4g}".format).to_dict(), "\n", zs.dims)
""")

md(r"""
#### 3c.2 MEOW / PPOW
Marine Ecoregions of the World (MEOW: coastal, to 200 m) and Pelagic Provinces of the World (PPOW: open ocean), as
one UNEP-WCMC shapefile in `data/masks/meow_ppow/` (269 features: 232 MEOW, 37 PPOW, attribute `TYPE`), fetched once
by `pp.download_masks()`. `pp.meow_masks(grid, level="ecoregion" | "province" | "realm")` and
`pp.ppow_masks(grid, level="province" | "realm" | "biome")` take each kind from it; `realm=`, `province=` and
`select=` filter the polygons. The polygons may use any longitude convention ([-180, 180] or [0, 360], crossing
the dateline): each cell centre is tested at lon and lon ± 360°. PPOW is shown first, then MEOW.
""")
code(r"""
# PPOW: pelagic provinces (open ocean) and biomes
src = mask_files["meow_ppow"]                     # MEOW + PPOW shapefile
ppow = pp.ppow_masks(grid, level="province", path=src) if src else None
if ppow is None or not ppow.regions:
    print("No PPOW polygon in", src)
else:
    biomes = pp.ppow_masks(grid, level="biome", path=src)
    print(ppow, biomes, sep="\n")
    fig, axes = plt.subplots(1, 2, figsize=(17, 4.5))
    ppow.plot(ax=axes[0], title="PPOW pelagic provinces (open ocean)")
    bs = biomes.stat(clim, grid, ["mean", "std"])
    pp.plot_profile([bs["mean"].sel(region=r) for r in biomes.regions], labels=biomes.regions, ax=axes[1],
                    envelopes=[(bs["mean"].sel(region=r) - bs["std"].sel(region=r),
                                bs["mean"].sel(region=r) + bs["std"].sel(region=r)) for r in biomes.regions],
                    depth_max=1000, title="NO3 per PPOW biome (mean ± std)");
""")
code(r"""
# MEOW: coastal provinces and realms. The UNEP-WCMC MEOW polygons stop at the shelf edge; as in the original
# MEOW definition, ocean cells within 200 nautical miles of the coast take the nearest ecoregion (offshore_km=370,
# the default; offshore_km=0 for the polygons only)
meow = pp.meow_masks(grid, level="province", path=src)
realms = pp.meow_masks(grid, level="realm", path=src)
print(meow, realms, sep="\n")
fig, axes = plt.subplots(1, 2, figsize=(17, 4.5))
meow.plot(ax=axes[0], title="MEOW provinces (coastal)")
rs = realms.stat(clim, grid, ["mean", "std"])
pp.plot_profile([rs["mean"].sel(region=r) for r in realms.regions], labels=realms.regions, ax=axes[1],
                envelopes=[(rs["mean"].sel(region=r) - rs["std"].sel(region=r),
                            rs["mean"].sel(region=r) + rs["std"].sel(region=r)) for r in realms.regions],
                depth_max=1000, title="NO3 per MEOW realm (mean ± std)");
""")
code(r"""
# save / reload (rasterising polygons is done once), custom masks, polygons
prov = ppow if ppow is not None and ppow.regions else meow
prov.to_netcdf(pp.synthetic_dir("provinces_on_orca.nc"))
prov2 = pp.RegionMask.from_netcdf(pp.synthetic_dir("provinces_on_orca.nc"), grid)

# any integer mask on a regular grid (here: |lat| < 20 -> 1, else 2)
bands = xr.where(np.abs(woa.lat) < 20, 1, 2) * xr.ones_like(woa.lon, dtype=int)
custom = bands.transpose("lat", "lon").rename("bands")
tropics = pp.RegionMask.from_regular(custom, grid, names={1: "tropics", 2: "extratropics"}, name="bands")
print(tropics, tropics.mean(clim.isel(depth=0), grid).values)
""")

md(r"""
#### 3c.3 MEOW Arctic realm

`pp.meow_masks(grid, realm="Arctic")` keeps the 19 ecoregions of the MEOW Arctic realm (Spalding et al. 2007),
from the MEOW/PPOW shapefile in `data/masks/meow_ppow/`, here drawn on polar maps (`polar="north"`, section 2e).
MEOW polygons extend about 200 nautical miles offshore: the central Arctic basin belongs to no ecoregion (light blue).
""")
code(r"""
src = mask_files["meow_ppow"]
if src is None:
    print("No MEOW/PPOW shapefile: run pp.download_masks() with network access, or copy it into data/masks/meow_ppow/.")
else:
    arctic = pp.meow_masks(grid, level="ecoregion", realm="Arctic", path=src)
    print(arctic)
    fig, ax, _ = arctic.plot(polar="north", lat_limit=45, figsize=(12, 9),
                             title="MEOW Arctic realm on the ORCA grid (19 ecoregions)")
""")
code(r"""
if src is not None:
    # any statistic per Arctic ecoregion; maps of masked data on the polar projection
    st = arctic.stat(clim, grid, ["mean", "std"], regions=["Barents", "Kara Sea", "Laptev", "Chukchi", "Baffin"])
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    pp.plot_profile([st["mean"].sel(region=r) for r in st.region.values], labels=list(st.region.values),
                    envelopes=[(st["mean"].sel(region=r) - st["std"].sel(region=r),
                                st["mean"].sel(region=r) + st["std"].sel(region=r)) for r in st.region.values],
                    ax=axes[0], depth_max=500, title="NO3 per Arctic ecoregion (mean ± std)")
    pp.plot_map(arctic.where(clim.isel(depth=0)), ax=axes[1], polar="north", lat_limit=55,
                title="Surface NO3 inside the MEOW Arctic realm")
    print(arctic.area(grid).to_series().sort_values(ascending=False).round(-3).head())   # km2
""")

md(r"""
#### 3c.4 WWF Arctic marine ecoregions, central basins included

A second WWF regionalisation covers the **whole** Arctic Ocean: 27 regions, i.e. the shelf ecoregions plus the
deep basins and gateways absent from MEOW ("Arctic Ocean -- Atlantic Basin", "Arctic Ocean -- Pacific Basin",
"Fram Strait", "Norwegian Sea", "Labrador Sea Basin", "Western Bering Sea"...). The GeoJSON is in projected
metres and declares `EPSG::9001` (the metre unit, which pyproj would read as a geocentric frame), so
`wwf_arctic_masks` ignores that tag and uses `pp.WWF_ARCTIC_CRS`: a north-polar Lambert azimuthal equal-area
projection centred on 90°W, identified by fitting the polygons to the real land/sea mask. The point-in-polygon
test is done in that projected plane, so the polygon containing the North Pole and the one crossing the dateline
are handled exactly. Model ocean cells next to land that fall outside every polygon (coarse coastline) join the
nearest region (`fill_coast="coast"`).
""")
code(r"""
if os.path.exists(mask_files["wwf_arctic"]):
    wwf = pp.wwf_arctic_masks(mask_files["wwf_arctic"], grid)
    print(wwf)
    fig, ax, _ = wwf.plot(polar="north", lat_limit=48, figsize=(13, 9.5),
                          title="WWF Arctic marine ecoregions on the ORCA grid (27 regions)")
else:
    wwf = None
    print("Copy WWF_Arctic.geojson to", mask_files["wwf_arctic"], "to run this subsection.")
""")
code(r"""
if wwf is not None:
    # group the two deep basins into one region, then any statistic per region
    wwf_g = wwf.merge({"Central Arctic Ocean": ["Arctic Ocean -- Atlantic Basin", "Arctic Ocean -- Pacific Basin"]})
    regs = ["Central Arctic Ocean", "Fram Strait", "Norwegian Sea", "North and East Barents Sea", "Chukchi Sea"]
    st = wwf_g.stat(clim, grid, ["median", "q10", "q90"], regions=regs)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    pp.plot_profile([st["median"].sel(region=r) for r in regs], labels=regs, ax=axes[0], depth_max=1500,
                    envelopes=[(st["q10"].sel(region=r), st["q90"].sel(region=r)) for r in regs],
                    title="NO3 per WWF Arctic region (median, q10–q90)")
    wwf_g.plot(ax=axes[1], polar="north", lat_limit=55, labels=False, title="Regions after merging the central basins")
    # MEOW (shelves only) vs WWF Arctic (whole basin): ocean area north of 66°N covered by each
    arc_cells = (grid.lat > 66) & grid.mask2d
    a_tot = float(grid.area.where(arc_cells).sum())
    print("share of the ocean north of 66°N covered: WWF Arctic %.0f%%" %
          (100 * float(grid.area.where(arc_cells & wwf.mask()).sum()) / a_tot), end="")
    if src is not None:
        print(", MEOW Arctic realm %.0f%%" % (100 * float(grid.area.where(arc_cells & arctic.mask()).sum()) / a_tot))
""")

md(r"""
### 3d. TEOS-10 Θ–S_A diagrams

Following [TEOS-10](https://www.teos-10.org): **Absolute Salinity S_A** (g/kg), **Conservative Temperature Θ** (°C),
potential density anomaly σ_p, freezing line Θ_f(S_A, p) — all computed with the official GSW toolbox (`gsw`).
`to_teos10` converts from potential / conservative / in-situ temperature and practical / absolute salinity,
reading the kind from the CF `standard_name` (or set `temp_kind=`, `sal_kind=`; check `nn_eos` in your namelist).
""")
code(r"""
ts = pp.to_teos10(T_mean[TEMP], T_mean[SAL])                    # cached time means (section 1d)
ts_obs = pp.to_teos10(pp.open_woa(obs_files["woa_t"], "t"), pp.open_woa(obs_files["woa_s"], "s"))   # WOA: in-situ T, practical S
print(ts.attrs["conversion"]); print(ts_obs.attrs["conversion"])
s0 = pp.sigma(ts.SA, ts.CT, p_ref=0)
tf = pp.freezing_temperature(ts.SA.isel(depth=0), p=0)
print("surface sigma0 range: %.2f-%.2f kg/m3, mean surface freezing point %.2f °C"
      % (float(s0.isel(depth=0).min()), float(s0.isel(depth=0).max()), float(tf.mean())))
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))
pp.plot_ts([ts, ts_obs], labels=["model", "WOA"], ax=axes[0], title=r"$\Theta$–$S_A$: model vs WOA")
pp.plot_ts(ts, color_by=ts.depth.assign_attrs(long_name="Depth", units="m"), cmap="viridis_r", ax=axes[1],
           title="coloured by depth")
pp.plot_ts(ts, weights=grid.volume, kind="hist", p_ref=2000, freezing_pressures=(0, 1000), cmap="magma_r",
           ax=axes[2], title=r"volume-weighted census, $\sigma_2$");
""")
code(r"""
atl, pac = oo.mask("Atlantic"), oo.mask("Pacific")
fig, ax = pp.plot_ts([ts.where(atl), ts.where(pac)], labels=["Atlantic", "Pacific"],
                     weights=[grid.volume, grid.volume], title=r"$\Theta$–$S_A$ per RECCAP2 basin")
""")

md(r"""
### 3e. Taylor diagrams

Weighted standard deviation, correlation and centred RMS difference of one or several models (and variables)
against observations on the same grid. **"Model B" is synthetic**: a perturbed copy of the model, only to show
several models on one diagram; replace it with your other simulations.
""")
code(r"""
def on_obs(da, ref):
    return pp.interp_depth(rg(da), ref.depth.values).where(ref.notnull())

def perturb(da, gain, wiggle):          # fake "Model B" for the demonstration (not a real simulation)
    m = float(da.mean())
    return m + gain * (da - m) + wiggle * float(da.std()) * np.sin(np.deg2rad(4 * da.lat))

woa_o = pp.to_model_units(pp.open_woa(obs_files["woa_o"], "o"), temp=t_an, sal=s_an)   # µmol/kg -> mmol/m3
pp.periods.climatology_note("Taylor diagram vs WOA23", ds, woa_o)
o2 = ptrc_mean["O2"]                                                                    # model units
refs = {"NO3": woa, "O2": woa_o, "Θ": ts_obs.CT, "S_A": ts_obs.SA}
A = {"NO3": model_on_woa, "O2": on_obs(o2, woa_o), "Θ": on_obs(ts.CT, ts_obs.CT), "S_A": on_obs(ts.SA, ts_obs.SA)}
# B is SYNTHETIC: a perturbed copy of model A (variability x1.15 plus a latitudinal wiggle), only to show
# several models on one diagram. Replace it with your second simulation regridded the same way, e.g.
# B = {"NO3": on_obs(ds_B["NO3"].mean("time"), woa), ...}
B = {k: perturb(v, 1.15, 0.15) for k, v in A.items()}
st = pp.taylor_stats(A["NO3"], woa, weights="volume")
st.to_pandas()
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(24, 7))
pp.taylor_diagram({"Model A": A["NO3"], "Model B (synthetic)": B["NO3"]}, woa, weights="volume", ax=axes[0],
                  title="NO3: two models")
pp.taylor_diagram({"Model A": A, "Model B (synthetic)": B}, refs, weights="volume", ax=axes[1],
                  title="Several variables (colours) and models (markers)")
oo_obs = pp.reccap2_masks(mask_files["reccap2"], woa, variables=("open_ocean",))["open_ocean"]
pp.taylor_diagram({r: A["NO3"].where(oo_obs.mask(r)) for r in oo_obs.regions}, woa, weights="volume", ax=axes[2],
                  title="NO3 skill per RECCAP2 basin")
fig.tight_layout()
""")
code(r"""
# statistics per depth level; manual diagram
per_level = pp.taylor_stats(A["NO3"], woa, dims=("lat", "lon"))
dia = pp.TaylorDiagram(std_ref=1.0, title="NO3 per depth layer")
for k, z in enumerate([0, 100, 500, 1000, 3000]):
    s = per_level.sel(depth=z)
    dia.add_sample(s.std_n, s.corr, label=f"{z} m", marker="o", color=plt.get_cmap("viridis")(k / 4))
dia.legend();
""")

md(r"""
### 3f. Multi-model benchmark heat map

`benchmark` compares several models (and variables) with one observational dataset on its grid, in several
**modes**, and `plot_benchmark` summarises the scores as a heat map ("portrait plot", Gleckler et al. 2008):

| mode | what is compared |
|---|---|
| `space` | time-mean fields, over space (area/volume weighted) |
| `time` | domain-mean time series (here the seasonal cycle) |
| `time_local` | statistics over time at every grid point, then averaged over space (local seasonal skill) |
| `spacetime` | all points and months pooled |

Metrics: `corr`, `std_n` (std ratio), `crmse_n` (centred RMS / obs std), `nrmse` and `nbias` (normalised by the
space-time obs std), `rmse`, `bias`, `mae`... Colours: error relative to the multi-model median of each row
(blue = better), or `color="rank"`. Cells show the metric values.

Here the models are the synthetic run ("Model A") and three deliberately degraded copies, for illustration:
B has a seasonal cycle shifted by two months, C a bias plus noise, D only zonal means.
""")
code(r"""
wm = {c: pp.open_woa(obs_files["woa_monthly"][c], c) for c in "tson"}
# a few levels keep the arrays small; only those present in every file (WOA23 monthly: NO3/O2 to 800 m, T/S to 1500 m)
LEV = [z for z in (0, 50, 100, 200, 500, 800, 1000) if all(z in w.depth.values for w in wm.values())]
print("benchmark levels (m):", LEV)
t_m, s_m = wm["t"].sel(depth=LEV), wm["s"].sel(depth=LEV)
obs_m = {v: pp.to_model_units(wm[c].sel(depth=LEV), temp=t_m, sal=s_m)
         for v, c in (("NO3", "n"), ("O2", "o"))}      # WOA µmol/kg -> model units (mmol/m3)
tso = pp.to_teos10(t_m, s_m)
obs_m["Θ"], obs_m["S_A"] = tso.CT, tso.SA
pp.periods.climatology_note("benchmark vs WOA23 monthly", ds, wm["n"])   # model monthly climatology of these years

def model_on_obs(da, ref):            # monthly climatology, regridded horizontally and vertically, obs mask
    return pp.interp_depth(rg(pp.climatology(da)), ref.depth.values).where(ref.notnull())

tsm = pp.to_teos10(T[TEMP], T[SAL])
Am = {"NO3": model_on_obs(ds["NO3"], obs_m["NO3"]),
     "O2":  model_on_obs(ds["O2"], obs_m["O2"]),
     "Θ":   model_on_obs(tsm.CT, obs_m["Θ"]), "S_A": model_on_obs(tsm.SA, obs_m["S_A"])}
Am = {k: v.compute() for k, v in Am.items()}
del wm, tsm, tso, t_m, s_m          # the full monthly atlases and T/S fields are no longer needed (memory)
# Models B, C and D are SYNTHETIC: degraded copies of model A (shifted seasonal cycle, bias + noise, zonal mean),
# only to show how the heat map ranks models. Put your own simulations here instead.
rng = np.random.default_rng(0)
models = {
    "Model A": Am,
    "Model B (synthetic: phase)": {k: v.roll(month=2) * 0.9 + 0.1 * v.mean("month") for k, v in Am.items()},
    "Model C (synthetic: bias+noise)": {k: v + 0.3 * float(v.std()) * (1 + rng.standard_normal(v.shape)) for k, v in Am.items()},
    "Model D (synthetic: zonal)": {k: v.mean("lon").broadcast_like(v).where(v.notnull()) for k, v in Am.items()},
}
score = pp.benchmark(models, obs_m, metrics=("corr", "std_n", "crmse_n", "nrmse", "nbias"),
                     modes=("space", "time", "time_local", "spacetime"), weights="volume")
score
""")
code(r"""
fig, ax = pp.plot_benchmark(score, title="Multi-model benchmark against the monthly climatology")
""")
code(r"""
# table, ranks, and the same analysis per RECCAP2 basin
pp.benchmark_table(score.sel(variable="NO3", mode="space")).round(3)
""")
code(r"""
basins_obs = pp.reccap2_masks(mask_files["reccap2"], obs_m["NO3"], variables=("open_ocean",))["open_ocean"]
sr = pp.benchmark({m: v["NO3"] for m, v in models.items()}, obs_m["NO3"], modes=("space", "time"),
                  metrics=("corr", "nrmse"), regions=basins_obs)
fig, axes = plt.subplots(1, 2, figsize=(20, 9))
pp.plot_benchmark(sr, rows=("region", "mode", "metric"), color="rank", ax=axes[0], title="NO3 per basin: rank")
pp.plot_benchmark(sr, rows=("region", "metric"), ax=axes[1], title="NO3 per basin: relative error")
fig.tight_layout()
""")

md(r"""
## 4. Comparison with atlases and observations

Each subsection compares the model with one observational product (atlas, satellite product, bottle data or
mooring array), downloaded once in section 1b.

### 4a. SOCAT fCO2 and air–sea CO2 fluxes

The readers work on the real files from `download_observations`. Here (`USE_SYNTHETIC`) they read files written in
the same layouts: SOCAT gridded (`tmnth/ylat/xlon`, `fco2_ave_weighted`...) and the GLODAP merged product (one
sample dimension, `G3...` variables with WOCE flags).
""")
code(r"""
SOCAT, GLODAP = obs_files["socat"], obs_files["glodap"]

soc = pp.open_socat(SOCAT)                     # standard lat/lon/time, fco2 = cruise-weighted mean (µatm)
# air-sea flux with the Wanninkhof (2014) bulk formula; here constant wind and atmospheric fCO2 for illustration
sst = pp.open_woa(obs_files["woa_t"], "t").sel(depth=0).interp(lat=soc.lat, lon=soc.lon)
flux = pp.co2_flux(soc.fco2.mean("time"), fco2_air=400.0, sst=sst, sss=35.0, wind=7.0, sign="uptake")
fig, axes = plt.subplots(1, 2, figsize=(17, 4.5))
pp.plot_map(soc.fco2.count("time").where(lambda c: c > 0).rename("count").assign_attrs(long_name="months with data", units="-"), ax=axes[0],
            cmap="viridis", title="SOCAT coverage (number of months)")
pp.plot_map((flux * 12.011 * pp.carbon.SECONDS_PER_YEAR).assign_attrs(units="gC m⁻² yr⁻¹", long_name="CO2 flux"),
            ax=axes[1], cmap="RdBu_r", vmin=-20, vmax=20, title="Air–sea CO2 flux (positive into the ocean)");
""")
md(r"""
**Model vs SOCAT, month by month.** The model surface pCO2 is converted to fugacity (`pp.fco2_from_pco2(pco2, sst)`)
and compared with SOCAT where and **when** SOCAT has data: every SOCAT cell-month becomes a point
(`pp.points_from_grid`), and `matchup` pairs it with the model cell **in the same year and month**. The model and
SOCAT periods and their common months are printed; with no month in common, nothing is compared or plotted.
""")
code(r"""
diad = pp.open_nemo(model_files["diad"], grid=grid)
pco2 = pp.to_chau_units(diad[pp.find_model_carbon(diad, "spco2")], "spco2")      # model surface pCO2 in µatm
fco2_model = pp.fco2_from_pco2(pco2, T[TEMP].isel(depth=0)).assign_attrs(units="µatm")
pts = pp.points_from_grid(soc.fco2, "fco2")                                       # one row per SOCAT cell-month
mu_soc = pp.matchup(fco2_model, grid, "lon", "lat", time="time", obs="fco2", data=pts, label="SOCAT fCO2")
if mu_soc.attrs["n_matched"]:
    fig, axes = plt.subplots(1, 2, figsize=(17, 5))
    pp.plot_matchup(mu_soc, ax=axes[0], color_by="time", units="µatm", title="Model vs SOCAT fCO2 (same month)")
    bias = mu_soc.assign(bias=mu_soc.model - mu_soc.obs).groupby(["lat", "lon"])["bias"].mean().to_xarray()
    pp.plot_map(bias.assign_attrs(units="µatm", long_name="model − SOCAT fCO2"), ax=axes[1], cmap="RdBu_r",
                vmin=-40, vmax=40, title="Mean bias over the matched months")
""")
md(r"""
### 4b. GLODAP bottle data and mapped climatology

GLODAP bottle data are compared **at the sample positions and dates**: `sample_model_at` picks the nearest model
cell, interpolates in depth, and takes the model month **of the same year** as the sample (samples outside the
model period are left out; the periods are printed).
""")
code(r"""
gl = pp.open_glodap(GLODAP, variables=("nitrate", "oxygen", "tco2", "temperature", "salinity"))   # WOCE flag 2 only
if "temperature" in gl and "salinity" in gl:     # density of each bottle (TEOS-10; CTD in-situ temperature)
    ts_gl = dict(temp=gl.temperature.assign_attrs(standard_name="sea_water_temperature"), sal=gl.salinity)
else:                                            # (the synthetic file has no T/S: 1025 kg/m3)
    ts_gl = {}
gl_no3 = pp.to_model_units(gl.nitrate, obs_units="umol/kg", **ts_gl)     # µmol/kg -> mmol/m3
model_no3 = ds["NO3"]                                                     # monthly series, model units
m_at = pp.sample_model_at(model_no3, grid, gl.lon, gl.lat, gl.depth, time=gl.time, label="GLODAP bottles")
ok = np.isfinite(m_at) & np.isfinite(gl_no3)
print(f"{int(ok.sum())} bottles matched (same place, depth, year and month)")
if ok.any():
    print(pp.taylor_stats(m_at.where(ok), gl_no3.where(ok), weights=None, dims=("sample",)).to_pandas().round(3).to_dict())

if ok.any():
    fig, axes = plt.subplots(1, 3, figsize=(21, 5))
    axes[0].hexbin(gl_no3.where(ok), m_at.where(ok), gridsize=60, mincnt=1, bins="log", cmap="viridis")
    axes[0].plot([0, 45], [0, 45], "k--", lw=1.2); axes[0].set_xlabel("GLODAP NO3 [mmol/m³]"); axes[0].set_ylabel("model NO3 [mmol/m³]")
    axes[0].set_title("Model vs GLODAP bottles")
    grd = pp.glodap_to_grid(gl, "nitrate", dlon=2, dlat=2)
    pp.plot_map(grd.sel(depth=1000, method="nearest"), ax=axes[1], title="GLODAP NO3 binned at 1000 m (2°)")
    axes[2].scatter(gl.lat.where(ok), gl.depth.where(ok), c=(m_at - gl_no3).where(ok), s=2, cmap="RdBu_r",
                    vmin=-5, vmax=5)
    axes[2].set_ylim(5000, 0); axes[2].set_xlabel("Latitude"); axes[2].set_ylabel("Depth [m]")
    axes[2].set_title("Model − GLODAP at the samples");
""")
md(r"""
#### GLODAPv2.2016b mapped climatology in model units

The mapped climatology (Lauvset et al. 2016; 1°, 33 depth surfaces) gives TCO2 and pH normalised to 2002,
pre-industrial TCO2 (`PI_TCO2`), anthropogenic carbon (`Cant`), alkalinity, nutrients, oxygen, Ω aragonite and calcite.
`glodap_mapped_in_model_units` converts every concentration from µmol/kg to the model units, mmol/m³ (TAlk to meq/m³), with the in-situ
density of each cell computed from the GLODAP temperature and salinity, keeps pH, Ω, T and S unchanged and adds
`density`. The result is saved in `data/derived` at the first call and read back afterwards.
""")
code(r"""
gmol = pp.glodap_mapped_in_model_units(obs_files["glodap_mapped"])      # computed once, then read from data/derived
gmol2 = pp.glodap_mapped_in_model_units(obs_files["glodap_mapped"])     # read from the cache
print({v: gmol[v].attrs["units"] for v in ("TCO2", "PI_TCO2", "Cant", "TAlk", "NO3", "oxygen", "OmegaA", "density")})
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
pp.plot_zonal_mean(gmol.Cant.mean("lon").assign_attrs(long_name="Cant", units="mmol/m³"), ax=axes[0],
                   cmap="viridis", depth_max=3000, title="Anthropogenic carbon (2002), zonal mean")
pp.plot_zonal_mean((gmol.density / 1025 - 1).mean("lon").assign_attrs(long_name="ρ/1025 − 1", units=""),
                   ax=axes[1], cmap="magma", title="In-situ density relative to 1025 kg/m³");
""")

md(r"""
### 4c. Sea-ice area and extent compared with the NSIDC Sea Ice Index

**Extent** is the area of the cells with at least 15 % ice; **area** is Σ concentration × cell area over the same
cells, as in the Sea Ice Index (10⁶ km², true ORCA cell areas). The observations are the NSIDC Sea Ice Index v4: daily extent
(`N/S_seaice_extent_daily_v4.0.csv`) and monthly extent and area (`N/S_MM_extent_v4.0.csv`).
Points to keep in mind:
* the observed extent counts the Arctic pole hole as ice, but the area excludes it; the hole changes size with the
  sensor, so the observed area series has steps in 1987 and 2008;
* NSIDC monthly values are averages of daily values;
* passive microwave underestimates summer area (melt ponds).

The observed seasonal cycle and anomalies are computed over the model period.
""")
code(r"""
ice = pp.open_nemo(model_files["icemod"], grid=grid)
conc = ice[pp.seaice.find_concentration(ice)]
si_model = pp.sea_ice_area_extent(conc, grid)            # Dataset: area, extent (hemisphere, time)
si_obs = pp.load_nsidc(obs_files["nsidc"])                        # extent, area (monthly), extent_daily
cmp_ext = pp.compare_sea_ice(si_model, si_obs, "extent")   # prints the model / NSIDC periods and common months
cmp_area = pp.compare_sea_ice(si_model, si_obs, "area")
if cmp_ext is not None and cmp_area is not None:            # None: no month in common (warning printed)
    display(xr.concat([cmp_ext, cmp_area], dim="variable").assign_coords(variable=["extent", "area"])
            .to_dataframe().round(2).T)
""")
code(r"""
fig, axes = pp.plot_sea_ice({"model": si_model}, si_obs, variables=("extent", "area"))
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
pp.plot_sea_ice_edge(conc.sel(time="2000-03").squeeze(), grid, "north", ax=ax[0],
                     obs_edge=conc.sel(time="2000-09").squeeze(), title="Arctic, March 2000 (dashed: Sept. 15 % edge)")
pp.plot_sea_ice_edge(conc.sel(time="2000-09").squeeze(), grid, "south", ax=ax[1], title="Antarctic, September 2000")
# per-region values, e.g. with the WWF Arctic regions
if wwf is not None:
    reg = pp.sea_ice_area_extent(conc, grid, regions=wwf.merge({"Central Arctic Ocean": [
        "Arctic Ocean -- Atlantic Basin", "Arctic Ocean -- Pacific Basin"]}))
    print(reg.extent.sel(region=["Central Arctic Ocean", "North and East Barents Sea", "Kara Sea"])
          .groupby("time.month").mean().sel(month=[3, 9]).round(2).to_pandas())
""")

md(r"""
### 4d. Sea-ice concentration maps: NSIDC-0051

NSIDC-0051 v2 (DiGirolamo et al. 2022, doi:10.5067/MPYG15WAA4WX) gives daily and monthly passive-microwave
sea-ice concentration on 25 km polar stereographic grids (EPSG:3411 north, 3412 south), from 26 October 1978 to
31 December 2025 (NSIDC-0803 continues it). It is the map product behind the Sea Ice Index.

* **Download** (no account): the monthly maps of both hemispheres (original NSIDC files, 1978–2025) are in the
  pypisces data repository; `download_observations(**pp.download_settings())` (section 1b) or
  `pp.download_nsidc0051()` fetches them into `data/obs/nsidc0051/<hemisphere>/monthly/` (about 90 MB), once.
  *Optional*, on a machine that reaches NASA: `pp.download_nsidc0051(source="earthdata")` downloads from NASA
  Earthdata (free account, `pip install earthaccess`), also the daily maps (`frequency="daily"`).
* **Reading**: `open_nsidc0051` decodes the one-byte values (0–250 → 0–1) and the flags (pole hole, coast, land),
  and adds true cell areas and lon/lat. `monthly_means=True` averages daily maps while reading.
* **Climatology**: `nsidc0051_climatology` gives, for each month, the mean, std (or any statistic) of the
  concentration, the frequency of ice presence (≥ 15 %) and the number of valid years.
  `examples/nsidc0051_climatology.py` builds and saves them (default 1991–2020).
* **Model comparison**: `model_on_nsidc0051` puts the model concentration on the observation grid.

Here the maps are synthetic, in the NSIDC-0051 format, over the model period.
""")
code(r"""
# pp.download_nsidc0051()   # real data: once, from the pypisces data repository (done by section 1b)
tm = pp.periods.time_values(conc)                                   # read the maps of the model years only
y0, y1 = str(tm.min())[:4], str(tm.max())[:4]
obs_n = pp.open_nsidc0051(os.path.join(obs_files["nsidc0051"], "north", "monthly"), "north", start=y0, end=f"{y1}-12",
                          pole_hole="ice")
conc_c, obs_c_n = pp.periods.align_months(conc, obs_n.siconc, "NSIDC-0051 maps")   # same months on both sides
if conc_c is not None:
    yrs = pd.DatetimeIndex(conc_c.time.values).year
    clim_n = pp.nsidc0051_climatology(obs_n.sel(time=obs_n.time.dt.year.isin(np.unique(yrs))),
                                      period=(int(yrs.min()), int(yrs.max())), stats=("mean", "std"))
    # model climatology of the same months on the NSIDC grid, and the bias
    model_n = pp.model_on_nsidc0051(pp.climatology(conc_c), grid, obs_n)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), subplot_kw={"projection": pp.nsidc0051.nsidc0051_projection("north")})
    for row, m in zip(axes, (3, 9)):
        pp.plot_nsidc0051(clim_n.siconc_mean.sel(month=m), "north", ax=row[0], title=f"NSIDC-0051, month {m}")
        pp.plot_nsidc0051(model_n.sel(month=m), "north", ax=row[1], title=f"model, month {m}")
        pp.plot_nsidc0051(model_n.sel(month=m) - clim_n.siconc_mean.sel(month=m), "north", ax=row[2], cmap="RdBu_r",
                          vmin=-0.6, vmax=0.6, edge=None, title="model − obs")
""")
code(r"""
# extent and area from the maps (Sea Ice Index conventions) next to the model
import pandas as pd
ae_obs = pp.nsidc0051_area_extent(obs_n)
pd.DataFrame({"obs maps": ae_obs.extent.groupby("time.month").mean().values,
              "model": si_model.extent.sel(hemisphere="north", time=slice("1995", "2004"))
                       .groupby("time.month").mean().values},
             index=range(1, 13)).round(2).T
""")

md(r"""
### 4e. Mixed-layer depth compared with observed climatologies

Two atlases (downloaded with `download_observations(mld=True)` into `data/obs/mld`):
**de Boyer Montégut (2023)** (SEANOE, doi:10.17882/91774; σ0 threshold 0.03 kg/m³ from 10 m, Argo + WOD 1970–2021,
1°, monthly) and **Sallée et al. (2021)** (Zenodo, doi:10.5281/zenodo.5776180; climatology 1970–2018, 0.5°, MATLAB
structure `MLClimato`, field `ML_depth`, with `ML_depth_stderror`; and the 1970–2018 trends, structure `MLtrend`, field
`ML_depth_trend`, read with `open_mld_sallee_trend`). The model MLD is `mldr10_3` (same criterion, preferred by `find_model_mld`) or computed from T/S
with `mixed_layer_depth`. `compare_mld` regrids the model monthly climatology onto each atlas grid and gives
area-weighted statistics for all months, the deepest (winter) and shallowest (summer) month and each season.
`examples/mld_evaluation.py` runs the whole evaluation from the command line. Here the atlases are synthetic files in
the real formats.
""")
code(r"""
atl = {"de Boyer Montégut": pp.open_mld_deboyer(obs_files["mld_deboyer"]), "Sallée et al.": pp.open_mld_sallee(obs_files["mld_sallee"])}
mld_name = pp.find_model_mld(T)
on_atl, mld_stats = pp.compare_mld(T[mld_name], grid, atl)
mld_stats.to_dataframe()[["model_mean", "obs_mean", "bias", "rmse", "corr", "corr_log", "ratio_median"]].round(2)
""")
code(r"""
fig, axes = pp.plot_mld_maps(on_atl["de Boyer Montégut"], atl["de Boyer Montégut"], atlas_label="de Boyer Montégut")
fig, axes = pp.plot_mld_maps(on_atl["Sallée et al."], atl["Sallée et al."], atlas_label="Sallée et al.")
""")
code(r"""
# Sallée et al. (2021): 1970-2018 MLD trends (units as in the file); lon/lat taken from the climatology file
if not os.path.exists(obs_files["mld_sallee_trend"]):
    print("Trend file not downloaded: run the download cell of section 1b (pp.download_observations(mld=True)).")
else:
    tr = pp.open_mld_sallee_trend(obs_files["mld_sallee_trend"], climatology=obs_files["mld_sallee"])
    v = float(np.nanpercentile(np.abs(tr.mld_trend), 98))
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
    for ax, m, name in zip(axes, (3, 9), ("March", "September")):
        pp.plot_map(tr.mld_trend.sel(month=m), ax=ax, cmap="RdBu_r", vmin=-v, vmax=v,
                    title=f"MLD trend 1970–2018, {name} (Sallée et al. 2021)")
""")
code(r"""
fig, ax = pp.plot_mld_zonal(on_atl, atl)
fig, axes = pp.plot_mld_seasonal(on_atl, atl)
# MLD from the model T/S with the atlas criterion (sigma0 + 0.03 kg/m3 from 10 m)
mld_ts = pp.mixed_layer_depth(T[TEMP].isel(time=slice(0, 12)), T[SAL].isel(time=slice(0, 12)),
                              threshold=0.03, ref_depth=10, bottom=grid.bathymetry)
print(mld_ts.attrs["long_name"], float(mld_ts.median()))
""")

md(r"""
### 4f. Air–sea CO2 fluxes: Chau et al. (2022) and Takahashi et al. (2009)

Two observation-based products from the pypisces data repository (downloaded with the other files, section 1b):

* **Chau et al. (2022)**, CMEMS-LSCE-FFNN (pre-processed file `dataset_CO2_Chauetal2020.nc`): monthly surface pCO2
  (µatm) and air–sea CO2 flux (mol C m⁻² yr⁻¹) from 1985, neural-network reconstruction of SOCAT;
* **Takahashi et al. (2009)**, LDEO climatology (`CO2flux2018Takahashi2009.txt`): annual mean flux for the reference
  year 2000 on 4° × 5° boxes, gas transfer of Sweeney et al. (2007).

Both are read **positive into the ocean** (the Takahashi file is sea-to-air positive and is flipped; the Chau reader
finds the variables by name, standard name or units, converts them from their units and warns if the flux integrates
to a net global source, the sign of a sea-to-air file). `to_chau_units` puts the model in the same units and sign,
`co2_flux_budget` integrates fluxes (PgC/yr), and `co2_flux_budget_table` compares the model with both products per
region over the same coverage (the model regridded on each product grid and masked where the product has no data).
""")
code(r"""
diad = pp.open_nemo(model_files["diad"], grid=grid)
flux = pp.to_chau_units(diad[pp.find_model_carbon(diad, "fgco2")], "fgco2")   # mol/m2/s -> mol C m-2 yr-1, into ocean
pco2 = pp.to_chau_units(diad[pp.find_model_carbon(diad, "spco2")], "spco2")
products = {}
if HAVE_CHAU:
    obs_c = pp.open_chau2022(obs_files["chau2022"], coarsen=2 if USE_SYNTHETIC else "auto")   # ~1° (2° here)
    products["Chau et al. (2022)"] = obs_c.fgco2
if HAVE_TAKAHASHI:
    obs_t = pp.open_takahashi2009(obs_files["takahashi2009"])
    print("Takahashi et al. (2009) global flux (file):", round(obs_t.attrs["global_flux_PgC_yr"], 2), "PgC/yr")
    products["Takahashi et al. (2009)"] = obs_t.fgco2
if products:
    tab = pp.co2_flux_budget_table(flux, grid, products)                 # global and latitude bands, PgC/yr
    display(tab.round(2))
    tab_b = pp.co2_flux_budget_table(flux, grid, products, verbose=False,
                                     regions=lambda t: pp.reccap2_masks(target=t)["open_ocean"])   # RECCAP2 basins
    fig, axes = plt.subplots(1, 2, figsize=(18, 4.6))
    pp.plot_co2_flux_budget_bars(tab, ax=axes[0])
    pp.plot_co2_flux_budget_bars(tab_b, ax=axes[1], title="per RECCAP2 basin")
    fig.tight_layout()
else:
    print("skipped: no CO2 flux product (pp.download_observations(), section 1b)")
""")
code(r"""
# Takahashi et al. (2009): annual mean flux, model (mean of all its months) on the 4° x 5° boxes
if HAVE_TAKAHASHI:
    fmean = flux.mean("time").assign_attrs(units="mol m-2 yr-1")
    fig, axes, st = pp.map_comparison(fmean, obs_t.fgco2, grid, name="Air-sea CO2 flux (+ into the ocean)",
                                      units="mol m-2 yr-1", cmap="RdBu_r", obs_label="Takahashi et al. (2009)")
    fig, ax, z = pp.plot_zonal_comparison(pp.on_obs_grid(fmean, grid, obs_t.fgco2), obs_t.fgco2,
                                          name="Air-sea CO2 flux", units="mol m-2 yr-1",
                                          obs_label="Takahashi et al. (2009)")
""")
code(r"""
# Chau et al. (2022): monthly fluxes and pCO2 over the common months
if HAVE_CHAU and "time" in obs_c.dims:
    bm, bo = pp.co2_flux_budget(flux, grid), pp.co2_flux_budget(obs_c.fgco2)
    fig, axes = pp.plot_co2_flux_budget(bm, bo)          # prints both periods; nothing plotted without overlap
    on_c, st_c = pp.compare_surface_carbon(pco2, grid, obs_c.spco2) if "spco2" in obs_c else (None, None)
    if st_c is not None:
        print(st_c.to_dataframe().round(3))
        o_common = obs_c.spco2.sel(time=on_c.time)                         # the product over the same months
        fig, axes, st = pp.map_comparison(on_c.mean("time"), o_common.mean("time"), name="Surface pCO2",
                                          units="µatm", cmap="RdYlBu_r", obs_label="Chau et al. (2022)")
elif HAVE_CHAU:                                          # a time-mean file: maps only
    fig, axes, st = pp.map_comparison(flux.mean("time").assign_attrs(units="mol m-2 yr-1"), obs_c.fgco2, grid,
                                      name="Air-sea CO2 flux", cmap="RdBu_r", obs_label="Chau et al. (2022)")
""")

md(r"""
### 4g. Match-ups with scattered observations

`matchup` pairs every observation (lon, lat, depth, time) with the model: nearest wet model cell (k-d tree, built once
per grid), linear interpolation between the model levels around the observation depth, and the model time step of the
**same year and month** (`time_match="month"`, the default; with a climatology, the same calendar month). It prints
the model and observation periods and their common months, rejects points too far from the ocean, below the model
sea floor or outside the model period, and gives the reason. With no month in common it warns and matches nothing. It reads each model time step once (only the needed columns for lazy data):
about 1.5 s for a million observations on ORCA2. `matchup_stats` gives N, Pearson r and p-value, Spearman ρ and p-value,
bias, RMSE, the std ratio and OLS / reduced-major-axis regressions, in linear or log10 space; `plot_matchup` draws them.
`examples/matchup_analysis.py` does the same from a CSV/Parquet/netCDF table of observations.
""")
code(r"""
bottles = pd.DataFrame({"lon": gl.lon.values, "lat": gl.lat.values, "depth": gl.depth.values,
                        "time": gl.time.values, "no3": gl_no3.values}).dropna()      # GLODAP NO3 in mmol/m3
# model_no3: the monthly model series (section 4b); each bottle is paired with the model month of the same year
mu = pp.matchup(model_no3, grid, "lon", "lat", "depth", "time", obs="no3", data=bottles, label="GLODAP NO3")
print(mu.attrs["n_matched"], "of", mu.attrs["n_input"], "matched; rejected:",
      mu.loc[mu.reason != "", "reason"].value_counts().to_dict())
mu.loc[mu.reason == "", ["lon", "lat", "depth", "time", "obs", "model", "dist_km", "model_time"]].head()
""")
code(r"""
if mu.attrs["n_matched"] == 0:
    print("No match-up (no common month): nothing plotted.")
else:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    pp.plot_matchup(mu, ax=axes[0], color_by="depth", title="NO3 match-ups (linear)",
                    label_obs="GLODAP NO3", label_model="model NO3")
    pp.plot_matchup(mu, log=True, ax=axes[1], color_by="depth", title="log10-log10")
    display(pd.DataFrame({"linear": pp.matchup_stats(mu), "log10": pp.matchup_stats(mu, log=True)}).round(4))
""")
code(r"""
# one match-up per model cell, level and month (densely sampled cells no longer dominate the statistics)
mu_cell = pp.matchup(model_no3, grid, "lon", "lat", "depth", "time", obs="no3", data=bottles, aggregate="cell",
                     verbose=False)
print(len(mu), "->", len(mu_cell), "match-ups;", pp.matchup_stats(mu_cell)["pearson_r"])
""")

md(r"""
### 4h. Currents on the C-grid (U/V points) compared with altimetry

NEMO writes `u` at U points along the grid **i** axis and `v` at V points along the grid **j** axis. On the ORCA
grid these axes are rotated with respect to east/north (strongly so in the tripolar cap). `open_nemo` detects
grid_U / grid_V files (from `depthu`/`depthv`, the file name or `nav_lon`) and attaches the U/V positions and masks.
`geo_currents` averages the wet faces onto T points and rotates the vectors to east/north using the local
grid directions. Altimetry gives **geostrophic** currents (CMEMS/DUACS `ugos`/`vgos`), so the like-for-like model
quantity is `geostrophic_from_ssh` (from the model SSH on the native grid, masked within 5° of the equator);
the model total surface current also contains Ekman flow. The altimetry is an optional Copernicus Marine file (end
of section 1b): without it, the cells that compare with it are skipped. On the synthetic case the model has a different
(and, at 2°, much weaker) eddy field than the "observations", as a real coarse model would.
""")
code(r"""
U = pp.open_nemo(model_files["gridU"], grid=grid)
V = pp.open_nemo(model_files["gridV"], grid=grid)
eta = pp.open_nemo(model_files["ssh"], grid=grid)
uvar = next(v for v in ("vozocrtx", "uo", "uoce") if v in U)
vvar = next(v for v in ("vomecrty", "vo", "voce") if v in V)
svar = next(v for v in ("sossheig", "zos", "ssh") if v in eta)
print(U[uvar].attrs["grid_point"], V[vvar].attrs["grid_point"], "| U lon = glamu:", bool(np.allclose(U.lon, grid.ds.lon_u)))

cur = pp.geo_currents(U[uvar].isel(depth=0), V[vvar].isel(depth=0), grid)   # total surface current, east/north at T
geo = pp.geostrophic_from_ssh(eta[svar], grid)                               # model geostrophic current
alt = pp.open_altimetry(obs_files["altimetry"], monthly=True)                             # u, v, speed, direction, adt, sla...
alt
""")
code(r"""
fig, axes = plt.subplots(2, 2, figsize=(18, 10.5))
pp.plot_currents(cur.mean("time"), ax=axes[0, 0], key=0.1, title="Model total surface current (native ORCA grid)")
pp.plot_currents(alt.mean("time"), ax=axes[0, 1], key=0.1, title="Altimetry geostrophic current (time mean)")
pp.plot_currents(geo.mean("time"), ax=axes[1, 0], polar="north", lat_limit=60, n_arrows=35, vmax=0.04, key=0.02,
                 title="Model geostrophic current, Arctic (Beaufort Gyre)")
pp.plot_currents(alt.mean("time"), ax=axes[1, 1], background="adt", cmap="RdBu_r", vmin=-1.5, vmax=1.5,
                 title="Altimetry ADT and geostrophic current");
""")
code(r"""
# regrid the east/north components (rotation first!) onto the altimetry grid, then compare
rg_alt = pp.RegularRegridder(grid, lon=alt.lon.values, lat=alt.lat.values)
geo_o, alt_g = pp.periods.align_months(pp.regrid_vectors(geo, grid, alt, regridder=rg_alt), alt, "altimetry (geostrophic)")
cur_o, alt_c = pp.periods.align_months(pp.regrid_vectors(cur, grid, alt, regridder=rg_alt), alt, "altimetry (total)",
                                       verbose=False)
if geo_o is not None:                                # same months on both sides (None: no common month)
    vs = xr.concat([pp.vector_stats(geo_o, alt_g), pp.vector_stats(cur_o, alt_c),
                    pp.vector_stats(geo_o.mean("time"), alt_g.mean("time"))], dim="case").assign_coords(
        case=["geostrophic, monthly", "total surface, monthly", "geostrophic, time mean"])
    display(vs.to_dataframe().round(3))
""")
md(r"""
`vcorr` is the magnitude of the complex vector correlation (Kundu 1976, rotation-invariant) and `veering` its
phase (mean rotation from observed to model vectors, degrees); `rmsvd` is the RMS vector difference. Kinetic energy
and component-wise skill:
""")
code(r"""
if geo_o is not None:                                # model and altimetry over the same months
    ke_m, ke_o = pp.kinetic_energy(geo_o), pp.kinetic_energy(alt_g)
    fig, axes = plt.subplots(1, 3, figsize=(22, 4.5))
    lev = dict(vmin=0, vmax=float((ke_o.EKE * 1e4).quantile(0.98)), cmap="magma")
    pp.plot_map((ke_m.EKE * 1e4).assign_attrs(units="cm² s⁻²", long_name="EKE"), ax=axes[0], title="Model EKE", **lev)
    pp.plot_map((ke_o.EKE * 1e4).assign_attrs(units="cm² s⁻²", long_name="EKE"), ax=axes[1], title="Altimetry EKE", **lev)
    zke = xr.concat([pp.zonal_stat(k.EKE * 1e4, None, "mean", dlat=2) for k in (ke_m, ke_o)], dim="src")
    axes[2].plot(zke.lat, zke.isel(src=0), label="model"); axes[2].plot(zke.lat, zke.isel(src=1), label="altimetry")
    axes[2].set_xlabel("Latitude"); axes[2].set_ylabel("EKE [cm² s⁻²]"); axes[2].legend(); axes[2].set_title("Zonal-mean EKE")
    fig.tight_layout()
""")
code(r"""
# currents in the Taylor diagram and the multi-model benchmark (components, speed, EKE)
if geo_o is not None:                                # model and altimetry over the same months
    fig, ax = plt.subplots(1, 2, figsize=(20, 7))
    pp.taylor_diagram({"geostrophic": {"u": geo_o.u, "v": geo_o.v, "speed": geo_o.speed},
                       "total surface": {"u": cur_o.u, "v": cur_o.v, "speed": cur_o.speed}},
                      {"u": alt_g.u, "v": alt_g.v, "speed": alt_g.speed}, ax=ax[0], title="Surface currents vs altimetry")
    cs = pp.benchmark({"geostrophic": {"u": geo_o.u, "v": geo_o.v, "speed": geo_o.speed},
                       "total surface": {"u": cur_o.u, "v": cur_o.v, "speed": cur_o.speed}},
                      {"u": alt_g.u, "v": alt_g.v, "speed": alt_g.speed}, modes=("space", "time_local", "spacetime"),
                      metrics=("corr", "std_n", "nrmse"))
    pp.plot_benchmark(cs, ax=ax[1], title="Currents benchmark");
""")

md(r"""
### 4i. Temperature and salinity vs PHC3.0 (Arctic)

PHC3.0 (Steele et al. 2001, updated) merges WOA with Arctic Ocean data: 1° × 1°, 33 WOA levels, an annual mean and
two seasons (winter = March–May, summer = July–September), in `phc3.0_annual.nc` and `phc3.0_seasonal.nc`
(downloaded with `download_observations(phc=True)`). `open_phc` finds temperature and salinity in the files, masks
the fill values, puts the seasons on a `season` axis and prints what it used (PHC temperature is potential
temperature, like the NEMO EOS-80 output). The model climatology is regridded onto the PHC grid as for WOA.
""")
code(r"""
phc = pp.open_phc("annual", obs_files["phc_annual"])
phs = pp.open_phc("seasonal", obs_files["phc_seasonal"])
pp.periods.climatology_note("T/S vs PHC3.0", T, phc)
rg_phc = pp.RegularRegridder(grid, lon=phc.lon, lat=phc.lat)
on_phc = lambda da, ref: pp.interp_depth(rg_phc(da), ref.depth.values).where(ref.notnull())
t_phc, s_phc = on_phc(T_mean[TEMP], phc.temp), on_phc(T_mean[SAL], phc.salt)
arctic_phc = phc.lat >= 65
pd.concat({"T global": pp.compare(t_phc, phc.temp).to_dataframe(),
           "T Arctic (>65°N)": pp.compare(t_phc, phc.temp, region=arctic_phc).to_dataframe(),
           "S Arctic (>65°N)": pp.compare(s_phc, phc.salt, region=arctic_phc).to_dataframe()},
          axis=1).loc[[0, 100, 300, 500, 1000]].round(3)
""")
code(r"""
# Arctic: surface salinity and the Atlantic Water layer (~300 m) temperature, model vs PHC3.0
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
for row, (v, mod, ref, z, unit, cmap, b) in zip(axes, [("SSS", s_phc, phc.salt, 0, "", "viridis", 2.0),
                                                        ("T at 300 m", t_phc, phc.temp, 300, "°C", "RdYlBu_r", 1.5)]):
    m, o = mod.sel(depth=z), ref.sel(depth=z)
    both = np.concatenate([np.ravel(m.where(m.lat >= 65).values), np.ravel(o.where(o.lat >= 65).values)])
    lims = dict(vmin=float(np.nanpercentile(both, 2)), vmax=float(np.nanpercentile(both, 98)))   # same range for both
    pp.plot_map(m.assign_attrs(units=unit), ax=row[0], polar="north", lat_limit=65, cmap=cmap, title=f"Model {v}", **lims)
    pp.plot_map(o.assign_attrs(units=unit), ax=row[1], polar="north", lat_limit=65, cmap=cmap, title=f"PHC3.0 {v}", **lims)
    pp.plot_map((m - o).assign_attrs(units=unit), ax=row[2], polar="north", lat_limit=65, cmap="RdBu_r",
                vmin=-b, vmax=b, title=f"Model − PHC3.0, {v}")
""")
code(r"""
# seasons: the model mean of the same months (winter MAM, summer JAS) against each PHC season, Arctic SSS
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
for ax, (season, months) in zip(axes, pp.phc.PHC_SEASON_MONTHS.items()):
    sm = T[SAL].isel(depth=0).sel(time=T.time.dt.month.isin(months)).mean("time")
    bias = rg_phc(sm) - phs.salt.sel(season=season, depth=0)
    pp.plot_map(bias.assign_attrs(units=""), ax=ax, polar="north", lat_limit=60, cmap="RdBu_r", vmin=-3, vmax=3,
                title=f"SSS model − PHC3.0, {season}")
""")

md(r"""
### 4j. Dissolved iron vs the Huang et al. (2022) climatology

Huang, Tagliabue & Cassar (2022) mapped dissolved iron with a random forest trained on ~32,000 published dFe
measurements: monthly, surface to sea floor (31 depths), nmol/L (`Monthly_dFe_V2.nc`, Zenodo record 6994318,
version 2). `open_dfe` returns the 12 months (`annual=True` for the annual mean stored as the 13th month). The model
iron (`Fer`, in the units of the file) is converted to nmol/L with `pp.convert_units` (both per volume: no density
needed) and regridded onto the atlas grid.
""")
code(r"""
dfe = pp.open_dfe(obs_files["dfe"])                                   # nmol/L, (month, depth, lat, lon)
fe = pp.convert_units(ptrc_clim["Fer"], "nmol/L")                   # model monthly climatology in nmol/L
pp.periods.climatology_note("Fe vs Huang et al. (2022)", ds, dfe)
rg_fe = pp.RegularRegridder(grid, lon=dfe.lon, lat=dfe.lat)
fe_on = pp.interp_depth(rg_fe(fe), dfe.depth.values).where(dfe.notnull())
fe_ann, dfe_ann = fe_on.mean("month"), dfe.mean("month")
pp.compare(fe_ann, dfe_ann).sel(depth=[0, 100, 500, 1000, 2000]).to_dataframe().round(3)
""")
code(r"""
fig, axes = plt.subplots(2, 3, figsize=(20, 9))
pp.plot_comparison(fe_ann.sel(depth=0).assign_attrs(units="nmol/L"), dfe_ann.sel(depth=0), axes=axes[0], cmap="viridis",
                   vmin=0, vmax=1.2, bias_max=0.6, cbar_label="dFe [nmol/L]",
                   titles=("Model surface Fe (annual)", "Huang et al. (2022)", "Model − atlas"))
pp.plot_comparison(fe_ann.mean("lon"), dfe_ann.mean("lon"), axes=axes[1], cmap="viridis", vmin=0, vmax=1.0,
                   bias_max=0.4, cbar_label="dFe [nmol/L]",
                   titles=("Model zonal mean", "Atlas zonal mean", "Model − atlas"))
fig.tight_layout()
""")
code(r"""
# seasonal cycle of surface dFe in a few regions (area means), model vs atlas
boxes = {"Southern Ocean (60-45°S)": (-180, 180, -60, -45), "Equatorial Pacific": (-180, -80, -5, 5),
         "Tropical North Atlantic": (-60, -15, 5, 25)}
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
w = np.cos(np.deg2rad(dfe.lat))
for ax, (name, (x0, x1, y0, y1)) in zip(axes, boxes.items()):
    sel = dict(lon=slice(x0, x1), lat=slice(y0, y1))
    for da, lab, c in ((fe_on, "model", "k"), (dfe, "atlas", "tab:orange")):
        sub = da.sel(depth=0).sel(**sel)
        ax.plot(sub.month, sub.weighted(w.sel(lat=sub.lat).fillna(0)).mean(("lat", "lon")), "-o", color=c, ms=3, label=lab)
    ax.set_title(name); ax.set_xticks(range(1, 13)); ax.set_ylabel("dFe [nmol/L]"); ax.legend()
fig.tight_layout()
""")

md(r"""
### 4k. Satellite net primary production and chlorophyll

These atlases were pre-processed once and are downloaded from the **pypisces data repository**
(`pp.datarepo`, a public folder of the French government drive), not from the original providers:

| atlas | content | period | grid | units |
|---|---|---|---|---|
| CbPM (`CBPM_CLIM.mat`) | Carbon-based Production Model, Oregon State Ocean Productivity, MODIS | monthly climatology 2002–2024 | 1° | mg C m⁻² d⁻¹ |
| VGPM (`VGPM_CLIM.mat`) | Vertically Generalized Production Model, idem | monthly climatology 2002–2024 | 1° | mg C m⁻² d⁻¹ |
| Johnson et al. (2013) | SeaWiFS chlorophyll a, Southern Ocean algorithm, south of 30°S | mean of 157 months 1997–2010 | 1° and 1/12° | mg m⁻³ |
| OC-CCI Arctic (CMEMS) | chlorophyll a | May–September mean, 2000–2019 | 0.25° | mg m⁻³ |
| Lewis et al. (2020) | Arctic NPP with regional chlorophyll algorithms | mean 2003–2018 | 0.25°, north of 50°N | mg C m⁻² d⁻¹ |
| CMEMS OC-CCI | global NPP product, Arctic part | mean 2003–2018 | 0.25°, north of 50°N | mg C m⁻² d⁻¹ |

CbPM and VGPM bracket the satellite estimates: VGPM derives NPP from chlorophyll and a temperature-dependent
photosynthetic efficiency, CbPM from phytoplankton carbon (backscatter) and its growth rate (Chl:C), and gives lower
NPP in the subtropical gyres and higher NPP at high latitudes. Satellites see nothing under the sea ice and during the
polar night: the model is compared only where and when the products have data. The Johnson et al. (2013) algorithm
corrects the underestimation of high chlorophyll by the global algorithms in the Southern Ocean.

The model NPP is the vertically integrated production `INTPP` (or `TPP` / `PPPHYN + PPPHYD` integrated with the grid
cell thickness), converted to mg C m⁻² d⁻¹ by `pp.model_npp`; the model chlorophyll is `CHL` (or `NCHL + DCHL`) at the
surface. The Arctic NPP files are bare arrays: the reader builds their 0.25° grid
(longitudes −179.25…179.75, latitudes −90…90).
""")
code(r"""
diad = pp.open_nemo(model_files["diad"], grid=grid)
npp_mod = pp.model_npp(diad, grid)                                    # mg C m-2 d-1, (time, y, x)
sat = {"CbPM": pp.open_npp_satellite("cbpm", obs_files["npp_cbpm"]),
       "VGPM": pp.open_npp_satellite("vgpm", obs_files["npp_vgpm"])}
pp.periods.climatology_note("NPP vs CbPM / VGPM", diad, sat["CbPM"])
rg_npp = pp.RegularRegridder(grid, lon=sat["CbPM"].lon, lat=sat["CbPM"].lat)
npp_on = rg_npp(pp.climatology(npp_mod))                              # monthly climatology on the 1° grid
# annual means over the months with satellite data (polar night and sea ice excluded on both sides)
ann = {k: (npp_on.where(v.notnull()).mean("month"), v.mean("month")) for k, v in sat.items()}
totals = {"model (all cells, all months)": float(pp.npp_total(npp_mod.mean("time"), area=grid.area))}
for k, (m, o) in ann.items():
    totals[f"model where {k} has data"] = float(pp.npp_total(m))
    totals[k] = float(pp.npp_total(o))
pd.Series(totals, name="NPP [Pg C / yr]").round(1).to_frame()
""")
code(r"""
fig, axes = plt.subplots(2, 3, figsize=(20, 9))
for row, (k, (m, o)) in zip(axes, ann.items()):
    pp.plot_comparison(m, o, axes=row, cmap="viridis", vmin=0, vmax=1200, bias_max=600, cbar_label="NPP [mg C m-2 d-1]",
                       titles=(f"Model NPP (months with {k} data)", f"{k}", f"Model − {k}"))
fig.tight_layout()
""")
code(r"""
# zonal means and seasonal cycle of the NPP (hemispheric means over the cells with data)
fig, axes = plt.subplots(1, 3, figsize=(19, 4.5))
for k, (m, o) in ann.items():
    axes[0].plot(o.lat, o.mean("lon"), label=k)
axes[0].plot(m.lat, ann["CbPM"][0].mean("lon"), "k", lw=2.6, label="model")
axes[0].set_xlabel("latitude"); axes[0].set_ylabel("NPP [mg C m-2 d-1]"); axes[0].set_title("Zonal mean, annual"); axes[0].legend()
for ax, (hemi, sl) in zip(axes[1:], (("north of 30°N", slice(30, 90)), ("south of 30°S", slice(-90, -30)))):
    w = np.cos(np.deg2rad(npp_on.lat.sel(lat=sl)))
    for k, o in sat.items():
        ax.plot(o.month, o.sel(lat=sl).weighted(w).mean(("lat", "lon")), "-o", ms=3, label=k)
    mm = npp_on.sel(lat=sl).where(sat["CbPM"].sel(lat=sl).notnull())
    ax.plot(mm.month, mm.weighted(w).mean(("lat", "lon")), "k-o", ms=3, lw=2.6, label="model")
    ax.set_title(f"Seasonal cycle, {hemi}"); ax.set_xticks(range(1, 13)); ax.legend()
fig.tight_layout()
""")
code(r"""
# Southern Ocean chlorophyll vs Johnson et al. (2013) (1°; resolution="high" for the 1/12° field)
chl_mod = pp.model_surface_chl(ds)                                    # mg m-3, (time, y, x)
jo = pp.open_chl_johnson2013(obs_files["chl_johnson2013"])
pp.periods.climatology_note("Chl vs Johnson et al. (2013)", ds, jo)
chl_so = pp.RegularRegridder(grid, lon=jo.lon, lat=jo.lat)(chl_mod.mean("time")).where(jo.notnull())
print(pd.Series(pp.matchup_stats(chl_so.values.ravel(), jo.values.ravel(), log=True)).loc[
    ["n", "pearson_r", "ratio_geomean", "within_factor_2"]].round(3).to_dict())
fig, axes = plt.subplots(1, 3, figsize=(19, 6))
lim = dict(vmin=-1.3, vmax=0.5)
pp.plot_map(np.log10(chl_so).assign_attrs(units="log10 mg m-3"), ax=axes[0], polar="south", lat_limit=-30,
            cmap="viridis", title="Model surface Chl (mean)", **lim, cbar_label="log10 Chl [mg m-3]")
pp.plot_map(np.log10(jo).assign_attrs(units="log10 mg m-3"), ax=axes[1], polar="south", lat_limit=-30, cmap="viridis",
            title="Johnson et al. (2013)", **lim, cbar_label="log10 Chl [mg m-3]")
pp.plot_map(np.log10(chl_so / jo).assign_attrs(units="log10 ratio"), ax=axes[2], polar="south", lat_limit=-30,
            cmap="RdBu_r", vmin=-1, vmax=1, title="log10(model / satellite)", cbar_label="log10 ratio")
fig.tight_layout()
""")
code(r"""
# Arctic: chlorophyll May-September (OC-CCI) and annual NPP (Lewis et al. 2020, CMEMS)
occ = pp.open_chl_occci_arctic(obs_files["chl_occci_arctic"])
summer = chl_mod.where(chl_mod.time.dt.month.isin([5, 6, 7, 8, 9]), drop=True).mean("time")
pp.periods.climatology_note("Arctic Chl vs OC-CCI (May-Sept)", ds, occ)
chl_arc = pp.RegularRegridder(grid, lon=occ.lon, lat=occ.lat)(summer).where(occ.notnull())
arc = {"Lewis et al. (2020)": pp.open_npp_arctic("lewis", obs_files["npp_arctic_lewis"]),
       "CMEMS OC-CCI": pp.open_npp_arctic("cmems", obs_files["npp_arctic_cmems"])}
first = next(iter(arc.values()))
pp.periods.climatology_note("Arctic NPP", diad, first)
npp_arc = pp.RegularRegridder(grid, lon=first.lon, lat=first.lat)(npp_mod.mean("time"))
fig, axes = plt.subplots(2, 3, figsize=(19, 12))
pp.plot_map(np.log10(chl_arc).assign_attrs(units="log10 mg m-3"), ax=axes[0, 0], polar="north", lat_limit=60,
            vmin=-1, vmax=0.7, title="Model surface Chl, May–Sept", cbar_label="log10 Chl [mg m-3]")
pp.plot_map(np.log10(occ).assign_attrs(units="log10 mg m-3"), ax=axes[0, 1], polar="north", lat_limit=60, vmin=-1,
            vmax=0.7, title="OC-CCI, May–Sept 2000–2019", cbar_label="log10 Chl [mg m-3]")
pp.plot_map(np.log10(chl_arc / occ).assign_attrs(units="log10 ratio"), ax=axes[0, 2], polar="north", lat_limit=60,
            cmap="RdBu_r", vmin=-1, vmax=1, title="log10(model / OC-CCI)", cbar_label="log10 ratio")
pp.plot_map(npp_arc.where(first.notnull()).assign_attrs(units="mg C m-2 d-1"), ax=axes[1, 0], polar="north",
            lat_limit=60, vmin=0, vmax=400, title="Model NPP, annual mean", cbar_label="NPP [mg C m-2 d-1]")
for ax, (k, o) in zip(axes[1, 1:], arc.items()):
    pp.plot_map(o, ax=ax, polar="north", lat_limit=60, vmin=0, vmax=400, title=f"{k}, 2003–2018", cbar_label="NPP [mg C m-2 d-1]")
fig.tight_layout()
arctic = lambda da: da.sel(lat=slice(66.5, 90))                       # noqa: E731  (Arctic circle)
pd.Series({"model": float(pp.npp_total(arctic(npp_arc).where(arctic(first).notnull()), per="year_tg")),
           **{k: float(pp.npp_total(arctic(o), per="year_tg")) for k, o in arc.items()}},
          name="NPP north of 66.5°N [Tg C / yr]").round(0).to_frame()
""")

md(r"""
### 4l. Plankton biomass vs MAREDAT

MAREDAT (Buitenhuis et al. 2013, ESSD) compiles carbon biomass and abundance measurements of plankton functional
types, gridded on 1° × 1°, 33 depths and 12 climatological months; most cells are empty, so the comparison is a
**match-up** of each non-empty cell with the model monthly climatology (same calendar month, nearest wet cell, model
levels interpolated to the observation depth). The files come from the pypisces data repository (one file per group,
0.8–2 GB): by default the three groups with a PISCES counterpart are downloaded (`maredat=` in `datasets.yaml`).

| MAREDAT group | PISCES | relation |
|---|---|---|
| Diatoms | `PHY2` | equivalent |
| Microzooplankton | `ZOO` | equivalent |
| Mesozooplankton | `ZOO2` | equivalent |
| Coccolithophores, *Phaeocystis* | `PHY` | part of the nanophytoplankton (`PHY` is an upper bound) |
| Foraminifers, Macrozooplankton | — | no counterpart (observations only) |

Biomass is converted from µg C L⁻¹ to mmol C m⁻³ (÷ 12.011) with `pp.maredat_to_model_units`. The measurements span
several decades: the model climatology is compared by calendar month only.
""")
code(r"""
groups = pp.available_maredat(obs_files["maredat"])
print("MAREDAT files present:", groups)
pp.maredat_inventory(groups, obs_files["maredat"], depth_max=200) if groups else None
""")
code(r"""
pairs = {}
for g in groups:
    tracer = pp.maredat.MAREDAT_GROUPS[g]["pisces"]
    if tracer is None or tracer not in ds:
        continue
    obs_g = pp.maredat_to_model_units(pp.open_maredat(g, obs_files["maredat"], depth_max=200))   # mmol C m-3
    model_clim = pp.climatology(pp.convert_units(ds[tracer], "mmol/m3"))                         # (month, depth, y, x)
    pairs[g] = pp.matchup(model_clim, grid, "lon", "lat", "depth", "time", obs="obs",
                          data=pp.maredat_points(obs_g), label=f"MAREDAT {g} vs {tracer}, climatological months")
if pairs:
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.5 * len(pairs), 6), squeeze=False)
    for ax, (g, mu) in zip(axes[0], pairs.items()):
        tr = pp.maredat.MAREDAT_GROUPS[g]["pisces"]
        pp.plot_matchup(mu, log=True, ax=ax, color_by="depth", units="mmol C m-3", title=f"{g} vs {tr} (0–200 m)",
                        label_obs=f"MAREDAT {g}", label_model=f"model {tr}")
    fig.tight_layout()
    display(pd.DataFrame({g: pp.matchup_stats(mu, log=True) for g, mu in pairs.items()}).T[
        ["n", "pearson_r", "spearman_rho", "ratio_geomean", "within_factor_2"]].round(3))
""")
md(r"""
**Biomass by depth layer.** `pp.maredat_layer_stats(ds, grid, group)` matches the model monthly climatology with
every MAREDAT cell of the group (same calendar month, nearest wet cell, model interpolated to the sample depth), so
model and observations are averaged over the same places, months and depths; the pairs are then grouped into layers
(default 0–5, 5–25, 25–100 m and 100 m–bottom; `layers=` to change them). `pp.plot_maredat_layers` draws the bars:
medians with the 25th–75th percentiles (`stat="mean"` for means, `log=True` for a log axis), and the number of pairs.
For coccolithophores and *Phaeocystis*, the PISCES counterpart `PHY` holds all nanophytoplankton: the model bar is an
upper bound.
""")
code(r"""
SPECIES = ["Diatoms", "Coccolithophores"]          # any MAREDAT group with a PISCES counterpart and a file present
species = [g for g in SPECIES if g in groups and pp.maredat.MAREDAT_GROUPS[g]["pisces"] in ds]
if species:
    fig, axes = plt.subplots(1, len(species), figsize=(6.8 * len(species), 4.8), squeeze=False)
    layer_tables = {}
    for ax, g in zip(axes[0], species):
        layer_tables[g] = pp.maredat_layer_stats(ds, grid, g, obs_files["maredat"])
        pp.plot_maredat_layers(layer_tables[g], ax=ax, log=True)
    fig.tight_layout()
    display(pd.concat({g: t[["n", "obs_median", "model_median", "obs_mean", "model_mean"]] for g, t in
                       layer_tables.items()}).round(3))
else:
    print("no MAREDAT file for", SPECIES, "(add them to maredat: in datasets.yaml)")
""")
code(r"""
# where the measurements are: upper-100 m annual-mean model biomass with the MAREDAT cells on top
if pairs:
    import cartopy.crs as ccrs
    fig, axes = plt.subplots(1, len(pairs), figsize=(7 * len(pairs), 4), squeeze=False,
                             subplot_kw={"projection": ccrs.Robinson()})
    for ax, (g, mu) in zip(axes[0], pairs.items()):
        tr = pp.maredat.MAREDAT_GROUPS[g]["pisces"]
        top = ds[tr].where(ds[tr].depth <= 100).mean(("time", "depth"))
        pp.plot_map(np.log10(top).assign_attrs(units="log10 mmol C m-3"), ax=ax, vmin=-1.5, vmax=0.7,
                    title=f"{tr} (0–100 m) and MAREDAT {g} cells")
        ok = mu[mu.reason == ""]
        ax.scatter(ok.lon, ok.lat, c=np.log10(ok.obs.clip(lower=1e-3)), s=6, vmin=-1.5, vmax=0.7, cmap="viridis",
                   edgecolors="k", linewidths=0.2, transform=ccrs.PlateCarree())
    fig.tight_layout()
""")

md(r"""
### 4m. Atlantic meridional overturning circulation (AMOC)

The overturning stream function ψ(z, y) (Sv) comes from two sources:

* **online**: the NEMO `diaptr` diagnostic (`zomsfatl` for the Atlantic), computed at every time step with the
  model's own basin mask (`pp.open_moc(model_files["diaptr"])`);
* **offline**, from the monthly meridional velocity at V points (`pp.moc_offline(V, grid)`), as in NEMO `diaptr`
  and the NEMO cookbook: along each grid row the transport `v e1v e3v` is summed over the basin and accumulated
  from the surface downward (ψ = 0 at the surface, positive for the clockwise AMOC cell). The Atlantic basin comes
  from `pp.atlantic_mask(grid)` (flood fill from the North Atlantic, south of 34°S, Bering Strait and Mediterranean
  closed), or from a sub-basin file (`grid.load_basins("subbasins.nc")`, `basin=grid.basins["atlmsk"]`).
  `extra=V["voce_eiv"]` adds an eddy-induced velocity, `e3v=` time-varying thicknesses (vvl).

With fixed levels and no eddy-induced velocity the two agree (here the synthetic `diaptr` file is computed from the
same velocities); monthly means of v miss nothing for ψ in depth space, since ψ is linear in v. The AMOC strength is
the maximum of ψ over depth on the row nearest 26.5°N, the latitude of the RAPID array (`pp.amoc_strength`). As in
METRIC (Danabasoglu et al. 2021), compare it with RAPID over the same months. `pp.open_rapid()` reads
`RAPID_transports_v2024-2.nc` from the pypisces data repository (downloaded by `pp.download_observations`, in
`<data>/obs/pypisces_data/amoc`): its monthly AMOC in depth space `amoc_depth_1m` is compared with the model's
monthly maximum at 26.5°N (here a synthetic look-alike file).
""")
code(r"""
import glob
V = pp.open_nemo(model_files["gridV"], grid=grid)
atl = pp.atlantic_mask(grid)
psis = {"offline (velocities)": pp.moc_offline(V, grid, basin=atl).load()}
if glob.glob(model_files["diaptr"]):
    psis["online (zomsfatl)"] = pp.open_moc(model_files["diaptr"], grid=grid).load()
else:
    print("no diaptr file: offline stream function only")
fig, axes = plt.subplots(1, 1 + len(psis), figsize=(7 + 8 * len(psis), 4.5))
pp.plot_map(atl.astype(float).where(atl), ax=axes[0], cmap="Blues", vmin=0, vmax=1.5, colorbar=False,
            title="Atlantic basin (atlantic_mask)")
for ax, (k, psi) in zip(axes[1:], psis.items()):
    pp.plot_moc(psi, ax=ax, title=f"AMOC stream function, {k}, time mean")
fig.tight_layout()
""")
code(r"""
strength = {k: pp.amoc_strength(psi, lat=26.5) for k, psi in psis.items()}
try:
    rapid = pp.open_rapid(obs_files["rapid"])                     # RAPID_transports_v2024-2.nc: amoc_depth_1m (monthly)
except FileNotFoundError as err:
    rapid = None
    print(err)
fig = plt.figure(figsize=(18, 4.8))
ax1 = fig.add_axes([0.04, 0.12, 0.2, 0.78])
ax2 = fig.add_axes([0.32, 0.12, 0.66, 0.78])
pp.plot_moc_profile(psis, lat=26.5, ax=ax1)
pp.plot_amoc_timeseries({k: s["max"] for k, s in strength.items()}, obs=None if rapid is None else rapid["moc"], ax=ax2)
rows = {}
for k, s in strength.items():
    m = s["max"]
    tr = float(m.polyfit("time", 1).polyfit_coefficients[0]) * 365.25 * 86400e9    # Sv per year
    rows[k] = {"row latitude": s.attrs["row_lat"], "mean [Sv]": float(m.mean()), "std monthly [Sv]": float(m.std()),
               "depth of max [m]": float(s["depth_of_max"].median()), "trend [Sv/yr]": tr}
if rapid is not None:
    common = rapid["moc"].sel(time=slice(*[str(t) for t in next(iter(strength.values()))["max"].time.values[[0, -1]]]))
    if common.size:
        rows["RAPID (common months)"] = {"row latitude": 26.5, "mean [Sv]": float(common.mean()),
                                         "std monthly [Sv]": float(common.std())}
pd.DataFrame(rows).T.round(2)
""")

md(r"""
### 4n. Vertical POC fluxes: sediment traps and 234Th

The **global POC flux database** of the pypisces data repository (`Global_POC_Database_2026-08-14.csv`, group `poc`,
downloaded in section 1b) gathers sediment-trap and 234Th-derived fluxes of particulate organic carbon, converted to
mg C m⁻² d⁻¹. `pp.open_poc_flux` reads it as a table: position, depth, flux, deployment window of the traps
(`date_start`, `date_end`; `time` = middle of the window), and the kind of measurement.

**Kinds of measurements** (column `kind`, from `General_category`, then `Instrument`): "sediment trap", "thorium"
(234Th deficit), "ctd/rosette", "sediment core", "trawl/dredge" and "other"; for the traps, `trap_type` = "moored"
(instrument "Mooring..."), "drifting" ("Drifter...") or "unknown". `pp.poc_flux_inventory()` counts them.

**Selection** with `kinds=` (in `open_poc_flux` and `poc_flux_matchup`):

* `"water column"` (default): traps, 234Th, CTD/rosette and other water-column methods. Sediment cores and
  trawls/dredges sample the sea floor (accumulation, benthos), not sinking particles: left out by default;
* `"all"`, one kind or alias (`"traps"`, `"thorium"`/`"th234"`, `"ctd"`, `"core"`, `"trawl"`), or a list, e.g.
  `kinds=["traps", "thorium"]`;
* `trap_types="moored"` (or "drifting", a list) restricts the traps.

Set `POC_KINDS` below to choose the measurements used in this section.
""")
code(r"""
POC_KINDS = "water column"          # "all", "traps", "thorium", ["traps", "thorium"], "ctd"...
POC_TRAP_TYPES = None               # None (all traps), "moored", "drifting", ["moored", "drifting"]
display(pp.poc_flux_inventory(pp.open_poc_flux(obs_files["poc"], kinds="all", verbose=False)))
poc_obs = pp.open_poc_flux(obs_files["poc"], kinds=POC_KINDS, trap_types=POC_TRAP_TYPES)   # mg C m-2 d-1
poc_obs.head(3)
""")
md(r"""
**Model fluxes.** Two ways, both in mg C m⁻² d⁻¹ on the model levels:

* **online**: the 3-D sinking flux written by PISCES (`EXPC`, "export of carbon particles", in `diad_T`; CMIP
  `expc`), converted from its units (mol m⁻² s⁻¹). With only `EPC100` (export at 100 m, 2-D), the field has no depth
  and is compared with the measurements within 25 m of 100 m;
* **offline**: rebuilt from the concentrations of small (`POC`) and big (`GOC`) particles of `ptrc_T` and the PISCES
  sinking speeds, F = ws_POC · POC + ws_GOC · GOC. Defaults: namelist_pisces_ref (`pp.pocflux.PISCES_SINKING`:
  `wsbio` = 2 m/d, `wsbio2` = 50 m/d, `wsbio2max` = 50 m/d, `wsbio2scale` = 5000 m); pass your values
  (`ws_poc=`, `ws_goc=`, `ws_goc_max=`, and `mld=`, `heup=` when the GOC speed increases with depth below them, as in
  `p4zsink`). With constant speeds the monthly mean flux is exact (it is linear in the concentrations).

`pp.model_poc_flux(ds, diad, method="auto")` searches the datasets in turn (online first). Here both are available:
""")
code(r"""
poc_fluxes = {}
for method in ("online", "offline"):
    try:                                                              # EXPC: diad_T (here in the synthetic ptrc file)
        poc_fluxes[method] = pp.model_poc_flux(ds, diad, method=method, **({"components": True} if method == "offline" else {}))
        poc_fluxes[method] = poc_fluxes[method].load()         # read once: several match-ups below (small run)
        print(method, ":", poc_fluxes[method].attrs["method"])
    except KeyError as err:
        print(method, "flux not available:", err)

curves = {}
if "online" in poc_fluxes:
    curves[poc_fluxes["online"].attrs["method"]] = poc_fluxes["online"]
if "offline" in poc_fluxes:
    off = poc_fluxes["offline"]
    curves.update({"offline, total": off.poc_flux, "offline, GOC": off.flux_goc, "offline, POC": off.flux_poc})
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for lab, f in curves.items():
    if "depth" not in f.dims:
        continue
    prof = pp.horizontal_stat(f.mean("time"), grid, "median")
    axes[0].plot(prof, prof.depth, *(("k--",) if lab.startswith("online") else ()), label=lab, zorder=3)
axes[0].set_xscale("log"); axes[0].set_ylim(5000, 0); axes[0].legend()
axes[0].set_xlabel("POC flux [mg C m⁻² d⁻¹]"); axes[0].set_ylabel("Depth [m]"); axes[0].set_title("Global median profiles")
z = np.arange(0, 5001, 50.0)
axes[1].plot(pp.pisces_goc_sinking(z), z, label="namelist_pisces_ref (constant 50 m/d)")
axes[1].plot(pp.pisces_goc_sinking(z, ws_goc=30, ws_goc_max=200, mld=50), z, label="wsbio2 30, wsbio2max 200, MLD 50 m")
axes[1].set_ylim(5000, 0); axes[1].legend(); axes[1].set_xlabel("ws_GOC [m/d]"); axes[1].set_title("GOC sinking speed");
""")
md(r"""
**Match-ups in space and time** (`pp.poc_flux_matchup`): each measurement is paired with the nearest wet model cell, the
model is interpolated to its depth, and taken **in the same year and month**. A trap deployment is compared with the
model averaged over every month of its deployment window, weighted by the days of the window in each month; all the
months must be in the run (otherwise "no model time"; windows longer than 24 months are rejected). The periods are
printed. Measurements below the model sea floor are rejected.

Fluxes span four orders of magnitude, so the statistics use log10 values (`pp.poc_flux_stats`: per kind, trap type
and depth layer, geometric-mean ratio model/obs, fraction within a factor 2, and the Martin et al. 1987 exponent b,
F = F₁₀₀ (z/100)^−b, fitted below 100 m on the observations and on the model at the same points).
""")
code(r"""
flux_main = poc_fluxes["online"] if "online" in poc_fluxes else poc_fluxes["offline"].poc_flux
mu_poc = pp.poc_flux_matchup(flux_main, grid, poc_obs)          # time="window": same year and month(s)
fig, axes, poc_stats = pp.plot_poc_flux_matchup(mu_poc)
plt.show()
pp.plot_poc_flux_map(mu_poc)
pp.poc_flux_stats(mu_poc, by=("kind", "trap_type")).round(2)
""")
md(r"""
Options: `time="month"` (the month of the middle of the window only) or `time="climatology"` (the model monthly
climatology, same calendar month whatever the year: for runs that do not cover the measurements; less strict). The
offline flux is matched the same way; `poc_flux_stats(mu, by="ocean")` groups by ocean basin. Each kind can also be
matched on its own (`kinds=` in `poc_flux_matchup`, applied to the table given):
""")
code(r"""
tables = {f"{flux_main.attrs['method']}, same year and month": pp.poc_flux_stats(mu_poc, layers=None)}
if "online" in poc_fluxes and "offline" in poc_fluxes:
    mu_off = pp.poc_flux_matchup(poc_fluxes["offline"].poc_flux, grid, poc_obs, label="POC flux (offline)")
    tables["offline, same year and month"] = pp.poc_flux_stats(mu_off, layers=None)
mu_clim = pp.poc_flux_matchup(flux_main, grid, poc_obs, time="climatology", label="POC flux (climatology)")
tables[f"{flux_main.attrs['method']}, climatology"] = pp.poc_flux_stats(mu_clim, layers=None)
for sel in (["traps"], ["thorium", "ctd"]):                     # one match-up per group of methods
    mu_k = pp.poc_flux_matchup(flux_main, grid, poc_obs, kinds=sel, label=f"POC flux ({', '.join(sel)})",
                               verbose=False)
    if mu_k.attrs["n_matched"]:
        tables[f"{flux_main.attrs['method']}, only {' + '.join(sel)}"] = pp.poc_flux_stats(mu_k, by=None, layers=None)
pd.concat(tables).round(2)
""")

md(r"""
## 5. Composing figures

Every plot function takes `ax=` (draw into an existing subplot) and `fig=`, and returns `(fig, ax, ...)`;
without them it creates its own figure. Plain axes are turned into map (cartopy) or polar (Taylor) axes in
place, so one `plt.subplot_mosaic` / `plt.subplots` grid can mix every kind of plot.
""")
code(r"""
fig, axd = plt.subplot_mosaic([["map", "map", "section", "section"],
                               ["profile", "ts", "taylor", "hov"]], figsize=(24, 12))
pp.plot_map(clim.isel(depth=0), ax=axd["map"], title="a) surface NO3")
pp.plot_section(sec_atl, x="lat", ax=axd["section"], title="b) section 30°W")
pp.plot_profile([h["mean"]], envelopes=[(h["q10"], h["q90"])], ax=axd["profile"], depth_max=2000,
                title="c) eq. Pacific profile")
pp.plot_ts([ts, ts_obs], labels=["model", "WOA"], ax=axd["ts"], max_points=20000, title=r"d) $\Theta$–$S_A$")
pp.taylor_diagram({"Model A": A, "Model B (synthetic)": B}, refs, ax=axd["taylor"], legend=False, title="e) Taylor")
pp.plot_hovmoller(pp.hovmoller(no3, grid, region=natl), ax=axd["hov"], depth_max=500, title="f) Hovmöller")
fig.tight_layout()
""")

md(r"""
## 6. Large datasets (ORCA1 / ORCA025, long runs)

A real run is a series of files (one per month or year), often larger than the memory. `pp.open_nemo` opens them
**lazily** with dask: nothing is read until a result is computed, every diagnostic (`*_stat`, `RegionMask.stat`,
`RegularRegridder`, `climatology`...) is applied chunk by chunk, and several results computed together share one
pass over the files. The example below runs this workflow end to end:

1. (optional) start a `dask.distributed` cluster to work in parallel and watch progress;
2. open a multi-file run with only the variables needed;
3. look at the chunks before computing anything;
4. build several diagnostics lazily (inventory, regional means, a regridded climatology);
5. compute them **in one pass** (`dask.compute`), then save the small results to netCDF so the files are read once.

With the synthetic case, the 24 monthly fields are first written as 24 monthly files, like XIOS outputs.
With a real run, `files` is simply your file pattern (`model_files["ptrc"]`).
""")
code(r"""
import glob, os, time
import dask

if USE_SYNTHETIC:                                       # write the synthetic run as 24 monthly files (once)
    run_dir = os.path.join(os.path.dirname(model_files["ptrc"]), "monthly_files")
    if len(glob.glob(os.path.join(run_dir, "*_ptrc_T.nc"))) < 24:
        os.makedirs(run_dir, exist_ok=True)
        src = xr.open_dataset(model_files["ptrc"])
        for t in range(src.sizes["time_counter"]):
            one = src.isel(time_counter=[t])
            d = pd.Timestamp(one.time_counter.values[0])
            one.to_netcdf(os.path.join(run_dir, f"ORCA2_1m_{d:%Y%m}01_{d:%Y%m}{d.days_in_month}_ptrc_T.nc"))
    files = os.path.join(run_dir, "ORCA2_1m_*_ptrc_T.nc")
else:
    files = model_files["ptrc"]                         # e.g. '/scratch/me/run42/ORCA1_1m_*_ptrc_T.nc'
print(len(glob.glob(files)), "files,", round(sum(os.path.getsize(f) for f in glob.glob(files)) / 1e9, 2), "GB on disk")
""")
code(r"""
# 1. optional: a local dask cluster. On an HPC node / jupyterhub use
#        client = pp.start_cluster()          # process workers sized from SLURM/PBS (or the machine)
#    open_nemo then reads the files in parallel, and client.dashboard_link shows the progress.
#    Here (small synthetic case) a light in-process cluster is enough; without a client dask uses threads.
try:
    from dask.distributed import Client, LocalCluster
    client = Client(LocalCluster(n_workers=1, threads_per_worker=4, processes=False, dashboard_address=None))
    print(client)
except ImportError:
    client = None
    print("dask.distributed not installed: the default threaded scheduler is used")
""")
code(r"""
# 2. open lazily, only the variables needed (selected in each file as it is opened)
t0 = time.perf_counter()
big = pp.open_nemo(files, grid=grid, variables=["NO3", "O2"])
print(f"opened in {time.perf_counter() - t0:.1f} s; nothing read yet")
# 3. the chunks: time and depth split into ~128 MiB pieces, each horizontal field kept whole
big.NO3.data
""")
code(r"""
print(f"NO3: {big.NO3.nbytes / 1e9:.2f} GB in memory if loaded, chunks {big.NO3.data.chunksize}, "
      f"{big.NO3.data.npartitions} chunks")   # chunks never cross files: here one chunk per monthly file
# other chunks, e.g. one time step per chunk:  pp.open_nemo(files, grid=grid, chunks={"time": 1})
""")
code(r"""
# 4. lazy diagnostics: nothing is computed in this cell
o2_inv = (pp.volume_stat(pp.to_mol_m3(big.O2), grid, "integral", zmax=1000) / 1e15).assign_attrs(
    long_name="O2 inventory 0-1000 m", units="Pmol")                                        # monthly
no3_basins = masks["open_ocean"].volume_mean(big.NO3, grid, zmax=100)                       # (region, time), 0-100 m
rg1 = pp.RegularRegridder(grid, dlon=1, dlat=1)                                             # weights built once
no3_clim_1deg = rg1(pp.climatology(big.NO3.isel(depth=slice(0, 10))))                      # monthly clim., top levels
print(type(o2_inv.data).__name__, o2_inv.data.npartitions, "chunks |",
      type(no3_clim_1deg.data).__name__, no3_clim_1deg.shape)
""")
code(r"""
# 5. compute everything in ONE pass over the files (each chunk read once for the three results)
import warnings
warnings.filterwarnings("ignore", message=".*large graph.*")   # the grid weights travel with the graph: harmless
t0 = time.perf_counter()
o2_inv, no3_basins, no3_clim_1deg = dask.compute(o2_inv, no3_basins, no3_clim_1deg)
print(f"computed in {time.perf_counter() - t0:.1f} s")
out_dir = pp.data_dir("derived")
xr.Dataset({"O2_inventory_0_1000m": o2_inv,
            "NO3_0_100m_by_basin": no3_basins}).to_netcdf(os.path.join(out_dir, "example_large_timeseries.nc"))
no3_clim_1deg.to_dataset(name="NO3").to_netcdf(os.path.join(out_dir, "example_large_NO3_clim_1deg.nc"),
                                               encoding={"NO3": {"zlib": True, "complevel": 4}})
print("saved to", out_dir, "-> later sessions read these small files instead of the run")
fig, axes = plt.subplots(1, 3, figsize=(20, 4))
pp.plot_timeseries(o2_inv, ax=axes[0], title="O2 inventory 0–1000 m [Pmol]")
for r in no3_basins.region.values:
    axes[1].plot(no3_basins.time, no3_basins.sel(region=r), label=str(r))
axes[1].set_title("NO3 0–100 m by basin [mmol/m3]"); axes[1].legend(fontsize="x-small")
pp.plot_map(no3_clim_1deg.isel(depth=0).sel(month=1), ax=axes[2], title="NO3 surface, January (1° climatology)")
fig.tight_layout()
""")
code(r"""
if client is not None:
    client.close()
""")
md(r"""
**Where does the time go on your run?** `examples/benchmark.py` times each main diagnostic (reading, time means,
regional statistics, regridding, T–S, maps) on your mesh and files, so you can see what is slow before a long
analysis, compare chunk sizes, or check the gain of a cluster:

```bash
python examples/benchmark.py --mesh mesh_mask.nc --files "/path/run/*_1m_*grid_T.nc" --cluster --csv timings.csv
python examples/benchmark.py --synthetic        # no data needed: an ORCA1-size synthetic run
```

Other speed-ups used in this tutorial: `pp.cached_model` (time means and climatologies computed once and kept in
`data/derived`), `pp.compute_once(a, b, ...)` (several lazy results in one pass over the files), and global maps
drawn in projected coordinates (`plot_map(..., seam="fast")`, the default, ~3x faster than letting cartopy split
the cells crossing the map edge, `seam="exact"`).
""")

md(r"""
**Tips for large runs**

* Open only what you need: `variables=[...]`, then `isel(depth=slice(...))` or `sel(time=slice("1990", "2019"))`
  before reducing; the unneeded chunks are never read.
* Chain the lazy results and compute them together with `dask.compute(a, b, c)`: one pass over the files instead of
  one per result. `.persist()` keeps an intermediate field in (distributed) memory when it is reused many times.
* Save the reduced results (`to_netcdf`, or `pp.cached(name, compute, sources=...)`, which recomputes only when the
  run files change) and work from them afterwards.
* Chunk sizes of 50–200 MB work well; ORCA025 3-D fields (~440 MB per time step) are split over depth automatically.
  Horizontal fields must stay in one chunk for the horizontal statistics and the regridder (the default).
* Build a `RegularRegridder` once and reuse it; rasterise polygon masks once and keep them with
  `RegionMask.to_netcdf` / `from_netcdf`.
* `benchmark` on full 3-D monthly fields is memory-hungry: select levels or layers first.
* Quantiles are the most expensive statistics (~1 s per ORCA025 level and time step for 180 latitude bins).
* On a cluster, start the dask client in a batch job (`n_workers` = cores, `threads_per_worker=1`,
  `memory_limit` per worker); downloads must be done beforehand on a login node.
* Units: the model stays in its units (PISCES: mmol/m³, read from the `units` attribute); integrals of mmol/m³ × m³
  give mmol (`pp.to_mol_m3` first to get mol).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
import os
import re as _re

GUARDS = [("HAVE_ALTIMETRY", r"(obs_files\[\"altimetry\"\]|\balt\b)",
           "the optional DUACS altimetry file (Copernicus Marine, see the end of section 1b)"),
          ("HAVE_NSIDC0051", r"(obs_files\[\"nsidc0051\"\]|\bobs_n\b)", "NSIDC-0051 maps (data repository, section 1b)"),
          ("HAVE_CHAU", r"(\bobs_c\b)", "Chau et al. (2022) (data repository, section 1b)")]
for cell in nb.cells:
    if cell.cell_type != "code" or "USE_SYNTHETIC = True" in cell.source or "HAVE_ALTIMETRY =" in cell.source \
            or "tutorial_files" in cell.source or "HAVE_CHAU" in cell.source or "HAVE_TAKAHASHI" in cell.source:
        continue
    for flag, pattern, what in GUARDS:
        if _re.search(pattern, cell.source):
            body = "\n".join(("    " + l) if l.strip() else l for l in cell.source.splitlines())
            cell.source = f"if {flag}:\n{body}\nelse:\n    print('skipped: needs {what}')"
            break
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pypisces_tutorial.ipynb"))
print("written pypisces_tutorial.ipynb with", len(cells), "cells")
