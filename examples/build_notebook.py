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
| 1 | Setup and data | `synthetic.write_demo_files`, `download_masks`, `download_meow_ppow`, `download_natural_earth`, `data_dir` |
| 1b | Download the observational atlases once | `download_observations`, `observation_catalog`, `cmems_login`, `cmems_subset` |
| 2 | Grid geometry | `ORCAGrid` (halo, area, volume, masks, nearest point, regions) |
| 3 | Reading outputs | `open_nemo` |
| 4 | Maps | `plot_map` |
| 5 | Sections / transects | `section`, `zonal_section`, `meridional_section`, `plot_section` |
| 6 | Profiles, Hovmöller, time series | `profile`, `hovmoller`, `lat_time_hovmoller`, `plot_profile`, `plot_hovmoller`, `plot_timeseries` |
| 7 | Zonal / meridional means | `zonal_stat`, `meridional_stat`, `plot_zonal_mean`, `plot_meridional_mean` |
| 8 | Statistics other than the mean | `stat=` everywhere: `horizontal_stat`, `volume_stat`, `vertical_stat`, `time_stat`, `climatology` |
| 9 | Regridding and WOA comparison | `RegularRegridder`, `regrid_like`, `interp_depth`, `open_woa`, `to_obs_units`, `woa_to_model_units`, `seawater_density`, `compare`, `plot_comparison` |
| 10 | Regional masks | `reccap2_masks`, `reccap2_subregions`, `meow_ppow_masks`, `RegionMask` |
| 11 | TEOS-10 Θ–S_A diagrams | `to_teos10`, `sigma`, `freezing_temperature`, `plot_ts` |
| 12 | Taylor diagrams | `taylor_stats`, `taylor_diagram`, `TaylorDiagram` |
| 13 | Polar maps, WWF MEOW Arctic realm, WWF Arctic ecoregions with central basins | `plot_map(polar="north")`, `meow_ppow_masks(realm="Arctic")`, `wwf_arctic_masks`, `RegionMask.merge` |
| 14 | Multi-model benchmark heat map | `benchmark`, `plot_benchmark`, `benchmark_table`, `rank_models` |
| 14c | SOCAT fCO2, CO2 fluxes, GLODAP bottles and mapped climatology | `open_socat`, `co2_flux`, `fco2_from_pco2`, `open_glodap`, `glodap_to_grid`, `sample_model_at`, `glodap_mapped_in_model_units` |
| 14d | Sea-ice area and extent vs NSIDC | `sea_ice_area_extent`, `load_nsidc`, `compare_sea_ice`, `plot_sea_ice`, `plot_sea_ice_edge` |
| 14h | Match-ups with scattered observations | `matchup`, `matchup_stats`, `plot_matchup` |
| 14g | Surface pCO2 and CO2 fluxes vs Chau et al. (2022) | `download_chau2022`, `open_chau2022`, `to_chau_units`, `co2_flux_budget`, `compare_surface_carbon`, `plot_co2_flux_budget` |
| 14f | Mixed-layer depth vs atlases | `open_mld_deboyer`, `open_mld_sallee`, `find_model_mld`, `mixed_layer_depth`, `compare_mld`, `plot_mld_maps`, `plot_mld_zonal`, `plot_mld_seasonal` |
| 14e | Sea-ice concentration maps (NSIDC-0051) | `download_nsidc0051`, `open_nsidc0051`, `nsidc0051_climatology`, `model_on_nsidc0051`, `nsidc0051_area_extent`, `plot_nsidc0051` |
| 14b | Currents on U/V points vs altimetry | `geo_currents`, `geostrophic_from_ssh`, `open_altimetry`, `regrid_vectors`, `vector_stats`, `kinetic_energy`, `plot_currents` |
| 15 | Composing figures | `ax=` / `fig=` on every plot, `get_fig_ax` |
| 16 | Large datasets | dask, reusing weights, saving masks |

By default the notebook runs on **synthetic files** created on the fly on a tripolar ORCA2-like grid
(2°, north poles over Canada and Siberia, real coastlines from the RECCAP2 sea mask), so it works anywhere.
To use your own run, set `USE_SYNTHETIC = False` and fill in the paths in the next cell.
""")

md("## 1. Setup and data")
code(r"""
import glob
import os
import warnings

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import pypisces as pp
from pypisces import synthetic

warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN slices over land
plt.rcParams.update({"figure.dpi": 80})
print("pypisces", pp.__version__)
""")
md(r"""
### Input files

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

**Observations** are downloaded once into `data/obs` (section 1b) and referred to by catalogue name
(`pp.obs_path("woa23_n00_01")`) or folder, so no path needs editing. **Region masks** and the map background go to
`data/masks` and `data/cartopy`. With `USE_SYNTHETIC = True`, every model and observation file is replaced by a
synthetic one in `data/synthetic`, in the same format.
""")
code(r"""
USE_SYNTHETIC = True     # True: synthetic test case; False: your own run (edit block 1)
print("data folder:", pp.data_dir())      # data/obs, data/masks, data/derived, data/cartopy, data/synthetic

# ==================================================================== 1. MODEL OUTPUTS (one NEMO-PISCES run)
RUN    = "/path/to/my_run"                     # folder of the run's XIOS outputs
MESH   = f"{RUN}/mesh_mask.nc"                 # grid geometry and masks
PTRC   = f"{RUN}/ORCA2_1m_*_ptrc_T.nc"         # PISCES tracers (NO3, O2, DIC, Alkalini, CHL...), monthly, all years
DIAD   = f"{RUN}/ORCA2_1m_*_diad_T.nc"         # PISCES diagnostics (Cflx, pCO2, production...)
GRIDT  = f"{RUN}/ORCA2_1m_*_grid_T.nc"         # temperature, salinity, SSH, mixed-layer depth
GRIDU  = f"{RUN}/ORCA2_1m_*_grid_U.nc"         # zonal velocity (vozocrtx / uo)
GRIDV  = f"{RUN}/ORCA2_1m_*_grid_V.nc"         # meridional velocity (vomecrty / vo)
ICEMOD = f"{RUN}/ORCA2_1m_*_icemod.nc"         # sea ice (siconc)
SSH    = GRIDT                                 # sossheig / zos is usually in grid_T

# ==================================================================== 2. OBSERVATIONS (data/obs, section 1b)
WOA_N, WOA_O = pp.obs_path("woa23_n00_01"), pp.obs_path("woa23_o00_01")   # WOA23 annual nitrate, oxygen (1°)
WOA_T, WOA_S = pp.obs_path("woa23_t00_01"), pp.obs_path("woa23_s00_01")   # WOA23 annual temperature, salinity
WOA_MONTHLY = {v: [pp.obs_path(f"woa23_{v}{m:02d}_01") for m in range(1, 13)] for v in "nots"}   # monthly
GLODAP_MAPPED_DIR = None                       # GLODAPv2.2016b mapped climatology (default folder)
MLD_DEBOYER = pp.obs_path("mld_deboyer_v2023") # mixed-layer depth atlases
MLD_SALLEE  = pp.obs_path("mld_sallee2021")
CHAU_DIR    = None                             # Chau et al. (2022) pCO2 / CO2 fluxes (data/obs/cmems/chau2022)
NSIDC_DIR   = pp.obs_dir("nsidc")              # NSIDC Sea Ice Index (extent, area)
N51_DIR     = pp.obs_dir("nsidc0051")          # NSIDC-0051 sea-ice concentration maps
ALTIMETRY   = pp.obs_dir("cmems", "duacs_l4_0.125deg_monthly_1993-2022.nc")   # DUACS altimetry: ugos, vgos, adt

# ==================================================================== 3. REGION MASKS AND MAP BACKGROUND
# RECCAP2 and WWF/TNC MEOW are downloaded into data/masks the first time only; the custom Arctic WWF mask is
# part of the repository. Natural Earth land is drawn on maps only once on disk (data/cartopy).
mask_files = pp.download_masks()
RECCAP     = mask_files["reccap2"]             # RECCAP2-ocean regions
MEOW_WWF   = mask_files["meow_wwf"]            # WWF/TNC Marine Ecoregions of the World (shapefile)
WWF_ARCTIC = mask_files["wwf_arctic"]          # Arctic-only WWF ecoregions incl. central basins
try:
    pp.download_natural_earth()                # 110m + 50m land and coastlines (skipped when present)
except Exception as err:                       # no network: maps show the data's own land
    print("Natural Earth not available:", err)

# ==================================================================== synthetic test case (replaces 1 and 2)
if USE_SYNTHETIC:
    SYN = pp.synthetic_dir()                   # data/synthetic
    seamask = xr.open_dataset(RECCAP).seamask  # real coastlines for the fake files
    f = synthetic.write_demo_files(SYN, seamask=seamask)       # tripolar ORCA2-like grid, 2000-2004
    # -- model outputs
    MESH, PTRC, GRIDT, GRIDU, GRIDV = f["mesh"], f["ptrc"], f["gridT"], f["gridU"], f["gridV"]
    SSH = f["ssh"]
    ICEMOD = os.path.join(SYN, "ORCA2_1m_icemod.nc")            # sea ice 1995-2004
    synthetic.make_icemod(xr.open_dataset(MESH), nyears=10, start="1995-01-01").to_netcdf(ICEMOD)
    DIAD = os.path.join(SYN, "ORCA2_1m_diad_T.nc")              # Cflx, pCO2sea 1995-2004
    synthetic.make_diad_co2(xr.open_dataset(MESH), start="1995-01-01", nyears=10).to_netcdf(DIAD)
    # -- observations (fake files in the real formats)
    WOA_N, WOA_O, WOA_T, WOA_S = f["woa_n"], f["woa_o"], f["woa_t"], f["woa_s"]
    WOA_MONTHLY = {v: f[f"woa_{v}_monthly"] for v in "nots"}
    GLODAP_MAPPED_DIR = os.path.join(SYN, "glodap_mapped")
    synthetic.make_glodap_mapped_like(GLODAP_MAPPED_DIR, seamask=seamask)
    MLD_DEBOYER, MLD_SALLEE = f["mld_deboyer"], f["mld_sallee"]
    CHAU_DIR = os.path.join(SYN, "chau2022")
    synthetic.make_chau2022_like(os.path.join(CHAU_DIR, "chau2022_my_like.nc"), "1995-01", "2004-12", seamask=seamask)
    NSIDC_DIR = os.path.join(SYN, "nsidc")
    synthetic.make_nsidc_like(NSIDC_DIR)
    N51_DIR = os.path.join(SYN, "nsidc0051")
    synthetic.make_nsidc0051_like(N51_DIR, ("north", "south"), "monthly", "1995-01-01", "2004-12-31", seamask=seamask)
    ALTIMETRY = f["altimetry"]
else:
    SYN = pp.synthetic_dir()                   # still used for a few fallbacks (fake MEOW/PPOW)

for name in ("MESH", "PTRC", "DIAD", "GRIDT", "GRIDU", "GRIDV", "ICEMOD"):
    print(f"{name:7s}", globals()[name])
""")
code(r"""
# UNEP-WCMC MEOW/PPOW polygons (downloaded once)
try:
    MEOW = pp.download_meow_ppow()           # data/masks/meow_ppow.geojson
    MEOW_IS_REAL = True
except Exception as err:          # no access to data-gis.unep-wcmc.org
    print("MEOW/PPOW download failed (%s): using a tiny FAKE polygon file instead" % type(err).__name__)
    MEOW = synthetic.make_fake_meow_ppow(os.path.join(SYN, "fake_meow_ppow.geojson"))
    MEOW_IS_REAL = False
""")

md(r"""
## 1b. Download the observational atlases once

`download_observations` fetches everything needed for the evaluation into `data/obs/` (with a `manifest.json`:
URL, size, SHA-256, date). Already-present files are skipped, interrupted transfers resume, zip/gzip/tar
archives are unpacked, failures are reported without stopping the others, and a second call only retries what is
missing.

| source | content |
|---|---|
| World Ocean Atlas 2023 | T, S, O2, O2 saturation, AOU, NO3, PO4, Si; annual / seasonal / monthly; 5°, 1° or 0.25° |
| SOCAT v2026 gridded | surface fCO2, 1° monthly / yearly / decadal (fluxes: `pp.co2_flux`, section 14c) |
| GLODAPv3 merged product | ~1.5 million bottle samples 1972–2023 (DIC, TA, nutrients, O2...), point data |
| GLODAPv2.2016b mapped (optional) | 1° climatology on 33 depth surfaces (EMODnet ERDDAP mirror) |
| NSIDC Sea Ice Index v4 | Arctic / Antarctic daily extent and monthly extent and area (CSV), 1978–present |
| Copernicus Marine (optional) | any dataset via the official toolbox, e.g. DUACS altimetry (free account) |

With `USE_SYNTHETIC = False` the next cells **download automatically everything the notebook uses**. Every file is
checked first and only the missing ones are fetched, so after the first run (about 3 GB, mostly WOA monthly fields)
this takes a second. Three datasets need a free account and are switched on separately:
`USE_CMEMS = True` (Copernicus Marine: altimetry and Chau et al. 2022; run `pp.cmems_login()` once) and
`USE_EARTHDATA = True` (NASA Earthdata: NSIDC-0051 sea-ice maps; credentials in `~/.netrc`). The sections that need
a dataset that is not available are skipped with a message.
""")
code(r"""
DOWNLOAD = not USE_SYNTHETIC   # your own run: fetch the observations (only the missing files)
USE_CMEMS = False              # True: Copernicus Marine altimetry + Chau et al. (2022), after pp.cmems_login() once
USE_EARTHDATA = False          # True: NSIDC-0051 sea-ice maps (NASA Earthdata login in ~/.netrc)
NEEDED = dict(woa_variables=("t", "s", "o", "n"), woa_periods=("annual", "monthly"), woa_resolution="1.00",
              socat=("monthly",), glodap=True, glodap_mapped=True, nsidc=True, mld=True)

import pandas as pd
catalog = pp.observation_catalog(**NEEDED)
pd.DataFrame([{"name": s.name, "group": s.group, "file": s.filename} for s in catalog]).groupby("group").head(2)
""")
code(r"""
if DOWNLOAD:
    obs = pp.download_observations(
        **NEEDED,
        cmems=[pp.cmems.ALTIMETRY_MONTHLY_REQUEST] if USE_CMEMS else None,   # DUACS altimetry (ugos, vgos, adt)
        chau2022=True if USE_CMEMS else None,                                # pCO2 and CO2 fluxes
        nsidc0051=dict(start="1979-01-01") if USE_EARTHDATA else None,       # monthly sea-ice maps
        verbose=False)
    print(f"{len(obs) - 1} datasets checked;", obs["_failed"] or "all available")
else:
    print("synthetic case: nothing to download")
    pp.download_observations(sources=catalog[:2], dry_run=True)   # what would happen with real data

# what is available for the sections that need an account
HAVE_ALTIMETRY = os.path.exists(ALTIMETRY)
HAVE_NSIDC0051 = len(pp.nsidc0051_files("north", "monthly", N51_DIR)) > 0
HAVE_CHAU = len(glob.glob(os.path.join(CHAU_DIR or pp.chau2022.chau2022_dir(create=False), "*.nc"))) > 0
print("altimetry:", HAVE_ALTIMETRY, "| NSIDC-0051:", HAVE_NSIDC0051, "| Chau et al. (2022):", HAVE_CHAU)
""")
md(r"""
Any Copernicus Marine dataset can be subset with `pp.cmems_subset(dataset_id, variables, start_datetime,
end_datetime, bbox=(lon_min, lon_max, lat_min, lat_max), depth=(zmin, zmax))`, opened lazily with
`pp.cmems_open(...)`, or found with `pp.cmems_find("keyword", ...)`. These wrap `copernicusmarine.subset`,
`open_dataset` and `describe`.
""")

md(r"""
## 2. Grid geometry: `ORCAGrid`

`from_meshmask` reads `glamt/gphit`, `e1t/e2t`, `e3t_0` (partial steps), `tmask`, `gdept_0/gdepw_0`,
detects and removes the two periodic **halo** columns of ORCA grids, and builds a KD-tree on the sphere
(dateline, poles and north fold are handled).
""")
code(r"""
grid = pp.ORCAGrid.from_meshmask(MESH)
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
## 3. Reading model outputs: `open_nemo`

Renames XIOS dimensions to `time, depth, y, x`, removes the halo, attaches the mesh-mask lon/lat and
masks land (NEMO writes 0 there). Pass `chunks={"time": 12}` for dask-backed lazy loading of many files.
""")
code(r"""
ds = pp.open_nemo(PTRC, grid=grid)
T  = pp.open_nemo(GRIDT, grid=grid)
ds
""")
code(r"""
no3 = pp.to_obs_units(ds["NO3"], "NO3")          # mol/L -> umol/kg (WOA units)
no3.attrs["long_name"] = "Nitrate"
clim = no3.mean("time").assign_attrs(no3.attrs)  # mean over all time steps
no3
""")

md(r"""
## 4. Maps: `plot_map`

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
## 5. Sections along any path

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

md("## 6. Profiles, Hovmöller diagrams and time series")
code(r"""
woa = pp.open_woa(WOA_N, "n")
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
## 7. Zonal and meridional means

Each cell is binned by **its own** latitude/longitude (ORCA rows are not latitude circles); area-weighted.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
pp.plot_zonal_mean(pp.zonal_mean(clim, grid, dlat=2), ax=axes[0], contours=[5, 15, 25, 35],
                   title="Global zonal mean NO3")
pp.plot_meridional_mean(pp.meridional_mean(clim, grid, dlon=2, region=eqpac, lon0=0), ax=axes[1],
                        depth_max=1500, title="Mean over 10°S–10°N in the Pacific (lon × depth)");
""")

md(r"""
## 8. Statistics other than the mean: `stat=`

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
chl = ds["CHL"].mean("time").assign_attrs(ds["CHL"].attrs)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.3))
inv = pp.vertical_stat(ds["NO3"].mean("time"), grid, "integral", zmax=200) * 1e3      # mol/L * m * 1e3 = mol/m2
pp.plot_map(inv.assign_attrs(units="mol m-2", long_name="NO3 0–200 m"), ax=axes[0], title="NO3 inventory 0–200 m")
pp.plot_map(pp.vertical_stat(chl, grid, "max", zmax=300), ax=axes[1], cmap="YlGn", title="Max Chl in 0–300 m");
""")
code(r"""
# volume statistics (global or per region / layer) and inventories
v = pp.volume_stat(ds["O2"], grid, ["mean", "std", "integral"], zmax=1000)
print("O2 inventory 0-1000 m: %.1f Pmol" % (float(v["integral"].isel(time=0)) * 1e3 / 1e15))
v.isel(time=slice(0, 3)).to_dataframe()
""")
code(r"""
# statistics along time
sd = pp.climatology(no3.isel(depth=0), stat="std")              # interannual std of each calendar month
amp = pp.time_stat(pp.climatology(no3.isel(depth=0)), ["min", "max"], dim="month")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.3))
pp.plot_map((amp["max"] - amp["min"]).assign_attrs(units="umol/kg"), ax=axes[0], cmap="plasma",
            title="Amplitude of the surface NO3 seasonal cycle")
pp.plot_map(pp.time_stat(no3.isel(depth=0), "q90"), ax=axes[1], title="90th percentile in time, surface NO3");
""")

md(r"""
## 9. Regridding and comparison with the World Ocean Atlas

* `RegularRegridder`: KD-tree on the sphere, inverse-distance (or nearest), land excluded, weights reused.
* `interp_depth`: vertical interpolation onto the 102 WOA levels (`pp.WOA_DEPTHS`).
* `regrid_like`: both at once onto an observation DataArray, with its land mask.
""")
code(r"""
rg = pp.RegularRegridder(grid, lon=woa.lon, lat=woa.lat)                 # weights computed once
model_on_woa = pp.interp_depth(rg(clim), woa.depth.values).where(woa.notnull())
# same as: pp.regrid_like(clim, grid, woa)
stats = pp.compare(model_on_woa, woa)
stats.sel(depth=[0, 100, 500, 1000, 3000]).to_dataframe().round(3)
""")
md(r"""
**Units with the actual seawater density.** WOA (and GLODAP) concentrations are per mass (µmol/kg), PISCES ones per
volume (mol/L). Instead of a constant 1025 kg/m³, the conversion can use the density of each cell computed (TEOS-10)
from temperature and salinity: `woa_to_model_units(da, temp=, sal=)` (WOA → mol/L, with WOA T/S),
`to_obs_units(da, name, temp=, sal=)` (model → µmol/kg, with the model T/S), `seawater_density(T, S, kind=)`;
in-situ density by default (`kind="potential"` for ρ at 0 dbar). `woa_in_model_units("n", "00", "01")` does it for a
downloaded WOA file and keeps the result in `data/derived`.
""")
code(r"""
t_an, s_an = pp.open_woa(WOA_T, "t"), pp.open_woa(WOA_S, "s")              # WOA in-situ T, practical S
rho = pp.seawater_density(t_an, s_an)                                       # kg/m3, (depth, lat, lon)
no3_molL = pp.woa_to_model_units(woa, temp=t_an, sal=s_an)                  # µmol/kg -> mol/L with rho
ratio = (no3_molL / pp.woa_to_model_units(woa)).mean(("lat", "lon"))        # vs constant 1025 kg/m3
print(no3_molL.attrs["unit_conversion"])
print("actual / constant density:", ratio.sel(depth=[0, 1000, 2000, 4000, 5500], method="nearest").round(4).values)
no3_umolkg = pp.to_obs_units(ds["NO3"], "NO3", temp=T.votemper, sal=T.vosaline)   # model side, model density
""")
code(r"""
fig, axes = plt.subplots(2, 3, figsize=(18, 8.5))
pp.plot_comparison(model_on_woa.sel(depth=0), woa.sel(depth=0), axes=axes[0], cbar_label="NO3 [µmol/kg]",
                   titles=("Model (1°)", "WOA", "Model − WOA"))
pp.plot_comparison(model_on_woa.mean("lon"), woa.mean("lon"), axes=axes[1], cbar_label="NO3 [µmol/kg]",
                   titles=("Model zonal mean", "WOA zonal mean", "Model − WOA"))
fig.tight_layout()
""")

md(r"""
## 10. Regional masks

### 10.1 RECCAP2-ocean
5 basins (`open_ocean`), the Fay & McKinley biomes of each basin, and a coastal flag. Each ORCA cell takes the
region of the 1° cell containing its centre; model ocean cells on the mask's land get the nearest region.
""")
code(r"""
masks = pp.reccap2_masks(RECCAP, grid)
for k, m in masks.items():
    print(m)
sub = pp.reccap2_subregions(RECCAP, grid)          # 29 biomes in one mask: "Atlantic/NA SPSS", ...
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
sub_obs = pp.reccap2_subregions(RECCAP, woa)                # same biomes on the WOA grid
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
inv_basin = oo.total(ds["O2"], grid) * 1e3 / 1e15                      # Pmol
fig, ax = pp.plot_timeseries([ts_basin.sel(region=r) for r in oo.regions], labels=oo.regions,
                             title="0–100 m NO3 per basin")
zs = sub.apply(pp.zonal_stat, clim, grid, regions=["Atlantic/NA SPSS", "Atlantic/NA STSS"], stat="max", dlat=2)
print(inv_basin.isel(time=0).round(1).to_series(), "\n", zs.dims)
""")

md(r"""
### 10.2 MEOW / PPOW (UNEP-WCMC)
Marine Ecoregions of the World (coastal, to 200 m) and Pelagic Provinces of the World, as polygons. Group by
`level="ecoregion" | "province" | "realm" | "biome"`, keep `kind="MEOW"` or `"PPOW"`, or filter with `select=`.
""")
code(r"""
if not MEOW_IS_REAL:
    print("NOTE: the polygons below are a tiny FAKE file (no access to UNEP-WCMC from this machine).")
ppow = pp.meow_ppow_masks(MEOW, grid, level="province", kind="PPOW")
biomes = pp.meow_ppow_masks(MEOW, grid, level="biome", kind="PPOW")
print(ppow, biomes, sep="\n")
fig, axes = plt.subplots(1, 2, figsize=(17, 4.5))
ppow.plot(ax=axes[0], title="PPOW provinces")
bs = biomes.stat(clim, grid, ["mean", "std"])
pp.plot_profile([bs["mean"].sel(region=r) for r in biomes.regions], labels=biomes.regions, ax=axes[1],
                envelopes=[(bs["mean"].sel(region=r) - bs["std"].sel(region=r),
                            bs["mean"].sel(region=r) + bs["std"].sel(region=r)) for r in biomes.regions],
                depth_max=1000, title="NO3 per PPOW biome (mean ± std)");
""")
code(r"""
# save / reload (rasterising polygons is done once), custom masks, polygons
ppow.to_netcdf(os.path.join(SYN, "ppow_on_orca.nc"))
ppow2 = pp.RegionMask.from_netcdf(os.path.join(SYN, "ppow_on_orca.nc"), grid)

# any integer mask on a regular grid (here: |lat| < 20 -> 1, else 2)
bands = xr.where(np.abs(woa.lat) < 20, 1, 2) * xr.ones_like(woa.lon, dtype=int)
custom = bands.transpose("lat", "lon").rename("bands")
tropics = pp.RegionMask.from_regular(custom, grid, names={1: "tropics", 2: "extratropics"}, name="bands")
print(tropics, tropics.mean(clim.isel(depth=0), grid).values)
""")

md(r"""
## 11. TEOS-10 Θ–S_A diagrams

Following [TEOS-10](https://www.teos-10.org): **Absolute Salinity S_A** (g/kg), **Conservative Temperature Θ** (°C),
potential density anomaly σ_p, freezing line Θ_f(S_A, p) — all computed with the official GSW toolbox (`gsw`).
`to_teos10` converts from potential / conservative / in-situ temperature and practical / absolute salinity,
reading the kind from the CF `standard_name` (or set `temp_kind=`, `sal_kind=`; check `nn_eos` in your namelist).
""")
code(r"""
tv = next(v for v in ("votemper", "thetao", "toce") if v in T)
sv = next(v for v in ("vosaline", "so", "soce") if v in T)
ts = pp.to_teos10(T[tv].mean("time"), T[sv].mean("time"))
ts_obs = pp.to_teos10(pp.open_woa(WOA_T, "t"), pp.open_woa(WOA_S, "s"))   # WOA: in-situ T, practical S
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
## 12. Taylor diagrams

Weighted standard deviation, correlation and centred RMS difference of one or several models (and variables)
against observations on the same grid. Here "Model B" is a perturbed copy of the model, for illustration.
""")
code(r"""
def on_obs(da, ref):
    return pp.interp_depth(rg(da), ref.depth.values).where(ref.notnull())

def perturb(da, gain, wiggle):
    m = float(da.mean())
    return m + gain * (da - m) + wiggle * float(da.std()) * np.sin(np.deg2rad(4 * da.lat))

woa_o = pp.open_woa(WOA_O, "o")
o2 = pp.to_obs_units(ds["O2"].mean("time"), "O2")
refs = {"NO3": woa, "O2": woa_o, "Θ": ts_obs.CT, "S_A": ts_obs.SA}
A = {"NO3": model_on_woa, "O2": on_obs(o2, woa_o), "Θ": on_obs(ts.CT, ts_obs.CT), "S_A": on_obs(ts.SA, ts_obs.SA)}
B = {k: perturb(v, 1.15, 0.15) for k, v in A.items()}
st = pp.taylor_stats(A["NO3"], woa, weights="volume")
st.to_pandas()
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(24, 7))
pp.taylor_diagram({"Model A": A["NO3"], "Model B": B["NO3"]}, woa, weights="volume", ax=axes[0],
                  title="NO3: two models")
pp.taylor_diagram({"Model A": A, "Model B": B}, refs, weights="volume", ax=axes[1],
                  title="Several variables (colours) and models (markers)")
oo_obs = pp.reccap2_masks(RECCAP, woa, variables=("open_ocean",))["open_ocean"]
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
## 13. Polar maps and Arctic regions

### 13.1 Polar maps and the Arctic realm of the WWF/TNC Marine Ecoregions of the World

`plot_map(..., polar="north")` (or `"south"`) draws a polar stereographic map poleward of `lat_limit`, with a
round boundary. The ORCA cells are drawn in projected coordinates, which are continuous across the pole and the
north fold of the tripolar grid. `meow_ppow_masks(..., realm="Arctic")` keeps the 19 ecoregions of the MEOW
Arctic realm (Spalding et al. 2007). It reads the WWF/TNC shapefile (`pp.download_meow_wwf()`, downloaded once
into `data/masks/meow/`, or `meow_ppow_masks("wwf", ...)`) or the UNEP-WCMC MEOW/PPOW layer (MEOW features).
MEOW polygons extend about 200 nautical miles offshore: the central Arctic basin belongs to no ecoregion (light blue).
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
pp.plot_map(clim.isel(depth=0), ax=axes[0], polar="north", lat_limit=50, title="Surface NO3, north of 50°N")
pp.plot_map(grid.bathymetry, ax=axes[1], polar="south", lat_limit=-50, cmap="Blues", title="Bathymetry, south of 50°S");
""")
code(r"""
src = MEOW_WWF if os.path.exists(MEOW_WWF) else (MEOW if MEOW_IS_REAL else None)
if src is None:
    print("No MEOW file available: run pp.download_meow_wwf() with network access.")
else:
    arctic = pp.meow_ppow_masks(src, grid, level="ecoregion", realm="Arctic", kind="MEOW")
    print(arctic)
    fig, ax, _ = arctic.plot(polar="north", lat_limit=45, figsize=(12, 9),
                             title="WWF/TNC MEOW Arctic realm on the ORCA grid (19 ecoregions)")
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
### 13.2 WWF Arctic marine ecoregions, central basins included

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
if os.path.exists(WWF_ARCTIC):
    wwf = pp.wwf_arctic_masks(WWF_ARCTIC, grid)
    print(wwf)
    fig, ax, _ = wwf.plot(polar="north", lat_limit=48, figsize=(13, 9.5),
                          title="WWF Arctic marine ecoregions on the ORCA grid (27 regions)")
else:
    wwf = None
    print("Copy WWF_Arctic.geojson to", WWF_ARCTIC, "to run this subsection.")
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
## 14. Multi-model benchmark heat map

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
LEV = [0, 50, 100, 200, 500, 1000]                      # a few levels keep the arrays small
obs_m = {"NO3": pp.open_woa(WOA_MONTHLY["n"], "n").sel(depth=LEV),
         "O2":  pp.open_woa(WOA_MONTHLY["o"], "o").sel(depth=LEV)}
tso = pp.to_teos10(pp.open_woa(WOA_MONTHLY["t"], "t").sel(depth=LEV), pp.open_woa(WOA_MONTHLY["s"], "s").sel(depth=LEV))
obs_m["Θ"], obs_m["S_A"] = tso.CT, tso.SA

def model_on_obs(da, ref):            # monthly climatology, regridded horizontally and vertically, obs mask
    return pp.interp_depth(rg(pp.climatology(da)), ref.depth.values).where(ref.notnull())

tsm = pp.to_teos10(T[tv], T[sv])
Am = {"NO3": model_on_obs(pp.to_obs_units(ds["NO3"], "NO3"), obs_m["NO3"]),
     "O2":  model_on_obs(pp.to_obs_units(ds["O2"], "O2"), obs_m["O2"]),
     "Θ":   model_on_obs(tsm.CT, obs_m["Θ"]), "S_A": model_on_obs(tsm.SA, obs_m["S_A"])}
rng = np.random.default_rng(0)
models = {
    "Model A": Am,
    "Model B (phase)": {k: v.roll(month=2) * 0.9 + 0.1 * v.mean("month") for k, v in Am.items()},
    "Model C (bias+noise)": {k: v + 0.3 * float(v.std()) * (1 + rng.standard_normal(v.shape)) for k, v in Am.items()},
    "Model D (zonal)": {k: v.mean("lon").broadcast_like(v).where(v.notnull()) for k, v in Am.items()},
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
basins_obs = pp.reccap2_masks(RECCAP, obs_m["NO3"], variables=("open_ocean",))["open_ocean"]
sr = pp.benchmark({m: v["NO3"] for m, v in models.items()}, obs_m["NO3"], modes=("space", "time"),
                  metrics=("corr", "nrmse"), regions=basins_obs)
fig, axes = plt.subplots(1, 2, figsize=(20, 9))
pp.plot_benchmark(sr, rows=("region", "mode", "metric"), color="rank", ax=axes[0], title="NO3 per basin: rank")
pp.plot_benchmark(sr, rows=("region", "metric"), ax=axes[1], title="NO3 per basin: relative error")
fig.tight_layout()
""")

md(r"""
## 14c. SOCAT fCO2, air–sea CO2 fluxes and GLODAP bottle data

The readers work on the real files from `download_observations`. Here (`USE_SYNTHETIC`) they read files written in
the same layouts: SOCAT gridded (`tmnth/ylat/xlon`, `fco2_ave_weighted`...) and the GLODAP merged product (one
sample dimension, `G3...` variables with WOCE flags).
""")
code(r"""
if USE_SYNTHETIC:
    SOCAT = os.path.join(SYN, "SOCAT_like_monthly.nc"); synthetic.make_socat_like("monthly").to_netcdf(SOCAT)
    GLODAP = os.path.join(SYN, "GLODAP_like.nc"); synthetic.make_glodap_like(n=30000).to_netcdf(GLODAP)
else:
    SOCAT = pp.obs_path("socat_v2026_monthly")
    GLODAP = pp.obs_path("glodap_v3_merged")

soc = pp.open_socat(SOCAT)                     # standard lat/lon/time, fco2 = cruise-weighted mean (µatm)
# air-sea flux with the Wanninkhof (2014) bulk formula; here constant wind and atmospheric fCO2 for illustration
sst = pp.open_woa(WOA_T, "t").sel(depth=0).interp(lat=soc.lat, lon=soc.lon)
flux = pp.co2_flux(soc.fco2.mean("time"), fco2_air=400.0, sst=sst, sss=35.0, wind=7.0, sign="uptake")
fig, axes = plt.subplots(1, 2, figsize=(17, 4.5))
pp.plot_map(soc.fco2.count("time").where(lambda c: c > 0).rename("count").assign_attrs(long_name="months with data", units="-"), ax=axes[0],
            cmap="viridis", title="SOCAT coverage (number of months)")
pp.plot_map((flux * 12.011 * pp.carbon.SECONDS_PER_YEAR).assign_attrs(units="gC m⁻² yr⁻¹", long_name="CO2 flux"),
            ax=axes[1], cmap="RdBu_r", vmin=-20, vmax=20, title="Air–sea CO2 flux (positive into the ocean)");
""")
md(r"""
For PISCES, compare the model surface pCO2 converted to fugacity (`pp.fco2_from_pco2(pco2, sst)`) with SOCAT fCO2
where SOCAT has data, and the model flux `Cflx` (mol m⁻² s⁻¹, positive into the ocean) with flux products.
GLODAP bottle data are compared **at the sample positions**: `sample_model_at` picks the nearest model cell,
interpolates in depth and uses the sample month of a model climatology.
""")
code(r"""
gl = pp.open_glodap(GLODAP, variables=("nitrate", "oxygen", "tco2"))      # WOCE flag 2 only
model_no3 = pp.climatology(pp.to_obs_units(ds["NO3"], "NO3"))             # monthly climatology, µmol/kg
m_at = pp.sample_model_at(model_no3, grid, gl.lon, gl.lat, gl.depth, time=gl.time)
ok = np.isfinite(m_at) & np.isfinite(gl.nitrate)
print(pp.taylor_stats(m_at.where(ok), gl.nitrate.where(ok), weights=None, dims=("sample",)).to_pandas().round(3).to_dict())

fig, axes = plt.subplots(1, 3, figsize=(21, 5))
axes[0].hexbin(gl.nitrate.where(ok), m_at.where(ok), gridsize=60, mincnt=1, bins="log", cmap="viridis")
axes[0].plot([0, 45], [0, 45], "k--", lw=0.8); axes[0].set_xlabel("GLODAP NO3 [µmol/kg]"); axes[0].set_ylabel("model NO3")
axes[0].set_title("Model vs GLODAP bottles")
grd = pp.glodap_to_grid(gl, "nitrate", dlon=2, dlat=2)
pp.plot_map(grd.sel(depth=1000, method="nearest"), ax=axes[1], title="GLODAP NO3 binned at 1000 m (2°)")
axes[2].scatter(gl.lat.where(ok), gl.depth.where(ok), c=(m_at - gl.nitrate).where(ok), s=2, cmap="RdBu_r",
                vmin=-5, vmax=5)
axes[2].set_ylim(5000, 0); axes[2].set_xlabel("Latitude"); axes[2].set_ylabel("Depth [m]")
axes[2].set_title("Model − GLODAP at the samples");
""")
md(r"""
### GLODAPv2.2016b mapped climatology in model units

The mapped climatology (Lauvset et al. 2016; 1°, 33 depth surfaces) gives TCO2 and pH normalised to 2002,
pre-industrial TCO2 (`PI_TCO2`), anthropogenic carbon (`Cant`), alkalinity, nutrients, oxygen, Ω aragonite and calcite.
`glodap_mapped_in_model_units` converts every concentration from µmol/kg to mol/L (TAlk to eq/L) with the in-situ
density of each cell computed from the GLODAP temperature and salinity, keeps pH, Ω, T and S unchanged and adds
`density`. The result is saved in `data/derived` at the first call and read back afterwards.
""")
code(r"""
gmol = pp.glodap_mapped_in_model_units(GLODAP_MAPPED_DIR)      # computed once, then read from data/derived
gmol2 = pp.glodap_mapped_in_model_units(GLODAP_MAPPED_DIR)     # read from the cache
print({v: gmol[v].attrs["units"] for v in ("TCO2", "PI_TCO2", "Cant", "TAlk", "NO3", "oxygen", "OmegaA", "density")})
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
pp.plot_zonal_mean((gmol.Cant * 1e6).mean("lon").assign_attrs(long_name="Cant", units="µmol/L"), ax=axes[0],
                   cmap="viridis", depth_max=3000, title="Anthropogenic carbon (2002), zonal mean")
pp.plot_zonal_mean((gmol.density / 1025 - 1).mean("lon").assign_attrs(long_name="ρ/1025 − 1", units=""),
                   ax=axes[1], cmap="magma", title="In-situ density relative to 1025 kg/m³");
""")

md(r"""
## 14d. Sea-ice area and extent compared with the NSIDC Sea Ice Index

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
ice = pp.open_nemo(ICEMOD, grid=grid)
conc = ice[pp.seaice.find_concentration(ice)]
si_model = pp.sea_ice_area_extent(conc, grid)            # Dataset: area, extent (hemisphere, time)
si_obs = pp.load_nsidc(NSIDC_DIR)                        # extent, area (monthly), extent_daily
cmp_ext = pp.compare_sea_ice(si_model, si_obs, "extent")
cmp_area = pp.compare_sea_ice(si_model, si_obs, "area")
print("common period:", cmp_ext.attrs["period"])
xr.concat([cmp_ext, cmp_area], dim="variable").assign_coords(variable=["extent", "area"]).to_dataframe().round(2).T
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
## 14e. Sea-ice concentration maps: NSIDC-0051

NSIDC-0051 v2 (DiGirolamo et al. 2022, doi:10.5067/MPYG15WAA4WX) gives daily and monthly passive-microwave
sea-ice concentration on 25 km polar stereographic grids (EPSG:3411 north, 3412 south), from 26 October 1978 to
31 December 2025 (NSIDC-0803 continues it). It is the map product behind the Sea Ice Index.

* **Download** (free NASA Earthdata account, `pip install earthaccess`): `pp.download_nsidc0051()` fetches the
  monthly maps of both hemispheres into `data/obs/nsidc0051/<hemisphere>/<frequency>/` (about 70 MB), once;
  `frequency="daily"` for daily maps. Also available as `download_observations(nsidc0051=True)`.
* **Reading**: `open_nsidc0051` decodes the one-byte values (0–250 → 0–1) and the flags (pole hole, coast, land),
  and adds true cell areas and lon/lat. `monthly_means=True` averages daily maps while reading.
* **Climatology**: `nsidc0051_climatology` gives, for each month, the mean, std (or any statistic) of the
  concentration, the frequency of ice presence (≥ 15 %) and the number of valid years.
  `examples/nsidc0051_climatology.py` builds and saves them (default 1991–2020).
* **Model comparison**: `model_on_nsidc0051` puts the model concentration on the observation grid.

Here the maps are synthetic, in the NSIDC-0051 format, over the model period.
""")
code(r"""
# pp.download_nsidc0051(start="1995-01-01", end="2004-12-31")   # real data: once, needs an Earthdata login
obs_n = pp.open_nsidc0051(os.path.join(N51_DIR, "north", "monthly"), "north", start="1995", end="2004-12",
                          pole_hole="ice")
clim_n = pp.nsidc0051_climatology(obs_n, period=(1995, 2004), stats=("mean", "std"))
print(clim_n)
# model climatology on the NSIDC grid, and the bias
model_n = pp.model_on_nsidc0051(pp.climatology(conc.sel(time=slice("1995", "2004"))), grid, obs_n)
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
## 14f. Mixed-layer depth compared with observed climatologies

Two atlases (downloaded with `download_observations(mld=True)` into `data/obs/mld`):
**de Boyer Montégut (2023)** (SEANOE, doi:10.17882/91774; σ0 threshold 0.03 kg/m³ from 10 m, Argo + WOD 1970–2021,
1°, monthly) and **Sallée et al. (2021)** (Zenodo, doi:10.5281/zenodo.5776180; climatology 1970–2018, MATLAB file
read automatically). The model MLD is `mldr10_3` (same criterion, preferred by `find_model_mld`) or computed from T/S
with `mixed_layer_depth`. `compare_mld` regrids the model monthly climatology onto each atlas grid and gives
area-weighted statistics for all months, the deepest (winter) and shallowest (summer) month and each season.
`examples/mld_evaluation.py` runs the whole evaluation from the command line. Here the atlases are synthetic files in
the real formats.
""")
code(r"""
atl = {"de Boyer Montégut": pp.open_mld_deboyer(MLD_DEBOYER), "Sallée et al.": pp.open_mld_sallee(MLD_SALLEE)}
mld_name = pp.find_model_mld(T)
on_atl, mld_stats = pp.compare_mld(T[mld_name], grid, atl)
mld_stats.to_dataframe()[["model_mean", "obs_mean", "bias", "rmse", "corr", "corr_log", "ratio_median"]].round(2)
""")
code(r"""
fig, axes = pp.plot_mld_maps(on_atl["de Boyer Montégut"], atl["de Boyer Montégut"], atlas_label="de Boyer Montégut")
""")
code(r"""
fig, ax = pp.plot_mld_zonal(on_atl, atl)
fig, axes = pp.plot_mld_seasonal(on_atl, atl)
# MLD from the model T/S with the atlas criterion (sigma0 + 0.03 kg/m3 from 10 m)
mld_ts = pp.mixed_layer_depth(T.votemper.isel(time=slice(0, 12)), T.vosaline.isel(time=slice(0, 12)),
                              threshold=0.03, ref_depth=10, bottom=grid.bathymetry)
print(mld_ts.attrs["long_name"], float(mld_ts.median()))
""")

md(r"""
## 14g. Surface pCO2 and air–sea CO2 fluxes: Chau et al. (2022)

The CMEMS-LSCE-FFNN product (Chau et al. 2022; Copernicus Marine `MULTIOBS_GLO_BGC_CARBON_SURFACE_MYNRT_015_008`,
doi:10.48670/moi-00047): monthly 0.25° surface pCO2 (µatm) and air–sea CO2 flux (mol C m⁻² yr⁻¹, positive into the
ocean) from 1985, plus pH, TA, DIC and Ω, with uncertainties. `download_chau2022()` gets it with the Copernicus Marine
toolbox; `open_chau2022(coarsen=4)` joins the multi-year and near-real-time datasets at 1°. `to_chau_units` puts the
model on the same units and sign, `co2_flux_budget` integrates the fluxes (PgC/yr) globally, by latitude band or in any
regions, and `compare_surface_carbon` compares the fields on the product grid. Here the product is synthetic.
""")
code(r"""
# pp.cmems_login(); pp.download_chau2022()                   # real data: once
obs_c = pp.open_chau2022(CHAU_DIR, coarsen=2)                # 2° here (the real product: coarsen=4 for 1°)
diad = pp.open_nemo(DIAD, grid=grid)
flux = pp.to_chau_units(diad[pp.find_model_carbon(diad, "fgco2")], "fgco2")   # mol/m2/s -> mol C m-2 yr-1
pco2 = pp.to_chau_units(diad[pp.find_model_carbon(diad, "spco2")], "spco2")
bm, bo = pp.co2_flux_budget(flux, grid), pp.co2_flux_budget(obs_c.fgco2)
print("mean sink (PgC/yr):", bm.flux.mean("time").round(2).to_pandas().to_dict(), "| product:",
      bo.flux.mean("time").round(2).to_pandas().to_dict())
fig, axes = pp.plot_co2_flux_budget(bm, bo)
""")
code(r"""
on_c, st_c = pp.compare_surface_carbon(pco2, grid, obs_c.spco2)
print(st_c.attrs["months"]); print(st_c.to_dataframe().round(3))
fig, axes = pp.plot_comparison(on_c.mean("time"), obs_c.spco2.mean("time"), cmap="RdYlBu_r",
                               titles=("model pCO2", "Chau et al. (2022)", "model − product"), cbar_label="µatm")
# per RECCAP2 basin
print(pp.co2_flux_budget(flux, grid, regions=masks["open_ocean"]).flux.mean("time").round(3).to_pandas())
""")

md(r"""
## 14h. Match-ups with scattered observations

`matchup` pairs every observation (lon, lat, depth, time) with the model: nearest wet model cell (k-d tree, built once
per grid), linear interpolation between the model levels around the observation depth, nearest model time step (or
the month of a climatology). It rejects points too far from the ocean, below the model sea floor or outside the
model period, and gives the reason. It reads each model time step once (only the needed columns for lazy data):
about 1.5 s for a million observations on ORCA2. `matchup_stats` gives N, Pearson r and p-value, Spearman ρ and p-value,
bias, RMSE, the std ratio and OLS / reduced-major-axis regressions, in linear or log10 space; `plot_matchup` draws them.
`examples/matchup_analysis.py` does the same from a CSV/Parquet/netCDF table of observations.
""")
code(r"""
bottles = pd.DataFrame({"lon": gl.lon.values, "lat": gl.lat.values, "depth": gl.depth.values,
                        "time": gl.time.values, "no3": gl.nitrate.values}).dropna()
# the bottles span 1972-2023 but the run 1995-2004: with the time series (no3) most would be rejected as
# "no model time"; with the monthly climatology (model_no3, section 14c) each bottle uses its month
print("time series:", pp.matchup(no3, grid, "lon", "lat", "depth", "time", obs="no3", data=bottles).attrs["n_matched"])
mu = pp.matchup(model_no3, grid, "lon", "lat", "depth", "time", obs="no3", data=bottles)   # µmol/kg
print(mu.attrs["n_matched"], "of", mu.attrs["n_input"], "matched; rejected:",
      mu.loc[mu.reason != "", "reason"].value_counts().to_dict())
mu[["lon", "lat", "depth", "time", "obs", "model", "dist_km", "model_month"]].head()
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
pp.plot_matchup(mu, ax=axes[0], color_by="depth", title="NO3 match-ups (linear)",
                label_obs="GLODAP NO3", label_model="model NO3")
pp.plot_matchup(mu, log=True, ax=axes[1], color_by="depth", title="log10-log10")
pd.DataFrame({"linear": pp.matchup_stats(mu), "log10": pp.matchup_stats(mu, log=True)}).round(4)
""")
code(r"""
# one match-up per model cell, level and month (densely sampled cells no longer dominate the statistics)
mu_cell = pp.matchup(model_no3, grid, "lon", "lat", "depth", "time", obs="no3", data=bottles, aggregate="cell")
print(len(mu), "->", len(mu_cell), "match-ups;", pp.matchup_stats(mu_cell)["pearson_r"])
""")

md(r"""
## 14b. Currents on the C-grid (U/V points) compared with altimetry

NEMO writes `u` at U points along the grid **i** axis and `v` at V points along the grid **j** axis. On the ORCA
grid these axes are rotated with respect to east/north (strongly so in the tripolar cap). `open_nemo` detects
grid_U / grid_V files (from `depthu`/`depthv`, the file name or `nav_lon`) and attaches the U/V positions and masks.
`geo_currents` averages the wet faces onto T points and rotates the vectors to east/north using the local
grid directions. Altimetry gives **geostrophic** currents (CMEMS/DUACS `ugos`/`vgos`), so the like-for-like model
quantity is `geostrophic_from_ssh` (from the model SSH on the native grid, masked within 5° of the equator);
the model total surface current also contains Ekman flow. On the synthetic case the model has a different
(and, at 2°, much weaker) eddy field than the "observations", as a real coarse model would.
""")
code(r"""
U = pp.open_nemo(GRIDU, grid=grid)
V = pp.open_nemo(GRIDV, grid=grid)
eta = pp.open_nemo(SSH, grid=grid)
uvar = next(v for v in ("vozocrtx", "uo", "uoce") if v in U)
vvar = next(v for v in ("vomecrty", "vo", "voce") if v in V)
svar = next(v for v in ("sossheig", "zos", "ssh") if v in eta)
print(U[uvar].attrs["grid_point"], V[vvar].attrs["grid_point"], "| U lon = glamu:", bool(np.allclose(U.lon, grid.ds.lon_u)))

cur = pp.geo_currents(U[uvar].isel(depth=0), V[vvar].isel(depth=0), grid)   # total surface current, east/north at T
geo = pp.geostrophic_from_ssh(eta[svar], grid)                               # model geostrophic current
alt = pp.open_altimetry(ALTIMETRY, monthly=True)                             # u, v, speed, direction, adt, sla...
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
geo_o = pp.regrid_vectors(geo, grid, alt, regridder=rg_alt)
cur_o = pp.regrid_vectors(cur, grid, alt, regridder=rg_alt)
vs = xr.concat([pp.vector_stats(geo_o, alt), pp.vector_stats(cur_o, alt),
                pp.vector_stats(geo_o.mean("time"), alt.mean("time"))], dim="case").assign_coords(
    case=["geostrophic, monthly", "total surface, monthly", "geostrophic, time mean"])
vs.to_dataframe().round(3)
""")
md(r"""
`vcorr` is the magnitude of the complex vector correlation (Kundu 1976, rotation-invariant) and `veering` its
phase (mean rotation from observed to model vectors, degrees); `rmsvd` is the RMS vector difference. Kinetic energy
and component-wise skill:
""")
code(r"""
ke_m, ke_o = pp.kinetic_energy(geo_o), pp.kinetic_energy(alt)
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
fig, ax = plt.subplots(1, 2, figsize=(20, 7))
pp.taylor_diagram({"geostrophic": {"u": geo_o.u, "v": geo_o.v, "speed": geo_o.speed},
                   "total surface": {"u": cur_o.u, "v": cur_o.v, "speed": cur_o.speed}},
                  {"u": alt.u, "v": alt.v, "speed": alt.speed}, ax=ax[0], title="Surface currents vs altimetry")
cs = pp.benchmark({"geostrophic": {"u": geo_o.u, "v": geo_o.v, "speed": geo_o.speed},
                   "total surface": {"u": cur_o.u, "v": cur_o.v, "speed": cur_o.speed}},
                  {"u": alt.u, "v": alt.v, "speed": alt.speed}, modes=("space", "time_local", "spacetime"),
                  metrics=("corr", "std_n", "nrmse"))
pp.plot_benchmark(cs, ax=ax[1], title="Currents benchmark");
""")

md(r"""
## 15. Composing figures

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
pp.taylor_diagram({"Model A": A, "Model B": B}, refs, ax=axd["taylor"], legend=False, title="e) Taylor")
pp.plot_hovmoller(pp.hovmoller(no3, grid, region=natl), ax=axd["hov"], depth_max=500, title="f) Hovmöller")
fig.tight_layout()
""")

md(r"""
## 16. Large datasets (ORCA1 / ORCA025, long runs)

* `pp.open_nemo(files, grid=grid)` opens many (or large) files lazily with dask (automatic chunks); all reductions
  (`*_stat`, `RegionMask.stat`, regridding) are dask-aware and run per chunk: call `.compute()` or `.load()` at the end.
* Build a `RegularRegridder` once and reuse it for every variable / time step.
* Rasterise polygon masks once and keep them with `RegionMask.to_netcdf` / `from_netcdf`.
* `benchmark` on full 3-D monthly fields is memory-hungry (model × variable × 12 × 102 levels × 1°): select
  levels or layers (as above), or chunk with dask.
* Currents: rotate to east/north **before** regridding or averaging vectors (`geo_currents` then
  `regrid_vectors`); compare monthly model output with monthly-averaged altimetry
  (`open_altimetry(..., monthly=True)`): daily maps contain more eddy energy.
* Quantiles are the most expensive statistics (~1 s per ORCA025 level and time step for 180 latitude bins).
* Units: PISCES tracers are in mol/L; `pp.to_obs_units` converts to µmol/kg (check whether NO3/PO4 are written in
  carbon units in your version). Integrals of mol/L × m³ need × 1000 to give mol.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
import os
import re as _re

GUARDS = [("HAVE_ALTIMETRY", r"\b(ALTIMETRY|alt)\b", "altimetry (USE_CMEMS = True, section 1b)"),
          ("HAVE_NSIDC0051", r"\b(N51_DIR|obs_n)\b", "NSIDC-0051 maps (USE_EARTHDATA = True, section 1b)"),
          ("HAVE_CHAU", r"\b(CHAU_DIR|obs_c)\b", "Chau et al. (2022) (USE_CMEMS = True, section 1b)")]
for cell in nb.cells:
    if cell.cell_type != "code" or "USE_SYNTHETIC = True" in cell.source or "HAVE_ALTIMETRY =" in cell.source:
        continue
    for flag, pattern, what in GUARDS:
        if _re.search(pattern, cell.source):
            body = "\n".join(("    " + l) if l.strip() else l for l in cell.source.splitlines())
            cell.source = f"if {flag}:\n{body}\nelse:\n    print('skipped: needs {what}')"
            break
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pypisces_tutorial.ipynb"))
print("written pypisces_tutorial.ipynb with", len(cells), "cells")
