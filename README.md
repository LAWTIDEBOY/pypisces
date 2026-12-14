# pypisces

Lightweight Python toolkit to post-process **NEMO-PISCES** outputs directly on the
native curvilinear **ORCA** grid (ORCA2, ORCA1, ORCA025…), built on
numpy / scipy / xarray / matplotlib / cartopy.

* **Grid geometry**: reads `mesh_mask.nc`, removes the periodic halo, keeps true
  cell areas `e1t*e2t`, thicknesses `e3t` (partial steps), 3-D `tmask`, and
  builds a KD-tree on the sphere (dateline, poles and north fold are handled).
* **Diagnostics** (area/volume-weighted, mask-aware): horizontal, volume,
  vertical (per column, over any layer with partial cells), zonal and
  meridional reductions (binned by each cell's own lat/lon), regional masks
  (dateline-crossing boxes, sub-basin files), climatology, anomalies, annual means.
  Every reduction takes **`stat=`**: mean, integral, sum, std, var, rms, min, max,
  median, any quantile, count, area/volume (see below).
* **Sections** along any great-circle polyline (nearest or IDW).
* **Profiles** at a point or averaged over a region; **Hovmöller** depth-time
  and latitude-time diagrams.
* **Regridding** to regular lon/lat grids (reusable weights, land-aware IDW or
  nearest; optional xESMF bilinear/patch), vertical interpolation onto the
  102 **World Ocean Atlas** levels, WOA reader, unit conversion and model-obs
  statistics (bias, RMSE, correlation, std ratio, per depth).
* **Regional masks**: RECCAP2-ocean regions (basins and Fay & McKinley biomes)
  the MEOW coastal ecoregions, the PPOW pelagic provinces, a custom WWF Arctic mask (or any
  gridded mask or polygon file) mapped onto the ORCA grid or a regular grid.
  You can mask data, and get mean profiles, time series and totals for every
  region in one call.
* **TEOS-10 T–S diagrams**: conversion to Absolute Salinity / Conservative
  Temperature with the official GSW toolbox (`gsw`), σ0…σ4 isopycnals,
  freezing lines, scatter (coloured by any variable) or volume-weighted
  water-mass census, several datasets/regions overlaid.
* **Taylor diagrams**: weighted std / correlation / centred RMS statistics for
  one or several models and one or several variables against observations.
* **Polar maps**: `plot_map(..., polar="north"|"south")`, drawn in projected
  coordinates (continuous across the pole and the ORCA north fold).
* **Multi-model benchmark heat maps**: spatial, temporal, local-temporal and
  space-time statistics of several models and variables against one
  observational dataset, as a portrait plot.
* **Currents on the C-grid (U/V points) vs altimetry**: U/V geometry and masks,
  mask-aware averaging to T points, rotation from grid axes to east/north,
  geostrophic currents from the model SSH, altimetry reader (CMEMS/DUACS
  `ugos`/`vgos`...), vector regridding, vector correlation/veering, RMS vector
  difference, MKE/EKE, arrow maps (incl. polar).
* **Plots**: maps (native grid with true cell footprint, or regular grid),
  sections, zonal/meridional means, profiles, Hovmöller, time series,
  model/obs/bias panels.

## Tutorial notebook

`examples/pypisces_tutorial.ipynb` walks through every feature (grid, I/O, maps,
sections, profiles, Hovmöller, zonal/meridional means, statistics, regridding and
WOA comparison, RECCAP2 and MEOW/PPOW regions, TEOS-10 Θ–S_A and Taylor diagrams,
figure composition). It runs out of the box on synthetic ORCA2-like data; set
`USE_SYNTHETIC = False` and fill in your paths to run it on your own simulation.
`examples/build_notebook.py` regenerates it.

## Install

`pip install` does **not** create an environment: it installs into whichever
Python environment is active (your base conda env, system Python…), where it can
upgrade or downgrade packages used by other projects. Install pypisces in a
dedicated environment.

### Recommended: conda environment (one step)

cartopy, shapely, pyproj and netCDF4 rely on compiled libraries (GEOS, PROJ,
HDF5), which conda-forge ships more reliably than pip. The provided
`environment.yml` installs them, the optional extras, Jupyter and pytest, then
pypisces itself in editable mode:

```bash
git clone https://github.com/LAWTIDEBOY/pypisces.git
cd pypisces
conda env create -f environment.yml      # or: mamba env create -f environment.yml
conda activate pypisces
```

Update it after a `git pull` that changes dependencies with
`conda env update -f environment.yml --prune`.

### Manual conda environment

```bash
conda create -n pypisces -c conda-forge python=3.11 \
    numpy pandas scipy xarray netcdf4 matplotlib cartopy "shapely>=2" pyproj gsw
conda activate pypisces
pip install "git+https://github.com/LAWTIDEBOY/pypisces.git"   # or, from a clone: pip install -e .
```

Installing the compiled dependencies with conda **first** means pip finds them
already there and does not pull PyPI builds of the same libraries, the usual
cause of broken cartopy/PROJ installs.

### Plain virtual environment (no conda)

```bash
python -m venv ~/venvs/pypisces
source ~/venvs/pypisces/bin/activate      # Windows: ~/venvs/pypisces/Scripts/activate
pip install -e .
```

### Optional extras

```bash
pip install -e .            # core: numpy pandas scipy xarray netCDF4 matplotlib cartopy shapely pyproj gsw
pip install -e ".[dask]"    # dask + dask.distributed: lazy loading and parallel processing of large datasets
pip install -e ".[cmems]"   # Copernicus Marine toolbox (copernicusmarine)
pip install -e ".[nsidc]"   # NASA earthaccess client for the NSIDC-0051 sea-ice maps
pip install -e ".[gis]"     # geopandas to read shapefiles (e.g. WWF MEOW) / GeoPackages; GeoJSON needs nothing
pip install -e ".[esmf]"    # xESMF bilinear/patch regridding (install esmpy from conda-forge first)
pip install -e ".[test]"    # pytest
```

### Jupyter kernel

To run `examples/pypisces_tutorial.ipynb` from an existing Jupyter install,
register the environment as a kernel:

```bash
conda activate pypisces
python -m ipykernel install --user --name pypisces --display-name "Python (pypisces)"
```

## Data folder

Everything pypisces downloads or generates goes into one data folder, by
default `data/` at the root of the repository (next to `examples/`,
`pypisces/` and `tests/`), so no path has to be given in scripts or notebooks.
It can be moved anywhere, e.g. to a scratch file system (see below).

```
data/
  obs/        pp.download_observations(): woa23/, socat/, glodap/ (+ mapped/), nsidc/, nsidc0051/, mld/, phc/, dfe/,
              cmems/, manifest.json
  masks/      WWF_Arctic.geojson (versioned); RECCAP2 .nc and meow_ppow/ shapefile (downloaded)
  derived/    datasets computed from the observations, kept so they are computed once
              (unit conversions with the seawater density, climatologies...)
  cartopy/    Natural Earth land and coastlines for the maps (pp.download_natural_earth)
  synthetic/  synthetic test case (demo, notebook)
```

First session (files already present are skipped later):

```python
pp.mask_status()                              # what is already in data/masks (no download)
pp.download_masks()                           # only the missing ones: RECCAP2, MEOW/PPOW -> data/masks
pp.download_natural_earth()                   # land and coastlines for the maps -> data/cartopy
pp.download_observations(nsidc=True)          # -> data/obs
pp.open_woa("woa23_n00_01", "n")              # downloaded files by catalogue name
pp.obs_path("glodap_v3_merged")               # path of a downloaded file
pp.reccap2_subregions(target=grid)            # masks from data/masks
pp.wwf_arctic_masks(target=grid)
pp.load_nsidc()
```

**Derived datasets are computed once.** Conversions and climatologies made
from the observations (`pp.glodap_mapped_in_model_units()`,
`pp.woa_in_model_units()`, the Sallée et al. MLD read from MATLAB, the
NSIDC-0051 climatologies of `examples/nsidc0051_climatology.py`) are written
to `data/derived/<name>.nc` and read back by later calls. A file is recomputed
when a source file is newer or the parameters differ (`overwrite=True` forces
it). `pp.cached(name, compute, sources=..., params=...)` does the same for
your own derived fields, and `pp.clear_derived("glodap*")` deletes cached files.

Only the custom Arctic WWF mask (`data/masks/WWF_Arctic.geojson`) is versioned;
the official masks and the observations are downloaded (sources and citations
in `data/masks/README.md`). Every location is defined once in
`pypisces/paths.py` (`pp.obs_path(name)`, `pp.mask_path(name)`); functions
that need a missing mask download it on first use.

### Where the input files are: `pypisces/datasets.yaml`

The standard NEMO output patterns, the locations of the downloaded
observations and the list of what to download are written once in
`pypisces/datasets.yaml`:

```python
model_files = pp.model_files("/scratch/me/run42", config="ORCA1", freq="1m",
                             mesh="/scratch/me/meshes/ORCA1_mesh_mask.nc")   # mesh: default <run>/mesh_mask.nc
model_files["ptrc"]                  # '/scratch/me/run42/ORCA1_1m_*_ptrc_T.nc'  (also mesh, diad, gridT/U/V/W, icemod, ssh)
pp.model_files("/scratch/me/run42/", "", "")["ptrc"]   # '/scratch/me/run42/*ptrc_T.nc': empty config/freq are dropped with their "_"
obs_files = pp.obs_files()           # downloaded observations in <data>/obs
obs_files["woa_n"], obs_files["woa_seasonal"]["n"], obs_files["woa_monthly"]["p"], obs_files["mld_deboyer"]
pp.observation_status()              # every file to download: group, file, "present" / "to download", size
pp.download_observations(**pp.download_settings())   # fetch the missing ones: WOA T, S, O2, NO3, PO4, Si, AOU
                                                     # (annual 00, seasonal 13-16, monthly 01-12), SOCAT, GLODAP...
```

**Known machines.** On `sxioga` and `sxest` (host name detected), `pp.model_files()` without a
run folder uses `/cnrm/ioga/Users/oziell/model_outputs/Arctic_seaice_v1/*` (any file name: `*ptrc_T.nc`,
`*grid_T.nc`...) and the mesh mask `/cnrm/ioga/Users/oziell/mesh_mask_eORCA1.nc`, and the tutorial
notebook switches to this run instead of the synthetic case. `pp.machine_config()` shows the entry used;
the `machines` section of `datasets.yaml` holds them (add your own machines in the user file);
`PYPISCES_MACHINE=<name>` forces an entry and `PYPISCES_MACHINE=none` turns the detection off.

To change a pattern (another file layout), an observation file or the download
list, put only the entries to change in `~/.config/pypisces/datasets.yaml`, or
in the file named by `$PYPISCES_DATASETS`; it is merged over the packaged file.
For example:

```yaml
model:
  ptrc: "{run}/OUTPUTS/{config}_{freq}_*_ptrc_T.nc"
download:
  woa_variables: [t, s, o, n]
```

### Putting the data elsewhere (HPC: scratch or work file systems)

The observations take several GB (more with daily NSIDC-0051 maps), often
too much for a home quota. Move or define the data folder once; every later
session, script, notebook and batch job then uses it:

```bash
pypisces-data                                   # where it is, why, size, free space
pypisces-data --move '$SCRATCH/pypisces_data'   # move what is already downloaded, and remember it
pypisces-data --move '$WORK/pypisces_data' --dry-run   # only show what would be moved
pypisces-data --set '$WORK/pypisces_data'       # remember a folder without moving anything
pypisces-data --reset                           # back to the default (repository data/)
```

or from Python:

```python
pp.move_data_dir("$SCRATCH/pypisces_data")           # move + save the setting
pp.set_data_dir("$WORK/pypisces_data", persist=True)  # save the setting only
pp.set_data_dir("/tmp/test_data")                     # this session only
pp.data_dir_info()
```

* The setting is saved in `~/.config/pypisces/config.json` (a tiny file;
  `PYPISCES_CONFIG=/path/config.json` to keep it elsewhere or share one between
  users). Quote `'$SCRATCH/...'` in the shell: the variable is stored as is and
  expanded at each use, so it follows each user and node. An unset variable is
  an error, never a silent relative path.
* Priority: `pp.set_data_dir(path)` in the session > `PYPISCES_DATA_DIR`
  environment variable (e.g. in a batch script) > saved setting > repository
  `data/` > `~/pypisces_data` (package installed without a clone).
* `move_data_dir` moves file by file and works across file systems. It checks
  the free space first and merges with an existing destination (files already
  there are kept). The versioned files stay in the repository; the Arctic WWF
  mask is still found there whatever the data folder.
* Files are written on the login node when you download: run
  `pp.download_masks()` / `pp.download_observations(...)` once there (compute
  nodes often have no internet access), then use the data from batch jobs.

## Quick start

```python
import pypisces as pp

grid = pp.ORCAGrid.from_meshmask("mesh_mask.nc")          # halo detected automatically
ds   = pp.open_nemo("ORCA2_1m_*_ptrc_T.nc", grid=grid)       # several files: lazy (dask)
no3  = ds.NO3                                             # model units (PISCES: mmol/m3), kept as is
clim = no3.mean("time")

# Maps
pp.plot_map(clim.isel(depth=0), cmap="viridis", title="Surface NO3")
pp.plot_map(pp.vertical_mean(clim, grid, 0, 200), central_longitude=-160)

# Transect (any polyline, can cross the dateline)
sec = pp.section(clim, grid, [(-30, -70), (-30, 65)])
pp.plot_section(sec, x="lat", contours=[5, 10, 20, 30])

# Zonal / meridional means (lat-depth, lon-depth)
atl = grid.region_mask(-70, 20, -40, 70)                  # or grid.load_basins("subbasins.nc")
pp.plot_zonal_mean(pp.zonal_mean(clim, grid, dlat=1, region=atl))
eqpac = grid.region_mask(lon_min=120, lon_max=-70, lat_min=-5, lat_max=5)
pp.plot_meridional_mean(pp.meridional_mean(clim, grid, region=eqpac, lon0=0), depth_max=1000)

# Profiles and Hovmöller
pp.plot_profile([pp.profile(clim, grid, lon=-140, lat=0), pp.profile(clim, grid)],
                labels=["140°W, 0°N", "global mean"])
hov = pp.hovmoller(no3, grid, region=grid.region_mask(-50, -10, 45, 65))
pp.plot_hovmoller(hov, depth_max=500)                     # time vs depth, NO3 as colours
pp.plot_hovmoller(pp.lat_time_hovmoller(no3.isel(depth=0), grid), y="lat")
pp.plot_timeseries(pp.volume_mean(no3, grid, zmin=0, zmax=100))

# Comparison with the World Ocean Atlas
woa   = pp.to_model_units(pp.open_woa("woa23_n00_01", "n"),          # µmol/kg -> mmol/m3, density from WOA T/S
                           temp=pp.open_woa("woa23_t00_01", "t"), sal=pp.open_woa("woa23_s00_01", "s"))
model = pp.regrid_like(clim, grid, woa)                   # horizontal + vertical + WOA mask
stats = pp.compare(model, woa)                            # bias, rmse, corr, std_ratio per depth
pp.plot_comparison(model.sel(depth=0), woa.sel(depth=0))
pp.plot_comparison(model.mean("lon"), woa.mean("lon"))    # zonal-mean model/obs/bias
```

## Large and multi-file datasets (dask)

`open_nemo` opens a glob pattern or a list of files with
`xarray.open_mfdataset`, lazily through dask. Nothing is read until a result is
computed (`.compute()`, `.load()`, a plot), and every diagnostic (horizontal,
volume, vertical, zonal and meridional statistics, quantiles, regions,
regridding) works chunk by chunk, so datasets larger than memory stream through.

```python
client = pp.start_cluster()   # optional, recommended for big jobs: process workers sized from SLURM/PBS

ds = pp.open_nemo("ORCA025_1d_*_ptrc_T.nc", grid=grid, variables=["NO3", "O2"])
o2 = pp.volume_stat(ds.O2, grid, "integral", zmax=1000)      # lazy
o2 = o2.compute()                                             # reads and reduces file by file
```

* **Automatic chunks.** With several files, or one file larger than
  `pp.io.LAZY_THRESHOLD` (512 MB), `chunks="auto"` is used: the time and depth
  dimensions are split into chunks of about `pp.io.AUTO_CHUNK_SIZE` (128 MiB),
  never across files, and each horizontal field stays in one chunk (what the
  horizontal diagnostics and the regridder need). A small single file is opened
  without dask.
* **Explicit chunks** accept the standard names, e.g. `chunks={"time": 12,
  "depth": 25}`, or the file's own (`time_counter`, `deptht`). `chunks={}` gives
  one chunk per file and variable.
* **Overlapping or unsorted files.** Repeated time stamps (two runs or output
  sets covering the same months) are merged into one time step, keeping the
  first valid value of each variable; a time axis out of order (file names that
  do not sort by date) is sorted. `open_nemo` prints a message in both cases.
* **Variables missing from some files.** When a variable is absent from some
  of the joined files (e.g. O2 written only some years, or a pattern that also
  catches another output set), xarray fills its time steps from those files
  with NaN. `open_nemo` prints which variable is missing from how many files.
  `pp.time_has_data(da)` gives the time steps with data (reading only the top
  level), to keep them: `da.isel(time=np.flatnonzero(pp.time_has_data(da)))`.
  Integrals and sums over no valid value are NaN, not 0.
* **Only the needed variables.** `variables=[...]` is applied to each file as it
  is opened. The time bounds are kept until `time_centered` has been used as
  the time axis.
* **Fast joining.** Files are concatenated along time without comparing their
  coordinates or attributes (taken from the first file), the slow part of
  opening many NEMO files.
* **Parallel opening.** With a `dask.distributed` client running, from
  `pp.io.PARALLEL_MIN_FILES` (8) files on, file metadata are read in parallel by
  the workers. Without a client it stays serial: the netCDF4/HDF5 library is not
  thread-safe, and `parallel=True` with the default threaded scheduler can
  crash. Force it with `parallel=True/False`.
* Other `open_mfdataset` arguments pass through (`engine="h5netcdf"`,
  `preprocess=...`).
* Chunk sizes of 50–200 MB work well. A whole ORCA025 3-D field (75 levels) is
  about 440 MB per time step, so automatic chunking splits it over depth;
  ORCA2 monthly files usually fit in one chunk.

## Performance

Measured on an ORCA1-size run (1°, 75 levels, 12 monthly grid_T files, 2 CPUs),
pypisces 0.29 → 0.30:

| step | 0.29 | 0.30 |
|---|---|---|
| MEOW ecoregions, mean of a 4-D field | 13.7 s | 1.1 s |
| zonal mean, 4-D | 5.2 s | 1.5 s |
| volume mean by region, 0–100 m | 2.8 s | 1.3 s |
| horizontal q10/q90, 4-D | out of memory | 6.2 s |
| regridding to 1°, 4-D | 4.3 s | 1.3 s |
| T–S workflow on lazy files | 6.9 s | 4.4 s |
| global map, native grid | 2.0 s | 0.3–0.8 s |
| time mean of a run, 2nd session (`cached_model`) | 7.6 s | 0.03–1.7 s |

What changed and how to use it:

* **Compute once, keep on disk: `pp.cached_model`.** Every `.mean("time")` on
  a lazy run reads all the files again. `pp.cached_model(ds, "mean")` (or
  `"climatology"`, `"annual"`; `years=(2010, 2019)`) computes all the
  variables of `ds` in one pass, saves the result in `data/derived/` and returns
  it in memory; the next session reads that file. It is rebuilt when a run file
  is newer, or when the variables, years or file list change.
* **One pass for several results: `pp.compute_once(a, b, ...)`.** Computes
  lazy results together (shared reads); used by `plot_comparison`,
  `plot_profile`, `plot_timeseries` and `plot_ts`. Same as `dask.compute`, but
  keeps lists and returns xarray objects.
* **Statistics by region / latitude band** use a sparse group matrix and work
  in blocks of rows (`pp.stats.BLOCK_ELEMENTS`), without copying the field.
* **Regridding** applies the interpolation weights as a sparse matrix.
* **Maps.** `plot_map(..., seam="fast")` (default, `MAP_DEFAULTS["seam"]`)
  draws native-grid maps in projected coordinates and leaves the 2–3 cells
  along the map edge blank; `seam="exact"` lets cartopy split those cells (about
  3x slower).
* **Cluster: `pp.start_cluster()`.** dask `LocalCluster` of process workers
  (1 thread each), the number of workers and the memory taken from the SLURM /
  PBS job (`SLURM_CPUS_PER_TASK`, `SLURM_MEM_PER_NODE`, `NCPUS`...), the cgroup
  or the machine (`pp.job_resources()`); spills to `$TMPDIR`; becomes the
  default scheduler, so `open_nemo` reads files in parallel. `pp.stop_cluster()`.
* **Benchmark on your run: `examples/benchmark.py`.** Times each main
  diagnostic on your mesh and files:

  ```bash
  python examples/benchmark.py --mesh mesh_mask.nc --files "/path/run/*_1m_*grid_T.nc" --years 2010-2014 --cluster --csv timings.csv
  python examples/benchmark.py --synthetic      # ORCA1-size synthetic run, no data needed
  ```

  `--meow shapefile` adds the MEOW statistics, `--quantiles` the weighted
  quantiles (slow, not timed by default), `--chunks time=1` tests other
  chunks, `--only regrid,ts` runs some steps.
* **Notebook fast mode.** The tutorial computes the model time means once
  (`YEARS`, `CACHE` at the top of section 3) and reuses them everywhere.

## Statistics: `stat=`

Every reduction has a `*_stat` version taking `stat` (a name or a list; a list
returns a Dataset with one variable per statistic). The `*_mean` functions are
shortcuts.

| `stat` | meaning (w = cell area, volume or thickness) | units |
|---|---|---|
| `"mean"` | weighted mean Σwx/Σw | x |
| `"integral"` | weighted sum Σwx (area/volume/depth integral) | x·m² / m³ / m |
| `"sum"` | plain sum of the values | x |
| `"std"`, `"var"` | weighted standard deviation / variance (population, ddof=0) | x, x² |
| `"rms"` | weighted root mean square | x |
| `"min"`, `"max"` | extremes over the valid cells | x |
| `"median"`, `"q10"`, `"q90"`, `"q2.5"`… | weighted quantiles (interpolated between weighted mid-points; = numpy "hazen" for equal weights) | x |
| `"count"` | number of valid cells | 1 |
| `"weight"` | area/volume/thickness of the valid cells | m² / m³ / m |

| function | reduces over | result dims |
|---|---|---|
| `horizontal_stat(da, grid, stat, region=)` | y, x (area weights) | (time, depth) |
| `volume_stat(da, grid, stat, region=, zmin=, zmax=)` | depth, y, x (volume weights) | (time) |
| `vertical_stat(da, grid, stat, zmin=, zmax=)` | depth per column (thickness weights) | (time, y, x) |
| `zonal_stat(da, grid, stat, dlat=, region=)` | latitude bands | (time, depth, lat) |
| `meridional_stat(da, grid, stat, dlon=, region=)` | longitude bands | (time, depth, lon) |
| `RegionMask.stat(da, grid, stat, kind="area"/"volume")` | each region, single pass | (region, time, depth) |
| `profile(..., stat=)`, `hovmoller(..., stat=)`, `lat_time_hovmoller(..., stat=)` | as above | |
| `time_stat(da, stat, dim="time")`, `climatology(da, freq, stat)` | time (unweighted) | |

```python
pp.horizontal_stat(clim, grid, ["mean", "std", "q10", "q90"], region=eqpac)   # Dataset of profiles
pp.zonal_stat(clim, grid, "std", dlat=2)                    # lat-depth std
pp.vertical_stat(chl, grid, "max", zmax=300)                # subsurface maximum map
pp.vertical_stat(pp.to_mol_m3(no3), grid, "integral", zmax=200)   # mol/m2, whatever the file units
pp.volume_stat(pp.to_mol_m3(ds.O2), grid, "integral")             # global O2 inventory, mol
pp.meridional_stat(clim, grid, "median", region=eqpac, lon0=0)
pp.climatology(no3, stat=["mean", "std"])                   # seasonal cycle and interannual spread
pp.horizontal_stat(woa, None, ["mean", "std"])              # regular grid: grid=None (cos-lat areas)

s = sub.stat(clim, grid, ["median", "q10", "q90"])          # every RECCAP2 biome at once
pp.plot_profile(s["median"].sel(region="Pacific/PEQU-E"),
                envelopes=[(s["q10"].sel(region="Pacific/PEQU-E"), s["q90"].sel(region="Pacific/PEQU-E"))])
oo.stat(ds.O2, grid, "integral", kind="volume", zmax=1000)  # O2 inventory 0-1000 m per basin
```

Land, NaN and zero-weight cells (outside the region or depth layer) are
ignored. Partial cells at `zmin`/`zmax` count with their overlap thickness (for
min/max/quantiles a cell is in if it overlaps the layer). Quantiles loop over
time steps and levels: about 1 s per ORCA025 level for 180 latitude bins.

## Observational data: download once

```python
obs = pp.download_observations(                               # -> data/obs/
        woa_variables=("t", "s", "o", "n", "p", "i"),     # WOA23 temperature, salinity, O2, NO3, PO4, Si
        woa_periods=("annual", "monthly"), woa_resolution="1.00",
        socat=("yearly", "monthly"),                        # SOCAT v2026 gridded fCO2
        glodap=True, glodap_mapped=True,                    # GLODAPv3 bottles (+ GLODAPv2.2016b mapped)
        nsidc=True,                                         # NSIDC sea-ice extent/area (Arctic, Antarctic)
        mld=True,                                           # MLD atlases (de Boyer Montégut, Sallée et al.)
        phc=True, dfe=True,                                 # PHC3.0 T/S (annual, seasonal); dissolved iron (Huang et al. 2022)
        nsidc0051=True,                                     # NSIDC-0051 sea-ice maps (Earthdata login)
        chau2022=True,                                      # Chau et al. (2022) pCO2 and CO2 fluxes (Copernicus Marine)
        cmems=[pp.cmems.ALTIMETRY_MONTHLY_REQUEST])         # Copernicus Marine (after pp.cmems_login())
woa_no3 = pp.open_woa("woa23_n00_01", "n")                 # catalogue name, or obs["woa23_n00_01"]
```

| source | URL / access | content |
|---|---|---|
| WOA23 | `ncei.noaa.gov/data/oceans/woa/WOA23/DATA/<var>/netcdf/<decade>/<res>/woa23_<decade>_<v><period>_<grid>.nc` | T, S (`decav`), O2, O2sat, AOU, NO3, PO4, Si (`all`); annual `00`, monthly `01–12`, seasonal `13–16`; 5°, 1°, 0.25° |
| SOCAT v2026 | `socat.info/gridded_{yearly,monthly,decadal}_nc_ncei_v26` (NCEI 0315110) | gridded surface fCO2, 1° |
| GLODAPv3 | `ncei.noaa.gov/data/oceans/ncei/ocads/data/0315582/GLODAPv3_Merged_Master_File.nc` | merged bottle data product (~1.5 M samples, 1972–2023) |
| GLODAPv2.2016b mapped | NOAA NCEI archive `0162565/.../GLODAPv2.2016b_MappedClimatologies.tar.gz`, GEOMAR mirror (`glodap_mapped_source="erddap"`: EMODnet ERDDAP) | 1° climatology, 33 depth surfaces, all variables (optional) |
| Chau et al. (2022) | Copernicus Marine `MULTIOBS_GLO_BGC_CARBON_SURFACE_MYNRT_015_008` (doi:10.48670/moi-00047): `cmems_obs-mob_glo_bgc-car_{my,nrt}_irr-i` | monthly surface pCO2, air-sea CO2 flux, pH, TA, DIC, Ω, 0.25°, 1985– |
| MLD de Boyer Montégut | SEANOE `seanoe.org/data/00806/91774` (v2023, v2022) | monthly MLD, 0.03 kg/m³ from 10 m, 1° |
| MLD Sallée et al. (2021) | Zenodo record 5776180: `GlobalML_Climato_1970_2018.mat` and `GlobalML_Trend_1970_2018.mat` (both by default) | MLD climatology 1970–2018 (`MLClimato.ML_depth`, 0.5°) and trends (`MLtrend.ML_depth_trend`), MATLAB |
| NSIDC Sea Ice Index v4 | `noaadata.apps.nsidc.org/NOAA/G02135/{north,south}/{daily,monthly}/data/` | daily extent, monthly extent and area (CSV) |
| PHC3.0 | `psc.apl.washington.edu/nonwp_projects/PHC/Data3/phc3.0_{annual,seasonal}.nc` | T and S with a high-quality Arctic, 1°, 33 WOA levels; annual, winter (MAM) and summer (JAS) |
| Dissolved iron, Huang et al. (2022) | Zenodo record 6994318, `Monthly_dFe_V2.nc` (version 2) | monthly dFe (random forest), 31 depths, nmol/L, + annual mean |
| Copernicus Marine | `copernicusmarine` toolbox | any dataset, e.g. DUACS altimetry (`pp.cmems.ALTIMETRY_MONTHLY`) |

* Files go into one directory with `manifest.json` (URL, bytes, SHA-256, date, citation).
  **Every file is checked first and downloaded only if it is not already there**
  (`overwrite=True` to download again). Interrupted transfers resume (HTTP
  Range), and zip/gzip/tar archives are unpacked. A web page served instead of
  data (moved URL, login) is detected and reported. Failures don't stop the
  other downloads and are listed in `obs["_failed"]`; run again to retry.
* **Certificates are not checked** (like `wget --no-check-certificate`).
  On HPC machines, institutional proxies and incomplete certificate stores
  otherwise make downloads fail or fill the output with warnings. To check
  them, use `download_observations(..., check_certificate=True)`,
  `pp.observations.CHECK_CERTIFICATE = True`, the environment variable
  `PYPISCES_CHECK_CERTIFICATE=1`, or `--check-certificate` in the example
  scripts; a download that then fails is retried once without the check, with
  a warning (HTTP 401/403/404 are not retried). This applies to every download
  made by pypisces (observations, masks, Natural Earth); the Copernicus Marine
  and NASA clients use their own settings.
* `pp.observation_catalog(...)` lists the files without downloading.
  `dry_run=True` prints the plan. `sources=[pp.ObsSource(name, url, filename)]`
  adds any other file.
* **Copernicus Marine** (`pip install copernicusmarine`, free account):
  `pp.cmems_login()` once, then `pp.cmems_subset(dataset_id, variables,
  start_datetime, end_datetime, bbox=..., depth=...)` (skips existing files),
  `pp.cmems_open(...)` (lazy, no download), `pp.cmems_get(...)` (original
  files), `pp.cmems_find("duacs", "l4")` (search dataset IDs).
* Cite the data sources (the citation strings are in the manifest).

### SOCAT, CO2 fluxes and GLODAP

```python
soc = pp.open_socat("socat_v2026_monthly")                # lat/lon/time, fco2 (µatm)
fco2_model = pp.fco2_from_pco2(pco2_model, sst)          # PISCES/CMIP pCO2 -> fugacity (Weiss 1974)
flux = pp.co2_flux(fco2_sea, fco2_air, sst, sss, wind, sign="uptake")   # Wanninkhof (2014), mol m-2 s-1
gl = pp.open_glodap("glodap_v3_merged")                   # samples, WOCE flag 2 only
m = pp.sample_model_at(pp.climatology(dic_umolkg), grid, gl.lon, gl.lat, gl.depth, time=gl.time)
pp.taylor_stats(m, gl.tco2, weights=None, dims=("sample",))
grd = pp.glodap_to_grid(gl, "tco2", dlon=1, dlat=1)     # bin means on WOA levels
```

SOCAT gives the seawater **fugacity** fCO2, not fluxes. `co2_flux` applies the
bulk formula F = k660 (Sc/660)^−½ K0 ΔfCO2, using the Wanninkhof (2014)
transfer velocity and Schmidt number and the Weiss (1974) solubility.
`fco2_from_pco2` applies the ~0.3 % virial correction. GLODAP is point data:
compare the model at the sample positions and dates (nearest wet cell, depth
interpolation, model month of the same year) rather than regridding. SOCAT
gridded fCO2 is compared the same way: `pp.points_from_grid(soc.fco2)` turns
every cell-month with data into a point for `matchup`.
`open_glodap` strips the version prefix (`G2…`, `G3…`) and applies the WOCE
flags (`secondary_qc=True` for the secondary-QC flag). `to_model_units`
converts the bottle values (µmol/kg) to the model units, with the density of
each sample when `temperature` and `salinity` are given.

### GLODAPv2.2016b mapped climatology in model units

The GLODAPv2.2016b mapped climatology (Lauvset et al. 2016, 1°, 33 depth
surfaces) holds TCO2 and pH normalised to 2002, pre-industrial TCO2
(`PI_TCO2`), anthropogenic carbon (`Cant`, 2002), alkalinity, nitrate,
phosphate, silicate, oxygen, Ω aragonite and calcite, temperature and salinity.
All of it can be converted to the PISCES units with the seawater density of
each cell, computed (TEOS-10) from the GLODAP temperature and salinity:

```python
pp.download_observations(glodap_mapped=True)              # official archive (~213 MB), once
gm = pp.open_glodap_mapped()                              # µmol/kg, Dataset (depth, lat, lon)
gmol = pp.glodap_mapped_in_model_units()                  # mmol/m3 (TAlk meq/m3); first call computes and saves
gmol.TCO2, gmol.Cant, gmol.PI_TCO2, gmol.NO3, gmol.oxygen, gmol.density   # next calls read data/derived/
model_dic = pp.regrid_like(ds.DIC.mean("time"), grid, gmol.TCO2)          # compare in mmol/m3
pp.glodap_mapped_in_model_units(units="mol/L")                            # other model units (cached separately)
pp.glodap_mapped_in_model_units(density_kind="potential", errors=True)    # options (cached separately)
```

* Concentrations (TCO2, PI_TCO2, Cant, TAlk, NO3, PO4, silicate, oxygen, and
  their `_error` fields with `errors=True`) are multiplied by ρ × 10⁻³
  (µmol/kg × kg/m³ → mmol/m³; ρ × 10⁻⁹ for `units="mol/L"`). pH, Ω, temperature and salinity are kept as they
  are, and `density` (kg/m³) is added.
* ρ is the in-situ density by default (S_A, Θ and the pressure of each depth
  surface): the volume concentration a model holds at that depth. It is about
  2 % larger than 1025 kg/m³ at 4000 m. `density_kind="potential"` uses
  ρ(S_A, Θ, 0) instead. GLODAP temperature is taken as in-situ temperature
  (`temp_kind=` to change it).
* WOA fields get the same treatment: `pp.woa_in_model_units("n", "00", "01")`
  (cached), or `pp.to_model_units(no3, temp=t_an, sal=s_an)` for any field.
  In the other direction, `pp.to_obs_units(ds.NO3, temp=T[tn], sal=T[sn])`
  with `tn, sn = pp.find_model_ts(T)` converts the model with its own density.

### Surface pCO2 and air-sea CO2 fluxes: Chau et al. (2022)

The CMEMS-LSCE-FFNN reconstruction (Chau et al. 2022, Biogeosciences 19,
1087–1109; Copernicus Marine product
`MULTIOBS_GLO_BGC_CARBON_SURFACE_MYNRT_015_008`, doi:10.48670/moi-00047) maps the
SOCAT fCO2 with neural networks. It provides monthly, 0.25°, global
coastal + open ocean fields from 1985: `spco2` (µatm), `fgco2` (mol C m⁻² yr⁻¹,
**positive into the ocean**, already scaled by the ice-free fraction, no
riverine correction), `ph`, `talk`, `tco2`, `omega_ar`, `omega_ca`, each with
`<name>_uncertainty`.

```python
pp.cmems_login()                                          # once (free Copernicus Marine account)
pp.download_chau2022()                                    # spco2, fgco2 + uncertainties, multi-year + NRT
pp.download_chau2022(variables="all", datasets="my")      # the 7 variables
obs = pp.open_chau2022(coarsen=4)                         # one monthly series, 0.25° -> 1° (area-weighted)
diad = pp.open_nemo("ORCA2_1m_*_diad_T.nc", grid=grid)
flux = pp.to_chau_units(diad[pp.find_model_carbon(diad, "fgco2")], "fgco2")   # e.g. Cflx mol/m2/s -> mol C m-2 yr-1
pco2 = pp.to_chau_units(diad[pp.find_model_carbon(diad, "spco2")], "spco2")   # Pa -> µatm if needed
bm, bo = pp.co2_flux_budget(flux, grid), pp.co2_flux_budget(obs.fgco2)        # PgC/yr: global, >30°N, tropics, <30°S
pp.co2_flux_budget(flux, grid, regions=pp.reccap2_masks(target=grid)["open_ocean"])   # per RECCAP2 basin
pp.plot_co2_flux_budget(bm, bo)                           # annual series and seasonal cycle per region
on_obs, stats = pp.compare_surface_carbon(pco2, grid, obs.spco2)   # space / seasonal / interannual statistics
pp.plot_comparison(on_obs.mean("time"), obs.spco2.mean("time"))
```

* **Download** needs `pip install copernicusmarine` and `pp.cmems_login()`
  once. Files go to `data/obs/cmems/chau2022` and are not downloaded again.
  `open_chau2022` joins the multi-year and near-real-time datasets, keeping
  the multi-year values where they overlap.
* **Units and sign.** `to_chau_units` converts model pCO2 (Pa, atm → µatm)
  and fluxes (kg C m⁻² s⁻¹ as CMIP `fgco2`, mol m⁻² s⁻¹, mmol m⁻² d⁻¹,
  g C m⁻² yr⁻¹ → mol C m⁻² yr⁻¹). `positive="out_of_ocean"` flips an
  outgassing-positive flux. PISCES `Cflx` is the downward minus the upward flux
  in the versions I know (`p4zflx.F90`), but check yours.
* **Budgets** (`co2_flux_budget`) integrate with true cell areas: ORCA areas
  for the model, spherical cell areas for the product. Missing values count as
  zero.
* **Comparison** (`compare_surface_carbon`) regrids the model monthly series
  onto the product grid over the common months. It reports bias, RMSE,
  correlation and std ratio of the time-mean maps (`space`), of the mean
  seasonal anomalies (`seasonal`), and of the monthly anomalies
  (`interannual`).
* Cite Chau et al. (2022) and the Copernicus Marine product DOI.

## Time periods of every comparison

Every model–observation comparison prints the periods it uses, so that a
mismatch is visible:

```
[GLODAP bottles] model: 2000-01 – 2008-12 (108 steps) | observations: 1972-03 – 2023-11 (1.2e+06 values) | common: 2000-01 – 2008-12 (108 months)
[MLD vs de Boyer Montégut] model: 2000-01 – 2008-12 (108 steps) averaged | observations: climatology 1970–2021
```

* **Dated observations** (GLODAP bottles, SOCAT, Chau et al. 2022, NSIDC,
  NSIDC-0051 maps, altimetry, any `matchup`) are compared month by month, on
  the same year and month. With no month in common, a `WARNING` is printed and
  nothing is computed or plotted (`compare_sea_ice` returns None,
  `compare_surface_carbon` `(None, None)`, `plot_sea_ice` /
  `plot_co2_flux_budget` / `plot_matchup` draw nothing, `matchup` matches no
  point, `sample_model_at` returns NaN).
* **Climatologies** (WOA, MLD atlases, GLODAP mapped): the model period
  averaged is printed with the years the climatology represents, when the
  file says so (`pp.periods.climatology_note`).
* Tools: `pp.check_overlap(model, obs, label)` (common months, printed),
  `pp.periods.align_months(model, obs, label)` (both series on their common
  months, same time stamps), `pp.periods.month_index(model_times, obs_times)`.

## Match-ups with scattered observations

```python
obs = pd.read_csv("bottles.csv")                           # lon, lat, depth (m), time, value
obs["nitrate"] = pp.to_model_units(xr.DataArray(obs.nitrate.values))   # µmol/kg -> mmol/m3 (1025 kg/m3)
mu = pp.matchup(ds.NO3, grid, "lon", "lat", "depth", "time", obs="nitrate", data=obs)   # DataFrame, one row per obs
pp.matchup_stats(mu)                                       # N, Pearson r and p, Spearman rho and p, bias, RMSE...
pp.matchup_stats(mu, log=True)                             # on log10 values (e.g. chlorophyll)
fig, ax, st = pp.plot_matchup(mu, log=True, color_by="depth")   # scatter, 1:1, factor-2 lines, fit, statistics
pp.matchup(no3, grid, ..., aggregate="cell")               # one match-up per model cell, level and time step
pp.matchup(woa_like, None, lon, lat, depth)                # regular-grid fields too (grid=None)
```

`examples/matchup_analysis.py --mesh mesh_mask.nc --model "ORCA2_1m_*_ptrc_T.nc"
--variable NO3 --obs bottles.csv --value nitrate --to-model-units --temp temperature --sal salinity --both`
converts the observations to the model units (density of each sample from its
T/S; `--to-obs-units` converts the model instead), reads
a CSV, Parquet, Excel or netCDF table (or a GLODAP file with `--glodap`). It
saves the figure, every pair (CSV) and the statistics.

* **Matching.** Horizontally, the nearest wet model cell is found with a
  k-d tree on the sphere, built once per grid. Points farther than
  `max_dist_km` (default 1.5 × the resolution) are rejected. Vertically, the
  value is interpolated linearly between the two levels around the observation
  depth: the first level above it, the deepest wet level between that level
  and the sea floor. Points below the model sea floor (grid bathymetry) are
  rejected, or `below_bottom="nearest"` keeps them. `vertical="nearest"` takes
  the closest level. In time, the model step of the same calendar year and
  month (`time_match="month"`, the default; the nearest one if the model has
  several in that month); `time_match="tolerance"` uses the nearest step within
  `time_tolerance` instead; with a climatology, the observation's month. Each
  rejected point keeps its `reason`.
* **Speed.** Everything is vectorised: the points are located once, and each
  model time step is read once (only the needed columns when the field is
  lazy/dask). On ORCA2 with 120 monthly 3-D fields, 10⁵ observations take
  0.2 s and 10⁶ take ~1.5 s (~2.2 s lazy). Results are exact for fields
  linear in depth (tested).
* **Statistics.** N, Pearson r and p-value, R², Spearman ρ and p-value, bias,
  RMSE, MAE, std ratio, normalised RMSE, OLS slope/intercept (± standard
  error), and the reduced-major-axis (type II) slope/intercept, which is
  symmetric in model and observations. In log10 space you also get the
  geometric-mean ratio and the fraction of pairs within a factor of 2. The
  p-values assume independent pairs; match-ups close in space and time are
  not independent, so `aggregate="cell"` gives more honest numbers.
* **Plot.** Scatter (coloured by any column) or density hexbin (automatic
  above 20 000 points), 1:1 line, factor-of-2 lines in log mode, RMA or OLS
  fit, and the statistics box. It works as its own figure or in an existing
  `ax`.

## Sea-ice area and extent vs NSIDC

```python
ice = pp.open_nemo("ORCA2_1m_*_icemod.nc", grid=grid)
si = pp.sea_ice_area_extent(ice.siconc, grid)              # area, extent (10^6 km2) per hemisphere
obs = pp.load_nsidc()                                       # NSIDC Sea Ice Index v4 in data/obs/nsidc
pp.compare_sea_ice(si, obs, "extent")                       # bias, rmse, corr, anomaly corr, cycle, trends
pp.plot_sea_ice({"run A": si, "run B": si_b}, obs)          # series, seasonal cycle, anomalies
pp.plot_sea_ice_edge(ice.siconc.sel(time="2000-09"), grid, "north")    # polar map + 15 % edge
pp.sea_ice_area_extent(ice.siconc, grid, regions=wwf)       # per region (any RegionMask)
```

* **Definitions.** Extent = area of the cells with concentration ≥ 15 %
  (`threshold=`). Area = Σ concentration × cell area over the same cells, as in
  the Sea Ice Index; `area_threshold=0` gives the plain sum. True ORCA cell
  areas are used; concentration in % is detected.
* **Observations.** NSIDC Sea Ice Index v4 (G02135), downloaded by
  `download_observations(nsidc=True)`:
  * `N/S_seaice_extent_daily_v4.0.csv`: daily extent, every other day before
    20 Aug 1987, no data 3 Dec 1987 – 13 Jan 1988;
  * `N/S_MM_extent_v4.0.csv`: monthly extent **and area**.

  `load_nsidc()` (default folder `data/obs/nsidc`) returns `extent`, `area` (monthly) and `extent_daily`.
* **Comparison** (`compare_sea_ice`), over the common months: means, bias,
  RMSE, correlation of the monthly series and of the anomalies, seasonal
  amplitude, months of the minimum and maximum, March and September means,
  trends (10⁶ km² per decade).
* **Caveats.**
  * The observed extent counts the Arctic pole hole as ice, but the area
    excludes it. The hole changes size with the sensor (1.19 / 0.31 / 0.029 /
    0.064 million km²), so the observed area has steps in 1987 and 2008.
  * NSIDC monthly values are averages of daily values: monthly-mean model
    concentrations give slightly different extents.
  * Passive microwave underestimates summer area.

## Sea-ice concentration maps: NSIDC-0051

NSIDC-0051 v2, *Sea Ice Concentrations from Nimbus-7 SMMR and DMSP SSM/I-SSMIS
Passive Microwave Data* (DiGirolamo et al. 2022, doi:10.5067/MPYG15WAA4WX): daily
and monthly maps on 25 km polar stereographic grids (EPSG:3411 north 448×304,
EPSG:3412 south 332×316), 26 Oct 1978 – 31 Dec 2025. Forward processing has
stopped; NSIDC-0803 continues it.

```python
pp.download_nsidc0051()                                   # monthly maps, both hemispheres, whole record (~70 MB)
pp.download_nsidc0051("north", "daily", start="1991-01-01", end="2020-12-31")
obs = pp.open_nsidc0051(hemisphere="north", start="1991", end="2020")     # from data/obs/nsidc0051/north/monthly
clim = pp.nsidc0051_climatology(obs, period=(1991, 2020), stats=("mean", "std"))   # (month, y, x)
pp.plot_nsidc0051(clim.siconc_mean.sel(month=9))          # native polar stereographic map, 15 % edge in red
pp.nsidc0051_area_extent(obs)                             # extent and area time series (Sea Ice Index conventions)
model = pp.model_on_nsidc0051(pp.climatology(ice.siconc), grid, obs)      # model on the 25 km grid
bias = model - clim.siconc_mean
```

**Climatology script.** `examples/nsidc0051_climatology.py` downloads what is
missing, then writes one netCDF per hemisphere,
`data/derived/NSIDC0051_{N,S}25km_climatology_<first>-<last>.nc`, which later
runs read back instead of recomputing (`--overwrite` to force; recomputed
automatically if the maps or the options change). For each month and cell it
holds the mean and standard deviation (or any statistic) of the concentration,
the frequency of ice presence (≥ 15 %) and the number of valid years. It also
prints the climatological extent and area.

```bash
python examples/nsidc0051_climatology.py                          # 1991-2020, both hemispheres
python examples/nsidc0051_climatology.py --period 1981 2010 --stats mean std median q10 q90 --plot
python examples/nsidc0051_climatology.py --frequency daily        # monthly means of the daily maps
python examples/nsidc0051_climatology.py --synthetic --plot       # offline test with fake files
```

* **Access.** A free NASA Earthdata Login account
  (https://urs.earthdata.nasa.gov) and the `earthaccess` client (`pip install
  earthaccess`, in the `[nsidc]` extra and `environment.yml`) are needed.
  Credentials come from `~/.netrc`, from `EARTHDATA_USERNAME` /
  `EARTHDATA_PASSWORD`, or from a prompt; `pp.nsidc0051_login(persist=True)`
  saves them. Files already present are not downloaded again.
  `download_observations(nsidc0051=True)` (or a dict of arguments) includes them
  in the one-call download.
* **Decoding.** `<SENSOR>_ICECON` holds bytes 0–250 = 0–100 %, with flags 251
  (pole hole), 252 (missing), 253 (coast) and 254 (land). Days without data have
  no ICECON variable and become NaN maps. The newest sensor is used when a file
  holds several.
* **Pole hole.** It covers 84.5°N before July 1987, 87.2°N to 2007 and 89.18°N
  from 2008. `pole_hole="nan"` (default) leaves it missing; `"ice"` fills it
  with ice. Extent counts it as ice and area excludes it, as in the Sea Ice
  Index, whichever option is used. The latitude of the hole of each date is
  kept in `pole_hole_lat`.
* **Cell areas** are the true areas: 625 km² divided by the areal scale factor of
  the projection, exact at 70° and about 6 % smaller near the pole.
* **Daily maps.** `open_nsidc0051(..., frequency="daily", monthly_means=True)`
  averages daily maps into monthly means while reading, holding one month in
  memory. The full daily record otherwise needs about 9 GB per hemisphere.

## Mixed-layer depth vs observed climatologies

```python
pp.download_observations(mld=True)                         # de Boyer Montégut v2023 + Sallée et al. (2021), once
T = pp.open_nemo("ORCA2_1m_*_grid_T.nc", grid=grid)
mld = T[pp.find_model_mld(T)]                              # mldr10_3 preferred (0.03 kg/m3 from 10 m)
# or from T/S with the same criterion as the atlases:
# tn, sn = pp.find_model_ts(T); mld = pp.mixed_layer_depth(T[tn], T[sn], threshold=0.03, ref_depth=10, bottom=grid.bathymetry)
atlases = pp.open_mld_atlases()                            # {"deboyer_v2023": ..., "sallee2021": ...}
trend = pp.open_mld_sallee_trend()                         # Sallée et al. 1970-2018 trends (month, lat, lon)
on_atlas, stats = pp.compare_mld(mld, grid, atlases, period=(1991, 2020))
stats.to_dataframe()                                       # per atlas and season: bias, rmse, corr, corr_log...
pp.plot_mld_maps(on_atlas["deboyer_v2023"], atlases["deboyer_v2023"])   # winter / summer: model, obs, bias
pp.plot_mld_zonal(on_atlas, atlases)                       # zonal means of winter and summer MLD
pp.plot_mld_seasonal(on_atlas, atlases)                    # seasonal cycle in regions (or regions=RegionMask)
```

`examples/mld_evaluation.py --mesh mesh_mask.nc --gridT "ORCA2_1m_*_grid_T.nc"`
does all of this and saves the figures, a statistics table (CSV) and the model
climatology on each atlas grid (`--from-ts` to compute the MLD from T/S,
`--synthetic` to test offline).

| atlas | method | grid |
|---|---|---|
| de Boyer Montégut (2023), SEANOE doi:10.17882/91774, CC BY 4.0 | σ0 threshold 0.03 kg/m³ from 10 m, ~7.3 M Argo and WOD profiles 1970–2021, mapped by kriging | 1°, monthly |
| Sallée et al. (2021), Zenodo doi:10.5281/zenodo.5776180, CC BY 4.0 | method of Sallée et al. (2021, Nature 591, 592–598) without the 1970–2018 trend | monthly (MATLAB) |

* **Same criterion.** The atlases use a density threshold (de Boyer
  Montégut: 0.03 kg/m³ from 10 m). NEMO `mldr10_3` uses the same criterion
  and is preferred; `mldr10_1` (0.01 kg/m³) gives shallower MLDs, so
  `find_model_mld` warns. `mixed_layer_depth` computes the MLD from T/S with
  any criterion: σ0 (TEOS-10) interpolated at the reference depth, the first
  level exceeding it by the threshold, and linear interpolation between levels;
  where the threshold is never reached, the MLD is the bottom. The MLD of
  monthly-mean profiles is usually shallower than the monthly mean of the
  instantaneous MLD, so prefer the online `mldr10_3` when it exists.
* **Statistics** are area-weighted on each atlas grid. They are given for all
  months, for the deepest month of each cell ("max (winter)"), the shallowest
  ("min (summer)") and JFM/AMJ/JAS/OND. `corr_log` and `ratio_median` (median
  model/atlas) are less dominated by the few very deep winter values.
* **The Sallée et al. files** are MATLAB files (v5 and v7.3/HDF5 are both
  read). The climatology is a structure `MLClimato` with `lon` (720), `lat`
  (337) and monthly 12 × 337 × 720 fields: `ML_depth` (used, with
  `ML_depth_stderror`), `ML_temp`, `ML_psal`, stratification fields,
  `medianyear` and `nbobs`; only the needed fields are read. The trend file
  (structure `MLtrend`, `ML_depth_trend` and other trends, no coordinates)
  takes lon/lat from the climatology file. `pp.mat_inventory(path)` lists the
  content with statistics (median, range, most frequent value), and
  `open_mld_sallee(variable=..., lon=..., lat=...)` /
  `open_mld_sallee_trend(variable=...)` select other fields. The reader prints
  the variable it used and its median and range, and warns when one value
  dominates the field (a fill value or the wrong array). To use another
  variable in the comparison: `atl = pp.open_mld_atlases(); atl["sallee2021"] =
  pp.open_mld_sallee(variable="...")`. It is parsed once, then read from
  `data/derived`.
* Citations: de Boyer Montégut (2023), SEANOE, doi:10.17882/91774 and de Boyer
  Montégut et al. (2004), JGR 109, C12003; Sallée et al. (2021), Nature 591,
  592–598.

## Temperature and salinity vs PHC3.0

```python
phc = pp.open_phc("annual")                       # Dataset temp, salt (depth, lat, lon); prints the variables used
phs = pp.open_phc("seasonal")                     # + season: "winter (MAM)", "summer (JAS)"
rg = pp.RegularRegridder(grid, lon=phc.lon, lat=phc.lat)
t_on = pp.interp_depth(rg(T[tn].mean("time")), phc.depth.values).where(phc.temp.notnull())
pp.compare(t_on, phc.temp, region=phc.lat >= 65)  # Arctic statistics per depth
```

PHC3.0 (Steele et al. 2001, updated) is WOA with a better Arctic Ocean. The
variable names and the kind of temperature are not documented on the download
page: `open_phc` finds temperature and salinity by name, `standard_name` or
`long_name` (`temp=`, `salt=` to force them), masks fill values (≤ −90), wraps
longitudes to [−180, 180) and labels the temperature as potential temperature
unless the file says "in situ" (`temp.attrs["temp_kind"]`, used by
`to_teos10`). Compare each season with the model mean of the same months
(`pp.phc.PHC_SEASON_MONTHS`). Cite Steele, Morley and Ermold (2001), J. Climate
14, 2079–2087.

## Dissolved iron vs Huang et al. (2022)

```python
dfe = pp.open_dfe()                               # nmol/L, (month, depth, lat, lon), months 1-12
dfe_ann = pp.open_dfe(annual=True)                # the annual mean stored as the 13th month
fe = pp.convert_units(pp.climatology(ds.Fer), "nmol/L")      # model iron from its units attribute
rg = pp.RegularRegridder(grid, lon=dfe.lon, lat=dfe.lat)
fe_on = pp.interp_depth(rg(fe), dfe.depth.values).where(dfe.notnull())
pp.compare(fe_on.mean("month"), dfe.mean("month"))
```

The climatology (Huang, Tagliabue and Cassar 2022, Front. Mar. Sci. 9:837183,
doi:10.3389/fmars.2022.837183; Zenodo record 6994318, version 2) is a random
forest trained on ~32,000 dFe measurements: `dFe_RF` in nmol/L on 357 × 147
points, 31 depths, 12 months plus the annual mean. The longitude and latitude
units attributes are swapped in the file; `open_dfe` goes by the dimension names.
`pp.convert_units(da, "nmol/L")` converts any concentration (per volume, or per
mass with the seawater density).

## Pre-processed atlases of the pypisces data repository

Some observational products are used after a pre-processing (averaging many
satellite images, regridding...). These files were deposited once in a public
folder of the French government drive (`pp.datarepo.REPO_FOLDER_URL`,
https://fichiers.numerique.gouv.fr/explorer/items/8c5bd6de-162e-42df-b644-779671e1f47b)
and `pp.download_observations(**pp.download_settings())` fetches them from
there (not from the original providers) into `<data>/obs/pypisces_data/`
(`npp/`, `chl/`, `amoc/`, `maredat/`). If the server answers with a web page (bot
protection on some networks), the error message gives the folder link and the
local path where to put the file by hand.

| catalogue name | file | content | period | grid | units |
|---|---|---|---|---|---|
| `npp_cbpm_clim` | `CBPM_CLIM.mat` | NPP, Carbon-based Production Model (Westberry et al. 2008), Oregon State Ocean Productivity, MODIS | monthly climatology 2002–2024 | 1° | mg C m⁻² d⁻¹ |
| `npp_vgpm_clim` | `VGPM_CLIM.mat` | NPP, Vertically Generalized Production Model (Behrenfeld and Falkowski 1997), MODIS | monthly climatology 2002–2024 | 1° | mg C m⁻² d⁻¹ |
| `chl_johnson2013_1x1`, `chl_johnson2013` | `Johnson2013_*.npy` | SeaWiFS chlorophyll a, Southern Ocean algorithm of Johnson et al. (2013, JGR Oceans, doi:10.1002/jgrc.20270), south of 30°S | mean of 157 months, 1997-09 – 2010-09 | 1° and 1/12° | mg m⁻³ |
| `chl_occci_arctic` | `OCCCI_CLIMATOLOGY_2000_2019_May_Sept_Mean_CHL_025deg.nc` | Arctic chlorophyll a, OC-CCI (Copernicus Marine OCEANCOLOUR_ARC_BGC_L4_MY_009_124) | May–September mean, 2000–2019 | 0.25° | mg m⁻³ |
| `npp_arctic_lewis2020` | `NPP_ARRIGO_2003_2018_reg.npy` | Arctic NPP, Lewis et al. (2020a, JGR Oceans, doi:10.1029/2019JC015706; 2020b, Science, doi:10.1126/science.aay8380) | mean 2003–2018 | 0.25°, north of 50°N | mg C m⁻² d⁻¹ |
| `npp_arctic_cmems` | `NPP_CMEMS_2003_2018_reg.npy` | Arctic NPP, Copernicus Marine OC-CCI global product (OCEANCOLOUR_GLO_BGC_L4_MY_009_104) | mean 2003–2018 | 0.25°, north of 50°N | mg C m⁻² d⁻¹ |
| `maredat_<group>` | `MarEDat*.nc` | MAREDAT plankton carbon biomass and abundance (Buitenhuis et al. 2013, ESSD, doi:10.5194/essd-5-227-2013) | climatological months | 1°, 33 depths | µg C L⁻¹ |
| `rapid_transports` | `RAPID_transports_v2024-2.nc` | RAPID-MOCHA 26.5°N transports, monthly AMOC in depth space `amoc_depth_1m` (Moat et al., rapid.ac.uk) | 2004– (v2024.2) | 26.5°N | Sv |
| `poc_database` | `Global_POC_Database_2026-08-14.csv` | POC point data (opt-in, `poc=True`; no reader yet) | | | |

```python
cbpm = pp.open_npp_satellite("cbpm")              # (month, lat, lon), mg C m-2 d-1
npp = pp.model_npp(diad, grid)                    # INTPP (or TPP / PPPHYN+PPPHYD integrated), mg C m-2 d-1
pp.npp_total(npp.mean("time"), area=grid.area)    # Pg C / yr
so = pp.open_chl_johnson2013()                    # 1°; resolution="high" for 1/12°
chl = pp.model_surface_chl(ds)                    # CHL, or NCHL + DCHL (+ PCHL)
arc_chl = pp.open_chl_occci_arctic()              # May-Sept mean
arc_npp = pp.open_npp_arctic("lewis")             # or "cmems"
dia = pp.maredat_to_model_units(pp.open_maredat("Diatoms", depth_max=200))   # mmol C m-3
mu = pp.matchup(pp.climatology(ds.PHY2), grid, "lon", "lat", "depth", "time", obs="obs",
                data=pp.maredat_points(dia))       # same calendar month
lay = pp.maredat_layer_stats(ds, grid, "Diatoms")  # model vs MAREDAT by layer: 0-5, 5-25, 25-100 m, 100 m-bottom
pp.plot_maredat_layers(lay, log=True)              # bars: medians and 25-75th percentiles, n pairs per layer
```

Notes:

* The CbPM/VGPM arrays are stored as (180 latitudes from 89.5°S, 360 longitudes
  from 179.5°W, 12 months), MODIS 2002–2024, mg C m⁻² d⁻¹; the years are not
  stored in the files, the reader records them (`pp.satellite.NPP_SATELLITE_PERIOD`). NaN = no data (land, sea ice, polar night): the
  notebook compares the model only where and when the products have data.
* The Johnson et al. (2013) months are read from the pickled time stamps
  *without* unpickling (the dates are decoded from their bytes).
* The Arctic NPP files are bare arrays (721 × 1437, mg C m⁻² d⁻¹): the reader
  builds their grid, `lon, lat = np.meshgrid(np.arange(-179.25, 180, 0.25),
  np.arange(-90, 90.25, 0.25))` (`pp.satellite.ARCTIC_NPP_GRID`; `lon=`,
  `lat=`, `units=` override it).
* MAREDAT: one file per group (0.8–2 GB). By default only the three groups with
  a PISCES counterpart are downloaded: diatoms (`PHY2`), microzooplankton
  (`ZOO`), mesozooplankton (`ZOO2`); add `Coccolithophores`, `Phaeocystis`
  (both part of the PISCES nanophytoplankton `PHY`), `Foraminifers`,
  `Macrozooplankton` (no counterpart) to `maredat:` in `datasets.yaml`, or
  `maredat=True` for all. Most cells are empty: compare by match-ups.
* Biomass by depth layer (`maredat_layer_stats`): the model monthly climatology
  is matched with every MAREDAT cell (same calendar month, nearest wet cell,
  model interpolated to the sample depth), so both sides are averaged over the
  same places, months and depths, then grouped by layer (`layers=`, default
  0–5, 5–25, 25–100 m and 100 m–bottom; top included, bottom excluded). It
  returns mean, median and quartiles of each side, `n` pairs and `n_cells`.
  `model` is the dataset (the PISCES counterpart of the group is taken) or any
  DataArray (e.g. a sum of tracers). For coccolithophores and *Phaeocystis*
  the model `PHY` holds all nanophytoplankton: an upper bound.

## Atlantic meridional overturning circulation (AMOC)

```python
V = pp.open_nemo(model_files["gridV"], grid=grid)          # meridional velocity at V points
psi = pp.moc_offline(V, grid)                             # Sv, (time, depth, y) with the row latitude "lat"
psi = pp.moc_offline(V, grid, basin=grid.basins["atlmsk"])    # after grid.load_basins("subbasins.nc")
psi_on = pp.open_moc(model_files["diaptr"], grid=grid)    # online NEMO diaptr: zomsfatl (var="zomsfglo"...)
amoc = pp.amoc_strength(psi, lat=26.5)                    # max over depth (and its depth) at 26.5°N, per month
rapid = pp.open_rapid()                                   # RAPID_transports_v2024-2.nc: amoc_depth_1m, monthly
pp.plot_moc(psi)                                          # latitude-depth section, 26.5°N dashed
pp.plot_moc_profile({"offline": psi, "online": psi_on})   # ψ(z) at 26.5°N, ± monthly std
pp.plot_amoc_timeseries({"offline": amoc["max"]}, obs=rapid["moc"])   # monthly + annual, common period printed
```

* **Offline** (as NEMO `diaptr` and the NEMO cookbook depth-space recipe):
  along each grid row, the transport `v e1v e3v` is summed over the basin and
  accumulated from the surface down, ψ(z_w[k]) = Σ_{k'<k} Σ_i v e1v e3v, at
  the W levels (top of each cell; ψ = 0 at the surface). It equals NEMO's
  bottom-up sum when the net transport across the row is zero. Positive =
  clockwise (northward above, southward below). `e3v` defaults to the min of
  the two T cells (partial steps); with vvl give the `e3v` output (taken
  automatically from the grid_V Dataset). `extra=` adds an eddy-induced
  velocity. ψ is linear in v, so monthly-mean velocities give the monthly-mean
  ψ in depth space.
* **Basin.** `pp.atlantic_mask(grid)` floods the ocean from the North Atlantic
  with barriers at 34°S (the southern AMOC limit), the Bering Strait and the
  Mediterranean (`mediterranean=True` to keep it, `arctic=False` to stop at
  66°N); any (y, x) mask can be given instead (e.g. `atlmsk`).
* **Latitude.** Each row is labelled with the mean latitude of its basin V
  points; `moc_at(psi, 26.5)` takes the nearest row (its latitude is in
  `attrs["row_lat"]`). ORCA rows follow latitude circles south of ~20°N and
  stay close to them in the North Atlantic.
* **Online.** `open_moc` reads `zomsfatl`, `zomsfglo`, `zomsfpac`... (dims
  time_counter, depthw, y, x = 1, latitude from `nav_lat`); rows outside the
  basin (all zero) are dropped.
* **RAPID.** `pp.open_rapid()` reads `RAPID_transports_v2024-2.nc` from the
  pypisces data repository (group `amoc`, downloaded by
  `pp.download_observations` into `<data>/obs/pypisces_data/amoc`): its
  monthly AMOC in depth space `amoc_depth_1m` (Sv) becomes `moc`, stamped on
  the 15th of each month like the model. The original 12-hourly
  `moc_transports.nc` from https://rapid.ac.uk (`moc_mar_hc10`, `t_gs10`,
  `t_ek10`, `t_umo10`) is still read from `<data>/obs/rapid` or any path,
  averaged by month. Compare over the same months (printed); as in METRIC
  (Danabasoglu et al. 2021), the model stream function from the velocities is
  the "model truth"; RAPID-style geostrophic estimates from the model are
  not computed here.

## TEOS-10 Θ–S_A diagrams

Following TEOS-10 (https://www.teos-10.org), properties are expressed as
**Absolute Salinity S_A** (g/kg) and **Conservative Temperature Θ** (°C), and
density as potential density anomaly σ_p = ρ(S_A, Θ, p_ref) − 1000. All
conversions use the GSW toolbox (`gsw`).

```python
T  = pp.open_nemo("ORCA2_1m_*_grid_T.nc", grid=grid)
tn, sn = pp.find_model_ts(T)                                          # votemper/vosaline, thetao/so, toce/soce...
ts = pp.to_teos10(T[tn].mean("time"), T[sn].mean("time"))             # -> Dataset SA, CT, p
obs = pp.to_teos10(pp.open_woa("woa23_t00_01", "t"), pp.open_woa("woa23_s00_01", "s"))

pp.plot_ts([ts, obs], labels=["model", "WOA"])                        # σ0 isolines + freezing line
pp.plot_ts(ts, weights=grid.volume, kind="hist", p_ref=2000,          # volume-weighted census, σ2
           freezing_pressures=(0, 1000))
pp.plot_ts(ts, color_by=ts.depth)                                     # points coloured by depth
pp.plot_ts([ts.where(sub.mask("Atlantic")), ts.where(sub.mask("Pacific"))], labels=["Atl", "Pac"],
           weights=[grid.volume, grid.volume])                        # per region
s0 = pp.sigma(ts.SA, ts.CT, p_ref=0)                                  # σ0 field (any p_ref)
tf = pp.freezing_temperature(ts.SA.isel(depth=0), 0)                  # Θ_f at the surface
```

Input kinds (`temp_kind`, `sal_kind`; `"auto"` reads the CF `standard_name`):

| variable | kind | source |
|---|---|---|
| temperature | `"potential"` (θ) | NEMO with EOS-80 (`votemper`, `thetao`): the default when unknown |
| | `"conservative"` (Θ) | NEMO ≥ 4 run with TEOS-10 (`nn_eos=-1`) |
| | `"insitu"` (t) | WOA `t_an` (standard_name `sea_water_temperature`), CTD/Argo |
| salinity | `"practical"` (S_P) | NEMO EOS-80 `vosaline`/`so`, WOA `s_an`: the default when unknown |
| | `"absolute"` (S_A) | NEMO ≥ 4 with TEOS-10 |

Conversions: S_A = `SA_from_SP(S_P, p, lon, lat)` (includes the Absolute
Salinity Anomaly atlas), Θ = `CT_from_pt` or `CT_from_t`, p = `p_from_z(−z, lat)`.
Check `nn_eos` in your namelist and set the kinds explicitly if your files
have no `standard_name`. The freezing line is `CT_freezing(S_A, p,
saturation_fraction)` (1 = air-saturated, 0 = air-free).

## Taylor diagrams

```python
rg = pp.RegularRegridder(grid, lon=woa.lon, lat=woa.lat)
on_obs = lambda da, ref: pp.interp_depth(rg(da), ref.depth.values).where(ref.notnull())

# one variable, several models (each first put on the obs grid)
fig, dia, st = pp.taylor_diagram({"run A": on_obs(noA, woa), "run B": on_obs(noB, woa)}, woa,
                                 weights="volume", title="NO3 vs WOA23")
# several variables and models: colours = variables, markers = models (normalised)
fig, dia, st = pp.taylor_diagram({"run A": {"NO3": nA, "O2": oA}, "run B": {"NO3": nB, "O2": oB}},
                                 {"NO3": woa_n, "O2": woa_o})
# one point per region / depth layer / season...
pp.taylor_diagram({r: model.where(m.mask(r)) for r in m.regions}, woa)
pp.taylor_stats(model, woa, dims=("lat", "lon"))          # statistics per depth level
```

`taylor_stats` returns `std`, `std_ref`, `corr`, `crmse` (centred RMS
difference), `rmse`, `bias`, normalised `std_n`, `crmse_n` and `n`, weighted by
area (`"area"`, cos(lat) on regular grids or `grid.area`), volume (`"volume"`),
a custom DataArray, or unweighted (`None`). The diagram (`TaylorDiagram`
class, usable on its own with `add_sample`) shows a quarter circle, or a half
circle when a negative correlation occurs.

## Regional masks

```python
# RECCAP2-ocean (1° netCDF, downloaded from GitHub if path=None)
reg  = pp.reccap2_masks(target=grid)                      # data/masks/, downloaded the first time
# -> dict: open_ocean (5 basins), atlantic, pacific, indian, arctic, southern (biomes), coast
sub  = pp.reccap2_subregions(target=grid)                 # 29 biomes, e.g. "Pacific/PEQU-E"
sub.plot()

no3_eqpac = sub.where(clim, "PEQU-E")                     # mask data (NaN outside)
m = sub.mask("PEQU-E", "PEQU-W")                          # boolean mask (union), usable as region=...
prof = sub.mean(clim, grid)                               # mean profile of every biome: dims (region, depth)
spread = sub.stat(clim, grid, ["std", "q10", "q90"])      # any statistic, all regions at once
pp.plot_profile([prof.sel(region=r) for r in ["Pacific/PEQU-E", "Southern/SO ICE"]], labels=[...])
ts   = reg["open_ocean"].volume_mean(no3, grid, zmax=100) # (region, time)
inv  = reg["open_ocean"].total(pp.to_mol_m3(ds.O2), grid) # mol per basin (units read from the file)
zm   = sub.apply(pp.zonal_stat, clim, grid, regions=["Atlantic/NA SPSS"], stat="max")  # any diagnostic, per region
pp.horizontal_mean(clim, grid, region=reg["coast"].mask())                 # coastal ocean only

# same regions on the WOA grid -> model/obs profiles and statistics per biome
sub_obs = pp.reccap2_subregions(target=woa)
prof_obs = sub_obs.stat(woa, None, ["mean", "std"])       # cos(lat)-weighted on the regular grid
pp.compare(model, woa, region=sub_obs.mask("PEQU-E"))

# MEOW and PPOW: one shapefile, data/masks/meow_ppow/ (UNEP-WCMC WCMC036, 269 features, attribute TYPE)
prov = pp.ppow_masks(grid, level="province")             # 37 pelagic provinces
biom = pp.ppow_masks(grid, level="biome")                # 7 pelagic biomes
eco  = pp.meow_masks(grid, level="ecoregion")            # 232 coastal ecoregions (shelf)
arc  = pp.meow_masks(grid, realm="Arctic")               # 19 Arctic ecoregions
both = pp.meow_ppow_masks(None, grid, level="province")  # MEOW and PPOW together (coast + open ocean)
pp.meow_ppow_masks("my_regions.shp", grid, level="province")    # any other shapefile / GeoJSON / GeoPackage
prov.to_netcdf("ppow_on_orca.nc"); prov = pp.RegionMask.from_netcdf("ppow_on_orca.nc", grid)

# any other mask
rm = pp.RegionMask.from_regular(my_int_mask_da, grid, names={1: "A", 2: "B"})
geoms, props = pp.read_polygons("my_regions.geojson")
rm = pp.RegionMask.from_polygons(geoms, [p["name"] for p in props], grid)
```

How the masks are mapped:
* **Gridded masks** (RECCAP2): each ORCA cell takes the code of the 1° cell that
  contains its centre. Model ocean cells that fall on the mask's land (the
  coastlines differ) take the nearest region within ~1.5 cells
  (`fill_coast=True`). The `coast` flag is never extended.
* **Polygons** (MEOW/PPOW): point-in-polygon test of each cell centre (shapely,
  dateline-safe). `fill_coast` is on for PPOW and off for MEOW, which
  would otherwise push the shelf ecoregions (to 200 m) offshore. Where polygons
  overlap, the first one in the file wins.
* Regions are referenced by code or name (case-insensitive, unique
  sub-string accepted: `"PEQU-E"` → `"Pacific/PEQU-E"`).
* The v20221025 RECCAP2 file has no names for its 10 Arctic sub-regions: they
  are "Arctic 1…10" unless you pass `names={"arctic": {1: "...", ...}}`.
* Data licences: RECCAP2 masks come from the RECCAP2-ocean shared-resources
  repository; MEOW/PPOW is under the UNEP-WCMC General Data License (contact
  UNEP-WCMC for commercial use). Cite Spalding et al. (2007, 2012) and
  Fay & McKinley (2014).

## Polar maps and the MEOW Arctic realm

```python
pp.plot_map(clim.isel(depth=0), polar="north", lat_limit=50)      # also polar="south"
arctic = pp.meow_masks(grid, level="ecoregion", realm="Arctic")  # MEOW features (downloaded once): 19 ecoregions
arctic.plot(polar="north", lat_limit=45)                         # categorical polar map
arctic.stat(clim, grid, ["mean", "std"])                          # any statistic per ecoregion
pp.plot_map(arctic.where(clim.isel(depth=0)), polar="north")
```

MEOW and PPOW are one UNEP-WCMC shapefile in `data/masks/meow_ppow/` (232 MEOW +
37 PPOW features). In that layer the MEOW polygons stop at the shelf edge (the PPOW
provinces cover the ocean beyond), so on a 1-2° grid only a thin coastal fringe
falls inside them. `meow_masks` therefore gives the ocean cells within 370 km
(200 nautical miles, the original MEOW extent) of the coast the nearest
ecoregion (`offshore_km=`; 0 for the cells inside the polygons only). The coast
is the model land plus the MEOW polygons far from it (small islands). Any shapefile already in that folder is used, whatever its
name (copy it there by hand if the server is unreachable); nothing is downloaded
when it is there. The download shows a progress line; polygons are simplified
on the server to 0.01° (~1 km) to keep it small (`pp.download_meow_ppow(simplify=None)`
for full resolution). The reader
accepts the UNEP-WCMC and the original WWF/TNC attribute names (`PROVINC` or
`PROVINCE`, with or without `TYPE`, any CRS) and needs no geopandas; `realm=`,
`province=`, `kind=` and `select=` filter the polygons. MEOW polygons extend about
200 nautical miles offshore, so deep basins such as the central Arctic belong to
no ecoregion; region maps draw that ocean in light blue, distinct from land.
On azimuthal projections the cells are drawn in projected coordinates, so there
are no wrap-around artefacts at the pole or along the tripolar fold.

### WWF Arctic marine ecoregions (central basins included)

A second WWF regionalisation (`data/masks/WWF_Arctic.geojson`, shipped with the repository, 27 regions, fields `name`,
`Unique_ID`, `Realm`) covers the whole Arctic Ocean: the shelf ecoregions plus
the deep basins and gateways missing from MEOW ("Arctic Ocean -- Atlantic
Basin", "Arctic Ocean -- Pacific Basin", "Fram Strait", "Norwegian Sea",
"Labrador Sea Basin", "Western Bering Sea"...).

```python
wwf = pp.wwf_arctic_masks(target=grid)                         # 27 regions on the ORCA grid
wwf.plot(polar="north", lat_limit=48)
wwf = wwf.merge({"Central Arctic Ocean": ["Arctic Ocean -- Atlantic Basin", "Arctic Ocean -- Pacific Basin"]})
wwf.stat(clim, grid, ["median", "q10", "q90"])                  # any statistic per region
```

* **Projection.** The file stores projected metres and declares `EPSG::9001`,
  which is the code of the *metre unit* but which pyproj resolves to the IGS97
  geocentric frame (taking it at face value mirrors the hemispheres). Only a
  projected CRS declared in a GeoJSON is trusted; otherwise
  `wwf_arctic_masks` uses `pp.WWF_ARCTIC_CRS` = north-polar Lambert azimuthal
  equal-area centred on **90°W** (`+proj=laea +lat_0=90 +lon_0=-90 +datum=WGS84`).
  This was identified by fitting the polygons to the real 1° land/sea mask and to
  the matching MEOW ecoregions: all projection families peak sharply at 90°W, and
  LAEA scores best. Pass `crs=` if your copy differs.
* **Exact near the pole and dateline.** The cell centres are projected into the
  file's plane and tested there, so the polygon containing the North Pole and
  the one crossing the dateline need no reprojection.
  `RegionMask.from_polygons(..., crs=...)` and `read_polygons_native` do the
  same for any projected polygon file.
* `fill_coast="coast"` (default) assigns model ocean cells next to land that
  fall outside every polygon to the nearest region, without pushing the
  open-ocean outer boundaries (Norwegian Sea, Bering Sea) outwards.
* `RegionMask.merge({new: [members]})` groups any regions of any mask.

## Currents on U/V points vs altimetry

NEMO writes `u` at **U points** along the grid **i** axis and `v` at **V points**
along the grid **j** axis (Arakawa C-grid). On ORCA these axes are rotated
with respect to east/north, by up to 90° in the tripolar cap, so velocities
must be moved to T points and rotated before any comparison with
observations.

```python
U, V = pp.open_nemo("*_grid_U.nc", grid=grid), pp.open_nemo("*_grid_V.nc", grid=grid)  # U/V detected
cur = pp.geo_currents(U.vozocrtx.isel(depth=0), V.vomecrty.isel(depth=0), grid)   # u (east), v (north),
                                                                                   # speed, direction at T
geo = pp.geostrophic_from_ssh(T.sossheig, grid)        # model geostrophic currents (|lat| >= 5°)
alt = pp.open_altimetry("cmems_*duacs*.nc", monthly=True)   # ugos/vgos -> u, v (+ adt, sla, ugosa, vgosa)
geo_o = pp.regrid_vectors(geo, grid, alt)              # east/north components onto the altimetry grid
pp.vector_stats(geo_o, alt)                            # vcorr, veering, rmsvd, speed_bias/ratio, corr_u/v, ke_ratio
pp.kinetic_energy(geo_o)                               # MKE, EKE, EKE/MKE
pp.plot_currents(geo.mean("time"), polar="north", lat_limit=60, key=0.02)   # arrows on any projection
pp.taylor_diagram({"run": {"u": geo_o.u, "v": geo_o.v}}, {"u": alt.u, "v": alt.v})
pp.benchmark(models, {"u": alt.u, "v": alt.v, "speed": alt.speed})        # heat map of current skill
```

* **Grid geometry.** `ORCAGrid` now carries the U/V/F positions (`glamu`,
  `gphiu`...), scale factors (`e1u`...) and masks (`umask`, `vmask`), read from
  the mesh mask or derived from the T grid. It also stores the local directions
  of the grid i/j axes at T points (`i_east`, `i_north`, `j_east`, `j_north`),
  computed from the positions of the neighbouring points. This is valid on any
  curvilinear grid, including the north fold.
  `open_nemo(..., point="U")` forces the point type; `grid.wet(da, "U")` masks.
* **To T points.** `uv_to_t` takes the mean of the wet faces: u(i−1), u(i) and
  v(j−1), v(j); land faces are ignored. `rotate_to_geo` / `rotate_to_grid`
  rotate between grid and geographic components. `geo_currents` does both.
* **Geostrophy.** `geostrophic_from_ssh` computes u_g = −(g/f) ∂η/∂y and
  v_g = (g/f) ∂η/∂x with centred differences on the curvilinear grid (one-sided
  next to land), masked within `lat_min` (5°) of the equator.
  `geostrophic_from_adt` gives the same on a regular grid. Altimetry currents are
  geostrophic, so this is the like-for-like model quantity; the model total
  surface velocity adds Ekman and other ageostrophic flow.
* **Vector statistics.** `vcorr` and `veering` are the magnitude and phase of
  the complex correlation of w = u + iv (Kundu 1976): rotation-invariant skill,
  and the mean angle from the observed to the modelled vectors. `rmsvd` is the
  RMS vector difference. All are area-weighted and computed over any dims
  (`dims=("lat", "lon")` gives one value per time step).
* **Kinetic energy.** MKE = ½(ū² + v̄²) and EKE = ½(var u + var v). Compare like
  with like: monthly model means against monthly-averaged altimetry. Daily maps
  contain more eddy energy, and a 1–2° model resolves few eddies.
* **Arrow maps.** `plot_currents` draws a background field (speed, ADT...) with
  arrows on any projection. On polar maps the arrows are thinned evenly in map
  space, using the nearest ocean cell to each node (no interpolation over land),
  and scaled so the 95th-percentile speed spans one arrow spacing.

## Multi-model benchmark heat map

```python
# every field on the observation grid with a time-like dim (e.g. monthly climatology)
on_obs = lambda da, ref: pp.interp_depth(rg(pp.climatology(da)), ref.depth.values).where(ref.notnull())
models = {"run A": {"NO3": on_obs(noA, woa_n), "O2": on_obs(oA, woa_o)},
          "run B": {"NO3": on_obs(noB, woa_n), "O2": on_obs(oB, woa_o)}}
score = pp.benchmark(models, {"NO3": woa_n, "O2": woa_o},
                     metrics=("corr", "std_n", "crmse_n", "nrmse", "nbias"),
                     modes=("space", "time", "time_local", "spacetime"), weights="volume")
pp.plot_benchmark(score)                       # rows: variable | metric, columns: mode / model
pp.plot_benchmark(score, color="rank")         # 1 = best
pp.benchmark_table(score.sel(mode="space"))    # pandas table
pp.benchmark(models_no3, woa_n, regions=reccap_on_woa)   # adds a region dimension
```

| mode | compared |
|---|---|
| `space` | time-mean fields over space (area/volume weighted) |
| `time` | domain-mean time series (e.g. seasonal cycle) |
| `time_local` | statistics over time at each point, then averaged over space |
| `spacetime` | all points and times pooled |

Metrics: `corr`, `std_n`, `crmse_n` (Taylor-diagram normalisation per mode),
`nrmse` and `nbias` (normalised by the space-time obs std, comparable across
modes), `rmse`, `crmse`, `bias`, `mae`, `std`, `std_ref`. Colours: error relative to
the multi-model median of each row (Gleckler et al. 2008; blue = better), the rank
(ties share a rank), or values normalised per row. Points without temporal
variability in the observations are left out of `time_local`.

## Single figures or subplots

Every plot function creates its own figure when called alone, or draws into an
existing subplot with `ax=` (and/or `fig=`), and returns `(fig, ax, ...)`.
Plain axes are converted in place to a cartopy map (`plot_map`, `plot_regions`,
`plot_comparison`) or a polar axes (Taylor diagram), so a single
`plt.subplots` / `plt.subplot_mosaic` grid can mix every kind of plot:

```python
fig, axd = plt.subplot_mosaic([["map", "map", "sec"], ["prof", "ts", "taylor"]], figsize=(20, 11))
pp.plot_map(clim.isel(depth=0), ax=axd["map"])
pp.plot_section(sec, x="lat", ax=axd["sec"])
pp.plot_profile(prof, ax=axd["prof"])
pp.plot_ts([ts, ts_obs], labels=["model", "WOA"], ax=axd["ts"])
pp.taylor_diagram({"A": a, "B": b}, woa, ax=axd["taylor"])
pp.plot_comparison(model, obs, axes=[ax1, ax2, ax3])   # three existing axes
fig, ax = pp.plot_profile(prof, fig=existing_figure)    # one axes filling a given figure
```

`pp.plotting.get_fig_ax(ax, fig, figsize, projection=None, polar=False)` gives
the same behaviour to your own plotting functions.

## Reusing regridding weights

For many fields on the same target grid, build the weights once:

```python
rg = pp.RegularRegridder(grid, lon=woa.lon, lat=woa.lat, method="idw", k=4)
no3_1deg, o2_1deg = rg(ds.NO3), rg(ds.O2)
```

## Module layout

| module | content |
|---|---|
| `grid.py` | `ORCAGrid` (mesh mask, halo, masks, areas, volumes, regions, nearest point) |
| `datasets.py` | `model_files`, `machine_config`, `obs_files`, `observation_status`, `download_settings` (from `datasets.yaml`) |
| `paths.py` | data folder and file locations: `data_dir`, `set_data_dir`, `move_data_dir`, `data_dir_info`, `pypisces-data` command, `obs_path`, `mask_path`, `MASK_FILES` |
| `io.py` | `open_nemo` (XIOS files → standard dims `time, depth, y, x`, land masked; lazy multi-file loading with dask) |
| `stats.py` | weighted statistics kernels (mean, integral, std, quantiles…) used by every reduction |
| `diagnostics.py` | horizontal/volume/vertical/zonal/meridional/time statistics, profiles, Hovmöller |
| `sections.py` | great-circle sections, zonal/meridional sections |
| `regrid.py` | `RegularRegridder`, `regrid_like`, `interp_depth`, `WOA_DEPTHS` |
| `obs.py` | `open_woa`, `to_model_units`, `to_obs_units`, `to_mol_m3`, `parse_units`, `woa_in_model_units`, `seawater_density`, `compare` |
| `glodap_mapped.py` | GLODAPv2.2016b mapped climatology: `open_glodap_mapped`, `glodap_mapped_in_model_units` |
| `mld.py` | MLD atlases, `mixed_layer_depth`, `compare_mld`, MLD plots |
| `phc.py` | PHC3.0 temperature and salinity: `open_phc` (annual, seasonal) |
| `dfe.py` | Huang et al. (2022) dissolved iron climatology: `open_dfe` |
| `datarepo.py` | pre-processed atlases of the pypisces data repository: `repo_sources`, file list and links |
| `satellite.py` | satellite NPP (CbPM, VGPM, Arctic) and chlorophyll (Johnson 2013, OC-CCI Arctic); `model_npp`, `model_surface_chl`, `npp_total` |
| `maredat.py` | MAREDAT plankton biomass: `open_maredat`, `maredat_to_model_units`, `maredat_points`, `maredat_inventory`, `maredat_layer_stats`, `plot_maredat_layers` |
| `amoc.py` | AMOC: `atlantic_mask`, `moc_offline`, `open_moc` (NEMO diaptr), `moc_at`, `amoc_strength`, `open_rapid`, `plot_moc`, `plot_moc_profile`, `plot_amoc_timeseries` |
| `chau2022.py` | Chau et al. (2022) pCO2/CO2 flux product: `download_chau2022`, `open_chau2022`, `to_chau_units`, `co2_flux_budget`, `compare_surface_carbon`, `plot_co2_flux_budget` |
| `matchup.py` | `matchup` (observations vs gridded model), `matchup_stats`, `plot_matchup`, `points_from_grid` |
| `periods.py` | model/observation periods: `check_overlap`, `align_months`, `month_index`, `climatology_note` |
| `derived.py` | cache of derived datasets in `data/derived`: `cached`, `cached_model` (model time means / climatologies), `clear_derived` |
| `cluster.py` | `start_cluster`, `stop_cluster`, `job_resources` (dask cluster sized from SLURM/PBS) |
| `regions.py` | `RegionMask`, RECCAP2 and MEOW/PPOW loaders, per-region diagnostics |
| `teos10.py` | TEOS-10 conversions (`to_teos10`, `sigma`, `freezing_temperature`), `find_model_ts`, `plot_ts` |
| `taylor.py` | `taylor_stats`, `taylor_diagram`, `TaylorDiagram` |
| `currents.py` | C-grid currents: `uv_to_t`, `rotate_to_geo`, `geo_currents`, `geostrophic_from_ssh`, `open_altimetry`, `regrid_vectors`, `vector_stats`, `kinetic_energy`, `plot_currents` |
| `benchmark.py` | `benchmark`, `plot_benchmark`, `benchmark_table`, `relative_error`, `rank_models` |
| `observations.py` | `download_observations`, catalogue (WOA23, SOCAT, GLODAP), `open_socat`, `open_glodap`, `glodap_to_grid`, `sample_model_at` |
| `carbon.py` | fCO2/pCO2 conversion, Schmidt number, K0, gas-transfer velocity, `co2_flux` |
| `cmems.py` | Copernicus Marine toolbox wrappers: `cmems_login`, `cmems_subset`, `cmems_open`, `cmems_get`, `cmems_find` |
| `nsidc0051.py` | NSIDC-0051 v2 maps: `download_nsidc0051`, `open_nsidc0051`, `nsidc0051_climatology`, `nsidc0051_area_extent`, `model_on_nsidc0051`, `plot_nsidc0051` |
| `seaice.py` | `sea_ice_area_extent`, NSIDC readers (`open_nsidc_daily`, `open_nsidc_monthly`, `load_nsidc`), `compare_sea_ice`, `plot_sea_ice`, `plot_sea_ice_edge` |
| `naturalearth.py` | Natural Earth land/coastlines used when on disk; `download_natural_earth` |
| `plotting.py` | all plots (incl. `plot_regions`); `MAP_DEFAULTS` to configure coastlines/land/seam; `compute_once` |
| `synthetic.py` | synthetic test cases: simple or tripolar ORCA2-like grids (real coastlines from a sea mask), ptrc_T/grid_T, annual and monthly WOA-like files |

## Notes and caveats

* **Units**: PISCES tracers are per volume (XIOS outputs: mmol/m³ = µmol/L);
  WOA and GLODAP nutrients/O2 per mass (µmol/kg). Compare in the model units:
  `pp.to_model_units(obs)` converts the observations (µmol/kg × ρ × 10⁻³ →
  mmol/m³), `pp.to_obs_units(model)` does the reverse. Both read the `units`
  attribute (`pp.parse_units`: "mmol/m3", "mmol m-3", "mol/L", "µmol/kg",
  "micromoles_per_kilogram"...); a model field without it is taken in
  `pp.obs.MODEL_UNITS` ("mmol/m3"; set "mol/L" for older outputs). For
  inventories, `pp.to_mol_m3(da)` converts to mol/m³ from the `units`
  attribute, so integrals come out in mol whatever the output units. ρ = 1025
  kg/m³ by default, or the actual in-situ (or potential) seawater density with
  `temp=`/`sal=` or `density=` (`pp.seawater_density`, TEOS-10): up to ~2 %
  difference at depth. In some PISCES versions/output setups NO3 and PO4 are
  written in carbon units — check your `field_def` and divide by the Redfield
  ratio if needed (`to_obs_units(da, factor=...)`).
* **Land values**: NEMO often writes 0 on land; `open_nemo(..., grid=grid)` masks
  them with `tmask` (`mask_land=False` to disable).
* **Vertical interpolation** uses the nominal 1-D level depths (partial bottom
  cells are not re-located). Model values are copied to WOA levels shallower than
  the first T level (e.g. 0 m).
* **Mesh masks with land-processor elimination** (e.g. eORCA1 runs where land-only
  subdomains were removed) have lon = lat = 0 on those land cells.
  `ORCAGrid.from_meshmask` detects them (with a warning) and rebuilds their
  coordinates: exactly in the regular part of the grid (row latitude, column
  longitude), by harmonic interpolation in the tripolar part. Maps also leave
  out any cell whose neighbours are implausibly far away, so wrong coordinates
  in a file never stretch a cell across the map.
* **Maps on the native grid** draw each cell with `pcolormesh`; very distorted
  cells near the north fold may show small artefacts at high latitude: plot the
  regridded field (`regrid_to_regular`) for publication maps of the Arctic.
* **Land is the land at sea level and is drawn over the data.** On a map of a
  level below the surface (e.g. 100 m), the shelf shallower than that level is
  not land: it stays in the background colour (white), and only the surface
  land (model `tmask` at the first level, and Natural Earth) is grey, on top of
  the ocean field. Fields on another grid (e.g. regridded to 1°) take the
  surface land of the nearest model cell when `land_mask` is the grid, and
  `RegularRegridder` leaves a point empty when its nearest model ocean cell
  has no value at that level (`nearest_mask=False` for the former filling
  from the neighbours).
* **Precise land on maps.** `pp.plot_map(da, land="natural", scale="50m")`, or for every map
  `pp.plotting.MAP_DEFAULTS.update(land="natural", scale="50m")`; for regional
  maps `scale="10m"` after `pp.download_natural_earth(scales=("110m", "50m", "10m"))`;
  `coastlines=True` adds the coastline line.
* **Land and "no data" on maps.** The map background is white (`background`):
  cells without a value that are not land (sea ice, polar night, regions an
  atlas does not cover...) stay white, while land is drawn in grey
  (`land_color` "0.6"), without a coastline line, so the two cannot be
  confused. The land comes from Natural Earth when its shapefile is on disk,
  and from the model mask when one is given: `pp.plot_map(da, land_mask=grid)`,
  or once for every map, `pp.plotting.MAP_DEFAULTS["land_mask"] = grid` (fields
  of other shapes ignore it). With neither, cells without a value are drawn
  in grey as before, with a warning. Nothing is downloaded at plot time (safe
  on HPC compute nodes). Download it
  once on a machine with internet access: `pp.download_natural_earth()` (110m
  and 50m land and coastlines, ~2.5 MB, into `<data>/cartopy`; `scales=("110m",
  "50m", "10m")` for detailed regional maps). It tries the Natural Earth server,
  then the GitHub copy; shapefiles that cartopy downloaded itself are used too.
  The resolution follows the map size (110m global, 50m regional, 10m below
  ~5°) among those on disk. `pp.plotting.MAP_DEFAULTS` changes the behaviour:
  `land` = `"auto"` (default: Natural Earth land only, at 110m or the
  crudest scale on disk; the model land only when Natural Earth is not on
  disk — with no `land_mask`, the grid of this session with the field's shape
  is used), `"natural"` (Natural Earth
  land only, at the resolution suited to the map extent or `scale`; model land
  under real sea then shows as white), `True` (always,
  cartopy downloads if needed), `"mask"` (model land only) or `False`; `coastlines` = `False` (default),
  `"auto"` (Natural Earth if on disk) or `True`; `land_color` (`"0.6"`);
  `background` (`"white"`, "no data"); `land_mask` (e.g. the grid);
  `scale` = `"auto"`, `"110m"`, `"50m"`, `"10m"`.
* Model and observations must be on the same grid for Taylor statistics: regrid
  the model first (`regrid_like` / `RegularRegridder` + `interp_depth`).
* Vector (U/V) points are not treated; the toolkit targets T-point tracers and diagnostics.

## Demo and tests

```bash
python examples/demo.py                       # synthetic case (data/synthetic) -> examples/figures/
python examples/demo.py --mesh mesh_mask.nc --ptrc "ORCA2_1m_*_ptrc_T.nc" [--gridT "ORCA2_1m_*_grid_T.nc"]
                                              # observations from data/obs, masks from data/masks
pytest tests
```
