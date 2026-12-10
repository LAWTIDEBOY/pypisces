# data/

Default folder for everything pypisces downloads or generates. Its contents
are not versioned (see `.gitignore`), except these READMEs and the custom
Arctic WWF mask `masks/WWF_Arctic.geojson`.

```
data/
  obs/        observations from pp.download_observations()
    woa23/      World Ocean Atlas 2023 (T, S, O2, nutrients...)
    socat/      SOCAT v2026 gridded fCO2
    glodap/     GLODAPv3 merged product; mapped/: GLODAPv2.2016b mapped climatology
    nsidc/      NSIDC Sea Ice Index v4 (CSV)
    nsidc0051/  NSIDC-0051 v2 sea-ice concentration maps: <hemisphere>/<frequency>/
    mld/        MLD climatologies: de Boyer Montégut (netCDF), Sallée et al. 2021 (MATLAB)
    phc/        PHC3.0 temperature and salinity (phc3.0_annual.nc, phc3.0_seasonal.nc)
    dfe/        Huang et al. (2022) monthly dissolved iron (Monthly_dFe_V2.nc)
    pypisces_data/  pre-processed atlases of the pypisces data repository (pp.datarepo):
                npp/ (CbPM, VGPM, Arctic NPP), chl/ (Johnson 2013, OC-CCI Arctic), maredat/
    cmems/      Copernicus Marine subsets (pp.cmems_subset); chau2022/: Chau et al. (2022) pCO2 and CO2 fluxes
    manifest.json
  masks/      region masks (see masks/README.md)
    WWF_Arctic.geojson                      custom Arctic WWF mask, versioned
    RECCAP2_region_masks_all_v20221025.nc   downloaded the first time (pp.download_masks)
    meow_ppow/                              MEOW + PPOW shapefile (269 features), downloaded the first time
  derived/    datasets computed once from the observations (unit conversions, climatologies)
  cartopy/    Natural Earth land and coastlines for the maps (pp.download_natural_earth)
  synthetic/  synthetic test case written by the demo and the notebook
```

Every function uses these locations by default, so no path needs to be
given: `pp.download_observations(...)`, `pp.open_woa("woa23_n00_01", "n")`,
`pp.load_nsidc()`, `pp.reccap2_subregions(target=grid)`,
`pp.wwf_arctic_masks(target=grid)`. `pp.obs_path(name)` and
`pp.mask_path(name)` give the path of a file; all locations are defined in
`pypisces/paths.py`.

First session: `pp.download_masks()` and `pp.download_observations(...)`.

To put the data somewhere else (scratch or work file system on a cluster),
run `pypisces-data --move '$SCRATCH/pypisces_data'` once (or
`pp.move_data_dir(...)`): the data are moved and the setting is saved in
`~/.config/pypisces/config.json`. `pypisces-data --set PATH` only saves the
setting; `PYPISCES_DATA_DIR` or `pp.set_data_dir(PATH)` override it for one
job or session. When pypisces is installed without a clone (not `pip install
-e .`), the default is `~/pypisces_data`.
