# data/

Default folder for everything pypisces downloads or generates. Its contents
are not versioned (see `.gitignore`); only this file is.

```
data/
  obs/        observations from pp.download_observations()
    woa23/      World Ocean Atlas 2023 (T, S, O2, nutrients...)
    socat/      SOCAT v2026 gridded fCO2
    glodap/     GLODAPv3 merged product (+ GLODAPv2.2016b mapped)
    nsidc/      NSIDC Sea Ice Index v4 (CSV)
    cmems/      Copernicus Marine subsets (pp.cmems_subset)
    manifest.json
  masks/      region masks
    RECCAP2_region_masks_all_v20221025.nc   pp.download_reccap2() (automatic)
    meow_ppow.geojson                       pp.download_meow_ppow() (automatic)
    WWF_Arctic.geojson                      copy it here yourself
    meow/                                   optional WWF/TNC MEOW shapefile
  synthetic/  synthetic test case written by the demo and the notebook
```

Every function uses these locations by default, so no path needs to be
given: `pp.download_observations(...)`, `pp.open_woa("woa23_n00_01", "n")`,
`pp.load_nsidc()`, `pp.reccap2_subregions(target=grid)`,
`pp.wwf_arctic_masks(target=grid)`. `pp.obs_path(name)` gives the path of a
downloaded file.

To put the data somewhere else (shared disk, scratch), set the environment
variable `PYPISCES_DATA_DIR`, or call `pp.set_data_dir("/path")` at the start
of a session. When pypisces is installed without a clone (not `pip install
-e .`), the default is `~/pypisces_data`.
