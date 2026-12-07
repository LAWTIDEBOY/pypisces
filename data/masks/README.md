# data/masks/

The region masks. Their locations are defined once in `pypisces/paths.py`
(`MASK_FILES`, `pp.mask_path(name)`), so no path has to be given.

| name | location | in git? | used by |
|---|---|---|---|
| `wwf_arctic` | `WWF_Arctic.geojson` | **yes** (custom Arctic-only WWF mask) | `pp.wwf_arctic_masks(target=grid)` |
| `reccap2` | `RECCAP2_region_masks_all_v20221025.nc` | no, downloaded the first time | `pp.reccap2_masks(target=grid)`, `pp.reccap2_subregions(target=grid)` |
| `meow_ppow` | `meow_ppow/*.shp` (+ `.shx .dbf .prj .cpg`) | no, downloaded the first time | `pp.meow_masks(grid, ...)` (MEOW), `pp.ppow_masks(grid, ...)` (PPOW) |

**MEOW and PPOW are one shapefile** (UNEP-WCMC WCMC036, 269 features: 232
MEOW coastal ecoregions and 37 PPOW pelagic provinces, told apart by the
attribute `TYPE`). `pp.meow_masks` keeps the MEOW features (levels
`ecoregion`, `province`, `realm`), `pp.ppow_masks` the PPOW features (levels
`province`, `realm`, `biome`).

**The data folder is checked first.** `pp.mask_status()` shows what is there
(present / to download) without downloading anything. `pp.download_masks()`
downloads only what is missing and prints nothing when everything is
present; it returns `{"wwf_arctic", "reccap2", "meow_ppow"}` paths.

* The download goes through the UNEP-WCMC web service page by page, with a
  progress line (polygons, MB, elapsed time) and retries. The polygons are
  simplified on the server to 0.01° (~1 km, far below an ORCA cell), which
  makes the download many times smaller:
  `pp.download_meow_ppow(simplify=None)` gets the full resolution (slow).
* Any shapefile in `meow_ppow/` is used, whatever its name. To install it by
  hand (HPC node without internet), copy the `.shp/.shx/.dbf/.prj` files there.
* Files of earlier pypisces versions are moved without downloading: a
  MEOW+PPOW shapefile in `meow/` (or `ppow/`) goes to `meow_ppow/`, and a
  `meow_ppow.geojson` is converted to a shapefile there.
* If the server cannot be reached and nothing is on disk, the entry is None,
  with a one-line message.
* Shapefiles are read and written with pyshp: geopandas is not needed.

Sources (cite them when you use the masks):
* **WWF_Arctic.geojson**: Arctic-only adaptation of the WWF marine ecoregions,
  including the central Arctic basins (27 regions). Coordinates in metres,
  north-polar Lambert azimuthal equal-area centred on 90°W (`pp.WWF_ARCTIC_CRS`).
* **RECCAP2**: RECCAP2-ocean shared resources,
  <https://github.com/RECCAP2-ocean/R2-shared-resources> (`data/regions/`);
  biomes from Fay & McKinley (2014), ESSD 6, 273-284.
* **MEOW**: Spalding et al. (2007), BioScience 57, 573-583: 232 ecoregions,
  62 provinces, 12 realms (coast and shelf).
* **PPOW**: Spalding et al. (2012), Ocean & Coastal Management 60, 19-30:
  37 pelagic provinces, 4 realms, 7 biomes.
* Both from UNEP-WCMC (2007, 2012), dataset WCMC036, UNEP-WCMC General Data
  License (contact UNEP-WCMC for commercial use).
