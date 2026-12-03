# data/masks/

The four region masks. Their locations are defined once in
`pypisces/paths.py` (`MASK_FILES`, `pp.mask_path(name)`), so no path has to
be given.

| name | location | in git? | used by |
|---|---|---|---|
| `wwf_arctic` | `WWF_Arctic.geojson` | **yes** (custom Arctic-only WWF mask) | `pp.wwf_arctic_masks(target=grid)` |
| `reccap2` | `RECCAP2_region_masks_all_v20221025.nc` | no, downloaded the first time | `pp.reccap2_masks(target=grid)`, `pp.reccap2_subregions(target=grid)` |
| `meow` | `meow/*.shp` (+ `.shx .dbf .prj .cpg`) | no, downloaded the first time | `pp.meow_masks(grid, level="ecoregion" \| "province" \| "realm")` |
| `ppow` | `ppow/*.shp` (+ `.shx .dbf .prj .cpg`) | no, downloaded the first time | `pp.ppow_masks(grid, level="province" \| "realm" \| "biome")` |

`pp.download_masks()` fetches the last three at the start of a first session
and returns `{"wwf_arctic", "reccap2", "meow", "ppow"}` paths (files already
present are skipped).

* **MEOW and PPOW come from one download** (UNEP-WCMC WCMC036, whose features
  carry `TYPE = "MEOW"` or `"PPOW"`) and are saved as two separate shapefiles,
  `meow/meow.shp` and `ppow/ppow.shp`. They are never merged on disk;
  `pp.meow_ppow_masks(None, grid)` can read both together when you want the
  full coastal + open-ocean coverage.
* A shapefile already in `meow/` or `ppow/` is used as is, whatever its name
  (e.g. `Marine_Ecoregions_Of_the_World__MEOW_.shp`), and that half is not
  downloaded again. To install them by hand (HPC node without internet), copy
  the `.shp/.shx/.dbf/.prj` files into the folder.
* If the UNEP-WCMC server cannot be reached, MEOW falls back to the official
  WWF/TNC zip (`MEOW_FINAL.zip`); PPOW has no other source, so its entry is
  None, with a one-line message.
* A `meow_ppow.geojson` left by pypisces ≤ 0.21 is split into `meow/` and
  `ppow/` without downloading, then removed.
* The shapefiles are written and read with pyshp: geopandas is not needed.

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
