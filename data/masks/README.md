# data/masks/

Region masks. Their locations are defined once in `pypisces/paths.py`
(`MASK_FILES`, `pp.mask_path(name)`), so no path has to be given.

| name | file | in git? | used by |
|---|---|---|---|
| `wwf_arctic` | `WWF_Arctic.geojson` | **yes** (custom Arctic-only WWF mask) | `pp.wwf_arctic_masks(target=grid)` |
| `reccap2` | `RECCAP2_region_masks_all_v20221025.nc` | no, downloaded the first time | `pp.reccap2_masks(target=grid)`, `pp.reccap2_subregions(target=grid)` |
| `meow_wwf` | `meow/Marine_Ecoregions_Of_the_World__MEOW_.*` | no, downloaded the first time | `pp.meow_ppow_masks("wwf", grid, ...)` |
| `meow_ppow` | `meow_ppow.geojson` | no, downloaded the first time if the UNEP-WCMC server answers | `pp.meow_ppow_masks(target=grid, ...)` (pelagic provinces) |

`pp.download_masks()` fetches all of them at the start of a first session
(files already present are skipped). The UNEP-WCMC server is often
unreachable from HPC machines: its entry is then None, with a one-line
message, and the WWF/TNC shapefile covers the MEOW ecoregions, provinces and
realms (only the pelagic provinces need the UNEP-WCMC layer).

Sources (cite them when you use the masks):
* **WWF_Arctic.geojson**: Arctic-only adaptation of the WWF marine ecoregions,
  including the central Arctic basins (27 regions). Coordinates in metres,
  north-polar Lambert azimuthal equal-area centred on 90°W (`pp.WWF_ARCTIC_CRS`).
* **RECCAP2**: RECCAP2-ocean shared resources,
  <https://github.com/RECCAP2-ocean/R2-shared-resources> (`data/regions/`);
  biomes from Fay & McKinley (2014), ESSD 6, 273-284.
* **MEOW (WWF/TNC)**: Spalding et al. (2007), BioScience 57, 573-583. Official
  WWF zip (`MEOW_FINAL.zip`, linked from the WWF publication page), unpacked into
  `meow/`. A shapefile already in `meow/` is used as is, whatever its name
  (`meow_ecos.shp`, `Marine_Ecoregions_Of_the_World__MEOW_.shp`...): if the
  download fails (HPC node without internet), copy the `.shp/.shx/.dbf/.prj` there.
* **MEOW/PPOW (UNEP-WCMC WCMC036)**: Spalding et al. (2007, 2012), UNEP-WCMC
  General Data License.
