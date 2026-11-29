# data/masks/

Region masks distributed with pypisces, used by default (no path needed).

| file | used by | source |
|---|---|---|
| `RECCAP2_region_masks_all_v20221025.nc` | `pp.reccap2_masks(target=grid)`, `pp.reccap2_subregions(target=grid)` | RECCAP2-ocean shared resources, <https://github.com/RECCAP2-ocean/R2-shared-resources> (`data/regions/`). Biomes from Fay & McKinley (2014), ESSD 6, 273-284. |
| `meow/Marine_Ecoregions_Of_the_World__MEOW_.*` | `pp.meow_ppow_masks(pp.masks_dir("meow", "Marine_Ecoregions_Of_the_World__MEOW_.shp"), grid, ...)` | WWF/TNC Marine Ecoregions of the World. Spalding et al. (2007), BioScience 57, 573-583. |
| `WWF_Arctic.geojson` | `pp.wwf_arctic_masks(target=grid)` | Arctic-only adaptation of the WWF marine ecoregions, including the central Arctic basins (27 regions). Coordinates in metres, north-polar Lambert azimuthal equal-area centred on 90°W (`pp.WWF_ARCTIC_CRS`). |

Files downloaded on demand are also written here but not versioned, for
example `meow_ppow.geojson` (UNEP-WCMC MEOW/PPOW, `pp.download_meow_ppow()`,
UNEP-WCMC General Data License).

Cite the original sources when you use these masks.
