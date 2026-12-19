"""
Regional masks on the ORCA grid (or on any regular lon/lat grid) and
region-by-region diagnostics.

Two external region sets are supported out of the box:

* **RECCAP2-ocean** regions (1deg netCDF, Fay & McKinley 2014 biomes per basin):
  ``RECCAP2_region_masks_all_v20221025.nc`` from
  https://github.com/RECCAP2-ocean/R2-shared-resources (data/regions).
  See :func:`reccap2_masks` and :func:`reccap2_subregions`.
* **MEOW / PPOW** - Marine Ecoregions of the World (Spalding et al. 2007,
  232 coastal ecoregions, 62 provinces, 12 realms; shelf to 200 m) and
  Pelagic Provinces of the World (Spalding et al. 2012, 37 provinces,
  4 realms, 7 biomes), UNEP-WCMC dataset WCMC036: one shapefile (269
  features, attribute TYPE = "MEOW" or "PPOW") in ``<data>/masks/meow_ppow/``.
  See :func:`download_meow_ppow`, :func:`meow_masks` and :func:`ppow_masks`.

Any other gridded mask (:meth:`RegionMask.from_regular`) or polygon set
(:meth:`RegionMask.from_polygons`, GeoJSON / shapefile / GeoPackage) can be
used the same way.

A :class:`RegionMask` stores one integer code per grid cell (0 = no region)
and the code -> name table. It gives boolean masks for one or several
regions, masks data, and runs any pypisces diagnostic region by region,
returning a ``region`` dimension (e.g. mean profiles of every biome in one
call).

The package is split into ``core`` (:class:`RegionMask`), ``polygons`` (reading and writing
polygon files), ``download`` (RECCAP2 and MEOW/PPOW files), ``reccap2``, ``meow`` and ``wwf``
(the region sets). Every function is also reachable directly from :mod:`pypisces.regions`.
"""
import types as _types

from . import core
from . import polygons
from . import download
from . import reccap2
from . import meow
from . import wwf

# every name of the parts, private ones included, stays reachable as before the split
for _m in (core, polygons, download, reccap2, meow, wwf,):
    globals().update({_k: _v for _k, _v in vars(_m).items()
                      if not _k.startswith("__") and not isinstance(_v, _types.ModuleType) and _k != "annotations"})
del _m
