"""
pypisces - post-processing of NEMO-PISCES outputs on the native ORCA grid.

Quick start
-----------
>>> import pypisces as pp
>>> grid = pp.ORCAGrid.from_meshmask("mesh_mask.nc")
>>> ds = pp.open_nemo("ORCA2_1m_*_ptrc_T.nc", grid=grid)
>>> pp.plot_map(ds.NO3.isel(time=0, depth=0))
>>> sec = pp.section(ds.O2.mean("time"), grid, [(-30, -60), (-30, 60)])
>>> pp.plot_section(sec, x="lat")
>>> zm = pp.zonal_mean(ds.NO3.mean("time"), grid)
>>> woa = pp.open_woa("woa23_all_n00_01.nc", "n")
>>> no3_obs_grid = pp.regrid_like(pp.to_obs_units(ds.NO3.mean("time")), grid, woa)
>>> pp.compare(no3_obs_grid, woa)
>>> reg = pp.reccap2_subregions("RECCAP2_region_masks_all_v20221025.nc", grid)
>>> prof = reg.mean(ds.NO3.mean("time"), grid)          # mean profile of every biome
>>> pp.plot_profile(prof.sel(region="Pacific/PEQU-E"))
"""
from .grid import ORCAGrid, standardize_dims, wrap_lon
from .io import open_nemo, time_has_data
from .diagnostics import (
    area_weights, volume_weights, layer_thickness, regular_area,
    horizontal_stat, volume_stat, vertical_stat, zonal_stat, meridional_stat, time_stat,
    horizontal_mean, volume_mean, vertical_integral, vertical_mean, total, zonal_mean, meridional_mean,
    profile, hovmoller, lat_time_hovmoller, climatology, anomaly, annual_mean,
)
from .stats import BASIC_STATS
from .sections import section, zonal_section, meridional_section, great_circle_path
from .regrid import (
    WOA_DEPTHS, PointInterpolator, RegularRegridder, OrcaRegridder, regrid_to_orca, regrid_to_regular, regrid_like, interp_depth, regular_axes,
)
from . import periods
from . import phc, dfe
from .phc import open_phc
from .dfe import open_dfe
from . import datarepo, satellite, maredat, amoc
from .amoc import (atlantic_mask, moc_offline, open_moc, moc_at, amoc_strength, open_rapid, plot_moc,
                   plot_moc_profile, plot_amoc_timeseries)
from .satellite import (open_npp_satellite, open_chl_johnson2013, open_chl_occci_arctic, open_npp_arctic, model_npp,
                        model_surface_chl, npp_total)
from .maredat import (open_maredat, maredat_to_model_units, maredat_points, maredat_inventory, available_maredat,
                      maredat_layer_stats, plot_maredat_layers)
from .periods import describe_period, check_overlap
from .obs import (open_woa, to_obs_units, to_model_units, convert_units, to_mol_m3, woa_to_model_units, parse_units, woa_in_model_units, seawater_density, compare,
                  PISCES_TO_WOA)
from .plotting import (
    plot_map, plot_depth_section, plot_section, plot_zonal_mean, plot_meridional_mean, plot_hovmoller,
    plot_profile, plot_timeseries, plot_comparison, plot_regions,
)
from .regions import (
    RegionMask, reccap2_masks, reccap2_subregions, download_reccap2, meow_ppow_masks, meow_masks, ppow_masks,
    download_meow_ppow, find_meow_ppow, mask_status, write_shapefile, download_masks, read_polygons, read_polygons_native, wwf_arctic_masks, WWF_ARCTIC_CRS,
)

from . import assessment
from .assessment import (map_comparison, on_obs_grid, assess_field, plot_basin_profiles, basin_profiles,
                         plot_zonal_comparison, zonal_comparison, plot_series_comparison, plot_taylor, summary_table,
                         area_mean_series, area_series, transect_comparison, plot_transect_taylor,
                         section_on_obs)
from .teos10 import to_teos10, sigma, pressure, freezing_temperature, plot_ts, find_model_ts, oxygen_solubility, aou, potential_temperature
from .taylor import taylor_stats, taylor_diagram, TaylorDiagram
from .currents import (
    uv_to_t, rotate_to_geo, rotate_to_grid, geo_currents, geostrophic_from_ssh, geostrophic_from_adt, open_altimetry,
    regrid_vectors, kinetic_energy, vector_stats, plot_currents,
)
from .observations import (
    download_observations, observation_catalog, woa23_sources, download_file, ObsSource, open_socat, open_glodap,
    glodap_to_grid, sample_model_at,
)
from .carbon import co2_flux, fco2_from_pco2, pco2_from_fco2, schmidt_co2, k0_weiss, gas_transfer_velocity
from .cmems import cmems_login, cmems_subset, cmems_open, cmems_get, cmems_find
from .seaice import (
    sea_ice_area_extent, load_nsidc, open_nsidc_daily, open_nsidc_monthly, compare_sea_ice, plot_sea_ice,
    plot_sea_ice_edge, nsidc_sources,
)
from .paths import (data_dir, set_data_dir, move_data_dir, data_dir_info, obs_dir, masks_dir,
                    synthetic_dir, obs_path, mask_path)
from .nsidc0051 import (
    download_nsidc0051, open_nsidc0051, nsidc0051_files, nsidc0051_search, nsidc0051_login,
    nsidc0051_area_extent, nsidc0051_climatology, model_on_nsidc0051, plot_nsidc0051,
    nsidc0051_grid, nsidc0051_dir,
)
from .naturalearth import download_natural_earth
from .derived import cached, cached_model, clear_derived, derived_path
from .cluster import start_cluster, stop_cluster, job_resources
from .plotting import compute_once
from .matchup import matchup, matchup_stats, plot_matchup, points_from_grid
from .datasets import model_files, obs_files, observation_status, download_settings, datasets_config, machine_config
from .glodap_mapped import open_glodap_mapped, glodap_mapped_in_model_units
from .chau2022 import (
    download_chau2022, open_chau2022, to_chau_units, find_model_carbon, co2_flux_budget, compare_surface_carbon,
    plot_co2_flux_budget, open_takahashi2009, co2_flux_budget_table, plot_co2_flux_budget_bars,
)
from .pocflux import (
    open_poc_flux, model_poc_flux, poc_flux_matchup, poc_flux_stats, martin_b, plot_poc_flux_matchup,
    plot_poc_flux_map, pisces_goc_sinking, poc_flux_inventory, model_mineral_flux,
)
from .mld import (
    open_mld_deboyer, open_mld_sallee, open_mld_sallee_trend, open_mld_atlases, mixed_layer_depth, find_model_mld, compare_mld,
    model_mld_climatology, mld_on_atlas, plot_mld_maps, plot_mld_zonal, plot_mld_seasonal, mat_inventory,
)
from . import cmems, carbon, observations, seaice, paths, nsidc0051, naturalearth, mld, derived, glodap_mapped, chau2022, pocflux, matchup as matchups
from .benchmark import benchmark, benchmark_one, plot_benchmark, benchmark_table, relative_error, rank_models

__version__ = "0.50.0"

import os as _os
from .plotting import set_style, STYLE as PLOT_STYLE
if _os.environ.get("PYPISCES_STYLE", "pypisces").lower() not in ("matplotlib", "none", "off", "0", "default"):
    set_style()

from .limitation import *  # noqa: F401,F403
from .namelist import read_namelist, pisces_settings
from .phenology import *  # noqa: F401,F403
from .budgets import *  # noqa: F401,F403
from .cmip6 import *  # noqa: F401,F403
from .runs import *  # noqa: F401,F403
from .report import make_report
from .inventory import functions, search  # noqa: E402,F401
