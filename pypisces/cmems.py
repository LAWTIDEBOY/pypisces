"""
Copernicus Marine Service (CMEMS) data through the official
**Copernicus Marine Toolbox** (``pip install copernicusmarine``, documented
at https://help.marine.copernicus.eu): thin wrappers that

* log in once (credentials stored by the toolbox in ``~/.copernicusmarine``),
* download spatio-temporal subsets to netCDF (``subset``) with
  ``skip_existing`` so a workflow can be re-run without downloading again,
* open datasets lazily without downloading (``open_dataset``),
* search the catalogue for dataset IDs (``describe``).

A free Copernicus Marine account is needed
(https://data.marine.copernicus.eu/register).

Ready-made requests (dicts usable with :func:`cmems_subset` or in
``download_observations(cmems=[...])``) are provided for the DUACS
reprocessed altimetry (SEALEVEL_GLO_PHY_L4_MY_008_047): absolute dynamic
topography ``adt``, sea-level anomaly ``sla`` and geostrophic currents
``ugos``/``vgos`` (and anomalies ``ugosa``/``vgosa``), daily or monthly at
0.125°. Read the files with :func:`pypisces.open_altimetry`.
"""
from __future__ import annotations

import os

#: Dataset IDs of the global DUACS L4 altimetry (reprocessed "my" and near-real-time "nrt").
ALTIMETRY_DAILY = "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D"
ALTIMETRY_MONTHLY = "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1M-m"
ALTIMETRY_NRT_DAILY = "cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D"

ALTIMETRY_MONTHLY_REQUEST = dict(
    name="cmems_altimetry_monthly", dataset_id=ALTIMETRY_MONTHLY,
    variables=["adt", "sla", "ugos", "vgos", "ugosa", "vgosa"],
    start_datetime="1993-01-01", end_datetime="2022-12-31",
    output_filename="duacs_l4_0.125deg_monthly_1993-2022.nc")


def _toolbox():
    import warnings
    # tqdm warns "IProgress not found" in Jupyter without ipywidgets (at import and when a bar starts):
    # harmless, a text progress bar is used instead. Only this message is silenced.
    warnings.filterwarnings("ignore", message=".*IProgress not found.*")
    try:
        import copernicusmarine
    except ImportError as err:  # pragma: no cover
        raise ImportError("the Copernicus Marine Toolbox is needed: pip install copernicusmarine") from err
    return copernicusmarine


def cmems_login(username=None, password=None, force_overwrite=False, check=True, **kwargs):
    """Store Copernicus Marine credentials once (asked interactively when
    not given; or set the environment variables
    ``COPERNICUSMARINE_SERVICE_USERNAME`` / ``..._PASSWORD``)."""
    cm = _toolbox()
    return cm.login(username=username, password=password, force_overwrite=force_overwrite,
                    check_credentials_valid=check, **kwargs)


def cmems_subset(dataset_id, variables=None, start_datetime=None, end_datetime=None, bbox=None, depth=None,
                 output_directory=None, output_filename=None, skip_existing=True, dry_run=False,
                 netcdf_compression_level=1, **kwargs):
    """Download a subset of a Copernicus Marine dataset to netCDF.

    Parameters
    ----------
    dataset_id : e.g. :data:`ALTIMETRY_MONTHLY`.
    variables : list of variable names (default: all).
    start_datetime, end_datetime : "YYYY-MM-DD" or datetimes.
    bbox : (lon_min, lon_max, lat_min, lat_max), optional.
    depth : (min, max) in m, optional.
    skip_existing : do not download again a file already present.
    **kwargs : any other ``copernicusmarine.subset`` argument (``service``,
        ``coordinates_selection_method``, ``dataset_version``, ``username``...).

    output_directory : default ``<data>/obs/cmems`` (see :mod:`pypisces.paths`).

    Returns the path of the netCDF file.
    """
    from .paths import obs_dir
    output_directory = obs_dir("cmems") if output_directory is None else os.fspath(output_directory)
    cm = _toolbox()
    args = dict(dataset_id=dataset_id, variables=variables, start_datetime=start_datetime,
                end_datetime=end_datetime, output_directory=output_directory, output_filename=output_filename,
                skip_existing=skip_existing, dry_run=dry_run, netcdf_compression_level=netcdf_compression_level)
    if bbox is not None:
        args.update(minimum_longitude=bbox[0], maximum_longitude=bbox[1],
                    minimum_latitude=bbox[2], maximum_latitude=bbox[3])
    if depth is not None:
        args.update(minimum_depth=depth[0], maximum_depth=depth[1])
    args.update(kwargs)
    os.makedirs(output_directory, exist_ok=True)
    resp = cm.subset(**args)
    path = getattr(resp, "file_path", None) or getattr(resp, "output", None)
    if path is None and output_filename:
        path = os.path.join(output_directory, output_filename)
    return str(path) if path is not None else resp


def cmems_get(dataset_id, output_directory=None, filter=None, skip_existing=True, **kwargs):
    """Download original files of a dataset (``copernicusmarine.get``), e.g.
    with ``filter="*2010*"``, into ``output_directory`` (default
    ``<data>/obs/cmems``)."""
    from .paths import obs_dir
    output_directory = obs_dir("cmems") if output_directory is None else os.fspath(output_directory)
    cm = _toolbox()
    return cm.get(dataset_id=dataset_id, output_directory=output_directory, filter=filter,
                  skip_existing=skip_existing, **kwargs)


def cmems_open(dataset_id, variables=None, start_datetime=None, end_datetime=None, bbox=None, depth=None, **kwargs):
    """Open a Copernicus Marine dataset lazily (no download) as an xarray
    Dataset; standard ``lat``/``lon`` names."""
    cm = _toolbox()
    args = dict(dataset_id=dataset_id, variables=variables, start_datetime=start_datetime, end_datetime=end_datetime)
    if bbox is not None:
        args.update(minimum_longitude=bbox[0], maximum_longitude=bbox[1],
                    minimum_latitude=bbox[2], maximum_latitude=bbox[3])
    if depth is not None:
        args.update(minimum_depth=depth[0], maximum_depth=depth[1])
    args.update(kwargs)
    ds = cm.open_dataset(**args)
    return ds.rename({k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in ds.dims})


def cmems_find(*keywords, max_results=50):
    """Search the Copernicus Marine catalogue; returns a pandas DataFrame
    of (product_id, dataset_id, title) whose metadata contain all keywords,
    e.g. ``cmems_find("duacs", "l4")`` or ``cmems_find("carbon", "surface")``."""
    import pandas as pd
    cm = _toolbox()
    cat = cm.describe(contains=list(keywords), disable_progress_bar=True)
    rows = []
    for p in cat.products:
        for d in p.datasets:
            rows.append({"product_id": p.product_id, "dataset_id": d.dataset_id, "title": p.title})
    return pd.DataFrame(rows).head(max_results)
