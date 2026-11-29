"""Reading NEMO-PISCES (XIOS) output files."""
from __future__ import annotations

import glob as _glob

import numpy as np
import xarray as xr

from .grid import standardize_dims


def _detect_point(ds, files, grid):
    """Grid point type of a NEMO output dataset: U, V or T."""
    import os
    import re
    dims = set(ds.dims)
    if "depthu" in dims:
        return "U"
    if "depthv" in dims:
        return "V"
    name = os.path.basename(str(files[0]))
    if re.search(r"grid[_-]?U|_U\.nc$", name, re.I):
        return "U"
    if re.search(r"grid[_-]?V|_V\.nc$", name, re.I):
        return "V"
    if grid is not None and "nav_lon" in ds:   # compare with the mesh-mask positions
        lon = np.asarray(ds["nav_lon"].values, float)
        if lon.ndim == 2 and lon.shape[-1] == grid.nx_full:
            lon = lon[:, grid.xslice]
        if lon.ndim == 2 and lon.shape == grid.lon.shape:
            err = {p: np.nanmean(np.abs(((lon - grid.lonlat(p)[0].values) + 180) % 360 - 180)) for p in "TUV"}
            return min(err, key=err.get)
    return "T"


def open_nemo(paths, grid=None, chunks=None, variables=None, mask_land=True, point=None, **kwargs):
    """Open one or several NEMO/XIOS output files (``*_ptrc_T.nc``,
    ``*_diad_T.nc``, ``*_grid_T.nc``...).

    Parameters
    ----------
    paths : str, list of str
        File name, glob pattern or list of files (concatenated along time).
    grid : ORCAGrid, optional
        If given, the dataset is aligned on the grid: halo removed, 2-D
        ``lon``/``lat`` coordinates from the mesh mask, 1-D ``depth``.
    chunks : dict, optional
        Dask chunks, e.g. ``{"time": 12}``. Requires dask.
    variables : list of str, optional
        Keep only these variables.
    mask_land : bool
        With a grid, set land points to NaN using the mask of the grid point
        type (``tmask``, ``umask`` or ``vmask``).
    point : {"T", "U", "V"}, optional
        Grid point type of the file. Default: detected from the depth
        dimension (``depthu``/``depthv``), the file name (``grid_U``...) or
        ``nav_lon``. U/V files get the U/V longitudes/latitudes and masks.

    Returns
    -------
    xarray.Dataset with dimensions among ``time, depth, y, x``.
    """
    import os
    if isinstance(paths, os.PathLike):
        paths = os.fspath(paths)
    if isinstance(paths, str):
        files = sorted(_glob.glob(paths)) or [paths]
    else:
        files = list(paths)
    if len(files) == 1 and chunks is None:
        ds = xr.open_dataset(files[0], **kwargs)
    else:
        ds = xr.open_mfdataset(files, combine="nested", concat_dim="time_counter",
                               data_vars="minimal", coords="minimal", compat="override",
                               chunks=chunks or {}, **kwargs)
    if variables is not None:
        ds = ds[list(variables)]
    point = (point or _detect_point(ds, files, grid)).upper()
    ds = standardize_dims(ds)
    if "time_centered" in ds.coords and "time" in ds.dims:
        # XIOS: time_counter may be the start of the averaging period;
        # time_centered is what we want to plot against.
        ds = ds.assign_coords(time=ds["time_centered"].values).drop_vars("time_centered")
    if grid is not None:
        ds = grid.align(ds, point=point)
        if mask_land:  # NEMO often writes 0 (not _FillValue) on land
            for v in ds.data_vars:
                da = ds[v]
                if {"y", "x"} <= set(da.dims) and ("depth" not in da.dims or da.sizes["depth"] == grid.ds.sizes["depth"]):
                    ds[v] = grid.wet(da, point=point).assign_attrs(da.attrs, grid_point=point)
    return ds
