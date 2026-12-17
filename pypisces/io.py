"""Reading NEMO-PISCES (XIOS) output files."""
from __future__ import annotations

import glob as _glob
import os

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


#: Files larger than this (bytes) are opened with dask even when ``chunks`` is
#: not given, so that diagnostics stream through them chunk by chunk.
LAZY_THRESHOLD = 512 * 2**20
#: From this number of files on, metadata are read in parallel (``parallel=True``)
#: when a dask distributed client is running.
PARALLEL_MIN_FILES = 8
#: Target size of the automatic dask chunks (dask's ``array.chunk-size``).
AUTO_CHUNK_SIZE = "128MiB"

_STD_KEEP = ("time_centered", "time_centered_bounds", "time_counter_bounds")


def _distributed_client():
    """True when a dask.distributed client is active and its workers are
    separate processes (started by a nanny). Workers that are threads of this
    process (``LocalCluster(processes=False)``) share the netCDF4/HDF5 library,
    which is not thread-safe: files are then opened serially."""
    try:
        from distributed import get_client
        workers = get_client().scheduler_info().get("workers", {})
        return bool(workers) and all(w.get("nanny") for w in workers.values())
    except Exception:
        return False


def _file_dims(path, **kwargs):
    """Dimensions of a netCDF file (metadata only)."""
    kw = {k: v for k, v in kwargs.items() if k in ("engine", "group", "backend_kwargs")}
    with xr.open_dataset(path, decode_times=False, decode_coords=False, **kw) as d:
        return dict(d.sizes)


def _std_name(dim):
    from .grid import DIM_ALIASES
    for std, aliases in DIM_ALIASES.items():
        if dim == std or dim in aliases:
            return std
    return dim


def _resolve_chunks(chunks, file_dims):
    """Translate a chunk spec using standard names (``time``, ``depth``, ``y``,
    ``x``) into the file's own dimension names (``time_counter``, ``deptht``...).

    ``"auto"`` chunks the time and depth dimensions automatically (target size
    :data:`AUTO_CHUNK_SIZE`) and keeps each horizontal field in one chunk, which
    is what the horizontal diagnostics and the regridder need.
    """
    if chunks is None:
        return None
    if isinstance(chunks, str):
        if chunks != "auto":
            raise ValueError("chunks must be a dict, {}, 'auto' or None")
        out = {}
        for d in file_dims:
            std = _std_name(d)
            out[d] = -1 if std in ("y", "x") else "auto"
        return out
    out = {}
    for k, v in dict(chunks).items():
        if k in file_dims:
            out[k] = v
            continue
        match = [d for d in file_dims if _std_name(d) == k]
        if match:
            for d in match:
                out[d] = v
        # unknown names are ignored (e.g. depth chunks for a 2-D file)
    return out


def _warn_missing_variables(seen):
    """Print which variables are missing from some of the joined files: xarray
    fills their time steps with NaN there (e.g. O2 written only some years,
    or a file pattern catching files of another output set)."""
    if len(seen) < 2:
        return
    allv = set().union(*(v for _, v in seen))
    for var in sorted(allv):
        miss = [os.path.basename(f) for f, v in seen if var not in v]
        if miss:
            print(f"open_nemo: {var!r} is missing from {len(miss)} of {len(seen)} files (e.g. {miss[0]}): "
                  f"its time steps from those files are NaN. Check the file pattern, or use "
                  f"pp.time_has_data(ds[{var!r}]) to keep the time steps with data.")


def _clean_time(ds):
    """Repeated time stamps (overlapping files, e.g. two runs or output sets
    covering the same months) are merged: for each value the first valid one
    is kept, so a variable present in only one of the overlapping files is
    not lost. An unsorted time axis is sorted. A message says what was done."""
    if "time" not in ds.dims or ds.sizes["time"] < 2 or "time" not in ds.indexes:
        return ds
    idx = ds.indexes["time"]
    if idx.has_duplicates:
        n = int(idx.duplicated().sum())
        timeless = [v for v in ds.data_vars if "time" not in ds[v].dims]
        bounds = [v for v in ds.data_vars if "time" in ds[v].dims and v.endswith("_bounds")]
        merged = ds.drop_vars(timeless + bounds).groupby("time").first(skipna=True)
        ds = merged.merge(ds[timeless]) if timeless else merged
        print(f"open_nemo: {n} repeated time stamps (overlapping files?) merged into {ds.sizes['time']} time steps "
              "(first valid value kept). Check the file pattern if this is not expected.")
    elif not (idx.is_monotonic_increasing or idx.is_monotonic_decreasing):
        ds = ds.sortby("time")
        print("open_nemo: time steps were not in order (file names do not sort by date?): sorted by time.")
    return ds


def time_has_data(da, dim="time"):
    """Boolean per time step: True where ``da`` holds at least one valid
    value. Only the top level is read for 3-D fields (cheap on large lazy
    datasets). Use it to drop the empty time steps of a variable missing
    from some files: ``da.isel(time=np.flatnonzero(pp.time_has_data(da)))``."""
    x = da.isel(depth=0) if "depth" in da.dims else da
    return x.notnull().any([d for d in x.dims if d != dim]).compute()


def open_nemo(paths, grid=None, chunks=None, variables=None, mask_land=True, point=None,
              parallel=None, **kwargs):
    """Open one or several NEMO/XIOS output files (``*_ptrc_T.nc``,
    ``*_diad_T.nc``, ``*_grid_T.nc``...).

    Several files are opened lazily with :func:`xarray.open_mfdataset` (dask)
    and joined along time without comparing their coordinates. Nothing is read
    until a result is computed or plotted.

    Parameters
    ----------
    paths : str, list of str
        File name, glob pattern or list of files (concatenated along time).
    grid : ORCAGrid, optional
        If given, the dataset is aligned on the grid: halo removed, 2-D
        ``lon``/``lat`` coordinates from the mesh mask, 1-D ``depth``.
    chunks : dict, "auto", {} or None
        Dask chunks. Keys may be the file's names (``time_counter``,
        ``deptht``) or the standard ones (``time``, ``depth``, ``y``, ``x``).
        ``"auto"``: time and depth chunked to about :data:`AUTO_CHUNK_SIZE`,
        horizontal fields kept whole. ``{}``: one chunk per file and variable.
        ``None`` (default): ``"auto"`` for several files or for a file larger
        than :data:`LAZY_THRESHOLD` in memory (uncompressed size of the
        variables, from the metadata); a small single file is opened without
        dask.
    variables : list of str, optional
        Keep only these variables. They are selected in each file as it is
        opened, so the other variables are never handled.
    mask_land : bool
        With a grid, set land points to NaN using the mask of the grid point
        type (``tmask``, ``umask`` or ``vmask``).
    point : {"T", "U", "V"}, optional
        Grid point type of the file. Default: detected from the depth
        dimension (``depthu``/``depthv``), the file name (``grid_U``...) or
        ``nav_lon``. U/V files get the U/V longitudes/latitudes and masks.
    parallel : bool, optional
        Open the files in parallel with dask. Default: True from
        :data:`PARALLEL_MIN_FILES` files on when a ``dask.distributed``
        client is running, else False. The netCDF4/HDF5 library is not
        thread-safe, so forcing ``parallel=True`` with the default threaded
        scheduler can crash: start a ``Client()`` first.
    **kwargs
        Passed to :func:`xarray.open_dataset` / :func:`xarray.open_mfdataset`
        (``engine="h5netcdf"``, ``preprocess``...).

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
        files = [os.fspath(f) if isinstance(f, os.PathLike) else f for f in paths]
    if not files:
        raise FileNotFoundError(f"no file matches {paths!r}")

    def _size(f):
        """Size of the file in memory: the larger of its size on disk and the
        uncompressed size of its (selected) variables, read from the metadata
        (a compressed netCDF4 file can be several times larger in memory)."""
        try:
            size = os.path.getsize(f)
        except (OSError, TypeError):
            return 0
        try:
            kw = {k: v for k, v in kwargs.items() if k in ("engine", "group", "backend_kwargs")}
            with xr.open_dataset(f, decode_times=False, decode_coords=False, **kw) as d:
                names = [v for v in (variables or d.data_vars) if v in d.data_vars]
                size = max(size, sum(d[v].size * d[v].dtype.itemsize for v in names))
        except Exception:                  # noqa: BLE001  (not netCDF, unreadable metadata: size on disk)
            pass
        return size

    single = len(files) == 1
    if chunks is None and (not single or _size(files[0]) > LAZY_THRESHOLD):
        chunks = "auto"
    file_dims = _file_dims(files[0], **kwargs) if chunks is not None else {}
    chunks = _resolve_chunks(chunks, file_dims)

    user_pre = kwargs.pop("preprocess", None)
    pre = user_pre
    if variables is not None:
        keep = list(variables)

        def pre(d, _user=user_pre):
            if _user is not None:
                d = _user(d)
            names = [v for v in keep if v in d.variables]
            missing = set(keep) - set(names)
            if missing:
                raise KeyError(f"variables not found in {d.encoding.get('source', 'file')}: {sorted(missing)}")
            names += [v for v in _STD_KEEP if v in d.data_vars and v not in names]
            return d[names]

    seen = []                                      # (file, data variables) of each file, for the check below

    def recording(d, _pre=pre):
        seen.append((d.encoding.get("source", "?"), set(d.data_vars)))
        return _pre(d) if _pre is not None else d

    def _open():
        if single and chunks is None:
            d = xr.open_dataset(files[0], **kwargs)
            return pre(d) if pre is not None else d
        if single:
            d = xr.open_dataset(files[0], chunks=chunks, **kwargs)
            return pre(d) if pre is not None else d
        time_dim = next((d for d in file_dims if _std_name(d) == "time"), "time_counter")
        par = (len(files) >= PARALLEL_MIN_FILES and _distributed_client()) if parallel is None else parallel
        return xr.open_mfdataset(files, combine="nested", concat_dim=time_dim,
                                 data_vars="minimal", coords="minimal", compat="override",
                                 join="override", combine_attrs="override",
                                 chunks=chunks, parallel=par, preprocess=pre if par else recording, **kwargs)

    try:
        import dask
        with dask.config.set({"array.chunk-size": AUTO_CHUNK_SIZE}):
            ds = _open()
    except ImportError:
        if chunks is not None:
            raise ImportError("opening several or large files lazily needs dask: pip install 'dask[array]'")
        ds = _open()
    _warn_missing_variables(seen)

    point = (point or _detect_point(ds, files, grid)).upper()
    ds = standardize_dims(ds)
    if "time_centered" in ds.variables and "time" in ds.dims and ds["time_centered"].dims == ("time",):
        # XIOS: time_counter may be the start of the averaging period;
        # time_centered is what we want to plot against.
        ds = ds.assign_coords(time=np.asarray(ds["time_centered"].values)).drop_vars("time_centered")
    ds = _clean_time(ds)
    if variables is not None:   # bounds kept by the per-file selection
        ds = ds.drop_vars([v for v in _STD_KEEP if v in ds.variables])
    if grid is not None:
        ds = grid.align(ds, point=point)
        if mask_land:  # NEMO often writes 0 (not _FillValue) on land
            for v in ds.data_vars:
                da = ds[v]
                if {"y", "x"} <= set(da.dims) and ("depth" not in da.dims or da.sizes["depth"] == grid.ds.sizes["depth"]):
                    ds[v] = grid.wet(da, point=point).assign_attrs(da.attrs, grid_point=point)
    # the files read, kept on every variable: pp.cached_model() recomputes its cache when they change
    src = ";".join(os.path.abspath(f) for f in files if isinstance(f, str))
    for v in ds.data_vars:
        ds[v].attrs["source_files"] = src
    return ds.assign_attrs(source_files=src)
