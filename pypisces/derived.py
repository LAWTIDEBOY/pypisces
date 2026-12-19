"""Cache of derived datasets in the data folder.

Datasets computed from the downloaded observations (unit conversions with
the seawater density, climatologies...) are written once to
``<data>/derived/<name>.nc`` and read back afterwards. A cached file is
recomputed when one of its source files is newer, when the parameters
recorded in it differ, or with ``overwrite=True``.
"""
from __future__ import annotations

import json
import os

import numpy as np
import xarray as xr


def derived_path(name):
    """``<data>/derived/<name>.nc`` (see :mod:`pypisces.paths`)."""
    from .paths import data_dir
    return data_dir("derived", f"{name}.nc")


def cached(name, compute, sources=(), params=None, overwrite=False, cache=True, verbose=True):
    """Return ``compute()`` from the cache, computing and saving it if needed.

    Parameters
    ----------
    name : file name of the cache (without ``.nc``), e.g.
        ``"glodap_v2_2016b_mapped_molL_insitu"``.
    compute : function returning a Dataset or a named DataArray.
    sources : files it is computed from (a newer one triggers a recompute).
    params : dict of the parameters (a change triggers a recompute).
    cache : False to compute without reading or writing the cache.
    """
    if not cache:
        return compute()
    path = derived_path(name)
    key = json.dumps(params or {}, sort_keys=True, default=str)
    if os.path.exists(path) and not overwrite:
        stale = any(os.path.exists(s) and os.path.getmtime(s) > os.path.getmtime(path) for s in sources)
        try:
            with xr.open_dataset(path) as d:
                same = d.attrs.get("pypisces_params") == key
        except Exception:
            same = False
        if not stale and same:
            if verbose:
                print(f"read from cache: {path}")
            return _unwrap(xr.load_dataset(path))           # in memory, file closed (no stale handle)
    out = compute()
    ds = out.to_dataset(name=out.name or "data").assign_attrs(_dataarray=out.name or "data") \
        if isinstance(out, xr.DataArray) else out
    ds = ds.assign_attrs(pypisces_params=key, pypisces_sources=";".join(map(str, sources)))
    for obj in [ds] + [ds[v] for v in ds.variables]:              # netCDF attributes: str, numbers, arrays only
        obj.attrs = {k: (str(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in obj.attrs.items()
                     if v is not None and isinstance(v, (str, int, float, np.number, np.ndarray, list, tuple, bool, np.bool_))}
    tmp = path + ".tmp"
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype.kind in "fiu"}
    ds.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, path)
    if verbose:
        print(f"computed and saved: {path}")
    return _unwrap(xr.load_dataset(path))


def _unwrap(ds):
    name = ds.attrs.get("_dataarray")
    return ds[name] if name else ds


def clear_derived(pattern="*"):
    """Delete cached derived files matching ``pattern``; returns their paths."""
    import glob
    from .paths import data_dir
    files = sorted(glob.glob(os.path.join(data_dir("derived"), f"{pattern}.nc")))
    for f in files:
        os.remove(f)
    return files


# ------------------------------------------------------------ model fields
_MODEL_KINDS = ("mean", "climatology", "annual")


def _files_of(obj):
    files = obj.attrs.get("source_files", "")
    if not files and isinstance(obj, xr.Dataset):
        files = next((obj[v].attrs.get("source_files", "") for v in obj.data_vars), "")
    return [f for f in str(files).split(";") if f]


def cached_model(obj, kind="climatology", years=None, name=None, cache=True, overwrite=False, verbose=True):
    """Time mean, monthly climatology or annual means of model output,
    computed **once** (one pass over the files for every variable of a
    Dataset) and saved in ``data/derived``; later calls, sessions and
    notebook sections read the small saved file instead of the run.

    ``obj``: DataArray or Dataset from :func:`pypisces.open_nemo` (it records
    the files read). ``kind``: ``"mean"`` (time mean), ``"climatology"``
    (12 calendar months, dimension ``month``), ``"annual"`` (``year``,
    month-length weighted). ``years``: ``(first, last)`` to keep only these
    years. The cache is recomputed when a run file is newer than it, when
    files are added or removed, or when the arguments or the variables
    change; ``cache=False`` computes without saving, ``overwrite=True``
    forces a recompute. ``name``: cache file name (default from the
    variables, kind, years and a hash of the file list)."""
    import hashlib
    from .diagnostics import annual_mean, climatology
    if kind not in _MODEL_KINDS:
        raise ValueError(f"kind must be one of {_MODEL_KINDS}")
    files = _files_of(obj)
    if years is not None:
        y0, y1 = (years, years) if isinstance(years, int) else years
        obj = obj.sel(time=slice(str(y0), str(y1)))
        if obj.sizes.get("time", 0) == 0:
            raise ValueError(f"no time step in the years {years}")
    names = list(obj.data_vars) if isinstance(obj, xr.Dataset) else [obj.name or "data"]
    tag = hashlib.sha1(";".join(sorted(files)).encode()).hexdigest()[:8] if files else "nofiles"
    yrs = f"{years[0]}-{years[1]}" if isinstance(years, (tuple, list)) else (str(years) if years else "all")
    label = "_".join(names) if len(names) <= 4 else f"{len(names)}vars"
    name = name or f"model_{label}_{kind}_{yrs}_{tag}"
    t = obj["time"].values
    params = {"kind": kind, "years": years, "variables": names, "files": tag, "n_time": int(t.size),
              "first": str(t[0]) if t.size else "", "last": str(t[-1]) if t.size else "",
              "shape": {k: int(v) for k, v in obj.sizes.items()}}

    def compute():
        import dask
        if kind == "mean":
            out = obj.mean("time", keep_attrs=True)
        elif kind == "climatology":
            out = obj.map(climatology) if isinstance(obj, xr.Dataset) else climatology(obj)
        else:
            out = obj.map(annual_mean) if isinstance(obj, xr.Dataset) else annual_mean(obj)
        if isinstance(out, xr.Dataset):
            for v in out.data_vars:
                out[v].attrs = dict(obj[v].attrs)
        else:
            out = out.assign_attrs(obj.attrs).rename(names[0])
        out = out.assign_attrs(time_coverage=f"{str(t[0])[:7]} – {str(t[-1])[:7]}" if t.size else "",
                               pypisces_kind=kind)
        (out,) = dask.compute(out)                         # one pass over the files for every variable
        return out.drop_vars([c for c in out.coords if c in ("time_centered",)], errors="ignore")

    out = cached(name, compute, sources=files, params=params, overwrite=overwrite, cache=cache, verbose=verbose)
    return out.load() if hasattr(out, "load") else out
