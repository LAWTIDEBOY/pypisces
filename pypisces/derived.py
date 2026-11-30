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
                same = d.attrs.get("pypisces_params", key) == key
        except Exception:
            same = False
        if not stale and same:
            if verbose:
                print(f"read from cache: {path}")
            return _unwrap(xr.open_dataset(path))
    out = compute()
    ds = out.to_dataset(name=out.name or "data").assign_attrs(_dataarray=out.name or "data") \
        if isinstance(out, xr.DataArray) else out
    ds = ds.assign_attrs(pypisces_params=key, pypisces_sources=";".join(map(str, sources)))
    tmp = path + ".tmp"
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype.kind in "fiu"}
    ds.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, path)
    if verbose:
        print(f"computed and saved: {path}")
    return _unwrap(xr.open_dataset(path))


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
