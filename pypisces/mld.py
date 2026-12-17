"""Mixed-layer depth (MLD): observed climatologies and model evaluation.

Atlases (downloaded once into ``<data>/obs/mld``, see
:func:`pypisces.download_observations` with ``mld=True``):

* **de Boyer Montégut (2023)**, SEANOE, doi:10.17882/91774 (CC BY 4.0):
  monthly climatology, 1° x 1°, from ~7 million Argo and World Ocean
  Database profiles (1970-2021); MLD = depth where the potential density
  exceeds its value at 10 m by 0.03 kg/m3. Versions v2023 (default) and
  v2022. Variable ``mld_dr003`` (time, lat, lon) in m, plus ``n_obs`` and a
  land/ocean ``mask``.
* **Sallée et al. (2021)**, Zenodo, doi:10.5281/zenodo.5776180 (CC BY 4.0):
  MLD climatology 1970-2018 (``GlobalML_Climato_1970_2018.mat``) built with
  the method of Sallée et al. (2021, Nature 591, 592-598) without the trend,
  and optionally the 1970-2018 trends (``GlobalML_Trend_1970_2018.mat``).
  MATLAB files: the MLD array and its coordinates are detected automatically
  (MATLAB v5 or v7.3/HDF5); pass the names if the detection fails
  (:func:`mat_inventory` lists the content).

Model MLD: the NEMO output (``mldr10_3`` = 0.03 kg/m3 from 10 m, the same
criterion as de Boyer Montégut; ``mldr10_1`` = 0.01 kg/m3; CMIP ``mlotst``)
or computed from the model temperature and salinity with
:func:`mixed_layer_depth` and the same criterion as the atlas.
"""
from __future__ import annotations

import os
import re
import warnings

import numpy as np
import xarray as xr

DEBOYER_URLS = {
    "v2023": "https://www.seanoe.org/data/00806/91774/data/103667.tar",
    "v2022": "https://www.seanoe.org/data/00806/91774/data/97836.tar",
}
DEBOYER_CITATION = ("de Boyer Montégut, C. (2023). Mixed layer depth climatology computed with a density threshold "
                    "criterion of 0.03 kg/m3 from 10 m depth value. SEANOE. https://doi.org/10.17882/91774 ; "
                    "de Boyer Montégut et al. (2004), JGR 109, C12003, doi:10.1029/2004JC002378")
SALLEE_URLS = {
    "climatology": "https://zenodo.org/records/5776180/files/GlobalML_Climato_1970_2018.mat?download=1",
    "trends": "https://zenodo.org/records/5776180/files/GlobalML_Trend_1970_2018.mat?download=1",
}
SALLEE_CITATION = ("Sallée, J.-B., Pellichero, V., Akhoudas, C., Pauthenet, E., Vignes, L., Schmidtko, S., "
                   "Naveira Garabato, A., Sutherland, P. and Kuusela, M. (2021). Summertime increases in upper-ocean "
                   "stratification and mixed-layer depth. Nature 591, 592-598, doi:10.1038/s41586-021-03303-x ; "
                   "data: doi:10.5281/zenodo.5776180")

#: NEMO / CMIP names of the model MLD and their criterion
#: (density threshold in kg/m3, reference depth in m), in order of preference.
MODEL_MLD_NAMES = {
    "mldr10_3": (0.03, 10.0), "mlotst": (0.03, 10.0), "somxl030": (0.03, 10.0), "mld_dr003": (0.03, 10.0),
    "mldr10_1": (0.01, 10.0), "somxl010": (0.01, 10.0), "mldr0_3": (0.03, 0.0), "mldr0_1": (0.01, 0.0),
    "mldkz5": (None, None), "somixhgt": (None, None),
}
ATLAS_CRITERION = (0.03, 10.0)


# ------------------------------------------------------------- catalogue
def mld_sources(deboyer=("v2023",), sallee=True, sallee_trends=True):
    """:class:`~pypisces.observations.ObsSource` entries of the MLD atlases."""
    from .observations import ObsSource
    src = []
    for v in deboyer or ():
        src.append(ObsSource(
            name=f"mld_deboyer_{v}", url=DEBOYER_URLS[v], filename=os.path.join("mld", f"mld_dr003_ref10m_{v}.nc"),
            group="MLD", description=f"de Boyer Montégut MLD climatology {v}, 0.03 kg/m3 from 10 m, monthly, 1 deg",
            citation=DEBOYER_CITATION))
    if sallee:
        src.append(ObsSource(
            name="mld_sallee2021", url=SALLEE_URLS["climatology"],
            filename=os.path.join("mld", "GlobalML_Climato_1970_2018.mat"), group="MLD",
            description="Sallée et al. (2021) MLD climatology 1970-2018 (MATLAB)", citation=SALLEE_CITATION,
            expect_netcdf=False))
    if sallee_trends:
        src.append(ObsSource(
            name="mld_sallee2021_trends", url=SALLEE_URLS["trends"],
            filename=os.path.join("mld", "GlobalML_Trend_1970_2018.mat"), group="MLD",
            description="Sallée et al. (2021) 1970-2018 trends of MLD and stratification (MATLAB)",
            citation=SALLEE_CITATION, expect_netcdf=False))
    return src


def _standard(mld, lon, lat, month, attrs, extra=None):
    """Standard atlas Dataset: ``mld`` (month, lat, lon), lat ascending,
    lon in [-180, 180) ascending."""
    ds = xr.Dataset({"mld": (("month", "lat", "lon"), np.asarray(mld, "float32"))},
                    coords={"month": ("month", np.asarray(month, int)), "lat": ("lat", np.asarray(lat, float)),
                            "lon": ("lon", (np.asarray(lon, float) + 180) % 360 - 180)})
    for k, v in (extra or {}).items():
        ds[k] = v
    ds = ds.sortby("lat").sortby("lon")
    m = ds["mld"]
    ds["mld"] = m.where((m > 0) & (m < 6000))
    ds["mld"].attrs.update(long_name="mixed-layer depth", units="m", positive="down")
    ds.attrs.update(attrs)
    return ds


# ---------------------------------------------------------------- readers
def open_mld_deboyer(path=None, version="v2023", min_obs=0):
    """de Boyer Montégut MLD climatology as a Dataset: ``mld`` (month, lat,
    lon) in m, ``n_obs`` (profiles per cell and month) and ``mask``.

    ``path``: the netCDF file (default: the downloaded one in
    ``<data>/obs/mld``). ``min_obs``: hide cells with fewer profiles (the
    mapping fills them by optimal interpolation otherwise)."""
    from .paths import obs_path
    path = obs_path(f"mld_deboyer_{version}") if path is None else os.fspath(path)
    if not os.path.exists(path):
        import glob
        cand = sorted(glob.glob(os.path.join(os.path.dirname(path), f"*dr003*{version}*.nc")))
        if not cand:
            raise FileNotFoundError(f"{path} not found: run pp.download_observations(mld=True) first")
        path = cand[0]
    with xr.open_dataset(path, decode_times=False) as raw:
        raw = raw.load()
    var = next((v for v in raw.data_vars if v.lower().startswith("mld")), None)
    if var is None:
        raise ValueError(f"no MLD variable in {path}: {list(raw.data_vars)}")
    tdim = next(d for d in raw[var].dims if d not in ("lat", "lon"))
    m = raw[var].transpose(tdim, "lat", "lon")
    extra = {}
    if "n_obs" in raw:
        extra["n_obs"] = (("month", "lat", "lon"), raw["n_obs"].transpose(tdim, "lat", "lon").values)
        if min_obs:
            m = m.where(raw["n_obs"].transpose(tdim, "lat", "lon").values >= min_obs)
    if "mask" in raw:
        extra["mask"] = (("lat", "lon"), raw["mask"].values.astype(bool))
    ds = _standard(m.values, raw["lon"].values, raw["lat"].values, np.arange(1, m.sizes[tdim] + 1),
                   {"title": f"de Boyer Montégut MLD climatology {version}", "criterion": "density 0.03 kg/m3, 10 m",
                    "threshold": 0.03, "ref_depth": 10.0, "citation": DEBOYER_CITATION, "source_file": path,
                    **({"time_coverage": "1970–2021"} if version == "v2023" else {})},
                   extra)
    return ds


def read_mat(path, names=None):
    """Content of a MATLAB file as ``{name: numpy array}`` (structures
    flattened as ``struct.field``), for MATLAB v5 (scipy) and v7.3 (HDF5,
    h5py; arrays transposed back to MATLAB's order). ``names``: read only
    the fields whose name (full ``struct.field`` or last part, any case) is
    listed, which avoids loading every array of a large v7.3 file."""
    path = os.fspath(path)
    wanted = None if names is None else {str(n).lower() for n in names}

    def keep(flat):
        return wanted is None or flat.lower() in wanted or flat.split(".")[-1].lower() in wanted
    with open(path, "rb") as f:
        head = f.read(512)
    out = {}
    if head[:8] == b"\x89HDF\r\n\x1a\n" or b"MATLAB 7.3" in head[:128]:   # v7.3 = HDF5 (after a 512-byte header)
        import h5py

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and not name.startswith("#refs#") and keep(name.replace("/", ".")):
                if obj.dtype.kind in "fiub" and obj.dtype.names is None:
                    a = obj[()]
                    out[name.replace("/", ".")] = np.squeeze(np.asarray(a).T if np.ndim(a) > 1 else np.asarray(a))
        with h5py.File(path, "r") as h:
            h.visititems(visit)
        return out
    from scipy.io import loadmat
    from scipy.io.matlab import mat_struct
    raw = loadmat(path, squeeze_me=True, struct_as_record=False)

    def walk(prefix, v):
        if isinstance(v, mat_struct):
            for k in v._fieldnames:
                walk(f"{prefix}.{k}", getattr(v, k))
        elif not keep(prefix):
            return
        elif isinstance(v, np.ndarray) and v.dtype.kind in "fiub":
            out[prefix] = np.squeeze(v)
        elif np.isscalar(v) and isinstance(v, (int, float, np.number)):
            out[prefix] = np.asarray(v)
    for k, v in raw.items():
        if not k.startswith("__"):
            walk(k, v)
    return out


def _value_summary(a):
    """min, median, max, NaN share and most frequent value (with its share) of an array."""
    a = np.asarray(a, float).ravel()
    fin = a[np.isfinite(a)]
    out = {"nan_%": round(100 * (1 - fin.size / max(a.size, 1)), 1)}
    if fin.size:
        sample = fin if fin.size <= 2_000_000 else fin[:: fin.size // 2_000_000 + 1]
        vals, counts = np.unique(sample, return_counts=True)
        k = int(np.argmax(counts))
        out.update(min=float(fin.min()), median=float(np.median(sample)), max=float(fin.max()),
                   most_frequent=float(vals[k]), most_frequent_pct=round(100 * counts[k] / sample.size, 1))
    return out


def mat_inventory(path, stats=True):
    """Numeric arrays of a MATLAB file: a table (pandas) with the shape and,
    with ``stats``, min / median / max, NaN share and most frequent value
    (a fill value such as 0, 500 or -999 shows up there). Use it to pick
    ``variable=``, ``lon=``, ``lat=`` of :func:`open_mld_sallee`."""
    import pandas as pd
    content = read_mat(path)
    rows = []
    for k, v in content.items():
        row = {"name": k, "shape": tuple(np.shape(v))}
        if stats and np.size(v) > 1:
            row.update(_value_summary(v))
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")


_LON = re.compile(r"(^|[._])(lon|lons|long|longitude|xlon|lon_?grid|x)$", re.I)
_LAT = re.compile(r"(^|[._])(lat|lats|latitude|ylat|lat_?grid|y)$", re.I)
_BAD = re.compile(r"(std|err|trend|slope|nb|^n_|_n$|count|nobs|n_obs|mask|sig|unc|pval|lon|lat|median|year|"
                  r"temp|sal|psal|stratif)", re.I)
#: names of the MLD arrays in the Sallée et al. (2021) files (structures ``MLClimato`` and ``MLtrend``)
SALLEE_VARIABLE = "ML_depth"
SALLEE_TREND_VARIABLE = "ML_depth_trend"


def _axis_1d(a, axis):
    """1-D axis from a 1-D vector or a regular 2-D (meshgrid) array."""
    a = np.asarray(a, float)
    if a.ndim == 1:
        return a
    if a.ndim == 2:
        for take in (a[0, :], a[:, 0]):
            if np.unique(np.round(take, 6)).size == take.size:
                other = a[:, 0] if take is a[0, :] else a[0, :]
                if np.allclose(other, other[0]):
                    return take
        return a[0, :] if axis == "lon" else a[:, 0]
    return np.ravel(a)


def open_mld_sallee(path=None, variable=None, lon=None, lat=None, cache=True, verbose=True):
    """Sallée et al. (2021) MLD climatology (``GlobalML_Climato_1970_2018.mat``)
    as a Dataset ``mld`` (month, lat, lon) in m, with ``mld_stderror``.

    The file holds a structure ``MLClimato`` with ``lon`` (720), ``lat``
    (337) and monthly fields (12 x 337 x 720): ``ML_depth`` (used),
    ``ML_temp``, ``ML_psal``, stratification fields, their ``_stderror``,
    ``medianyear`` and ``nbobs``. ``variable`` (default ``ML_depth``),
    ``lon``, ``lat`` select other fields (names from :func:`mat_inventory`);
    in another file without ``ML_depth`` the MLD array is guessed. Only the
    needed fields are read. Depths stored as negative numbers are made
    positive.

    ``cache``: the standardised climatology is kept in ``<data>/derived``
    (netCDF), so the large MATLAB file is parsed only once."""
    from .paths import obs_path
    from .derived import cached
    path = obs_path("mld_sallee2021") if path is None else os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run pp.download_observations(mld=True) first")
    stem = os.path.splitext(os.path.basename(path))[0]
    ds = cached(f"mld_sallee2021_{stem}", lambda: _read_sallee(path, variable, lon, lat), sources=[path],
                params={"path": os.path.abspath(path), "variable": variable, "lon": lon, "lat": lat, "reader": 4},
                cache=cache, verbose=False)
    if verbose:
        m = ds["mld"].values
        fin = m[np.isfinite(m)]
        msg = (f"Sallée et al. MLD: variable {ds.attrs.get('source_variable')!r} of {os.path.basename(path)}, "
               f"lon {ds.attrs.get('source_lon')!r}, lat {ds.attrs.get('source_lat')!r}")
        if fin.size:
            msg += f"; median {np.median(fin):.0f} m, range {fin.min():.0f}-{fin.max():.0f} m"
        print(msg)
        others = ds.attrs.get("other_candidates", "")
        if fin.size:
            vals, counts = np.unique(np.round(fin, 3), return_counts=True)
            k = int(np.argmax(counts))
            if counts[k] / fin.size > 0.2:
                print(f"  WARNING: {100 * counts[k] / fin.size:.0f}% of the values equal {vals[k]:g} m: probably "
                      f"not the MLD field, or a fill value. Check pp.mat_inventory(path) and pass variable=..."
                      + (f" (other monthly arrays: {others})" if others else ""))
    return ds


def _find(content, name):
    """Key of ``content`` matching ``name`` (full ``struct.field`` or last part, any case), or None."""
    if name is None:
        return None
    n = str(name).lower()
    return next((k for k in content if k.lower() == n or k.split(".")[-1].lower() == n), None)


def _read_sallee(path, variable, lon, lat):
    want = variable or SALLEE_VARIABLE
    names = [want, f"{want}_stderror", lon or "lon", lat or "lat"]
    content = read_mat(path, names=names)              # only these fields (the file has ~18 large arrays)
    key = _find(content, want)
    if key is None or (lon is None and not any(_LON.search(k) for k in content)):
        content = read_mat(path)                       # another layout: everything, then guess
        key = _find(content, variable) if variable else None
    else:
        variable = key
    inv = "\n".join(f"  {k}: {np.shape(v)}" for k, v in content.items())
    lon_name = (_find(content, lon) or lon) if lon else next((k for k in content if _LON.search(k)), None)
    lat_name = (_find(content, lat) or lat) if lat else next((k for k in content if _LAT.search(k)), None)
    for n in (lon_name, lat_name):
        if n is not None and n not in content:
            raise ValueError(f"{n!r} not in {path}; pass lon=, lat= among: {list(content)}")
    if lon_name is None or lat_name is None:
        raise ValueError(f"longitude/latitude not found in {path}; pass lon=, lat= among:\n{inv}")
    lo = _axis_1d(content[lon_name], "lon")
    la = _axis_1d(content[lat_name], "lat")
    if variable is not None:
        variable = _find(content, variable) or variable
        if variable not in content:
            raise ValueError(f"{variable!r} not in {path}; available:\n{inv}")
    if variable is None:
        monthly = [k for k, v in content.items() if np.ndim(v) == 3 and 12 in np.shape(v)
                   and {lo.size, la.size} <= set(np.shape(v))]
        last = lambda k: k.split(".")[-1]                                          # noqa: E731
        clean = lambda k: re.sub(r"mld|ml_?depth", "", last(k), flags=re.I)      # noqa: E731
        cand = [k for k in monthly if re.search(r"mld|ml_?depth", last(k), re.I) and not _BAD.search(clean(k))]
        if not cand:                                   # no MLD-like name: never counts, years, T, S, stratification
            cand = [k for k in monthly if not _BAD.search(last(k))]
        if not cand:
            raise ValueError(f"no monthly MLD array (12 x {la.size} x {lo.size}) found in {path}; "
                             f"pass variable= among:\n{inv}")
        cand.sort(key=lambda k: (not re.search(r"ml_?depth$|mld$|clim|mean", k.split(".")[-1], re.I), len(k)))
        variable = cand[0]
        others = ", ".join(cand[1:6])
    else:
        others = ""
    a = np.asarray(content[variable], float)
    shape = list(a.shape)
    try:
        im = shape.index(12)
        ilat = next(i for i, n in enumerate(shape) if n == la.size and i != im)
        ilon = next(i for i, n in enumerate(shape) if n == lo.size and i not in (im, ilat))
    except StopIteration:
        raise ValueError(f"cannot match the dimensions {shape} of {variable!r} with lon ({lo.size}) and lat "
                         f"({la.size})") from None
    a = np.transpose(a, (im, ilat, ilon))
    sign = -1.0 if np.nanmedian(a) < 0 else 1.0
    a = sign * a
    err_key = _find(content, variable.split(".")[-1] + "_stderror")
    extra = {}
    if err_key is not None and np.shape(content[err_key]) == tuple(shape):
        e = np.transpose(np.asarray(content[err_key], float), (im, ilat, ilon))
        extra["mld_stderror"] = (("month", "lat", "lon"), e.astype("float32"))
    ds = _standard(a, lo, la, np.arange(1, 13),
                     {"title": "Sallée et al. (2021) MLD climatology 1970-2018", "time_coverage": "1970–2018",
                      "citation": SALLEE_CITATION,
                      "source_file": path, "source_variable": variable, "source_lon": lon_name,
                      "source_lat": lat_name, "other_candidates": others,
                      "criterion": "Sallée et al. (2021): density threshold method of the paper"}, extra=extra)
    if "mld_stderror" in ds:
        ds["mld_stderror"] = ds["mld_stderror"].where(ds["mld"].notnull())
        ds["mld_stderror"].attrs.update(long_name="standard error of the mixed-layer depth", units="m")
    return ds


def open_mld_sallee_trend(path=None, variable=SALLEE_TREND_VARIABLE, climatology=None, cache=True):
    """Sallée et al. (2021) 1970-2018 MLD trends (``GlobalML_Trend_1970_2018.mat``,
    structure ``MLtrend``) as a Dataset ``mld_trend`` (month, lat, lon) with
    ``mld_trend_stderror``, in the units of the file (see Sallée et al. 2021).

    The trend file has no coordinates: ``lon``/``lat`` come from the
    climatology file (``climatology``, default the downloaded one), which
    has the same 337 x 720 grid. ``variable``: ``ML_depth_trend`` (default),
    or e.g. ``ML_0_200stratif_trend``, ``ML_BaseMLstratif_trend``."""
    from .paths import obs_path
    from .derived import cached
    path = obs_path("mld_sallee2021_trends") if path is None else os.fspath(path)
    clim = obs_path("mld_sallee2021") if climatology is None else os.fspath(climatology)
    for f in (path, clim):
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} not found: run pp.download_observations(mld=True) first")

    def compute():
        coords = read_mat(clim, names=["lon", "lat"])
        lo = _axis_1d(coords[next(k for k in coords if _LON.search(k))], "lon")
        la = _axis_1d(coords[next(k for k in coords if _LAT.search(k))], "lat")
        base = variable.split(".")[-1].replace("_trend", "")
        content = read_mat(path, names=[variable, f"{base}_stderror"])
        key = _find(content, variable)
        if key is None:
            raise ValueError(f"{variable!r} not in {path}; available: {list(mat_inventory(path, stats=False).index)}")
        shape = list(np.shape(content[key]))
        im = shape.index(12)
        ilat = next(i for i, n in enumerate(shape) if n == la.size and i != im)
        ilon = next(i for i, n in enumerate(shape) if n == lo.size and i not in (im, ilat))
        order = (im, ilat, ilon)
        data = {"mld_trend": np.transpose(np.asarray(content[key], float), order)}
        ek = _find(content, f"{base}_stderror")
        if ek is not None and list(np.shape(content[ek])) == shape:
            data["mld_trend_stderror"] = np.transpose(np.asarray(content[ek], float), order)
        ds = xr.Dataset({k: (("month", "lat", "lon"), v.astype("float32")) for k, v in data.items()},
                        coords={"month": np.arange(1, 13), "lat": la,
                                "lon": (np.asarray(lo, float) + 180) % 360 - 180}).sortby("lat").sortby("lon")
        ds["mld_trend"].attrs.update(long_name=f"1970-2018 trend of {base} (Sallée et al. 2021)",
                                     units="as in the file (see Sallée et al. 2021)")
        ds.attrs.update(title="Sallée et al. (2021) MLD trends 1970-2018", citation=SALLEE_CITATION,
                        source_file=path, source_variable=key)
        return ds
    stem = os.path.splitext(os.path.basename(path))[0]
    return cached(f"mld_sallee2021_{stem}_{variable.split('.')[-1]}", compute, sources=[path, clim],
                  params={"variable": variable}, cache=cache, verbose=False)



ATLASES = {"deboyer_v2023": lambda: open_mld_deboyer(version="v2023"),
           "deboyer_v2022": lambda: open_mld_deboyer(version="v2022"),
           "sallee2021": lambda: open_mld_sallee()}


def open_mld_atlases(names=("deboyer_v2023", "sallee2021"), verbose=True):
    """``{name: Dataset}`` of the MLD atlases that are on disk (the others
    are skipped with a message)."""
    out = {}
    for n in names:
        try:
            out[n] = ATLASES[n]() if isinstance(n, str) else n
        except (FileNotFoundError, ValueError) as err:
            if verbose:
                print(f"MLD atlas {n} skipped: {err}")
    return out


# ----------------------------------------------------------------- model
def find_model_mld(ds, threshold=ATLAS_CRITERION[0], ref_depth=ATLAS_CRITERION[1], verbose=True):
    """Name of the model MLD variable in a grid_T Dataset, preferring the
    same criterion as the atlases (0.03 kg/m3 from 10 m). Warns when the
    criterion differs (``mldr10_1``: 0.01 kg/m3 gives shallower MLDs)."""
    present = [n for n in MODEL_MLD_NAMES if n in ds.data_vars]
    if not present:
        present = [v for v in ds.data_vars if re.search(r"mld|mixed.?layer|mlotst|somxl", v + ds[v].attrs.get(
            "long_name", ""), re.I)]
        if not present:
            raise KeyError("no mixed-layer depth variable in the dataset: compute it from temperature and salinity "
                           "with pp.mixed_layer_depth(T, S)")
        return present[0]
    exact = [n for n in present if MODEL_MLD_NAMES[n] == (threshold, ref_depth)]
    name = exact[0] if exact else present[0]
    if not exact and verbose:
        crit = MODEL_MLD_NAMES.get(name)
        warnings.warn(f"model MLD {name!r} uses another criterion ({crit}) than the atlas "
                      f"({threshold} kg/m3 from {ref_depth} m): compute it with pp.mixed_layer_depth(T, S) "
                      "for a like-for-like comparison", stacklevel=2)
    return name


def _mld_profile(sig, z, bottom, threshold, ref_depth):
    """Vectorised threshold MLD along the last axis (depth)."""
    sig = np.asarray(sig, float)
    z = np.asarray(z, float)
    nz = sig.shape[-1]
    valid = np.isfinite(sig)
    # reference density: linear interpolation at ref_depth (first level if shallower)
    zr = np.clip(ref_depth, z[0], z[-1])
    k = int(np.clip(np.searchsorted(z, zr) - 1, 0, nz - 2))
    w = (zr - z[k]) / (z[k + 1] - z[k]) if z[k + 1] > z[k] else 0.0
    sref = sig[..., k] * (1 - w) + sig[..., k + 1] * w
    sref = np.where(np.isfinite(sref), sref, sig[..., k])
    target = sref + threshold
    below = (z[None, :] > zr) if sig.ndim > 1 else (z > zr)
    hit = valid & (sig >= target[..., None]) & below
    has = hit.any(axis=-1)
    i = np.argmax(hit, axis=-1)                      # first level where the threshold is passed
    i0 = np.clip(i - 1, 0, nz - 1)
    s1 = np.take_along_axis(sig, i[..., None], -1)[..., 0]
    s0 = np.take_along_axis(sig, i0[..., None], -1)[..., 0]
    z1, z0 = z[i], z[i0]
    z0 = np.maximum(z0, zr)
    s0 = np.where(z[i0] < zr, sref, s0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(s1 > s0, (target - s0) / (s1 - s0), 1.0)
    mld = z0 + np.clip(frac, 0, 1) * (z1 - z0)
    # never reached: mixed down to the last valid level (bottom)
    last = nz - 1 - np.argmax(valid[..., ::-1], axis=-1)
    deepest = z[last] if bottom is None else np.minimum(np.asarray(bottom, float), z[last])
    mld = np.where(has, mld, deepest)
    return np.where(valid[..., 0], mld, np.nan)


def mixed_layer_depth(temp, sal, threshold=0.03, ref_depth=10.0, temp_kind="auto", sal_kind="auto", bottom=None):
    """Mixed-layer depth (m) from temperature and salinity profiles: the
    depth where the potential density σ0 (TEOS-10) exceeds its value at
    ``ref_depth`` by ``threshold`` kg/m3 (de Boyer Montégut et al. 2004),
    linearly interpolated between levels; the bottom depth where the
    threshold is never reached.

    ``temp``/``sal``: DataArrays with a ``depth`` dimension, on the ORCA
    grid (from :func:`open_nemo`) or a regular grid (WOA), any other dims
    (time...). ``bottom``: optional bathymetry (m) to cap the MLD.

    Note: the MLD of monthly-mean profiles is usually shallower than the
    monthly mean of the instantaneous MLD (the averaging smooths the
    stratification); prefer the MLD computed online by NEMO (``mldr10_3``)
    when it is available.
    """
    from .teos10 import to_teos10, sigma
    ts = to_teos10(temp, sal, temp_kind=temp_kind, sal_kind=sal_kind)
    sig = sigma(ts["SA"], ts["CT"], 0)
    z = sig["depth"].values.astype(float)
    order = np.argsort(z)
    sig = sig.isel(depth=order)
    z = z[order]
    kw = dict(threshold=threshold, ref_depth=ref_depth)
    if bottom is None:
        out = xr.apply_ufunc(lambda s: _mld_profile(s, z, None, **kw), sig, input_core_dims=[["depth"]],
                             dask="parallelized", output_dtypes=[float])
    else:
        out = xr.apply_ufunc(lambda s, b: _mld_profile(s, z, b, **kw), sig, bottom, input_core_dims=[["depth"], []],
                             dask="parallelized", output_dtypes=[float])
    return out.assign_attrs(long_name=f"mixed-layer depth (sigma0 + {threshold} kg/m3 from {ref_depth:g} m)",
                            units="m", threshold=threshold, ref_depth=ref_depth)


# -------------------------------------------------------------- comparison
SEASONS = {"JFM": (1, 2, 3), "AMJ": (4, 5, 6), "JAS": (7, 8, 9), "OND": (10, 11, 12)}


def model_mld_climatology(mld, period=None):
    """Monthly climatology (month, y, x) of a model MLD time series
    (already a climatology if it has a ``month`` dimension)."""
    if "month" in mld.dims:
        return mld
    if period is not None:
        mld = mld.sel(time=slice(str(period[0]), str(period[1])))
    return mld.groupby("time.month").mean("time").assign_attrs(mld.attrs)


def mld_on_atlas(model_clim, grid, atlas, method="idw"):
    """Model MLD climatology (month, y, x) regridded onto an atlas grid
    (month, lat, lon), masked where the atlas has no value."""
    from .regrid import RegularRegridder
    rg = RegularRegridder(grid, lon=atlas["lon"].values, lat=atlas["lat"].values, method=method)
    out = rg(model_clim)
    return out.where(atlas["mld"].notnull()).assign_attrs(long_name="model mixed-layer depth", units="m")


def _stats(m, o, w):
    ok = m.notnull() & o.notnull()
    m, o, w = m.where(ok), o.where(ok), w.where(ok)
    sw = w.sum()
    mm, om = (m * w).sum() / sw, (o * w).sum() / sw
    sd_m = np.sqrt((((m - mm) ** 2) * w).sum() / sw)
    sd_o = np.sqrt((((o - om) ** 2) * w).sum() / sw)
    cov = (((m - mm) * (o - om)) * w).sum() / sw
    lm, lo = np.log10(m), np.log10(o)
    lmm, lom = (lm * w).sum() / sw, (lo * w).sum() / sw
    lcov = (((lm - lmm) * (lo - lom)) * w).sum() / sw
    lsd = np.sqrt(((((lm - lmm) ** 2) * w).sum() / sw) * ((((lo - lom) ** 2) * w).sum() / sw))
    return {"model_mean": float(mm), "obs_mean": float(om), "bias": float(mm - om),
            "rmse": float(np.sqrt((((m - o) ** 2) * w).sum() / sw)),
            "corr": float(cov / (sd_m * sd_o)), "std_ratio": float(sd_m / sd_o),
            "corr_log": float(lcov / lsd), "ratio_median": float(np.exp(np.nanmedian(np.log((m / o).values)))),
            "n": int(ok.sum())}


def compare_mld(model, grid, atlases, period=None, method="idw"):
    """Compare a model MLD with one or several atlases.

    Parameters
    ----------
    model : DataArray (time, y, x) or (month, y, x) on the ORCA grid
        (e.g. ``ds.mldr10_3`` or :func:`mixed_layer_depth`).
    atlases : ``{name: Dataset}`` from :func:`open_mld_atlases` (or one
        Dataset).
    period : optional (first, last) year of the model climatology.

    Returns
    -------
    ``(on_atlas, stats)``: ``on_atlas`` = ``{name: model climatology on the
    atlas grid}``; ``stats`` = Dataset (atlas, season) of area-weighted
    statistics: model and atlas means, bias, rmse, corr, std_ratio, corr_log
    (correlation of log10 MLD, less dominated by the deepest values),
    ratio_median (median model/atlas) and n, for all months pooled, the
    deepest month of each cell ("max", winter MLD), the shallowest ("min",
    summer) and the seasons JFM, AMJ, JAS, OND.
    """
    from .diagnostics import regular_area
    if isinstance(atlases, xr.Dataset):
        atlases = {atlases.attrs.get("title", "atlas"): atlases}
    clim = model_mld_climatology(model, period)
    from .periods import climatology_note
    src = model.sel(time=slice(str(period[0]), str(period[1]))) if period is not None and "time" in model.dims else model
    on_atlas, rows = {}, {}
    for name, at in atlases.items():
        climatology_note(f"MLD vs {name}", src, at)
        m = mld_on_atlas(clim, grid, at, method).compute()   # 12 maps on the atlas grid: small, computed once
        o = at["mld"].where(m.notnull())
        on_atlas[name] = m
        w = regular_area(o.isel(month=0)) * xr.ones_like(o)
        res = {"all months": _stats(m, o, w),
               "max (winter)": _stats(m.max("month"), o.max("month"), w.isel(month=0)),
               "min (summer)": _stats(m.min("month"), o.min("month"), w.isel(month=0))}
        for s, months in SEASONS.items():
            sel = dict(month=list(months))
            res[s] = _stats(m.sel(sel), o.sel(sel), w.sel(sel))
        rows[name] = res
    seasons = list(next(iter(rows.values())))
    metrics = list(next(iter(next(iter(rows.values())).values())))
    stats = xr.Dataset({k: (("atlas", "season"), [[rows[a][s][k] for s in seasons] for a in rows])
                        for k in metrics}, coords={"atlas": list(rows), "season": seasons})
    stats.attrs["description"] = "area-weighted MLD statistics, model regridded on each atlas grid"
    return on_atlas, stats


# ----------------------------------------------------------------- plots
MLD_LEVELS = [10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000]
BIAS_LEVELS = [-500, -200, -100, -50, -20, -10, 10, 20, 50, 100, 200, 500]


def plot_mld_maps(model_on, atlas, label="model", atlas_label=None, axes=None, figsize=(19, 9.5), **map_kwargs):
    """Maps of the deepest (winter) and shallowest (summer) monthly MLD:
    model, atlas and model − atlas (rows: max, min). ``model_on`` is the
    model on the atlas grid (:func:`compare_mld`). Returns ``(fig, axes)``."""
    model_on = model_on.compute() if hasattr(model_on, "compute") else model_on   # small; plotting needs numpy
    import matplotlib.pyplot as plt
    from .plotting import plot_map
    atlas_label = atlas_label or atlas.attrs.get("title", "atlas")
    obs = atlas["mld"] if isinstance(atlas, xr.Dataset) else atlas
    if axes is None:
        import cartopy.crs as ccrs
        fig, axes = plt.subplots(2, 3, figsize=figsize, subplot_kw={"projection": ccrs.Robinson(-160)})
    else:
        fig = np.ravel(axes)[0].figure
    for row, (op, name) in enumerate((("max", "deepest month (winter)"), ("min", "shallowest month (summer)"))):
        m, o = getattr(model_on, op)("month"), getattr(obs.where(model_on.notnull()), op)("month")
        kw = dict(cmap="viridis_r", levels=MLD_LEVELS, extend="max")
        kw.update(map_kwargs)
        plot_map(m.assign_attrs(long_name="MLD", units="m"), ax=axes[row][0], title=f"{label}: {name}", **kw)
        plot_map(o.assign_attrs(long_name="MLD", units="m"), ax=axes[row][1], title=f"{atlas_label}: {name}", **kw)
        plot_map((m - o).assign_attrs(long_name="model − obs", units="m"), ax=axes[row][2], cmap="RdBu_r",
                 levels=BIAS_LEVELS, extend="both", title=f"{label} − {atlas_label}")
    return fig, axes


def plot_mld_zonal(model_on, atlases, label="model", ax=None, fig=None, figsize=(13, 5)):
    """Zonal means of the deepest (winter) and shallowest (summer) monthly
    MLD, model against each atlas. ``model_on``: ``{atlas: model on that
    atlas grid}`` or one DataArray (on the grid of the first atlas)."""
    import matplotlib.pyplot as plt
    if isinstance(atlases, xr.Dataset):
        atlases = {atlases.attrs.get("title", "atlas"): atlases}
    if not isinstance(model_on, dict):
        model_on = {next(iter(atlases)): model_on}
    model_on = {k: v.compute() for k, v in model_on.items()}          # small maps; plotting needs numpy
    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=figsize, sharey=False) if fig is None else (fig, fig.subplots(1, 2))
    else:
        fig = np.ravel(ax)[0].figure
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for a, (op, title) in zip(np.ravel(ax), (("max", "deepest month (winter)"), ("min", "shallowest month (summer)"))):
        first = True
        for i, (name, at) in enumerate(atlases.items()):
            m = model_on.get(name)
            o = at["mld"]
            if m is not None:
                o = o.where(m.notnull())
                if first:
                    a.plot(getattr(m, op)("month").mean("lon"), m["lat"], color="k", lw=2.6, label=label)
                    first = False
            a.plot(getattr(o, op)("month").mean("lon"), o["lat"], color=colors[(i + 1) % len(colors)], lw=2.2,
                   label=name)
        a.set_xscale("log")
        from matplotlib.ticker import ScalarFormatter
        a.xaxis.set_major_formatter(ScalarFormatter())
        a.xaxis.set_minor_formatter(ScalarFormatter())
        a.tick_params(axis="x", which="minor", labelsize="x-small")
        a.set_xlabel("zonal-mean MLD [m]")
        a.set_ylabel("latitude [°N]")
        a.set_title(title)
        a.grid(alpha=0.3)
        a.legend(fontsize="small")
    return fig, ax


DEFAULT_REGIONS = {
    "Labrador/Irminger Sea": (-60, -25, 52, 65), "North Atlantic subtropics": (-60, -20, 20, 35),
    "Equatorial Pacific": (-170, -90, -5, 5), "North Pacific": (150, -130, 35, 50),
    "Southern Ocean (SAZ)": (-180, 180, -55, -40), "Antarctic zone": (-180, 180, -65, -58),
}


def plot_mld_seasonal(model_on, atlases, regions=None, label="model", axes=None, figsize=None):
    """Seasonal cycle of the area-mean MLD in regions: ``regions`` =
    ``{name: (lon_min, lon_max, lat_min, lat_max)}`` (default
    :data:`DEFAULT_REGIONS`; lon_min > lon_max crosses the dateline) or a
    :class:`~pypisces.RegionMask` on the atlas grid."""
    if isinstance(model_on, dict):
        model_on = {k: v.compute() for k, v in model_on.items()}
    elif hasattr(model_on, "compute"):
        model_on = model_on.compute()
    import matplotlib.pyplot as plt
    from .diagnostics import regular_area
    from .regions import RegionMask
    if isinstance(atlases, xr.Dataset):
        atlases = {atlases.attrs.get("title", "atlas"): atlases}
    if not isinstance(model_on, dict):
        model_on = {next(iter(atlases)): model_on}
    if regions is None:
        regions = DEFAULT_REGIONS

    def masks_for(at):
        """Region masks on the grid of one atlas."""
        if isinstance(regions, RegionMask):
            return {r: regions.mask(r) for r in regions.regions}
        lon, lat = at["lon"], at["lat"]
        out = {}
        for r, (x0, x1, y0, y1) in regions.items():
            inlon = (lon >= x0) & (lon <= x1) if x0 <= x1 else (lon >= x0) | (lon <= x1)
            out[r] = inlon & (lat >= y0) & (lat <= y1)
        return out
    masks = masks_for(next(iter(atlases.values())))
    n = len(masks)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    if axes is None:
        fig, axes = plt.subplots(nrow, ncol, figsize=figsize or (5 * ncol, 3.6 * nrow), squeeze=False)
    else:
        fig = np.ravel(axes)[0].figure
    axl = np.ravel(axes)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    per_atlas = {name: masks_for(at) for name, at in atlases.items()}
    for a, r in zip(axl, masks):
        drawn = False
        for i, (name, at) in enumerate(atlases.items()):
            mk = per_atlas[name][r]
            w = regular_area(at["mld"].isel(month=0))
            mod = model_on.get(name)
            o = at["mld"].where(mod.notnull()) if mod is not None else at["mld"]
            wk = w.where(mk)
            ov = (o * wk).sum(("lat", "lon")) / (wk * o.notnull()).sum(("lat", "lon"))
            a.plot(o["month"], ov, marker="o", ms=5, color=colors[(i + 1) % len(colors)], label=name)
            if mod is not None and not drawn:
                mv = (mod * wk).sum(("lat", "lon")) / (wk * mod.notnull()).sum(("lat", "lon"))
                a.plot(mod["month"], mv, color="k", lw=2.6, label=label)
                drawn = True
        a.set_title(r, fontsize="medium")
        a.set_xticks(range(1, 13))
        a.set_xticklabels(list("JFMAMJJASOND"))
        a.invert_yaxis()
        a.set_ylabel("MLD [m]")
        a.grid(alpha=0.3)
    for a in axl[n:]:
        a.set_visible(False)
    axl[0].legend(fontsize="small")
    return fig, axes
