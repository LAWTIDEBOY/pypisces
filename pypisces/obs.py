"""Observational gridded atlases (World Ocean Atlas...) and model-obs statistics."""
from __future__ import annotations

import glob as _glob

import numpy as np
import xarray as xr

#: WOA variable prefixes for the main PISCES tracers.
WOA_VARIABLES = {"t": "temperature", "s": "salinity", "o": "oxygen", "n": "nitrate",
                 "p": "phosphate", "i": "silicate", "A": "AOU", "O": "oxygen_saturation"}

#: Conversion of PISCES tracers stored in mol/L to WOA units (umol/kg),
#: using a constant density of 1025 kg/m3 (or the actual seawater density
#: with ``to_obs_units(..., temp=, sal=)``).  NB: in some PISCES versions /
#: output settings NO3 and PO4 are written in carbon units (mol C/L): divide
#: by the Redfield ratio (C:N = 122/16, C:P = 122) first - check field_def.
MOL_PER_L_TO_UMOL_PER_KG = 1e6 / 1.025

#: Units of the model tracers (PISCES XIOS output: mmol/m3 = µmol/L), used
#: when a model field has no ``units`` attribute and as the default target of
#: :func:`to_model_units`. Set ``pp.obs.MODEL_UNITS = "mol/L"`` for older
#: outputs written in mol/L.
MODEL_UNITS = "mmol/m3"

# concentration units -> (kind, factor): "volume" factor to mol/m3, "mass" factor to mol/kg
_UNITS = {}
for _f, _names in ((1e3, ("mol/l", "moll-1", "mol/dm3", "moldm-3", "eq/l", "eql-1")),
                   (1.0, ("mol/m3", "molm-3", "mmol/l", "mmoll-1", "eq/m3", "eqm-3", "meq/l")),
                   (1e-3, ("mmol/m3", "mmolm-3", "umol/l", "umoll-1", "micromol/l", "meq/m3", "meqm-3",
                           "ueq/l", "ueql-1", "umol/dm3")),
                   (1e-6, ("umol/m3", "umolm-3", "nmol/l", "nmoll-1"))):
    for _n in _names:
        _UNITS[_n] = ("volume", _f)
for _f, _names in ((1.0, ("mol/kg", "molkg-1", "eq/kg")),
                   (1e-3, ("mmol/kg", "mmolkg-1", "meq/kg")),
                   (1e-6, ("umol/kg", "umolkg-1", "micromoles_per_kilogram", "micromol/kg", "ueq/kg", "ueqkg-1",
                           "micro-equivalents_per_kilogram")),
                   (1e-9, ("nmol/kg", "nmolkg-1"))):
    for _n in _names:
        _UNITS[_n] = ("mass", _f)


def parse_units(units):
    """``(kind, factor)`` of a concentration unit: kind "volume" (factor to
    mol/m3) or "mass" (factor to mol/kg). Accepts the usual spellings:
    "mmol/m3", "mmol m-3", "mmol.m-3", "mol/L", "µmol/L", "umol/kg",
    "micromoles_per_kilogram", "µeq/kg"..."""
    key = (str(units).strip().lower().replace("µ", "u").replace("μ", "u").replace("**", "").replace("^", "")
           .replace(" ", "").replace(".", "").replace("³", "3").replace("⁻", "-"))
    if key not in _UNITS:
        raise ValueError(f"unknown concentration units {units!r} (e.g. 'mmol/m3', 'mol/L', 'umol/kg')")
    return _UNITS[key]
PISCES_TO_WOA = {"NO3": ("n", MOL_PER_L_TO_UMOL_PER_KG), "PO4": ("p", MOL_PER_L_TO_UMOL_PER_KG),
                 "Si": ("i", MOL_PER_L_TO_UMOL_PER_KG), "O2": ("o", MOL_PER_L_TO_UMOL_PER_KG),
                 # GLODAP carbonate system (µmol/kg; alkalinity in µeq/kg)
                 "DIC": ("tco2", MOL_PER_L_TO_UMOL_PER_KG), "Alkalini": ("talk", MOL_PER_L_TO_UMOL_PER_KG)}


def open_woa(paths, var="n", field="an", month=None):
    """Open World Ocean Atlas files (annual, seasonal or monthly).

    Parameters
    ----------
    paths : str or list
        File(s) or glob pattern, e.g. ``"woa23_all_n00_01.nc"`` or the 12
        monthly files ``"woa23_all_n[01][0-9]_01.nc"``, or a catalogue name
        of a downloaded file (``"woa23_n00_01"``, see :func:`pypisces.obs_path`).
    var : str
        WOA prefix ("t", "s", "o", "n", "p", "i") or full variable name.
    field : str
        Statistical field: "an" (objectively analysed), "mn" (mean)...

    Returns
    -------
    DataArray with dims ``([time,] depth, lat, lon)``.
    """
    import os
    from .paths import resolve_obs
    paths = resolve_obs(paths)      # catalogue name ("woa23_n00_01") -> <data>/obs/woa23/...
    files = sorted(_glob.glob(paths)) if isinstance(paths, str) else list(paths)
    files = files or [paths]
    # WOA uses "months since 1955-01-01", which is not CF-decodable
    dss = [xr.open_dataset(f, decode_times=False) for f in files]
    ds = xr.concat(dss, dim="time", data_vars="minimal", coords="minimal", compat="override",
                   join="override") if len(dss) > 1 else dss[0]        # variables without time from the first file
    name = var if var in ds.data_vars else f"{var}_{field}"
    da = ds[name]
    if "time" in da.dims:
        da = da.squeeze("time", drop=True) if da.sizes["time"] == 1 else da.assign_coords(time=np.arange(1, da.sizes["time"] + 1)).rename(time="month")
    if month is not None and "month" in da.dims:
        da = da.sel(month=month)
    s, e = ds.attrs.get("time_coverage_start"), ds.attrs.get("time_coverage_end")
    if s and e:                                        # years the climatology represents (WOA global attributes)
        da = da.assign_attrs(time_coverage=f"{str(s)[:4]}–{str(e)[:4]}")
    return da.drop_vars([c for c in da.coords if c not in da.dims], errors="ignore")


RHO0 = 1025.0


def seawater_density(temp, sal, kind="insitu", temp_kind="auto", sal_kind="auto"):
    """Seawater density (kg/m3) from temperature and salinity (TEOS-10, gsw).

    ``kind``: "insitu" (ρ(S_A, Θ, p) at the pressure of each level, the
    density that relates a concentration per volume to one per mass at
    depth) or "potential" (ρ(S_A, Θ, 0)). ``temp``/``sal`` as in
    :func:`pypisces.to_teos10`: model potential temperature and practical
    salinity, or WOA in-situ temperature (``t_an``) and salinity (``s_an``);
    the kinds are read from the CF ``standard_name`` ("auto")."""
    import gsw
    from .teos10 import to_teos10
    ts = to_teos10(temp, sal, temp_kind=temp_kind, sal_kind=sal_kind)
    p = ts["p"] if kind == "insitu" else 0.0 * ts["p"]
    if kind not in ("insitu", "potential"):
        raise ValueError("kind must be 'insitu' or 'potential'")
    rho = xr.apply_ufunc(gsw.rho, ts["SA"], ts["CT"], p, dask="parallelized", output_dtypes=[float])
    return rho.assign_attrs(long_name=f"{'in-situ' if kind == 'insitu' else 'potential'} seawater density",
                            units="kg/m3")


def _density(da, density, temp, sal, kind):
    """Density (kg/m3) aligned on ``da``: a number, a DataArray, or computed
    from ``temp``/``sal``; where it is missing (e.g. levels deeper than the
    T/S files) the constant :data:`RHO0` is used."""
    if density is None and temp is None and sal is None:
        return RHO0, "constant 1025 kg/m3"
    if density is None:
        if temp is None or sal is None:
            raise ValueError("give both temp and sal to compute the density")
        density = seawater_density(temp, sal, kind=kind)
        how = f"{kind} density from temperature and salinity (TEOS-10)"
    else:
        how = "given density"
    if isinstance(density, xr.DataArray):
        density = density.drop_vars([c for c in density.coords if c not in density.dims], errors="ignore")
        common = {d: da[d] for d in density.dims if d in da.dims and d in da.coords and d in density.coords}
        if common:
            density = density.reindex(common, method="nearest", tolerance=1e-3) if all(
                np.issubdtype(np.asarray(v).dtype, np.number) for v in common.values()) else density.reindex(common)
        density = density.fillna(RHO0)
        return density, how
    return float(density), how


def to_obs_units(da, name=None, factor=None, temp=None, sal=None, density=None, density_kind="insitu",
                 model_units=None):
    """Convert a model concentration (per volume: mmol/m3, mol/L...) to the
    WOA/GLODAP units, µmol/kg. The model units are read from
    ``da.attrs["units"]`` (or ``model_units``; default :data:`MODEL_UNITS`).

    To compare in the model units instead, convert the observations with
    :func:`to_model_units`. By default a constant density of 1025 kg/m3 is
    used. With ``temp`` and ``sal`` (on the same grid as ``da``, e.g. the
    model temperature and salinity, names from :func:`pypisces.find_model_ts`), the actual seawater density of each
    cell is used (``density_kind``: "insitu" (default) or "potential");
    ``density`` gives it directly (kg/m3, number or DataArray). ``factor``
    replaces the whole conversion (e.g. to include a Redfield ratio).
    ``name`` is not needed any more (kept for compatibility)."""
    if factor is not None:
        return (da * factor).assign_attrs(da.attrs, units="umol/kg")
    src = model_units or da.attrs.get("units") or MODEL_UNITS
    kind, f = parse_units(src)
    if kind != "volume":
        raise ValueError(f"{src!r} is not a per-volume model unit")
    rho, how = _density(da, density, temp, sal, density_kind)
    out = da * (f * 1e6) / rho              # mol/m3 * 1e6 µmol/mol / (kg/m3)
    unit = "ueq/kg" if "eq" in str(src).lower() else "umol/kg"
    return out.assign_attrs(da.attrs, units=unit, unit_conversion=f"{src} -> {unit} with {how}")


def to_model_units(da, units=None, temp=None, sal=None, density=None, density_kind="insitu", obs_units=None):
    """Convert an observed concentration (WOA, GLODAP: µmol/kg) to the model
    units, by default :data:`MODEL_UNITS` (mmol/m3), so that the model is
    compared in its own units.

    Per-mass values (µmol/kg; read from ``da.attrs["units"]`` or
    ``obs_units``, µmol/kg if absent) are multiplied by the seawater density:
    a constant 1025 kg/m3, or, with ``temp`` and ``sal`` on the same grid
    (WOA ``t_an`` in-situ temperature and ``s_an``), the TEOS-10 density of
    each cell (``density_kind`` "insitu" by default, or "potential");
    ``density`` gives it directly. Per-volume values are only rescaled.
    1 µmol/kg ≈ 1.025 mmol/m3 at 1025 kg/m3.

    >>> woa = pp.open_woa(obs_files["woa_n"], "n")                          # µmol/kg
    >>> no3 = pp.to_model_units(woa, temp=pp.open_woa(obs_files["woa_t"], "t"),
    ...                         sal=pp.open_woa(obs_files["woa_s"], "s"))     # mmol/m3
    """
    target = units or MODEL_UNITS
    tkind, tf = parse_units(target)
    if tkind != "volume":
        raise ValueError(f"model units {target!r} must be per volume (e.g. 'mmol/m3', 'mol/L')")
    src = obs_units or da.attrs.get("units") or "umol/kg"
    kind, f = parse_units(src)
    if kind == "mass":
        rho, how = _density(da, density, temp, sal, density_kind)
        out = da * (f / tf) * rho           # mol/kg * kg/m3 -> mol/m3 -> target
        how = f"with {how}"
    else:
        out = da * (f / tf)
        how = "(per-volume units, no density needed)"
    if "eq" in str(src).lower() and "eq" not in target.lower():
        target = target.replace("mol", "eq")
    return out.assign_attrs(da.attrs, units=target, unit_conversion=f"{src} -> {target} {how}")


def to_mol_m3(da, units=None):
    """A per-volume concentration in mol/m3 (eq/m3 for alkalinity), from its
    ``units`` attribute (or ``units``; default :data:`MODEL_UNITS`): mmol/m3
    x 1e-3, mol/L x 1e3... Integrals then come out in moles whatever the
    output units: ``volume_stat(to_mol_m3(ds.O2), grid, "integral")`` is in
    mol, ``vertical_stat(..., "integral")`` in mol/m2."""
    src = units or da.attrs.get("units") or MODEL_UNITS
    kind, f = parse_units(src)
    if kind != "volume":
        raise ValueError(f"{src!r} is not a per-volume unit")
    unit = "eq/m3" if "eq" in str(src).lower() else "mol/m3"
    return (da * f).assign_attrs(da.attrs, units=unit)


def convert_units(da, to, temp=None, sal=None, density=None, density_kind="insitu", from_units=None):
    """Convert a concentration to the units ``to`` (per volume: "nmol/L",
    "mmol/m3", "mol/L"...; per mass: "umol/kg"...), from its ``units``
    attribute (or ``from_units``). Between per-mass and per-volume units the
    seawater density is used (1025 kg/m3, or from ``temp``/``sal``, or
    ``density``), as in :func:`to_model_units` / :func:`to_obs_units`."""
    src = from_units or da.attrs.get("units") or MODEL_UNITS
    if parse_units(to)[0] == "volume":
        return to_model_units(da, units=to, temp=temp, sal=sal, density=density, density_kind=density_kind,
                              obs_units=src)
    out = to_obs_units(da, temp=temp, sal=sal, density=density, density_kind=density_kind, model_units=src)
    f_umolkg = parse_units(out.attrs["units"])[1]
    return (out * (f_umolkg / parse_units(to)[1])).assign_attrs(out.attrs, units=to)


def woa_to_model_units(da, temp=None, sal=None, density=None, density_kind="insitu", units=None):
    """Same as :func:`to_model_units` (kept for compatibility): WOA/GLODAP
    µmol/kg to the model units (default :data:`MODEL_UNITS`, mmol/m3)."""
    return to_model_units(da, units=units, temp=temp, sal=sal, density=density, density_kind=density_kind)


def _cos_weights(da):
    return np.cos(np.deg2rad(da["lat"])).broadcast_like(da)


def compare(model, obs, dims=("lat", "lon"), region=None):
    """Area-weighted model-observation statistics on a common regular grid.

    Returns a Dataset with ``bias`` (model - obs), ``rmse``, ``corr``
    (Pearson), ``std_ratio`` (model std / obs std) and ``n`` (number of
    valid points), reduced over ``dims`` (so per depth level if a depth
    axis remains).
    """
    model, obs = xr.align(model, obs, join="inner")
    valid = model.notnull() & obs.notnull()
    if region is not None:
        valid = valid & region
    w = _cos_weights(obs).where(valid, 0.0)
    m, o = model.where(valid), obs.where(valid)
    sw = w.sum(dims)
    mm, om = (m.fillna(0) * w).sum(dims) / sw, (o.fillna(0) * w).sum(dims) / sw
    dm, do = (m - mm).fillna(0), (o - om).fillna(0)
    vm, vo = (dm**2 * w).sum(dims) / sw, (do**2 * w).sum(dims) / sw
    cov = (dm * do * w).sum(dims) / sw
    return xr.Dataset({
        "bias": mm - om,
        "rmse": np.sqrt((((m - o).fillna(0)) ** 2 * w).sum(dims) / sw),
        "corr": cov / np.sqrt(vm * vo),
        "std_ratio": np.sqrt(vm / vo),
        "n": valid.sum(dims),
    })


def woa_in_model_units(var="n", period="00", resolution="01", density_kind="insitu", cache=True, overwrite=False,
                       verbose=True, units=None):
    """A downloaded WOA23 nutrient/oxygen field converted from µmol/kg to
    the model units (``units``, default :data:`MODEL_UNITS`: mmol/m3) with the seawater density computed from the WOA temperature and
    salinity of the same period and resolution, cached in ``<data>/derived``.

    ``var``: "n", "p", "i", "o" (or "A" AOU); ``period``: "00" annual,
    "01".."12" monthly, "13".."16" seasonal; ``resolution``: "01" (1°),
    "5d", "04" (0.25°) as in the catalogue names (``pp.obs_path``).
    Monthly T/S stop at 1500 m: deeper levels (if any) use 1025 kg/m3."""
    from .derived import cached
    from .paths import obs_path
    names = {k: f"woa23_{k}{period}_{resolution}" for k in (var, "t", "s")}
    paths = {k: obs_path(n) for k, n in names.items()}
    for k, p in paths.items():
        import os
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found: download it with pp.download_observations()")

    def compute():
        da = open_woa(paths[var], var)
        out = to_model_units(da, units=target, temp=open_woa(paths["t"], "t"), sal=open_woa(paths["s"], "s"),
                             density_kind=density_kind)
        return out.rename(f"{var}_model")

    target = units or MODEL_UNITS
    tag = units_tag(target)
    return cached(f"{names[var]}_{tag}_{density_kind}", compute, sources=list(paths.values()),
                  params={"density_kind": density_kind, "units": target}, overwrite=overwrite, cache=cache,
                  verbose=verbose)


def units_tag(units):
    """File-name tag of a unit: "mmol/m3" -> "mmolm3", "mol/L" -> "molL"."""
    return "".join(c for c in str(units).replace("µ", "u") if c.isalnum())
