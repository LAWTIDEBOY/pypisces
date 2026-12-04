"""GLODAPv2.2016b mapped climatology (Lauvset et al. 2016, ESSD 8, 325-340).

1° x 1° climatologies on 33 depth surfaces, from the GLODAPv2 bottle data
(1972-2013), mapped with DIVA. TCO2 and pH are normalised to the year 2002;
``Cant`` is the anthropogenic carbon in 2002 and ``PI_TCO2`` the
pre-industrial TCO2. Downloaded with ``pp.download_observations(
glodap_mapped=True)`` (official NOAA NCEI archive, GEOMAR mirror; ~213 MB)
into ``<data>/obs/glodap/mapped``.

:func:`glodap_mapped_in_model_units` converts the concentrations from
µmol/kg to mol/L (PISCES units) with the seawater density computed
(TEOS-10) from the GLODAP temperature and salinity of each cell, and keeps
the result in ``<data>/derived`` so it is computed only once.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import xarray as xr

#: Main variables: name -> (long name, units, converted to mol/L).
GLODAP_MAPPED_VARIABLES = {
    "TCO2": ("dissolved inorganic carbon (normalised to 2002)", "umol/kg", True),
    "PI_TCO2": ("pre-industrial dissolved inorganic carbon", "umol/kg", True),
    "Cant": ("anthropogenic carbon (2002)", "umol/kg", True),
    "TAlk": ("total alkalinity", "umol/kg", True),             # µeq/kg -> eq/L
    "NO3": ("nitrate", "umol/kg", True),
    "PO4": ("phosphate", "umol/kg", True),
    "silicate": ("silicate", "umol/kg", True),
    "oxygen": ("dissolved oxygen", "umol/kg", True),
    "pHtsinsitutp": ("pH, total scale, in situ temperature and pressure", "1", False),
    "pHts25p0": ("pH, total scale, 25 °C and 0 dbar", "1", False),
    "OmegaA": ("aragonite saturation state, in situ", "1", False),
    "OmegaC": ("calcite saturation state, in situ", "1", False),
    "temperature": ("seawater temperature", "degC", False),
    "salinity": ("practical salinity", "1", False),
}
#: The 33 standard depth surfaces (m) of the mapped product.
GLODAP_DEPTHS = np.array([0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000,
                          1100, 1200, 1300, 1400, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500], float)
CITATION = ("Lauvset, S. K. et al. (2016). A new global interior ocean mapped climatology: the 1° x 1° GLODAP "
            "version 2. Earth Syst. Sci. Data 8, 325-340, doi:10.5194/essd-8-325-2016")
#: Model (PISCES) names of the GLODAP variables, for comparisons.
PISCES_NAMES = {"TCO2": "DIC", "TAlk": "Alkalini", "NO3": "NO3", "PO4": "PO4", "silicate": "Si", "oxygen": "O2"}


def glodap_mapped_dir(create=False):
    """``<data>/obs/glodap/mapped``."""
    from .paths import obs_dir
    return obs_dir("glodap", "mapped", create=create)


def glodap_mapped_files(directory=None):
    """netCDF files of the mapped product found in ``directory``."""
    d = glodap_mapped_dir() if directory is None else os.fspath(directory)
    return sorted(set(glob.glob(os.path.join(d, "*GLODAPv2*2016b*.nc")) + glob.glob(os.path.join(d, "*Mapped*.nc"))))


def _standardise(ds):
    """Dims (depth, lat, lon); depth in m; lon in [-180, 180) ascending."""
    ren = {}
    for d in ds.dims:
        dl = d.lower()
        if "depth" in dl:
            ren[d] = "depth"
        elif dl in ("lat", "latitude", "y"):
            ren[d] = "lat"
        elif dl in ("lon", "longitude", "x"):
            ren[d] = "lon"
    ds = ds.rename(ren)
    for c, std in (("latitude", "lat"), ("longitude", "lon")):
        if c in ds.variables and std not in ds.coords:
            ds = ds.rename({c: std}) if c not in ds.dims else ds
    # depth values: a "Depth" variable, a numeric depth coordinate, or the 33 standard surfaces
    depth = None
    for name in ("Depth", "depth", "depth_surface"):
        if name in ds.variables and ds[name].dims == ("depth",) and float(ds[name].max()) > 100:
            depth = ds[name].values.astype(float)
            break
    if depth is None:
        if ds.sizes.get("depth") != GLODAP_DEPTHS.size:
            raise ValueError(f"cannot find the depths of the {ds.sizes.get('depth')} surfaces")
        depth = GLODAP_DEPTHS
    ds = ds.drop_vars([v for v in ("Depth", "depth_surface", "depth") if v in ds.variables])
    ds = ds.assign_coords(depth=("depth", depth, {"units": "m", "positive": "down"}))
    if "lat" in ds.variables and ds["lat"].ndim == 1:
        ds = ds.set_coords("lat")
    if "lon" in ds.variables and ds["lon"].ndim == 1:
        ds = ds.set_coords("lon").assign_coords(lon=(ds["lon"] + 180) % 360 - 180)
    return ds.sortby("lon").sortby("lat")


def open_glodap_mapped(directory=None, variables=None, errors=False):
    """Read the GLODAPv2.2016b mapped climatology as one Dataset
    (depth, lat, lon) with the main variables of
    :data:`GLODAP_MAPPED_VARIABLES` (``errors=True`` adds the ``*_error``
    mapping-error fields). Reads the per-variable files of the official
    archive or the single file of the ERDDAP mirror."""
    files = glodap_mapped_files(directory)
    if not files:
        raise FileNotFoundError(f"no GLODAPv2.2016b mapped files in {directory or glodap_mapped_dir()}: run "
                                "pp.download_observations(glodap_mapped=True) first")
    wanted = list(GLODAP_MAPPED_VARIABLES) if variables is None else list(variables)
    out = {}
    for f in files:
        with xr.open_dataset(f, decode_times=False) as d:
            d = d.load()
        d = _standardise(d)
        for v in d.data_vars:
            base = v[:-6] if v.endswith("_error") else v
            if base in wanted and (v == base or errors) and set(d[v].dims) == {"depth", "lat", "lon"}:
                out[v] = d[v].transpose("depth", "lat", "lon")
    missing = [v for v in wanted if v not in out]
    if not out:
        raise ValueError(f"none of {wanted} found in {files}")
    ds = xr.Dataset(out)
    for v in ds.data_vars:
        base = v[:-6] if v.endswith("_error") else v
        lname, units, _ = GLODAP_MAPPED_VARIABLES.get(base, (v, ds[v].attrs.get("units", ""), False))
        ds[v].attrs.update(long_name=lname + (" (mapping error)" if v.endswith("_error") else ""), units=units)
    if "temperature" in ds:
        ds["temperature"].attrs["standard_name"] = "sea_water_temperature"
    if "salinity" in ds:
        ds["salinity"].attrs["standard_name"] = "sea_water_salinity"
    ds.attrs.update(title="GLODAPv2.2016b mapped climatology", citation=CITATION,
                    missing_variables=",".join(missing))
    return ds


def glodap_mapped_in_model_units(directory=None, variables=None, density_kind="insitu", errors=False,
                                 temp_kind="insitu", cache=True, overwrite=False, verbose=True, units=None):
    """GLODAPv2.2016b mapped climatology with the concentrations converted
    from µmol/kg to the model units (``units``, default
    ``pp.obs.MODEL_UNITS``: mmol/m3; alkalinity from µeq/kg to meq/m3), using the
    seawater density of each cell computed (TEOS-10) from the GLODAP
    temperature and salinity.

    Parameters
    ----------
    variables : subset (default: all). Temperature and salinity are always
        read (needed for the density).
    density_kind : "insitu" (ρ at the pressure of each depth surface,
        default) or "potential" (ρ at 0 dbar).
    temp_kind : kind of the GLODAP ``temperature`` ("insitu" by default,
        the GLODAPv2 bottle temperature; "potential" otherwise).
    errors : also convert the ``*_error`` fields.
    cache : read/write the result in ``<data>/derived`` (computed once).

    Returns
    -------
    Dataset: concentrations in the model units, the other variables unchanged (pH,
    Ω, temperature, salinity), plus ``density`` (kg/m3).
    """
    from .derived import cached
    from . import obs as _obs
    from .obs import seawater_density
    target = units or _obs.MODEL_UNITS
    tfac = _obs.parse_units(target)[1]                 # target -> mol/m3
    names = list(GLODAP_MAPPED_VARIABLES) if variables is None else list(variables)
    read = sorted(set(names) | {"temperature", "salinity"})
    files = glodap_mapped_files(directory)

    def compute():
        ds = open_glodap_mapped(directory, read, errors=errors)
        rho = seawater_density(ds["temperature"].assign_attrs(standard_name="sea_water_temperature"),
                               ds["salinity"], kind=density_kind,
                               temp_kind="insitu" if temp_kind == "insitu" else "potential", sal_kind="practical")
        rho = rho.transpose("depth", "lat", "lon")
        out = xr.Dataset(attrs=dict(ds.attrs))
        for v in ds.data_vars:
            base = v[:-6] if v.endswith("_error") else v
            if base not in names and base not in ("temperature", "salinity"):
                continue
            convert = GLODAP_MAPPED_VARIABLES.get(base, ("", "", False))[2]
            if convert:
                unit = target.replace("mol", "eq") if base == "TAlk" else target
                out[v] = (ds[v] * rho * (1e-6 / tfac)).astype("float32").assign_attrs(
                    ds[v].attrs, units=unit, unit_conversion=f"umol/kg -> {unit} with the {density_kind} density "
                                                             "from GLODAP temperature and salinity (TEOS-10)")
            else:
                out[v] = ds[v]
        out["density"] = rho.astype("float32").assign_attrs(units="kg/m3",
                                                              long_name=f"{density_kind} seawater density (TEOS-10)")
        out.attrs.update(title=f"GLODAPv2.2016b mapped climatology in model units ({target})",
                         density_kind=density_kind)
        return out

    name = f"glodap_v2_2016b_mapped_{_obs.units_tag(target)}_{density_kind}" + ("_errors" if errors else "")
    if directory is not None and os.path.abspath(directory) != os.path.abspath(glodap_mapped_dir()):
        import hashlib     # files from another folder (e.g. synthetic) get their own cache
        name += "_" + hashlib.sha1(os.path.abspath(directory).encode()).hexdigest()[:8]
    params = {"variables": sorted(names), "density_kind": density_kind, "errors": errors, "temp_kind": temp_kind,
              "units": target}
    return cached(name, compute, sources=files, params=params, overwrite=overwrite, cache=cache, verbose=verbose)
