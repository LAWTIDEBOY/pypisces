"""Natural Earth land and coastlines for the maps, used only when available.

Cartopy draws land and coastlines from Natural Earth shapefiles, which it
downloads on first use. On a machine without internet access (HPC compute
nodes) that download fails or hangs. pypisces therefore:

* draws Natural Earth land and coastlines only if the shapefiles are already
  on disk (``MAP_DEFAULTS["land"] = "auto"`` and ``["coastlines"] = "auto"``,
  the defaults), and never downloads at plot time;
* otherwise falls back to the land of the data itself (cells without values
  drawn in the land colour) and no coastlines;
* can download the shapefiles once, on a machine with internet access, into
  the pypisces data folder (``<data>/cartopy``, see :mod:`pypisces.paths`),
  with :func:`download_natural_earth`.

Shapefiles are searched in ``<data>/cartopy`` and in cartopy's own folders
(``cartopy.config["pre_existing_data_dir"]`` and ``["data_dir"]``), so files
that cartopy downloaded itself are used too.
"""
from __future__ import annotations

import os

import numpy as np

#: Natural Earth layers used by the maps: name -> category.
LAYERS = {"land": "physical", "coastline": "physical"}
SCALES = ("110m", "50m", "10m")
#: Natural Earth server (zip archives), as used by cartopy.
NE_URL = "https://naturalearth.s3.amazonaws.com/{scale}_{category}/ne_{scale}_{name}.zip"
#: Mirror used when the Natural Earth server cannot be reached.
GITHUB_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/{scale}_{category}/ne_{scale}_{name}.{ext}"
SHP_EXT = ("shp", "shx", "dbf", "prj", "cpg")
_configured = None


def natural_earth_dir(create=False):
    """Folder of the Natural Earth shapefiles downloaded by pypisces:
    ``<data>/cartopy`` (cartopy layout ``shapefiles/natural_earth/...``)."""
    from .paths import data_dir
    return data_dir("cartopy", create=create)


def _relpath(name, scale):
    return os.path.join("shapefiles", "natural_earth", LAYERS.get(name, "physical"), f"ne_{scale}_{name}.shp")


def _search_dirs():
    dirs = [natural_earth_dir()]
    try:
        import cartopy
        for key in ("pre_existing_data_dir", "data_dir"):
            d = cartopy.config.get(key)
            if d:
                dirs.append(os.fspath(d))
    except ImportError:  # pragma: no cover
        pass
    out = []
    for d in dirs:
        d = os.path.abspath(os.path.expanduser(d))
        if d not in out:
            out.append(d)
    return out


def natural_earth_path(name="land", scale="110m"):
    """Path of a Natural Earth shapefile on disk, or None."""
    for d in _search_dirs():
        p = os.path.join(d, _relpath(name, scale))
        if os.path.isfile(p) and os.path.isfile(p[:-4] + ".shx") and os.path.isfile(p[:-4] + ".dbf"):
            return p
    return None


def natural_earth_available(name="land", scales=SCALES):
    """Scales of a layer available on disk, e.g. ``["110m", "50m"]``."""
    return [s for s in scales if natural_earth_path(name, s) is not None]


def configure_cartopy():
    """Point cartopy to ``<data>/cartopy`` for already-downloaded shapefiles
    (``pre_existing_data_dir``), unless the user set that folder. Called by
    the plotting functions; returns the folder used."""
    global _configured
    try:
        import cartopy
    except ImportError:  # pragma: no cover
        return None
    ours = natural_earth_dir()
    cur = os.fspath(cartopy.config.get("pre_existing_data_dir") or "")
    if cur in ("", ".") or cur == _configured:
        if os.path.isdir(os.path.join(ours, "shapefiles")):
            cartopy.config["pre_existing_data_dir"] = ours
            _configured = ours
    return cartopy.config.get("pre_existing_data_dir")


def choose_scale(name, extent_deg=None, scale="auto"):
    """Scale to draw: ``scale`` if given and available, else the finest
    sensible one available for a map spanning ``extent_deg`` degrees
    (110m for global maps, 50m regional, 10m below ~5°); None if nothing is
    on disk."""
    have = natural_earth_available(name)
    if not have:
        return None
    if scale != "auto":
        return scale if scale in have else None
    if extent_deg is None or extent_deg > 90:
        wanted = ("110m", "50m", "10m")
    elif extent_deg > 5:
        wanted = ("50m", "110m", "10m")
    else:
        wanted = ("10m", "50m", "110m")
    return next(s for s in wanted if s in have)


_GEOMS = {}


def _feature(name, scale, **style):
    """Cartopy feature read straight from the shapefile on disk (no lookup
    or download by cartopy)."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.io import shapereader
    path = natural_earth_path(name, scale)
    if path not in _GEOMS:
        _GEOMS[path] = list(shapereader.Reader(path).geometries())
    return cfeature.ShapelyFeature(_GEOMS[path], ccrs.PlateCarree(), **style)


def _add_projected(ax, name, scale, zorder=1, **style):
    # A cache of projected geometries was tried in 0.30 development: little gain (the
    # cost of a global map is in the native-grid mesh) and a lot of memory, so cartopy
    # projects the Natural Earth geometries each time.
    ax.add_feature(_feature(name, scale, **style), zorder=zorder)


def add_land(ax, color="0.8", scale="auto", zorder=1, extent_deg=None):
    """Add Natural Earth land if available on disk; returns the scale used,
    or None (nothing drawn: the caller falls back to the data mask)."""
    s = choose_scale("land", extent_deg, scale)
    if s is None:
        return None
    _add_projected(ax, "land", s, facecolor=color, edgecolor="none", zorder=zorder)
    return s


def add_coastlines(ax, linewidth=0.5, color="k", scale="auto", zorder=2, extent_deg=None):
    """Add Natural Earth coastlines if available on disk; returns the scale
    used, or None."""
    s = choose_scale("coastline", extent_deg, scale)
    if s is None:
        return None
    _add_projected(ax, "coastline", s, facecolor="none", edgecolor=color, linewidth=linewidth, zorder=zorder)
    return s


def download_natural_earth(scales=("110m", "50m"), layers=("land", "coastline"), directory=None,
                           overwrite=False, verbose=True):
    """Download Natural Earth land and coastlines once, into ``<data>/cartopy``
    (or ``directory``), for maps on machines without internet access.

    Tries the Natural Earth server, then the GitHub copy of the Natural
    Earth vector repository, with the downloader of pypisces (no
    certificate check by default, see
    :data:`pypisces.observations.CHECK_CERTIFICATE`). Sizes: 110m ~0.2 MB, 50m ~3 MB, 10m
    ~25 MB per layer. Returns ``{(layer, scale): path}``.
    """
    from .observations import download_file
    base = natural_earth_dir(create=True) if directory is None else os.fspath(directory)
    out = {}
    for scale in scales:
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}")
        for name in layers:
            category = LAYERS.get(name, "physical")
            target = os.path.join(base, _relpath(name, scale))
            if os.path.isfile(target) and not overwrite:
                out[(name, scale)] = target
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            ok = False
            try:   # official Natural Earth server (zip unpacked next to the target)
                download_file(NE_URL.format(scale=scale, category=category, name=name), target,
                              expect_netcdf=False, progress=False)
                ok = os.path.isfile(target)
            except Exception as err:
                if verbose:
                    print(f"Natural Earth server failed for ne_{scale}_{name} ({type(err).__name__}); trying GitHub")
            if not ok:
                stem = target[:-4]
                for ext in SHP_EXT:
                    url = GITHUB_URL.format(scale=scale, category=category, name=name, ext=ext)
                    try:
                        download_file(url, f"{stem}.{ext}", expect_netcdf=False, progress=False)
                    except Exception:
                        if ext in ("shp", "shx", "dbf"):
                            raise
            if verbose:
                print(f"ne_{scale}_{name} -> {target}")
            out[(name, scale)] = target
    configure_cartopy()
    return out
