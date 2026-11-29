"""Default location of downloaded data (observations, region masks...).

Everything pypisces downloads goes into one data folder, so no path has to be
given anywhere::

    data/
      obs/        World Ocean Atlas, SOCAT, GLODAP, NSIDC, cmems/, manifest.json
      masks/      WWF_Arctic.geojson (versioned); RECCAP2, MEOW and MEOW/PPOW
                  (downloaded automatically the first time they are needed)
      synthetic/  synthetic test case written by the demo, notebook and tests

The data folder is, in this order:

1. the folder given to :func:`set_data_dir` (for the current session);
2. the ``PYPISCES_DATA_DIR`` environment variable;
3. ``data/`` at the root of the pypisces repository, next to ``examples/``,
   ``pypisces/`` and ``tests/``, when the package runs from a clone (the usual
   ``pip install -e .`` set-up);
4. ``~/pypisces_data`` otherwise (package installed in site-packages).
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "PYPISCES_DATA_DIR"
_override = None


def repository_root():
    """Root of the pypisces source tree, or None when the package is not
    running from a clone (installed in site-packages)."""
    root = Path(__file__).resolve().parent.parent
    if (root / "pyproject.toml").is_file() and (root / "pypisces").is_dir():
        return root
    return None


def set_data_dir(path):
    """Use ``path`` as the data folder for the rest of the session
    (``None`` restores the default)."""
    global _override
    _override = None if path is None else Path(os.path.expanduser(os.fspath(path))).resolve()


def data_dir(*parts, create=True):
    """Path of the data folder (or of a sub-folder/file inside it), as a
    string. Folders are created when ``create`` is True; for a file path
    (with an extension), only its parent folder is created."""
    if _override is not None:
        base = _override
    elif os.environ.get(ENV_VAR):
        base = Path(os.path.expanduser(os.environ[ENV_VAR])).resolve()
    else:
        root = repository_root()
        base = root / "data" if root is not None else Path.home() / "pypisces_data"
    path = base.joinpath(*parts) if parts else base
    if create:
        folder = path.parent if path.suffix else path
        folder.mkdir(parents=True, exist_ok=True)
    return str(path)


def obs_dir(*parts, create=True):
    """``<data>/obs``: observational datasets (``download_observations``)."""
    return data_dir("obs", *parts, create=create)


def masks_dir(*parts, create=True):
    """``<data>/masks``: region masks (RECCAP2, MEOW/PPOW, WWF Arctic)."""
    return data_dir("masks", *parts, create=create)


#: Location of each region mask inside ``<data>/masks`` (single definition,
#: used by every function that needs a mask).
MASK_FILES = {
    "reccap2": "RECCAP2_region_masks_all_v20221025.nc",                 # downloaded (GitHub, RECCAP2-ocean)
    "meow_wwf": os.path.join("meow", "Marine_Ecoregions_Of_the_World__MEOW_.shp"),   # downloaded (WWF/TNC MEOW)
    "meow_ppow": "meow_ppow.geojson",                                   # downloaded (UNEP-WCMC MEOW/PPOW)
    "wwf_arctic": "WWF_Arctic.geojson",                                 # versioned with pypisces
}


def mask_path(name, create=True):
    """Path of a region mask file in ``<data>/masks``: ``"reccap2"``,
    ``"meow_wwf"``, ``"meow_ppow"`` or ``"wwf_arctic"`` (see
    :data:`MASK_FILES`). The file may not exist yet: the ``download_*``
    functions and :func:`pypisces.download_masks` fetch it."""
    try:
        rel = MASK_FILES[name]
    except KeyError:
        raise KeyError(f"unknown mask {name!r}; one of {sorted(MASK_FILES)}") from None
    return masks_dir(rel, create=create)


def synthetic_dir(*parts, create=True):
    """``<data>/synthetic``: synthetic test case (demo, notebook, tests)."""
    return data_dir("synthetic", *parts, create=create)


def _all_sources():
    from .observations import WOA23_GRIDS, WOA23_PERIODS, WOA23_VARIABLES, SOCAT_URLS, observation_catalog, woa23_sources
    src = []
    for res in WOA23_GRIDS:
        src += woa23_sources(tuple(WOA23_VARIABLES), tuple(WOA23_PERIODS), res)
    src += observation_catalog(woa_variables=(), socat=tuple(SOCAT_URLS), glodap=True, glodap_mapped=True, nsidc=True)
    return src


def obs_path(name, directory=None):
    """Path of a downloaded observational file from its catalogue name, e.g.
    ``obs_path("woa23_n00_01")`` (WOA23 nitrate, annual, 1°),
    ``"woa23_t05_01"`` (temperature, May), ``"socat_v2026_monthly"``,
    ``"glodap_v3_merged"``, ``"nsidc_north_daily"``. The file may not exist
    yet: run :func:`pypisces.download_observations` first."""
    directory = obs_dir() if directory is None else os.fspath(directory)
    for s in _all_sources():
        if s.name == name:
            return os.path.join(directory, s.filename)
    raise KeyError(f"unknown observation name {name!r}; see pp.observation_catalog() for the names")


def resolve_obs(paths):
    """Return ``paths`` unchanged, except a catalogue name (no folder, not an
    existing file) which is replaced by its path in the data folder."""
    if isinstance(paths, (str, os.PathLike)):
        p = os.fspath(paths)
        if not os.path.exists(p) and os.sep not in p and "/" not in p and not any(c in p for c in "*?["):
            try:
                return obs_path(p.removesuffix(".nc"))
            except KeyError:
                return p
        return p
    return paths
