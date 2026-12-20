"""Location of the data folder (observations, region masks, synthetic files).

Everything pypisces downloads goes into one data folder, so no path has to be
given anywhere::

    <data>/
      obs/        World Ocean Atlas, SOCAT, GLODAP, NSIDC, NSIDC-0051, cmems/, manifest.json
      masks/      RECCAP2, MEOW and MEOW/PPOW (downloaded the first time they are needed);
                  WWF_Arctic.geojson (versioned in the repository's data/masks)
      synthetic/  synthetic test case written by the demo, notebook and tests

The data folder is, in this order:

1. the folder given to :func:`set_data_dir` for the current session;
2. the ``PYPISCES_DATA_DIR`` environment variable;
3. the ``data_dir`` saved in the configuration file
   (``~/.config/pypisces/config.json``, or ``$PYPISCES_CONFIG``), written by
   ``set_data_dir(path, persist=True)``, :func:`move_data_dir` or the
   ``pypisces-data`` command;
4. ``data/`` at the root of the pypisces repository, next to ``examples/``,
   ``pypisces/`` and ``tests/``, when the package runs from a clone;
5. ``~/pypisces_data`` otherwise (package installed in site-packages).

On a cluster where the home quota is small, put the data on a scratch or
work file system once::

    pypisces-data --move '$SCRATCH/pypisces_data'     # moves what is there, remembers it
    pypisces-data --set '$WORK/pypisces_data'         # only remembers it
    pypisces-data                                     # where is it, why, size, free space

Environment variables (``$SCRATCH``, ``$WORK``, ``~``) are kept in the
configuration file and expanded each time, so the same setting works on
every node and for every user of a shared configuration.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ENV_VAR = "PYPISCES_DATA_DIR"
CONFIG_ENV_VAR = "PYPISCES_CONFIG"
_override = None


def repository_root():
    """Root of the pypisces source tree, or None when the package is not
    running from a clone (installed in site-packages)."""
    root = Path(__file__).resolve().parent.parent
    if (root / "pyproject.toml").is_file() and (root / "pypisces").is_dir():
        return root
    return None


def _expand(path):
    """Expand ``~`` and environment variables; refuse an unset variable
    (otherwise ``$SCRATCH/x`` would silently become a relative ``x``)."""
    text = os.fspath(path)
    expanded = os.path.expandvars(os.path.expanduser(text))
    if "$" in expanded:
        raise ValueError(f"environment variable not set in data folder {text!r} -> {expanded!r}")
    return Path(expanded).resolve()


# ------------------------------------------------------------ configuration
def config_path():
    """Path of the configuration file: ``$PYPISCES_CONFIG``, else
    ``$XDG_CONFIG_HOME/pypisces/config.json`` (``~/.config/...``)."""
    if os.environ.get(CONFIG_ENV_VAR):
        return Path(os.path.expanduser(os.environ[CONFIG_ENV_VAR]))
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "pypisces" / "config.json"


def read_config():
    """Saved settings (``{}`` if there is no configuration file)."""
    p = config_path()
    if not p.is_file():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError) as err:
        raise RuntimeError(f"cannot read the pypisces configuration {p}: {err}") from err


def write_config(**settings):
    """Update the configuration file (a value None removes the setting)."""
    cfg = read_config()
    for k, v in settings.items():
        if v is None:
            cfg.pop(k, None)
        else:
            cfg[k] = v
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, p)
    return p


def _default_dir():
    root = repository_root()
    return (root / "data", "repository") if root is not None else (Path.home() / "pypisces_data", "home default")


def data_dir_source():
    """``(path, source)``: the data folder and what decided it
    ("set_data_dir", "environment", "config", "repository", "home default")."""
    if _override is not None:
        return _override, "set_data_dir"
    if os.environ.get(ENV_VAR):
        return _expand(os.environ[ENV_VAR]), f"environment ({ENV_VAR})"
    cfg = read_config().get("data_dir")
    if cfg:
        return _expand(cfg), f"config ({config_path()})"
    return _default_dir()


def set_data_dir(path, persist=False):
    """Use ``path`` as the data folder (``$SCRATCH/...`` and ``~`` allowed).

    ``persist=False``: for the rest of this session only. ``persist=True``:
    saved in the configuration file, so every later session (scripts,
    notebooks, batch jobs) uses it; ``set_data_dir(None, persist=True)``
    removes the saved setting. Data already downloaded are not moved: use
    :func:`move_data_dir` for that.
    """
    global _override
    if persist:
        write_config(data_dir=None if path is None else os.fspath(path))
        _override = None
        if path is not None:
            folder = _expand(path)
            folder.mkdir(parents=True, exist_ok=True)
            return str(folder)
        return None
    _override = None if path is None else _expand(path)
    return None if _override is None else str(_override)


def data_dir(*parts, create=True):
    """Path of the data folder (or of a sub-folder/file inside it), as a
    string. Folders are created when ``create`` is True; for a file path
    (with an extension), only its parent folder is created."""
    base, _ = data_dir_source()
    path = base.joinpath(*parts) if parts else base
    if create:
        folder = path.parent if path.suffix else path
        folder.mkdir(parents=True, exist_ok=True)
    return str(path)


def _versioned_files():
    """Files of the repository's data/ folder tracked by git: they stay in the
    repository (and are copied, not moved, to another data folder)."""
    root = repository_root()
    if root is None:
        return set()
    rel = {Path("README.md"), Path("masks") / "README.md", Path("masks") / "WWF_Arctic.geojson"}
    return {root / "data" / r for r in rel if (root / "data" / r).exists()}


def _size(path):
    total = 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def _human(n):
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def data_dir_info(verbose=True):
    """Where the data folder is, why, its size and the free space of its file
    system. Returns a dict."""
    path, source = data_dir_source()
    exists = path.exists()
    size = _size(path) if exists else 0
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    info = {"data_dir": str(path), "source": source, "exists": exists, "size_bytes": size,
            "free_bytes": free, "config_file": str(config_path()),
            "saved_setting": read_config().get("data_dir")}
    if verbose:
        print(f"data folder : {path}{'' if exists else '  (not created yet)'}")
        print(f"decided by  : {source}")
        print(f"size        : {_human(size)}")
        print(f"free space  : {_human(free)} on that file system")
        print(f"config file : {info['config_file']}"
              + (f"  (data_dir = {info['saved_setting']})" if info["saved_setting"] else "  (no data_dir saved)"))
    return info


def move_data_dir(destination, persist=True, dry_run=False, verbose=True):
    """Move the current data folder to ``destination`` (e.g.
    ``"$SCRATCH/pypisces_data"``) and use it from now on.

    Everything in the current folder is moved (``shutil.move``, which copies
    then deletes across file systems), merging with what ``destination``
    already holds: a file present on both sides is kept at the destination
    and the old copy left in place. Files versioned in the repository
    (``data/README.md``, ``data/masks/README.md``,
    ``data/masks/WWF_Arctic.geojson``) are copied, not moved. With
    ``persist=True`` the new folder is saved in the configuration file
    (otherwise it holds for this session only).

    Returns a dict with the source, destination, moved / skipped files and bytes.
    """
    src, _ = data_dir_source()
    dst = _expand(destination)
    if dst == src:
        raise ValueError(f"the data folder is already {dst}")
    if src in dst.parents:
        raise ValueError(f"cannot move the data folder {src} inside itself ({dst})")
    keep = _versioned_files()
    moved, copied, skipped, nbytes = [], [], [], 0
    if src.exists():
        files = sorted(Path(dp) / f for dp, _, fs in os.walk(src) for f in fs)
        need = sum(p.stat().st_size for p in files if p not in keep)
        probe = dst
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if not dry_run and need > shutil.disk_usage(probe).free:
            raise OSError(f"not enough space in {probe}: {_human(need)} needed")
        for f in files:
            rel = f.relative_to(src)
            target = dst / rel
            if target.exists():
                skipped.append(str(rel))
                continue
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                if f in keep:
                    shutil.copy2(f, target)
                else:
                    shutil.move(str(f), str(target))
            (copied if f in keep else moved).append(str(rel))
            nbytes += 0 if f in keep else f.stat().st_size if dry_run else target.stat().st_size
        if not dry_run:   # remove the folders left empty (the repository's data/ itself stays)
            for dp, dns, fns in sorted(os.walk(src), key=lambda t: -len(t[0])):
                if Path(dp) != src and not os.listdir(dp):
                    os.rmdir(dp)
    if not dry_run:
        dst.mkdir(parents=True, exist_ok=True)
        set_data_dir(destination, persist=persist)
    if verbose:
        verb = "would move" if dry_run else "moved"
        print(f"{verb} {len(moved)} files ({_human(nbytes)}) from {src} to {dst}"
              + (f", copied {len(copied)} versioned files" if copied else "")
              + (f", kept {len(skipped)} already at the destination" if skipped else ""))
        if not dry_run:
            print("data folder is now", dst, "(saved in " + str(config_path()) + ")" if persist else "(this session)")
    return {"source": str(src), "destination": str(dst), "moved": moved, "copied": copied,
            "skipped": skipped, "bytes": nbytes, "dry_run": dry_run}


def obs_dir(*parts, create=True):
    """``<data>/obs``: observational datasets (``download_observations``)."""
    return data_dir("obs", *parts, create=create)


def masks_dir(*parts, create=True):
    """``<data>/masks``: region masks (RECCAP2, MEOW/PPOW, WWF Arctic)."""
    return data_dir("masks", *parts, create=create)


#: Location of each region mask inside ``<data>/masks`` (single definition,
#: used by every function that needs a mask).
MASK_FILES = {
    "wwf_arctic": "WWF_Arctic.geojson",                                 # versioned with pypisces (Arctic only)
    "reccap2": "RECCAP2_region_masks_all_v20221025.nc",                 # downloaded (GitHub, RECCAP2-ocean)
    "meow_ppow": os.path.join("meow_ppow", "meow_ppow.shp"),            # downloaded (UNEP-WCMC WCMC036: MEOW + PPOW)
}


def mask_path(name, create=True):
    """Path of a region mask file in ``<data>/masks``: ``"reccap2"``,
    ``"meow_ppow"`` or ``"wwf_arctic"`` (see :data:`MASK_FILES`). For
    ``meow_ppow``, a shapefile already in the folder is returned whatever
    its name. The file may not exist yet: the ``download_*``
    functions and :func:`pypisces.download_masks` fetch it."""
    try:
        rel = MASK_FILES[name]
    except KeyError:
        raise KeyError(f"unknown mask {name!r}; one of {sorted(MASK_FILES)}") from None
    path = masks_dir(rel, create=create)
    if name == "meow_ppow" and not os.path.exists(path) and os.path.isdir(os.path.dirname(path)):
        shps = sorted(f for f in os.listdir(os.path.dirname(path)) if f.lower().endswith(".shp"))
        if shps:
            return os.path.join(os.path.dirname(path), shps[0])
    if name == "wwf_arctic" and not os.path.exists(path):
        root = repository_root()            # versioned copy, when the data folder is elsewhere
        if root is not None and (root / "data" / "masks" / rel).is_file():
            return str(root / "data" / "masks" / rel)
        packaged = os.path.join(os.path.dirname(__file__), "resources", rel + ".gz")
        if create and os.path.isfile(packaged):   # installed from PyPI: copy shipped with the package
            import gzip
            import shutil
            with gzip.open(packaged, "rb") as fin, open(path + ".tmp", "wb") as fout:
                shutil.copyfileobj(fin, fout)
            os.replace(path + ".tmp", path)
    return path


def synthetic_dir(*parts, create=True):
    """``<data>/synthetic``: synthetic test case (demo, notebook, tests)."""
    return data_dir("synthetic", *parts, create=create)


def _all_sources():
    from .observations import WOA23_GRIDS, WOA23_PERIODS, WOA23_VARIABLES, SOCAT_URLS, observation_catalog, woa23_sources
    src = []
    for res in WOA23_GRIDS:
        src += woa23_sources(tuple(WOA23_VARIABLES), tuple(WOA23_PERIODS), res)
    src += observation_catalog(woa_variables=(), socat=tuple(SOCAT_URLS), glodap=True, glodap_mapped=True, nsidc=True,
                               mld=True, mld_deboyer=("v2023", "v2022"), mld_sallee_trends=True,
                               pypisces_data=("npp", "chl", "arctic_npp", "amoc", "co2"), maredat=True, poc=True)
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


def main(argv=None):
    """``pypisces-data`` command: show, set or move the data folder."""
    import argparse
    p = argparse.ArgumentParser(prog="pypisces-data", description="Show, set or move the pypisces data folder.")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--set", metavar="PATH", help="use PATH from now on (saved; data not moved)")
    g.add_argument("--move", metavar="PATH", help="move the current data to PATH and use it from now on")
    g.add_argument("--reset", action="store_true", help="forget the saved folder (back to the default)")
    p.add_argument("--dry-run", action="store_true", help="with --move: only show what would be moved")
    a = p.parse_args(argv)
    if a.set:
        print("data folder saved:", set_data_dir(a.set, persist=True))
    elif a.move:
        move_data_dir(a.move, dry_run=a.dry_run)
    elif a.reset:
        set_data_dir(None, persist=True)
        print("saved data folder removed")
    data_dir_info()


if __name__ == "__main__":
    main()
