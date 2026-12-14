"""Input files: NEMO output patterns and downloaded observations.

The locations are written once in ``pypisces/datasets.yaml`` (shipped with
the package). Entries can be changed in ``~/.config/pypisces/datasets.yaml``
(or the file named by ``$PYPISCES_DATASETS``), which is merged over it.

>>> model_files = pp.model_files("/scratch/me/run42", config="ORCA1", freq="1m")
>>> model_files["ptrc"]          # '/scratch/me/run42/ORCA1_1m_*_ptrc_T.nc'
>>> obs_files = pp.obs_files()
>>> obs_files["woa_n"]           # '<data>/obs/woa23/woa23_all_n00_01.nc'
>>> pp.observation_status()      # every file to download, present or not
"""
from __future__ import annotations

import copy
import glob
import os

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets.yaml")
ENV_VAR = "PYPISCES_DATASETS"


def user_datasets_file():
    """``$PYPISCES_DATASETS``, else ``datasets.yaml`` next to the pypisces
    configuration file (``~/.config/pypisces/``)."""
    if os.environ.get(ENV_VAR):
        return os.path.expanduser(os.environ[ENV_VAR])
    from .paths import config_path
    return str(config_path().with_name("datasets.yaml"))


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def datasets_config(path=None):
    """The settings of ``datasets.yaml``, with the user file merged over
    them (or ``path`` instead of the user file)."""
    import yaml
    with open(DEFAULT_FILE, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    user = os.fspath(path) if path is not None else user_datasets_file()
    if os.path.isfile(user):
        with open(user, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return cfg


def _fill_pattern(template, run, config, freq):
    """Fill ``{run}``, ``{config}``, ``{freq}`` of a file pattern. An empty
    ``config`` or ``freq`` ("" or None) is dropped with its "_" separator, and a
    file name then starting with "*_" starts with "*":
    ``{run}/{config}_{freq}_*_ptrc_T.nc`` with config = freq = "" gives
    ``<run>/*ptrc_T.nc``."""
    import re
    run = run.rstrip("/\\") or run
    s = template.format(run=run, config="\0C\0", freq="\0F\0")
    folder, name = os.path.split(s)
    for tok, val in (("\0C\0", config), ("\0F\0", freq)):
        if val:
            folder, name = folder.replace(tok, str(val)), name.replace(tok, str(val))
        else:
            folder = folder.replace(tok, "")
            name = re.sub(re.escape(tok) + "_?", "", name)
    if not (config and freq):
        name = re.sub(r"^\*_", "*", name)
    return os.path.join(folder, name) if folder else name


def hostname():
    """Name of this machine (``socket.gethostname()``, lower case)."""
    import socket
    return (os.environ.get("HOSTNAME") or socket.gethostname() or "").lower()


def machine_config(path=None, host=None):
    """The ``machines`` entry of ``datasets.yaml`` for this machine, or None.

    An entry is used when the host name contains one of its ``hosts`` (e.g.
    ``sxest``, ``sxioga``). ``$PYPISCES_MACHINE`` forces an entry by name, or
    disables the detection with ``none``. Returns a dict with ``name``,
    ``run``, ``mesh``, ``config``, ``freq``."""
    machines = datasets_config(path).get("machines") or {}
    forced = os.environ.get("PYPISCES_MACHINE", "").strip()
    if forced.lower() in ("none", "off", "0", "false"):
        return None
    if forced:
        if forced not in machines:
            raise KeyError(f"PYPISCES_MACHINE={forced!r}: no such entry in datasets.yaml machines "
                           f"({', '.join(machines) or 'none defined'})")
        return dict(machines[forced], name=forced)
    h = (host or hostname()).lower()
    for name, m in machines.items():
        if any(str(k).lower() in h for k in m.get("hosts", [])):
            return dict(m, name=name)
    return None


def model_files(run=None, config="ORCA2", freq="1m", mesh=None, path=None, **override):
    """Paths / glob patterns of the NEMO output files of a run, from the
    ``model`` section of ``datasets.yaml``: ``mesh``, ``ptrc``, ``diad``,
    ``gridT``, ``gridU``, ``gridV``, ``gridW``, ``icemod``, ``ssh``.

    ``run=None``: the run folder, mesh mask, config and freq of this machine
    (:func:`machine_config`, ``machines`` in ``datasets.yaml``: on
    sxioga / sxest, ``/cnrm/ioga/Users/oziell/model_outputs/Arctic_seaice_v1/*``
    and ``mesh_mask_eORCA1.nc``).

    ``config`` / ``freq``: "" (or None) when your file names do not start with
    them: ``model_files("/path/to/my_run/", "", "")["ptrc"]`` is
    ``/path/to/my_run/*ptrc_T.nc``.

    ``mesh``: path of the mesh mask when it is not in the run folder (it is
    often shared by several runs). Other keyword arguments replace single
    entries (``ptrc="/other/*_ptrc_T.nc"``)."""
    if run is None:
        m = machine_config(path)
        if m is None:
            raise ValueError("model_files: give the run folder (no known machine detected, see pp.machine_config)")
        run, config, freq = m["run"], m.get("config", config), m.get("freq", freq)
        mesh = mesh if mesh is not None else m.get("mesh")
    run = os.path.expanduser(os.fspath(run))
    out = {k: _fill_pattern(v, run, config, freq) for k, v in datasets_config(path)["model"].items()}
    if mesh is not None:
        out["mesh"] = os.path.expanduser(os.fspath(mesh))
    out.update({k: os.path.expanduser(os.fspath(v)) for k, v in override.items()})
    return out


def obs_files(path=None):
    """Paths of the downloaded observations, from the ``observations``
    section of ``datasets.yaml``, in the data folder (``<data>/obs``). The
    files need not exist yet (see :func:`observation_status`)."""
    from .paths import obs_dir, obs_path
    from .observations import WOA23_PERIODS
    out = {}
    for key, e in datasets_config(path)["observations"].items():
        if "variables" in e:
            codes = WOA23_PERIODS[e.get("periods", "monthly")]
            out[key] = {v: [obs_path(e["name"].format(var=v, period=c, month=int(c))) for c in codes]
                        for v in e["variables"]}
        elif "name" in e:
            out[key] = obs_path(e["name"])
        elif "folder" in e:
            out[key] = obs_dir(*e["folder"].split("/"), create=False)
        else:
            out[key] = obs_dir(*e["file"].split("/"), create=False)
    return out


def download_settings(path=None):
    """Arguments of :func:`pypisces.download_observations` for the
    evaluation (``download`` section of ``datasets.yaml``)."""
    d = dict(datasets_config(path)["download"])
    for k in ("woa_variables", "woa_periods", "socat", "pypisces_data", "maredat"):
        if isinstance(d.get(k), list):
            d[k] = tuple(d[k])
    return d


def observation_status(sources=None, directory=None, **catalog_kwargs):
    """Table of the observation files to download (default: those of
    :func:`download_settings`), with ``status`` "present" or "to download"
    and the size of the files present.

    ``sources``: a list of :class:`~pypisces.ObsSource`; otherwise
    :func:`~pypisces.observation_catalog` with ``catalog_kwargs`` (or the
    download settings). Archives unpacked into several files (GLODAP
    mapped) count as present when their files are there."""
    import pandas as pd
    from .observations import observation_catalog
    from .paths import obs_dir
    if sources is None:
        sources = observation_catalog(**(catalog_kwargs or download_settings()))
    base = obs_dir(create=False) if directory is None else os.fspath(directory)
    rows = []
    for s in sources:
        dest = os.path.join(base, s.filename)
        files = [dest] if os.path.exists(dest) and os.path.getsize(dest) > 0 else []
        if not files and s.extra.get("archive_glob"):
            found = glob.glob(os.path.join(os.path.dirname(dest), s.extra["archive_glob"]))
            files = found if len(found) >= s.extra.get("archive_min", 1) else []
        size = sum(os.path.getsize(f) for f in files)
        rows.append({"name": s.name, "group": s.group, "description": s.description,
                     "file": os.path.relpath(dest, base) if not files or len(files) == 1 else
                     f"{os.path.relpath(os.path.dirname(dest), base)}/ ({len(files)} files)",
                     "status": "present" if files else "to download",
                     "size_MB": round(size / 1e6, 1) if files else None})
    return pd.DataFrame(rows)
