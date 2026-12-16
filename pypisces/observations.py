"""
One-call download of the observational datasets used to evaluate
NEMO-PISCES, and readers for the formats that are not plain gridded
climatologies.

Sources (see :func:`observation_catalog`):

* **World Ocean Atlas 2023** (NOAA NCEI): temperature, salinity, oxygen,
  oxygen saturation, AOU, nitrate, phosphate, silicate; annual, seasonal
  and/or monthly climatologies at 5°, 1° or 0.25°. Files
  ``woa23_[decade]_[v][period]_[grid].nc``.
* **SOCAT** gridded surface-ocean fCO2 (Surface Ocean CO2 Atlas, v2026,
  NCEI accession 0315110), 1°x1° yearly (default) or monthly. SOCAT gives
  fCO2 in seawater, not fluxes: see :mod:`pypisces.carbon` for the
  air-sea flux.
* **GLODAPv3** merged and adjusted bottle data product (NCEI accession
  0315582): ~1.5 million discrete samples, 1972-2023 (DIC, alkalinity,
  nutrients, O2, T, S...). Point data: read with :func:`open_glodap`,
  bin with :func:`glodap_to_grid`, compare with
  :func:`sample_model_at`.
* **NSIDC Sea Ice Index v4** (G02135): Arctic and Antarctic daily sea-ice
  extent and monthly extent and area (CSV), see :mod:`pypisces.seaice`.
* optionally the **GLODAPv2.2016b mapped climatology** (1°, 33 depth
  surfaces; via the EMODnet Physics ERDDAP mirror).
* **Copernicus Marine** datasets (altimetry...) through the official
  toolbox, see :mod:`pypisces.cmems`.

Everything goes into one directory with a ``manifest.json`` (source URL,
size, SHA-256, date). Files already present are skipped, interrupted
downloads resume, and zip / gzip / tar archives are unpacked.
"""
from __future__ import annotations

import datetime as _dt
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field

import numpy as np
import xarray as xr

# ------------------------------------------------------------------ catalogue
WOA23_BASE = "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA"
#: WOA variable code -> (directory name, default decade). Temperature and
#: salinity: "decav" = average of the six 1955-2022 decades (or "A5B4",
#: "5564"... "1520", "decav81B0", "decav91C0" for 1981/1991-2020 normals);
#: O2 and nutrients only exist for "all".
WOA23_VARIABLES = {"t": ("temperature", "decav"), "s": ("salinity", "decav"), "o": ("oxygen", "all"),
                   "O": ("o2sat", "all"), "A": ("AOU", "all"), "n": ("nitrate", "all"),
                   "p": ("phosphate", "all"), "i": ("silicate", "all")}
WOA23_GRIDS = {"5.00": "5d", "1.00": "01", "0.25": "04"}
WOA23_PERIODS = {"annual": ["00"], "monthly": [f"{m:02d}" for m in range(1, 13)], "seasonal": ["13", "14", "15", "16"]}
#: Meaning of the WOA time-period codes (seasons as defined by WOA: northern-hemisphere months).
WOA23_PERIOD_NAMES = {"00": "annual", **{f"{m:02d}": n for m, n in zip(range(1, 13), (
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
    "December"))}, "13": "winter (Jan-Mar)", "14": "spring (Apr-Jun)", "15": "summer (Jul-Sep)", "16": "autumn (Oct-Dec)"}

SOCAT_URLS = {
    # links given on socat.info for the v2026 gridded products archived at NCEI
    "yearly": "https://socat.info/gridded_yearly_nc_ncei_v26",
    "monthly": "https://socat.info/gridded_monthly_nc_ncei_v26",
    "decadal": "https://socat.info/gridded_decadal_nc_ncei_v26",
}
GLODAP_V3_URL = "https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0315582/GLODAPv3_Merged_Master_File.nc"
#: GLODAPv2.2016b mapped climatology (Lauvset et al. 2016), official archive
#: (one netCDF per variable) and the GEOMAR mirror.
GLODAP_MAPPED_URL = ("https://www.nodc.noaa.gov/archive/arc0107/0162565/1.1/data/0-data/mapped/"
                     "GLODAPv2.2016b_MappedClimatologies.tar.gz")
GLODAP_MAPPED_MIRRORS = ["https://glodap.info/glodap_files/v2.2023/GLODAPv2.2016b.MappedProduct.tar.gz"]
GLODAP_MAPPED_ERDDAP = ("https://erddap.emodnet-physics.eu/erddap/griddap/GLODAPv2_2016b_MappedClimatologies.nc?"
                        "{variables}")


@dataclass
class ObsSource:
    """One file to download."""
    name: str
    url: str
    filename: str
    group: str = ""
    description: str = ""
    citation: str = ""
    expect_netcdf: bool = True
    extra: dict = field(default_factory=dict)


def woa23_sources(variables=("t", "s", "o", "n", "p", "i"), periods=("annual", "monthly"), resolution="1.00",
                  decades=None):
    """WOA23 files for the given variables / periods / grid resolution
    ("5.00", "1.00" or "0.25"). ``decades``: optional ``{var: decade}``."""
    grid = WOA23_GRIDS[resolution]
    out = []
    for v in variables:
        dirname, deca = WOA23_VARIABLES[v]
        deca = (decades or {}).get(v, deca)
        for per in periods:
            for tp in WOA23_PERIODS[per]:
                fn = f"woa23_{deca}_{v}{tp}_{grid}.nc"
                out.append(ObsSource(
                    name=f"woa23_{v}{tp}_{grid}", url=f"{WOA23_BASE}/{dirname}/netcdf/{deca}/{resolution}/{fn}",
                    filename=os.path.join("woa23", fn), group="WOA23",
                    description=f"WOA23 {dirname}, {WOA23_PERIOD_NAMES[tp]}, {resolution}°",
                    citation="Reagan et al. (2024), World Ocean Atlas 2023, NOAA NCEI, doi:10.25921/va26-hv25"))
    return out


def observation_catalog(woa_variables=("t", "s", "o", "n", "p", "i"), woa_periods=("annual", "monthly"),
                        woa_resolution="1.00", socat=("yearly",), glodap=True, glodap_mapped=False, nsidc=True,
                        mld=True, mld_deboyer=("v2023",), mld_sallee_trends=True,
                        glodap_mapped_variables=None, glodap_mapped_source="archive",
                        phc=True, phc_periods=("annual", "seasonal"), dfe=True,
                        pypisces_data=("npp", "chl", "arctic_npp", "amoc", "co2"), maredat=("Diatoms", "Microzooplankton",
                                                                         "Mesozooplankton"), poc=False,
                        nsidc0051=None, cmems=None, chau2022=None):
    """List of :class:`ObsSource` to download (nothing is downloaded).

    ``nsidc0051``, ``cmems``, ``chau2022`` are accepted (so that
    ``observation_catalog(**download_settings())`` works) but ignored: those
    folders are listed at download time by :func:`download_observations`.

    ``mld``: mixed-layer depth atlases (de Boyer Montégut ``mld_deboyer``
    versions, Sallée et al. 2021 climatology and its 1970-2018 trends; both
    files by default, ``mld_sallee_trends=False`` for the climatology only),
    see :mod:`pypisces.mld`. ``phc``: PHC3.0 temperature and salinity
    (``phc_periods``: annual and seasonal files), see :mod:`pypisces.phc`.
    ``dfe``: Huang et al. (2022) monthly dissolved iron climatology
    (``Monthly_dFe_V2.nc``), see :mod:`pypisces.dfe`.

    Pre-processed atlases of the pypisces data repository (downloaded from
    that repository, not from the original providers, see
    :mod:`pypisces.datarepo`): ``pypisces_data``: ``"npp"`` (CbPM and VGPM
    NPP climatologies), ``"chl"`` (Johnson et al. 2013 Southern Ocean and
    OC-CCI Arctic chlorophyll), ``"arctic_npp"`` (Lewis et al. 2020 and
    CMEMS Arctic NPP); ``maredat``: MAREDAT plankton groups (default: the
    three with a PISCES counterpart, 0.8 GB each; ``True`` for all seven,
    ~8.8 GB; ``()`` for none); ``poc``: the POC database (CSV)."""
    src = woa23_sources(woa_variables, woa_periods, woa_resolution) if woa_variables else []
    for kind in (socat or ()):
        src.append(ObsSource(
            name=f"socat_v2026_{kind}", url=SOCAT_URLS[kind], filename=os.path.join("socat", f"SOCATv2026_tracks_gridded_{kind}.nc"),
            group="SOCAT", description=f"SOCAT v2026 gridded surface fCO2, 1x1 deg, {kind}",
            citation="Bakker et al., SOCATv2026, NOAA NCEI Accession 0315110, doi:10.25921/8dba-fr90; Bakker et al. (2016) ESSD"))
    if glodap:
        src.append(ObsSource(
            name="glodap_v3_merged", url=GLODAP_V3_URL, filename=os.path.join("glodap", "GLODAPv3_Merged_Master_File.nc"),
            group="GLODAP", description="GLODAPv3 merged and adjusted bottle data product (point data)",
            citation="Lange et al. (2026), GLODAPv3, NCEI Accession 0315582, doi:10.25921/m6tp-mj50"))
    if nsidc:
        from .seaice import nsidc_sources
        src += nsidc_sources(daily=True, monthly=True)
    if mld:
        from .mld import mld_sources
        src += mld_sources(deboyer=mld_deboyer, sallee=True, sallee_trends=mld_sallee_trends)
    if phc:
        from .phc import phc_sources
        src += phc_sources(phc_periods)
    if dfe:
        from .dfe import dfe_sources
        src += dfe_sources()
    if pypisces_data or maredat or poc:
        from .datarepo import repo_sources
        src += repo_sources(tuple(pypisces_data or ()), maredat=maredat or (), poc=poc)
    if glodap_mapped:
        cit = "Lauvset et al. (2016) ESSD 8, 325-340, doi:10.5194/essd-8-325-2016"
        if glodap_mapped_source == "erddap":
            from .glodap_mapped import GLODAP_MAPPED_VARIABLES
            names = glodap_mapped_variables or list(GLODAP_MAPPED_VARIABLES)
            src.append(ObsSource(
                name="glodap_v2_2016b_mapped", url=GLODAP_MAPPED_ERDDAP.format(variables=",".join(names)),
                filename=os.path.join("glodap", "mapped", "GLODAPv2.2016b_MappedClimatologies.nc"), group="GLODAP",
                description="GLODAPv2.2016b mapped climatology, 1x1 deg, 33 depth surfaces (EMODnet ERDDAP mirror)",
                citation=cit))
        else:
            src.append(ObsSource(
                name="glodap_v2_2016b_mapped", url=GLODAP_MAPPED_URL,
                filename=os.path.join("glodap", "mapped", "GLODAPv2.2016b_MappedClimatologies.tar.gz"),
                group="GLODAP", citation=cit,
                description="GLODAPv2.2016b mapped climatology, 1x1 deg, 33 depth surfaces, one netCDF per variable "
                            "(NOAA NCEI archive, ~213 MB)",
                extra={"mirrors": GLODAP_MAPPED_MIRRORS, "archive_glob": "*GLODAPv2*2016b*.nc", "archive_min": 10}))
    return src


# -------------------------------------------------------------- downloading
class DownloadError(RuntimeError):
    pass


def _sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def _kind(path):
    with open(path, "rb") as f:
        head = f.read(512)
    if head.startswith(b"PK\x03\x04"):
        return "zip"
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if head[:4] in (b"CDF\x01", b"CDF\x02", b"CDF\x05") or head[:8] == b"\x89HDF\r\n\x1a\n":
        return "netcdf"
    if b"<html" in head.lower() or b"<!doctype html" in head.lower():
        return "html"
    try:
        if tarfile.is_tarfile(path):
            return "tar"
    except Exception:
        pass
    return "other"


def _unpack(tmp, dest, expect_netcdf=True):
    """Move/unpack a downloaded temporary file to ``dest``."""
    kind = _kind(tmp)
    if kind == "html":
        raise DownloadError("the server returned a web page instead of a data file (moved URL, login or "
                            "landing page): check the URL in a browser")
    if kind == "gzip":
        with gzip.open(tmp, "rb") as fi, open(tmp + ".un", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.replace(tmp + ".un", tmp)
        return _unpack(tmp, dest, expect_netcdf)
    if kind in ("zip", "tar"):
        outdir = os.path.dirname(dest)
        if kind == "zip":
            with zipfile.ZipFile(tmp) as z:
                members = [m for m in z.namelist() if not m.endswith("/")]
                for m in members:
                    target = os.path.join(outdir, os.path.basename(m))
                    with z.open(m) as fi, open(target, "wb") as fo:
                        shutil.copyfileobj(fi, fo)
        else:
            with tarfile.open(tmp) as t:
                members = [m for m in t.getmembers() if m.isfile()]
                for m in members:
                    target = os.path.join(outdir, os.path.basename(m.name))
                    with t.extractfile(m) as fi, open(target, "wb") as fo:
                        shutil.copyfileobj(fi, fo)
                members = [m.name for m in members]
        os.remove(tmp)
        ncs = [os.path.join(outdir, os.path.basename(m)) for m in members if m.lower().endswith((".nc", ".nc4"))]
        if expect_netcdf and len(ncs) == 1 and ncs[0] != dest:
            os.replace(ncs[0], dest)
            return [dest]
        return ncs or [os.path.join(outdir, os.path.basename(m)) for m in members]
    if expect_netcdf and kind != "netcdf":
        raise DownloadError(f"downloaded file is not netCDF (detected: {kind})")
    os.replace(tmp, dest)
    return [dest]


#: Verify the TLS certificates of the download servers. False by default:
#: downloads behave like ``wget --no-check-certificate``, which avoids the
#: failures and warnings caused on HPC machines by institutional proxies
#: and incomplete certificate stores. Set to True (or the environment
#: variable ``PYPISCES_CHECK_CERTIFICATE=1``) to check them.
CHECK_CERTIFICATE = os.environ.get("PYPISCES_CHECK_CERTIFICATE", "").lower() in ("1", "true", "yes")
#: With the check on, try a failed download once more without it (with a
#: warning); HTTP 401/403/404 are not retried.
NO_CHECK_CERTIFICATE_FALLBACK = True


def _is_definitive(err):
    """HTTP errors that a new attempt (with or without certificate check)
    cannot fix."""
    return isinstance(getattr(err, "__cause__", None), urllib.error.HTTPError) and \
        err.__cause__.code in (401, 403, 404)


def download_file(url, dest, retries=3, timeout=120, chunk=1 << 20, expect_netcdf=True, progress=True,
                  user_agent="pypisces (https://github.com/) python-urllib", overwrite=False, check_certificate=None,
                  no_check_certificate_fallback=None):
    """Download ``url`` to ``dest`` (atomic, resumable, with retries).

    * If ``dest`` already exists (non-empty), nothing is downloaded
      (``overwrite=True`` to download again).
    * Partial downloads are kept as ``dest + ".part"`` and resumed with an
      HTTP Range request; zip / gzip / tar archives are unpacked (a single
      netCDF inside an archive is renamed to ``dest``).
    * TLS certificates are not checked by default (like ``wget
      --no-check-certificate``, :data:`CHECK_CERTIFICATE`).
      ``check_certificate=True`` checks them; a download that then fails
      is tried once more without the check, with a warning (unless the
      server answered 401/403/404 or ``no_check_certificate_fallback=False``).

    Returns the list of files written (``[dest]`` if it was already there).
    """
    if not overwrite and os.path.exists(dest) and os.path.getsize(dest) > 0:
        if progress:
            print(f"  already there: {dest}")
        return [dest]
    check = CHECK_CERTIFICATE if check_certificate is None else check_certificate
    fallback = NO_CHECK_CERTIFICATE_FALLBACK if no_check_certificate_fallback is None else no_check_certificate_fallback
    try:
        return _download_once(url, dest, retries, timeout, chunk, expect_netcdf, progress, user_agent, check)
    except DownloadError as err:
        if not check or not fallback or _is_definitive(err):
            raise
        import warnings
        warnings.warn(f"download of {url} failed ({err}); trying again without checking the TLS certificate "
                      "(--no-check-certificate)", stacklevel=2)
        try:
            return _download_once(url, dest, max(1, retries - 1), timeout, chunk, expect_netcdf, progress, user_agent,
                                  False)
        except DownloadError as err2:
            raise DownloadError(f"{err}; without certificate check: {err2}") from err2


def _download_once(url, dest, retries, timeout, chunk, expect_netcdf, progress, user_agent, check_certificate):
    import ssl
    context = None if check_certificate else ssl._create_unverified_context()
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    part = dest + ".part"
    last = None
    for attempt in range(1, retries + 1):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=timeout, context=context) as r:
                status = getattr(r, "status", 200)
                mode = "ab" if (have and status == 206) else "wb"
                total = r.headers.get("Content-Length")
                total = int(total) + (have if mode == "ab" else 0) if total else None
                done = have if mode == "ab" else 0
                t0 = time.time()
                with open(part, mode) as f:
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
                        done += len(b)
                        if progress and total and time.time() - t0 > 2:
                            print(f"\r  {os.path.basename(dest)}: {100 * done / total:5.1f}% of {total / 1e6:.1f} MB",
                                  end="", flush=True)
                if progress and total:
                    print(f"\r  {os.path.basename(dest)}: done ({done / 1e6:.1f} MB)" + " " * 20)
                if total and done < total:
                    raise DownloadError(f"incomplete transfer ({done}/{total} bytes)")
            return _unpack(part, dest, expect_netcdf)
        except urllib.error.HTTPError as err:
            if err.code == 416 and os.path.exists(part):        # range not satisfiable: file already complete
                return _unpack(part, dest, expect_netcdf)
            if err.code in (401, 403, 404):
                raise DownloadError(f"HTTP {err.code} for {url}") from err
            last = err
        except DownloadError:
            raise
        except Exception as err:  # network / TLS errors: retry
            last = err
        if attempt < retries:
            time.sleep(min(2 ** attempt, 20))
    raise DownloadError(f"failed after {retries} attempts: {url} ({last})")


def download_observations(directory=None, sources=None, overwrite=False, dry_run=False, keep_going=True,
                          cmems=None, nsidc0051=None, chau2022=None, check_certificate=None, verbose=True,
                          **catalog_kwargs):
    """Download (once) all the observational datasets needed for the
    evaluation, into ``directory``.

    Parameters
    ----------
    directory : default ``<data>/obs``, the ``data/`` folder of the
        repository (see :mod:`pypisces.paths`); no path needs to be given.
    sources : list of :class:`ObsSource`, optional
        Default: :func:`observation_catalog` built from ``catalog_kwargs``
        (``woa_variables``, ``woa_periods``, ``woa_resolution``, ``socat``,
        ``glodap``, ``glodap_mapped``...).
    overwrite : download again even if the file exists (otherwise every
        file already present is skipped before any download).
    check_certificate : check the TLS certificates of the servers (default
        :data:`CHECK_CERTIFICATE`, False: like ``wget --no-check-certificate``).
    dry_run : only print/return what would be downloaded.
    keep_going : continue with the other files after a failure (the
        failures are reported in the result and the manifest).
    cmems : optional list of dicts of :func:`pypisces.cmems.cmems_subset`
        arguments (e.g. ``[pp.cmems.ALTIMETRY_MONTHLY_REQUEST]``),
        downloaded through the Copernicus Marine toolbox (needs a free
        Copernicus Marine account: ``pp.cmems_login()`` once).
    nsidc0051 : True (monthly maps, both hemispheres, whole record, from the
        pypisces data repository: no account needed) or a dict of
        :func:`pypisces.download_nsidc0051` arguments (e.g. ``{"start":
        "1991-01-01"}``; optional ``{"source": "earthdata", "frequency":
        "daily"}`` for NASA Earthdata, which needs an account, ``pip install
        earthaccess`` and a network that reaches NASA): NSIDC-0051 v2
        sea-ice concentration maps, into ``<directory>/nsidc0051``.
    chau2022 : True or a dict of :func:`pypisces.download_chau2022`
        arguments: Chau et al. (2022) surface pCO2 and air-sea CO2 fluxes
        (Copernicus Marine, ``pp.cmems_login()`` once), into
        ``<directory>/cmems/chau2022``.

    Returns
    -------
    dict ``{name: path or list of paths}`` plus ``"_failed"`` (name -> error)
    and ``"_manifest"`` (path of ``manifest.json``).

    Example
    -------
    >>> files = pp.download_observations(woa_periods=("annual", "monthly"),
    ...                                  socat=("yearly", "monthly"), glodap=True)
    >>> woa_no3 = pp.open_woa("woa23_n00_01", "n")      # catalogue name or path
    """
    from .paths import obs_dir
    if "no_check_certificate" in catalog_kwargs:          # older keyword
        check_certificate = not catalog_kwargs.pop("no_check_certificate")
    directory = obs_dir() if directory is None else os.fspath(directory)
    sources = observation_catalog(**catalog_kwargs) if sources is None else sources
    os.makedirs(directory, exist_ok=True)
    manifest_path = os.path.join(directory, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    result, failed = {}, {}
    import glob as _g
    for s in sources:
        dest = os.path.join(directory, s.filename)
        if dry_run:
            print(f"[dry run] {s.name}: {s.url} -> {dest}")
            result[s.name] = dest
            continue
        unpacked = sorted(_g.glob(os.path.join(os.path.dirname(dest), s.extra["archive_glob"]))) \
            if s.extra.get("archive_glob") else []
        if not overwrite and (len(unpacked) >= s.extra.get("archive_min", 1)
                              or (os.path.exists(dest) and os.path.getsize(dest) > 0)):
            if verbose:
                print(f"already there: {os.path.dirname(dest) if unpacked else dest}")
            result[s.name] = unpacked if unpacked else dest
            continue
        if verbose:
            print(f"downloading {s.name} ...")
        try:
            last = None
            for url in [s.url] + list(s.extra.get("mirrors", [])):
                try:
                    files = download_file(url, dest, expect_netcdf=s.expect_netcdf and not s.extra.get("archive_glob"),
                                          progress=verbose, overwrite=overwrite,
                                          check_certificate=check_certificate)
                    break
                except Exception as err:          # next mirror
                    last = err
                    if verbose and url != (list(s.extra.get("mirrors", [])) or [s.url])[-1]:
                        print(f"  {url} failed ({type(err).__name__}), trying a mirror")
            else:
                raise last
            result[s.name] = files[0] if len(files) == 1 else files
            manifest[s.name] = {**{k: v for k, v in asdict(s).items() if k != "extra"},
                                "files": [os.path.relpath(p, directory) for p in files],
                                "bytes": sum(os.path.getsize(p) for p in files),
                                "sha256": [_sha256(p) for p in files],
                                "downloaded": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
        except Exception as err:
            failed[s.name] = f"{type(err).__name__}: {err}"
            if s.extra.get("manual_url"):
                failed[s.name] += f" -- download it by hand from {s.extra['manual_url']} to {dest}"
            manifest.setdefault("_failed", {})[s.name] = failed[s.name]
            if verbose:
                print(f"  FAILED {s.name}: {failed[s.name]}")
            if not keep_going:
                raise
    if nsidc0051:
        from .nsidc0051 import download_nsidc0051
        req = {} if nsidc0051 is True else dict(nsidc0051)
        req.setdefault("directory", os.path.join(directory, "nsidc0051"))
        try:
            got = download_nsidc0051(dry_run=dry_run, overwrite=overwrite, verbose=verbose, **req)
            for hemi, files in got.items():
                result[f"nsidc0051_{hemi}_{req.get('frequency', 'monthly')}"] = files
        except Exception as err:
            if not keep_going:
                raise
            failed["nsidc0051"] = f"{type(err).__name__}: {err}"
            if verbose:
                print("NSIDC-0051 failed:", err)
    if chau2022:
        from .chau2022 import download_chau2022
        req = {} if chau2022 is True else dict(chau2022)
        req.setdefault("directory", os.path.join(directory, "cmems", "chau2022"))
        try:
            for kind, path in download_chau2022(dry_run=dry_run, overwrite=overwrite, verbose=verbose, **req).items():
                result[f"chau2022_{kind}"] = path
        except Exception as err:
            if not keep_going:
                raise
            failed["chau2022"] = f"{type(err).__name__}: {err}"
            if verbose:
                print("Chau et al. (2022) failed:", err)
    if cmems:
        from .cmems import cmems_subset
        for req in cmems:
            req = dict(req)
            name = req.pop("name", req.get("dataset_id"))
            try:
                path = cmems_subset(output_directory=os.path.join(directory, "cmems"), dry_run=dry_run, **req)
                result[name] = path
                manifest[name] = {"name": name, "group": "CMEMS", "request": req, "files": [str(path)],
                                  "downloaded": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
            except Exception as err:
                failed[name] = f"{type(err).__name__}: {err}"
                if verbose:
                    print(f"  FAILED {name}: {failed[name]}")
                if not keep_going:
                    raise
    if not dry_run:
        if not failed:
            manifest.pop("_failed", None)
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
    result["_failed"] = failed
    result["_manifest"] = manifest_path
    if verbose and failed:
        print(f"{len(failed)} download(s) failed; run again to retry (completed files are skipped).")
    return result


# ------------------------------------------------------------------- SOCAT
def _rename_lonlat_time(ds):
    ren = {}
    for n in list(ds.dims) + list(ds.coords):
        low = n.lower()
        if low in ("lat", "lon", "time"):
            continue
        if low in ("ylat", "latitude") or (low.endswith("lat") and "lat" not in ren.values()):
            ren[n] = "lat"
        elif low in ("xlon", "longitude") or (low.endswith("lon") and "lon" not in ren.values()):
            ren[n] = "lon"
        elif low in ("tmnth", "tyear", "tdecade", "t", "tmonth") and "time" not in ren.values():
            ren[n] = "time"
    return ds.rename({k: v for k, v in ren.items() if k in ds.dims or k in ds.coords})


def open_socat(path, variable=None, weighted=True, lon0=-180.0):
    """Open a SOCAT gridded file (monthly, yearly or decadal).

    Returns a Dataset with standard ``lat``, ``lon``, ``time`` coordinates
    (longitudes in [lon0, lon0+360)) and ``fco2`` = the cruise-weighted
    mean fCO2 in seawater (µatm) (``weighted=False``: unweighted mean of
    all observations), plus the original variables. Use
    :func:`pypisces.carbon.fco2_from_pco2` to compare with model pCO2.
    ``path`` may also be a catalogue name (``"socat_v2026_monthly"``).
    """
    from .paths import resolve_obs
    path = resolve_obs(path)
    from .grid import wrap_lon
    ds = _rename_lonlat_time(xr.open_dataset(path))
    ds = ds.assign_coords(lon=wrap_lon(ds["lon"], lon0)).sortby("lon")
    if variable is None:
        key = "fco2_ave_weighted" if weighted else "fco2_ave_unwtd"
        cands = [v for v in ds.data_vars if v.lower().startswith(key)]
        if not cands:
            cands = [v for v in ds.data_vars if v.lower().startswith("fco2_ave")]
        if not cands:
            raise KeyError(f"no fCO2 mean variable found in {path}: {list(ds.data_vars)}")
        variable = cands[0]
    ds["fco2"] = ds[variable].assign_attrs(ds[variable].attrs, units=ds[variable].attrs.get("units", "uatm"),
                                           long_name="surface seawater fCO2 (SOCAT gridded)", source_variable=variable)
    return ds


# ------------------------------------------------------------------ GLODAP
import re as _re

_GLODAP_CORE = ("temperature", "salinity", "oxygen", "nitrate", "phosphate", "silicate", "tco2", "talk",
                "phts25p0", "phtsinsitutp", "cfc11", "cfc12", "c13", "doc", "chla")


def open_glodap(path, variables=("temperature", "salinity", "oxygen", "nitrate", "phosphate", "silicate", "tco2",
                                 "talk"), qc=True, secondary_qc=False):
    """Read the GLODAP merged product (netCDF: GLODAPv3, GLODAPv2.x).

    Variable names are given without the version prefix (``G2``/``G3``...):
    ``temperature, salinity, oxygen, nitrate, phosphate, silicate, tco2``
    (DIC), ``talk``, ``phts25p0``... in µmol/kg. With ``qc=True`` values
    whose WOCE flag (``<var>f``) is not 2 (good) are set to NaN; with
    ``secondary_qc=True`` also those whose secondary-QC flag (``<var>qc``)
    is not 1.

    Returns a Dataset with one dimension ``sample`` and coordinates
    ``lon``, ``lat``, ``depth`` (m), ``pressure``, ``time`` (when
    year/month/day are present), ``cruise``.
    """
    from .paths import resolve_obs
    path = resolve_obs(path)
    raw = xr.open_dataset(path)
    dim = max(raw.dims, key=lambda d: raw.sizes[d])
    prefix = ""
    for v in raw.data_vars:
        m = _re.match(r"^(G\d+(?:\.\d+)?)(latitude|longitude)$", v, flags=_re.I)
        if m:
            prefix = m.group(1)
            break

    def get(name):
        for cand in (prefix + name, name, prefix + name.capitalize()):
            if cand in raw.variables:
                return raw[cand]
        return None

    lon, lat = get("longitude"), get("latitude")
    if lon is None or lat is None:
        raise KeyError(f"no (G*)latitude/longitude in {path}")
    coords = {"lon": ("sample", ((lon.values + 180) % 360) - 180), "lat": ("sample", lat.values)}
    for c in ("depth", "pressure", "cruise", "station", "bottomdepth"):
        a = get(c)
        if a is not None:
            coords[c] = ("sample", a.values)
    y, mth, d = get("year"), get("month"), get("day")
    if y is not None and mth is not None:
        dd = d.values if d is not None else np.full(y.shape, 15)
        t = (np.asarray(y.values, "int64") - 1970).astype("datetime64[Y]") + \
            (np.asarray(mth.values, "int64") - 1).astype("timedelta64[M]")
        coords["time"] = ("sample", t.astype("datetime64[D]") + (np.asarray(dd, "int64") - 1).astype("timedelta64[D]"))
    out = xr.Dataset(coords=coords)
    for v in variables:
        a = get(v)
        if a is None:
            continue
        vals = np.asarray(a.values, float)
        if qc:
            f = get(v + "f")
            if f is not None:
                vals = np.where(np.asarray(f.values) == 2, vals, np.nan)
        if secondary_qc:
            q = get(v + "qc")
            if q is not None:
                vals = np.where(np.asarray(q.values) == 1, vals, np.nan)
        vals = np.where(vals < -900, np.nan, vals)                      # -9999 fill values
        out[v] = ("sample", vals, {k: a.attrs[k] for k in ("units", "long_name") if k in a.attrs})
    out.attrs.update(source=os.path.basename(str(path)), glodap_prefix=prefix, qc=str(qc), sample_dim=dim)
    return out


def glodap_to_grid(samples, variable, dlon=1.0, dlat=1.0, depths=None, lon0=-180.0, min_count=1):
    """Bin GLODAP samples on a regular lon/lat/depth grid (mean of the
    samples in each box; depth boxes centred on ``depths``, default the
    WOA standard levels). Returns a DataArray (depth, lat, lon) with the
    sample count as ``count`` coordinate-like variable in ``.attrs``."""
    from .regrid import WOA_DEPTHS, regular_axes
    depths = WOA_DEPTHS if depths is None else np.asarray(depths, float)
    lon_c, lat_c = regular_axes(dlon, dlat, lon0)
    edges_z = np.concatenate([[0], 0.5 * (depths[1:] + depths[:-1]), [depths[-1] + 0.5 * (depths[-1] - depths[-2])]])
    v = samples[variable].values
    ok = np.isfinite(v) & np.isfinite(samples["depth"].values)
    lo = ((samples["lon"].values[ok] - lon0) % 360) + lon0
    ii = np.clip(((lo - lon0) / dlon).astype(int), 0, lon_c.size - 1)
    jj = np.clip(((samples["lat"].values[ok] + 90) / dlat).astype(int), 0, lat_c.size - 1)
    kk = np.searchsorted(edges_z, samples["depth"].values[ok], side="right") - 1
    inz = (kk >= 0) & (kk < depths.size)
    flat = np.ravel_multi_index((kk[inz], jj[inz], ii[inz]), (depths.size, lat_c.size, lon_c.size))
    n = np.bincount(flat, minlength=depths.size * lat_c.size * lon_c.size)
    s = np.bincount(flat, weights=v[ok][inz], minlength=n.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n >= min_count, s / n, np.nan).reshape(depths.size, lat_c.size, lon_c.size)
    da = xr.DataArray(mean, dims=("depth", "lat", "lon"), coords={"depth": depths, "lat": lat_c, "lon": lon_c},
                      name=variable, attrs=dict(samples[variable].attrs, long_name=f"GLODAP {variable} (bin mean)"))
    da = da.assign_coords(count=(("depth", "lat", "lon"), n.reshape(mean.shape)))
    return da


def _interp_depth_rows(vals, zs, z):
    """Linear interpolation of each row of ``vals`` (n, nz) at depth z[n];
    above the first level: first value; below the last wet level: NaN."""
    k = np.searchsorted(zs, z)
    lo = np.clip(k - 1, 0, zs.size - 1)
    hi = np.clip(k, 0, zs.size - 1)
    r = np.arange(z.size)
    zl, zh = zs[lo], zs[hi]
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(hi > lo, (z - zl) / (zh - zl), 0.0)
    w = np.clip(w, 0, 1)
    return vals[r, lo] * (1 - w) + vals[r, hi] * w


def sample_model_at(da, grid, lon, lat, depth=None, time=None, max_dist_km=None, batch=50_000,
                    label="model at samples", verbose=True):
    """Model values at observation points (e.g. GLODAP bottles, Argo...).

    Horizontal: nearest wet model cell (KD-tree on the sphere; points
    farther than ``max_dist_km``, default 1.5 x the grid resolution, get
    NaN). Vertical: linear interpolation in depth (above the first model
    level: first level; below the deepest wet level: NaN). Time: if ``da``
    has a ``time`` dim, the nearest model time step of the same calendar
    year and month (NaN if the model has no such month); if it has a
    ``month`` dim (climatology), the sample month. The model and sample
    periods and their common months are printed (``[label] ...``), with a
    WARNING and an all-NaN result when they share no month. Processed in
    batches of ``batch`` samples. Returns a DataArray on ``sample``.
    """
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    j, i, dist = grid.nearest(lon, lat)
    max_dist_km = 1.5 * grid.nominal_resolution_km if max_dist_km is None else max_dist_km
    base = da.drop_vars(["lon", "lat"], errors="ignore")
    tt = None if time is None else np.asarray(time, "datetime64[ns]")
    same_month = None
    if tt is not None and ("time" in base.dims or "month" in base.dims):
        from .periods import check_overlap, year_month
        common = check_overlap(base if "time" in base.dims else None, tt, label, verbose=verbose)
        if common is not None and common.size == 0:
            return xr.DataArray(np.full(lon.size, np.nan), dims="sample",
                                coords={"lon": ("sample", lon), "lat": ("sample", lat)}, attrs=da.attrs, name=da.name)
        if "time" in base.dims:
            from .periods import month_index
            pos_all = month_index(base["time"].values, tt)       # same calendar year and month, -1 if none
    has_depth = depth is not None and "depth" in base.dims
    z = None if depth is None else np.asarray(depth, float)
    out = np.full(lon.size, np.nan)
    for s0 in range(0, lon.size, batch):
        s1 = min(s0 + batch, lon.size)
        sel = base.isel(y=xr.DataArray(j[s0:s1], dims="sample"), x=xr.DataArray(i[s0:s1], dims="sample"))
        if tt is not None:
            tb = xr.DataArray(tt[s0:s1], dims="sample")
            if "month" in sel.dims:
                sel = sel.sel(month=tb.dt.month)
            elif "time" in sel.dims:
                pos = pos_all[s0:s1]
                same = pos >= 0
                sel = sel.isel(time=xr.DataArray(np.clip(pos, 0, None), dims="sample"))
                same_month = same
        if has_depth:
            vals = sel.transpose("sample", "depth").values.astype(float)
            out[s0:s1] = _interp_depth_rows(vals, sel["depth"].values.astype(float), z[s0:s1])
        else:
            out[s0:s1] = np.asarray(sel.values, float).reshape(-1)[: s1 - s0]
        if same_month is not None:
            out[s0:s1] = np.where(same_month, out[s0:s1], np.nan)
            same_month = None
    out = np.where(dist <= max_dist_km, out, np.nan)
    return xr.DataArray(out, dims="sample", coords={"lon": ("sample", lon), "lat": ("sample", lat)},
                        attrs=da.attrs, name=da.name)
