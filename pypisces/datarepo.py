"""Pre-processed atlases kept in the pypisces data repository.

Some observational products cannot be used as distributed (MATLAB or NumPy
files made from many satellite images, sub-sampled or regridded fields...).
They were pre-processed once and deposited in a public folder of the
French government drive "Fichiers" (La Suite numérique):

    https://fichiers.numerique.gouv.fr/explorer/items/8c5bd6de-162e-42df-b644-779671e1f47b

:func:`repo_sources` lists them as :class:`~pypisces.observations.ObsSource`
entries, so :func:`pypisces.download_observations` fetches them from that
folder (not from the original providers) into ``<data>/obs/pypisces_data``.
The readers are in :mod:`pypisces.satellite` (NPP and chlorophyll) and
:mod:`pypisces.maredat` (plankton biomass).

========================  =====================================================  =========
group                     files                                                  size
========================  =====================================================  =========
``npp``                   ``CBPM_CLIM.mat``, ``VGPM_CLIM.mat``                    3 MB
``chl``                   Johnson et al. (2013) Southern Ocean chlorophyll        13 MB
                          (``Johnson2013_*.npy``); OC-CCI Arctic chlorophyll
                          (``OCCCI_CLIMATOLOGY_2000_2019_May_Sept_*.nc``)
``arctic_npp``            ``NPP_ARRIGO_2003_2018_reg.npy``,                       12 MB
                          ``NPP_CMEMS_2003_2018_reg.npy``
``maredat``               one netCDF per plankton group (MAREDAT)                 0.8-2 GB each
``amoc``                  ``RAPID_transports_v2024-2.nc`` (RAPID 26.5°N, monthly  small
                          AMOC ``amoc_depth_1m``)
``poc``                   ``Global_POC_Database_2026-08-14.csv``                  12 MB
========================  =====================================================  =========

Each file is downloaded from its direct link
``https://fichiers.numerique.gouv.fr/media/item/<id>/<file name>``. If the
server answers with a web page (bot protection on some networks), the
download stops with an error: download the file by hand from the folder
above and put it at the path printed by ``pp.obs_files()``.
"""
import os

__all__ = ["REPO_FOLDER_URL", "REPO_MEDIA_URL", "REPO_FILES", "REPO_GROUPS", "MAREDAT_FILES", "repo_url",
           "repo_sources"]

REPO_FOLDER_URL = "https://fichiers.numerique.gouv.fr/explorer/items/8c5bd6de-162e-42df-b644-779671e1f47b"
REPO_MEDIA_URL = "https://fichiers.numerique.gouv.fr/media/item/{id}/{filename}"
#: Local folder of these files inside ``<data>/obs``.
REPO_DIR = "pypisces_data"

#: file name -> (drive item id, size in bytes, sub-folder, group)
REPO_FILES = {
    "CBPM_CLIM.mat": ("8cd93424-fae0-4dfd-b33b-013239560c02", 1483793, "npp", "npp"),
    "VGPM_CLIM.mat": ("18b0a26b-9053-44e4-a01a-0eac36669ea2", 1471799, "npp", "npp"),
    "Johnson2013_MEAN_1x1_Chl_mg_m3.npy": ("93a472fa-7aff-47e7-9764-ed7200006705", 86528, "chl", "chl"),
    "Johnson2013_MEAN_Chl_mg_m3.npy": ("817bce07-0e20-4e3c-9432-abac163635fd", 12441728, "chl", "chl"),
    "Johnson2013_lat.npy": ("2183426b-20a1-4ac1-a057-44ab10deefbb", 5888, "chl", "chl"),
    "Johnson2013_lon.npy": ("7a75f2d0-100e-407a-bf21-95af994fd22a", 34688, "chl", "chl"),
    "Johnson2013_timestamps.npy": ("6d2a5610-11af-407f-8a1a-76c7b4a4d48a", 4459, "chl", "chl"),
    "OCCCI_CLIMATOLOGY_2000_2019_May_Sept_Mean_CHL_025deg.nc": ("7b0bfbd5-b418-4c59-91e3-f4d911bca57e", 4178464,
                                                                "chl", "chl"),
    "NPP_ARRIGO_2003_2018_reg.npy": ("b0bd2ecd-e1d7-45a7-8162-410a9b7e3033", 4144436, "npp", "arctic_npp"),
    "NPP_CMEMS_2003_2018_reg.npy": ("d503fa35-7011-465d-b383-1d708f0e48ed", 8288744, "npp", "arctic_npp"),
    "MarEDat20120215Foraminifers.nc": ("e69b73ee-43fb-48a8-945e-5154970f4d3a", 1437008952, "maredat", "maredat"),
    "MarEDat20120216Macrozooplankton.nc": ("6f641724-2621-495d-b942-6495930351e4", 1437008952, "maredat", "maredat"),
    "MarEDat20120424Microzooplankton.nc": ("fbcf220d-163d-41c6-a67a-01a813cec330", 821149184, "maredat", "maredat"),
    "MarEDat20120424Phaeocystis_filtered.nc": ("a51d2cbf-0928-41f8-a32b-58bd50640978", 2052891957, "maredat",
                                               "maredat"),
    "MarEDat20120524Mesozooplankton.nc": ("8ae6d23d-78cf-4769-a1a7-589713eb8908", 821149184, "maredat", "maredat"),
    "MarEDat20120716Diatoms.nc": ("fbd2784d-8e5d-476d-a695-ad99edfe62be", 821149184, "maredat", "maredat"),
    "MarEDat20130523Coccolithophores.nc": ("87c4fa28-53e7-4cf1-8382-ef2290d24a2b", 1437008952, "maredat", "maredat"),
    "Global_POC_Database_2026-08-14.csv": ("34aa5a03-14e4-4201-a153-81b6b45bd77c", 12026995, "poc", "poc"),
    # RAPID 26.5°N transports, monthly AMOC time series (amoc_depth_1m, Sv)
    "RAPID_transports_v2024-2.nc": ("52769ce4-e99d-4a0b-a6f0-ba6a88bbe54b", None, "amoc", "amoc"),
    # air-sea CO2 flux products: Chau et al. (2022) CMEMS-LSCE-FFNN (pre-processed) and Takahashi et al. (2009)
    "dataset_CO2_Chauetal2020.nc": ("4cd78e07-fcfa-4c50-86df-ab4fd05ad7bd", 645726264, "co2", "co2"),
    "CO2flux2018Takahashi2009.txt": ("7d5502fc-a976-4316-b40d-6aa6ad1cae2c", 151457, "co2", "co2"),
}
#: MAREDAT group -> file name
MAREDAT_FILES = {
    "Foraminifers": "MarEDat20120215Foraminifers.nc",
    "Macrozooplankton": "MarEDat20120216Macrozooplankton.nc",
    "Microzooplankton": "MarEDat20120424Microzooplankton.nc",
    "Phaeocystis": "MarEDat20120424Phaeocystis_filtered.nc",
    "Mesozooplankton": "MarEDat20120524Mesozooplankton.nc",
    "Diatoms": "MarEDat20120716Diatoms.nc",
    "Coccolithophores": "MarEDat20130523Coccolithophores.nc",
}
REPO_GROUPS = ("npp", "chl", "arctic_npp", "amoc", "co2", "maredat", "poc")
#: RAPID file of the repository (pp.open_rapid)
RAPID_FILE = "RAPID_transports_v2024-2.nc"

#: file name -> catalogue name (pp.obs_path)
_NAMES = {
    "CBPM_CLIM.mat": "npp_cbpm_clim", "VGPM_CLIM.mat": "npp_vgpm_clim",
    "Johnson2013_MEAN_1x1_Chl_mg_m3.npy": "chl_johnson2013_1x1", "Johnson2013_MEAN_Chl_mg_m3.npy": "chl_johnson2013",
    "Johnson2013_lat.npy": "chl_johnson2013_lat", "Johnson2013_lon.npy": "chl_johnson2013_lon",
    "Johnson2013_timestamps.npy": "chl_johnson2013_timestamps",
    "OCCCI_CLIMATOLOGY_2000_2019_May_Sept_Mean_CHL_025deg.nc": "chl_occci_arctic",
    "NPP_ARRIGO_2003_2018_reg.npy": "npp_arctic_lewis2020", "NPP_CMEMS_2003_2018_reg.npy": "npp_arctic_cmems",
    "Global_POC_Database_2026-08-14.csv": "poc_database",
    "RAPID_transports_v2024-2.nc": "rapid_transports",
    "dataset_CO2_Chauetal2020.nc": "co2flux_chau2022",
    "CO2flux2018Takahashi2009.txt": "co2flux_takahashi2009",
    **{f: f"maredat_{g.lower()}" for g, f in MAREDAT_FILES.items()},
}
_DESCRIPTIONS = {
    "npp_cbpm_clim": "Satellite NPP, CbPM, MODIS monthly climatology 2002-2024, 1 deg (mg C m-2 d-1)",
    "npp_vgpm_clim": "Satellite NPP, VGPM, MODIS monthly climatology 2002-2024, 1 deg (mg C m-2 d-1)",
    "chl_johnson2013": "Southern Ocean chlorophyll a (Johnson et al. 2013 algorithm), mean, 1/12 deg (mg m-3)",
    "chl_johnson2013_1x1": "Southern Ocean chlorophyll a (Johnson et al. 2013 algorithm), mean, 1 deg (mg m-3)",
    "chl_johnson2013_lat": "latitudes of the 1/12 deg Johnson et al. (2013) field",
    "chl_johnson2013_lon": "longitudes of the 1/12 deg Johnson et al. (2013) field",
    "chl_johnson2013_timestamps": "months averaged in the Johnson et al. (2013) mean",
    "chl_occci_arctic": "Arctic chlorophyll a, OC-CCI (CMEMS), May-September mean 2000-2019, 0.25 deg (mg m-3)",
    "npp_arctic_lewis2020": "Arctic NPP, Lewis et al. (2020) algorithm, mean 2003-2018, 0.25 deg",
    "npp_arctic_cmems": "Arctic NPP, CMEMS OC-CCI global product, mean 2003-2018, 0.25 deg",
    "poc_database": "global POC flux database (CSV: sediment traps and 234Th, mg C m-2 d-1; read with pp.open_poc_flux)",
    "rapid_transports": "RAPID-MOCHA 26.5N transports v2024.2, monthly AMOC in depth space (amoc_depth_1m, Sv)",
    "co2flux_chau2022": "Chau et al. (2022) CMEMS-LSCE-FFNN surface pCO2 and air-sea CO2 flux (pre-processed)",
    "co2flux_takahashi2009": "Takahashi et al. (2009) climatological air-sea CO2 flux, reference year 2000, 4x5 deg",
    **{f"maredat_{g.lower()}": f"MAREDAT {g} biomass and abundance, monthly, 1 deg, 33 depths" for g in MAREDAT_FILES},
}
_CITATIONS = {
    "npp": "Oregon State University Ocean Productivity, standard products (Behrenfeld and Falkowski 1997, VGPM; "
           "Westberry et al. 2008, CbPM): https://orca.science.oregonstate.edu",
    "chl_johnson2013": "Johnson, R., Strutton, P. G., Wright, S. W., McMinn, A. and Meiners, K. M. (2013), JGR Oceans "
                       "118, doi:10.1002/jgrc.20270",
    "chl_occci_arctic": "Copernicus Marine product OCEANCOLOUR_ARC_BGC_L4_MY_009_124 (OC-CCI)",
    "npp_arctic_lewis2020": "Lewis, K. M., van Dijken, G. L. and Arrigo, K. R. (2020), Science 369, 198-202, "
                            "doi:10.1126/science.aay8380; Lewis, K. M., Mitchell, B. G., van Dijken, G. L. and "
                            "Arrigo, K. R. (2020), JGR Oceans, doi:10.1029/2019JC015706",
    "npp_arctic_cmems": "Copernicus Marine product OCEANCOLOUR_GLO_BGC_L4_MY_009_104 (OC-CCI)",
    "co2flux_chau2022": "Chau, T. T. T., Gehlen, M. and Chevallier, F. (2022), Biogeosciences 19, 1087-1109, "
                        "doi:10.5194/bg-19-1087-2022; Copernicus Marine MULTIOBS_GLO_BGC_CARBON_SURFACE_MYNRT_015_008",
    "co2flux_takahashi2009": "Takahashi, T. et al. (2009), Deep-Sea Res. II 56, 554-577, doi:10.1016/j.dsr2.2008.12.009",
    "rapid_transports": "Moat, B. I. et al., Atlantic meridional overturning circulation observed by the RAPID-MOCHA-"
                        "WBTS array at 26N (v2024.2), British Oceanographic Data Centre - NERC; https://rapid.ac.uk",
    "maredat": "Buitenhuis, E. T. et al. (2013), MAREDAT: towards a world atlas of MARine Ecosystem DATa, ESSD 5, "
               "227-239, doi:10.5194/essd-5-227-2013",
}


def repo_url(filename):
    """Direct download link of a file of the data repository."""
    item = REPO_FILES[filename][0]
    if item is None:                      # id not known yet: the folder (manual download)
        return REPO_FOLDER_URL
    return REPO_MEDIA_URL.format(id=item, filename=filename)


def repo_name(filename):
    """Catalogue name (:func:`pypisces.obs_path`) of a repository file."""
    return _NAMES[filename]


def repo_path(filename):
    """Path of a repository file relative to ``<data>/obs``."""
    return os.path.join(REPO_DIR, REPO_FILES[filename][2], filename)


def repo_sources(groups=("npp", "chl", "arctic_npp", "amoc", "co2"), maredat=(), poc=False, johnson_full=True):
    """:class:`~pypisces.observations.ObsSource` entries of the data
    repository (nothing is downloaded).

    ``groups``: any of ``"npp"`` (CbPM and VGPM climatologies), ``"chl"``
    (Johnson et al. 2013 Southern Ocean and OC-CCI Arctic chlorophyll),
    ``"arctic_npp"`` (Lewis et al. 2020 and CMEMS Arctic NPP), ``"amoc"``
    (RAPID 26.5°N transports, ``RAPID_transports_v2024-2.nc``), ``"co2"``
    (air-sea CO2 flux: Chau et al. 2022 pre-processed, 646 MB, and
    Takahashi et al. 2009).
    ``maredat``: MAREDAT groups (keys of :data:`MAREDAT_FILES`, or True for
    all; 0.8-2 GB per file). ``poc``: the POC database (CSV).
    ``johnson_full=False`` leaves out the 1/12° Johnson et al. field (12 MB;
    the 1° field is always included)."""
    from .observations import ObsSource
    if maredat is True:
        maredat = tuple(MAREDAT_FILES)
    if isinstance(maredat, str):
        maredat = (maredat,)
    bad = [g for g in maredat if g not in MAREDAT_FILES]
    if bad:
        raise ValueError(f"unknown MAREDAT group(s) {bad}; choose among {list(MAREDAT_FILES)}")
    wanted = [f for f, (_, _, _, g) in REPO_FILES.items() if g in groups and g not in ("maredat", "poc")]
    if not johnson_full:
        wanted = [f for f in wanted if f not in ("Johnson2013_MEAN_Chl_mg_m3.npy", "Johnson2013_lat.npy",
                                                 "Johnson2013_lon.npy")]
    wanted += [MAREDAT_FILES[g] for g in maredat]
    if poc:
        wanted.append("Global_POC_Database_2026-08-14.csv")
    out = []
    for f in wanted:
        name = _NAMES[f]
        group = REPO_FILES[f][3]
        key = "chl_johnson2013" if f.startswith("Johnson") else name
        cit = _CITATIONS.get(key) or _CITATIONS.get(group, "")
        if group == "maredat":
            from .maredat import MAREDAT_GROUPS
            g = next(k for k, v in MAREDAT_FILES.items() if v == f)
            cit = "; ".join(c for c in (MAREDAT_GROUPS[g]["citation"], cit) if c)
        out.append(ObsSource(name=name, url=repo_url(f), filename=repo_path(f), group=f"pypisces data ({group})",
                             description=_DESCRIPTIONS[name], citation=cit, expect_netcdf=f.endswith(".nc"),
                             extra={"manual_url": REPO_FOLDER_URL, "size": REPO_FILES[f][1]}))
    return out


# ----------------------------------------------------------------- whole folders of the repository
#: Folders of the repository downloaded as a whole (listed at download time through the drive API):
#: NSIDC-0051 v2 monthly sea-ice concentration maps (original NSIDC file names), per hemisphere.
REPO_FOLDERS = {
    "nsidc0051": "71a8192c-3f37-4d84-8b15-5795d0b194f2",
    "nsidc0051/north/monthly": "7057f8fd-c4bc-4382-b97f-78df57f78620",
    "nsidc0051/south/monthly": "1d02735f-5c48-4a94-afa2-5036501f584e",
}
REPO_API = "https://fichiers.numerique.gouv.fr/api/v1.0/items/{id}/children/?page_size=200"


def list_repo_folder(folder_id, check_certificate=None, timeout=60, retries=3):
    """Files of a public folder of the repository: list of dicts with
    ``filename``, ``size`` (bytes), ``url`` (direct download) and ``id``,
    read through the drive API (all pages). Sub-folders are not entered."""
    import json
    import ssl
    import time
    import urllib.request
    from . import observations as ob
    check = ob.CHECK_CERTIFICATE if check_certificate is None else check_certificate
    ctx = None if check else ssl._create_unverified_context()
    fid = REPO_FOLDERS.get(folder_id, folder_id)
    url, out = REPO_API.format(id=fid), []
    while url:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "pypisces python-urllib",
                                                          "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                    page = json.loads(r.read().decode("utf-8"))
                break
            except Exception as err:  # network errors: retry
                if attempt == retries - 1:
                    raise ob.DownloadError(f"cannot list the repository folder {folder_id} ({err}); folder: "
                                           f"https://fichiers.numerique.gouv.fr/explorer/items/{fid}") from err
                time.sleep(2 ** attempt)
        for it in page.get("results", []):
            if it.get("type") == "file" and it.get("upload_state", "ready") == "ready":
                fn = it.get("filename") or it.get("title")
                out.append({"filename": fn, "size": it.get("size"), "id": it.get("id"),
                            "url": it.get("url") or f"https://fichiers.numerique.gouv.fr/media/item/{it['id']}/{fn}"})
        url = page.get("next")
    return out


def download_repo_folder(folder_id, dest, keep=None, overwrite=False, dry_run=False, verbose=True, threads=8,
                         check_certificate=None):
    """Download the files of a repository folder into ``dest`` (once: a
    file already there with the same size is skipped). ``keep``: function
    ``filename -> bool`` selecting files. Returns the paths present."""
    from concurrent.futures import ThreadPoolExecutor
    from .observations import download_file
    files = [f for f in list_repo_folder(folder_id, check_certificate) if keep is None or keep(f["filename"])]
    os.makedirs(dest, exist_ok=True)

    def present(f):
        p = os.path.join(dest, f["filename"])
        return os.path.exists(p) and (not f["size"] or os.path.getsize(p) == f["size"])

    todo = [f for f in files if overwrite or not present(f)]
    if verbose:
        print(f"repository {folder_id}: {len(files)} files, {len(todo)} to download -> {dest}")
    failed = []
    if todo and not dry_run:
        def get(f):
            try:
                download_file(f["url"], os.path.join(dest, f["filename"]), progress=False, overwrite=True,
                              expect_netcdf=False, check_certificate=check_certificate)
                return None
            except Exception as err:
                return f"{f['filename']}: {err}"
        with ThreadPoolExecutor(max(1, threads)) as ex:
            for i, res in enumerate(ex.map(get, todo), 1):
                if res:
                    failed.append(res)
                if verbose and (i % 50 == 0 or i == len(todo)):
                    print(f"  {i}/{len(todo)} done" + (f", {len(failed)} failed" if failed else ""), flush=True)
    if failed and verbose:
        print(f"  {len(failed)} files failed (run again to retry), e.g. {failed[0]}")
    paths = [os.path.join(dest, f["filename"]) for f in files]
    return paths if dry_run else [p for p in paths if os.path.exists(p)]
