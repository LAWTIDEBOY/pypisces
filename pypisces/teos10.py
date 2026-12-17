"""
TEOS-10 thermodynamics and Temperature-Salinity diagrams.

Following the TEOS-10 recommendations (IOC, SCOR and IAPSO 2010,
https://www.teos-10.org), water properties are expressed as **Absolute
Salinity** S_A (g/kg) and **Conservative Temperature** Θ (°C), and density
as potential density anomaly σ_p = ρ(S_A, Θ, p_ref) - 1000 kg/m3. All
computations use the official Gibbs SeaWater (GSW) Python toolbox ``gsw``.

Input variables are converted from what the model or the atlas provides:

==================  =====================================================
temperature kind    typical source
==================  =====================================================
``"potential"``     NEMO with EOS-80 (``votemper``/``thetao``, θ)
``"conservative"``  NEMO >= 4 with TEOS-10 (``nn_eos=-1``, ``thetao`` = Θ)
``"insitu"``        WOA ``t_an``, CTD/Argo profiles
==================  =====================================================

==================  =====================================================
salinity kind       typical source
==================  =====================================================
``"practical"``     NEMO EOS-80 ``vosaline``/``so``, WOA ``s_an`` (S_P)
``"absolute"``      NEMO >= 4 with TEOS-10 (``so`` = S_A)
==================  =====================================================

With ``"auto"`` the kind is guessed from the CF ``standard_name``
attribute (e.g. ``sea_water_conservative_temperature``), else defaults to
potential temperature / practical salinity, the classic NEMO (EOS-80)
outputs. Check your namelist (``nn_eos``) and set the kinds explicitly when
in doubt.
"""
from __future__ import annotations

import re

import numpy as np
import xarray as xr

try:
    import gsw
except ImportError:  # pragma: no cover
    gsw = None

SA_ATTRS = {"standard_name": "sea_water_absolute_salinity", "long_name": "Absolute Salinity", "units": "g/kg"}
CT_ATTRS = {"standard_name": "sea_water_conservative_temperature", "long_name": "Conservative Temperature",
            "units": "degC"}
SA_LABEL = r"Absolute Salinity, $S_A$ [g kg$^{-1}$]"
CT_LABEL = r"Conservative Temperature, $\Theta$ [°C]"


def _need_gsw():
    if gsw is None:
        raise ImportError("TEOS-10 functions need the 'gsw' package: pip install gsw")


def _ufunc(f, *args):
    return xr.apply_ufunc(f, *args, dask="parallelized", output_dtypes=[float])


def _guess(da, kind, table, default):
    if kind != "auto":
        return kind
    sn = (da.attrs.get("standard_name", "") + " " + da.attrs.get("long_name", "")).lower()
    for key, val in table:
        if key in sn:
            return val
    return default


_T_TABLE = (("conservative", "conservative"), ("potential", "potential"), ("in situ", "insitu"),
            ("in_situ", "insitu"), ("sea_water_temperature", "insitu"))
_S_TABLE = (("absolute", "absolute"), ("practical", "practical"), ("sea_water_salinity", "practical"))


def pressure(depth, lat):
    """Sea pressure (dbar) from depth (m, positive down) and latitude."""
    _need_gsw()
    return _ufunc(gsw.p_from_z, -depth, lat).assign_attrs(standard_name="sea_water_pressure", units="dbar")


def to_teos10(temp, sal, temp_kind="auto", sal_kind="auto", lon=None, lat=None, depth=None):
    """Convert model or observed temperature/salinity to TEOS-10 S_A and Θ.

    Parameters
    ----------
    temp, sal : DataArray (same grid), on the ORCA grid (2-D ``lon/lat``
        coordinates, e.g. from :func:`open_nemo` with a grid) or on a regular
        grid (WOA).
    temp_kind : "auto", "potential", "conservative" or "insitu"
    sal_kind : "auto", "practical" or "absolute"
    lon, lat, depth : override the coordinates taken from ``temp``.

    Returns
    -------
    Dataset with ``SA`` (g/kg), ``CT`` (°C) and ``p`` (dbar).
    """
    _need_gsw()
    lon = temp["lon"] if lon is None else lon
    lat = temp["lat"] if lat is None else lat
    depth = temp["depth"] if depth is None else depth
    tk = _guess(temp, temp_kind, _T_TABLE, "potential")
    sk = _guess(sal, sal_kind, _S_TABLE, "practical")
    p = pressure(depth, lat)
    if sk == "absolute":
        SA = sal
    elif sk == "practical":
        SA = _ufunc(gsw.SA_from_SP, sal, p, lon, lat)
    else:
        raise ValueError(f"unknown salinity kind {sk!r}")
    if tk == "conservative":
        CT = temp
    elif tk == "potential":
        CT = _ufunc(gsw.CT_from_pt, SA, temp)
    elif tk == "insitu":
        CT = _ufunc(gsw.CT_from_t, SA, temp, p)
    else:
        raise ValueError(f"unknown temperature kind {tk!r}")
    ds = xr.Dataset({"SA": SA.where(sal.notnull()).assign_attrs(SA_ATTRS),
                     "CT": CT.where(temp.notnull()).assign_attrs(CT_ATTRS),
                     "p": p})
    ds.attrs["conversion"] = f"TEOS-10 (gsw {gsw.__version__}) from {tk} temperature and {sk} salinity"
    return ds


def sigma(SA, CT, p_ref=0):
    """Potential density anomaly σ (kg/m3) referenced to ``p_ref`` dbar
    (0, 1000, 2000, 3000, 4000 -> σ0...σ4)."""
    _need_gsw()
    f = {0: gsw.sigma0, 1000: gsw.sigma1, 2000: gsw.sigma2, 3000: gsw.sigma3, 4000: gsw.sigma4}.get(p_ref)
    out = _ufunc(f, SA, CT) if f is not None else _ufunc(lambda s, t: gsw.rho(s, t, p_ref) - 1000.0, SA, CT)
    return out.assign_attrs(standard_name="sea_water_sigma_theta" if p_ref == 0 else "",
                            long_name=f"Potential density anomaly referenced to {p_ref} dbar", units="kg/m3")


def freezing_temperature(SA, p, saturation_fraction=1.0):
    """Freezing Conservative Temperature (°C) of seawater (TEOS-10
    ``CT_freezing``); ``saturation_fraction`` = 1 for air-saturated water,
    0 for air-free water."""
    _need_gsw()
    return _ufunc(lambda s, pp: gsw.CT_freezing(s, pp, saturation_fraction), SA, p).assign_attrs(
        long_name="Freezing Conservative Temperature", units="degC")


def potential_temperature(temp, sal, temp_kind="auto", sal_kind="auto"):
    """Potential temperature θ (°C, reference 0 dbar) from temperature and
    salinity (e.g. WOA in-situ ``t_an`` and ``s_an``), to compare with the
    NEMO EOS-80 potential temperature."""
    _need_gsw()
    ts = to_teos10(temp, sal, temp_kind=temp_kind, sal_kind=sal_kind)
    out = _ufunc(gsw.pt_from_CT, ts["SA"], ts["CT"]).where(temp.notnull()).rename("theta")
    out.attrs = {"standard_name": "sea_water_potential_temperature", "long_name": "Potential temperature",
                 "units": "degC"}
    return out


def oxygen_solubility(temp, sal, temp_kind="auto", sal_kind="auto"):
    """Oxygen solubility (saturation concentration in equilibrium with air,
    µmol/kg; Garcia and Gordon 1992, TEOS-10 ``gsw.O2sol``) from temperature
    and salinity, as :func:`to_teos10` reads them."""
    _need_gsw()
    ts = to_teos10(temp, sal, temp_kind=temp_kind, sal_kind=sal_kind)
    lon, lat = temp["lon"], temp["lat"]
    out = _ufunc(gsw.O2sol, ts["SA"], ts["CT"], ts["p"], lon, lat)
    out = out.where(temp.notnull()).rename("O2sol")
    out.attrs = {"long_name": "Oxygen solubility (Garcia and Gordon 1992)", "units": "umol/kg"}
    return out


def aou(o2, temp, sal, temp_kind="auto", sal_kind="auto"):
    """Apparent Oxygen Utilisation = O2 solubility - O2, in the units of
    ``o2`` (model per-volume units such as mmol/m3, converted with the
    in-situ density of each cell, or per-mass units µmol/kg)."""
    from .obs import parse_units, seawater_density
    sat = oxygen_solubility(temp, sal, temp_kind, sal_kind)                     # µmol/kg
    kind, factor = parse_units(o2.attrs.get("units", "mmol/m3"))
    if kind == "mass":                                                           # factor: to mol/kg
        sat_u = sat * 1e-6 / factor
    else:                                                                        # per volume, factor: to mol/m3
        rho = seawater_density(temp, sal, "insitu", temp_kind, sal_kind)
        sat_u = sat * 1e-6 * rho / factor                                        # µmol/kg * kg/m3 -> mol/m3 -> units
    out = (sat_u - o2).rename("AOU")
    out.attrs = {"long_name": "Apparent Oxygen Utilisation", "units": o2.attrs.get("units", "mmol/m3")}
    return out


# --------------------------------------------------------------- T-S plots
def _flat(ds, weights, color):
    sa, ct = ds["SA"], ds["CT"]
    sa, ct = xr.broadcast(sa, ct)
    arrays = [sa, ct]
    if weights is not None:
        arrays.append(xr.broadcast(weights, sa)[0])
    if color is not None:
        arrays.append(xr.broadcast(color, sa)[0])
    vals = [np.ravel(a.transpose(*sa.dims).values) for a in arrays]
    ok = np.isfinite(vals[0]) & np.isfinite(vals[1])
    if weights is not None:
        ok &= np.isfinite(vals[2]) & (vals[2] > 0)
    return [v[ok] for v in vals]


def plot_ts(data, labels=None, weights=None, kind="scatter", color_by=None, ax=None, fig=None, p_ref=0,
            sigma_levels=None, freezing=True, freezing_pressures=(0,), saturation_fraction=1.0,
            xlim=None, ylim=None, bins=(200, 200), max_points=200_000, balance=True, cmap="viridis", colors=None,
            colorbar=True, cbar_label=None, title=None, figsize=(7.5, 6.5), seed=0, **kwargs):
    """Temperature-Salinity diagram in TEOS-10 variables (S_A, Θ) with
    potential-density (σ_p) isolines and the freezing line(s).

    Parameters
    ----------
    data : Dataset with ``SA`` and ``CT`` (from :func:`to_teos10`), or a list
        of them (e.g. model and WOA, or several regions).
    labels : list of str, one per dataset.
    weights : DataArray or list (one per dataset), e.g. cell volumes
        (``grid.volume``) for a volume-weighted water-mass census.
    kind : "scatter" (points, optionally coloured by ``color_by``) or
        "hist" (weighted 2-D histogram: filled for the first dataset,
        contour lines for the others).
    color_by : DataArray (or list) broadcastable to the data, e.g. depth or
        latitude, for "scatter".
    p_ref : reference pressure (dbar) of the density isolines (0 -> σ0).
    sigma_levels : isoline values (default: automatic, every 0.5 kg/m3).
    freezing : draw the freezing line Θ_f(S_A, p) for each pressure in
        ``freezing_pressures`` (dbar).
    ax, fig : draw into an existing axes (subplot) / figure; default: new figure.
    max_points : random subsample of scatter points (per dataset; with
        ``weights`` the subsampling probability is proportional to them).
    balance : subsample every dataset to the same number of points, so a
        dense atlas does not hide a coarse model.
    """
    _need_gsw()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    datasets = data if isinstance(data, (list, tuple)) else [data]
    n = len(datasets)
    labels = labels or [None] * n
    weights = weights if isinstance(weights, (list, tuple)) else [weights] * n
    color_by = color_by if isinstance(color_by, (list, tuple)) else [color_by] * n
    from .plotting import compute_once
    datasets, weights, color_by = compute_once(datasets, weights, color_by)   # lazy inputs read once
    colors = colors or [plt.get_cmap("tab10")(k) for k in range(n)]
    from .plotting import get_fig_ax
    fig, ax = get_fig_ax(ax, fig, figsize)
    rng = np.random.default_rng(seed)
    flats = [_flat(d, w, c) for d, w, c in zip(datasets, weights, color_by)]

    # axis limits
    allsa = np.concatenate([f[0] for f in flats])
    allct = np.concatenate([f[1] for f in flats])
    if xlim is None:
        lo, hi = np.percentile(allsa, [0.1, 99.9])
        pad = 0.05 * (hi - lo + 1e-6)
        xlim = (lo - pad, hi + pad)
    if ylim is None:
        lo, hi = np.percentile(allct, [0.1, 99.9]) if allct.size else (-2, 30)
        pad = 0.05 * (hi - lo + 1e-6)
        bottom = lo - pad
        if freezing:  # make sure the lowest freezing line is visible
            tf = gsw.CT_freezing(np.array([max(xlim[0], 0.0), xlim[1]]), max(freezing_pressures), saturation_fraction)
            bottom = min(bottom, float(np.nanmin(tf)) - 0.4)
        ylim = (bottom, hi + pad)

    mappable = None
    npts = min(max_points, min(f[0].size for f in flats)) if balance else max_points
    order = list(enumerate(zip(flats, labels, colors)))
    if kind == "scatter":
        order = order[::-1]                    # first dataset drawn last, i.e. on top
    for k, (f, lab, col) in order:
        sa, ct = f[0], f[1]
        w = f[2] if weights[k] is not None else None
        c = f[-1] if color_by[k] is not None else None
        if kind == "scatter":
            idx = np.arange(sa.size)
            if sa.size > npts:
                p = None if w is None else w / w.sum()   # weighted subsampling (e.g. by volume)
                idx = rng.choice(sa.size, npts, replace=False, p=p)
            if c is not None:
                mappable = ax.scatter(sa[idx], ct[idx], c=c[idx], s=kwargs.pop("s", 2), cmap=cmap, label=lab,
                                      rasterized=True, alpha=kwargs.pop("alpha", 0.6), **kwargs)
            else:
                ax.scatter(sa[idx], ct[idx], s=kwargs.get("s", 2), color=col, label=lab, rasterized=True,
                           alpha=kwargs.get("alpha", 0.5), edgecolors="none")
        elif kind == "hist":
            H, xe, ye = np.histogram2d(sa, ct, bins=bins, range=[xlim, ylim], weights=w)
            H = np.where(H > 0, H, np.nan).T
            if k == 0:
                mappable = ax.pcolormesh(xe, ye, H, norm=LogNorm(), cmap=cmap, rasterized=True)
                if lab:
                    ax.plot([], [], "s", color=plt.get_cmap(cmap)(0.7), label=lab)
            else:
                xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
                Hs = np.nan_to_num(H)
                lev = np.nanpercentile(H, [50, 90]) if np.isfinite(H).any() else None
                if lev is not None:
                    ax.contour(xc, yc, Hs, levels=sorted(set(lev)), colors=[col], linewidths=1.6)
                    ax.plot([], [], color=col, label=lab)
        else:
            raise ValueError("kind must be 'scatter' or 'hist'")

    # density isolines
    sg, tg = np.meshgrid(np.linspace(max(xlim[0], 0), xlim[1], 200), np.linspace(*ylim, 200))
    sig = gsw.rho(sg, tg, p_ref) - 1000.0
    if sigma_levels is None:
        lo, hi = np.nanmin(sig), np.nanmax(sig)
        step = 0.5 if hi - lo > 3 else 0.2 if hi - lo > 1 else 0.05
        sigma_levels = np.arange(np.ceil(lo / step) * step, hi, step)
    cs = ax.contour(sg, tg, sig, levels=sigma_levels, colors="0.35", linewidths=0.9, linestyles="--")
    ax.clabel(cs, fontsize="x-small", fmt="%g")
    sym = {0: "0", 1000: "1", 2000: "2", 3000: "3", 4000: "4"}.get(p_ref, f"_{{{p_ref}}}")
    ax.plot([], [], ls="--", color="0.35", lw=1.0, label=rf"$\sigma_{sym}$ [kg m$^{{-3}}$]")

    # freezing lines
    if freezing:
        sline = np.linspace(max(xlim[0], 0), xlim[1], 200)
        for p in freezing_pressures:
            tf = gsw.CT_freezing(sline, p, saturation_fraction)
            ax.plot(sline, tf, color="tab:blue", lw=1.8, ls="-" if p == 0 else ":",
                    label=rf"$\Theta_f$ (p = {p:g} dbar)")
        ax.fill_between(sline, ylim[0], gsw.CT_freezing(sline, min(freezing_pressures), saturation_fraction),
                        color="tab:blue", alpha=0.08, lw=0)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(SA_LABEL)
    ax.set_ylabel(CT_LABEL)
    if mappable is not None and colorbar:
        default = ""
        if kind == "hist":
            w0 = weights[0]
            default = "count per bin" if w0 is None else \
                f"{w0.name or 'weight'} per bin [{w0.attrs.get('units', 'm3' if w0.name == 'volume' else '')}]"
        if kind == "scatter":
            src = next(c for c in color_by if c is not None)
            default = f"{src.attrs.get('long_name', src.name or '')} [{src.attrs.get('units', '')}]"
        fig.colorbar(mappable, ax=ax, label=cbar_label or default)
    handles, labs = ax.get_legend_handles_labels()
    rank = {lab: k for k, lab in enumerate(labels) if lab}
    pairs = sorted(zip(handles, labs), key=lambda hl: rank.get(hl[1], len(rank)))   # datasets in input order
    ax.legend(*zip(*pairs), loc="upper left", fontsize="small", markerscale=4, framealpha=0.85)
    ax.set_title(title or r"$\Theta$–$S_A$ diagram (TEOS-10)")
    ax.grid(alpha=0.2)
    return fig, ax


#: usual names of the model 3-D temperature and salinity (NEMO 3.6 / 4.x, CMIP)
MODEL_TEMP_NAMES = ("votemper", "thetao", "toce", "thetao_con", "bigthetao", "potemp", "temp", "votemper_inst")
MODEL_SAL_NAMES = ("vosaline", "so", "soce", "so_abs", "absso", "salinity", "salt", "vosaline_inst")


def find_model_ts(ds, three_d=True):
    """Names ``(temperature, salinity)`` of the model T/S in a grid_T Dataset,
    whatever the output convention: ``votemper``/``vosaline`` (NEMO 3.6),
    ``thetao``/``so`` (CMIP, NEMO 4), ``toce``/``soce``, ... ; otherwise the
    first variables whose CF ``standard_name`` is a sea-water temperature or
    salinity. With ``three_d`` (default), variables with a depth dimension
    come first (``tos``/``sos`` surface fields are taken only if nothing else
    exists).

    >>> tname, sname = pp.find_model_ts(T)
    >>> pp.to_obs_units(ds.NO3, temp=T[tname], sal=T[sname])"""
    def pick(names, pattern):
        cands = [n for n in names if n in ds.data_vars]
        cands += [v for v in ds.data_vars if v not in cands and
                  re.fullmatch(pattern, str(ds[v].attrs.get("standard_name", "")))]
        if three_d:
            cands.sort(key=lambda v: "depth" not in ds[v].dims)          # stable: keeps the name order
        return cands[0] if cands else None
    t = pick(MODEL_TEMP_NAMES + ("tos", "sst", "sosstsst"), r"sea_water_(potential_|conservative_)?temperature")
    s = pick(MODEL_SAL_NAMES + ("sos", "sss", "sosaline"), r"sea_water_(practical_|absolute_)?salinity")
    if t is None or s is None:
        raise KeyError(f"no {'temperature' if t is None else 'salinity'} found among {list(ds.data_vars)}; "
                       "give the names yourself, e.g. T['my_temp']")
    return t, s
