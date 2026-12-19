"""Growth limitation of the PISCES phytoplankton groups: which factor limits most.

Every term is a factor between 0 and 1 that multiplies the maximum growth rate
(1 = no limitation), so the most limiting factor of a group is the smallest
term (Liebig's law of the minimum, as in PISCES ``p4zlim`` / ``p4zprod``).

Terms, per group (``"nano"`` nanophytoplankton, ``"diatoms"``, ``"pico"``
picophytoplankton of PISCES-QUOTA):

* **light**: online diagnostic ``LNlight`` / ``LDlight`` / ``LPlight``
  (``diad_T``), ``1 - exp(-alpha PAR theta / mu)``;
* **nitrogen**, **phosphate**, **silicate** (diatoms only): computed offline
  from the ``ptrc_T`` concentrations with the Michaelis–Menten forms of
  ``p4zlim`` (PISCES writes only their minimum, ``LNnut`` / ``LDnut``):
  nitrogen ``(NO3 K_NH4 + NH4 K_NO3) / (K_NO3 K_NH4 + K_NH4 NO3 + K_NO3 NH4)``
  (nitrate only without ``NH4``), phosphate ``PO4 / (PO4 + K_PO4)``, silicate
  ``Si / (Si + K_Si)``; the half-saturation constants (:data:`PISCES_LIM`,
  defaults of ``namelist_pisces_ref``) grow with the biomass of the group as in
  ``p4zlim`` (``scale_with_biomass``);
* **iron**: online ``LNFe`` / ``LDFe`` / ``LPFe`` (quota-based in PISCES) when
  written, otherwise ``Fer / (Fer + K_Fe)`` from the dissolved iron;
* **temperature**: PISCES growth increases with temperature without optimum,
  ``mu_max = mu0 exp(0.063913 T)`` (``Mumax``), so the factor is relative to a
  reference temperature: ``exp(0.063913 (T - t_ref))``, capped at 1, with
  ``t_ref`` the warmest model water by default (``Mumax / max(Mumax)``).
  Shown on the maps but not ranked by default (it depends on ``t_ref``).

The most limiting factor is drawn as a categorical map, hatched where even the
smallest term exceeds 0.5 (no factor strongly limiting).

Concentrations are used as written by the model (mmol/m3), with constants in
the same units: PISCES keeps NO3 and PO4 in its own (carbon-equivalent) units
internally and its constants apply to those, so do not convert them to
nitrogen or phosphorus units first.
"""
import numpy as np
import xarray as xr

__all__ = ["PISCES_LIM", "PHYTO_GROUPS", "LIMITATION_COLORS", "limitation_terms", "limitation_layer",
           "most_limiting", "plot_limitation", "plot_most_limiting", "check_limitation"]

#: PISCES phytoplankton groups: online diagnostic letter, biomass tracer, label
PHYTO_GROUPS = {
    "nano": {"letter": "N", "tracer": "PHY", "label": "nanophytoplankton"},
    "diatoms": {"letter": "D", "tracer": "PHY2", "label": "diatoms"},
    "pico": {"letter": "P", "tracer": "PIC", "label": "picophytoplankton"},
}

#: Half-saturation constants (mmol/m3 = 1e6 x the namelist values in mol/L, namp4zlim of
#: namelist_pisces_ref) and size parameters (biomass threshold ``xsize``, mmol/m3; ratio ``xsizer``)
PISCES_LIM = {
    "nano": {"no3": 1.0, "nh4": 0.1, "po4": 0.1, "fer": 1e-3, "si": None, "xsize": 1.0, "xsizer": 3.0},
    "diatoms": {"no3": 3.0, "nh4": 0.3, "po4": 0.3, "fer": 3e-3, "si": 2.0, "xsize": 1.0, "xsizer": 3.0},
    "pico": {"no3": 0.7, "nh4": 0.7, "po4": 0.7, "fer": 1e-3, "si": None, "xsize": 1.0, "xsizer": 1.0},
}

#: colour of each factor on the "most limiting" maps
LIMITATION_COLORS = {"light": "#f2c12e", "nitrogen": "#3b6fb6", "phosphate": "#8e5fb5", "silicate": "#4fb3a9",
                     "iron": "#c0392b", "temperature": "#e67e22"}

_ORDER = ("light", "nitrogen", "phosphate", "silicate", "iron", "temperature")
_TFAC = 0.063913                      # PISCES tgfunc: exp(0.063913 T) = 1.066**T


def _group(group):
    g = str(group).lower()
    for k in PHYTO_GROUPS:
        if g == k or g in (PHYTO_GROUPS[k]["letter"].lower(), PHYTO_GROUPS[k]["tracer"].lower(),
                           PHYTO_GROUPS[k]["label"]) or (len(g) >= 3 and k.startswith(g)):
            return k
    raise ValueError(f"unknown phytoplankton group {group!r}: {list(PHYTO_GROUPS)}")


def _get(dsets, *names):
    for ds in dsets:
        if ds is None:
            continue
        for n in names:
            if n in ds:
                return ds[n]
    return None


def limitation_terms(group="nano", diad=None, ptrc=None, temperature=None, t_ref=None, mu0=0.8, constants=None,
                     scale_with_biomass=True, factors=None, verbose=True, namelist=None):
    """Growth-limitation terms (0–1, 1 = not limiting) of one PISCES
    phytoplankton group: light, nitrogen, phosphate, silicate (diatoms),
    iron and temperature (see the module documentation for the formulas).

    ``diad``: Dataset of the online diagnostics (``L?light``, ``L?Fe``,
    ``Mumax``); ``ptrc``: Dataset of the tracers (``NO3``, ``NH4``, ``PO4``,
    ``Si``, ``Fer`` and the group biomass ``PHY`` / ``PHY2`` / ``PIC``);
    ``temperature``: temperature field, used when ``Mumax`` is not written.
    ``t_ref``: reference temperature of the temperature factor (default: the
    warmest model water; with ``Mumax``, ``mu0`` is the PISCES maximum growth
    rate at 0 °C in d-1, ``mumaxp`` of the namelist). ``constants``: overrides of :data:`PISCES_LIM` for
    this group (e.g. from your ``namelist_pisces_cfg``, in mmol/m3).
    ``namelist``: PISCES namelist path(s) (``("namelist_pisces_ref",
    "namelist_pisces_cfg")``) or a dict from :func:`pypisces.read_namelist`:
    its ``namp4zlim`` constants are used (``constants`` still overrides).
    ``factors``: subset of the terms to compute. Terms whose inputs are
    missing are left out (printed). Returns a Dataset, one variable per
    term, with the online nutrient term (``L?nut``) as attribute variable
    ``online_nut`` when written (minimum of the nutrient terms in PISCES:
    a check of the offline terms)."""
    g = _group(group)
    nml_c = {}
    if namelist is not None:
        from .namelist import pisces_settings
        nml_c = pisces_settings(namelist, verbose=False)["limitation"].get(g, {})
    c = dict(PISCES_LIM[g], **nml_c, **(constants or {}))
    L = PHYTO_GROUPS[g]["letter"]
    want = set(factors or _ORDER)
    out, missing = {}, []
    src = (ptrc, diad)
    biom = _get(src, PHYTO_GROUPS[g]["tracer"])
    if scale_with_biomass and biom is not None:
        b = biom.clip(min=0)
        scale = (np.minimum(b, c["xsize"]) + c["xsizer"] * (b - c["xsize"]).clip(min=0)) / (b + 1e-12)
        scale = scale.where(b > 0, 1.0)
    else:
        scale = 1.0
    if "light" in want:
        v = _get((diad, ptrc), f"L{L}light")
        if v is None:
            missing.append(f"light (L{L}light)")
        else:
            out["light"] = v
    if "nitrogen" in want:
        no3, nh4 = _get(src, "NO3"), _get(src, "NH4")
        if no3 is None:
            missing.append("nitrogen (NO3)")
        else:
            kn, ka = c["no3"] * scale, c["nh4"] * scale
            no3 = no3.clip(min=0)
            if nh4 is None:
                out["nitrogen"] = no3 / (no3 + kn)
            else:
                nh4 = nh4.clip(min=0)
                out["nitrogen"] = (no3 * ka + nh4 * kn) / (kn * ka + ka * no3 + kn * nh4)
            out["nitrogen"].attrs["note"] = "NO3 + NH4" if nh4 is not None else "NO3 only"
    if "phosphate" in want:
        po4 = _get(src, "PO4")
        if po4 is None:
            missing.append("phosphate (PO4)")
        else:
            po4 = po4.clip(min=0)
            out["phosphate"] = po4 / (po4 + c["po4"] * scale)
    if "silicate" in want and c.get("si"):
        si = _get(src, "Si", "SIL", "silicate")
        if si is None:
            missing.append("silicate (Si)")
        else:
            si = si.clip(min=0)
            out["silicate"] = si / (si + c["si"])
    if "iron" in want:
        v = _get((diad, ptrc), f"L{L}Fe")
        if v is not None:
            out["iron"] = v
            out["iron"].attrs["note"] = f"online L{L}Fe"
        else:
            fer = _get(src, "Fer")
            if fer is None:
                missing.append(f"iron (L{L}Fe or Fer)")
            else:
                fer = fer.clip(min=0)
                out["iron"] = fer / (fer + c["fer"] * scale)
                out["iron"].attrs["note"] = "offline Fer / (Fer + K_Fe)"
    if "temperature" in want:
        mu = _get((diad,), "Mumax")
        if mu is not None:
            ref = mu.max() if t_ref is None else mu0 / 86400.0 * np.exp(_TFAC * float(t_ref))
            f = mu / ref
        elif temperature is not None:
            tr = float(temperature.max()) if t_ref is None else float(t_ref)
            f = np.exp(_TFAC * (temperature - tr))
        else:
            f = None
            missing.append("temperature (Mumax or a temperature field)")
        if f is not None:
            out["temperature"] = f.clip(max=1.0)
    if verbose and missing:
        print(f"[limitation {PHYTO_GROUPS[g]['label']}] left out: " + ", ".join(missing))
    if not out:
        raise ValueError(f"no limitation term could be computed for {PHYTO_GROUPS[g]['label']}")
    ds = xr.Dataset({k: v.astype("f4") for k, v in out.items()})
    for k in ds.data_vars:
        ds[k].attrs.update(units="1", long_name=f"{k} limitation term of {PHYTO_GROUPS[g]['label']}",
                           **({"note": out[k].attrs["note"]} if "note" in out[k].attrs else {}))
    online = _get((diad,), f"L{L}nut")
    if online is not None:
        ds["online_nut"] = online.astype("f4")
        ds["online_nut"].attrs.update(units="1", long_name=f"online nutrient limitation L{L}nut (not a factor)",
                                      source=f"L{L}nut")
    ds.attrs.update(group=g, label=PHYTO_GROUPS[g]["label"], tracer=PHYTO_GROUPS[g]["tracer"])
    return ds


def limitation_layer(terms, grid=None, depth=None, zmax=100.0, biomass=None, months=None, time_mean=True):
    """Maps of the limitation terms for the layer where the group grows.

    3-D terms: mean over 0–``zmax`` m weighted by the group biomass
    (``biomass``, e.g. ``ptrc.PHY2``; thickness only if None), or the level
    nearest ``depth`` (m). 2-D terms (surface diagnostics) are kept. Then the
    time mean over all steps or the calendar ``months`` (e.g. ``(12, 1, 2)``);
    ``time_mean=False`` keeps the time axis. Returns a Dataset of 2-D maps."""
    from .diagnostics import vertical_stat
    out = {}
    for k, v in terms.data_vars.items():
        if months is not None and "time" in v.dims:
            v = v.sel(time=v["time.month"].isin(list(np.atleast_1d(months))))
        if "depth" in v.dims:
            if depth is not None:
                v = v.sel(depth=depth, method="nearest")
            elif biomass is not None:
                b = biomass.clip(min=0)
                if months is not None and "time" in b.dims:
                    b = b.sel(time=b["time.month"].isin(list(np.atleast_1d(months))))
                b = b.where(v.notnull())
                v = (vertical_stat(v * b, grid, "integral", 0, zmax)
                     / vertical_stat(b, grid, "integral", 0, zmax).where(lambda x: x > 0))
            else:
                v = vertical_stat(v, grid, "mean", 0, zmax)
        if time_mean and "time" in v.dims:
            v = v.mean("time")
        out[k] = v.astype("f4")
    ds = xr.Dataset(out)
    ds.attrs.update(terms.attrs, layer=(f"{depth:g} m" if depth is not None else
                                        f"0–{zmax:g} m" + (" biomass-weighted" if biomass is not None else "")))
    return ds


def most_limiting(terms, threshold=0.5, include_temperature=False):
    """Most limiting factor at each point: the smallest term.

    Temperature is left out by default: in PISCES it scales the maximum
    growth rate (no optimum), so its term depends on the reference
    temperature and is not a limitation in the same sense
    (``include_temperature=True`` ranks it too).

    Returns ``(code, value)``: ``code`` an integer DataArray (index in
    ``code.attrs["factors"]``, NaN where no term is defined) and ``value``
    the smallest term. ``code.attrs["weak"]`` is True where even the
    smallest term is above ``threshold`` (no strong limitation)."""
    names = [k for k in _ORDER if k in terms.data_vars and (include_temperature or k != "temperature")]
    stack = xr.concat([terms[k] for k in names], dim="factor").assign_coords(factor=names)
    valid = stack.notnull().any("factor")
    filled = stack.fillna(np.inf)
    code = filled.argmin("factor").where(valid)
    value = stack.min("factor", skipna=True)
    code.attrs.update(factors=names, threshold=threshold, long_name="most limiting factor")
    code.name, value.name = "most_limiting", "min_term"
    return code, value


def _hatch(ax, value, threshold, grid=None, hatch="////"):
    """Hatch where ``value`` > threshold, from a regular-grid version of the field."""
    import cartopy.crs as ccrs
    v = value
    if v.ndim == 2 and "lon" in v.coords and v.lon.ndim == 2:
        if grid is None:
            return
        from .regrid import RegularRegridder
        v = RegularRegridder(grid, dlon=1.0, dlat=1.0, nearest_mask=False)(v)
    lon, lat = v[v.dims[-1]].values, v[v.dims[-2]].values
    vals = np.ma.masked_invalid(np.asarray(v.values, float))
    cs = ax.contourf(lon, lat, vals, levels=[threshold, np.inf], colors="none", hatches=[hatch],
                     transform=ccrs.PlateCarree())
    for col in getattr(cs, "collections", [cs]):
        try:
            col.set_edgecolor("0.25")
            col.set_linewidth(0.0)
        except AttributeError:
            pass


def plot_most_limiting(terms, grid=None, threshold=0.5, ax=None, fig=None, title=None, hatch="////",
                       legend=True, include_temperature=False, **kwargs):
    """Categorical map of the most limiting factor, hatched where no factor
    is strongly limiting (every term > ``threshold``). ``terms``: 2-D maps
    (:func:`limitation_layer`). Any :func:`plot_map` option applies (e.g.
    ``polar="north"``). Returns ``(fig, ax, code)``."""
    import matplotlib.colors as mcolors
    from matplotlib.patches import Patch
    from .plotting import plot_map
    code, value = most_limiting(terms, threshold, include_temperature)
    names = code.attrs["factors"]
    cmap = mcolors.ListedColormap([LIMITATION_COLORS[n] for n in names])
    levels = np.arange(len(names) + 1) - 0.5
    lab = terms.attrs.get("label", "")
    fig, ax, _ = plot_map(code.astype("f4"), ax=ax, fig=fig, cmap=cmap, levels=levels, extend="neither",
                          robust=False, colorbar=False, land_mask=kwargs.pop("land_mask", grid),
                          title=title if title is not None else
                          f"Most limiting factor, {lab} ({terms.attrs.get('layer', '')})".replace(" ()", ""),
                          **kwargs)
    if hatch:
        _hatch(ax, value, threshold, grid, hatch)
    if legend:
        handles = [Patch(facecolor=LIMITATION_COLORS[n], label=n) for n in names]
        if hatch:
            handles.append(Patch(facecolor="white", edgecolor="0.25", hatch=hatch,
                                 label=f"all terms > {threshold:g}"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=min(len(handles), 4),
                  fontsize="small", frameon=False)
    return fig, ax, code


def plot_limitation(terms, grid=None, threshold=0.5, ncols=4, figsize=None, suptitle=None,
                    include_temperature=False, **kwargs):
    """One figure per group: a map of every limitation term (0–1, same colour
    scale) and the map of the most limiting factor (hatched where every term
    > ``threshold``). ``terms``: 2-D maps from :func:`limitation_layer`.
    Returns ``(fig, axes)``."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from .plotting import plot_map
    names = [k for k in _ORDER if k in terms.data_vars]
    n = len(names) + 1
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    proj = kwargs.pop("projection", None) or ccrs.Robinson()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (5.2 * ncols, 3.4 * nrows + 0.6), squeeze=False,
                             subplot_kw={"projection": proj})
    flat = axes.ravel()
    for ax, k in zip(flat, names):
        note = terms[k].attrs.get("note", "")
        if k == "temperature" and not include_temperature:
            note = (note + ", " if note else "") + "not ranked"
        plot_map(terms[k], ax=ax, cmap="YlGnBu_r", vmin=0, vmax=1, extend="neither", robust=False,
                 land_mask=kwargs.get("land_mask", grid), title=f"{k}" + (f" ({note})" if note else ""),
                 cbar_label="limitation term (1 = none)", **{x: y for x, y in kwargs.items() if x != "land_mask"})
    plot_most_limiting(terms, grid, threshold, ax=flat[len(names)], title="most limiting",
                       include_temperature=include_temperature, **kwargs)
    for ax in flat[n:]:
        ax.set_visible(False)
    fig.suptitle(suptitle or f"Growth limitation of {terms.attrs.get('label', '')} "
                             f"({terms.attrs.get('layer', '')})", fontsize="large")
    fig.tight_layout()
    return fig, axes


def check_limitation(terms, grid=None, plot=True, depth=None, zmax=100.0, biomass=None, tol=0.05):
    """Check the offline nutrient terms against the online PISCES term.

    PISCES writes the minimum of its nutrient terms (``LNnut``, ``LDnut``,
    kept by :func:`limitation_terms` as ``online_nut``). Depending on the
    PISCES version this minimum covers N, P (and Si) only, or iron too, so
    both are compared with it: ``min(nitrogen, phosphate[, silicate])`` and
    the same with ``iron``. Large differences point to other half-saturation
    constants (read your namelist: ``namelist=``) or to nutrients not in the
    model's own units (PISCES keeps NO3 and PO4 in carbon-equivalent units).

    The fields are first reduced with :func:`limitation_layer` (``depth`` or
    the 0–``zmax`` m layer, ``biomass``-weighted). Returns a DataFrame (one
    row per variant: N, r, bias, RMSE, fraction within ``tol``) and, with
    ``plot=True``, maps online / offline / difference of the better variant
    and a scatter plot, as ``(table, fig)``."""
    import pandas as pd
    if "online_nut" not in terms:
        raise ValueError("no online nutrient term (LNnut / LDnut) in the diagnostics: nothing to check")
    macro = [k for k in ("nitrogen", "phosphate", "silicate") if k in terms]
    if not macro:
        raise ValueError("no offline nutrient term (NO3 / PO4 / Si missing)")
    # minimum at each time step and level (as PISCES does), then the layer / time mean
    mins = {"min(" + ", ".join(macro) + ")": terms[macro].to_array("f").min("f", skipna=False)}
    if "iron" in terms:
        mins["min(" + ", ".join(macro + ["iron"]) + ")"] = terms[macro + ["iron"]].to_array("f").min("f", skipna=False)
    keys = {f"v{i}": k for i, k in enumerate(mins)}
    sub = xr.Dataset({**{v: mins[k] for v, k in keys.items()}, "online_nut": terms["online_nut"]})
    lay = limitation_layer(sub, grid, depth=depth, zmax=zmax, biomass=biomass).compute()
    variants = {k: lay[v] for v, k in keys.items()}
    on = lay["online_nut"]
    w = grid.area if grid is not None and "y" in on.dims else (np.cos(np.deg2rad(on.lat)) if "lat" in on.coords
                                                                else xr.ones_like(on))
    rows = {}
    for name, off in variants.items():
        ok = (on.notnull() & off.notnull()).values
        a, b, ww = off.values[ok], on.values[ok], np.broadcast_to(np.asarray(w), on.shape)[ok]
        ww = ww / ww.sum()
        d = a - b
        r = np.corrcoef(a, b)[0, 1] if ok.sum() > 2 else np.nan
        rows[name] = {"N": ok.sum(), "r": r, "bias": float((ww * d).sum()),
                      "rmse": float(np.sqrt((ww * d ** 2).sum())), f"within {tol:g}": float(ww[np.abs(d) <= tol].sum())}
    table = pd.DataFrame(rows).T.astype({"N": int})
    table.index.name = f"offline vs online ({terms.attrs.get('label', '')}, {lay.attrs.get('layer', '')})"
    if not plot:
        return table
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from .plotting import plot_map
    best = table["rmse"].idxmin()
    off = variants[best]
    fig = plt.figure(figsize=(18, 4.2))
    src = terms["online_nut"].attrs.get("source", "L?nut")
    for i, (da, ttl, kw) in enumerate(((on, f"online {src}", dict(cmap="YlGnBu_r", vmin=0, vmax=1)),
                                       (off, f"offline {best}", dict(cmap="YlGnBu_r", vmin=0, vmax=1)),
                                       (off - on, "offline − online", dict(cmap="RdBu_r", vmin=-0.5, vmax=0.5)))):
        ax = fig.add_subplot(1, 4, i + 1, projection=ccrs.Robinson())
        plot_map(da, ax=ax, extend="neither" if i < 2 else "both", robust=False, land_mask=grid, title=ttl,
                 cbar_label="limitation term" if i < 2 else "difference", **kw)
    ax = fig.add_subplot(1, 4, 4)
    ok = (on.notnull() & off.notnull()).values
    ax.hexbin(on.values[ok], off.values[ok], gridsize=40, extent=(0, 1, 0, 1), mincnt=1, cmap="viridis", bins="log")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="online", ylabel="offline", xlim=(0, 1), ylim=(0, 1),
           title=f"r = {table.loc[best, 'r']:.2f}, RMSE = {table.loc[best, 'rmse']:.2f}")
    fig.suptitle(f"Nutrient limitation of {terms.attrs.get('label', '')}: offline terms vs online PISCES diagnostic",
                 fontsize="large")
    fig.tight_layout()
    return table, fig
