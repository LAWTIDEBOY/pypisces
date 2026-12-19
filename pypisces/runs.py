"""Compare two (or more) NEMO-PISCES runs: maps of differences, scores
against the observations side by side, Taylor diagrams and global budgets.

A :class:`Run` gathers the files of one simulation (``pp.model_files``), its
grid, a label and the years to average; ``run.field("no3")`` gives a time mean
(or monthly climatology) under the CMIP6 variable names, so runs and CMIP6
models are handled the same way, and ``run.global_budgets()`` the global
integrals (NPP, export, CaCO3, opal, CO2 flux, oxygen minimum zones, AMOC).

:func:`reference_observations` reads the observations every comparison uses
(WOA23 T, S, nutrients and O2; CbPM NPP; de Boyer Montégut MLD; Takahashi et
al. 2009 CO2 flux) and :func:`compare_runs` puts it together::

    a = pp.Run("/scratch/me/runA", mesh="mesh_mask.nc", label="control", years=(2000, 2009))
    b = pp.Run("/scratch/me/runB", mesh="mesh_mask.nc", label="new remineralisation", years=(2000, 2009))
    res = pp.compare_runs([a, b], pp.reference_observations())
    res["scores"]                    # variable x metric, one column per run, best run per row
    res["budgets"]                   # global budgets, one row per run
"""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["Run", "reference_observations", "compare_runs", "plot_run_differences", "RUN_VARIABLES"]

#: CMIP6 name -> (output, description) of the run fields that :meth:`Run.field` knows
RUN_VARIABLES = {
    "thetao": ("gridT", "potential temperature"), "so": ("gridT", "salinity"),
    "mlotst": ("gridT", "mixed-layer depth"),
    "no3": ("ptrc", "nitrate (NO3)"), "po4": ("ptrc", "phosphate (PO4)"), "si": ("ptrc", "silicate (Si)"),
    "o2": ("ptrc", "oxygen (O2)"), "dfe": ("ptrc", "dissolved iron (Fer)"), "nh4": ("ptrc", "ammonium (NH4)"),
    "dissic": ("ptrc", "DIC"), "talk": ("ptrc", "alkalinity (Alkalini)"),
    "chlos": ("ptrc", "surface chlorophyll"), "intpp": ("diad", "vertically integrated NPP"),
    "fgco2": ("diad", "air-sea CO2 flux, into the ocean"), "spco2": ("diad", "surface pCO2"),
    "epc100": ("ptrc", "POC export at 100 m"),
}
_PTRC = {"no3": "NO3", "po4": "PO4", "si": "Si", "o2": "O2", "dfe": "Fer", "nh4": "NH4", "dissic": "DIC",
         "talk": "Alkalini"}


class Run:
    """One NEMO-PISCES simulation.

    ``run``: folder of the outputs (or ``files``: a dict as returned by
    :func:`pypisces.model_files`); ``mesh``, ``config``, ``freq``: as in
    :func:`pypisces.model_files`; ``label``: name in tables and plots;
    ``years``: (first, last) averaged (None: all); ``namelist``: PISCES
    namelists (sinking speeds of the offline fluxes); ``cache``: time means
    saved in ``data/derived`` (:func:`pypisces.cached_model`)."""

    def __init__(self, run=None, mesh=None, config="", freq="", label=None, years=None, files=None, grid=None,
                 namelist=None, cache=True):
        from .datasets import model_files
        from .grid import ORCAGrid
        self.files = dict(files) if files is not None else model_files(run, config, freq, mesh=mesh)
        self.grid = grid if grid is not None else ORCAGrid.from_meshmask(self.files["mesh"])
        self.label = label or (os.path.basename(str(run).rstrip("/")) if run else "run")
        self.years = tuple(years) if years else None
        self.namelist = namelist
        self.cache = cache
        self._open = {}

    def __repr__(self):
        return f"Run({self.label!r}, years={self.years})"

    # ------------------------------------------------------------ files
    def has(self, kind):
        """True when the files of ``kind`` (``ptrc``, ``diad``, ``gridT``, ``gridV``...) exist."""
        p = self.files.get(kind)
        return bool(p) and bool(glob.glob(p))

    def dataset(self, kind):
        """The opened output files of ``kind`` (lazy, opened once), restricted to ``years``."""
        from .io import open_nemo
        if kind not in self._open:
            if not self.has(kind):
                raise FileNotFoundError(f"{self.label}: no {kind} files ({self.files.get(kind)})")
            ds = open_nemo(self.files[kind], grid=self.grid)
            if self.years and "time" in ds.dims:
                ds = ds.sel(time=slice(str(self.years[0]), str(self.years[1])))
            self._open[kind] = ds
        return self._open[kind]

    def _series(self, var):
        """Monthly series of a run variable (time, ...), in the pypisces units."""
        if var in ("thetao", "so", "mlotst"):
            from .mld import find_model_mld
            from .teos10 import find_model_ts
            T = self.dataset("gridT")
            if var == "mlotst":
                name = find_model_mld(T, verbose=False)
                if not name:
                    raise KeyError(f"{self.label}: no mixed-layer depth in grid_T")
                return T[name].assign_attrs(units="m")
            tn, sn = find_model_ts(T)
            return T[tn if var == "thetao" else sn]
        if var in _PTRC:
            ds = self.dataset("ptrc")
            if _PTRC[var] not in ds:
                raise KeyError(f"{self.label}: no {_PTRC[var]} in ptrc_T")
            return ds[_PTRC[var]]
        if var == "chlos":
            from .satellite import model_surface_chl
            return model_surface_chl(self.dataset("ptrc") if self.has("ptrc") else self.dataset("diad"))
        if var == "intpp":
            from .satellite import model_npp
            return model_npp(self.dataset("diad"), self.grid)
        if var in ("fgco2", "spco2"):
            from .chau2022 import find_model_carbon, to_chau_units
            d = self.dataset("diad")
            name = find_model_carbon(d, var)
            if not name:
                raise KeyError(f"{self.label}: no {var} in diad_T")
            return to_chau_units(d[name], var)
        if var == "epc100":
            from .budgets import flux_at_depth
            f = self.poc_flux()
            return flux_at_depth(f, 100.0) if "depth" in f.dims else f
        raise KeyError(f"unknown run variable {var!r}: {list(RUN_VARIABLES)}")

    def field(self, var, kind="mean"):
        """A run variable under its CMIP6 name (:data:`RUN_VARIABLES`):
        time mean (``kind="mean"``) or monthly climatology (``"month"``),
        computed once (cached in ``data/derived`` for the ptrc / grid_T
        tracers)."""
        from .derived import cached_model
        from .diagnostics import climatology
        key = (var, kind)
        if key in self._open:
            return self._open[key]
        if (var in _PTRC or var in ("thetao", "so")) and self.cache:
            src = self.dataset("ptrc" if var in _PTRC else "gridT")
            name = self._series(var).name
            out = cached_model(src[[name]], kind if kind == "mean" else "climatology", years=self.years,
                               cache=self.cache, verbose=False)[name]
        else:
            s = self._series(var)
            out = (climatology(s) if kind == "month" else s.mean("time")).compute()
        out = out.assign_attrs(run=self.label)
        self._open[key] = out
        return out

    def poc_flux(self):
        """Sinking POC flux (mg C m-2 d-1, :func:`pypisces.model_poc_flux`), monthly."""
        from .pocflux import model_poc_flux
        dsets = [self.dataset(k) for k in ("ptrc", "diad") if self.has(k)]
        return model_poc_flux(*dsets, namelist=self.namelist)

    def global_budgets(self, thresholds=(60, 20)):
        """Global budgets over ``years`` (dict, the column names of
        :func:`pypisces.cmip6_global_table`): NPP, POC export at 100 m,
        air-sea CO2 flux (Pg C yr-1), CaCO3 export (Pg C yr-1), opal export
        (Tmol Si yr-1), volume of O2 below ``thresholds`` (µmol/kg, 10^6 km3)
        and the AMOC at 26.5°N (Sv, offline from grid_V). Missing inputs are
        left out."""
        from .budgets import area_integral, flux_at_depth, volume_below
        from .pocflux import model_mineral_flux
        from .satellite import npp_total
        g, out = self.grid, {}

        def attempt(fn):
            try:
                fn()
            except (KeyError, FileNotFoundError, ValueError) as err:
                print(f"[{self.label}] {err}")

        attempt(lambda: out.__setitem__("NPP (Pg C/yr)", float(npp_total(self.field("intpp"), area=g.area))))

        def export():
            f = self.poc_flux().mean("time").compute()
            out["POC export 100 m (Pg C/yr)"] = float(area_integral(flux_at_depth(f, 100) if "depth" in f.dims else f, g))
        attempt(export)

        def minerals():
            dsets = [self.dataset(k) for k in ("ptrc", "diad") if self.has(k)]
            for mineral, col in (("caco3", "CaCO3 export 100 m (Pg C/yr)"), ("opal", "opal export 100 m (Tmol Si/yr)")):
                try:
                    m = model_mineral_flux(*dsets, mineral=mineral, namelist=self.namelist).mean("time").compute()
                except KeyError:
                    continue
                f100 = flux_at_depth(m, 100) if "depth" in m.dims else m
                out[col] = float(area_integral(f100 * 12.011, g)) if mineral == "caco3" else \
                    float((f100.fillna(0) * g.area).sum()) * 365.25e-15
        attempt(minerals)
        attempt(lambda: out.__setitem__("air-sea CO2 flux (Pg C/yr, into the ocean)",
                                        float((self.field("fgco2").fillna(0) * g.area).sum()) * 12.011e-15))

        def omz():
            from .obs import to_obs_units
            o2 = to_obs_units(self.field("o2"), temp=self.field("thetao"), sal=self.field("so"))
            for thr in thresholds:
                out[f"O2 < {thr:g} µmol/kg (10^6 km3)"] = float(volume_below(o2, thr, g)) * 1e-15
        attempt(omz)

        def amoc():
            from .amoc import amoc_strength, atlantic_mask, moc_offline
            psi = moc_offline(self.dataset("gridV"), g, basin=atlantic_mask(g))
            out["AMOC 26.5°N (Sv)"] = float(amoc_strength(psi.mean("time").expand_dims(time=1), lat=26.5)["max"].mean())
        if self.has("gridV"):
            attempt(amoc)
        return out


def reference_observations(obs_files=None, variables=None):
    """The observations of the run and CMIP6 comparisons, under the CMIP6
    variable names: ``{var: (field, kind, label)}`` with ``kind`` the
    climatology to compare (``"mean"`` or ``"month"``). WOA23 potential
    temperature (from in-situ T), salinity, NO3, PO4, Si, O2 (model units);
    CbPM NPP; de Boyer Montégut MLD; Takahashi et al. (2009) CO2 flux. Files
    that are not downloaded are left out. ``obs_files``: default
    :func:`pypisces.obs_files`."""
    from .datasets import obs_files as _obs_files
    from .obs import open_woa, to_model_units
    from .teos10 import potential_temperature
    of = obs_files if obs_files is not None else _obs_files()

    def have(p):
        return bool(p) and (os.path.isfile(p) or (os.path.isdir(p) and len(os.listdir(p)) > 0))

    out = {}
    if have(of.get("woa_t")) and have(of.get("woa_s")):
        t_an, s_an = open_woa(of["woa_t"], "t"), open_woa(of["woa_s"], "s")
        out["thetao"] = (potential_temperature(t_an, s_an), "mean", "WOA23")
        out["so"] = (s_an.assign_attrs(units=""), "mean", "WOA23")
        for v, w in (("no3", "n"), ("po4", "p"), ("si", "i"), ("o2", "o")):
            if have(of.get(f"woa_{w}")):
                out[v] = (to_model_units(open_woa(of[f"woa_{w}"], w), temp=t_an, sal=s_an), "mean", "WOA23")
    if have(of.get("npp_cbpm")):
        from .satellite import open_npp_satellite
        out["intpp"] = (open_npp_satellite("cbpm", of["npp_cbpm"]), "month", "CbPM")
    if have(of.get("mld_deboyer")):
        from .mld import open_mld_deboyer
        out["mlotst"] = (open_mld_deboyer(of["mld_deboyer"]).mld, "month", "de Boyer Montégut")
    if have(of.get("takahashi2009")):
        from .chau2022 import open_takahashi2009
        out["fgco2"] = (open_takahashi2009(of["takahashi2009"]).fgco2, "mean", "Takahashi et al. (2009)")
    if variables is not None:
        out = {k: v for k, v in out.items() if k in variables}
    return out


def _stats(model, obs):
    from .taylor import taylor_stats
    st = taylor_stats(model, obs, weights="area" if "depth" not in obs.dims else "volume")
    return {k: float(st[k]) for k in ("bias", "rmse", "corr", "std_n", "crmse_n")}


def plot_run_differences(runs, var, depths=(0, 200, 1000), cmap="viridis", diff_cmap="RdBu_r", **kwargs):
    """Maps of ``var`` (time mean) for the first two runs and their
    difference (second − first), at each of ``depths`` for 3-D fields
    (:func:`pypisces.map_comparison` with the first run as reference).
    Returns a list of ``(fig, axes, stats)``."""
    from .assessment import map_comparison
    a, b = runs[:2]
    fa, fb = a.field(var), b.field(var)
    out = []
    units = fa.attrs.get("units", "")
    for z in (depths if "depth" in fa.dims else [None]):
        name = f"{RUN_VARIABLES.get(var, (None, var))[1]}" + (f", {z:g} m" if z is not None else "")
        out.append(map_comparison(fb, fa, a.grid, depth=z, name=name, units=units, cmap=cmap, diff_cmap=diff_cmap,
                                  model_label=b.label, obs_label=a.label, **kwargs))
    return out


def compare_runs(runs, observations=None, variables=None, maps=True, depths=(0, 200, 1000), budgets=True,
                 taylor=True, show=True):
    """Compare runs (the first is the reference).

    For each variable (CMIP6 names, default: those of ``observations``):
    maps of the first two runs and of their difference (``maps``); with
    ``observations`` (:func:`reference_observations`), each run on the
    observation grid and its statistics (bias, RMSE, correlation,
    normalised std and centred RMSE), one column per run, the best run per
    row, and normalised Taylor diagrams of all the runs; global budgets side
    by side (``budgets``). Figures are shown as they are made (``show``).

    Returns a dict: ``scores`` (DataFrame (variable, metric) × run, plus
    ``best``), ``budgets`` (DataFrame run × quantity), ``fields`` (each run
    on each observation grid)."""
    import matplotlib.pyplot as plt
    observations = observations or {}
    variables = list(variables or observations or ["thetao", "so", "no3", "o2"])
    res = {"scores": None, "budgets": None, "fields": {}}
    rows = []
    for var in variables:
        if maps and len(runs) >= 2:
            try:
                plot_run_differences(runs, var, depths=depths)
                if show:
                    plt.show()
            except (KeyError, FileNotFoundError, ValueError) as err:
                print(f"{var}: {err}")
        if var not in observations:
            continue
        obs, kind, lab = observations[var]
        from .assessment import on_obs_grid
        for r in runs:
            try:
                on = on_obs_grid(r.field(var, kind), r.grid, obs).compute()
            except (KeyError, FileNotFoundError, ValueError) as err:
                print(f"{r.label} {var}: {err}")
                continue
            res["fields"].setdefault(r.label, {})[var] = on
            om = obs.mean("month") if "month" in obs.dims else obs
            mm = on.mean("month") if "month" in on.dims else on
            for k, v in _stats(mm, om).items():
                rows.append({"variable": var, "observations": lab, "metric": k, "run": r.label, "value": v})
    if rows:
        df = pd.DataFrame(rows).pivot_table(index=["variable", "observations", "metric"], columns="run",
                                            values="value", sort=False)
        df = df[[r.label for r in runs if r.label in df.columns]]

        def best(row):
            m = row.name[2]
            v = row.astype(float)
            if v.isnull().all():
                return ""
            if np.nanmax(v) - np.nanmin(v) <= 1e-6 * max(1.0, np.nanmax(np.abs(v))):
                return "tie"
            if m in ("bias",):
                return v.abs().idxmin()
            if m in ("corr",):
                return v.idxmax()
            if m in ("std_n",):
                return (v - 1).abs().idxmin()
            return v.idxmin()
        df["best"] = df.apply(best, axis=1)
        res["scores"] = df
        if taylor and res["fields"]:
            from .taylor import taylor_diagram
            for group, w in (([v for v in variables if v in ("thetao", "so", "no3", "po4", "si", "o2", "dfe")], "volume"),
                             ([v for v in variables if v in ("intpp", "mlotst", "fgco2", "spco2", "chlos")], "area")):
                group = [v for v in group if v in observations]
                mods = {r: {v: (f[v].mean("month") if "month" in f[v].dims else f[v]) for v in group if v in f}
                        for r, f in res["fields"].items()}
                mods = {r: d for r, d in mods.items() if d}
                if mods and group:
                    taylor_diagram(mods, {v: (observations[v][0].mean("month") if "month" in observations[v][0].dims
                                              else observations[v][0]) for v in group}, weights=w,
                                   title=("3-D fields" if w == "volume" else "surface fields") + ": runs vs observations")
                    if show:
                        plt.show()
    if budgets:
        tab = pd.DataFrame({r.label: r.global_budgets() for r in runs}).T
        res["budgets"] = tab
        if len(tab.columns):
            from .cmip6 import plot_cmip6_global
            plot_cmip6_global(tab, title="Global budgets of the runs")
            if show:
                plt.show()
    return res
