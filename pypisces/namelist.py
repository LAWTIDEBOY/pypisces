"""Read NEMO / PISCES Fortran namelists and turn them into pypisces settings.

``read_namelist(ref, cfg)`` parses one or several namelist files (later files
override earlier ones, as NEMO reads ``_cfg`` over ``_ref``) without any extra
package. ``pisces_settings(nml)`` extracts what the diagnostics need:

* ``limitation``: half-saturation constants and size parameters of each
  phytoplankton group (``namp4zlim``, ``namp5zlim``), in mmol/m3, ready for
  :func:`pypisces.limitation_terms` (``constants=``);
* ``sinking``: POC / GOC sinking speeds (``namp4zsink``), ready for
  :func:`pypisces.model_poc_flux` (``**settings["sinking"]``);
* ``eos``: temperature and salinity kinds of the run (``nameos``), ready for
  :func:`pypisces.to_teos10` (``**settings["eos"]``).

Both functions also accept the namelist paths directly, e.g.
``pp.limitation_terms("diatoms", diad, ptrc, namelist=("namelist_pisces_ref",
"namelist_pisces_cfg"))``.
"""
import os
import re

__all__ = ["read_namelist", "pisces_settings"]

_GROUP = re.compile(r"&(\w+)(.*?)(?:^\s*/\s*$|&end\b)", re.S | re.M | re.I)


def _strip_comments(text):
    out = []
    for line in text.splitlines():
        q, buf = None, []
        for ch in line:
            if q:
                buf.append(ch)
                if ch == q:
                    q = None
            elif ch in "'\"":
                q = ch
                buf.append(ch)
            elif ch == "!":
                break
            else:
                buf.append(ch)
        out.append("".join(buf))
    return "\n".join(out)


def _value(tok):
    t = tok.strip()
    if not t:
        return None
    if t[0] in "'\"" and t[-1] == t[0]:
        return t[1:-1]
    low = t.lower()
    if low in (".true.", ".t.", "t", "true"):
        return True
    if low in (".false.", ".f.", "f", "false"):
        return False
    m = re.fullmatch(r"(\d+)\*(.+)", t)                    # repeat count: 3*0.5
    if m:
        return [_value(m.group(2))] * int(m.group(1))
    num = low.replace("d", "e")
    try:
        return int(num) if re.fullmatch(r"[+-]?\d+", num) else float(num)
    except ValueError:
        return t


def _split_values(text):
    vals, q, buf = [], None, []
    for ch in text:
        if q:
            buf.append(ch)
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
            buf.append(ch)
        elif ch in ",\n":
            vals.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    vals.append("".join(buf))
    out = []
    for v in vals:
        for part in (v.split() if v.strip() and v.strip()[0] not in "'\"" else [v]):
            x = _value(part)
            if x is not None:
                out.extend(x if isinstance(x, list) else [x])
    return out


def _parse(text):
    groups = {}
    for name, body in _GROUP.findall(_strip_comments(text)):
        entries = {}
        parts = re.split(r"(?:^|[\s,])([A-Za-z_]\w*(?:\([^)]*\))?(?:%\w+)?)\s*=", body)
        for key, val in zip(parts[1::2], parts[2::2]):
            vals = _split_values(val)
            entries[key.lower()] = vals[0] if len(vals) == 1 else vals
        groups.setdefault(name.lower(), {}).update(entries)
    return groups


def read_namelist(*paths):
    """Parse Fortran namelist files into ``{group: {name: value}}`` (lower
    case). Several files are merged in order, later ones overriding earlier
    ones (``read_namelist("namelist_pisces_ref", "namelist_pisces_cfg")``).
    A string holding namelist text instead of a path is parsed too. Values
    are int, float, bool, str or lists (``1.d-6``, ``.true.``, ``3*0.5`` are
    understood)."""
    out = {}
    for p in paths:
        if p is None:
            continue
        if isinstance(p, dict):
            groups = p
        else:
            text = open(os.path.expanduser(str(p))).read() if os.path.exists(os.path.expanduser(str(p))) \
                else (str(p) if "&" in str(p) else None)
            if text is None:
                raise FileNotFoundError(p)
            groups = _parse(text)
        for g, entries in groups.items():
            out.setdefault(g, {}).update(entries)
    return out


def _as_nml(nml):
    if isinstance(nml, dict):
        return nml
    if isinstance(nml, (str, os.PathLike)):
        return read_namelist(nml)
    return read_namelist(*nml)


def _find(nml, name):
    for g in nml.values():
        if name in g:
            return g[name]
    return None


# namelist name -> (group, key), values in mol/L (x 1e6 -> mmol/m3) unless noted
_LIM_KEYS = {
    "nano": {"no3": "concnno3", "nh4": "concnnh4", "po4": ("concnpo4", "concnnh4"), "fer": "concnfer",
             "xsize": "xsizephy", "xsizer": "xsizern"},
    "diatoms": {"no3": "concdno3", "nh4": "concdnh4", "po4": ("concdpo4", "concdnh4"), "fer": "concdfer",
                "si": "xksi1", "xsize": "xsizedia", "xsizer": "xsizerd"},
    "pico": {"no3": "concpno3", "nh4": "concpnh4", "po4": ("concppo4", "concpnh4"), "fer": "concpfer",
             "xsize": "xsizepic", "xsizer": "xsizerp"},
}
_NO_SCALE = {"xsizer"}


def pisces_settings(nml, verbose=True):
    """pypisces settings from NEMO/PISCES namelists (a parsed dict from
    :func:`read_namelist`, a path, or a list of paths merged in order).

    Returns ``{"limitation": {group: constants}, "sinking": {...},
    "eos": {...}, "found": [...]}``; entries absent from the namelists are
    left out (the pypisces defaults then apply). Concentrations are
    converted from mol/L to mmol/m3."""
    nml = _as_nml(nml)
    found = []
    lim = {}
    for grp, keys in _LIM_KEYS.items():
        c = {}
        for k, names in keys.items():
            for name in (names if isinstance(names, tuple) else (names,)):
                v = _find(nml, name)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    c[k] = float(v) if k in _NO_SCALE else float(v) * 1e6
                    found.append(name)
                    break
        if c:
            lim[grp] = c
    sink = {}
    for k, name in (("ws_poc", "wsbio"), ("ws_goc", "wsbio2"), ("ws_goc_max", "wsbio2max"),
                    ("ws_goc_scale", "wsbio2scale")):
        v = _find(nml, name)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            sink[k] = float(v)
            found.append(name)
    eos = {}
    teos, eos80, nn = _find(nml, "ln_teos10"), _find(nml, "ln_eos80"), _find(nml, "nn_eos")
    if teos is True or nn == -1:
        eos = {"temp_kind": "conservative", "sal_kind": "absolute"}
    elif eos80 is True or nn == 0:
        eos = {"temp_kind": "potential", "sal_kind": "practical"}
    if eos:
        found.append("ln_teos10/ln_eos80" if nn is None else "nn_eos")
    found = list(dict.fromkeys(found))
    out = {"limitation": lim, "sinking": sink, "eos": eos, "found": found}
    if verbose:
        print("[namelist] " + (", ".join(found) if found else "no PISCES/EOS parameter found"))
    return out
