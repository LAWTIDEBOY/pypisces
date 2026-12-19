"""
Synthetic ORCA2-like files for testing and demonstration.

The fake grid mimics the features that matter for post-processing: 2-D
curvilinear lon/lat (distorted in the north), longitudes starting at ~78E
and wrapping through the dateline, two periodic halo columns, z-levels with
increasing thickness, a land/sea mask with continents and bathymetry.
Fields are analytic, so results can be checked.

The package is split by kind of file: ``analytic`` (analytic fields), ``grids`` (mesh masks),
``model`` (NEMO / PISCES output files), ``observations`` (observation-like files),
``repository`` (pypisces data repository files), ``cmip6_like`` (fake CMIP6 archive) and
``tutorial`` (every input of the tutorial and assessment notebooks). Every function is also
reachable directly from :mod:`pypisces.synthetic`.
"""
import types as _types

from . import _base
from . import analytic
from . import grids
from . import model
from . import observations
from . import repository
from . import cmip6_like
from . import tutorial

# every name of the parts, private ones included, stays reachable as before the split
for _m in (_base, analytic, grids, model, observations, repository, cmip6_like, tutorial,):
    globals().update({_k: _v for _k, _v in vars(_m).items()
                      if not _k.startswith("__") and not isinstance(_v, _types.ModuleType) and _k != "annotations"})
del _m
