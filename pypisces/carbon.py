"""
Surface-ocean CO2: conversions and air-sea fluxes, to compare PISCES with
SOCAT (fCO2) and flux products.

* SOCAT reports the *fugacity* fCO2 of seawater; PISCES (and CMIP ``spco2``)
  the partial pressure pCO2. They differ by ~0.3 % (fCO2 < pCO2):
  :func:`fco2_from_pco2` / :func:`pco2_from_fco2` (Weiss 1974 virial
  coefficients, the conversion used by SOCAT).
* Air-sea flux (bulk formula, positive = outgassing to the atmosphere)::

      F = k660 (Sc/660)^-1/2  K0  (fCO2_sw - fCO2_air)

  with the Wanninkhof (2014) quadratic gas-transfer velocity
  k660 = 0.251 U10^2 (cm/h), the CO2 Schmidt number of Wanninkhof (2014)
  and the CO2 solubility K0 of Weiss (1974). Returns mol m-2 s-1 (as
  PISCES ``Cflx`` / CMIP ``fgco2`` after a sign change: those are positive
  *into* the ocean, see :func:`co2_flux` ``sign``).
"""
from __future__ import annotations

import numpy as np
import xarray as xr

R_GAS = 8.31446      # J mol-1 K-1
P_ATM = 101325.0     # Pa
SECONDS_PER_YEAR = 365.25 * 86400


def schmidt_co2(t):
    """Schmidt number of CO2 in seawater (S=35), Wanninkhof (2014); t in °C."""
    return 2116.8 - 136.25 * t + 4.7353 * t ** 2 - 0.092307 * t ** 3 + 0.0007555 * t ** 4


def k0_weiss(t, s):
    """CO2 solubility K0 (mol kg-1 atm-1), Weiss (1974); t in °C, s practical salinity."""
    tk = np.asarray(t) + 273.15 if not isinstance(t, xr.DataArray) else t + 273.15
    t100 = tk / 100.0
    lnk0 = (-60.2409 + 93.4517 / t100 + 23.3585 * np.log(t100)
            + s * (0.023517 - 0.023656 * t100 + 0.0047036 * t100 ** 2))
    return np.exp(lnk0)


def _virial(t):
    """exp((B + 2 delta) P / (R T)) factor (Weiss 1974), t in °C, P = 1 atm."""
    tk = t + 273.15
    B = (-1636.75 + 12.0408 * tk - 3.27957e-2 * tk ** 2 + 3.16528e-5 * tk ** 3) * 1e-6   # m3/mol
    delta = (57.7 - 0.118 * tk) * 1e-6                                                 # m3/mol
    return np.exp((B + 2 * delta) * P_ATM / (R_GAS * tk))


def fco2_from_pco2(pco2, t):
    """Fugacity from partial pressure (same units), t = SST in °C."""
    return pco2 * _virial(t)


def pco2_from_fco2(fco2, t):
    """Partial pressure from fugacity (same units), t = SST in °C."""
    return fco2 / _virial(t)


def gas_transfer_velocity(wind, t, a=0.251, second_moment=None):
    """CO2 gas-transfer velocity (m/s), Wanninkhof (2014):
    k = a <U10^2> (Sc/660)^-0.5 cm/h. ``wind`` = U10 (m/s); if monthly
    mean winds are used, pass ``second_moment`` = <U10^2> (m2 s-2) for an
    unbiased estimate."""
    u2 = wind ** 2 if second_moment is None else second_moment
    k_cm_h = a * u2 * (schmidt_co2(t) / 660.0) ** -0.5
    return k_cm_h / 100.0 / 3600.0


def co2_flux(fco2_sea, fco2_air, sst, sss, wind, a=0.251, rho=1025.0, sign="outgassing", second_moment=None):
    """Air-sea CO2 flux (mol m-2 s-1) from the bulk formula.

    Parameters
    ----------
    fco2_sea, fco2_air : µatm (e.g. SOCAT gridded fCO2 and the atmospheric
        fCO2 from xCO2 and sea-level pressure).
    sst (°C), sss (PSS), wind = U10 (m/s).
    sign : "outgassing" (positive from ocean to atmosphere, the bulk-formula
        convention) or "uptake" (positive into the ocean, like PISCES
        ``Cflx`` and CMIP ``fgco2``).

    Multiply by 12.011 * SECONDS_PER_YEAR to get gC m-2 yr-1.
    """
    k = gas_transfer_velocity(wind, sst, a, second_moment)
    flux = k * k0_weiss(sst, sss) * rho * (fco2_sea - fco2_air) * 1e-6
    if sign == "uptake":
        flux = -flux
    if isinstance(flux, xr.DataArray):
        flux = flux.assign_attrs(units="mol m-2 s-1", long_name=f"air-sea CO2 flux (positive = {sign})")
    return flux


def xco2_to_fco2_air(xco2, slp=P_ATM, sst=None, sss=35.0):
    """Atmospheric fCO2 (µatm) from the dry-air mole fraction xCO2 (ppm),
    sea-level pressure (Pa) and water-vapour pressure at the sea surface
    (Weiss & Price 1980), with the virial correction when ``sst`` is given."""
    p_atm = slp / P_ATM
    if sst is None:
        return xco2 * p_atm
    tk = sst + 273.15
    ph2o = np.exp(24.4543 - 67.4509 * (100 / tk) - 4.8489 * np.log(tk / 100) - 0.000544 * sss)   # atm
    pco2 = xco2 * (p_atm - ph2o)
    return fco2_from_pco2(pco2, sst)
