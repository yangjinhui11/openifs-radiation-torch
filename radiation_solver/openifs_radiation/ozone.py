"""Ozone unit conversion for the shortwave scheme.

In the Fortran reference (``radlsw.F90``) ``POZON`` is the ozone mass mixing
ratio multiplied by the layer pressure thickness (kg kg\ :sup:`-1` Pa), and it
is converted to the ozone amount of each layer before the shortwave call::

    ZOZ(JL,JK) = POZON(JL,JK) * 46.6968_JPRB / RG

One kilogram of ozone per square metre corresponds to 46.6968 cm of column at
STP, so ``ZOZ`` is a layer ozone amount in cm-atm.  ``sw_solver`` takes this
quantity as its ``poz`` argument.  Passing a mass mixing ratio instead makes
the ozone absorption of the shortwave scheme vanishingly small.
"""
from __future__ import annotations

import torch

RG = 9.80665        # gravitational acceleration (m s^-2), RG in the Fortran source
RCMO3 = 46.6968     # cm of ozone column at STP per kg m^-2 (46.6968_JPRB in radlsw.F90)


def o3_layer_amount_cm_atm(o3_mmr: torch.Tensor, p_half: torch.Tensor) -> torch.Tensor:
    """Convert an ozone mass mixing ratio to the layer amount expected by ``sw_solver``.

    Parameters
    ----------
    o3_mmr : (nlon, klev) ozone mass mixing ratio (kg kg\ :sup:`-1`), level 0 at the TOA.
    p_half : (nlon, klev+1) half-level pressures in Pa, index 0 at the TOA.

    Returns
    -------
    (nlon, klev) ozone amount of each layer in cm-atm, to be passed as ``poz``.
    """
    dp = p_half[:, 1:] - p_half[:, :-1]
    return o3_mmr * dp / RG * RCMO3


__all__ = ["o3_layer_amount_cm_atm", "RG", "RCMO3"]
