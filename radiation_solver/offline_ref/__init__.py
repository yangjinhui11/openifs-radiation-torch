"""offline_ref package -- Fortran reference for the OpenIFS radiation port.

Exports :class:`RadRef`, the ctypes wrapper around ``librad_ref.so``.
"""
from .rad_ref import RadRef, EXPECTED_VERSION

__all__ = ["RadRef", "EXPECTED_VERSION"]
