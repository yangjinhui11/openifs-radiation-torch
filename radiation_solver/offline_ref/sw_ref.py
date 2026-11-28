"""Python ctypes wrapper around libsw_ref.so (classic IFS shortwave kernels).

Mirrors rad_ref.py: loads libsw_ref.so, calls suswn once at construction to
initialise the SW lookup tables (APAD/BPAD/RRAY/RSUN/REXPO3/...), then exposes
per-kernel BIND(C) entry points.
"""
from __future__ import annotations
import ctypes
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_LIB = _HERE / "libsw_ref.so"
_LWLIB = _HERE / "librad_ref.so"


class SwRef:
    def __init__(self):
        # libsw_ref.so links librad_ref.so — make the loader find it.
        import os
        if not _LIB.exists():
            raise FileNotFoundError(f"{_LIB} not built (run build_ref.sh)")
        # The shared loader needs the directory on the search path.
        try:
            ctypes.CDLL(str(_LWLIB))
        except OSError:
            pass
        self._lib = ctypes.CDLL(str(_LIB))
        self._init_done = False

    def init(self) -> int:
        if self._init_done:
            return 0
        # rad_ref_sw_init is a BIND(C) subroutine (void return); set the
        # ctypes restype to None so we don't read a garbage int return value.
        self._lib.rad_ref_sw_init.restype = None
        self._lib.rad_ref_sw_init()
        self._init_done = True
        return 0

    def swtt(self, knu: int, ka: int, pu: np.ndarray) -> np.ndarray:
        """Gas transmission function for spectral interval ``knu`` (1-6),
        absorber ``ka`` (1-4). ``pu`` is (klon,) absorber amounts. Returns
        (klon,) transmission."""
        klon = int(pu.shape[0])
        pu_c = np.ascontiguousarray(pu, dtype=np.float64)
        ptr = np.zeros(klon, dtype=np.float64)
        self._lib.rad_ref_swtt(
            ctypes.c_int(klon), ctypes.c_int(int(knu)), ctypes.c_int(int(ka)),
            pu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return ptr

    def swtt1(self, knu: int, kkind: list, pu: np.ndarray) -> np.ndarray:
        """Multi-absorber gas transmission. ``kkind`` is a list of 1-based
        absorber indices; ``pu`` is (klon, kabs). Returns (klon, kabs)."""
        kabs = len(kkind)
        klon = int(pu.shape[0])
        pu_c = np.asfortranarray(pu, dtype=np.float64)
        ptr = np.zeros((klon, kabs), dtype=np.float64, order="F")
        kkind_c = np.ascontiguousarray(kkind, dtype=np.int32)
        self._lib.rad_ref_swtt1(
            ctypes.c_int(klon), ctypes.c_int(kabs), ctypes.c_int(int(knu)),
            kkind_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            pu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return ptr

    def swu(self, psct, pcardi, ppmb, ppsol, prmu0, ptave, pwv):
        """Absorber amounts + geometry (swu.F90). PPMB is half-level hPa,
        bottom-up (klon, klev+1). Returns dict with pud (5, klev+1), pdsig,
        prmu, psec (all bottom-up to match Fortran)."""
        klon, kp1 = ppmb.shape
        klev = kp1 - 1
        P = ctypes.POINTER(ctypes.c_double)
        out = {
            "paki": np.zeros((klon, 2, 6), dtype=np.float64, order="F"),
            "pdsig": np.zeros((klon, klev), dtype=np.float64, order="F"),
            "prmu": np.zeros(klon, dtype=np.float64),
            "psec": np.zeros(klon, dtype=np.float64),
            "pud": np.zeros((klon, 5, klev + 1), dtype=np.float64, order="F"),
        }
        self._lib.rad_ref_swu(
            ctypes.c_int(klon), ctypes.c_int(klev),
            ctypes.c_double(float(psct)), ctypes.c_double(float(pcardi)),
            np.asfortranarray(ppmb, dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(ppsol, dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(prmu0, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(ptave, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pwv, dtype=np.float64).ctypes.data_as(P),
            out["paki"].ctypes.data_as(P), out["pdsig"].ctypes.data_as(P),
            out["prmu"].ctypes.data_as(P), out["psec"].ctypes.data_as(P),
            out["pud"].ctypes.data_as(P),
        )
        return out

    def swde(self, gg, pref, prmuz, pto1, pw):
        """Delta-Eddington layer reflectivity/transmissivity.

        Returns (pre1, ptr1, pre2, ptr2): pre1/ptr1 assume no reflection from
        the underlying layer, pre2/ptr2 include it.
        """
        klon = int(gg.shape[0])
        out = {k: np.zeros(klon, dtype=np.float64) for k in
               ("pre1", "ptr1", "pre2", "ptr2")}
        self._lib.rad_ref_swde(
            ctypes.c_int(klon),
            np.ascontiguousarray(gg, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            np.ascontiguousarray(pref, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            np.ascontiguousarray(prmuz, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            np.ascontiguousarray(pto1, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            np.ascontiguousarray(pw, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out["pre1"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out["ptr1"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out["pre2"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out["ptr2"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    def swuvo3(self, knu: int, pu: np.ndarray) -> np.ndarray:
        """O3 transmission (swuvo3.F90).

        Args:
            knu: spectral interval (1..6).
            pu:  (klon,) or (klon, kabs) O3 column amounts.

        Returns:
            ptr: same shape as ``pu``.
        """
        P = ctypes.POINTER(ctypes.c_double)
        if pu.ndim == 1:
            klon = int(pu.shape[0])
            kabs = 1
            pu_c = np.asfortranarray(pu.reshape(klon, 1), dtype=np.float64)
            ptr = np.zeros((klon, 1), dtype=np.float64, order="F")
            self._lib.rad_ref_swuvo3(
                ctypes.c_int(klon), ctypes.c_int(kabs), ctypes.c_int(int(knu)),
                pu_c.ctypes.data_as(P), ptr.ctypes.data_as(P),
            )
            return ptr[:, 0]
        klon, kabs = pu.shape
        pu_c = np.asfortranarray(pu, dtype=np.float64)
        ptr = np.zeros((klon, kabs), dtype=np.float64, order="F")
        self._lib.rad_ref_swuvo3(
            ctypes.c_int(klon), ctypes.c_int(kabs), ctypes.c_int(int(knu)),
            pu_c.ctypes.data_as(P), ptr.ctypes.data_as(P),
        )
        return ptr

    def swclr(self, knu, kaer, paer, palbp, pdsig, prayl, psec):
        """Clear-sky reflectivity/transmissivity adding (swclr.F90).

        All inputs/outputs are in Fortran's BOTTOM-UP convention (JK=1=surface),
        matching the Fortran SWCLR contract. Callers must flip top-down torch
        arrays before passing and flip outputs back for comparison.

        Args:
            knu:  spectral interval (1..6).
            kaer: aerosol mode (1 = use Tegen aerosol optical props).
            paer:  (klon, 6, klev) Tegen aerosol optical thickness, bottom-up.
            palbp: (klon, 6) surface SW albedo (full NSW array; swclr uses knu).
            pdsig: (klon, klev) sigma-layer thickness, bottom-up.
            prayl: (klon,) Rayleigh scattering coefficient.
            psec:  (klon,) secant = 1/mu0.

        Returns:
            dict of bottom-up output arrays (pcgaz, ppizaz, ptauz, pray1,
            pray2, prefz, ptra1, ptra2, prj, prk, prmu0, ptrclr).
        """
        klon, _, klev = paer.shape
        P = ctypes.POINTER(ctypes.c_double)
        out = {
            "pcgaz":  np.zeros((klon, klev),     dtype=np.float64, order="F"),
            "ppizaz": np.zeros((klon, klev),     dtype=np.float64, order="F"),
            "ptauz":  np.zeros((klon, klev),     dtype=np.float64, order="F"),
            "pray1":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "pray2":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "prefz":  np.zeros((klon, 2, klev+1),dtype=np.float64, order="F"),
            "ptra1":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "ptra2":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "prj":    np.zeros((klon, 6, klev+1),dtype=np.float64, order="F"),
            "prk":    np.zeros((klon, 6, klev+1),dtype=np.float64, order="F"),
            "prmu0":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "ptrclr": np.zeros((klon,),          dtype=np.float64),
        }
        self._lib.rad_ref_swclr(
            ctypes.c_int(klon), ctypes.c_int(klev), ctypes.c_int(int(knu)),
            ctypes.c_int(int(kaer)),
            np.asfortranarray(paer,  dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(palbp, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pdsig, dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(prayl, dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(psec,  dtype=np.float64).ctypes.data_as(P),
            out["pcgaz"].ctypes.data_as(P),  out["ppizaz"].ctypes.data_as(P),
            out["ptauz"].ctypes.data_as(P),
            out["pray1"].ctypes.data_as(P),  out["pray2"].ctypes.data_as(P),
            out["prefz"].ctypes.data_as(P),
            out["ptra1"].ctypes.data_as(P),  out["ptra2"].ctypes.data_as(P),
            out["prj"].ctypes.data_as(P),    out["prk"].ctypes.data_as(P),
            out["prmu0"].ctypes.data_as(P),  out["ptrclr"].ctypes.data_as(P),
        )
        return out

    def swr(self, knu, palbp, pcg, pcld, pomega, psec, ptau, pcgaz, ppizaz, ptauz):
        """Cloudy-sky reflectivity/transmissivity adding (swr.F90).

        Inputs are in Fortran's bottom-up convention (PCG/POMEGA/PTAU indexed
        IKL=KLEV+1-JK; PCLD bottom-up; PCGAZ/PPIZAZ/PTAUAZ bottom-up from swclr).
        PREFZ index 1 = surface (Fortran layout).

        Args:
            knu:   spectral interval (1..6).
            palbp: (klon, 6) surface SW albedo.
            pcg:   (klon, 6, klev) cloud asymmetry factor.
            pcld:  (klon, klev) effective cloud fraction, bottom-up.
            pomega:(klon, 6, klev) cloud SSA.
            psec:  (klon,) secant.
            ptau:  (klon, 6, klev) cloud optical thickness.
            pcgaz/ppizaz/ptauz: (klon, klev) clear-sky layer props (from swclr).

        Returns dict: pray1, pray2, prefz, prj, prk, prmue, ptra1, ptra2, ptrcld.
        """
        klon, _, klev = pcg.shape
        P = ctypes.POINTER(ctypes.c_double)
        out = {
            "pray1":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "pray2":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "prefz":  np.zeros((klon, 2, klev+1),dtype=np.float64, order="F"),
            "prj":    np.zeros((klon, 6, klev+1),dtype=np.float64, order="F"),
            "prk":    np.zeros((klon, 6, klev+1),dtype=np.float64, order="F"),
            "prmue":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "ptra1":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "ptra2":  np.zeros((klon, klev+1),   dtype=np.float64, order="F"),
            "ptrcld": np.zeros((klon,),          dtype=np.float64),
        }
        self._lib.rad_ref_swr(
            ctypes.c_int(klon), ctypes.c_int(klev), ctypes.c_int(int(knu)),
            np.asfortranarray(palbp,  dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pcg,    dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pcld,   dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pomega, dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(psec, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(ptau,   dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pcgaz,  dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(ppizaz, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(ptauz,  dtype=np.float64).ctypes.data_as(P),
            out["pray1"].ctypes.data_as(P), out["pray2"].ctypes.data_as(P),
            out["prefz"].ctypes.data_as(P),
            out["prj"].ctypes.data_as(P),   out["prk"].ctypes.data_as(P),
            out["prmue"].ctypes.data_as(P),
            out["ptra1"].ctypes.data_as(P), out["ptra2"].ctypes.data_as(P),
            out["ptrcld"].ctypes.data_as(P),
        )
        return out

    def sw1s(self, knu, kaer, paer, palbd, palbp, pcg, pcld, pclear,
             pdsig, pomega, poz, prmu, psec, ptau, pud):
        """SW1S solver for one band (sw1s.F90). All arrays in Fortran's
        bottom-up convention (POZ/PUD/PDSIG/PCLD bottom-up, PAER top-down).
        PUD index KLEV+1 = TOA boundary = 0.

        Returns dict: pfd, pfu, pcd, pcu (klon,klev+1); psudu1 (klon,).
        """
        klon, _, klev = paer.shape
        P = ctypes.POINTER(ctypes.c_double)
        out = {
            "pfd": np.zeros((klon, klev+1), dtype=np.float64, order="F"),
            "pfu": np.zeros((klon, klev+1), dtype=np.float64, order="F"),
            "pcd": np.zeros((klon, klev+1), dtype=np.float64, order="F"),
            "pcu": np.zeros((klon, klev+1), dtype=np.float64, order="F"),
            "psudu1": np.zeros((klon,), dtype=np.float64),
        }
        self._lib.rad_ref_sw1s(
            ctypes.c_int(klon), ctypes.c_int(klev), ctypes.c_int(int(knu)),
            ctypes.c_int(int(kaer)),
            np.asfortranarray(paer,  dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(palbd, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(palbp, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pcg,   dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pcld,  dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(pclear, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pdsig, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pomega,dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(poz,   dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(prmu, dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(psec, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(ptau,  dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pud,   dtype=np.float64).ctypes.data_as(P),
            out["pfd"].ctypes.data_as(P), out["pfu"].ctypes.data_as(P),
            out["pcd"].ctypes.data_as(P), out["pcu"].ctypes.data_as(P),
            out["psudu1"].ctypes.data_as(P),
        )
        return out

    def swni(self, knu, kaer, paer, paki, palbd, palbp, pcg, pcld, pclear,
             pdsig, pomega, poz, prmu, psec, ptau, pud, pwv, pqs):
        """SWNI solver for one near-IR band (swni.F90). All arrays bottom-up
        (POZ/PUD/PDSIG/PCLD/PWV/PQS), PAER top-down, PUD index KLEV+1=TOA=0.

        Returns dict: pfdown, pfup, pcdown, pcup (klon,klev+1); psudu2 (klon,).
        """
        klon, _, klev = paer.shape
        P = ctypes.POINTER(ctypes.c_double)
        out = {
            "pfdown": np.zeros((klon, klev+1), dtype=np.float64, order="F"),
            "pfup":   np.zeros((klon, klev+1), dtype=np.float64, order="F"),
            "pcdown": np.zeros((klon, klev+1), dtype=np.float64, order="F"),
            "pcup":   np.zeros((klon, klev+1), dtype=np.float64, order="F"),
            "psudu2": np.zeros((klon,), dtype=np.float64),
        }
        self._lib.rad_ref_swni(
            ctypes.c_int(klon), ctypes.c_int(klev), ctypes.c_int(int(knu)),
            ctypes.c_int(int(kaer)),
            np.asfortranarray(paer,  dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(paki,  dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(palbd, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(palbp, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pcg,   dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pcld,  dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(pclear, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pdsig, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pomega,dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(poz,   dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(prmu, dtype=np.float64).ctypes.data_as(P),
            np.ascontiguousarray(psec, dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(ptau,  dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pud,   dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pwv,   dtype=np.float64).ctypes.data_as(P),
            np.asfortranarray(pqs,   dtype=np.float64).ctypes.data_as(P),
            out["pfdown"].ctypes.data_as(P), out["pfup"].ctypes.data_as(P),
            out["pcdown"].ctypes.data_as(P), out["pcup"].ctypes.data_as(P),
            out["psudu2"].ctypes.data_as(P),
        )
        return out
