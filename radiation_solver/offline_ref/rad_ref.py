"""ctypes wrapper for ``librad_ref.so`` -- the OpenIFS radiation reference.

Mirrors the design of ``offline_driver/surf_ref.py``: a thin ctypes layer that
loads the BIND(C) Fortran reference and exposes one method per kernel. The
torch port is validated by feeding identical inputs to both sides and
asserting bit-exact agreement.

M0 exposes only the smoke-test kernel (:meth:`RadRef.ping`); M1-M5 will add
the real kernel methods alongside the corresponding torch implementations.

Build the library with ``build_ref.sh`` (gfortran only) before use.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_LIB_PATH = Path(os.environ.get("RAD_REF_SO", _HERE / "librad_ref.so"))

# Expected version returned by rad_ref_version(); bump when adding kernels.
# The wrapper refuses to load a .so with a mismatched version so a stale build
# fails loudly rather than silently producing wrong reference values.
EXPECTED_VERSION = 20260707  # M3: adds GASABS reference

# Max active trace gases, must match PARRRTM JPINPX used in rad_ref.F90.
JPINPX = 35
JPXSEC = 4
JPBAND = 16


def _double_ptr(a: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    # Fortran expects arrays in column-major order; preserve that layout
    # rather than forcing C-contiguous, which would scramble a 3D wkl slice.
    return np.asfortranarray(a, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _int_ptr(a: np.ndarray) -> ctypes.POINTER(ctypes.c_int):
    return np.asfortranarray(a, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int))


class RadRef:
    """ctypes handle for the radiation reference library.

    Usage::

        ref = RadRef()
        if ref.is_available():
            out = ref.ping(np.linspace(0, 1, 17), 2.0)
    """

    def __init__(self, lib_path: str | os.PathLike | None = None) -> None:
        path = Path(lib_path) if lib_path is not None else _LIB_PATH
        self._lib = None
        self._version: int | None = None
        if path.exists():
            try:
                lib = ctypes.CDLL(str(path))
                # Configure the smoke-test entries.
                lib.rad_ref_ping.argtypes = [
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.rad_ref_ping.restype = None
                lib.rad_ref_version.argtypes = []
                lib.rad_ref_version.restype = ctypes.c_int
                v = int(lib.rad_ref_version())
                if v != EXPECTED_VERSION:
                    raise RuntimeError(
                        f"librad_ref.so version mismatch: got {v}, "
                        f"expected {EXPECTED_VERSION} (rebuild with build_ref.sh)")
                # Configure M1 RRTM kernels.
                lib.rad_ref_init.argtypes = []
                lib.rad_ref_init.restype = ctypes.c_int
                lib.rad_ref_setcoef.argtypes = [
                    ctypes.c_int,  # nlev
                    ctypes.POINTER(ctypes.c_double),  # coldry
                    ctypes.POINTER(ctypes.c_double),  # wbrodl
                    ctypes.POINTER(ctypes.c_double),  # wkl
                    ctypes.POINTER(ctypes.c_double),  # pavel
                    ctypes.POINTER(ctypes.c_double),  # tavel
                    ctypes.POINTER(ctypes.c_double),  # colbrd
                    ctypes.POINTER(ctypes.c_double),  # fac00
                    ctypes.POINTER(ctypes.c_double),  # fac01
                    ctypes.POINTER(ctypes.c_double),  # fac10
                    ctypes.POINTER(ctypes.c_double),  # fac11
                    ctypes.POINTER(ctypes.c_double),  # forfac
                    ctypes.POINTER(ctypes.c_double),  # forfrac
                    ctypes.POINTER(ctypes.c_int),     # indfor
                    ctypes.POINTER(ctypes.c_int),     # jp
                    ctypes.POINTER(ctypes.c_int),     # jt
                    ctypes.POINTER(ctypes.c_int),     # jt1
                    ctypes.POINTER(ctypes.c_double),  # colh2o
                    ctypes.POINTER(ctypes.c_double),  # colco2
                    ctypes.POINTER(ctypes.c_double),  # colo3
                    ctypes.POINTER(ctypes.c_double),  # coln2o
                    ctypes.POINTER(ctypes.c_double),  # colch4
                    ctypes.POINTER(ctypes.c_double),  # colo2
                    ctypes.POINTER(ctypes.c_double),  # co2mult
                    ctypes.POINTER(ctypes.c_int),     # laytrop
                    ctypes.POINTER(ctypes.c_int),     # layswtch
                    ctypes.POINTER(ctypes.c_int),     # laylow
                    ctypes.POINTER(ctypes.c_double),  # selffac
                    ctypes.POINTER(ctypes.c_double),  # selffrac
                    ctypes.POINTER(ctypes.c_int),     # indself
                    ctypes.POINTER(ctypes.c_int),     # indminor
                    ctypes.POINTER(ctypes.c_double),  # scaleminor
                    ctypes.POINTER(ctypes.c_double),  # scaleminorn2
                    ctypes.POINTER(ctypes.c_double),  # minorfrac
                    ctypes.POINTER(ctypes.c_double),  # rat_h2oco2
                    ctypes.POINTER(ctypes.c_double),  # rat_h2oco2_1
                    ctypes.POINTER(ctypes.c_double),  # rat_h2oo3
                    ctypes.POINTER(ctypes.c_double),  # rat_h2oo3_1
                    ctypes.POINTER(ctypes.c_double),  # rat_h2on2o
                    ctypes.POINTER(ctypes.c_double),  # rat_h2on2o_1
                    ctypes.POINTER(ctypes.c_double),  # rat_h2och4
                    ctypes.POINTER(ctypes.c_double),  # rat_h2och4_1
                    ctypes.POINTER(ctypes.c_double),  # rat_n2oco2
                    ctypes.POINTER(ctypes.c_double),  # rat_n2oco2_1
                    ctypes.POINTER(ctypes.c_double),  # rat_o3co2
                    ctypes.POINTER(ctypes.c_double),  # rat_o3co2_1
                ]
                lib.rad_ref_setcoef.restype = None
                # Configure M2-M3 bridge: RRTM_ECRT_140GP.
                lib.rad_ref_ecrt.argtypes = [
                    ctypes.c_int,  # nlev
                    ctypes.c_int,  # novlp
                    ctypes.POINTER(ctypes.c_double),  # paph(1, nlev+1)
                    ctypes.POINTER(ctypes.c_double),  # pap(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pth(1, nlev+1)
                    ctypes.POINTER(ctypes.c_double),  # pt(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pts(1)
                    ctypes.POINTER(ctypes.c_double),  # pemis(1)
                    ctypes.POINTER(ctypes.c_double),  # pemiw(1)
                    ctypes.POINTER(ctypes.c_double),  # pq(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pco2(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pch4(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pn2o(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pno2(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pc11(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pc12(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pc22(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pcl4(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pozn(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # pcldf(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # ptaucld(1, nlev, 16)
                    ctypes.POINTER(ctypes.c_double),  # praer(6, 6)
                    ctypes.POINTER(ctypes.c_double),  # ptclear(1)
                    ctypes.POINTER(ctypes.c_double),  # p_cldfrac(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_taucld(1, nlev, 16)
                    ctypes.POINTER(ctypes.c_double),  # p_coldry(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_wbrodl(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_wkl(1, 35, nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_wx(1, 4, nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_tauaerl(1, nlev, 16)
                    ctypes.POINTER(ctypes.c_double),  # p_pavel(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_tavel(1, nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_pz(1, 0:nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_tz(1, 0:nlev)
                    ctypes.POINTER(ctypes.c_double),  # p_tbound(1)
                    ctypes.POINTER(ctypes.c_int),     # k_nlayers(1)
                    ctypes.POINTER(ctypes.c_double),  # p_semiss(1, 16)
                ]
                lib.rad_ref_ecrt.restype = None
                self._lib = lib
                self._version = v
            except (OSError, RuntimeError):
                self._lib = None

    @classmethod
    def is_available(cls) -> bool:
        """True if the .so loads and reports the expected version."""
        try:
            return cls()._lib is not None
        except Exception:
            return False

    @property
    def version(self) -> int | None:
        return self._version

    # ------------------------------------------------------------------
    # Smoke-test kernel (M0)
    # ------------------------------------------------------------------
    def ping(self, a_in: np.ndarray, scale: float) -> np.ndarray:
        """Echo kernel: returns ``a_in * scale``.

        Used by the harness smoke test to prove the build + ctypes plumbing
        works. If this fails, every subsequent kernel wrapper would also
        fail, so it is the right M0 gate.
        """
        if self._lib is None:
            raise RuntimeError("librad_ref.so not loaded -- run build_ref.sh first")
        a = np.ascontiguousarray(a_in, dtype=np.float64)
        n = a.size
        out = np.empty(n, dtype=np.float64)
        self._lib.rad_ref_ping(
            ctypes.c_int(n),
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(float(scale)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    # ------------------------------------------------------------------
    # M1: RRTM initialization
    # ------------------------------------------------------------------
    def init(self) -> int:
        """Call ``rrtm_init_140gp`` to populate reference-profile tables.

        Returns the status code from the Fortran wrapper (0 for success).
        """
        if self._lib is None:
            raise RuntimeError("librad_ref.so not loaded -- run build_ref.sh first")
        return int(self._lib.rad_ref_init())

    # ------------------------------------------------------------------
    # M2: SETCOEF gas-optics interpolation setup
    # ------------------------------------------------------------------
    def setcoef(
        self,
        nlev: int,
        coldry: np.ndarray,
        wbrodl: np.ndarray,
        wkl: np.ndarray,
        pavel: np.ndarray,
        tavel: np.ndarray,
    ) -> dict[str, np.ndarray | int]:
        """Fortran reference for ``rrtm_setcoef_140gp`` (single column).

        ``wkl`` must contain the trace-gas amounts with shape
        ``(JPINPX, nlev)`` and Fortran-contiguous layout. All other input
        arrays are 1-D per layer. Output is a dict of the filled arrays;
        scalar indices ``laytrop``, ``layswtch`` and ``laylow`` are
        returned as Python ints.
        """
        if self._lib is None:
            raise RuntimeError("librad_ref.so not loaded -- run build_ref.sh first")
        if nlev <= 0:
            raise ValueError("nlev must be positive")

        # Input arrays: 1-D per layer.
        coldry = np.ascontiguousarray(coldry, dtype=np.float64).reshape(nlev)
        wbrodl = np.ascontiguousarray(wbrodl, dtype=np.float64).reshape(nlev)
        pavel = np.ascontiguousarray(pavel, dtype=np.float64).reshape(nlev)
        tavel = np.ascontiguousarray(tavel, dtype=np.float64).reshape(nlev)

        # Trace gas array: Fortran-contiguous (JPINPX, nlev) so that the
        # C pointer matches the Fortran 3D dummy (1, JPINPX, nlev).
        wkl_arr = np.asfortranarray(np.asarray(wkl, dtype=np.float64).reshape((JPINPX, nlev)))

        # Output arrays
        colbrd = np.empty(nlev, dtype=np.float64)
        fac00 = np.empty(nlev, dtype=np.float64)
        fac01 = np.empty(nlev, dtype=np.float64)
        fac10 = np.empty(nlev, dtype=np.float64)
        fac11 = np.empty(nlev, dtype=np.float64)
        forfac = np.empty(nlev, dtype=np.float64)
        forfrac = np.empty(nlev, dtype=np.float64)
        indfor = np.empty(nlev, dtype=np.int32)
        jp = np.empty(nlev, dtype=np.int32)
        jt = np.empty(nlev, dtype=np.int32)
        jt1 = np.empty(nlev, dtype=np.int32)
        colh2o = np.empty(nlev, dtype=np.float64)
        colco2 = np.empty(nlev, dtype=np.float64)
        colo3 = np.empty(nlev, dtype=np.float64)
        coln2o = np.empty(nlev, dtype=np.float64)
        colch4 = np.empty(nlev, dtype=np.float64)
        colo2 = np.empty(nlev, dtype=np.float64)
        co2mult = np.empty(nlev, dtype=np.float64)
        laytrop = np.empty(1, dtype=np.int32)
        layswtch = np.empty(1, dtype=np.int32)
        laylow = np.empty(1, dtype=np.int32)
        selffac = np.empty(nlev, dtype=np.float64)
        selffrac = np.empty(nlev, dtype=np.float64)
        indself = np.empty(nlev, dtype=np.int32)
        indminor = np.empty(nlev, dtype=np.int32)
        scaleminor = np.empty(nlev, dtype=np.float64)
        scaleminorn2 = np.empty(nlev, dtype=np.float64)
        minorfrac = np.empty(nlev, dtype=np.float64)
        rat_h2oco2 = np.empty(nlev, dtype=np.float64)
        rat_h2oco2_1 = np.empty(nlev, dtype=np.float64)
        rat_h2oo3 = np.empty(nlev, dtype=np.float64)
        rat_h2oo3_1 = np.empty(nlev, dtype=np.float64)
        rat_h2on2o = np.empty(nlev, dtype=np.float64)
        rat_h2on2o_1 = np.empty(nlev, dtype=np.float64)
        rat_h2och4 = np.empty(nlev, dtype=np.float64)
        rat_h2och4_1 = np.empty(nlev, dtype=np.float64)
        rat_n2oco2 = np.empty(nlev, dtype=np.float64)
        rat_n2oco2_1 = np.empty(nlev, dtype=np.float64)
        rat_o3co2 = np.empty(nlev, dtype=np.float64)
        rat_o3co2_1 = np.empty(nlev, dtype=np.float64)

        self._lib.rad_ref_setcoef(
            ctypes.c_int(nlev),
            _double_ptr(coldry),
            _double_ptr(wbrodl),
            _double_ptr(wkl_arr),
            _double_ptr(pavel),
            _double_ptr(tavel),
            _double_ptr(colbrd),
            _double_ptr(fac00),
            _double_ptr(fac01),
            _double_ptr(fac10),
            _double_ptr(fac11),
            _double_ptr(forfac),
            _double_ptr(forfrac),
            _int_ptr(indfor),
            _int_ptr(jp),
            _int_ptr(jt),
            _int_ptr(jt1),
            _double_ptr(colh2o),
            _double_ptr(colco2),
            _double_ptr(colo3),
            _double_ptr(coln2o),
            _double_ptr(colch4),
            _double_ptr(colo2),
            _double_ptr(co2mult),
            _int_ptr(laytrop),
            _int_ptr(layswtch),
            _int_ptr(laylow),
            _double_ptr(selffac),
            _double_ptr(selffrac),
            _int_ptr(indself),
            _int_ptr(indminor),
            _double_ptr(scaleminor),
            _double_ptr(scaleminorn2),
            _double_ptr(minorfrac),
            _double_ptr(rat_h2oco2),
            _double_ptr(rat_h2oco2_1),
            _double_ptr(rat_h2oo3),
            _double_ptr(rat_h2oo3_1),
            _double_ptr(rat_h2on2o),
            _double_ptr(rat_h2on2o_1),
            _double_ptr(rat_h2och4),
            _double_ptr(rat_h2och4_1),
            _double_ptr(rat_n2oco2),
            _double_ptr(rat_n2oco2_1),
            _double_ptr(rat_o3co2),
            _double_ptr(rat_o3co2_1),
        )

        return {
            "colbrd": colbrd,
            "fac00": fac00,
            "fac01": fac01,
            "fac10": fac10,
            "fac11": fac11,
            "forfac": forfac,
            "forfrac": forfrac,
            "indfor": indfor,
            "jp": jp,
            "jt": jt,
            "jt1": jt1,
            "colh2o": colh2o,
            "colco2": colco2,
            "colo3": colo3,
            "coln2o": coln2o,
            "colch4": colch4,
            "colo2": colo2,
            "co2mult": co2mult,
            "laytrop": int(laytrop[0]),
            "layswtch": int(layswtch[0]),
            "laylow": int(laylow[0]),
            "selffac": selffac,
            "selffrac": selffrac,
            "indself": indself,
            "indminor": indminor,
            "scaleminor": scaleminor,
            "scaleminorn2": scaleminorn2,
            "minorfrac": minorfrac,
            "rat_h2oco2": rat_h2oco2,
            "rat_h2oco2_1": rat_h2oco2_1,
            "rat_h2oo3": rat_h2oo3,
            "rat_h2oo3_1": rat_h2oo3_1,
            "rat_h2on2o": rat_h2on2o,
            "rat_h2on2o_1": rat_h2on2o_1,
            "rat_h2och4": rat_h2och4,
            "rat_h2och4_1": rat_h2och4_1,
            "rat_n2oco2": rat_n2oco2,
            "rat_n2oco2_1": rat_n2oco2_1,
            "rat_o3co2": rat_o3co2,
            "rat_o3co2_1": rat_o3co2_1,
        }

    # ------------------------------------------------------------------
    # M2-M3 bridge: RRTM_ECRT_140GP profile packing
    # ------------------------------------------------------------------
    def ecrt(
        self,
        nlev: int,
        novlp: int,
        paph: np.ndarray,
        pap: np.ndarray,
        pth: np.ndarray,
        pt: np.ndarray,
        pts: np.ndarray,
        pemis: np.ndarray,
        pemiw: np.ndarray,
        pq: np.ndarray,
        pco2: np.ndarray,
        pch4: np.ndarray,
        pn2o: np.ndarray,
        pno2: np.ndarray,
        pc11: np.ndarray,
        pc12: np.ndarray,
        pc22: np.ndarray,
        pcl4: np.ndarray,
        pozn: np.ndarray,
        pcldf: np.ndarray,
        ptaucld: np.ndarray,
        praer: np.ndarray,
    ) -> dict[str, np.ndarray | int]:
        """Fortran reference for ``rrtm_ecrt_140gp`` (single column).

        All input arrays are Fortran-contiguous with the shape expected by the
        Fortran dummy: 2D arrays are ``(1, nlev)`` or ``(1, nlev+1)`` and 3D
        arrays are ``(1, nlev, 16)``. ``ptaucld`` has shape ``(1, nlev, 16)``
        and ``praer`` has shape ``(6, 6)``. The returned dict contains the
        bottom-up RRTM profile ready for ``setcoef``.
        """
        if self._lib is None:
            raise RuntimeError("librad_ref.so not loaded -- run build_ref.sh first")
        if nlev <= 0:
            raise ValueError("nlev must be positive")

        # Inputs: ensure Fortran layout.
        paph = np.asfortranarray(np.asarray(paph, dtype=np.float64).reshape((1, nlev + 1)))
        pap = np.asfortranarray(np.asarray(pap, dtype=np.float64).reshape((1, nlev)))
        pth = np.asfortranarray(np.asarray(pth, dtype=np.float64).reshape((1, nlev + 1)))
        pt = np.asfortranarray(np.asarray(pt, dtype=np.float64).reshape((1, nlev)))
        pts = np.asfortranarray(np.asarray(pts, dtype=np.float64).reshape(1))
        pemis = np.asfortranarray(np.asarray(pemis, dtype=np.float64).reshape(1))
        pemiw = np.asfortranarray(np.asarray(pemiw, dtype=np.float64).reshape(1))
        pq = np.asfortranarray(np.asarray(pq, dtype=np.float64).reshape((1, nlev)))
        pco2 = np.asfortranarray(np.asarray(pco2, dtype=np.float64).reshape((1, nlev)))
        pch4 = np.asfortranarray(np.asarray(pch4, dtype=np.float64).reshape((1, nlev)))
        pn2o = np.asfortranarray(np.asarray(pn2o, dtype=np.float64).reshape((1, nlev)))
        pno2 = np.asfortranarray(np.asarray(pno2, dtype=np.float64).reshape((1, nlev)))
        pc11 = np.asfortranarray(np.asarray(pc11, dtype=np.float64).reshape((1, nlev)))
        pc12 = np.asfortranarray(np.asarray(pc12, dtype=np.float64).reshape((1, nlev)))
        pc22 = np.asfortranarray(np.asarray(pc22, dtype=np.float64).reshape((1, nlev)))
        pcl4 = np.asfortranarray(np.asarray(pcl4, dtype=np.float64).reshape((1, nlev)))
        pozn = np.asfortranarray(np.asarray(pozn, dtype=np.float64).reshape((1, nlev)))
        pcldf = np.asfortranarray(np.asarray(pcldf, dtype=np.float64).reshape((1, nlev)))
        ptaucld = np.asfortranarray(np.asarray(ptaucld, dtype=np.float64).reshape((1, nlev, JPBAND)))
        praer = np.asfortranarray(np.asarray(praer, dtype=np.float64).reshape((6, 6)))

        # Outputs: Fortran layout so the C pointer matches the Fortran dummy.
        ptclear = np.empty(1, dtype=np.float64)
        p_cldfrac = np.asfortranarray(np.empty((1, nlev), dtype=np.float64))
        p_taucld = np.asfortranarray(np.empty((1, nlev, JPBAND), dtype=np.float64))
        p_coldry = np.asfortranarray(np.empty((1, nlev), dtype=np.float64))
        p_wbrodl = np.asfortranarray(np.empty((1, nlev), dtype=np.float64))
        p_wkl = np.asfortranarray(np.empty((1, JPINPX, nlev), dtype=np.float64))
        p_wx = np.asfortranarray(np.empty((1, JPXSEC, nlev), dtype=np.float64))
        p_tauaerl = np.asfortranarray(np.empty((1, nlev, JPBAND), dtype=np.float64))
        p_pavel = np.asfortranarray(np.empty((1, nlev), dtype=np.float64))
        p_tavel = np.asfortranarray(np.empty((1, nlev), dtype=np.float64))
        p_pz = np.asfortranarray(np.empty((1, nlev + 1), dtype=np.float64))
        p_tz = np.asfortranarray(np.empty((1, nlev + 1), dtype=np.float64))
        p_tbound = np.empty(1, dtype=np.float64)
        k_nlayers = np.empty(1, dtype=np.int32)
        p_semiss = np.asfortranarray(np.empty((1, JPBAND), dtype=np.float64))

        self._lib.rad_ref_ecrt(
            ctypes.c_int(nlev),
            ctypes.c_int(novlp),
            _double_ptr(paph),
            _double_ptr(pap),
            _double_ptr(pth),
            _double_ptr(pt),
            _double_ptr(pts),
            _double_ptr(pemis),
            _double_ptr(pemiw),
            _double_ptr(pq),
            _double_ptr(pco2),
            _double_ptr(pch4),
            _double_ptr(pn2o),
            _double_ptr(pno2),
            _double_ptr(pc11),
            _double_ptr(pc12),
            _double_ptr(pc22),
            _double_ptr(pcl4),
            _double_ptr(pozn),
            _double_ptr(pcldf),
            _double_ptr(ptaucld),
            _double_ptr(praer),
            _double_ptr(ptclear),
            _double_ptr(p_cldfrac),
            _double_ptr(p_taucld),
            _double_ptr(p_coldry),
            _double_ptr(p_wbrodl),
            _double_ptr(p_wkl),
            _double_ptr(p_wx),
            _double_ptr(p_tauaerl),
            _double_ptr(p_pavel),
            _double_ptr(p_tavel),
            _double_ptr(p_pz),
            _double_ptr(p_tz),
            _double_ptr(p_tbound),
            _int_ptr(k_nlayers),
            _double_ptr(p_semiss),
        )

        return {
            "pavel": p_pavel.reshape(nlev),
            "tavel": p_tavel.reshape(nlev),
            "pz": p_pz.reshape(nlev + 1),
            "tz": p_tz.reshape(nlev + 1),
            "tbound": float(p_tbound[0]),
            "nlayers": int(k_nlayers[0]),
            "coldry": p_coldry.reshape(nlev),
            "wbrodl": p_wbrodl.reshape(nlev),
            "wkl": p_wkl.reshape((JPINPX, nlev)),
            "wx": p_wx.reshape((JPXSEC, nlev)),
            "tauaer": p_tauaerl.reshape((nlev, JPBAND)),
            "cldfrac": p_cldfrac.reshape(nlev),
            "taucld": p_taucld.reshape((nlev, JPBAND)),
            "ptclear": float(ptclear[0]),
            "semiss": p_semiss.reshape(JPBAND),
        }

    # ------------------------------------------------------------------
    # M3: RRTM_GASABS1A_140GP reference (single column)
    # ------------------------------------------------------------------
    def gasabs(self, nlev: int,
               pavel, coldry, colbrd, wx,
               tauaer, fac00, fac01, fac10, fac11,
               forfac, forfrac, indfor,
               jp, jt, jt1, oneminus,
               colh2o, colco2, colo3, coln2o, colch4, colo2,
               co2mult, laytrop, layswtch, laylow,
               selffac, selffrac, indself,
               minorfrac, indminor, scaleminor, scaleminorn2,
               rat_h2oco2, rat_h2oco2_1, rat_h2oo3, rat_h2oo3_1,
               rat_h2on2o, rat_h2on2o_1, rat_h2och4, rat_h2och4_1,
               rat_n2oco2, rat_n2oco2_1, rat_o3co2, rat_o3co2_1,
               ) -> dict:
        """Fortran reference for ``rrtm_gasabs1a_140gp`` (single column, 140 g-pts)."""
        if self._lib is None:
            raise RuntimeError("librad_ref.so not loaded")
        if nlev <= 0:
            raise ValueError("nlev must be positive")

        JPGPT = 140
        JPBAND = 16

        # Reshape inputs to Fortran-contiguous (1, nlev) etc.
        def f1d(a, n): return np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(n))
        def f2d(a, n, m): return np.asfortranarray(np.asarray(a, dtype=np.float64).reshape(1, m, n))
        def f2dt(a, n, m): return np.asfortranarray(np.asarray(a, dtype=np.float64).reshape(1, n, m))
        def fint(a, n): return np.ascontiguousarray(np.asarray(a, dtype=np.int32).reshape(n))

        pavel_f = f1d(pavel, nlev)
        coldry_f = f1d(coldry, nlev)
        colbrd_f = f1d(colbrd, nlev)
        wx_f = f2d(wx, nlev, 4)      # (1, 4, nlev)
        tauaer_f = f2dt(tauaer, nlev, JPBAND)  # (1, nlev, JPBAND)
        fac00_f = f1d(fac00, nlev)
        fac01_f = f1d(fac01, nlev)
        fac10_f = f1d(fac10, nlev)
        fac11_f = f1d(fac11, nlev)
        forfac_f = f1d(forfac, nlev)
        forfrac_f = f1d(forfrac, nlev)
        indfor_f = fint(indfor, nlev)
        jp_f = fint(jp, nlev)
        jt_f = fint(jt, nlev)
        jt1_f = fint(jt1, nlev)
        colh2o_f = f1d(colh2o, nlev)
        colco2_f = f1d(colco2, nlev)
        colo3_f = f1d(colo3, nlev)
        coln2o_f = f1d(coln2o, nlev)
        colch4_f = f1d(colch4, nlev)
        colo2_f = f1d(colo2, nlev)
        co2mult_f = f1d(co2mult, nlev)
        selffac_f = f1d(selffac, nlev)
        selffrac_f = f1d(selffrac, nlev)
        indself_f = fint(indself, nlev)
        minorfrac_f = f1d(minorfrac, nlev)
        indminor_f = fint(indminor, nlev)
        scaleminor_f = f1d(scaleminor, nlev)
        scaleminorn2_f = f1d(scaleminorn2, nlev)
        rat_h2oco2_f = f1d(rat_h2oco2, nlev)
        rat_h2oco2_1_f = f1d(rat_h2oco2_1, nlev)
        rat_h2oo3_f = f1d(rat_h2oo3, nlev)
        rat_h2oo3_1_f = f1d(rat_h2oo3_1, nlev)
        rat_h2on2o_f = f1d(rat_h2on2o, nlev)
        rat_h2on2o_1_f = f1d(rat_h2on2o_1, nlev)
        rat_h2och4_f = f1d(rat_h2och4, nlev)
        rat_h2och4_1_f = f1d(rat_h2och4_1, nlev)
        rat_n2oco2_f = f1d(rat_n2oco2, nlev)
        rat_n2oco2_1_f = f1d(rat_n2oco2_1, nlev)
        rat_o3co2_f = f1d(rat_o3co2, nlev)
        rat_o3co2_1_f = f1d(rat_o3co2_1, nlev)

        pfrac_out = np.asfortranarray(np.empty((1, JPGPT, nlev), dtype=np.float64))
        paer_out = np.asfortranarray(np.empty((1, JPGPT, nlev), dtype=np.float64))
        patr1_out = np.asfortranarray(np.empty((1, JPGPT, nlev), dtype=np.float64))
        pod_out = np.asfortranarray(np.empty((1, JPGPT, nlev), dtype=np.float64))
        ptf1_out = np.asfortranarray(np.empty((1, JPGPT, nlev), dtype=np.float64))

        self._lib.rad_ref_gasabs(
            ctypes.c_int(nlev),
            _double_ptr(pavel_f),
            _double_ptr(coldry_f),
            _double_ptr(colbrd_f),
            _double_ptr(wx_f),
            _double_ptr(tauaer_f),
            _double_ptr(fac00_f), _double_ptr(fac01_f),
            _double_ptr(fac10_f), _double_ptr(fac11_f),
            _double_ptr(forfac_f), _double_ptr(forfrac_f),
            _int_ptr(indfor_f),
            _int_ptr(jp_f), _int_ptr(jt_f), _int_ptr(jt1_f),
            ctypes.c_double(float(oneminus)),
            _double_ptr(colh2o_f), _double_ptr(colco2_f),
            _double_ptr(colo3_f), _double_ptr(coln2o_f),
            _double_ptr(colch4_f), _double_ptr(colo2_f),
            _double_ptr(co2mult_f),
            ctypes.c_int(int(laytrop)), ctypes.c_int(int(layswtch)),
            ctypes.c_int(int(laylow)),
            _double_ptr(selffac_f), _double_ptr(selffrac_f),
            _int_ptr(indself_f),
            _double_ptr(minorfrac_f), _int_ptr(indminor_f),
            _double_ptr(scaleminor_f), _double_ptr(scaleminorn2_f),
            _double_ptr(rat_h2oco2_f), _double_ptr(rat_h2oco2_1_f),
            _double_ptr(rat_h2oo3_f), _double_ptr(rat_h2oo3_1_f),
            _double_ptr(rat_h2on2o_f), _double_ptr(rat_h2on2o_1_f),
            _double_ptr(rat_h2och4_f), _double_ptr(rat_h2och4_1_f),
            _double_ptr(rat_n2oco2_f), _double_ptr(rat_n2oco2_1_f),
            _double_ptr(rat_o3co2_f), _double_ptr(rat_o3co2_1_f),
            _double_ptr(pfrac_out), _double_ptr(paer_out),
            _double_ptr(patr1_out), _double_ptr(pod_out),
            _double_ptr(ptf1_out),
        )

        return {
            "pfrac": pfrac_out, "paer": paer_out,
            "patr1": patr1_out, "pod": pod_out, "ptf1": ptf1_out,
        }

    # ------------------------------------------------------------------
    # M4: RRTM_RTRN1A_140GP reference (single column).
    # ------------------------------------------------------------------
    def rtrn1a(self, nlev: int,
               istart: int, iend: int,
               icldlyr: np.ndarray, cldfrac: np.ndarray,
               taucld: np.ndarray,
               atr1: np.ndarray, od: np.ndarray, tf1: np.ndarray,
               tavel: np.ndarray, tz: np.ndarray, tbound: float,
               pfrac: np.ndarray, semiss: np.ndarray,
               ) -> dict[str, np.ndarray | float]:
        """Fortran reference for ``rrtm_rtrn1a_140gp`` (single column, 140 g-pts).

        Parameters
        ----------
        nlev : int
            Number of vertical layers.
        istart, iend : int
            Band range indices (typically 1, JPBAND=16).
        icldlyr : (nlev,) int32 array
            Cloud layer type per level.
        cldfrac : (nlev,) float64 array
            Cloud fraction per level [0-1].
        taucld : (1, nlev, 16) float64 array
            Cloud optical depth per layer per band.
        atr1 : (1, 140, nlev) float64
            Diffusivity factor times optical depth.
        od : (1, 140, nlev) float64
            Optical depth.
        tf1 : (1, 140, nlev) float64
            Planck fraction at the g-point.
        tavel : (nlev,) float64
            Layer-mean temperature [K].
        tz : (nlev+1,) float64  (index 0 = TOA, nlev = surface)
            Half-level temperature [K].
        tbound : float
            Surface (skin) temperature [K].
        pfrac : (1, 140, nlev) float64
            Planck function weighting factor.
        semiss : (16,) float64
            Surface emissivity per band.

        Returns
        -------
        dict with keys:
            totdfluc : (nlev+1,) float64  — clear-sky downward flux
            totdflux : (nlev+1,) float64  — total-sky downward flux
            totufluc : (nlev+1,) float64  — clear-sky upward flux
            totuflux : (nlev+1,) float64  — total-sky upward flux
            semislw  : float              — broadband surface emissivity
        """
        if self._lib is None:
            raise RuntimeError("librad_ref.so not loaded — rebuild with build_ref.sh")

        n = nlev
        # Ensure Fortran (column-major) contiguity for ctypes -- the Fortran
        # kernels declare these as (KIDIA:KFDIA, ...) arrays, so a C-contiguous
        # 3D layout (np.ascontiguousarray) would scramble the g/level indexing.
        icldlyr_c = np.ascontiguousarray(icldlyr, dtype=np.int32)
        cldfrac_c = np.ascontiguousarray(cldfrac, dtype=np.float64)
        taucld_c  = np.asfortranarray(taucld, dtype=np.float64)
        atr1_c    = np.asfortranarray(atr1, dtype=np.float64)
        od_c      = np.asfortranarray(od, dtype=np.float64)
        tf1_c     = np.asfortranarray(tf1, dtype=np.float64)
        tavel_c   = np.ascontiguousarray(tavel, dtype=np.float64)
        tz_c      = np.ascontiguousarray(tz, dtype=np.float64)
        pfrac_c   = np.asfortranarray(pfrac, dtype=np.float64)
        semiss_c  = np.asfortranarray(semiss, dtype=np.float64)

        totdfluc = np.zeros(n + 1, dtype=np.float64)
        totdflux = np.zeros(n + 1, dtype=np.float64)
        totufluc = np.zeros(n + 1, dtype=np.float64)
        totuflux = np.zeros(n + 1, dtype=np.float64)
        semislw_out = np.zeros(1, dtype=np.float64)
        dbg = np.zeros(20, dtype=np.float64)

        self._lib.rad_ref_rtrn1a(
            ctypes.c_int(n),
            ctypes.c_int(int(istart)), ctypes.c_int(int(iend)),
            icldlyr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            cldfrac_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            taucld_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            atr1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            od_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tf1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            totdfluc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            totdflux.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            totufluc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            totuflux.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tavel_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(float(tbound)),
            pfrac_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            semiss_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            semislw_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dbg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

        return {
            "totdfluc": totdfluc,
            "totdflux": totdflux,
            "totufluc": totufluc,
            "totuflux": totuflux,
            "semislw": float(semislw_out[0]),
            "dbg": dbg,
        }
