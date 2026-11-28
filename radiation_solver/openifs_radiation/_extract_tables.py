#!/usr/bin/env python3
"""Extract cloud-optics tables from suclopn.F90 into .npy files.

The five production-CASE-12 lookup tables live as Fortran array assignments
in ``openifs-48r1/ifs-source/arpifs/phys_ec/suclopn.F90``::

    RLILIA(band, :) = (/ a, b, c, d, e /)      ! shape (16, 5)
    RLILIB(band, :) = (/ a, b, c, d /)         ! shape (16, 4)
    RFUETA(band, :) = (/ a, b, c /)            ! shape (16, 3)
    RFUETB(band, :) = (/ a, b, c, d /)         ! shape (16, 4)
    RFUETC(band, :) = (/ a, b, c, d /)         ! shape (16, 4)

This script parses the source directly (no gfortran needed) and writes one
.npy per table next to ``cloud_optics_tables.py``. Generating the data from
source -- rather than hand-transcribing -- is the only way to be certain the
250+ constants match upstream bit-for-bit.

Run from anywhere; paths default to the openifs workspace layout.

    python3 _extract_tables.py                 # write .npy, print summary
    python3 _extract_tables.py --check         # only verify against current .npy
    SUCLOPN=/path/suclopn.F90 python3 ...      # override source path
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_DEFAULT_SUCLOPN = Path("/home/qixiang/yangjinhui/openifs/openifs-48r1/ifs-source/arpifs/phys_ec/suclopn.F90")

# Tables to extract: name -> (last-dim size). First dim is always 16 (RRTM LW bands).
_TABLES = {
    "RLILIA": 5,
    "RLILIB": 4,
    "RFUETA": 3,
    "RFUETB": 4,
    "RFUETC": 4,
}

# 1D NSW=6 source arrays used by the SW cloud optics (production: NSWLIQOPT=2
# Slingo + NSWICEOPT=3 Fu-96). Each is a 6-element vector, one per SW band.
# These map to the public RASWC* / RFUA*/RFUB*/RFUC* tables via multiplication
# by a power of 10 in suclopn.F90 (RASWCA *= 1e-2, RASWCF *= 1e-3); the public
# tables are produced by applying that scaling at load time in
# cloud_optics_tables.py. Here we only store the verbatim source values.
_1D_TABLES = {
    # Slingo (1989) liquid, NSW=6
    "ZASWCA6": 6, "ZASWCB6": 6, "ZASWCC6": 6,
    "ZASWCD6": 6, "ZASWCE6": 6, "ZASWCF6": 6,
    # Fu (1996) ice, NSW=6
    "ZFUAA06": 6, "ZFUAA16": 6,
    "ZFUBB06": 6, "ZFUBB16": 6, "ZFUBB26": 6, "ZFUBB36": 6,
    "ZFUCC06": 6, "ZFUCC16": 6, "ZFUCC26": 6, "ZFUCC36": 6,
}

# Matches:  RLILIA( 7, :) = (/ -0.24901E-01_JPRB, ... /)
# Captures: name, band index (1-based), comma-separated value list.
_ROW_RE = re.compile(
    r"^\s*(?P<name>[A-Z]+)\(\s*(?P<band>\d+)\s*,\s*:\s*\)\s*=\s*"
    r"\(\s*/\s*(?P<vals>.*?)\s*/\s*\)",
    re.MULTILINE,
)
# Matches a 1D vector assignment:  ZASWCA6 = (/ 3.094_JPRB, 2.881_JPRB, ... /)
# Captures: name, value list (may span multiple continuation lines).
_1D_RE = re.compile(
    r"^\s*(?P<name>[A-Z][A-Z0-9]+)\s*=\s*\(\s*/\s*(?P<vals>.*?)\s*/\s*\)",
    re.MULTILINE,
)
# A single Fortran real literal like "0.88116E-01_JPRB" -> "0.88116E-01".
# Also matches plain "3.094" and "7.90E-07".
_VAL_RE = re.compile(r"[-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?")


def _parse_row_vals(vals_text: str, expected: int, lineno: int) -> list[float]:
    out: list[float] = []
    for tok in vals_text.split(","):
        m = _VAL_RE.search(tok.strip())
        if not m:
            raise ValueError(f"suclopn.F90:{lineno}: cannot parse value token {tok!r}")
        # normalise Fortran exponent (D/d) to E
        s = m.group(0).replace("D", "E").replace("d", "e")
        out.append(float(s))
    if len(out) != expected:
        raise ValueError(
            f"suclopn.F90:{lineno}: row has {len(out)} values, expected {expected}")
    return out


def extract(suclopn_path: Path) -> dict[str, np.ndarray]:
    """Parse suclopn.F90 and return {table_name: ndarray} (float64).

    Returns the (16, k) LW CASE-12 tables (RLILIA, RLILIB, RFUETA, RFUETB,
    RFUETC) and the (6,) NSW=6 SW cloud-optics source arrays (ZASWCA6..F6,
    ZFUAA06..ZFUCC36) verbatim, without the suclopn scaling factors applied.
    The caller (cloud_optics_tables.py) is responsible for any required
    power-of-ten scaling.
    """
    if not suclopn_path.exists():
        raise FileNotFoundError(f"suclopn.F90 not found at {suclopn_path}")
    text = suclopn_path.read_text(errors="ignore")

    # ---- 2D (16, k) tables: RLILIA(band, :) = (/ ... /) ----
    found2d: dict[str, dict[int, list[float]]] = {n: {} for n in _TABLES}
    for m in _ROW_RE.finditer(text):
        name, band = m.group("name"), int(m.group("band"))
        if name not in _TABLES:
            continue
        if band < 1 or band > 16:
            raise ValueError(f"{name} band index out of range: {band}")
        lineno = text.count("\n", 0, m.start()) + 1
        vals = _parse_row_vals(m.group("vals"), _TABLES[name], lineno)
        if band in found2d[name]:
            raise ValueError(f"{name} band {band} defined twice")
        found2d[name][band] = vals

    out: dict[str, np.ndarray] = {}
    for name, k in _TABLES.items():
        rows = found2d[name]
        missing = [b for b in range(1, 17) if b not in rows]
        if missing:
            raise ValueError(f"{name}: missing bands {missing}")
        out[name] = np.array([rows[b] for b in range(1, 17)], dtype=np.float64)

    # ---- 1D NSW=6 source arrays: ZASWCA6 = (/ ... /) ----
    # _1D_RE matches ANY `NAME = (/ ... /)` line; we keep only those whose
    # name is in _1D_TABLES. Each must appear exactly once.
    found1d: dict[str, list[float]] = {}
    for m in _1D_RE.finditer(text):
        name = m.group("name")
        if name not in _1D_TABLES:
            continue
        if name in found1d:
            raise ValueError(f"{name}: 1D array assigned more than once")
        lineno = text.count("\n", 0, m.start()) + 1
        found1d[name] = _parse_row_vals(m.group("vals"), _1D_TABLES[name], lineno)
    for name, k in _1D_TABLES.items():
        if name not in found1d:
            raise ValueError(f"{name}: NSW=6 source array not found in suclopn.F90")
        out[name] = np.array(found1d[name], dtype=np.float64)

    return out


def write_npy(tables: dict[str, np.ndarray], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, arr in tables.items():
        p = out_dir / f"{name}.npy"
        np.save(p, arr)
        written.append(p)
    return written


def check_against_existing(tables: dict[str, np.ndarray], out_dir: Path) -> bool:
    """Return True iff every existing .npy matches the freshly extracted values."""
    ok = True
    for name, arr in tables.items():
        p = out_dir / f"{name}.npy"
        if not p.exists():
            print(f"  {name}: no existing .npy (will be written)")
            continue
        old = np.load(p)
        if old.shape != arr.shape:
            print(f"  {name}: SHAPE MISMATCH old={old.shape} new={arr.shape}")
            ok = False
        elif np.array_equal(old, arr):
            print(f"  {name}: OK (matches existing)")
        else:
            max_d = float(np.max(np.abs(old - arr)))
            print(f"  {name}: DIFFERS max|d|={max_d:.3e}")
            ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--suclopn", default=os.environ.get("SUCLOPN", str(_DEFAULT_SUCLOPN)),
                    help="path to suclopn.F90 (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(_HERE),
                    help="where to write <NAME>.npy (default: %(default)s)")
    ap.add_argument("--check", action="store_true",
                    help="only verify against existing .npy, do not write")
    args = ap.parse_args()

    tables = extract(Path(args.suclopn))
    print(f"parsed {len(tables)} tables from {args.suclopn}:")
    for name, arr in tables.items():
        print(f"  {name:8s} shape={arr.shape}  range=[{arr.min():.4e}, {arr.max():.4e}]")

    out_dir = Path(args.out_dir)
    if args.check:
        print("\nchecking against existing .npy:")
        return 0 if check_against_existing(tables, out_dir) else 1

    written = write_npy(tables, out_dir)
    print(f"\nwrote {len(written)} files:")
    for p in written:
        print(f"  {p}")
    # Re-verify after write for safety.
    print("\npost-write verification:")
    return 0 if check_against_existing(tables, out_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
