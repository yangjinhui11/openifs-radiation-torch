#!/usr/bin/env python3
"""Real literals without a kind suffix in the radiation sources of the two schemes.

A literal such as ``0.92`` (without ``_JPRB``) is a default REAL.  OpenIFS
compiles these files without ``-fdefault-real-8``, so its value in the model
is the nearest 4-byte real, widened to 8 bytes in the expression.  A port that
uses the decimal value as a double differs from the model by up to 6e-8
relative.  Usage: python3 scan_bare_literals.py <source directory>
"""
import re
import sys
from pathlib import Path

FILES = ["suwpwp", "sw", "suwcli", "swu", "sw1s", "swni", "swclr", "swr", "swde", "swtt", "swtt1", "swuvo3", "radlsw", "radina"]
FILES += ["rrtm_taumol%d" % n for n in range(1, 17)] + ["rrtm_setcoef_140gp", "rrtm_gasabs1a_140gp", "rrtm_rtrn1a_140gp", "rrtm_ecrt_140gp"]
REAL = re.compile(r"(?<![\w.])(\d+\.\d*(?:[EeDd][+-]?\d+)?|\.\d+(?:[EeDd][+-]?\d+)?|\d+[EeDd][+-]?\d+)(?![\w.])")


def main():
    src = Path(sys.argv[1])
    total = 0
    for name in FILES:
        p = src / (name + ".F90")
        if not p.exists():
            print(name, "MISSING"); continue
        hits = []
        for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            code = line.split("!", 1)[0]
            code = re.sub(r"'[^']*'", "''", code)                 # drop character strings
            code = re.sub(r"\b\d+\.\d+[_][A-Za-z0-9]+", "", code)   # literals with a kind suffix
            for m in REAL.finditer(code):
                hits.append((n, m.group(1), code.strip()[:90]))
        total += len(hits)
        if hits:
            print("%-22s %d unsuffixed real literals" % (name, len(hits)))
            for n, lit, code in hits:
                print("    line %4d: %-10s %s" % (n, lit, code))
    print("total:", total)


if __name__ == "__main__":
    main()
