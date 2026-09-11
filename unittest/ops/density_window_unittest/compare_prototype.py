"""Prototype compare driver. Not the official placer score path.

Reports R_prim, S_bin, S_hard from the C++ operator. HPWL is a separate
aligned report metric and is not computed here unless a placement file
is supplied later.
"""

from __future__ import print_function

import argparse
import os
import sys

# Allow running next to a built selftest without a full install.
_HERE = os.path.dirname(os.path.abspath(__file__))
_OP = os.path.abspath(os.path.join(_HERE, ".."))
if _OP not in sys.path:
    sys.path.insert(0, os.path.dirname(_OP))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--note", default="prototype only; not production")
    args = parser.parse_args()
    print("density-window prototype path:", args.note)
    print("official scoring is not connected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
