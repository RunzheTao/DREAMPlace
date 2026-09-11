"""Prototype compare driver. Not the official placer score path.

Calls the C++ evaluator for aligned R_prim / S_hard / HPWL.
Does not import or modify PlaceObjALM.
"""

from __future__ import print_function

import argparse
import os
import subprocess
import sys


def _eval_bin():
    env = os.environ.get("DENSITY_WINDOW_EVAL", "")
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        env,
        os.path.join(here, "..", "..", "..", "dreamplace", "ops",
                     "density_window", "density_window_eval"),
        os.path.join(here, "..", "dreamplace", "ops", "density_window",
                     "density_window_eval"),
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return os.path.abspath(c)
    return None


def run(cmd):
    print("+", " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)
    sys.stdout.write(proc.stdout)
    return proc.returncode, proc.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--note", default="prototype only; official scoring off")
    parser.add_argument("--stock-aux", default="")
    parser.add_argument("--stock-pl", default="")
    parser.add_argument("--simple-aux", default="")
    parser.add_argument("--bins", type=int, default=512)
    parser.add_argument("--simple-bins", type=int, default=8)
    parser.add_argument("--rho-t", type=float, default=1.0)
    args = parser.parse_args()
    print("density-window prototype path:", args.note)
    print("official scoring is not connected; PlaceObjALM defaults unchanged")

    exe = _eval_bin()
    if exe is None:
        print("density_window_eval not built")
        return 1

    rc = 0
    if args.stock_aux:
        cmd = [exe, "--aux", args.stock_aux, "--bins", str(args.bins),
               "--rho-t", str(args.rho_t), "--ignore-degree", "100",
               "--label", "stock-a1"]
        if args.stock_pl:
            cmd += ["--pl", args.stock_pl]
        code, _ = run(cmd)
        rc = rc or code
    else:
        print("no --stock-aux; skip a1 stock eval")

    if args.simple_aux:
        cmd = [exe, "--aux", args.simple_aux, "--bins", str(args.simple_bins),
               "--rho-t", str(args.rho_t), "--ignore-degree", "100",
               "--label", "simple-dw-solve", "--solve", "--multi", "1", "--pile"]
        code, _ = run(cmd)
        rc = rc or code
    return rc


if __name__ == "__main__":
    sys.exit(main())
