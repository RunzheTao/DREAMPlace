"""Harness only. Numeric kernels live in C++."""

from __future__ import print_function

import os
import subprocess
import sys
import unittest


def _selftest_bin():
    here = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.get("DENSITY_WINDOW_SELFTEST", "")
    candidates = [
        env,
        os.path.join(here, "density_window_selftest"),
        os.path.join(here, "..", "density_window_selftest"),
        os.path.join(here, "..", "..", "..", "dreamplace", "ops",
                     "density_window", "density_window_selftest"),
        os.path.join(here, "..", "dreamplace", "ops", "density_window",
                     "density_window_selftest"),
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return os.path.abspath(c)
    return None


class DensityWindowHarness(unittest.TestCase):
    def test_cpp_selftest(self):
        bin_path = _selftest_bin()
        self.assertIsNotNone(
            bin_path,
            "density_window_selftest binary not found; build the C++ target first")
        proc = subprocess.run([bin_path], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True)
        sys.stdout.write(proc.stdout)
        self.assertEqual(proc.returncode, 0, proc.stdout)


if __name__ == "__main__":
    unittest.main()
