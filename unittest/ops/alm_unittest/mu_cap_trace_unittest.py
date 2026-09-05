##
# @file   mu_cap_trace_unittest.py
# @brief  Mu clock cap and opt-in inner trace tests (T-MC0..T-MC5).
#

from __future__ import annotations

import os
import re
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
INSTALL_ROOT = os.path.join(INSTALL_OR_SRC, "install")
for _p in (HERE, INSTALL_ROOT, os.path.join(INSTALL_ROOT, "dreamplace")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dreamplace.PlaceObjALM as pom  # noqa: E402
import ALMPlace  # noqa: E402,F401
from eplace_density_unittest import (  # noqa: E402
    _NS, _StubOptimizer, _StubPlace, _build_toy, _params)


def _init_raise(alm):
    obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
    params = _NS(alm=alm, enable_fillers=1)
    placedb = _NS(num_filler_nodes=4, regions=[])
    pom.PlaceObjALM.__init__(obj, params, placedb, None, None)


def _run_eplace(model, steps, mu_cap=0, trace_outer=-1):
    place = _StubPlace()
    pos = model.data_collections.pos[0]
    optimizer = _StubOptimizer(lr=1.0)
    return place._inner_solve_eplace(
        pos, model, optimizer, model.placedb, steps,
        mu_cap=mu_cap, trace_outer=trace_outer)


class TestMuCapTrace(unittest.TestCase):
    def test_mc0_defaults_are_off(self):
        model = _build_toy("eplace")
        self.assertEqual(model.mu_update_cap_per_outer, 0)
        self.assertEqual(model.inner_trace_rounds, 0)
        self.assertEqual(_params().alm.get("mu_update_cap_per_outer", 0), 0)
        self.assertEqual(_params().alm.get("inner_trace_rounds", 0), 0)

    def test_mc1_mu_updates_stop_at_n(self):
        model = _build_toy("eplace", inner_steps=40)
        model.mu_update_cap_per_outer = 40
        calls = []

        def count_update(cur_hpwl, prev_hpwl, iteration):
            calls.append((cur_hpwl, prev_hpwl, iteration))
            return 1.0

        model.update_density_weight_hpwl = count_update
        model._current_outer = 0
        _run_eplace(model, 160, mu_cap=40)
        self.assertEqual(len(calls), 40)
        self.assertEqual(model.eplace_mu_iter, 40)

    def test_mc1b_mu_counter_resets_per_outer(self):
        model = _build_toy("eplace", inner_steps=40)
        model.mu_update_cap_per_outer = 40
        calls = []

        def count_update(cur_hpwl, prev_hpwl, iteration):
            calls.append((cur_hpwl, prev_hpwl, iteration))
            return 1.0

        model.update_density_weight_hpwl = count_update
        model._current_outer = 0
        _run_eplace(model, 160, mu_cap=40)
        self.assertEqual(len(calls), 40)

        calls = []
        model._current_outer = 1
        model.eplace_mu_iter = 0
        _run_eplace(model, 160, mu_cap=40)
        self.assertEqual(len(calls), 40)

    def test_mc2_trace_rounds_zero_emits_no_trace(self):
        model = _build_toy("eplace", inner_steps=3, inner_trace_rounds=0)
        with mock.patch("logging.info") as info:
            _run_eplace(model, 3, trace_outer=-1)
        lines = [str(call.args[0]) for call in info.call_args_list]
        self.assertFalse(any("ALM inner-trace" in line for line in lines))

    def test_mc3_trace_count_and_format(self):
        model = _build_toy("eplace", inner_steps=3, inner_trace_rounds=2)
        with mock.patch("logging.info") as info:
            _run_eplace(model, 3, trace_outer=0)
        lines = [str(call.args[0]) for call in info.call_args_list
                 if "ALM inner-trace" in str(call.args[0])]
        self.assertEqual(len(lines), 3)
        pattern = re.compile(
            r"ALM inner-trace outer=0 step=\d+ phi=.*map=.*dw=.*alpha=.*")
        self.assertTrue(all(pattern.fullmatch(line) for line in lines), lines)

    def test_mc4_invalid_mu_cap_raises(self):
        for bad in (-1, 1.5, True, "foo"):
            with self.assertRaises(ValueError):
                _init_raise({"density_mode": "A", "density_model": "phr",
                             "mu_update_cap_per_outer": bad})
        # N>0 on non-eplace also raises
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "mu_update_cap_per_outer": 1})

    def test_mc5_invalid_trace_rounds_raises(self):
        for bad in (-1, 1.5):
            with self.assertRaises(ValueError):
                _init_raise({"density_mode": "A", "density_model": "phr",
                             "inner_trace_rounds": bad})


if __name__ == "__main__":
    unittest.main(verbosity=2)
