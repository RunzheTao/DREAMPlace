##
# @file   inner_schedule_unittest.py
# @brief  D24 two-phase inner-step budget: schedule correctness (T-sched) and
#         legacy immunity of the "const" default (T-legacy).
#

from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for _p in (INSTALL_OR_SRC, os.path.join(INSTALL_OR_SRC, "dreamplace")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ALMPlace  # noqa: E402

resolve = ALMPlace.resolve_inner_steps

# The R12b shot configuration, kept here so the schedule under test is pinned.
SHOT = {
    "inner_schedule": "two_phase",
    "inner_steps_hi": 100,
    "inner_steps_lo": 50,
    "inner_switch_outer": 19,
}


class TestSchedTwoPhase(unittest.TestCase):
    """T-sched: two_phase returns hi for outer <= switch, lo afterwards."""

    def test_switch_boundary(self):
        # The boundary is the whole point: outer == switch still uses hi.
        self.assertEqual(resolve(SHOT, 18, 100), 100)
        self.assertEqual(resolve(SHOT, 19, 100), 100)   # outer == switch -> hi
        self.assertEqual(resolve(SHOT, 20, 100), 50)    # switch + 1     -> lo
        self.assertEqual(resolve(SHOT, 21, 100), 50)

    def test_full_profile(self):
        got = [resolve(SHOT, k, 100) for k in range(88)]
        want = [100] * 20 + [50] * 68
        self.assertEqual(got, want)
        # hi phase spends 20*100 steps, so the switch is a real budget split.
        self.assertEqual(sum(want[:20]), 2000)

    def test_switch_zero(self):
        cfg = dict(SHOT, inner_switch_outer=0)
        self.assertEqual(resolve(cfg, 0, 100), 100)
        self.assertEqual(resolve(cfg, 1, 100), 50)

    def test_switch_beyond_horizon_is_all_hi(self):
        cfg = dict(SHOT, inner_switch_outer=10**6)
        self.assertEqual([resolve(cfg, k, 100) for k in (0, 50, 999)], [100] * 3)

    def test_defaults_make_two_phase_a_noop(self):
        # hi and lo both default to inner_steps, so two_phase alone changes nothing.
        cfg = {"inner_schedule": "two_phase"}
        self.assertEqual([resolve(cfg, k, 77) for k in (0, 1, 5, 500)], [77] * 4)

    def test_hi_only_still_switches_down_to_inner_steps(self):
        cfg = {"inner_schedule": "two_phase", "inner_steps_hi": 200,
               "inner_switch_outer": 3}
        self.assertEqual([resolve(cfg, k, 100) for k in (0, 3, 4)], [200, 200, 100])


class TestSchedValidation(unittest.TestCase):
    """T-sched: malformed schedules fail fast rather than silently degrade."""

    def test_unknown_schedule_name(self):
        with self.assertRaises(ValueError):
            resolve({"inner_schedule": "zzz"}, 0, 40)

    def test_nonpositive_hi(self):
        with self.assertRaises(ValueError):
            resolve({"inner_schedule": "two_phase", "inner_steps_hi": 0}, 0, 40)

    def test_nonpositive_lo(self):
        with self.assertRaises(ValueError):
            resolve({"inner_schedule": "two_phase", "inner_steps_lo": -5}, 0, 40)

    def test_negative_switch(self):
        with self.assertRaises(ValueError):
            resolve({"inner_schedule": "two_phase", "inner_switch_outer": -1}, 0, 40)


class TestLegacyConst(unittest.TestCase):
    """T-legacy: the default path is indistinguishable from the old constant."""

    def test_missing_key_is_const(self):
        self.assertEqual([resolve({}, k, 40) for k in (0, 1, 19, 20, 999)], [40] * 5)

    def test_explicit_const(self):
        cfg = {"inner_schedule": "const"}
        self.assertEqual([resolve(cfg, k, 100) for k in (0, 19, 20, 999)], [100] * 4)

    def test_const_ignores_two_phase_keys(self):
        # Stray hi/lo/switch keys must not leak into the legacy path.
        cfg = {"inner_schedule": "const", "inner_steps_hi": 999,
               "inner_steps_lo": 1, "inner_switch_outer": 0}
        self.assertEqual([resolve(cfg, k, 100) for k in (0, 1, 50)], [100] * 3)

    def test_const_never_validates_two_phase_keys(self):
        # Legacy runs must not start failing because of nonsense in unused keys.
        cfg = {"inner_schedule": "const", "inner_steps_lo": -7}
        self.assertEqual(resolve(cfg, 0, 40), 40)

    def test_params_json_default_is_const(self):
        import json
        path = os.path.join(INSTALL_OR_SRC, "dreamplace", "params.json")
        alm = json.load(open(path))["alm"]["default"]
        self.assertEqual(alm.get("inner_schedule"), "const")


if __name__ == "__main__":
    unittest.main(verbosity=2)
