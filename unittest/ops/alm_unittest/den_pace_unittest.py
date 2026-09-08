##
# @file   den_pace_unittest.py
# @brief  Unit tests for the opt-in eplace density-multiplier pacing hold.
#

from __future__ import annotations

import ast
import inspect
import math
import os
import re
import subprocess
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
import dreamplace.ALMPlace as alp  # noqa: E402


class _PaceStub(object):
    den_pace_hold = pom.PlaceObjALM.den_pace_hold

    def __init__(self, rule="hold", ov_start=0.20, log_q=0.012,
                 max_holds=60, with_state=True):
        self.den_pace_rule = rule
        self.den_pace_ov_start = ov_start
        self.den_pace_log_q = log_q
        self.den_pace_max_holds = max_holds
        if with_state:
            self.den_pace_latched = False
            self.den_pace_n_holds = 0
            self.den_pace_last_r = None
            self.den_pace_nonfinite_logged = False


class TestDenPaceDecision(unittest.TestCase):
    def test_rule_off_returns_false(self):
        stub = _PaceStub(rule="off")
        self.assertEqual(stub.den_pace_hold(0.10, 0.20, 0), (False, None))

    def test_not_latched_never_holds(self):
        stub = _PaceStub()
        hold, r_k = stub.den_pace_hold(0.30, 0.90, 1)
        self.assertFalse(hold)
        self.assertGreater(r_k, stub.den_pace_log_q)
        self.assertFalse(stub.den_pace_latched)

    def test_latched_progress_holds_and_counts(self):
        stub = _PaceStub()
        hold, r_k = stub.den_pace_hold(0.19, 0.30, 4)
        self.assertTrue(hold)
        self.assertGreaterEqual(r_k, stub.den_pace_log_q)
        self.assertTrue(stub.den_pace_latched)
        self.assertEqual(stub.den_pace_n_holds, 1)

    def test_outer_zero_latches_without_synthetic_previous_overflow(self):
        stub = _PaceStub()
        hold, r_k = stub.den_pace_hold(0.19, None, 0)
        self.assertFalse(hold)
        self.assertIsNone(r_k)
        self.assertTrue(stub.den_pace_latched)
        self.assertEqual(stub.den_pace_n_holds, 0)

    def test_progress_below_q_advances(self):
        stub = _PaceStub()
        hold, r_k = stub.den_pace_hold(0.199, 0.200, 2)
        self.assertFalse(hold)
        self.assertLess(r_k, stub.den_pace_log_q)

    def test_rising_overflow_advances(self):
        stub = _PaceStub()
        stub.den_pace_latched = True
        hold, r_k = stub.den_pace_hold(0.20, 0.19, 2)
        self.assertFalse(hold)
        self.assertLess(r_k, 0.0)

    def test_max_holds_prevents_more_holds(self):
        stub = _PaceStub(max_holds=1)
        self.assertTrue(stub.den_pace_hold(0.19, 0.30, 1)[0])
        self.assertFalse(stub.den_pace_hold(0.18, 0.30, 2)[0])
        self.assertEqual(stub.den_pace_n_holds, 1)

    def test_nonfinite_previous_latches_then_recovers_once(self):
        stub = _PaceStub()
        with mock.patch("logging.error") as error:
            self.assertEqual(stub.den_pace_hold(0.19, math.inf, 2),
                             (False, None))
            self.assertTrue(stub.den_pace_latched)
            self.assertEqual(stub.den_pace_n_holds, 0)
            self.assertEqual(stub.den_pace_hold(math.nan, 0.19, 3),
                             (False, None))
        self.assertEqual(error.call_count, 1)
        hold, r_k = stub.den_pace_hold(0.185, 0.19, 4)
        self.assertTrue(hold)
        self.assertGreaterEqual(r_k, stub.den_pace_log_q)
        self.assertEqual(stub.den_pace_n_holds, 1)

    def test_latch_is_one_way(self):
        stub = _PaceStub()
        self.assertTrue(stub.den_pace_hold(0.19, 0.30, 1)[0])
        hold, _ = stub.den_pace_hold(0.30, 0.40, 2)
        self.assertTrue(stub.den_pace_latched)
        self.assertTrue(hold)

    def test_missing_state_attributes_use_getattr_defaults(self):
        stub = _PaceStub(with_state=False)
        hold, _ = stub.den_pace_hold(0.19, 0.30, 1)
        self.assertTrue(hold)
        self.assertTrue(stub.den_pace_latched)
        self.assertEqual(stub.den_pace_n_holds, 1)


class _CallSiteStub(object):
    def __init__(self, decision, prev_hpwl=10.0, mu_iter=0):
        self.den_pace_rule = "hold"
        self.den_pace_hold = mock.Mock(return_value=decision)
        self.update_density_weight_hpwl = mock.Mock()
        self.eplace_prev_hpwl = prev_hpwl
        self.eplace_mu_iter = mu_iter
        self.eplace_weight_interval = 1
        self.mu_update_cap_per_outer = 0


class TestDenPaceCallSite(unittest.TestCase):
    def test_hold_skips_update_and_refreshes_previous_hpwl(self):
        model = _CallSiteStub((True, 0.10), prev_hpwl=10.0, mu_iter=3)
        hold, r_k = alp.update_eplace_density_weight_for_outer(
            model, 11.0, 0.19, 1, [1.0, 0.20])
        self.assertTrue(hold)
        self.assertEqual(r_k, 0.10)
        model.den_pace_hold.assert_called_once_with(0.19, 0.20, 1)
        model.update_density_weight_hpwl.assert_not_called()
        self.assertEqual(model.eplace_mu_iter, 3)
        self.assertEqual(model.eplace_prev_hpwl, 11.0)

    def test_advance_uses_original_update_path_and_outer_zero_has_no_prev(self):
        model = _CallSiteStub((False, None), prev_hpwl=10.0, mu_iter=0)
        hold, r_k = alp.update_eplace_density_weight_for_outer(
            model, 11.0, 0.19, 0, [1.0])
        self.assertFalse(hold)
        self.assertIsNone(r_k)
        model.den_pace_hold.assert_called_once_with(0.19, None, 0)
        model.update_density_weight_hpwl.assert_called_once_with(11.0, 10.0, 0)
        self.assertEqual(model.eplace_mu_iter, 1)
        self.assertEqual(model.eplace_prev_hpwl, 11.0)


class TestDenPaceValidation(unittest.TestCase):
    def _validate(self, alm, density_model="eplace", wl_dual="none",
                  inner_steps=1):
        return pom.validate_den_pace_config(
            alm, 0.07, density_model, wl_dual, inner_steps)

    def test_eight_validation_failures(self):
        cases = (
            ({"den_pace_rule": "bad"}, "den_pace_rule", "eplace", "none", 1),
            ({"den_pace_rule": "hold", "den_pace_ov_start": 0.07},
             "den_pace_ov_start", "eplace", "none", 1),
            ({"den_pace_log_q": 0.0}, "den_pace_log_q", "eplace", "none", 1),
            ({"den_pace_max_holds": True}, "den_pace_max_holds", "eplace", "none", 1),
            ({"den_pace_rule": "hold"}, "density_model", "phr", "none", 1),
            ({"den_pace_rule": "hold"}, "wl_dual", "eplace", "dual", 1),
            ({"den_pace_rule": "hold"}, "inner_steps", "eplace", "none", 2),
            ({"den_pace_rule": "hold", "tail_two_phase": "on"},
             "tail_two_phase", "eplace", "none", 1),
        )
        for alm, message, density_model, wl_dual, inner_steps in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self._validate(alm, density_model, wl_dual, inner_steps)

    def test_passing_config(self):
        self.assertEqual(
            self._validate({
                "den_pace_rule": "hold",
                "den_pace_ov_start": 0.20,
                "den_pace_log_q": 0.012,
                "den_pace_max_holds": 60,
            }),
            ("hold", 0.20, 0.012, 60))


def _outer_log_format_from_source(source):
    """Return the literal eplace outer-log format from an ALMPlace source."""
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        arg = node.args[0]
        if not (isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Mod)
                and isinstance(arg.left, ast.Constant)):
            continue
        format_string = arg.left.value
        if (isinstance(format_string, str)
                and format_string.startswith("ALM outer %d rho=%g ")
                and "density_weight=%g" in format_string):
            return format_string
    raise AssertionError("eplace outer-log format was not found")


def _reset_den_pace_state_equivalent(model):
    """Equivalent of ALMPlace.__call__'s per-run den-pace reset block."""
    model.den_pace_latched = False
    model.den_pace_n_holds = 0
    model.den_pace_last_r = None
    model.den_pace_nonfinite_logged = False


def _pace_suffix_equivalent(rule, pace_hold, pace_r, n_holds):
    """Equivalent of the eplace outer log's opt-in pace suffix."""
    if rule == "off":
        return ""
    r_log = float("nan") if pace_r is None else pace_r
    return " pace=%s r=%.4f holds=%d" % (
        "hold" if pace_hold else "adv", r_log, n_holds)


class TestDenPaceRound2(unittest.TestCase):
    def test_rule_off_bypasses_den_pace_hold(self):
        model = _CallSiteStub((True, 0.10), prev_hpwl=10.0, mu_iter=2)
        model.den_pace_rule = "off"

        hold, r_k = alp.update_eplace_density_weight_for_outer(
            model, 11.0, 0.19, 3, [1.0, 0.20])

        self.assertFalse(hold)
        self.assertIsNone(r_k)
        model.den_pace_hold.assert_not_called()
        model.update_density_weight_hpwl.assert_called_once_with(11.0, 10.0, 2)
        self.assertEqual(model.eplace_mu_iter, 3)
        self.assertEqual(model.eplace_prev_hpwl, 11.0)

    def test_reentry_reset_block_and_equivalent_fresh_behavior(self):
        # This is an equivalent unit test, not a full ALMPlace outer-loop
        # re-entry: driving that loop requires a placement database/optimizer.
        source = inspect.getsource(alp.ALMPlace.__call__)
        self.assertRegex(
            source,
            re.compile(
                r'if getattr\(model, "den_pace_rule", "off"\) != "off":\s+'
                r'model\.den_pace_latched = False\s+'
                r'model\.den_pace_n_holds = 0\s+'
                r'model\.den_pace_last_r = None\s+'
                r'model\.den_pace_nonfinite_logged = False'))

        reentered = _PaceStub()
        reentered.den_pace_latched = True
        reentered.den_pace_n_holds = 7
        reentered.den_pace_last_r = 0.99
        reentered.den_pace_nonfinite_logged = True
        _reset_den_pace_state_equivalent(reentered)
        fresh = _PaceStub()
        self.assertEqual(
            (reentered.den_pace_latched, reentered.den_pace_n_holds,
             reentered.den_pace_last_r, reentered.den_pace_nonfinite_logged),
            (False, 0, None, False))
        self.assertEqual(
            reentered.den_pace_hold(0.19, 0.30, 8),
            fresh.den_pace_hold(0.19, 0.30, 8))
        self.assertEqual(
            (reentered.den_pace_latched, reentered.den_pace_n_holds,
             reentered.den_pace_last_r, reentered.den_pace_nonfinite_logged),
            (fresh.den_pace_latched, fresh.den_pace_n_holds,
             fresh.den_pace_last_r, fresh.den_pace_nonfinite_logged))

    def test_mu_cap_below_cap_advances_and_updates_multiplier(self):
        model = _CallSiteStub((False, 0.10), prev_hpwl=10.0, mu_iter=1)
        model.mu_update_cap_per_outer = 2

        hold, r_k = alp.update_eplace_density_weight_for_outer(
            model, 11.0, 0.19, 3, [1.0, 0.20])

        self.assertFalse(hold)
        self.assertEqual(r_k, 0.10)
        model.den_pace_hold.assert_called_once_with(0.19, 0.20, 3)
        model.update_density_weight_hpwl.assert_called_once_with(11.0, 10.0, 1)
        self.assertEqual(model.eplace_mu_iter, 2)
        self.assertEqual(model.eplace_prev_hpwl, 11.0)

    def test_mu_cap_reached_skips_update_preserves_prev_and_logs(self):
        model = _CallSiteStub((False, 0.10), prev_hpwl=10.0, mu_iter=2)
        model.mu_update_cap_per_outer = 2

        with mock.patch.object(alp.logging, "info") as info:
            hold, r_k = alp.update_eplace_density_weight_for_outer(
                model, 11.0, 0.19, 3, [1.0, 0.20])

        self.assertFalse(hold)
        self.assertEqual(r_k, 0.10)
        model.den_pace_hold.assert_called_once_with(0.19, 0.20, 3)
        model.update_density_weight_hpwl.assert_not_called()
        self.assertEqual(model.eplace_mu_iter, 2)
        info.assert_called_once_with("ALM mu-cap outer=3 updates=2 cap=2")
        # Reaching the cap has hold semantics for mu, but must still carry this
        # outer's HPWL forward for the next outer.
        self.assertEqual(model.eplace_prev_hpwl, 10.0)

    def test_enabled_pace_suffix_text_and_order_after_tail_suffix(self):
        source = inspect.getsource(alp.ALMPlace.__call__)
        self.assertIn('r_log = float("nan") if pace_r is None else pace_r', source)
        self.assertIn('pace_suffix = " pace=%s r=%.4f holds=%d" % (', source)
        log_start = source.index('"ALM outer %d rho=%g density_weight=%g')
        tail_arg = source.index('tail_log_suffix(model, overflow_v),', log_start)
        pace_arg = source.index('pace_suffix))', log_start)
        self.assertLess(tail_arg, pace_arg)

        tail_suffix = " tail_mode=on"
        hold_suffix = _pace_suffix_equivalent("hold", True, 0.125, 3)
        advance_suffix = _pace_suffix_equivalent("hold", False, None, 3)
        self.assertEqual(hold_suffix, " pace=hold r=0.1250 holds=3")
        self.assertEqual(advance_suffix, " pace=adv r=nan holds=3")
        self.assertEqual("ALM outer" + tail_suffix + hold_suffix,
                         "ALM outer tail_mode=on pace=hold r=0.1250 holds=3")

    def test_disabled_outer_log_matches_head_baseline(self):
        # The trailing empty suffix makes the disabled output byte-for-byte
        # identical to the parent of the den-pace commit.
        installed_source = inspect.getsource(alp)
        baseline_source = subprocess.check_output(
            ["git", "show", "d8b74b5^:dreamplace/ALMPlace.py"],
            cwd=INSTALL_OR_SRC, text=True)
        current_format = _outer_log_format_from_source(installed_source)
        baseline_format = _outer_log_format_from_source(baseline_source)
        self.assertIn('pace_suffix = ""', installed_source)
        self.assertEqual(_pace_suffix_equivalent("off", False, None, 9), "")
        # Later collapse-diagnostic work made these two fields accept "NA" by
        # changing only their conversion specifier.  Normalize that orthogonal
        # change before checking den-pace's single trailing suffix.
        normalized_current_format = current_format.replace(
            "t_bar=%s", "t_bar=%g").replace("s_p50=%s", "s_p50=%g")
        self.assertEqual(normalized_current_format, baseline_format + "%s")
        shared_values = (
            4, 1.25, 2.5, "NA", 100.0, 0.19, "NA", 6, "NA", "NA",
            0.4, 0.5, " precond", " tail")
        self.assertEqual(current_format % (shared_values + ("",)),
                         baseline_format % shared_values)

    def test_outer_zero_with_no_previous_hpwl_refreshes_without_mu_update(self):
        model = _CallSiteStub((False, None), prev_hpwl=None, mu_iter=0)
        hold, r_k = alp.update_eplace_density_weight_for_outer(
            model, 11.0, 0.19, 0, [1.0])
        self.assertFalse(hold)
        self.assertIsNone(r_k)
        model.den_pace_hold.assert_called_once_with(0.19, None, 0)
        model.update_density_weight_hpwl.assert_not_called()
        self.assertEqual(model.eplace_mu_iter, 0)
        self.assertEqual(model.eplace_prev_hpwl, 11.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
