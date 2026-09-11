##
# @file   wl_dual_unittest.py
# @brief  Dual-free Moreau homotopy configuration and gamma schedule tests.
#

from __future__ import annotations

import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
INSTALL_ROOT = os.path.join(INSTALL_OR_SRC, "install")
for _p in (HERE, INSTALL_ROOT, os.path.join(INSTALL_ROOT, "dreamplace")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dreamplace.PlaceObjALM as pom  # noqa: E402


validate = pom.validate_wl_dual_config


class _NS(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _init_until_guard(alm):
    obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
    params = _NS(alm=alm)
    pom.PlaceObjALM.__init__(obj, params, None, None, None)


class TestWlDualGuards(unittest.TestCase):
    def test_default_is_none(self):
        self.assertEqual(validate({}), "none")

    def test_bad_enum_raises(self):
        with self.assertRaisesRegex(ValueError, r"alm\.wl_dual.*alm.*none"):
            validate({"wl_dual": "off"})

    def test_lambda_gate_raises(self):
        with self.assertRaisesRegex(ValueError, r"lambda_overflow_gate"):
            validate({"wl_dual": "none", "inner_steps": 1,
                      "lambda_overflow_gate": "rising"})

    def test_inner_steps_raises(self):
        with self.assertRaisesRegex(ValueError, r"inner_steps"):
            validate({"wl_dual": "none", "inner_steps": 2})

    def test_inner_steps_max_raises(self):
        with self.assertRaisesRegex(ValueError, r"inner_steps_max"):
            validate({"wl_dual": "none", "inner_steps": 1,
                      "inner_steps_max": 2})

    def test_two_phase_hi_or_lo_raises(self):
        for extra in ({"inner_steps_hi": 2}, {"inner_steps_lo": 2}):
            with self.subTest(extra=extra), self.assertRaisesRegex(
                    ValueError, r"inner_steps_hi/inner_steps_lo"):
                validate(dict({"wl_dual": "none", "inner_steps": 1,
                               "inner_schedule": "two_phase"}, **extra))

    def test_lambda_reading_rho_gates_raise(self):
        for gate in ("rising", "parity", "gamma_inner"):
            with self.subTest(gate=gate), self.assertRaisesRegex(
                    ValueError, r"rho_overflow_gate"):
                validate({"wl_dual": "none", "inner_steps": 1,
                          "rho_overflow_gate": gate})

    def test_legal_rho_gates(self):
        for gate in ("off", "ov", "delta", "gamma"):
            with self.subTest(gate=gate):
                self.assertEqual(
                    validate({"wl_dual": "none", "inner_steps": 1,
                              "rho_overflow_gate": gate}), "none")

    def test_none_rejects_inner_tail_cadence(self):
        with self.assertRaisesRegex(ValueError, r"tail_gamma_cadence"):
            validate({"wl_dual": "none", "inner_steps": 1,
                      "tail_gamma_cadence": "inner"})

    def test_none_allows_outer_tail_cadence(self):
        self.assertEqual(
            validate({"wl_dual": "none", "inner_steps": 1,
                      "tail_gamma_cadence": "outer"}), "none")

    def test_safe_two_phase_schedule_is_legal(self):
        cfg = {"wl_dual": "none", "inner_steps": 1,
               "inner_steps_max": 1, "inner_schedule": "two_phase",
               "inner_steps_hi": 1, "inner_steps_lo": 1}
        self.assertEqual(validate(cfg), "none")

class TestNewKeyValidation(unittest.TestCase):
    def test_bad_gamma_source_raises(self):
        with self.assertRaisesRegex(ValueError, r"alm\.gamma_source"):
            _init_until_guard({"gamma_source": "csv"})

    def test_bad_gamma_t_scale_raises(self):
        for value in (0.0, -1.0, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, r"alm\.gamma_t_scale"):
                _init_until_guard({"gamma_t_scale": value})

    def test_bad_p7_log_raises(self):
        with self.assertRaisesRegex(ValueError, r"alm\.p7_log"):
            _init_until_guard({"p7_log": 2})


class TestGammaSchedules(unittest.TestCase):
    @staticmethod
    def _model(scale=1.0, source="frozen_table"):
        model = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
        model.gamma_t_scale = scale
        model.gamma_source = source
        model.bin_size_x = 20.87
        model.bin_size_y = 20.87
        model.params = _NS(gamma=4.0)
        return model

    def test_rho_gamma_scale_halves_t(self):
        base = self._model(scale=1.0)
        half = self._model(scale=0.5)
        for overflow in (1.0, 0.5):
            with self.subTest(overflow=overflow):
                _rho1, t1 = base.rho_from_wa_gamma(
                    overflow, 1.0e12, 4.0)
                _rho_half, t_half = half.rho_from_wa_gamma(
                    overflow, 1.0e12, 4.0)
                self.assertAlmostEqual(t_half, 0.5 * t1, places=12)

    def test_rho_gamma_scale_respects_rho_end_floor(self):
        model = self._model(scale=0.5)
        model.bin_size_x = 1.0e-20
        model.bin_size_y = 1.0e-20
        rho_end = 1.0e6
        rho, t = model.rho_from_wa_gamma(0.07, rho_end, 4.0)
        self.assertEqual(t, 1.0 / rho_end)
        self.assertEqual(rho, rho_end)

    def test_analytic_tail_gamma(self):
        model = self._model(scale=0.5, source="analytic")
        for overflow in (0.9, 0.5, 0.15):
            with self.subTest(overflow=overflow):
                want = pom.PlaceObjALM.wa_gamma_t(
                    overflow, 4.0, model.bin_size_x, model.bin_size_y)
                self.assertEqual(
                    model.resolve_tail_gamma(overflow), want)


validate_finisher = pom.validate_wl_dual_finisher_config


def _finisher_ok(extra=None):
    cfg = {"wl_dual_finisher": "on", "wl_dual": "none",
           "density_model": "eplace", "inner_steps": 1}
    if extra:
        cfg.update(extra)
    return validate_finisher(cfg, cfg.get("wl_dual", "none"),
                             cfg.get("density_model", "eplace"),
                             cfg.get("tail_two_phase", "off"))


class _FinisherModel(object):
    def __init__(self, **kwargs):
        self.wl_dual_finisher = "on"
        self.wl_dual = "none"
        self.wl_dual_phase = 1
        self.tail_two_phase = "off"
        self.finish_hold_rho = "on"
        self.finish_hold_mu = "on"
        self.finish_abort_if_worse = "on"
        self.lam = torch.ones(4)
        self.rho_bar = torch.tensor([0.25])
        self.density_weight = torch.tensor([1.5])
        self.eplace_prev_hpwl = 100.0
        self.eplace_mu_iter = 3
        self.last_d = torch.tensor([0.2, -0.1, 0.0, 0.05])
        self.rho_held = False
        self.mu_held = False
        self.rho_bar_writes = 0
        self.__dict__.update(kwargs)

    def set_rho_bar(self, rho_bar):
        if getattr(self, "rho_held", False):
            return
        self.rho_bar_writes += 1
        if torch.is_tensor(rho_bar) and torch.is_tensor(self.rho_bar):
            self.rho_bar.copy_(rho_bar)
        else:
            self.rho_bar = rho_bar


class _Opt(object):
    def __init__(self):
        self.param_groups = [{
            "lr": 0.01,
            "u_k": [torch.tensor([1.0, 2.0])],
            "v_k": [torch.tensor([3.0, 4.0])],
            "g_k": [],
            "obj_k": [],
            "a_k": [],
            "alpha_k": [],
            "v_k_1": [],
            "g_k_1": [],
            "obj_k_1": [],
            "v_kp1": [None],
        }]


class TestWlDualFinisherGuards(unittest.TestCase):
    def test_default_is_off(self):
        mode, outers, inner, r1_tol, hold_rho, hold_mu, abort, plateau, eps = (
            validate_finisher({}, "none", "eplace", "off"))
        self.assertEqual(mode, "off")
        self.assertEqual(outers, 30)
        self.assertEqual(inner, 1)
        self.assertEqual(r1_tol, 0.3)
        self.assertEqual(hold_rho, "on")
        self.assertEqual(hold_mu, "on")
        self.assertEqual(abort, "on")
        self.assertEqual(plateau, 3)
        self.assertEqual(eps, 0.005)

    def test_on_with_startup_none_is_legal(self):
        mode = _finisher_ok()[0]
        self.assertEqual(mode, "on")

    def test_on_rejects_startup_alm(self):
        with self.assertRaisesRegex(ValueError, r"wl_dual='none'"):
            validate_finisher(
                {"wl_dual_finisher": "on"}, "alm", "eplace", "off")

    def test_on_rejects_tail_two_phase(self):
        with self.assertRaisesRegex(ValueError, r"tail_two_phase"):
            validate_finisher(
                {"wl_dual_finisher": "on"}, "none", "eplace", "on")

    def test_on_rejects_phr(self):
        with self.assertRaisesRegex(ValueError, r"density_model"):
            validate_finisher(
                {"wl_dual_finisher": "on"}, "none", "phr", "off")

    def test_bad_enum_raises(self):
        with self.assertRaisesRegex(ValueError, r"wl_dual_finisher"):
            validate_finisher(
                {"wl_dual_finisher": "maybe"}, "none", "eplace", "off")

    def test_none_inner_steps_still_forced(self):
        with self.assertRaisesRegex(ValueError, r"inner_steps"):
            validate({"wl_dual": "none", "inner_steps": 2,
                      "wl_dual_finisher": "on"})


class TestWlDualFinisherPolicy(unittest.TestCase):
    def test_should_enter_false_when_off(self):
        model = _FinisherModel(wl_dual_finisher="off")
        self.assertFalse(pom.should_enter_wl_dual_finisher(model, True))

    def test_should_enter_false_when_two_phase(self):
        model = _FinisherModel(tail_two_phase="on")
        self.assertFalse(pom.should_enter_wl_dual_finisher(model, True))

    def test_should_enter_false_when_not_semantic(self):
        model = _FinisherModel()
        self.assertFalse(pom.should_enter_wl_dual_finisher(model, False))

    def test_should_enter_true_at_gate(self):
        model = _FinisherModel()
        self.assertTrue(pom.should_enter_wl_dual_finisher(model, True))

    def test_should_enter_false_after_phase2(self):
        model = _FinisherModel(wl_dual_phase=2, wl_dual="alm")
        self.assertFalse(pom.should_enter_wl_dual_finisher(model, True))

    def test_stop_overflow_abort(self):
        action, reason = pom.finisher_stop_decision(
            0.08, 0.07, 0.005, 0, 3, 1.0, 1.0, 0.3, 1, 30)
        self.assertEqual((action, reason), ("rollback", "overflow_abort"))

    def test_stop_budget(self):
        action, reason = pom.finisher_stop_decision(
            0.07, 0.07, 0.005, 0, 3, 1.0, 1.0, 0.3, 30, 30)
        self.assertEqual((action, reason), ("stop", "finish_budget"))

    def test_stop_r1(self):
        action, reason = pom.finisher_stop_decision(
            0.06, 0.07, 0.005, 0, 3, 0.2, 1.0, 0.3, 4, 30)
        self.assertEqual((action, reason), ("stop", "finish_r1"))

    def test_stop_plateau(self):
        action, reason = pom.finisher_stop_decision(
            0.06, 0.07, 0.005, 3, 3, 1.0, 1.0, 0.3, 4, 30)
        self.assertEqual((action, reason), ("stop", "finish_hpwl_plateau"))

    def test_continue_inside_budget(self):
        action, reason = pom.finisher_stop_decision(
            0.06, 0.07, 0.005, 1, 3, 0.8, 1.0, 0.3, 4, 30)
        self.assertEqual((action, reason), ("continue", ""))


class TestWlDualFinisherEnterRollback(unittest.TestCase):
    def test_enter_opens_alm_and_holds(self):
        model = _FinisherModel()
        phase = pom.PlaceObjALM.enter_wl_dual_finisher(model)
        self.assertEqual(phase, 2)
        self.assertEqual(model.wl_dual, "alm")
        self.assertEqual(model.wl_dual_phase, 2)
        self.assertTrue(model.rho_held)
        self.assertTrue(model.mu_held)
        self.assertEqual(float(model.lam.abs().sum()), 0.0)

    def test_enter_does_not_require_tail_phase2(self):
        model = _FinisherModel()
        # A remelt helper must not be invoked.  The stub has no
        # enter_tail_phase2; if the finisher called it, this would throw.
        pom.PlaceObjALM.enter_wl_dual_finisher(model)
        self.assertFalse(hasattr(model, "enter_tail_phase2"))

    def test_enter_rejects_when_off(self):
        model = _FinisherModel(wl_dual_finisher="off")
        with self.assertRaisesRegex(RuntimeError, r"wl_dual_finisher"):
            pom.PlaceObjALM.enter_wl_dual_finisher(model)

    def test_set_rho_bar_held_is_noop(self):
        model = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
        model.rho_held = True
        model.rho_bar = torch.tensor([0.25])
        model._rebuild_calls = 0

        def _rebuild():
            model._rebuild_calls += 1

        model._rebuild_rho_net = _rebuild
        pom.PlaceObjALM.set_rho_bar(model, 1.0)
        self.assertEqual(float(model.rho_bar), 0.25)
        self.assertEqual(model._rebuild_calls, 0)

    def test_density_weight_held_is_noop(self):
        model = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
        model.mu_held = True
        model.den_law = "eplace"
        model.density_weight = torch.tensor([2.0])
        out = pom.PlaceObjALM.update_density_weight_hpwl(
            model, 10.0, 9.0, 0)
        self.assertIsNone(out)
        self.assertEqual(float(model.density_weight), 2.0)

    def test_rollback_restores_none_and_pos(self):
        import ALMPlace as ap

        model = _FinisherModel()
        pos = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        opt = _Opt()
        snap = ap.capture_placement_snapshot(
            model, pos, opt, rho=0.083, hpwl=1.0e7, overflow_v=0.069)
        pom.PlaceObjALM.enter_wl_dual_finisher(model)
        pos.data.add_(1.0)
        model.lam.fill_(3.0)
        model.density_weight.fill_(9.0)
        rho, hpwl, ov = ap.rollback_to_phase1_snapshot(
            model, pos, opt, snap)
        self.assertEqual(model.wl_dual, "none")
        self.assertEqual(model.wl_dual_phase, 1)
        self.assertFalse(model.rho_held)
        self.assertFalse(model.mu_held)
        self.assertTrue(torch.allclose(pos.data, torch.tensor(
            [1.0, 2.0, 3.0, 4.0])))
        self.assertTrue(torch.allclose(model.lam, torch.ones(4)))
        self.assertAlmostEqual(hpwl, 1.0e7)
        self.assertAlmostEqual(ov, 0.069)
        self.assertAlmostEqual(rho, 0.083)
        self.assertTrue(torch.allclose(
            opt.param_groups[0]["v_k"][0], torch.tensor([3.0, 4.0])))

    def test_choose_exit_keeps_better_finisher(self):
        import ALMPlace as ap

        model = _FinisherModel()
        pos = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
        phase1 = {
            "pos": torch.tensor([1.0, 1.0]),
            "lam": torch.zeros(4),
            "rho": 0.1,
            "rho_bar": torch.tensor([0.1]),
            "density_weight": torch.tensor([1.5]),
            "eplace_prev_hpwl": 10.0,
            "eplace_mu_iter": 1,
            "wl_dual": "none",
            "wl_dual_phase": 1,
            "rho_held": False,
            "mu_held": False,
            "hpwl": 100.0,
            "overflow": 0.07,
            "momentum": None,
            "lr": None,
        }
        best = dict(phase1)
        best["pos"] = torch.tensor([2.0, 2.0])
        best["hpwl"] = 95.0
        best["wl_dual"] = "alm"
        best["wl_dual_phase"] = 2
        best["rho_held"] = True
        best["mu_held"] = True
        best["lam"] = torch.tensor([0.1, 0.0, -0.1, 0.0])
        rho, hpwl, ov, rollback = ap.choose_finisher_exit(
            model, pos, None, phase1, best)
        self.assertEqual(rollback, 0)
        self.assertAlmostEqual(hpwl, 95.0)
        self.assertEqual(model.wl_dual, "alm")
        self.assertTrue(torch.allclose(pos.data, torch.tensor([2.0, 2.0])))

    def test_choose_exit_rolls_back_if_worse(self):
        import ALMPlace as ap

        model = _FinisherModel()
        pos = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
        phase1 = {
            "pos": torch.tensor([1.0, 1.0]),
            "lam": torch.zeros(4),
            "rho": 0.1,
            "rho_bar": torch.tensor([0.1]),
            "density_weight": torch.tensor([1.5]),
            "eplace_prev_hpwl": 10.0,
            "eplace_mu_iter": 1,
            "wl_dual": "none",
            "wl_dual_phase": 1,
            "rho_held": False,
            "mu_held": False,
            "hpwl": 100.0,
            "overflow": 0.07,
            "momentum": None,
            "lr": None,
        }
        best = dict(phase1)
        best["pos"] = torch.tensor([2.0, 2.0])
        best["hpwl"] = 101.0
        rho, hpwl, ov, rollback = ap.choose_finisher_exit(
            model, pos, None, phase1, best)
        self.assertEqual(rollback, 1)
        self.assertAlmostEqual(hpwl, 100.0)
        self.assertEqual(model.wl_dual, "none")
        self.assertTrue(torch.allclose(pos.data, torch.tensor([1.0, 1.0])))


class TestWlDualFinisherLoop(unittest.TestCase):
    def test_loop_improves_then_plateaus(self):
        used = 0
        plateau = 0
        prev = 100.0
        best = None
        actions = []
        for hpwl in (99.0, 98.0, 98.0, 98.0, 98.0):
            action, reason, used, plateau, prev, best, is_best = (
                pom.finisher_loop_step(
                    0.06, 0.07, 0.005, hpwl, prev, plateau, 3,
                    0.8, 1.0, 0.3, used, 30, best))
            actions.append((action, reason, is_best, plateau, used))
        self.assertEqual(actions[0][:2], ("continue", ""))
        self.assertTrue(actions[0][2])
        self.assertEqual(actions[1][:2], ("continue", ""))
        self.assertEqual(actions[-1][:2], ("stop", "finish_hpwl_plateau"))
        self.assertEqual(actions[-1][3], 3)
        self.assertAlmostEqual(best, 98.0)

    def test_loop_overflow_aborts(self):
        action, reason, used, plateau, prev, best, is_best = (
            pom.finisher_loop_step(
                0.08, 0.07, 0.005, 99.0, 100.0, 0, 3,
                0.8, 1.0, 0.3, 0, 30, 100.0))
        self.assertEqual((action, reason), ("rollback", "overflow_abort"))
        self.assertFalse(is_best)
        self.assertEqual(used, 1)

    def test_loop_r1_success(self):
        action, reason, used, plateau, prev, best, is_best = (
            pom.finisher_loop_step(
                0.06, 0.07, 0.005, 99.0, 100.0, 0, 3,
                0.2, 1.0, 0.3, 2, 30, 100.0))
        self.assertEqual((action, reason), ("stop", "finish_r1"))
        self.assertTrue(is_best)

    def test_summary_line(self):
        import ALMPlace as ap
        line = ap.format_finisher_summary(
            532, 12, 6.1e7, 0.069, 0, 1.2, 0.3, "finish_r1")
        self.assertIn("o1=532", line)
        self.assertIn("o2=12", line)
        self.assertIn("rollback=0", line)
        self.assertIn("reason=finish_r1", line)

    def test_exit_metric_matches_restored_hpwl(self):
        import ALMPlace as ap
        metric = ap.finisher_exit_metric(10, 1.23e7, 0.07, 1.1)
        self.assertAlmostEqual(float(metric.hpwl), 1.23e7)
        self.assertAlmostEqual(float(metric.overflow[0]), 0.07)
        self.assertAlmostEqual(float(metric.max_density[0]), 1.1)

    def test_apply_exit_appends_phase1_metric_on_abort(self):
        import ALMPlace as ap
        model = _FinisherModel()
        pos = torch.nn.Parameter(torch.tensor([9.0, 9.0]))
        phase1 = {
            "pos": torch.tensor([1.0, 1.0]),
            "lam": torch.zeros(4),
            "rho": 0.1,
            "rho_bar": torch.tensor([0.1]),
            "density_weight": torch.tensor([1.5]),
            "eplace_prev_hpwl": 10.0,
            "eplace_mu_iter": 1,
            "wl_dual": "none",
            "wl_dual_phase": 1,
            "rho_held": False,
            "mu_held": False,
            "hpwl": 100.0,
            "overflow": 0.069,
            "r1_max": 1.5,
            "momentum": None,
            "lr": None,
        }
        metrics = []
        rho, hpwl, ov, rollback, reason = ap.apply_finisher_exit(
            model, pos, None, phase1, None, metrics, 7,
            "overflow_abort", True, 4, 531, 1.5, 1.2)
        self.assertEqual(rollback, 1)
        self.assertEqual(reason, "overflow_abort")
        self.assertEqual(len(metrics), 1)
        self.assertAlmostEqual(float(metrics[-1].hpwl), 100.0)
        self.assertAlmostEqual(hpwl, 100.0)
        self.assertTrue(torch.allclose(pos.data, torch.tensor([1.0, 1.0])))
        self.assertEqual(model.wl_dual, "none")


if __name__ == "__main__":
    unittest.main()


