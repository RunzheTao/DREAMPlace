##
# @file   wl_dual_unittest.py
# @brief  Dual-free Moreau homotopy configuration and gamma schedule tests.
#

from __future__ import annotations

import os
import sys
import unittest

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


if __name__ == "__main__":
    unittest.main()
