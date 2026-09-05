##
# @file   t_min_stop_rule_unittest.py
# @brief  Phase 8: guarded Moreau-radius floor and WA stop rule.
#         The "wa" rule is a WA-style consecutive-outer rule, not DREAMPlace's full stop semantics (no warm-up count, no max_density branch).
#

from __future__ import annotations

import hashlib
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
INSTALL_ROOT = os.path.join(INSTALL_OR_SRC, "install")
for _p in (HERE, INSTALL_ROOT, os.path.join(INSTALL_ROOT, "dreamplace")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dreamplace.ALMPlace as alp  # noqa: E402
import dreamplace.PlaceObjALM as pom  # noqa: E402


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


_SOURCE_INSTALL_PAIRS = (
    (os.path.join(INSTALL_ROOT, "dreamplace", "PlaceObjALM.py"),
     os.path.join(INSTALL_OR_SRC, "dreamplace", "PlaceObjALM.py")),
    (os.path.join(INSTALL_ROOT, "dreamplace", "ALMPlace.py"),
     os.path.join(INSTALL_OR_SRC, "dreamplace", "ALMPlace.py")),
)

for _install_path, _source_path in _SOURCE_INSTALL_PAIRS:
    if os.path.exists(_source_path) and os.path.exists(_install_path):
        if _sha256(_source_path) != _sha256(_install_path):
            raise RuntimeError(
                "%s is stale relative to %s -- run "
                "`cmake --build build --target install` and re-run this suite."
                % (_install_path, _source_path))


class _NS(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _RadiusStub(object):
    """Minimal receiver for rho_from_wa_gamma's guarded radius floor."""

    wa_gamma_t = staticmethod(pom.PlaceObjALM.wa_gamma_t)

    def __init__(self, t_min_rows):
        self.gamma_t_scale = 1.0
        self.t_min_rows = t_min_rows
        self.t_min_floor_logged = False
        self.placedb = _NS(row_height=1.0)
        self.bin_size_x = 0.5
        self.bin_size_y = 0.5
        self._current_outer = 3


class TestTMinRows(unittest.TestCase):
    def test_floor_raises_below_floor(self):
        stub = _RadiusStub(t_min_rows=2.0)
        rho, t = pom.PlaceObjALM.rho_from_wa_gamma(
            stub, overflow=0.1, rho_end=100.0, gamma=5.0)
        self.assertEqual(t, 2.0)
        self.assertEqual(rho, 0.5)
        self.assertTrue(stub.t_min_floor_logged)

    def test_floor_leaves_radius_above_floor(self):
        stub = _RadiusStub(t_min_rows=2.0)
        rho, t = pom.PlaceObjALM.rho_from_wa_gamma(
            stub, overflow=0.1, rho_end=100.0, gamma=30.0)
        self.assertAlmostEqual(t, 3.0)
        self.assertAlmostEqual(rho, 1.0 / 3.0)
        self.assertFalse(stub.t_min_floor_logged)

    def test_zero_floor_is_off(self):
        no_floor = _RadiusStub(t_min_rows=0.0)
        below_floor = _RadiusStub(t_min_rows=0.25)
        rho_zero, t_zero = pom.PlaceObjALM.rho_from_wa_gamma(
            no_floor, overflow=0.1, rho_end=100.0, gamma=5.0)
        rho_below, t_below = pom.PlaceObjALM.rho_from_wa_gamma(
            below_floor, overflow=0.1, rho_end=100.0, gamma=5.0)
        unfloored_t = max(
            no_floor.gamma_t_scale * no_floor.wa_gamma_t(
                0.1, 5.0, no_floor.bin_size_x, no_floor.bin_size_y),
            1.0 / 100.0, 1e-12)
        self.assertEqual(t_zero, t_below)
        self.assertEqual(rho_zero, rho_below)
        self.assertEqual(t_zero, unfloored_t)
        self.assertEqual(rho_zero, 1.0 / unfloored_t)
        self.assertFalse(no_floor.t_min_floor_logged)
        self.assertFalse(below_floor.t_min_floor_logged)

    def test_missing_floor_attributes_match_zero_floor(self):
        missing_floor_attrs = _RadiusStub(t_min_rows=0.0)
        del missing_floor_attrs.t_min_rows
        del missing_floor_attrs.t_min_floor_logged
        zero_floor = _RadiusStub(t_min_rows=0.0)
        self.assertEqual(
            pom.PlaceObjALM.rho_from_wa_gamma(
                missing_floor_attrs, overflow=0.1, rho_end=100.0, gamma=5.0),
            pom.PlaceObjALM.rho_from_wa_gamma(
                zero_floor, overflow=0.1, rho_end=100.0, gamma=5.0))


def _init_raise(alm):
    obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
    params = _NS(alm=alm, enable_fillers=1)
    placedb = _NS(num_filler_nodes=4, regions=[])
    pom.PlaceObjALM.__init__(obj, params, placedb, None, None)


class TestKeyValidation(unittest.TestCase):
    def test_negative_t_min_rows_raises(self):
        with self.assertRaisesRegex(ValueError, r"t_min_rows.*>= 0"):
            _init_raise({"t_min_rows": -1.0})

    def test_non_float_t_min_rows_raises(self):
        with self.assertRaisesRegex(ValueError, r"t_min_rows.*finite float"):
            _init_raise({"t_min_rows": "x"})

    def test_illegal_stop_rule_raises(self):
        with self.assertRaisesRegex(ValueError, r"stop_rule.*'first'.*'wa'"):
            _init_raise({"stop_rule": "bogus"})

    def test_t_min_rows_requires_gamma_gate(self):
        with self.assertRaisesRegex(ValueError, r"rho_overflow_gate"):
            _init_raise({
                "t_min_rows": 1.0,
                "density_model": "eplace",
                "rho_overflow_gate": "off",
            })

    def test_wa_requires_eplace(self):
        with self.assertRaisesRegex(ValueError, r"stop_rule.*density_model"):
            _init_raise({"stop_rule": "wa", "density_model": "phr"})

    def test_wa_rejects_tail_two_phase(self):
        with self.assertRaisesRegex(ValueError, r"stop_rule.*tail_two_phase"):
            _init_raise({
                "stop_rule": "wa",
                "density_model": "eplace",
                "tail_two_phase": "on",
            })


class TestStopRule(unittest.TestCase):
    def test_first_is_overflow_only(self):
        self.assertTrue(alp.alm_stop_ok("first", 0.1, 0.1, 1.0, float("inf")))
        self.assertFalse(alp.alm_stop_ok("first", 0.2, 0.1, 2.0, 1.0))

    def test_wa_needs_hpwl_to_rise_after_outer_zero(self):
        self.assertFalse(alp.alm_stop_ok("wa", 0.1, 0.1, 1.0, float("inf")))
        self.assertFalse(alp.alm_stop_ok("wa", 0.1, 0.1, 1.0, 1.0))
        self.assertFalse(alp.alm_stop_ok("wa", 0.2, 0.1, 2.0, 1.0))
        self.assertTrue(alp.alm_stop_ok("wa", 0.1, 0.1, 2.0, 1.0))


if __name__ == "__main__":
    unittest.main()
