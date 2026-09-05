##
# @file   eplace_precond_unittest.py
# @brief  Phase 8: eplace_precond="wa" legal-value bracket and key validation.
#

from __future__ import annotations

import hashlib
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


# F3: `pom` above resolves to the *install* copy of PlaceObjALM.py (the
# source-tree copy cannot import standalone -- it has no compiled C++
# extensions under dreamplace/ops/*/, only install/dreamplace/ops/*/ does).
# So instead of asserting pom.__file__ is in the source tree, assert the
# install copy this suite actually ran against is byte-identical to the
# source copy, using the same HERE-relative navigation the import above
# already depends on (unittest/ops/alm_unittest/ -> ../../../dreamplace),
# so the check is tied to wherever this file itself is standing, exactly
# like the import is.
def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


_SRC_PLACEOBJALM = os.path.join(INSTALL_OR_SRC, "dreamplace", "PlaceObjALM.py")
_INSTALL_PLACEOBJALM = os.path.join(INSTALL_ROOT, "dreamplace", "PlaceObjALM.py")

if os.path.exists(_SRC_PLACEOBJALM) and os.path.exists(_INSTALL_PLACEOBJALM):
    if _sha256(_SRC_PLACEOBJALM) != _sha256(_INSTALL_PLACEOBJALM):
        raise RuntimeError(
            "%s is stale relative to %s -- run "
            "`cmake --build build --target install` and re-run this suite."
            % (_INSTALL_PLACEOBJALM, _SRC_PLACEOBJALM))


class _NS(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Stub(object):
    """Minimal receiver for PlaceObjALM.precondition_vector's eplace branch.

    pws_op mimics the real per-net pin-count bracket op as a fixed
    node x net matrix C times whatever weight vector it is called with, so
    a test can tell whether precondition_vector forwarded net_weights (wa,
    per F1) vs pws_weights() (rho_scaled/wa_like).
    """

    def __init__(self, eplace_precond, density_weight, rho_bar, C,
                 net_weights, per_net_rho, areas):
        self.density_model = "eplace"
        self.eplace_precond = eplace_precond
        self.density_weight = density_weight
        self.rho_bar = rho_bar
        self._C = C
        self.net_weights = net_weights
        self.per_net_rho = per_net_rho
        self.data_collections = _NS(node_areas=areas)

    def pws_op(self, w):
        return self._C @ w

    def pws_weights(self):
        if self.per_net_rho:
            return self.net_weights
        return torch.ones_like(self.net_weights)


# Fixed 4-node x 3-net pin-count matrix.  C @ ones == [2, 3, 6, 0], the
# round-1 hand-picked pws vector -- kept so the per_net_rho=1/unit-weights
# case below reproduces the original numbers exactly.
_C = torch.tensor([[1.0, 1.0, 0.0],
                    [1.0, 1.0, 1.0],
                    [2.0, 2.0, 2.0],
                    [0.0, 0.0, 0.0]], dtype=torch.float64)
_AREAS = torch.tensor([60.0, 108.0, 300.0, 143.4], dtype=torch.float64)


class TestT1PrecondNumeric(unittest.TestCase):
    """T1: precondition_vector's three eplace_precond brackets, by hand formula.

    per_net_rho=1 with unit net_weights reproduces the original round-1
    numbers exactly (locks the P8-A0 8-shot GPU-config equivalence).
    per_net_rho=0 with non-unit net_weights checks that F1's wa branch uses
    net_weights directly (bypassing pws_weights()/per_net_rho) while
    rho_scaled/wa_like still go through pws_weights(), which per_net_rho=0
    forces to ones.
    """

    def _check(self, density_weight, rho_bar, net_weights_list, per_net_rho):
        net_weights = torch.tensor(net_weights_list, dtype=torch.float64)
        pws_weights = net_weights if per_net_rho else torch.ones_like(net_weights)
        pws_for_rs_wl = _C @ pws_weights
        pws_for_wa = _C @ net_weights

        stub_wa = _Stub("wa", density_weight, rho_bar, _C, net_weights,
                         per_net_rho, _AREAS)
        got_wa = pom.PlaceObjALM.precondition_vector(stub_wa)
        want_wa = (pws_for_wa + density_weight * _AREAS).clamp(min=1.0)
        self.assertTrue(torch.equal(got_wa, want_wa))

        stub_rs = _Stub("rho_scaled", density_weight, rho_bar, _C, net_weights,
                         per_net_rho, _AREAS)
        got_rs = pom.PlaceObjALM.precondition_vector(stub_rs)
        want_rs = (float(rho_bar) * pws_for_rs_wl +
                   density_weight * _AREAS).clamp(min=1.0)
        self.assertTrue(torch.equal(got_rs, want_rs))

        stub_wl = _Stub("wa_like", density_weight, rho_bar, _C, net_weights,
                         per_net_rho, _AREAS)
        got_wl = pom.PlaceObjALM.precondition_vector(stub_wl)
        want_wl = (pws_for_rs_wl + (density_weight / float(rho_bar)) *
                   _AREAS).clamp(min=1.0)
        self.assertTrue(torch.equal(got_wl, want_wl))

        return want_wa, want_rs, want_wl

    def test_early_scale_per_net_rho1_unit_weights_matches_hand_values(self):
        want_wa, want_rs, want_wl = self._check(
            1.54e-4, 0.0176, [1.0, 1.0, 1.0], per_net_rho=1)
        # SPEC: at this scale rho_scaled clamps flat -- all four rows == 1.0.
        self.assertTrue(torch.all(want_rs == 1.0))
        # SPEC: the filler row (pws=0, C's row 3 is all-zero) lands on the
        # wa clamp floor.
        self.assertEqual(float(want_wa[-1]), 1.0)

    def test_late_scale_per_net_rho1_unit_weights_matches_hand_values(self):
        self._check(0.0735, 0.1526, [1.0, 1.0, 1.0], per_net_rho=1)

    def test_early_scale_per_net_rho0_non_unit_weights_wa_uses_net_weights(self):
        want_wa, want_rs, want_wl = self._check(
            1.54e-4, 0.0176, [1.0, 2.0, 1.0], per_net_rho=0)
        net_weights = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64)
        pws_wa = _C @ net_weights
        pws_ones = _C @ torch.ones_like(net_weights)
        # F1: wa's pre-clamp bracket uses net_weights ([3,4,8,0]), which
        # differs from the ones-weighted bracket rho_scaled/wa_like use under
        # per_net_rho=0 ([2,3,6,0]).
        self.assertFalse(torch.equal(pws_wa, pws_ones))
        want_wa_if_it_used_ones = (pws_ones + 1.54e-4 * _AREAS).clamp(min=1.0)
        self.assertFalse(torch.equal(want_wa, want_wa_if_it_used_ones))
        # the filler row has 0 pins under either weighting -> still clamps to 1.
        self.assertEqual(float(want_wa[-1]), 1.0)

    def test_late_scale_per_net_rho0_non_unit_weights_wa_uses_net_weights(self):
        self._check(0.0735, 0.1526, [1.0, 2.0, 1.0], per_net_rho=0)


def _init_raise(alm, placedb=None, enable_fillers=1):
    """Same probe pattern as eplace_density_unittest.py's _init_raise: builds
    a bare PlaceObjALM via __new__ + explicit __init__ with a minimal alm
    dict/placedb, relying on an early ValueError guard firing before deeper
    code needs a fully-populated placedb."""
    obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
    params = _NS(alm=alm, enable_fillers=enable_fillers)
    db = placedb if placedb is not None else _NS(num_filler_nodes=4, regions=[])
    pom.PlaceObjALM.__init__(obj, params, db, None, None)


class TestT2KeyValidation(unittest.TestCase):
    """T2: runtime ValueError guards on alm.eplace_precond, via the
    _init_raise probe pattern reused from eplace_density_unittest.py."""

    def test_illegal_value_raises(self):
        with self.assertRaisesRegex(
                ValueError, r"'rho_scaled', 'wa_like', or 'wa'"):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "eplace_precond": "bogus"},
                        _NS(num_filler_nodes=4, regions=[]))

    def test_wa_requires_eplace(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "eplace_precond": "wa"})


if __name__ == "__main__":
    unittest.main()
