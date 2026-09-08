##
# @file   eplace_precond_unittest.py
# @brief  Phase 8: eplace_precond="wa" legal-value bracket and key validation.
#

from __future__ import annotations

import hashlib
import json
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
from dreamplace.ops.moreau_range_wirelength import (  # noqa: E402
    moreau_range_wirelength as mrw)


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
                ValueError, r"'rho_scaled', 'wa_like', 'wa', or 'moreau'"):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "eplace_precond": "bogus"},
                        _NS(num_filler_nodes=4, regions=[]))

    def test_wa_requires_eplace(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "eplace_precond": "wa"})

    def test_moreau_requires_eplace(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "eplace_precond": "moreau"})

    def test_moreau_requires_side_k_one(self):
        with self.assertRaisesRegex(ValueError, r"requires moreau_side_k=1"):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "eplace_precond": "moreau", "moreau_side_k": 2})

    def test_moreau_rejects_nonuniform_t_controls(self):
        cases = (
            ({"per_net_rho": 0}, r"requires per_net_rho=1"),
            ({"rho_net_scale": "degree"}, r"rho_net_scale='off'"),
            ({"rho_mid_h": 1.5}, r"requires rho_mid_h=1.0"),
        )
        for update, message in cases:
            with self.subTest(update=update):
                alm = {"density_mode": "A", "density_model": "eplace",
                       "eplace_precond": "moreau"}
                alm.update(update)
                with self.assertRaisesRegex(ValueError, message):
                    _init_raise(alm)

    def test_moreau_rejects_tail_wa(self):
        with self.assertRaisesRegex(
                ValueError, r"tail_mode='off'.*w_forward/rho"):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "eplace_precond": "moreau",
                         "tail_mode": "wa"})

    def test_moreau_rejects_tail_lse(self):
        with self.assertRaisesRegex(
                ValueError, r"tail_mode='off'.*w_forward/rho"):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "eplace_precond": "moreau",
                         "tail_mode": "lse"})

    def test_precond_scale_match_rejects_non_boolean_value(self):
        with self.assertRaisesRegex(
                ValueError, r"precond_scale_match must be 0 or 1"):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "precond_scale_match": 2},
                        _NS(num_filler_nodes=4, regions=[]))

    def test_params_json_adds_scale_match_without_changing_precond_default(self):
        with open(os.path.join(INSTALL_OR_SRC, "dreamplace", "params.json"),
                  "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.assertEqual(payload["alm"]["default"]["eplace_precond"],
                         "rho_scaled")
        self.assertEqual(payload["alm"]["default"]["precond_scale_match"], 1)


class TestT3ExactMoreauPinKappa(unittest.TestCase):
    @staticmethod
    def _run(x, tau, d_x):
        n = len(x)
        pin_pos = torch.tensor(x + [0.0] * n, dtype=torch.float64)
        residual = torch.tensor(d_x + [0.0] * n, dtype=torch.float64)
        lam = torch.zeros_like(pin_pos)
        flat_netpin = torch.arange(n, dtype=torch.int32)
        netpin_start = torch.tensor([0, n], dtype=torch.int32)
        net_weights = torch.ones(1, dtype=torch.float64)
        rho_net = torch.tensor([1.0 / tau], dtype=torch.float64)
        net_mask = torch.ones(1, dtype=torch.uint8)
        return pom.PlaceObjALM.moreau_pin_kappa(
            pin_pos, residual, lam, flat_netpin, netpin_start,
            net_weights, rho_net, net_mask)[0]

    def test_collapsed_net_includes_pin_at_mean(self):
        got = self._run([0.0, 1.0, 2.0], 2.0, [-1.0, 0.0, 1.0])
        want = torch.full((3,), 1.0 - 1.0 / 3.0, dtype=torch.float64)
        self.assertTrue(torch.equal(got, want))
        self.assertNotEqual(float(got[1]), 0.0)

    def test_noncollapsed_active_sides_and_internal_pin(self):
        got = self._run(
            [-10.0, -9.0, 0.0, 9.0, 10.0], 2.0,
            [-1.5, -0.5, 0.0, 0.5, 1.5])
        want = torch.tensor([0.5, 0.5, 0.0, 0.5, 0.5],
                            dtype=torch.float64)
        self.assertTrue(torch.equal(got, want))


class TestT4ExactMoreauEndToEnd(unittest.TestCase):
    @staticmethod
    def _kernel_case(x, lam_x, weight, rho, dtype, device,
                     y=None, lam_y=None):
        n = len(x)
        if y is None:
            y = x
        if lam_y is None:
            lam_y = lam_x
        pin_pos = torch.tensor(x + y, dtype=dtype, device=device)
        lam = torch.tensor(lam_x + lam_y, dtype=dtype, device=device)
        flat_netpin = torch.arange(n, dtype=torch.int32, device=device)
        netpin_start = torch.tensor([0, n], dtype=torch.int32, device=device)
        net_weights = torch.tensor([weight], dtype=dtype, device=device)
        rho_net = torch.tensor([rho], dtype=dtype, device=device)
        net_mask = torch.ones(1, dtype=torch.uint8, device=device)
        wl, residual = mrw.MoreauRangeWirelengthFunction.apply(
            pin_pos, lam, flat_netpin, netpin_start, rho_net,
            net_weights, net_mask, 1, 1)
        kappa = pom.PlaceObjALM.moreau_pin_kappa(
            pin_pos, residual, lam, flat_netpin, netpin_start,
            net_weights, rho_net, net_mask)
        return wl, residual, kappa, (flat_netpin, netpin_start,
                                     net_weights, rho_net, net_mask, lam,
                                     pin_pos)

    @staticmethod
    def _devices():
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        return devices

    def test_float32_large_coordinate_nonzero_lambda(self):
        for device in self._devices():
            with self.subTest(device=str(device)):
                _wl, d, kappa, _args = self._kernel_case(
                    [100000.0, 100000.0, 100000.0],
                    [0.0, 0.003, 0.0], 0.001, 1.0,
                    torch.float32, device)
                want_d = torch.tensor(
                    [-0.0005, 0.001, -0.0005] * 2,
                    dtype=torch.float32, device=device)
                want_kappa = torch.tensor(
                    [0.5, 0.0, 0.5], dtype=torch.float32, device=device)
                self.assertTrue(torch.allclose(d, want_d, rtol=0, atol=1e-9))
                self.assertTrue(torch.equal(kappa[0], want_kappa))
                self.assertTrue(torch.equal(kappa[1], want_kappa))

    def test_boundary_equality_nonunit_weight(self):
        for device in self._devices():
            with self.subTest(device=str(device)):
                _wl, d, kappa, _args = self._kernel_case(
                    [0.0, 1.0, 2.0], [0.5, 0.5, 0.5],
                    2.0, 2.0, torch.float32, device)
                centered = torch.tensor(
                    [-1.0, 0.0, 1.0] * 2,
                    dtype=torch.float32, device=device)
                want = 1.0 - 1.0 / torch.full(
                    (3,), 3.0, dtype=torch.float32, device=device)
                self.assertTrue(torch.equal(d, centered))
                self.assertTrue(torch.equal(kappa[0], want))
                self.assertTrue(torch.equal(kappa[1], want))

    def test_float32_boundary_a_noncollapsed_despite_centered_residual(self):
        x = [
            100000.15625, 99999.59375, 99999.859375,
            100000.453125, 100000.3359375,
        ]
        lam_x = [
            -4.57763671875e-05, 0.0004730224609375,
            -6.103515625e-05, 4.57763671875e-05,
            -0.000396728515625,
        ]
        for device in self._devices():
            with self.subTest(device=str(device)):
                _wl, d, kappa, args = self._kernel_case(
                    x, lam_x, 0.7058441042900085, 1.0,
                    torch.float32, device)
                (_flat_netpin, _netpin_start, _net_weights, rho_net,
                 _net_mask, lam, pin_pos) = args
                n = len(x)
                z = ((pin_pos[:n] - pin_pos[0]) +
                     lam[:n] / rho_net[0])
                mean = torch.zeros(
                    (), dtype=torch.float32, device=device)
                for i in range(n):
                    mean = mean + z[i]
                mean = mean / n

                # Discriminating witness only, never the branch oracle.
                self.assertTrue(torch.equal(d[:n], z - mean))
                want = 1.0 - 1.0 / torch.tensor(
                    [3.0, 2.0, 2.0, 3.0, 3.0],
                    dtype=torch.float32, device=device)
                self.assertTrue(torch.equal(kappa[0], want))
                self.assertTrue(torch.equal(kappa[1], want))

    def test_float32_boundary_b_collapsed_despite_reconstructed_span(self):
        x = [
            100077.671875, 99935.96875, 100027.84375,
            100077.171875, 100057.46875,
        ]
        lam_x = [
            -7.1767578125, -3.3408203125, -75.70703125,
            86.10546875, -39.525390625,
        ]
        for device in self._devices():
            with self.subTest(device=str(device)):
                _wl, d, kappa, args = self._kernel_case(
                    x, lam_x, 179.18026733398438, 1.0,
                    torch.float32, device)
                (_flat_netpin, _netpin_start, _net_weights, rho_net,
                 _net_mask, lam, pin_pos) = args
                n = len(x)
                z = ((pin_pos[:n] - pin_pos[0]) +
                     lam[:n] / rho_net[0])
                reconstructed = z - d[:n]

                # Discriminating witness only, never the branch oracle.
                self.assertGreater(
                    float(reconstructed.max() - reconstructed.min()), 0.0)
                want = torch.full(
                    (n,), 1.0 - 1.0 / 5.0,
                    dtype=torch.float32, device=device)
                self.assertTrue(torch.equal(kappa[0], want))
                self.assertTrue(torch.equal(kappa[1], want))

    def test_anisotropic_kernel_uses_direction_averaged_node_curvature(self):
        x = [0.0, 1.0, 2.0]
        y = [0.0, 10.0, 20.0]
        lam_axis = [0.0, 0.0, 0.0]
        for device in self._devices():
            with self.subTest(device=str(device)):
                _wl, d, kappa, args = self._kernel_case(
                    x, lam_axis, 6.0, 6.0, torch.float32, device,
                    y=y, lam_y=lam_axis)
                (flat_netpin, netpin_start, net_weights, rho_net,
                 net_mask, lam, pin_pos) = args
                n = len(x)
                net_of_flat = torch.zeros(
                    n, dtype=torch.int64, device=device)
                slot_of_flat = torch.arange(
                    n, dtype=torch.int64, device=device)
                stub = _NS(
                    lam=lam,
                    flat_netpin=flat_netpin,
                    netpin_start=netpin_start,
                    rho_net=rho_net,
                    net_mask=net_mask,
                    _moreau_net_of_flat=net_of_flat,
                    _moreau_slot_of_flat=slot_of_flat,
                    _moreau_node_of_flat=torch.arange(
                        n, dtype=torch.int64, device=device),
                    placedb=_NS(num_nodes=n),
                    moreau_pin_kappa=pom.PlaceObjALM.moreau_pin_kappa,
                )
                got = pom.PlaceObjALM.moreau_precond_n_eff(
                    stub, pin_pos, d, net_weights)

                want_kappa_x = torch.full(
                    (n,), 0.6666666269302368,
                    dtype=torch.float32, device=device)
                want_kappa_y = torch.zeros_like(want_kappa_x)
                want_axis_x = torch.full(
                    (n,), 3.999999761581421,
                    dtype=torch.float32, device=device)
                want_mean = torch.full(
                    (n,), 1.9999998807907104,
                    dtype=torch.float32, device=device)
                self.assertTrue(torch.equal(kappa[0], want_kappa_x))
                self.assertTrue(torch.equal(kappa[1], want_kappa_y))
                self.assertTrue(torch.equal(
                    kappa[0] * net_weights[0], want_axis_x))
                self.assertTrue(torch.equal(
                    kappa[1] * net_weights[0],
                    torch.zeros_like(want_axis_x)))
                self.assertTrue(torch.equal(got, want_mean))

    def test_dynamic_zero_weight_and_nonzero_weight(self):
        for device in self._devices():
            with self.subTest(device=str(device)):
                _wl, d, kappa, args = self._kernel_case(
                    [0.0, 0.003, 0.0], [0.0, 0.0, 0.0],
                    0.001, 1.0, torch.float32, device)
                self.assertTrue(bool((d != 0).any()))
                self.assertTrue(bool((kappa[0] != 0).any()))
                (flat_netpin, netpin_start, net_weights, rho_net, net_mask,
                 lam, pin_pos) = args
                zero_weights = torch.zeros_like(net_weights)
                _wl0, d0 = mrw.MoreauRangeWirelengthFunction.apply(
                    pin_pos, lam, flat_netpin, netpin_start, rho_net,
                    zero_weights, net_mask, 1, 1)
                kappa0 = pom.PlaceObjALM.moreau_pin_kappa(
                    pin_pos, d0, lam, flat_netpin, netpin_start,
                    zero_weights, rho_net, net_mask)
                self.assertTrue(torch.equal(d0, torch.zeros_like(d0)))
                self.assertTrue(torch.equal(
                    kappa0[0], torch.zeros_like(kappa0[0])))
                self.assertTrue(torch.equal(
                    kappa0[1], torch.zeros_like(kappa0[1])))

    def test_noncollapsed_two_pin_has_legal_zero_n_eff(self):
        for device in self._devices():
            with self.subTest(device=str(device)):
                _wl, d, kappa, _args = self._kernel_case(
                    [0.0, 2.0], [0.25, -0.25],
                    0.5, 1.0, torch.float32, device)
                self.assertTrue(bool((d != 0).any()))
                self.assertTrue(torch.equal(
                    kappa[0], torch.zeros_like(kappa[0])))
                self.assertTrue(torch.equal(
                    kappa[1], torch.zeros_like(kappa[1])))


class TestT5MoreauScaleMatch(unittest.TestCase):
    class _MoreauStub(object):
        def __init__(self, n_eff, n_pins):
            self.density_model = "eplace"
            self.eplace_precond = "moreau"
            self.placedb = _NS(num_movable_nodes=len(n_eff))
            self._cached_pws_net_weights = torch.tensor(
                n_pins, dtype=torch.float64)
            self.moreau_precond_scale = None
            self.density_weight = torch.tensor(0.0, dtype=torch.float64)
            self.data_collections = _NS(
                node_areas=torch.ones(len(n_eff), dtype=torch.float64))
            self._n_eff = torch.tensor(n_eff, dtype=torch.float64)

        def moreau_precond_n_eff(self, pin_pos, d, forward_net_weights):
            return self._n_eff

    def test_zero_n_eff_nodes_are_excluded_from_scale_mean(self):
        stub = self._MoreauStub([0.0, 2.0, 0.0], [10.0, 6.0, 14.0])
        got = pom.PlaceObjALM.precondition_vector(
            stub, pin_pos=torch.empty(0), d=torch.empty(0),
            forward_net_weights=torch.empty(0))
        self.assertEqual(stub.moreau_precond_scale, 3.0)
        self.assertTrue(torch.equal(
            got, torch.tensor([1.0, 6.0, 1.0], dtype=torch.float64)))

    def test_all_zero_n_eff_is_legal_and_clamped(self):
        stub = self._MoreauStub([0.0, 0.0], [3.0, 4.0])
        got = pom.PlaceObjALM.precondition_vector(
            stub, pin_pos=torch.empty(0), d=torch.empty(0),
            forward_net_weights=torch.empty(0))
        self.assertEqual(stub.moreau_precond_scale, 1.0)
        self.assertTrue(torch.equal(got, torch.ones(2, dtype=torch.float64)))


if __name__ == "__main__":
    unittest.main()
