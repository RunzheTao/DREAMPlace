##
# @file   eplace_density_unittest.py
# @brief  R16 T-E0..T-E4: phr default purity, eplace fail-fast, poison,
#         PHR-free objective + filler grads, RePlAce μ formula.
#

from __future__ import annotations

import json
import math
import os
import sys
import unittest

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for _p in (INSTALL_OR_SRC, os.path.join(INSTALL_OR_SRC, "dreamplace")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dreamplace.PlaceObjALM as pom  # noqa: E402
import dreamplace.ops.electric_potential.electric_potential as ep  # noqa: E402
# R18: the eps schedule and the rho law live on the outer loop, so the gun
# tests below drive ALMPlace's own methods (bare import, as ALMPlace itself
# uses bare imports for its siblings).
import ALMPlace  # noqa: E402


class _NS(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _PinPos(nn.Module):
    def __init__(self, num_nodes, pin_nodes):
        super(_PinPos, self).__init__()
        self.num_nodes = int(num_nodes)
        self.register_buffer(
            "pin_nodes", torch.as_tensor(pin_nodes, dtype=torch.long))

    def forward(self, pos):
        n = self.num_nodes
        idx = self.pin_nodes
        return torch.cat([pos[idx], pos[n + idx]], dim=0)


class _Pws(object):
    def __init__(self, num_nodes):
        self.num_nodes = int(num_nodes)

    def __call__(self, weights):
        return torch.ones(self.num_nodes, dtype=weights.dtype,
                          device=weights.device)


class _Data(object):
    def __init__(self, pos, node_size_x, node_size_y, net_weights, net_mask,
                 flat_netpin, netpin_start, target_density, sorted_node_map,
                 node2fence_region_map):
        self.pos = [pos]
        self.device = pos.device
        self.node_size_x = node_size_x
        self.node_size_y = node_size_y
        self.node_areas = node_size_x * node_size_y
        self.net_weights = net_weights
        self.net_mask_ignore_large_degrees = net_mask
        self.flat_net2pin_map = flat_netpin
        self.flat_net2pin_start_map = netpin_start
        self.target_density = target_density
        self.sorted_node_map = sorted_node_map
        self.movable_macro_mask = None
        self.node2fence_region_map = node2fence_region_map

    def bin_center_x_padded(self, placedb, padding, num_bins_x):
        bin_size_x = (placedb.xh - placedb.xl) / num_bins_x
        xl = placedb.xl - padding * bin_size_x
        n = int(num_bins_x) + 2 * int(padding)
        centers = xl + (np.arange(n, dtype=np.float64) + 0.5) * bin_size_x
        return torch.tensor(centers, dtype=self.pos[0].dtype, device=self.device)

    def bin_center_y_padded(self, placedb, padding, num_bins_y):
        bin_size_y = (placedb.yh - placedb.yl) / num_bins_y
        yl = placedb.yl - padding * bin_size_y
        n = int(num_bins_y) + 2 * int(padding)
        centers = yl + (np.arange(n, dtype=np.float64) + 0.5) * bin_size_y
        return torch.tensor(centers, dtype=self.pos[0].dtype, device=self.device)


class _PlaceDB(object):
    dtype = np.float32

    def __init__(self, num_movable=2, num_filler=2, num_bins=8):
        self.xl = 0.0
        self.yl = 0.0
        self.xh = 80.0
        self.yh = 80.0
        self.num_bins_x = int(num_bins)
        self.num_bins_y = int(num_bins)
        self.num_movable_nodes = int(num_movable)
        self.num_terminals = 0
        self.num_filler_nodes = int(num_filler)
        self.num_nodes = self.num_movable_nodes + self.num_terminals + self.num_filler_nodes
        self.regions = []
        self.node_size_x = np.full(self.num_nodes, 8.0, dtype=np.float32)
        self.node_size_y = np.full(self.num_nodes, 8.0, dtype=np.float32)

    def num_bins(self, l, h, bin_size):
        return int(np.ceil((h - l) / bin_size))

    def bin_centers(self, l, h, bin_size):
        n = self.num_bins(l, h, bin_size)
        centers = np.zeros(n, dtype=self.dtype)
        for i in range(n):
            lo = l + i * bin_size
            hi = min(lo + bin_size, h)
            centers[i] = 0.5 * (lo + hi)
        return centers


def _params(density_model="phr", **alm_extra):
    alm = {
        "density_mode": "A",
        "density_model": density_model,
        "freeze_terminals": 0,
    }
    alm.update(alm_extra)
    return _NS(
        alm=alm,
        deterministic_flag=1,
        target_density=1.0,
        enable_fillers=1,
        density_weight=8e-5,
        RePlAce_skip_energy_flag=0,
        RePlAce_ref_hpwl=350000,
        RePlAce_LOWER_PCOF=0.95,
        RePlAce_UPPER_PCOF=1.05,
        ignore_net_degree=100,
    )


def _build_toy(density_model="phr", nets=None, xs=None, ys=None, **alm_extra):
    placedb = _PlaceDB()
    n = placedb.num_nodes
    dtype = torch.float32
    if xs is None:
        xs = torch.tensor([12.0, 52.0, 28.0, 64.0], dtype=dtype)
    else:
        xs = torch.as_tensor(xs, dtype=dtype)
    if ys is None:
        ys = torch.tensor([16.0, 48.0, 36.0, 60.0], dtype=dtype)
    else:
        ys = torch.as_tensor(ys, dtype=dtype)
    pos = torch.cat([xs[:n], ys[:n]]).contiguous().requires_grad_(True)
    node_size_x = torch.tensor(placedb.node_size_x, dtype=dtype)
    node_size_y = torch.tensor(placedb.node_size_y, dtype=dtype)
    if nets is None:
        pin_nodes = [0, 1]
        n_nets = 1
        degrees = [2]
    else:
        pin_nodes = []
        degrees = []
        for net in nets:
            pin_nodes.extend(list(net))
            degrees.append(len(net))
        n_nets = len(nets)
    net_weights = torch.ones(n_nets, dtype=dtype)
    net_mask = torch.ones(n_nets, dtype=torch.uint8)
    flat_netpin = torch.arange(len(pin_nodes), dtype=torch.int32)
    starts = [0]
    for deg in degrees:
        starts.append(starts[-1] + deg)
    netpin_start = torch.tensor(starts, dtype=torch.int32)
    target_density = torch.tensor([1.0], dtype=dtype)
    sorted_node_map = torch.arange(placedb.num_movable_nodes, dtype=torch.int32)
    node2fence_region_map = torch.zeros(n, dtype=torch.int32)
    data = _Data(
        pos, node_size_x, node_size_y, net_weights, net_mask,
        flat_netpin, netpin_start, target_density, sorted_node_map,
        node2fence_region_map)
    ops = _NS(
        pin_pos_op=_PinPos(n, pin_nodes),
        pws_op=_Pws(n),
    )
    params = _params(density_model, **alm_extra)
    return pom.PlaceObjALM(params, placedb, data, ops)


def _init_raise(alm, placedb=None, enable_fillers=1):
    obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
    params = _NS(alm=alm, enable_fillers=enable_fillers)
    db = placedb if placedb is not None else _NS(num_filler_nodes=4, regions=[])
    pom.PlaceObjALM.__init__(obj, params, db, None, None)


class TestTE0DefaultEplace(unittest.TestCase):
    def test_params_json_default_eplace(self):
        path = os.path.join(INSTALL_OR_SRC, "dreamplace", "params.json")
        with open(path) as f:
            payload = json.load(f)
        self.assertEqual(payload["alm"]["default"]["density_model"], "eplace")
        self.assertEqual(payload["alm"]["default"]["wl_dual"], "none")
        self.assertEqual(payload["alm"]["default"]["inner_steps"], 1)
        self.assertEqual(payload["alm"]["default"]["inner_steps_max"], 1)
        self.assertEqual(payload["alm"]["default"]["outer_rounds"], 1600)
        self.assertEqual(payload["alm"]["default"]["eplace_weight_interval"], 0)
        self.assertEqual(payload["alm"]["default"]["rho_overflow_gate"], "off")
        self.assertEqual(payload["alm"]["default"]["lambda_overflow_gate"], "off")
        self.assertEqual(payload["alm"]["default"]["rho_net_scale"], "off")
        self.assertEqual(payload["alm"]["default"]["rho_net_scale_clip"], [0.2, 5.0])
        self.assertEqual(payload["alm"]["default"]["eplace_precond"], "rho_scaled")
        self.assertEqual(payload["alm"]["default"]["den_law"], "eplace")
        self.assertEqual(payload["alm"]["default"]["collapse_diag"], 0)

    def test_explicit_phr_has_no_eplace_op(self):
        model = _build_toy("phr")
        self.assertEqual(model.density_model, "phr")
        self.assertTrue(model.eplace_op is None)
        self.assertTrue(hasattr(model, "density_op"))

    def test_omitted_key_is_eplace(self):
        self.assertEqual(pom.PlaceObjALM._parse_density_model({}), "eplace")
        model = _build_toy("eplace")
        self.assertEqual(model.density_model, "eplace")
        self.assertEqual(model.den_law, "eplace")
        self.assertEqual(model.collapse_diag, 0)
        self.assertIsNotNone(model.eplace_op)


class TestTE1FailFast(unittest.TestCase):
    def test_illegal_density_model(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "wa"})

    def test_density_mode_bc(self):
        for mode in ("B", "C"):
            with self.assertRaises(NotImplementedError):
                _init_raise({"density_mode": mode, "density_model": "eplace"})

    def test_fail_fast_matrix(self):
        base = {"density_mode": "A", "density_model": "eplace"}
        db = _NS(num_filler_nodes=4, regions=[])
        cases = [
            dict(base, transport_mode="poisson_filler"),
            dict(base, cap_util_scale=0.5),
            dict(base, density_metric="box_avg"),
            dict(base, cap_anchor_mode="electric_delta_mov"),
            dict(base, constraint_kernel="electric_exact"),
        ]
        for alm in cases:
            with self.assertRaises(ValueError, msg="accepted %r" % (alm,)):
                _init_raise(alm, db)

        with self.assertRaises(ValueError):
            _init_raise(dict(base), db, enable_fillers=0)
        with self.assertRaises(ValueError):
            _init_raise(dict(base), _NS(num_filler_nodes=0, regions=[]))
        with self.assertRaises(ValueError):
            _init_raise(dict(base), _NS(num_filler_nodes=4, regions=[[0, 0, 1, 1]]))


class TestTE2PhrPoison(unittest.TestCase):
    def test_phr_does_not_touch_electric_potential(self):
        touched = []

        def poison(name):
            def _boom(*a, **k):
                touched.append(name)
                raise AssertionError("phr touched ElectricPotential.%s" % name)
            return _boom

        saved_init = ep.ElectricPotential.__init__
        saved_fwd = ep.ElectricPotential.forward
        ep.ElectricPotential.__init__ = poison("init")
        ep.ElectricPotential.forward = poison("forward")
        try:
            model = _build_toy("phr")
            self.assertIsNone(model.eplace_op)
            pos = model.data_collections.pos[0].detach().clone().requires_grad_(True)
            model.obj_and_grad_fn(pos)
            self.assertEqual(touched, [], "phr touched ElectricPotential: %r" % (touched,))
        finally:
            ep.ElectricPotential.__init__ = saved_init
            ep.ElectricPotential.forward = saved_fwd


class TestTE3EplaceObjective(unittest.TestCase):
    def test_obj_independent_of_phr_and_filler_grad(self):
        model = _build_toy("eplace")
        self.assertEqual(model.density_model, "eplace")
        self.assertIsNotNone(model.eplace_op)
        self.assertFalse(hasattr(model, "density_op"))
        self.assertGreater(int(model.placedb.num_filler_nodes), 0)
        self.assertEqual(int(model.overflow_op.num_filler_nodes), 0)
        self.assertEqual(int(model.eplace_op.num_filler_nodes),
                         int(model.placedb.num_filler_nodes))

        model.density_weight = torch.tensor(
            [1.0], dtype=model.data_collections.pos[0].dtype,
            device=model.data_collections.pos[0].device)
        pos = model.data_collections.pos[0].detach().clone().requires_grad_(True)
        obj1, grad = model.obj_and_grad_fn(pos)
        self.assertEqual(float(model.last_phr), 0.0)
        self.assertIsNone(model.last_g)
        n = model.placedb.num_nodes
        n_fill = model.placedb.num_filler_nodes
        fill_grad = torch.cat([
            pos.grad[n - n_fill:n],
            pos.grad[2 * n - n_fill:2 * n],
        ])
        self.assertFalse(bool(torch.all(fill_grad == 0)),
                         "filler segment gradient must be nonzero")

        saved_obj = float(obj1.detach())
        model.nu.fill_(3.14)
        model.set_sigma(2.7)
        pos2 = model.data_collections.pos[0].detach().clone().requires_grad_(True)
        obj2, _grad2 = model.obj_and_grad_fn(pos2)
        self.assertAlmostEqual(float(obj2.detach()), saved_obj, places=5)


class TestTE4MuFormula(unittest.TestCase):
    def _obj(self):
        obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
        obj.params = _NS(
            RePlAce_ref_hpwl=350000,
            RePlAce_LOWER_PCOF=0.95,
            RePlAce_UPPER_PCOF=1.05)
        obj.density_weight = torch.tensor([2.0], dtype=torch.float64)
        return obj

    def test_delta_hpwl_negative_branch(self):
        obj = self._obj()
        mu = obj.update_density_weight_hpwl(100.0, 250.0, 3)
        expected = 1.05 * np.maximum(np.power(0.9999, 3.0), 0.98)
        self.assertAlmostEqual(float(mu), float(expected), places=12)
        self.assertAlmostEqual(float(obj.density_weight), 2.0 * float(expected), places=12)

    def test_delta_hpwl_positive_branch(self):
        obj = self._obj()
        cur = torch.tensor(800000.0, dtype=torch.float64)
        prev = torch.tensor(100000.0, dtype=torch.float64)
        mu = obj.update_density_weight_hpwl(cur, prev, 3)
        delta = cur - prev
        expected = 1.05 * torch.pow(
            torch.tensor(1.05, dtype=torch.float64),
            -delta / 350000.0).clamp(min=0.95, max=1.05)
        self.assertAlmostEqual(float(mu), float(expected), places=12)
        self.assertAlmostEqual(float(obj.density_weight),
                               2.0 * float(expected), places=12)


class TestD1D2DensityLawAndCollapse(unittest.TestCase):
    def _obj(self, density_weight):
        obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
        obj.params = _NS(
            RePlAce_ref_hpwl=350000,
            RePlAce_LOWER_PCOF=0.95,
            RePlAce_UPPER_PCOF=1.05)
        obj.density_weight = torch.as_tensor(density_weight, dtype=torch.float64)
        obj.den_law = "eplace"
        obj.liao_density_d0 = None
        obj.liao_density_a_prev = None
        obj.last_e = None
        return obj

    @staticmethod
    def _old_eplace_mu(cur, prev, iteration):
        delta = cur - prev
        if delta < 0:
            return 1.05 * np.maximum(np.power(0.9999, float(iteration)), 0.98)
        return 1.05 * torch.pow(
            torch.tensor(1.05, dtype=torch.float64),
            torch.tensor(-delta / 350000.0, dtype=torch.float64)).clamp(
                min=0.95, max=1.05)

    def test_eplace_is_bitwise_the_preexisting_formula(self):
        for cur, prev, iteration in ((100.0, 250.0, 3),
                                     (800000.0, 100000.0, 3)):
            with self.subTest(cur=cur, prev=prev):
                obj = self._obj([2.0])
                expected_mu = self._old_eplace_mu(cur, prev, iteration)
                expected_weight = obj.density_weight.clone() * expected_mu
                actual_mu = obj.update_density_weight_hpwl(cur, prev, iteration)
                self.assertTrue(torch.equal(
                    torch.as_tensor(actual_mu, dtype=torch.float64),
                    torch.as_tensor(expected_mu, dtype=torch.float64)))
                self.assertTrue(torch.equal(obj.density_weight, expected_weight))

    def test_liao_matches_eq15_for_four_density_updates(self):
        obj = self._obj([100.0, 250.0])
        obj.den_law = "liao"
        densities = ([10.0, 20.0], [12.0, 25.0],
                     [8.0, 16.0], [15.0, 30.0])
        d0 = [float(v) for v in densities[0]]
        expected_lambda = [100.0, 250.0]
        expected_a = None
        for k, density in enumerate(densities):
            obj.update_density_weight_hpwl(
                1.0, 1.0, k,
                density_penalty=torch.tensor(density, dtype=torch.float64))
            if k == 0:
                expected_a = [0.01 * value for value in expected_lambda]
            else:
                expected_a = [
                    (1.02 - (1.02 - 1.01) /
                     (1.0 + math.log1p(2000.0 * dk / d0k))) * ak
                    for dk, d0k, ak in zip(density, d0, expected_a)]
            expected_lambda = [
                value + increment
                for value, increment in zip(expected_lambda, expected_a)]
            torch.testing.assert_close(
                obj.density_weight,
                torch.tensor(expected_lambda, dtype=torch.float64),
                rtol=0.0, atol=1e-12)

    def test_liao_allows_zero_after_positive_d0(self):
        initial = self._obj([100.0])
        initial.den_law = "liao"
        with self.assertRaisesRegex(ValueError, "initial density penalty"):
            initial.update_density_weight_hpwl(
                1.0, 1.0, 0,
                density_penalty=torch.tensor([0.0], dtype=torch.float64))

        obj = self._obj([100.0])
        obj.den_law = "liao"
        obj.update_density_weight_hpwl(
            1.0, 1.0, 0,
            density_penalty=torch.tensor([10.0], dtype=torch.float64))
        obj.update_density_weight_hpwl(
            1.0, 1.0, 1,
            density_penalty=torch.tensor([0.0], dtype=torch.float64))
        self.assertAlmostEqual(float(obj.density_weight), 102.01, places=12)

    def test_collapse_diag_stats_separates_net_and_pin_buckets(self):
        # The two axes together have valid degree-3/5 nets [3, 5, 3, 5].
        # Only the degree-5 net on x collapses: 1/4 nets but 5/16 pins.
        model = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
        model.netpin_start = torch.tensor([0, 2, 5, 10, 16], dtype=torch.int32)
        valid = torch.tensor([True, True, True, True])
        model.collapse_frac_stats = lambda pin_pos, d=None: {
            "collapse_frac": 3.0 / 8.0,
            "collapsed": [
                torch.tensor([True, False, True, False]),
                torch.tensor([False, False, False, True]),
            ],
            "valid": valid,
        }
        stats = model.collapse_diag_stats(None)
        expected = {
            "collapse_frac": 3.0 / 8.0,
            "collapse_pin_frac": 13.0 / 32.0,
            "collapse_deg2_net_frac": 1.0 / 2.0,
            "collapse_deg2_pin_frac": 1.0 / 2.0,
            "collapse_deg3_5_net_frac": 1.0 / 4.0,
            "collapse_deg3_5_pin_frac": 5.0 / 16.0,
            "collapse_deg6p_net_frac": 1.0 / 2.0,
            "collapse_deg6p_pin_frac": 1.0 / 2.0,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(stats[key], value, places=12)


class TestTE5WeightInterval(unittest.TestCase):
    def test_default_interval_zero(self):
        """0 means every Nesterov step on the eplace inner loop (WA Lλ)."""
        model = _build_toy("phr")
        self.assertEqual(model.eplace_weight_interval, 0)

    def test_negative_interval_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "eplace_weight_interval": -1})

    def test_interval_requires_eplace(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "eplace_weight_interval": 5})


class TestTE6RhoOverflowGate(unittest.TestCase):
    def test_phr_rising_raises(self):
        """phr + rho_overflow_gate=rising must fail even without eplace keys."""
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_overflow_gate": "rising"})

    def test_phr_gamma_raises(self):
        """phr + rho_overflow_gate=gamma must fail."""
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_overflow_gate": "gamma"})

    def test_illegal_value_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_overflow_gate": "always"})

    def test_eplace_illegal_value_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "rho_overflow_gate": "always"},
                        _NS(num_filler_nodes=4, regions=[]))

    def test_eplace_off_constructs(self):
        model = _build_toy("eplace", rho_overflow_gate="off")
        self.assertEqual(model.rho_overflow_gate, "off")

    def test_eplace_default_off(self):
        model = _build_toy("eplace")
        self.assertEqual(model.rho_overflow_gate, "off")

    def test_eplace_rising_stores(self):
        model = _build_toy("eplace", rho_overflow_gate="rising")
        self.assertEqual(model.rho_overflow_gate, "rising")

    def test_phr_parity_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_overflow_gate": "parity"})

    def test_eplace_parity_stores(self):
        model = _build_toy("eplace", rho_overflow_gate="parity")
        self.assertEqual(model.rho_overflow_gate, "parity")

    def test_eplace_gamma_stores(self):
        model = _build_toy("eplace", rho_overflow_gate="gamma")
        self.assertEqual(model.rho_overflow_gate, "gamma")

    def test_eplace_gamma_inner_stores(self):
        model = _build_toy("eplace", rho_overflow_gate="gamma_inner")
        self.assertEqual(model.rho_overflow_gate, "gamma_inner")

    def test_phr_ov_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_overflow_gate": "ov"})

    def test_eplace_ov_stores(self):
        model = _build_toy("eplace", rho_overflow_gate="ov")
        self.assertEqual(model.rho_overflow_gate, "ov")

    def test_phr_delta_raises(self):
        """phr + rho_overflow_gate=delta must fail."""
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_overflow_gate": "delta"})

    def test_eplace_delta_constructs(self):
        model = _build_toy("eplace", rho_overflow_gate="delta")
        self.assertEqual(model.rho_overflow_gate, "delta")

    def test_eplace_delta_rho_ov_end_raises(self):
        """delta + rho_ov_end > 0 must fail (requires-ov contract)."""
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "rho_overflow_gate": "delta", "rho_ov_end": 0.05},
                        _NS(num_filler_nodes=4, regions=[]))


class TestRhoFromOverflowProgress(unittest.TestCase):
    def test_endpoints(self):
        rho, p = pom.PlaceObjALM.rho_from_overflow_progress(
            0.98, 0.98, 0.07, 0.001, 0.4)
        self.assertAlmostEqual(p, 0.0, places=12)
        self.assertAlmostEqual(rho, 0.001, places=12)
        rho, p = pom.PlaceObjALM.rho_from_overflow_progress(
            0.07, 0.98, 0.07, 0.001, 0.4)
        self.assertAlmostEqual(p, 1.0, places=12)
        self.assertAlmostEqual(rho, 0.4, places=12)

    def test_midpoint_is_geometric(self):
        # p=0.5 => rho = sqrt(rho0 * rho_end)
        ov0, stop, r0, r1 = 1.0, 0.0, 0.01, 1.0
        ov = 0.5
        rho, p = pom.PlaceObjALM.rho_from_overflow_progress(
            ov, ov0, stop, r0, r1)
        self.assertAlmostEqual(p, 0.5, places=12)
        self.assertAlmostEqual(rho, math.sqrt(r0 * r1), places=12)

    def test_high_overflow_stays_soft(self):
        # ov still 0.91, ov0=0.98, stop=0.07 => p small, rho << rho_end
        rho, p = pom.PlaceObjALM.rho_from_overflow_progress(
            0.91, 0.98, 0.07, 0.001198, 0.409)
        self.assertLess(p, 0.15)
        self.assertLess(rho, 0.01)

    def test_clip_above_ov0_and_below_stop(self):
        rho, p = pom.PlaceObjALM.rho_from_overflow_progress(
            1.2, 0.98, 0.07, 0.001, 0.4)
        self.assertEqual(p, 0.0)
        self.assertAlmostEqual(rho, 0.001, places=12)
        rho, p = pom.PlaceObjALM.rho_from_overflow_progress(
            0.01, 0.98, 0.07, 0.001, 0.4)
        self.assertEqual(p, 1.0)
        self.assertAlmostEqual(rho, 0.4, places=12)


class TestTE8LambdaOverflowGate(unittest.TestCase):
    def test_phr_rising_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "lambda_overflow_gate": "rising"})

    def test_illegal_value_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "lambda_overflow_gate": "always"},
                        _NS(num_filler_nodes=4, regions=[]))

    def test_eplace_default_off(self):
        model = _build_toy("eplace")
        self.assertEqual(model.lambda_overflow_gate, "off")

    def test_eplace_rising_stores(self):
        model = _build_toy("eplace", lambda_overflow_gate="rising")
        self.assertEqual(model.lambda_overflow_gate, "rising")


class TestTE7WaGammaFormula(unittest.TestCase):
    def test_wa_gamma_t_high_overflow(self):
        # ov=1.0, gamma=4.0, bin_size_x=bin_size_y=20.87
        # base = 4.0 * (20.87 + 20.87) = 4 * 41.74 = 166.96
        # coef = 10^((1.0-0.1)*20/9 - 1) = 10^(2-1) = 10
        # t = 166.96 * 10 = 1669.6
        import math as _math
        t = pom.PlaceObjALM.wa_gamma_t(1.0, 4.0, 20.87, 20.87)
        self.assertAlmostEqual(t, 1669.6, places=1)

    def test_wa_gamma_t_at_target(self):
        # ov=0.1: coef = 10^(0-1) = 0.1
        # t = base * 0.1
        import math as _math
        base = 4.0 * (20.87 + 20.87)
        t = pom.PlaceObjALM.wa_gamma_t(0.1, 4.0, 20.87, 20.87)
        self.assertAlmostEqual(t, base * 0.1, places=3)

    def test_rho_from_wa_gamma_clamps_to_rho_end(self):
        """When t < t_end, rho must be clamped to rho_end."""
        model = _build_toy("eplace", rho_overflow_gate="gamma")
        rho_end = 1.0 / 1.0  # t_end = 1.0 => rho_end = 1.0
        # At overflow=0.0 gamma=4.0 bin_size small, t could be tiny;
        # but clamped => rho should not exceed rho_end
        rho, t = model.rho_from_wa_gamma(0.0, rho_end, 4.0)
        self.assertLessEqual(rho, rho_end * (1.0 + 1e-9))

    def test_rho_from_wa_gamma_high_overflow(self):
        """High overflow => large t => small rho."""
        model = _build_toy("eplace", rho_overflow_gate="gamma")
        rho_end = 1.0 / 1.0
        # Use real bin sizes from model
        rho, t = model.rho_from_wa_gamma(1.0, rho_end, 4.0)
        # t = wa_gamma_t(1.0, 4.0, bin_x, bin_y); rho = 1/t
        t_expected = pom.PlaceObjALM.wa_gamma_t(
            1.0, 4.0, model.bin_size_x, model.bin_size_y)
        t_expected = max(t_expected, 1.0 / max(rho_end, 1e-18), 1e-12)
        self.assertAlmostEqual(rho, 1.0 / t_expected, places=10)


class TestTED2RhoParityGate(unittest.TestCase):
    def test_too_short_never_releases(self):
        fn = pom.PlaceObjALM.rho_parity_should_release
        self.assertFalse(fn([], 0.9))
        self.assertFalse(fn([0.8], 0.9))
        self.assertFalse(fn([0.9, 0.8], 0.9))

    def test_two_down_below_ov0_releases(self):
        fn = pom.PlaceObjALM.rho_parity_should_release
        self.assertTrue(fn([0.90, 0.85, 0.80], 0.90))

    def test_two_down_but_still_above_ov0_holds(self):
        fn = pom.PlaceObjALM.rho_parity_should_release
        # ov0=0.80, later rose then fell twice but still above ov0
        self.assertFalse(fn([0.80, 0.95, 0.90, 0.85], 0.80))

    def test_below_ov0_but_only_one_down_holds(self):
        fn = pom.PlaceObjALM.rho_parity_should_release
        self.assertFalse(fn([0.90, 0.88, 0.92, 0.85], 0.90))

    def test_up_then_two_down_below_ov0_releases(self):
        fn = pom.PlaceObjALM.rho_parity_should_release
        self.assertTrue(fn([0.88, 0.94, 0.90, 0.85], 0.88))


class TestTE9RhoNetScale(unittest.TestCase):
    def test_phr_span_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_net_scale": "span"})

    def test_illegal_value_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_net_scale": "always"})
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "rho_net_scale": "on"},
                        _NS(num_filler_nodes=4, regions=[]))

    def test_span_per_net_rho_zero_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "rho_net_scale": "span", "per_net_rho": 0},
                        _NS(num_filler_nodes=4, regions=[]))

    def test_illegal_clip_raises(self):
        base = {"density_mode": "A", "density_model": "phr"}
        clips = (
            [0.2],
            [0.0, 5.0],
            [5.0, 0.2],
            "0.2,5.0",
            [-1.0, 5.0],
            [0.2, 5.0, 6.0],
            None,
        )
        for clip in clips:
            with self.assertRaises(ValueError, msg="accepted clip %r" % (clip,)):
                _init_raise(dict(base, rho_net_scale_clip=clip))

    def test_off_rho_net_equals_weights_times_rho_bar(self):
        for kwargs in ({}, {"rho_net_scale": "off"}):
            model = _build_toy("eplace", **kwargs)
            self.assertEqual(model.rho_net_scale, "off")
            self.assertFalse(model.rho_net_scale_frozen)
            self.assertTrue(
                torch.equal(model.rho_net, model.net_weights * model.rho_bar))
            model.set_rho_bar(2.5)
            self.assertTrue(
                torch.equal(model.rho_net, model.net_weights * model.rho_bar))

    def test_runtime_net_mask_changes_refresh_inactive_snapshot(self):
        model = _build_toy("eplace", nets=[[0, 1], [2, 3]])
        model.net_mask[0] = 0
        model.set_rho_bar(2.0)
        self.assertTrue(torch.equal(
            model.rho_net, torch.tensor([1.0, 2.0])))

        model.net_mask[0] = 1
        model.set_rho_bar(3.0)
        self.assertTrue(torch.equal(
            model.rho_net, torch.tensor([3.0, 3.0])))

    def test_runtime_net_mask_rebind_retargets_moreau(self):
        model = _build_toy(
            "eplace", nets=[[0, 1], [2, 3]], tail_mode="wa",
            stwl_mode="flute_mm")
        model.net_mask = model.net_mask.to(torch.bool)
        model.net_mask[0] = False
        model.set_rho_bar(2.0)
        self.assertIs(model.moreau_op.net_mask, model.net_mask)
        self.assertIsNotNone(model.tail_op)
        self.assertIs(model.tail_op.net_mask, model.net_mask)
        self.assertIsNotNone(model.stwl_op)
        self.assertIs(model.stwl_op.net_mask, model.net_mask)
        self.assertTrue(torch.equal(
            model.rho_net, torch.tensor([1.0, 2.0])))

    def test_span_manual_s_net_halves_rho(self):
        model = _build_toy("eplace", rho_net_scale="span")
        self.assertFalse(model.rho_net_scale_frozen)
        rho_off = model.net_weights * model.rho_bar
        self.assertTrue(torch.equal(model.rho_net, rho_off))
        model.s_net.fill_(2)
        model.rho_net_scale_frozen = True
        model._rebuild_rho_net()
        self.assertTrue(torch.equal(model.rho_net, rho_off * 0.5))

    def test_calibrate_freezes_s_net(self):
        model = _build_toy("eplace", rho_net_scale="span")
        pos = model.data_collections.pos[0]
        model.calibrate_rho_net_scale(pos)
        self.assertTrue(model.rho_net_scale_frozen)
        s_saved = model.s_net.clone()
        pos2 = pos.detach().clone()
        pos2.add_(10.0)
        model._rebuild_rho_net()
        self.assertTrue(torch.equal(model.s_net, s_saved))
        with self.assertRaises(RuntimeError):
            model.calibrate_rho_net_scale(pos2)

    def test_calibrate_two_net_span_ratio(self):
        model = _build_toy(
            "eplace",
            nets=[[0, 1], [2, 3]],
            xs=[0.0, 10.0, 0.0, 40.0],
            ys=[0.0, 0.0, 0.0, 0.0],
            rho_net_scale="span")
        pos = model.data_collections.pos[0]
        model.calibrate_rho_net_scale(pos)
        # u = [5, 20]; torch.median of even count is the lower middle = 5
        self.assertAlmostEqual(float(model.u_bar), 5.0, places=5)
        self.assertEqual(model.u_bar_stat, "median")
        self.assertAlmostEqual(float(model.s_net[0]), 1.0, places=5)
        self.assertAlmostEqual(float(model.s_net[1]), 4.0, places=5)
        self.assertTrue(model.rho_net_scale_frozen)

    def test_calibrate_three_net_median_not_mean(self):
        """ū=median distinguishes C1-median from the mean-based span gun."""
        model = _build_toy(
            "eplace",
            nets=[[0, 1], [0, 2], [2, 3]],
            xs=[0.0, 10.0, 20.0, 80.0],
            ys=[0.0, 0.0, 0.0, 0.0],
            rho_net_scale="span")
        pos = model.data_collections.pos[0]
        model.calibrate_rho_net_scale(pos)
        # nets: u=[5, 10, 30]; median=10 (mean would be 15)
        self.assertAlmostEqual(float(model.u_bar), 10.0, places=5)
        self.assertAlmostEqual(float(model.s_net[0]), 0.5, places=5)
        self.assertAlmostEqual(float(model.s_net[1]), 1.0, places=5)
        self.assertAlmostEqual(float(model.s_net[2]), 3.0, places=5)

    def _collapse_after_moreau(self, rho_bar):
        model = _build_toy("eplace")
        model.lam.zero_()
        model.set_rho_bar(rho_bar)
        pos = model.data_collections.pos[0]
        with torch.no_grad():
            pin_pos = model.pin_pos_op(pos)
            _wl, d = model.moreau_op(pin_pos, model.lam, model.rho_net)
            model.last_d = d
            stats = model.collapse_frac_stats(pin_pos)
        return stats

    def test_collapse_frac_full_collapse(self):
        stats = self._collapse_after_moreau(1e-8)
        self.assertGreater(stats["n_valid"], 0)
        self.assertEqual(stats["n_collapsed"], stats["n_valid"])
        self.assertAlmostEqual(stats["collapse_frac"], 1.0, places=6)

    def test_collapse_frac_water_fill(self):
        stats = self._collapse_after_moreau(1e6)
        self.assertGreater(stats["n_valid"], 0)
        self.assertEqual(stats["n_collapsed"], 0)
        self.assertEqual(stats["collapse_frac"], 0.0)

    def test_off_calibrate_is_noop(self):
        model = _build_toy("eplace")
        self.assertEqual(model.rho_net_scale, "off")
        s_before = model.s_net.clone()
        model.calibrate_rho_net_scale(model.data_collections.pos[0])
        self.assertFalse(model.rho_net_scale_frozen)
        self.assertTrue(torch.equal(model.s_net, s_before))
        self.assertTrue(torch.all(model.s_net == 1))
        self.assertEqual(float(model.u_bar), 0.0)


class TestTE10EplacePrecond(unittest.TestCase):
    """R17-D1: clamp point of the eplace precondition."""

    def _model(self, rho_bar, dw, **alm_extra):
        model = _build_toy("eplace", **alm_extra)
        model.set_rho_bar(rho_bar)
        model.density_weight = torch.tensor(
            [dw], dtype=model.data_collections.pos[0].dtype,
            device=model.data_collections.pos[0].device)
        return model

    def test_default_is_rho_scaled(self):
        model = _build_toy("eplace")
        self.assertEqual(model.eplace_precond, "rho_scaled")

    def test_params_json_default_rho_scaled(self):
        path = os.path.join(INSTALL_OR_SRC, "dreamplace", "params.json")
        with open(path) as f:
            payload = json.load(f)
        self.assertEqual(payload["alm"]["default"]["eplace_precond"], "rho_scaled")
        self.assertEqual(payload["alm"]["default"]["density_model"], "eplace")

    def test_rho_scaled_matches_hand_formula(self):
        model = self._model(0.01, 1e-3)
        pws = model.pws_op(model.pws_weights())
        areas = model.data_collections.node_areas
        want = (float(model.rho_bar) * pws +
                model.density_weight * areas).clamp(min=1.0)
        self.assertTrue(torch.equal(model.precondition_vector(), want))

    def test_wa_like_matches_hand_formula(self):
        model = self._model(0.01, 1e-3, eplace_precond="wa_like")
        self.assertEqual(model.eplace_precond, "wa_like")
        pws = model.pws_op(model.pws_weights())
        areas = model.data_collections.node_areas
        want = (pws + (model.density_weight / float(model.rho_bar)) *
                areas).clamp(min=1.0)
        self.assertTrue(torch.equal(model.precondition_vector(), want))

    def test_clamp_bites_only_on_rho_scaled(self):
        # rho_bar*pws + dw*area = 0.01 + 0.064 < 1 => clamped flat to 1;
        # the same bracket over rho_bar is 1 + 6.4 => degree structure survives.
        rs = self._model(0.01, 1e-3).precondition_vector()
        wa = self._model(0.01, 1e-3, eplace_precond="wa_like").precondition_vector()
        self.assertTrue(torch.all(rs == 1.0))
        self.assertAlmostEqual(float(wa.median()), 7.4, places=4)

    def test_illegal_value_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "eplace_precond": "bogus"},
                        _NS(num_filler_nodes=4, regions=[]))
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "eplace_precond": "rho"})

    def test_wa_like_requires_eplace(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "eplace_precond": "wa_like"})

    def test_default_value_on_phr_constructs(self):
        for kwargs in ({}, {"eplace_precond": "rho_scaled"}):
            model = _build_toy("phr", **kwargs)
            self.assertEqual(model.eplace_precond, "rho_scaled")
            self.assertEqual(model.density_model, "phr")


class _StubOps(object):
    """op_collections surface used by ALMPlace._inner_solve_eplace."""

    def __init__(self):
        self.hpwl_calls = 0

    def hpwl_op(self, pos):
        self.hpwl_calls += 1
        return torch.tensor(1.0)

    def move_boundary_op(self, x):
        # identity: the gradient mapping then reduces to the raw gradient
        return x


class _StubOptimizer(object):
    def __init__(self, lr=1.0):
        self.param_groups = [{"lr": float(lr), "alpha_k": []}]
        self.steps = 0

    def step(self):
        self.steps += 1


class _StubEplaceModel(object):
    """Replays a prescribed gradient magnitude sequence."""

    density_model = "eplace"
    eplace_weight_interval = 1
    rho_overflow_gate = "off"
    inner_budget_mode = "fixed"
    inner_steps_max = 40

    def __init__(self, grads, inner_eps_mode="legacy"):
        self.grads = [float(g) for g in grads]
        self.inner_eps_mode = inner_eps_mode
        self.calls = 0
        self.eplace_prev_hpwl = None
        self.eplace_mu_iter = 0

    def obj_and_grad_fn(self, pos):
        g = self.grads[min(self.calls, len(self.grads) - 1)]
        self.calls += 1
        return torch.tensor(g), torch.full_like(pos, g)

    def update_density_weight_hpwl(self, cur_hpwl, prev_hpwl, iteration):
        return 1.0


class _StubPlace(object):
    """Borrows the real inner-solve methods; no BasicPlace construction."""

    _inner_solve = ALMPlace.ALMPlace._inner_solve
    _inner_solve_eplace = ALMPlace.ALMPlace._inner_solve_eplace
    _gradient_mapping = ALMPlace.ALMPlace._gradient_mapping
    # S3: the divergence guard reads nothing off self, so borrowing it here
    # exercises the shipped code rather than a copy of its arithmetic.
    _check_divergence = ALMPlace.ALMPlace._check_divergence

    def __init__(self):
        self.op_collections = _StubOps()


class TestR18AInnerEpsMode(unittest.TestCase):
    """Gun A: alm.inner_eps_mode legacy/birgin."""

    def test_default_is_legacy(self):
        model = _build_toy("eplace")
        self.assertEqual(model.inner_eps_mode, "legacy")

    def test_birgin_stores(self):
        model = _build_toy("eplace", inner_eps_mode="birgin")
        self.assertEqual(model.inner_eps_mode, "birgin")

    def test_illegal_value_raises(self):
        for bad in ("eps", "Birgin", "", "v2"):
            with self.assertRaises(ValueError, msg="accepted %r" % (bad,)):
                _init_raise({"density_mode": "A", "density_model": "phr",
                             "inner_eps_mode": bad})

    def test_phr_birgin_constructs(self):
        # The PHR arm already runs the birgin recursion and the early exit, so
        # the key is an identity there rather than an unsupported combination.
        model = _build_toy("phr", inner_eps_mode="birgin")
        self.assertEqual(model.inner_eps_mode, "birgin")

    def _run(self, mode, grads, eps, budget):
        place = _StubPlace()
        pos = torch.zeros(4)
        model = _StubEplaceModel(grads, inner_eps_mode=mode)
        opt = _StubOptimizer()
        obj, grad, phi, used, map_end = place._inner_solve(
            pos, model, opt, None, eps, budget)
        return used, map_end, opt.steps

    def test_birgin_exits_when_mapping_drops_below_eps(self):
        # grads[0] is the pre-loop probe; the k-th step sees grads[k].
        grads = [10.0, 5.0, 2.0, 0.5, 0.4, 0.3, 0.2, 0.1]
        used, map_end, steps = self._run("birgin", grads, 1.0, 8)
        self.assertEqual(used, 3)
        self.assertAlmostEqual(map_end, 0.5, places=6)
        self.assertEqual(steps, 3)

    def test_legacy_spends_the_whole_budget_on_the_same_trace(self):
        grads = [10.0, 5.0, 2.0, 0.5, 0.4, 0.3, 0.2, 0.1]
        used, map_end, steps = self._run("legacy", grads, 1.0, 8)
        self.assertEqual(used, 8)
        self.assertAlmostEqual(map_end, 0.1, places=6)
        self.assertEqual(steps, 8)

    def test_birgin_spends_the_budget_when_eps_is_never_met(self):
        grads = [10.0] * 8
        used, map_end, _steps = self._run("birgin", grads, 1.0, 6)
        self.assertEqual(used, 6)
        self.assertAlmostEqual(map_end, 10.0, places=6)

    def test_birgin_boundary_is_inclusive(self):
        # map_end == eps must stop (the PHR arm uses `<=` at :733/:749).
        grads = [10.0, 1.0, 1.0, 1.0]
        used, _map_end, _steps = self._run("birgin", grads, 1.0, 4)
        self.assertEqual(used, 1)


class TestR18BRhoAdvance(unittest.TestCase):
    """Gun B: alm.rho_advance legacy/v2/algencan."""

    def test_default_is_legacy(self):
        model = _build_toy("eplace")
        self.assertEqual(model.rho_advance, "legacy")

    def test_known_values_store(self):
        for value in ("legacy", "v2", "algencan"):
            model = _build_toy("eplace", rho_advance=value)
            self.assertEqual(model.rho_advance, value)

    def test_illegal_value_raises(self):
        for bad in ("v3", "Algencan", "birgin"):
            with self.assertRaises(ValueError, msg="accepted %r" % (bad,)):
                _init_raise({"density_mode": "A", "density_model": "phr",
                             "rho_advance": bad})

    def test_factor_first_round_holds(self):
        factor, thr = ALMPlace.algencan_rho_factor(1.0, None, 0.9, 2.0)
        self.assertEqual(factor, 1.0)
        self.assertTrue(math.isnan(thr))

    def test_factor_stalled_residual_multiplies_by_kappa_max(self):
        factor, thr = ALMPlace.algencan_rho_factor(0.95, 1.0, 0.9, 2.0)
        self.assertEqual(factor, 2.0)
        self.assertAlmostEqual(thr, 0.9, places=12)

    def test_factor_contracted_residual_truly_holds(self):
        # legacy/v2 would return sqrt(kappa_rho) here; algencan must return 1.
        factor, thr = ALMPlace.algencan_rho_factor(0.5, 1.0, 0.9, 2.0)
        self.assertEqual(factor, 1.0)
        self.assertAlmostEqual(thr, 0.9, places=12)

    def test_factor_threshold_boundary_counts_as_contraction(self):
        factor, _thr = ALMPlace.algencan_rho_factor(0.9, 1.0, 0.9, 2.0)
        self.assertEqual(factor, 1.0)


class TestR18CRhoNetScaleDegree(unittest.TestCase):
    """Gun C: alm.rho_net_scale=degree, s_e = clip(k_e/2, clip)."""

    def test_degree_requires_eplace(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "rho_net_scale": "degree"})

    def test_degree_requires_per_net_rho(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "rho_net_scale": "degree", "per_net_rho": 0},
                        _NS(num_filler_nodes=4, regions=[]))

    def _degree_model(self, clip=(0.1, 50.0)):
        return _build_toy(
            "eplace",
            nets=[[0, 1], [0, 2, 3]],
            rho_net_scale="degree",
            rho_net_scale_clip=list(clip))

    def test_s_e_is_half_the_degree(self):
        model = self._degree_model()
        self.assertFalse(model.rho_net_scale_frozen)
        model.calibrate_rho_net_scale(model.data_collections.pos[0])
        self.assertTrue(model.rho_net_scale_frozen)
        self.assertAlmostEqual(float(model.s_net[0]), 1.0, places=6)   # k=2
        self.assertAlmostEqual(float(model.s_net[1]), 1.5, places=6)   # k=3
        self.assertEqual(model.u_bar_stat, "degree")
        self.assertEqual(float(model.u_bar), 0.0)
        self.assertEqual(model.rho_net_scale_clip_frac, 0.0)

    def test_rho_net_is_divided_by_s_e(self):
        model = self._degree_model()
        rho_off = model.net_weights * model.rho_bar
        self.assertTrue(torch.equal(model.rho_net, rho_off))
        model.calibrate_rho_net_scale(model.data_collections.pos[0])
        self.assertTrue(torch.allclose(model.rho_net, rho_off / model.s_net))
        # and the freeze survives a rho_bar advance
        model.set_rho_bar(4.0)
        self.assertTrue(torch.allclose(
            model.rho_net, model.net_weights * 4.0 / model.s_net))

    def test_clip_bites_and_is_reported(self):
        model = self._degree_model(clip=(1.0, 1.2))
        model.calibrate_rho_net_scale(model.data_collections.pos[0])
        self.assertAlmostEqual(float(model.s_net[0]), 1.0, places=6)
        self.assertAlmostEqual(float(model.s_net[1]), 1.2, places=6)
        self.assertAlmostEqual(model.rho_net_scale_clip_frac, 0.5, places=6)

    def test_masked_nets_keep_s_e_one(self):
        model = self._degree_model()
        model.net_mask[1] = 0
        model.calibrate_rho_net_scale(model.data_collections.pos[0])
        self.assertAlmostEqual(float(model.s_net[1]), 1.0, places=6)
        self.assertEqual(model.rho_net_scale_clip_frac, 0.0)

    def test_degree_reads_no_pin_coordinates(self):
        model = self._degree_model()

        def _boom(*a, **k):
            raise AssertionError("degree calibration read pin coordinates")

        saved = model.pin_pos_op.forward
        model.pin_pos_op.forward = _boom
        try:
            model.calibrate_rho_net_scale(model.data_collections.pos[0])
        finally:
            model.pin_pos_op.forward = saved
        self.assertTrue(model.rho_net_scale_frozen)

    def test_calibrate_is_one_shot(self):
        model = self._degree_model()
        pos = model.data_collections.pos[0]
        model.calibrate_rho_net_scale(pos)
        with self.assertRaises(RuntimeError):
            model.calibrate_rho_net_scale(pos)


class TestR18DMu0Mode(unittest.TestCase):
    """Gun D: alm.mu0_mode measured/satmass."""

    def test_default_is_measured(self):
        model = _build_toy("eplace")
        self.assertEqual(model.mu0_mode, "measured")

    def test_satmass_stores(self):
        model = _build_toy("eplace", mu0_mode="satmass")
        self.assertEqual(model.mu0_mode, "satmass")

    def test_illegal_value_raises(self):
        for bad in ("sat_mass", "Measured", "satmas"):
            with self.assertRaises(ValueError, msg="accepted %r" % (bad,)):
                _init_raise({"density_mode": "A", "density_model": "phr",
                             "mu0_mode": bad})

    def test_saturated_dual_mass_is_four_times_the_weight_sum(self):
        model = _build_toy("phr", nets=[[0, 1], [0, 2, 3]])
        self.assertAlmostEqual(model.saturated_dual_mass(), 8.0, places=6)
        model.net_weights = torch.tensor([2.0, 3.0], dtype=torch.float32)
        self.assertAlmostEqual(model.saturated_dual_mass(), 20.0, places=6)

    def test_masked_nets_are_excluded_from_the_mass(self):
        model = _build_toy("phr", nets=[[0, 1], [0, 2, 3]])
        model.net_mask[1] = 0
        self.assertAlmostEqual(model.saturated_dual_mass(), 4.0, places=6)

    def test_numerator_dispatch(self):
        measured = _build_toy("phr", nets=[[0, 1], [0, 2, 3]])
        self.assertAlmostEqual(measured.mu0_numerator(123.5), 123.5, places=6)
        sat = _build_toy("phr", nets=[[0, 1], [0, 2, 3]], mu0_mode="satmass")
        self.assertAlmostEqual(sat.mu0_numerator(123.5), 8.0, places=6)


class TestR18L0MassDiag(unittest.TestCase):
    """L0: collapse_frac_stats must hand back the masks the split uses."""

    def _stats(self, rho_bar):
        model = _build_toy("eplace", nets=[[0, 1], [0, 2, 3]])
        model.lam.zero_()
        model.set_rho_bar(rho_bar)
        pos = model.data_collections.pos[0]
        with torch.no_grad():
            pin_pos = model.pin_pos_op(pos)
            _wl, d = model.moreau_op(pin_pos, model.lam, model.rho_net)
            model.last_d = d
            stats = model.collapse_frac_stats(pin_pos)
        return model, stats

    def test_masks_agree_with_the_counts(self):
        for rho_bar in (1e-8, 1e6):
            model, stats = self._stats(rho_bar)
            masks = stats["collapsed"]
            self.assertEqual(len(masks), 2)
            self.assertEqual(
                sum(int(m.sum()) for m in masks), stats["n_collapsed"])
            self.assertEqual(
                2 * int(stats["valid"].sum()), stats["n_valid"])
            for m in masks:
                # collapsed is already gated on valid
                self.assertTrue(bool((m & ~stats["valid"]).sum() == 0))

    def test_mass_split_is_a_partition_of_the_valid_nets(self):
        model, stats = self._stats(1e-8)
        counts = (model.netpin_start[1:] - model.netpin_start[:-1]).to(
            dtype=torch.int64)
        rho_pin = model.rho_pin()
        dw = (rho_pin * model.last_d).abs()
        valid = stats["valid"]
        coll = torch.cat([
            torch.repeat_interleave(m.to(dw.dtype), counts)
            for m in stats["collapsed"]])
        uncoll = torch.cat([
            torch.repeat_interleave((valid & ~m).to(dw.dtype), counts)
            for m in stats["collapsed"]])
        self.assertTrue(torch.all(coll + uncoll <= 1.0 + 1e-6))
        self.assertLessEqual(
            float((dw * coll).sum()) + float((dw * uncoll).sum()),
            float(dw.sum()) + 1e-6)


class TestR18A2InnerBudgetMode(unittest.TestCase):
    """Gun A2: alm.inner_budget_mode fixed/until_eps + alm.inner_steps_max."""

    def test_default_is_fixed(self):
        model = _build_toy("eplace")
        self.assertEqual(model.inner_budget_mode, "fixed")

    def test_until_eps_stores(self):
        model = _build_toy("eplace", inner_budget_mode="until_eps",
                           inner_eps_mode="birgin", inner_steps_max=160)
        self.assertEqual(model.inner_budget_mode, "until_eps")
        self.assertEqual(model.inner_steps_max, 160)

    def test_illegal_value_raises(self):
        for bad in ("until", "Fixed", "birgin"):
            with self.assertRaises(ValueError, msg="accepted %r" % (bad,)):
                _init_raise({"density_mode": "A", "density_model": "phr",
                             "inner_budget_mode": bad})

    def test_until_eps_requires_birgin(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "inner_budget_mode": "until_eps"},
                        _NS(num_filler_nodes=4, regions=[]))
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "eplace",
                         "inner_budget_mode": "until_eps",
                         "inner_eps_mode": "legacy"},
                        _NS(num_filler_nodes=4, regions=[]))

    def test_until_eps_requires_eplace(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "inner_budget_mode": "until_eps",
                         "inner_eps_mode": "birgin"})

    def test_inner_steps_max_defaults_to_inner_steps(self):
        model = _build_toy("eplace", inner_steps=40)
        self.assertEqual(model.inner_steps_max, 40)
        model = _build_toy("eplace")
        self.assertEqual(model.inner_steps_max, 20)   # the alm.inner_steps default

    def test_inner_steps_max_below_inner_steps_raises(self):
        with self.assertRaises(ValueError):
            _init_raise({"density_mode": "A", "density_model": "phr",
                         "inner_steps": 40, "inner_steps_max": 39})

    def _run(self, grads, eps, inner_steps, steps_max, eps_mode="birgin"):
        place = _StubPlace()
        pos = torch.zeros(4)
        model = _StubEplaceModel(grads, inner_eps_mode=eps_mode)
        opt = _StubOptimizer()
        _o, _g, _t, used, map_end = place._inner_solve_eplace(
            pos, model, opt, None, inner_steps, eps=eps, steps_max=steps_max)
        return used, map_end

    def test_until_eps_runs_past_inner_steps_then_converges(self):
        # map_end stays above eps for 6 steps, drops on step 7 > inner_steps=4
        grads = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 0.5, 0.4]
        used, map_end = self._run(grads, 1.0, 4, 12)
        self.assertEqual(used, 7)
        self.assertAlmostEqual(map_end, 0.5, places=6)

    def test_until_eps_forced_exit_at_steps_max(self):
        # eps never met => the hard cap is the only exit
        used, map_end = self._run([9.0] * 30, 1.0, 4, 12)
        self.assertEqual(used, 12)
        self.assertAlmostEqual(map_end, 9.0, places=6)

    def test_fixed_still_stops_at_inner_steps(self):
        used, _map_end = self._run([9.0] * 30, 1.0, 4, None)
        self.assertEqual(used, 4)

    def test_steps_max_below_inner_steps_never_shrinks_the_budget(self):
        # defensive: the ceiling can only raise the budget, never lower it
        used, _map_end = self._run([9.0] * 30, 1.0, 6, 2)
        self.assertEqual(used, 6)


class TestR18DLamden0(unittest.TestCase):
    """Gun D (migrated): mu0_mode on initialize_density_weight."""

    def _model(self, rho_bar=1e-6, **extra):
        # A small rho_bar collapses the prox, so the measured numerator sits
        # well below the saturated mass; at net_weights==1 and large rho the
        # two coincide on this toy and the comparison would prove nothing.
        model = _build_toy("eplace", nets=[[0, 1], [0, 2, 3]], **extra)
        model.set_rho_bar(rho_bar)
        return model

    def test_measured_is_the_default_and_uses_the_measured_numerator(self):
        model = self._model()
        pos = model.data_collections.pos[0]
        dw = float(model.initialize_density_weight(pos))
        self.assertEqual(model.mu0_mode, "measured")
        want = 8e-5 * model.lamden0_num_measured / model.lamden0_den_l1
        self.assertAlmostEqual(dw / want, 1.0, places=5)
        # the two numerators must actually differ, or the test proves nothing
        self.assertNotAlmostEqual(
            model.lamden0_num_measured, model.lamden0_num_satmass, places=3)

    def test_omitting_the_key_is_bit_identical_to_measured(self):
        a = self._model()
        b = self._model(mu0_mode="measured")
        dw_a = a.initialize_density_weight(a.data_collections.pos[0])
        dw_b = b.initialize_density_weight(b.data_collections.pos[0])
        self.assertTrue(torch.equal(dw_a, dw_b))

    def test_satmass_swaps_the_numerator(self):
        meas = self._model()
        sat = self._model(mu0_mode="satmass")
        dw_meas = float(meas.initialize_density_weight(
            meas.data_collections.pos[0]))
        dw_sat = float(sat.initialize_density_weight(
            sat.data_collections.pos[0]))
        self.assertEqual(sat.mu0_mode, "satmass")
        # same denominator (same x0), so the ratio is the numerator ratio
        self.assertAlmostEqual(sat.lamden0_den_l1, meas.lamden0_den_l1,
                               places=5)
        self.assertAlmostEqual(sat.lamden0_num_satmass, 8.0, places=6)
        want = 8e-5 * sat.lamden0_num_satmass / sat.lamden0_den_l1
        self.assertAlmostEqual(dw_sat / want, 1.0, places=5)
        ratio_got = dw_sat / dw_meas
        ratio_want = sat.lamden0_num_satmass / sat.lamden0_num_measured
        self.assertAlmostEqual(ratio_got / ratio_want, 1.0, places=5)

    def test_both_numerators_are_recorded_in_either_mode(self):
        for extra in ({}, {"mu0_mode": "satmass"}):
            model = self._model(**extra)
            model.initialize_density_weight(model.data_collections.pos[0])
            self.assertGreater(model.lamden0_num_measured, 0.0)
            self.assertAlmostEqual(model.lamden0_num_satmass, 8.0, places=6)
            self.assertGreater(model.lamden0_den_l1, 0.0)


class TestR19DegreeAnneal(unittest.TestCase):
    """R19: alm.rho_net_scale_anneal off/rho, s_e(p) = b_e^(1-p)."""

    RHO0 = 1.0 / 834.844          # the adaptec1 homotopy endpoints
    RHO_END = 1.0 / 2.44121

    def _model(self, anneal="rho", clip=(1.0, 50.0)):
        model = _build_toy(
            "eplace",
            nets=[[0, 1], [0, 2, 3]],
            rho_net_scale="degree",
            rho_net_scale_clip=list(clip),
            rho_net_scale_anneal=anneal)
        model.calibrate_rho_net_scale(model.data_collections.pos[0])
        return model

    def test_default_is_off(self):
        model = _build_toy("eplace")
        self.assertEqual(model.rho_net_scale_anneal, "off")

    def test_illegal_value_raises(self):
        for bad in ("on", "Rho", "ov", "degree"):
            with self.assertRaises(ValueError, msg="accepted %r" % (bad,)):
                _init_raise({"density_mode": "A", "density_model": "eplace",
                             "rho_net_scale": "degree",
                             "rho_net_scale_anneal": bad},
                            _NS(num_filler_nodes=4, regions=[]))

    def test_anneal_requires_degree(self):
        for scale in ("off", "span"):
            with self.assertRaises(ValueError, msg="accepted %r" % (scale,)):
                _init_raise({"density_mode": "A", "density_model": "eplace",
                             "rho_net_scale": scale,
                             "rho_net_scale_anneal": "rho"},
                            _NS(num_filler_nodes=4, regions=[]))

    def test_base_is_frozen_at_the_degree_scale(self):
        model = self._model()
        self.assertAlmostEqual(float(model.s_net_base[0]), 1.0, places=6)
        self.assertAlmostEqual(float(model.s_net_base[1]), 1.5, places=6)

    def test_p_zero_is_bit_identical_to_static_degree(self):
        static = self._model(anneal="off")
        annealed = self._model(anneal="rho")
        for m in (static, annealed):
            m.set_rho_homotopy(self.RHO0, self.RHO_END)
            m.set_rho_bar(self.RHO0)
        self.assertEqual(annealed.anneal_progress(), 0.0)
        self.assertTrue(torch.equal(annealed.s_net, static.s_net))
        self.assertTrue(torch.equal(annealed.rho_net, static.rho_net))

    def test_p_one_is_bit_identical_to_the_off_scale_arm(self):
        ctrl = _build_toy("eplace", nets=[[0, 1], [0, 2, 3]])   # rho_net_scale=off
        annealed = self._model(anneal="rho")
        annealed.set_rho_homotopy(self.RHO0, self.RHO_END)
        annealed.set_rho_bar(self.RHO_END)
        ctrl.set_rho_bar(self.RHO_END)
        self.assertEqual(annealed.anneal_progress(), 1.0)
        self.assertTrue(torch.all(annealed.s_net == 1.0))
        self.assertTrue(torch.equal(annealed.rho_net, ctrl.rho_net))

    def test_p_is_monotone_in_rho_bar(self):
        model = self._model()
        model.set_rho_homotopy(self.RHO0, self.RHO_END)
        ps = []
        rho = self.RHO0
        while rho < self.RHO_END:
            model.set_rho_bar(rho)
            ps.append(model.anneal_progress())
            rho *= 2.0
        model.set_rho_bar(self.RHO_END)
        ps.append(model.anneal_progress())
        self.assertEqual(ps[0], 0.0)
        self.assertEqual(ps[-1], 1.0)
        self.assertTrue(all(b > a for a, b in zip(ps, ps[1:])),
                        "p not strictly increasing: %r" % (ps,))

    def test_p_is_clipped_past_rho_end(self):
        model = self._model()
        model.set_rho_homotopy(self.RHO0, self.RHO_END)
        model.set_rho_bar(self.RHO_END * 10.0)
        self.assertEqual(model.anneal_progress(), 1.0)
        model.set_rho_bar(self.RHO0 * 0.1)
        self.assertEqual(model.anneal_progress(), 0.0)

    def test_midpoint_is_the_geometric_interpolation(self):
        model = self._model()
        model.set_rho_homotopy(self.RHO0, self.RHO_END)
        mid = math.sqrt(self.RHO0 * self.RHO_END)
        model.set_rho_bar(mid)
        p = model.anneal_progress()
        self.assertAlmostEqual(p, 0.5, places=6)
        # s_e = b_e^(1-p); b_e = 1.5 on the degree-3 net
        self.assertAlmostEqual(float(model.s_net[1]), 1.5 ** 0.5, places=5)
        self.assertAlmostEqual(float(model.s_net[0]), 1.0, places=6)
        want = model.net_weights * model.rho_bar / model.s_net
        self.assertTrue(torch.allclose(model.rho_net, want))

    def test_s_net_base_survives_rho_bar_moves(self):
        model = self._model()
        model.set_rho_homotopy(self.RHO0, self.RHO_END)
        saved = model.s_net_base.clone()
        for rho in (self.RHO0, 0.01, 0.1, self.RHO_END):
            model.set_rho_bar(rho)
        self.assertTrue(torch.equal(model.s_net_base, saved))

    def test_off_arm_never_rebuilds_s_net(self):
        # anneal=off must leave the R18 static path bit-for-bit alone
        model = self._model(anneal="off")
        model.set_rho_homotopy(self.RHO0, self.RHO_END)
        saved = model.s_net.clone()
        model.set_rho_bar(self.RHO_END)
        self.assertTrue(torch.equal(model.s_net, saved))
        self.assertEqual(model.rho_anneal_p, 0.0)

    def test_progress_is_zero_before_endpoints_are_pinned(self):
        model = self._model()
        self.assertIsNone(model.rho_homotopy_rho0)
        self.assertEqual(model.anneal_progress(), 0.0)
        self.assertTrue(torch.equal(model.s_net, model.s_net_base))


class TestHedgedTail(unittest.TestCase):
    """S0: alm.tail_mode off/wa/lse -- (1-mu_e)Moreau + mu_e*(WA|LSE) tail."""

    NETS = [[0, 1], [0, 2, 3]]          # one 2-pin net, one 3-pin net
    NETS_K3 = [[0, 1, 2], [0, 2, 3]]    # both nets at degree 3

    @staticmethod
    def _pos(model):
        return model.data_collections.pos[0].detach().clone().requires_grad_(True)

    def test_defaults_are_off(self):
        model = _build_toy("eplace", nets=self.NETS)
        self.assertEqual(model.tail_mode, "off")
        self.assertEqual(model.tail_degree_min, 3)
        self.assertEqual(model.tail_mu, 1.0)
        self.assertEqual(model.tail_anneal, "off")
        self.assertEqual(model.tail_ov_hi, 0.15)
        self.assertEqual(model.tail_ov_lo, 0.05)
        self.assertIsNone(model.tail_op)
        self.assertIsNone(model.gamma_tail)

    def test_params_json_carries_no_tail_defaults(self):
        # the keys are alm.get-only this round; params.json must stay untouched
        path = os.path.join(INSTALL_OR_SRC, "dreamplace", "params.json")
        with open(path) as f:
            payload = json.load(f)
        default = payload["alm"]["default"]
        for key in ("tail_mode", "tail_degree_min", "tail_mu", "tail_anneal",
                    "tail_ov_hi", "tail_ov_lo", "tail_gamma_kref",
                    "tail_gamma_phi_min", "tail_gamma_phi_max",
                    "tail_entmax_alpha", "tail_entmax_kmax",
                    "tail_dual", "tail_dual_sigma"):
            self.assertNotIn(key, default)

    def test_illegal_keys_raise(self):
        for extra in ({"tail_mode": "on"},
                      {"tail_mode": "WA"},
                      {"tail_mode": "moreau"},
                      {"tail_degree_min": 1},
                      {"tail_degree_min": 0},
                      {"tail_degree_min": True},
                      {"tail_degree_min": 2.5},
                      {"tail_mu": -0.1},
                      {"tail_mu": 1.5},
                      {"tail_mu": float("nan")},
                      {"tail_mu": "half"},
                      {"tail_mu": None},
                      {"tail_anneal": "rho"},
                      {"tail_anneal": "on"},
                      {"tail_ov_hi": 0.05, "tail_ov_lo": 0.05},
                      {"tail_ov_hi": 0.01, "tail_ov_lo": 0.05},
                      {"tail_ov_hi": 0.01},
                      {"tail_ov_hi": float("inf")},
                      {"tail_ov_lo": float("nan")}):
            alm = {"density_mode": "A"}
            alm.update(extra)
            with self.assertRaises(ValueError, msg="accepted %r" % (extra,)):
                _init_raise(alm)

    def test_omitting_the_keys_is_bit_identical_to_explicit_off(self):
        absent = _build_toy("eplace", nets=self.NETS)
        explicit = _build_toy("eplace", nets=self.NETS, tail_mode="off")
        self.assertEqual(absent.tail_mode, "off")
        obj_a, _g = absent.obj_and_grad_fn(self._pos(absent))
        obj_b, _g = explicit.obj_and_grad_fn(self._pos(explicit))
        self.assertTrue(torch.equal(obj_a.detach(), obj_b.detach()))
        self.assertTrue(torch.equal(absent.rho_net, explicit.rho_net))
        self.assertTrue(torch.equal(absent.moreau_op.net_weights,
                                    explicit.moreau_op.net_weights))

    def test_off_arm_leaves_moreau_net_weights_alone(self):
        model = _build_toy("eplace", nets=self.NETS, tail_mode="off")
        ref = model.moreau_op.net_weights
        self.assertIs(ref, model.net_weights)
        saved = ref.detach().clone()
        model.obj_and_grad_fn(self._pos(model))
        self.assertIs(model.moreau_op.net_weights, ref)
        self.assertTrue(torch.equal(model.moreau_op.net_weights, saved))
        self.assertIsNone(model.tail_op)
        self.assertIsNone(model.last_tail_wl)

    def test_degree_min_gates_which_nets_get_the_tail(self):
        model = _build_toy("eplace", nets=self.NETS, tail_mode="wa",
                           tail_mu=1.0)
        self.assertEqual([float(v) for v in model.tail_gate], [0.0, 1.0])
        model.obj_and_grad_fn(self._pos(model))
        self.assertEqual([float(v) for v in model.tail_op.net_weights],
                         [0.0, 1.0])
        self.assertEqual([float(v) for v in model.moreau_op.net_weights],
                         [1.0, 0.0])
        # the pristine w and rho_net must never be scaled by (1-mu)
        self.assertTrue(torch.all(model.net_weights == 1.0))
        self.assertTrue(torch.all(model.rho_net == 1.0))

    def test_mu_half_splits_the_weight(self):
        model = _build_toy("eplace", nets=self.NETS, tail_mode="lse",
                           tail_mu=0.25)
        model.obj_and_grad_fn(self._pos(model))
        self.assertEqual([float(v) for v in model.tail_op.net_weights],
                         [0.0, 0.25])
        self.assertEqual([float(v) for v in model.moreau_op.net_weights],
                         [1.0, 0.75])

    def test_mu_one_on_all_k3_nets_stays_finite(self):
        model = _build_toy("eplace", nets=self.NETS_K3, tail_mode="lse",
                           tail_mu=1.0)
        # a nonzero dual exercises the lam/rho division the Moreau kernel does
        # even on the tau==0 early-exit branch
        model.lam = torch.full_like(model.lam, 0.7)
        pos = self._pos(model)
        obj, grad = model.obj_and_grad_fn(pos)
        self.assertTrue(bool(torch.isfinite(obj.detach()).all()),
                        "obj not finite: %r" % (float(obj.detach()),))
        self.assertTrue(bool(torch.isfinite(grad).all()))
        self.assertTrue(bool(torch.isfinite(model.last_tail_wl).all()))
        # mu_e == 1 everywhere => Moreau side weight is exactly 0 (tau == 0,
        # moreau_range_wirelength_common.h:67 early exit), never rho == 0
        self.assertTrue(bool(torch.all(model.moreau_op.net_weights == 0.0)))
        self.assertTrue(torch.equal(model.tail_op.net_weights,
                                    model.net_weights))
        self.assertTrue(bool(torch.all(model.rho_net > 0.0)))
        self.assertTrue(bool(torch.all(model.last_d == 0.0)))
        self.assertNotEqual(float(model.last_tail_wl), 0.0)

    def test_two_pin_only_netlist_is_pure_moreau(self):
        nets = [[0, 1], [2, 3]]
        for mode in ("wa", "lse"):
            tail = _build_toy("eplace", nets=nets, tail_mode=mode, tail_mu=1.0)
            ctrl = _build_toy("eplace", nets=nets)
            self.assertTrue(bool(torch.all(tail.tail_op.net_weights == 0.0)),
                            "%s tail weighted a 2-pin net" % (mode,))
            self.assertTrue(torch.equal(tail.moreau_op.net_weights,
                                        tail.net_weights))
            obj_t = float(tail.obj_and_grad_fn(self._pos(tail))[0].detach())
            obj_c = float(ctrl.obj_and_grad_fn(self._pos(ctrl))[0].detach())
            rel = abs(obj_t - obj_c) / max(abs(obj_c), 1e-30)
            self.assertLess(rel, 1e-5, "%s rel=%g" % (mode, rel))
            self.assertEqual(float(tail.last_tail_wl), 0.0)

    def test_ov_anneal_ramp(self):
        model = _build_toy("eplace", nets=self.NETS, tail_mode="lse",
                           tail_anneal="ov", tail_mu=0.8,
                           tail_ov_hi=0.15, tail_ov_lo=0.05)
        # no overflow reported yet => ov = 1.0, i.e. the full-dose end
        self.assertIsNone(model.tail_ov)
        self.assertAlmostEqual(model.tail_mu_current(), 0.8, places=7)
        model.set_tail_overflow(0.2)
        self.assertAlmostEqual(model.tail_mu_current(), 0.8, places=7)
        model.set_tail_overflow(0.15)
        self.assertAlmostEqual(model.tail_mu_current(), 0.8, places=7)
        model.set_tail_overflow(0.04)
        self.assertEqual(model.tail_mu_current(), 0.0)
        model.set_tail_overflow(0.05)
        self.assertEqual(model.tail_mu_current(), 0.0)
        model.set_tail_overflow(0.10)
        self.assertAlmostEqual(model.tail_mu_current(), 0.4, places=6)
        # and the ramp actually reaches the ops
        model.obj_and_grad_fn(self._pos(model))
        self.assertAlmostEqual(model.tail_mu_in_force, 0.4, places=6)
        self.assertAlmostEqual(float(model.tail_op.net_weights[1]), 0.4,
                               places=6)
        self.assertAlmostEqual(float(model.moreau_op.net_weights[1]), 0.6,
                               places=6)

    def test_anneal_off_ignores_overflow(self):
        model = _build_toy("eplace", nets=self.NETS, tail_mode="wa",
                           tail_mu=0.5)
        model.set_tail_overflow(0.0)
        self.assertEqual(model.tail_mu_current(), 0.5)

    def test_gamma_tail_defaults_to_the_wa_base_and_is_settable(self):
        model = _build_toy("eplace", nets=self.NETS, tail_mode="wa")
        want = 4.0 * (model.bin_size_x + model.bin_size_y)
        self.assertAlmostEqual(float(model.gamma_tail), want, places=5)
        self.assertIs(model.tail_op.gamma, model.gamma_tail)
        model.set_gamma_tail(3.5)
        self.assertAlmostEqual(float(model.tail_op.gamma), 3.5, places=6)

    def test_tail_works_on_the_phr_arm_too(self):
        model = _build_toy("phr", nets=self.NETS, tail_mode="wa", tail_mu=1.0)
        obj, grad = model.obj_and_grad_fn(self._pos(model))
        self.assertTrue(bool(torch.isfinite(obj.detach()).all()))
        self.assertTrue(bool(torch.isfinite(grad).all()))
        self.assertEqual([float(v) for v in model.moreau_op.net_weights],
                         [1.0, 0.0])

    def test_log_suffix_is_empty_under_off(self):
        off = _build_toy("eplace", nets=self.NETS)
        self.assertEqual(ALMPlace.tail_log_suffix(off, 0.3), "")
        self.assertIsNone(off.tail_ov)

    def test_log_suffix_does_not_set_overflow(self):
        on = _build_toy("eplace", nets=self.NETS, tail_mode="lse")
        self.assertIsNone(on.tail_ov)
        suffix = ALMPlace.tail_log_suffix(on, 0.3)
        self.assertIn("tail=lse", suffix)
        self.assertIn("tail_mu=", suffix)
        self.assertIn("gamma_tail=", suffix)
        self.assertIsNone(on.tail_ov)
        self.assertEqual(on._tail_ov_set_count, 0)
        self.assertEqual(on._tail_ov_set_count_this_outer, 0)

    def test_gamma_tail_from_overflow_matches_s0_anchors(self):
        try:
            from dreamplace.wa_gamma_schedule import gamma_tail_from_overflow
        except ImportError:
            from wa_gamma_schedule import gamma_tail_from_overflow
        self.assertAlmostEqual(
            gamma_tail_from_overflow(0.446787), 100.1274, places=4)
        self.assertAlmostEqual(
            gamma_tail_from_overflow(0.314832), 51.0092, places=4)
        self.assertAlmostEqual(
            gamma_tail_from_overflow(0.164933), 23.4652, places=4)
        self.assertAlmostEqual(
            gamma_tail_from_overflow(1.0), 1669.688, places=3)

    def test_gamma_schedule_is_nearest_neighbor(self):
        try:
            from dreamplace.wa_gamma_schedule import (
                gamma_from_overflow_table, gamma_tail_from_overflow)
        except ImportError:
            from wa_gamma_schedule import (
                gamma_from_overflow_table, gamma_tail_from_overflow)
        table = (
            {"Overflow": "0.0", "gamma": "1.0"},
            {"Overflow": "1.0", "gamma": "100.0"},
            {"Overflow": "0.4", "gamma": "10.0"},
        )
        # 0.45 is closer to 0.4 than to 1.0; ties would keep the first row.
        self.assertEqual(gamma_from_overflow_table(0.45, table), 10.0)
        self.assertEqual(gamma_from_overflow_table(0.0, table), 1.0)
        closed = 10 ** ((0.446787 - 0.1) * 20.0 / 9.0 - 1.0)
        nearest = gamma_tail_from_overflow(0.446787)
        self.assertGreater(abs(nearest - closed), 1.0)
        self.assertAlmostEqual(nearest, 100.1274, places=4)

    def test_set_tail_overflow_once_per_outer_contract(self):
        model = _build_toy("eplace", nets=self.NETS, tail_mode="lse")
        self.assertEqual(model._tail_ov_set_count, 0)
        for ov in (1.0, 0.4):
            model._tail_ov_set_count_this_outer = 0
            model.set_tail_overflow(ov)
            self.assertEqual(model._tail_ov_set_count_this_outer, 1)
            before = model._tail_ov_set_count
            ALMPlace.tail_log_suffix(model, 0.99)
            self.assertEqual(model._tail_ov_set_count, before)
            self.assertEqual(model._tail_ov_set_count_this_outer, 1)
        self.assertEqual(model._tail_ov_set_count, 2)

    def test_mu_one_gated_lambda_stays_zero(self):
        model = _build_toy("eplace", nets=self.NETS_K3, tail_mode="lse",
                           tail_mu=1.0)
        model.lam = torch.full_like(model.lam, 0.7)
        for _ in range(3):
            model.obj_and_grad_fn(self._pos(model))
        self.assertTrue(bool(torch.all(model.last_d == 0.0)))
        rho_pin = model.rho_pin()
        lam_new = (rho_pin * model.last_d).clone()
        self.assertTrue(bool(torch.all(lam_new == 0.0)))
        model.lam = lam_new
        model.assert_mu_one_gated_lambda_zero()

    def test_per_net_side_force_identity(self):
        # o0 toy positions; gamma small enough that LSE is HPWL-sharp so
        # the per-side ±μ·w identity is meaningful (ctor/o0 γ is too smooth).
        for nets in (self.NETS, self.NETS_K3):
            model = _build_toy("eplace", nets=nets, tail_mode="lse",
                               tail_mu=1.0)
            model.set_gamma_tail(1.0)
            stats = model.per_net_side_force_identity(self._pos(model))
            self.assertTrue(stats["ok"])
            self.assertGreater(stats["n_sharp"], 0)
        half = _build_toy("eplace", nets=self.NETS, tail_mode="lse",
                          tail_mu=0.25)
        half.set_gamma_tail(1.0)
        stats = half.per_net_side_force_identity(self._pos(half))
        self.assertTrue(stats["ok"])
        self.assertGreater(stats["n_sharp"], 0)

    def test_force_check_smooth_gamma_does_not_raise(self):
        model = _build_toy("eplace", nets=self.NETS_K3, tail_mode="lse",
                           tail_mu=1.0)
        model.set_gamma_tail(1669.688)
        stats = model.per_net_side_force_identity(self._pos(model))
        self.assertTrue(stats["ok"])
        self.assertEqual(stats["n_sharp"], 0)
        self.assertGreater(stats["n_smooth"], 0)
        self.assertGreater(stats["max_tail_resid"], 1e-3)

    def test_force_check_shared_pin_does_not_raise(self):
        # NETS shares node 0 across a 2-pin and a 3-pin net -- the gun
        # failure mode when a full-graph backward mixed neighbor forces.
        model = _build_toy("eplace", nets=self.NETS, tail_mode="lse",
                           tail_mu=1.0)
        model.set_gamma_tail(1.0)
        stats = model.per_net_side_force_identity(self._pos(model))
        self.assertTrue(stats["ok"])
        self.assertGreater(stats["n_sharp"], 0)
        for _ in range(2):
            model.obj_and_grad_fn(self._pos(model))
        stats = model.per_net_side_force_identity(self._pos(model))
        self.assertTrue(stats["ok"])
        self.assertGreater(stats["n_sharp"], 0)

    def test_initialize_density_weight_uses_total_wl_when_tail_on(self):
        try:
            from dreamplace.wa_gamma_schedule import gamma_tail_from_overflow
        except ImportError:
            from wa_gamma_schedule import gamma_tail_from_overflow
        off = _build_toy("eplace", nets=self.NETS)
        explicit = _build_toy("eplace", nets=self.NETS, tail_mode="off")
        off.initialize_density_weight(off.data_collections.pos[0])
        explicit.initialize_density_weight(explicit.data_collections.pos[0])
        self.assertEqual(float(off.density_weight),
                         float(explicit.density_weight))
        self.assertEqual(off.lamden0_num_measured, explicit.lamden0_num_measured)

        on = _build_toy("eplace", nets=self.NETS_K3, tail_mode="lse",
                        tail_mu=1.0)
        pos = on.data_collections.pos[0]
        self.assertIsNone(on.tail_ov)
        on.initialize_density_weight(pos)
        self.assertIsNone(on.tail_ov)
        self.assertAlmostEqual(
            float(on.gamma_tail), gamma_tail_from_overflow(1.0), places=3)
        total_l1 = on.lamden0_num_measured
        if pos.grad is not None:
            pos.grad.zero_()
        pin_pos = on.pin_pos_op(pos)
        wl, _d = on.moreau_op(pin_pos, torch.zeros_like(on.lam), on.rho_net)
        moreau_only = 0.0
        if wl.requires_grad:
            wl.backward()
            moreau_only = 0.0 if pos.grad is None else float(pos.grad.norm(p=1))
        self.assertLess(moreau_only, 1e-6)
        self.assertGreater(total_l1, moreau_only)
        self.assertGreater(total_l1, 1e-8)


class TestS2TwoPhase(unittest.TestCase):
    """S2: alm.tail_two_phase / alm.tail_gamma_cadence.

    Phase 1 is the full-dose tail model; ALMPlace intercepts the standard stop
    test, calls enter_tail_phase2() and re-runs the ALM machine as pure Moreau.
    These tests own the model-side contract.  The outer-loop reset sequence and
    the phase-2 re-melt arming flag (phase2_stop_armed) are local to
    ALMPlace.__call__ and need a closed outer loop, which the toy fixture has
    no hpwl_op / move_boundary_op for; both are verified on the G-0 run log
    ("ALM two-phase switch" / "stop armed" / "stop hold" anchors).
    """

    NETS = [[0, 1], [0, 2, 3]]          # one 2-pin net, one 3-pin net
    NETS_K3 = [[0, 1, 2], [0, 2, 3]]    # both nets at degree 3

    @staticmethod
    def _pos(model):
        return model.data_collections.pos[0].detach().clone().requires_grad_(True)

    def _phase1(self, nets=None, **extra):
        """The S2 config as the run json expresses it: wa, k>=2, mu=1."""
        kwargs = dict(tail_mode="wa", tail_degree_min=2, tail_mu=1.0,
                      tail_anneal="off", tail_two_phase="on",
                      tail_gamma_cadence="inner")
        kwargs.update(extra)
        return _build_toy("eplace",
                          nets=self.NETS_K3 if nets is None else nets,
                          **kwargs)

    # ---- key validation -------------------------------------------------

    def test_defaults_are_off(self):
        model = _build_toy("eplace", nets=self.NETS)
        self.assertEqual(model.tail_two_phase, "off")
        self.assertEqual(model.tail_gamma_cadence, "outer")
        self.assertEqual(model.tail_phase, 1)
        # and the attribute exists on the tail arm too, still at phase 1
        tail = _build_toy("eplace", nets=self.NETS, tail_mode="wa")
        self.assertEqual(tail.tail_two_phase, "off")
        self.assertEqual(tail.tail_phase, 1)

    def test_params_json_carries_no_s2_defaults(self):
        path = os.path.join(INSTALL_OR_SRC, "dreamplace", "params.json")
        with open(path) as f:
            payload = json.load(f)
        default = payload["alm"]["default"]
        for key in ("tail_two_phase", "tail_gamma_cadence"):
            self.assertNotIn(key, default)

    def test_illegal_two_phase_values_raise(self):
        for bad in ("yes", "ON", "On", "1", "", 1, True, None):
            alm = {"density_mode": "A", "density_model": "eplace",
                   "tail_mode": "wa", "tail_two_phase": bad}
            with self.assertRaisesRegex(
                    ValueError, "tail_two_phase must be",
                    msg="accepted %r" % (bad,)):
                _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_two_phase_on_requires_a_tail(self):
        alm = {"density_mode": "A", "density_model": "eplace",
               "tail_two_phase": "on"}
        with self.assertRaisesRegex(
                ValueError, r"requires alm\.tail_mode != 'off'"):
            _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_two_phase_on_rejects_the_ov_anneal(self):
        alm = {"density_mode": "A", "density_model": "eplace",
               "tail_mode": "wa", "tail_anneal": "ov",
               "tail_two_phase": "on"}
        with self.assertRaisesRegex(
                ValueError, r"requires alm\.tail_anneal='off'"):
            _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_two_phase_on_requires_eplace(self):
        # PHR (explicit) cannot host the two-phase tail switch.
        for alm in ({"density_mode": "A", "density_model": "phr",
                     "tail_mode": "wa", "tail_two_phase": "on"},
                    {"density_mode": "A", "density_model": "phr",
                     "tail_mode": "lse", "tail_two_phase": "on"}):
            with self.assertRaisesRegex(
                    ValueError, r"requires alm\.density_model='eplace'"):
                _init_raise(alm)

    def test_illegal_gamma_cadence_values_raise(self):
        for bad in ("step", "Inner", "outer_", "", 0, None):
            alm = {"density_mode": "A", "density_model": "eplace",
                   "tail_mode": "wa", "tail_gamma_cadence": bad}
            with self.assertRaisesRegex(
                    ValueError, "tail_gamma_cadence must be",
                    msg="accepted %r" % (bad,)):
                _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_gamma_cadence_inner_requires_a_tail(self):
        alm = {"density_mode": "A", "density_model": "eplace",
               "tail_gamma_cadence": "inner"}
        with self.assertRaisesRegex(
                ValueError, "tail_gamma_cadence='inner' requires"):
            _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_gamma_cadence_inner_requires_eplace(self):
        # the per-step retune lives on the eplace inner solver, so on PHR the
        # key would be a silent no-op -- fail fast instead
        for alm in ({"density_mode": "A", "tail_mode": "wa",
                     "tail_gamma_cadence": "inner"},
                    {"density_mode": "A", "density_model": "phr",
                     "tail_mode": "lse", "tail_gamma_cadence": "inner"}):
            with self.assertRaisesRegex(
                    ValueError, r"requires alm\.density_model='eplace'",
                    msg="accepted %r" % (alm,)):
                _init_raise(alm)
        # ...and the eplace arm still builds
        model = _build_toy("eplace", nets=self.NETS, tail_mode="wa",
                           tail_gamma_cadence="inner")
        self.assertEqual(model.tail_gamma_cadence, "inner")
        # "outer" (the default) stays legal on PHR
        phr = _build_toy("phr", nets=self.NETS, tail_mode="wa",
                         tail_gamma_cadence="outer")
        self.assertEqual(phr.tail_gamma_cadence, "outer")

    def test_legal_config_builds(self):
        model = self._phase1()
        self.assertEqual(model.tail_two_phase, "on")
        self.assertEqual(model.tail_gamma_cadence, "inner")
        self.assertEqual(model.tail_mode, "wa")
        self.assertEqual(model.tail_degree_min, 2)
        self.assertEqual(model.tail_phase, 1)

    # ---- mu and the weight split ---------------------------------------

    def test_phase1_is_full_dose_phase2_is_zero(self):
        model = self._phase1()
        w = model.net_weights.detach().clone()
        self.assertEqual(model.tail_mu_current(), 1.0)
        model.obj_and_grad_fn(self._pos(model))
        self.assertEqual(model.tail_mu_in_force, 1.0)
        # k>=2 gates every net here, so phase 1 is pure tail
        self.assertTrue(bool(torch.all(model.tail_gate > 0)))
        self.assertTrue(bool(torch.all(model.moreau_op.net_weights == 0.0)))
        self.assertTrue(torch.equal(model.tail_op.net_weights, w))

        model.enter_tail_phase2()
        self.assertEqual(model.tail_phase, 2)
        self.assertEqual(model.tail_mu_current(), 0.0)
        self.assertEqual(model.tail_mu_in_force, 0.0)
        # tensor-level: the full w is back on Moreau, the tail carries none
        self.assertTrue(torch.equal(model.moreau_op.net_weights, w))
        self.assertTrue(torch.equal(model.tail_op.net_weights,
                                    torch.zeros_like(w)))
        self.assertTrue(bool(torch.all(model.tail_net_mu == 0.0)))
        # the pristine w and rho_net are never scaled
        self.assertTrue(torch.equal(model.net_weights, w))
        self.assertTrue(bool(torch.all(model.rho_net > 0.0)))

    def test_phase2_survives_further_objective_calls(self):
        model = self._phase1()
        model.enter_tail_phase2()
        w = model.net_weights.detach().clone()
        for _ in range(3):
            obj, grad = model.obj_and_grad_fn(self._pos(model))
            self.assertTrue(bool(torch.isfinite(obj.detach()).all()))
            self.assertTrue(bool(torch.isfinite(grad).all()))
            # _wirelength_term refreshes every call; mu must stay pinned at 0
            self.assertEqual(model.tail_mu_in_force, 0.0)
            self.assertTrue(torch.equal(model.moreau_op.net_weights, w))
            self.assertEqual(float(model.last_tail_wl), 0.0)

    def test_phase2_ignores_tail_mu_and_the_anneal_ramp(self):
        # tail_anneal is forbidden with two_phase, so the ramp is exercised by
        # hand: even a reported overflow inside the ramp cannot revive the tail
        model = self._phase1(tail_mu=0.6)
        self.assertAlmostEqual(model.tail_mu_current(), 0.6, places=7)
        model.enter_tail_phase2()
        model.tail_anneal = "ov"
        model.set_tail_overflow(1.0)
        self.assertEqual(model.tail_mu_current(), 0.0)

    def test_enter_phase2_is_idempotent(self):
        model = self._phase1()
        model.enter_tail_phase2()
        w0 = model.moreau_op.net_weights.detach().clone()
        self.assertEqual(model.enter_tail_phase2(), 2)
        self.assertEqual(model.tail_phase, 2)
        self.assertTrue(torch.equal(model.moreau_op.net_weights, w0))

    def test_enter_phase2_requires_the_on_arm(self):
        model = _build_toy("eplace", nets=self.NETS, tail_mode="wa")
        self.assertEqual(model.tail_two_phase, "off")
        with self.assertRaises(RuntimeError):
            model.enter_tail_phase2()
        self.assertEqual(model.tail_phase, 1)

    # ---- F3(d): the per-outer counter must survive the switch -----------

    def test_enter_phase2_does_not_touch_the_per_outer_counter(self):
        model = self._phase1()
        # simulate the outer head having made its single set_tail_overflow
        model._tail_ov_set_count_this_outer = 0
        model.set_tail_overflow(0.07)
        self.assertEqual(model._tail_ov_set_count_this_outer, 1)
        lifetime = model._tail_ov_set_count

        model.enter_tail_phase2()

        self.assertEqual(model._tail_ov_set_count_this_outer, 1)
        self.assertEqual(model._tail_ov_set_count, lifetime)
        # the F3(d) assertion the outer loop runs after the log suffix
        ALMPlace.assert_tail_overflow_once_this_outer(model)
        ALMPlace.tail_log_suffix(model, 0.07)
        self.assertEqual(model._tail_ov_set_count_this_outer, 1)
        ALMPlace.assert_tail_overflow_once_this_outer(model)

    def test_schedule_tail_for_outer_still_holds_in_phase2(self):
        model = self._phase1()
        model.enter_tail_phase2()
        ALMPlace.schedule_tail_for_outer(model, 7, 1.0)
        self.assertEqual(model._tail_ov_set_count_this_outer, 1)
        ALMPlace.assert_tail_overflow_once_this_outer(model)
        # the schedule reports the phase-2 dose, not tail_mu
        self.assertEqual(model.tail_mu_current(), 0.0)

    # ---- F3(a): the mu=1 dual invariant is phase-gated ------------------

    def test_mu_one_lambda_assert_is_immune_in_phase2(self):
        model = self._phase1()
        model.lam = torch.full_like(model.lam, 0.7)
        self.assertEqual(model.tail_mu_in_force, 1.0)
        with self.assertRaises(RuntimeError):
            model.assert_mu_one_gated_lambda_zero()
        model.enter_tail_phase2()
        self.assertEqual(model.tail_mu_in_force, 0.0)
        model.assert_mu_one_gated_lambda_zero()   # must not raise

    def test_force_check_is_trivially_satisfied_in_phase2(self):
        model = self._phase1()
        model.enter_tail_phase2()
        model.set_gamma_tail(1.0)
        stats = model.per_net_side_force_identity(self._pos(model))
        self.assertTrue(stats["ok"])
        self.assertEqual(stats["max_tail_resid"], 0.0)

    # ---- G-1: the envelope mask must cover the whole netlist again ------

    def test_envelope_mask_covers_every_active_net_in_phase2(self):
        model = self._phase1()
        # phase 1: k>=2 gates every net, so no net keeps Moreau weight
        mask1 = model.envelope_active_pin_mask()
        self.assertFalse(bool(mask1.any()))

        model.enter_tail_phase2()
        mask2 = model.envelope_active_pin_mask()
        self.assertTrue(bool(mask2.all()))
        self.assertEqual(int(mask2.numel()), int(model.lam.numel()))

    def test_envelope_r1_equals_the_all_pin_r1_in_phase2(self):
        model = self._phase1()
        r_split = torch.linspace(
            -3.0, 5.0, int(model.lam.numel()),
            dtype=model.lam.dtype, device=model.lam.device)
        r1, r1_all = ALMPlace.envelope_r1(model, r_split)
        self.assertEqual(r1, 0.0)                      # phase 1: mask empty
        self.assertGreater(r1_all, 0.0)

        model.enter_tail_phase2()
        r1, r1_all = ALMPlace.envelope_r1(model, r_split)
        self.assertEqual(r1, r1_all)                   # phase 2: whole netlist
        self.assertGreater(r1, 0.0)

    # ---- lambda_den recalibration at the switch -------------------------

    def test_phase2_density_weight_matches_a_pure_moreau_run(self):
        """The switch's initialize_density_weight must reproduce a fresh
        pure-Moreau calibration, which is the whole point of redoing it."""
        ctrl = _build_toy("eplace", nets=self.NETS_K3)
        self.assertEqual(ctrl.tail_mode, "off")
        ctrl.initialize_density_weight(ctrl.data_collections.pos[0])

        s2 = self._phase1()
        pos = s2.data_collections.pos[0]
        s2.initialize_density_weight(pos)
        num_phase1 = s2.lamden0_num_measured
        dw_phase1 = float(s2.density_weight)

        s2.enter_tail_phase2()
        s2.initialize_density_weight(pos)
        num_phase2 = s2.lamden0_num_measured
        dw_phase2 = float(s2.density_weight)

        # phase 1 measured the tail force, phase 2 the Moreau force
        self.assertNotEqual(num_phase1, num_phase2)
        self.assertNotEqual(dw_phase1, dw_phase2)
        # and phase 2 lands exactly where a tail-free run does
        self.assertLess(
            abs(num_phase2 - ctrl.lamden0_num_measured)
            / max(abs(ctrl.lamden0_num_measured), 1e-30), 1e-5)
        self.assertLess(
            abs(dw_phase2 - float(ctrl.density_weight))
            / max(abs(float(ctrl.density_weight)), 1e-30), 1e-5)

    def test_phase2_objective_does_not_depend_on_gamma_tail(self):
        """Why _inner_solve_eplace may skip the gamma retune in phase 2."""
        model = self._phase1()
        model.enter_tail_phase2()
        model.set_gamma_tail(1.0)
        obj_a, grad_a = model.obj_and_grad_fn(self._pos(model))
        obj_a = obj_a.detach().clone()
        grad_a = grad_a.detach().clone()
        model.set_gamma_tail(1669.688)
        obj_b, grad_b = model.obj_and_grad_fn(self._pos(model))
        self.assertTrue(torch.equal(obj_a, obj_b.detach()))
        self.assertTrue(torch.equal(grad_a, grad_b.detach()))

    # ---- ALMPlace-side predicates and logging ---------------------------

    def test_alm_place_phase_predicates(self):
        off = _build_toy("eplace", nets=self.NETS, tail_mode="wa")
        self.assertFalse(ALMPlace.two_phase_on(off))
        self.assertFalse(ALMPlace.in_tail_phase2(off))
        # a stray tail_phase on the off arm must not arm the S2 branches
        off.tail_phase = 2
        self.assertFalse(ALMPlace.two_phase_on(off))
        self.assertFalse(ALMPlace.in_tail_phase2(off))
        # a stub with none of the attributes reads as "off" (inner-loop path)
        self.assertFalse(ALMPlace.two_phase_on(_NS()))
        self.assertFalse(ALMPlace.in_tail_phase2(_NS()))

        on = self._phase1()
        self.assertTrue(ALMPlace.two_phase_on(on))
        self.assertFalse(ALMPlace.in_tail_phase2(on))
        on.enter_tail_phase2()
        self.assertTrue(ALMPlace.in_tail_phase2(on))

    def test_log_suffix_carries_tail_phase_only_on_the_on_arm(self):
        off = _build_toy("eplace", nets=self.NETS, tail_mode="wa")
        self.assertNotIn("tail_phase", ALMPlace.tail_log_suffix(off, 0.3))
        bare = _build_toy("eplace", nets=self.NETS)
        self.assertEqual(ALMPlace.tail_log_suffix(bare, 0.3), "")

        on = self._phase1()
        self.assertIn("tail_phase=1", ALMPlace.tail_log_suffix(on, 0.3))
        on.enter_tail_phase2()
        suffix = ALMPlace.tail_log_suffix(on, 0.3)
        self.assertIn("tail_phase=2", suffix)
        self.assertIn("tail_mu=0", suffix)

    # ---- default-path regression ---------------------------------------

    def test_omitting_the_s2_keys_is_bit_identical_to_explicit_off(self):
        absent = _build_toy("eplace", nets=self.NETS, tail_mode="wa",
                            tail_mu=1.0)
        explicit = _build_toy("eplace", nets=self.NETS, tail_mode="wa",
                              tail_mu=1.0, tail_two_phase="off",
                              tail_gamma_cadence="outer")
        obj_a, grad_a = absent.obj_and_grad_fn(self._pos(absent))
        obj_b, grad_b = explicit.obj_and_grad_fn(self._pos(explicit))
        self.assertTrue(torch.equal(obj_a.detach(), obj_b.detach()))
        self.assertTrue(torch.equal(grad_a.detach(), grad_b.detach()))
        self.assertTrue(torch.equal(absent.moreau_op.net_weights,
                                    explicit.moreau_op.net_weights))
        self.assertTrue(torch.equal(absent.tail_op.net_weights,
                                    explicit.tail_op.net_weights))
        self.assertTrue(torch.equal(absent.rho_net, explicit.rho_net))
        self.assertEqual(ALMPlace.tail_log_suffix(absent, 0.3),
                         ALMPlace.tail_log_suffix(explicit, 0.3))

    def test_tail_off_arm_is_untouched_by_the_s2_keys(self):
        model = _build_toy("eplace", nets=self.NETS, tail_gamma_cadence="outer",
                           tail_two_phase="off")
        self.assertEqual(model.tail_mode, "off")
        self.assertIs(model.moreau_op.net_weights, model.net_weights)
        self.assertIsNone(model.tail_op)
        self.assertEqual(ALMPlace.tail_log_suffix(model, 0.3), "")


class TestF3TailEqTolerance(unittest.TestCase):
    """S2 G-0: the F3(b) ±μw side identity at the sharpness-gate boundary.

    The gate admits a net at softmax mass M >= 1-1e-3, where the identity is
    only worth mu*w*((1-M)+B) -- 2e-3 on a 2-pin net, twice the old flat
    atol=1e-3.  The first wa run with tail_degree_min=2 put 2-pin nets under
    the check for the first time and three of them landed in that band
    (adaptec1 o0: nets 37448/115732/95779, resid 1.48e-3..2.00e-3, all
    degree 2, all reproduced to 8 digits by the exact algebra in float64).
    """

    WIDE = [[0, 1], [2, 3]]     # two 2-pin nets: the two-level worst case

    @staticmethod
    def _pos(model):
        return model.data_collections.pos[0].detach().clone().requires_grad_(True)

    def _wide_wa(self, mass=1200.0):
        """A wa model whose 2-pin nets sit just inside the sharpness gate.

        span/gamma = ln(mass) puts the max-side softmax mass at
        mass/(mass+1), so the EXACT residual is 2/(mass+1).  mass=1200 gives
        M=0.999167 (inside the 0.999 gate) and resid=1.665e-3 -- the same band
        as adaptec1 net 95779, and above the old flat atol.
        """
        xs = [0.0, 40.0, 0.0, 40.0]
        ys = [0.0, 0.0, 0.0, 0.0]
        model = _build_toy("eplace", nets=self.WIDE, xs=xs, ys=ys,
                           tail_mode="wa", tail_degree_min=2, tail_mu=1.0)
        model.set_gamma_tail(40.0 / math.log(mass))
        return model

    def test_slack_is_the_exact_two_level_algebra(self):
        # 2-pin net at mass M: B = 1-M exactly, so slack = 2(1-M)
        for m in (0.999, 0.9995, 0.99999):
            self.assertAlmostEqual(pom.tail_eq_slack(1.0, m, 1.0 - m),
                                   2.0 * (1.0 - m), places=12)
        # scales with mu*w, never negative
        self.assertAlmostEqual(pom.tail_eq_slack(0.25, 0.999, 0.001),
                               0.25 * 0.002, places=12)
        self.assertEqual(pom.tail_eq_slack(1.0, 1.0, 0.0), 0.0)
        self.assertGreaterEqual(pom.tail_eq_slack(1.0, 0.999, 0.001), 0.0)

    def test_slack_is_bounded_by_the_sharpness_gate(self):
        # the gate is mass >= 1-1e-3, so the slack it can ever admit is 2e-3
        worst = pom.tail_eq_slack(1.0, 1.0 - 1e-3, 1e-3)
        self.assertLessEqual(worst, 2e-3 + 1e-12)
        # ...which is why a flat atol=1e-3 was unsatisfiable at the boundary
        self.assertGreater(worst, 1e-3)

    def test_tolerance_still_rejects_a_wiring_error(self):
        """Canary: the widened tolerance must not swallow O(1) deviations."""
        atol = 1e-3
        tol = atol + pom.tail_eq_slack(1.0, 1.0 - 1e-3, 1e-3)
        self.assertLess(tol, 3.1e-3)
        # a mis-scaled mu / wrong weight split / wrong gamma moves the side
        # force by O(mu*w); every such magnitude must still be caught
        for wiring_error in (1.0, 0.5, 0.1, 0.05):
            self.assertGreater(wiring_error, tol)
        self.assertGreater(1.0 / tol, 300.0)      # >=10x was the requirement

    def test_wa_wide_two_pin_nets_pass_in_float32(self):
        """The G-0 regression: this configuration used to hard-raise."""
        model = self._wide_wa()
        self.assertEqual(model.net_weights.dtype, torch.float32)
        stats = model.per_net_side_force_identity(self._pos(model))
        self.assertTrue(stats["ok"])
        self.assertGreater(stats["n_sharp"], 0)
        # the residual really is above the OLD flat atol -- without the exact
        # slack this assertion would have raised, which is the G-0 failure
        self.assertGreater(stats["max_tail_resid"], 1e-3)
        self.assertLess(stats["max_tail_resid"], 2.1e-3)

    def test_residual_matches_the_exact_algebra_across_the_band(self):
        # sweep the gate boundary; every point must pass and stay on 2/(m+1)
        for mass in (1001.0, 1200.0, 1500.0, 3000.0, 20000.0):
            model = self._wide_wa(mass)
            stats = model.per_net_side_force_identity(self._pos(model))
            self.assertTrue(stats["ok"], "mass=%g raised" % mass)
            if stats["n_sharp"]:
                predicted = 2.0 / (mass + 1.0)
                self.assertLess(
                    abs(stats["max_tail_resid"] - predicted) / predicted, 1e-3,
                    "mass=%g resid=%g predicted=%g"
                    % (mass, stats["max_tail_resid"], predicted))

    def test_float64_does_not_collapse_the_residual(self):
        """It is analytic, not roundoff -- the H1/H2 discriminator."""
        gamma = 40.0 / math.log(1200.0)
        out = {}
        for dt in (torch.float32, torch.float64):
            coords = torch.tensor([0.0, 40.0], dtype=dt)
            a = torch.softmax(coords / gamma, dim=0)
            b = torch.softmax(-coords / gamma, dim=0)
            g = a - b                                  # mu*w = 1
            out[dt] = abs(float(g[coords == coords.max()].sum()) - 1.0)
        self.assertGreater(out[torch.float64], 1e-3)   # does NOT collapse
        self.assertLess(abs(out[torch.float32] - out[torch.float64]), 1e-6)
        self.assertAlmostEqual(out[torch.float64], 2.0 / 1201.0, places=6)

    # ---- canaries: the guards with real wiring-detection power ----------

    def test_canary_mis_split_moreau_weights_still_raises(self):
        model = self._wide_wa()
        pos = self._pos(model)
        self.assertTrue(model.per_net_side_force_identity(pos)["ok"])
        # freeze the split so the corruption survives the refresh, then give
        # Moreau the full w it must NOT have at mu=1
        model._refresh_tail_weights = lambda: None
        model.moreau_op.net_weights = model.net_weights.clone()
        with self.assertRaisesRegex(RuntimeError, "moreau weight identity"):
            model.per_net_side_force_identity(pos)

    def test_canary_nonzero_d_on_mu_one_nets_still_raises(self):
        model = self._wide_wa()
        pos = self._pos(model)
        model.last_d = torch.full_like(model.lam, 0.5)
        with self.assertRaisesRegex(RuntimeError, "last_d"):
            model.per_net_side_force_identity(pos)


class TestS3Finisher(unittest.TestCase):
    """S3: alm.tail_phase2_eta_t + the phase-2 divergence-guard semantics.

    S2 ran phase 2 by replaying the ctrl melt (eta_t=40, t0=834.844) on the
    dense placement phase 1 handed over; it tore (ov 0.0444 -> 0.651 in one
    round) and then span 25 rollback-and-blow-up rounds because the guard's
    window was sized for the whole run and its only action was a rollback.
    S3 gives phase 2 the R13a finisher strength and lets the guard end it.

    Covered here, because they are pure/model-side:
      * the key's default, its validation and its default-path innocence;
      * derive_rho_homotopy -- bit-equality with the pre-S3 inline arithmetic
        and reproduction of the r16d ctrl log's homotopy line;
      * _check_divergence's phase2 window narrowing, on both the explicit-key
        and the legacy-derivation branches.

    NOT covered here -- honest gap.  Five pieces of S3 are local variables and
    control flow inside ALMPlace.__call__'s outer loop: the switch-block
    re-derivation (rho0/rho_end/kappa_rho rebinding + model.eplace_rho_end),
    the re-pinning of the R19 anneal endpoints that goes with it, the
    phase2_outer_count OR-arm, the divergence-exit break, and the best-metric
    append that keeps all_metrics[-1] describing the pos that break actually
    returns.  Driving them needs a closed outer loop -- hpwl_op,
    move_boundary_op, a real density op, an optimizer that actually moves cells
    -- which the toy fixture has none of, and faking one would test the fake.
    They are verified on the G-0 run log instead, via these anchors:
      * "ALM two-phase finisher schedule: t0=... kappa_rho=... rho0=..."
        (exactly once, and IMMEDIATELY BEFORE the "ALM two-phase switch" line
        of the same round -- the schedule is derived at the top of the switch
        block, ALMPlace.py:965, and the switch summary is logged at its end,
        ALMPlace.py:1024; its t0 must equal eta_t_p2 * bin_size, and the
        switch line's "rho=X->Y" Y must equal this line's rho0);
      * model.set_rho_homotopy(rho0, rho_end) right after that log
        (ALMPlace.py:981) has NO log line of its own -- the schedule line's
        five-tuple IS its anchor, since it is called with the rho0/rho_end
        printed there.  Semantics, not numerics: it re-pins the endpoints the
        R19 anneal measures progress against, so that if the anneal arm
        (alm.rho_net_scale_anneal='rho', off in S3) is ever combined with
        two-phase, phase 2 starts at p == 0 instead of inheriting phase 1's
        endpoints.  With the anneal off it is inert -- the _rebuild_rho_net it
        triggers is overwritten by the set_rho_bar two lines down before any
        reader, so no log line can distinguish it and none is expected;
      * "ALM two-phase stop armed (finisher matured) outer=... ov=..."
        (the OR-arm; the re-melt wording means the old branch fired);
      * "ALM stop: divergence outer=... HPWL=... overflow=..." followed by
        "ALM GP finished reason=divergence" (at most one, and never more
        than one "ALM divergence: rollback" line after it);
      * "ALM divergence exit returns best_pos: HPWL=... overflow=..."
        immediately before that stop line -- its overflow must be <= every
        overflow logged since the switch (it IS best_metric), and it is what
        the final GP/legalize metric should agree with, whereas the stop
        line deliberately keeps the divergent trigger values.
    """

    NETS = [[0, 1], [0, 2, 3]]

    # ---- adaptec1 ctrl constants (docs/dev/archive/adaptec1_r16d_eplace) ----
    # die area = (0, 0, 10692, 10680) over 512x512 bins, so
    # bin_size = 0.5*(bin_size_x + bin_size_y) = 20.87109375 exactly.
    CTRL_BIN_SIZE = 0.5 * (10692.0 / 512 + 10680.0 / 512)
    CTRL_N_EFF = 216930          # net_mask.sum(), from the r18/r19 n_active log
    CTRL_HPWL0 = 5.30036e7       # the hpwl0 that reproduces t_end to 6 digits
    CTRL_ALM = dict(eta_t=40.0, delta_gap=0.01, ramp_rounds=40)

    @staticmethod
    def _pos(model):
        return model.data_collections.pos[0].detach().clone().requires_grad_(True)

    def _two_phase(self, **extra):
        """The S2/S3 run config: wa tail, k>=2, mu=1, two-phase on."""
        kwargs = dict(tail_mode="wa", tail_degree_min=2, tail_mu=1.0,
                      tail_anneal="off", tail_two_phase="on",
                      tail_gamma_cadence="inner")
        kwargs.update(extra)
        return _build_toy("eplace", nets=self.NETS, **kwargs)

    # ---- key validation -------------------------------------------------

    def test_default_is_zero_on_every_arm(self):
        for model in (_build_toy("eplace", nets=self.NETS),
                      _build_toy("phr", nets=self.NETS),
                      _build_toy("eplace", nets=self.NETS, tail_mode="wa"),
                      self._two_phase()):
            self.assertEqual(model.tail_phase2_eta_t, 0.0)
            self.assertIsInstance(model.tail_phase2_eta_t, float)

    def test_params_json_carries_no_s3_default(self):
        path = os.path.join(INSTALL_OR_SRC, "dreamplace", "params.json")
        with open(path) as f:
            payload = json.load(f)
        self.assertNotIn("tail_phase2_eta_t", payload["alm"]["default"])

    def test_negative_raises(self):
        for bad in (-1.0, -4, -1e-12):
            alm = {"density_mode": "A", "density_model": "eplace",
                   "tail_mode": "wa", "tail_two_phase": "on",
                   "tail_phase2_eta_t": bad}
            with self.assertRaisesRegex(
                    ValueError, r"tail_phase2_eta_t must be >= 0",
                    msg="accepted %r" % (bad,)):
                _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_non_numeric_raises(self):
        for bad in ("on", "", None, [], {}, float("nan"), float("inf")):
            alm = {"density_mode": "A", "density_model": "eplace",
                   "tail_mode": "wa", "tail_two_phase": "on",
                   "tail_phase2_eta_t": bad}
            with self.assertRaisesRegex(
                    ValueError, r"tail_phase2_eta_t must be a finite float",
                    msg="accepted %r" % (bad,)):
                _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_positive_requires_two_phase_on(self):
        # absent, and explicitly 'off' -- a finisher schedule with no phase 2
        # to apply it to is a silent no-op, so fail fast instead
        for extra in ({}, {"tail_two_phase": "off"}):
            alm = {"density_mode": "A", "density_model": "eplace",
                   "tail_mode": "wa", "tail_phase2_eta_t": 4.0}
            alm.update(extra)
            with self.assertRaisesRegex(
                    ValueError, r"requires alm\.tail_two_phase='on'",
                    msg="accepted %r" % (alm,)):
                _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_positive_on_the_two_phase_arm_stores(self):
        for eta in (4.0, 4, 0.5, 40.0):
            model = self._two_phase(tail_phase2_eta_t=eta)
            self.assertEqual(model.tail_phase2_eta_t, float(eta))
        # explicit 0.0 is legal everywhere, including off the two-phase arm
        self.assertEqual(
            _build_toy("eplace", nets=self.NETS,
                       tail_phase2_eta_t=0.0).tail_phase2_eta_t, 0.0)

    def test_key_does_not_touch_the_objective(self):
        """Default-path innocence: only ALMPlace's switch block reads it."""
        absent = self._two_phase()
        explicit = self._two_phase(tail_phase2_eta_t=4.0)
        obj_a, grad_a = absent.obj_and_grad_fn(self._pos(absent))
        obj_b, grad_b = explicit.obj_and_grad_fn(self._pos(explicit))
        self.assertTrue(torch.equal(obj_a.detach(), obj_b.detach()))
        self.assertTrue(torch.equal(grad_a.detach(), grad_b.detach()))
        self.assertTrue(torch.equal(absent.rho_net, explicit.rho_net))
        self.assertEqual(ALMPlace.tail_log_suffix(absent, 0.3),
                         ALMPlace.tail_log_suffix(explicit, 0.3))

    # ---- derive_rho_homotopy --------------------------------------------

    @staticmethod
    def _inline_pre_s3(eta_t, bin_size, hpwl0, n_eff, delta_gap, ramp_rounds):
        """The pre-S3 ALMPlace.__call__ block, transcribed operation by
        operation.  Equality with derive_rho_homotopy must be EXACT."""
        t0 = float(eta_t) * bin_size
        t_end = float(delta_gap) * (hpwl0 / n_eff)
        t_end = max(t_end, 1e-6)
        kappa_rho = (t0 / t_end) ** (1.0 / max(ramp_rounds, 1))
        rho0 = 1.0 / t0
        rho_end = 1.0 / t_end
        return t0, t_end, kappa_rho, rho0, rho_end

    def test_extraction_is_bit_identical_to_the_inline_block(self):
        cases = [
            (40.0, self.CTRL_BIN_SIZE, self.CTRL_HPWL0, self.CTRL_N_EFF,
             0.01, 40),
            (4.0, self.CTRL_BIN_SIZE, 7.049e7, self.CTRL_N_EFF, 0.01, 40),
            (4.0, 1.739255, 3.0e6, 1, 0.01, 20),        # defaults-ish
            (0.5, 20.87109375, 1.0, 216930, 0.01, 1),   # t_end floor bites
            (4.0, 8.0, 1e-30, 7, 0.01, 20),             # t_end floor at 1e-6
        ]
        for case in cases:
            got = ALMPlace.derive_rho_homotopy(*case)
            want = self._inline_pre_s3(*case)
            for g, w, name in zip(got, want,
                                  ("t0", "t_end", "kappa_rho", "rho0",
                                   "rho_end")):
                self.assertEqual(g, w, "%s differs on %r" % (name, (case,)))

    def test_ctrl_inputs_reproduce_the_r16d_homotopy_line(self):
        """docs/dev/archive/adaptec1_r16d_eplace.log:29

        ALM rho homotopy: t0=834.844 t_end=2.44335 K_ramp=40 kappa_rho=1.15702
        ...and outer 0 then logs rho=0.00119783 (= rho0), rho_end=0.409274.
        """
        t0, t_end, kappa, rho0, rho_end = ALMPlace.derive_rho_homotopy(
            self.CTRL_ALM["eta_t"], self.CTRL_BIN_SIZE, self.CTRL_HPWL0,
            self.CTRL_N_EFF, self.CTRL_ALM["delta_gap"],
            self.CTRL_ALM["ramp_rounds"])
        # the %g the log itself printed, digit for digit
        self.assertEqual("%g" % t0, "834.844")
        self.assertEqual("%g" % t_end, "2.44335")
        self.assertEqual("%g" % kappa, "1.15702")
        self.assertEqual("%g" % rho0, "0.00119783")
        self.assertEqual("%g" % rho_end, "0.409274")
        # ...and to 1e-5 relative against the logged values
        for got, want in ((t0, 834.844), (t_end, 2.44335), (kappa, 1.15702),
                          (rho_end, 0.409274)):
            self.assertLess(abs(got - want) / want, 1e-5)
        # t0 is exactly eta_t * bin_size, no rounding in between
        self.assertEqual(t0, 40.0 * self.CTRL_BIN_SIZE)

    def test_finisher_eta4_is_the_r13a_strength(self):
        """eta_t=4 at the same HPWL: t0 drops 10x, the gap target is intact."""
        ctrl = ALMPlace.derive_rho_homotopy(
            40.0, self.CTRL_BIN_SIZE, self.CTRL_HPWL0, self.CTRL_N_EFF,
            0.01, 40)
        t0, t_end, kappa, rho0, rho_end = ALMPlace.derive_rho_homotopy(
            4.0, self.CTRL_BIN_SIZE, self.CTRL_HPWL0, self.CTRL_N_EFF,
            0.01, 40)
        self.assertEqual(t0, 4.0 * self.CTRL_BIN_SIZE)
        self.assertEqual(rho0, 1.0 / t0)
        self.assertEqual(kappa, (t0 / t_end) ** (1.0 / 40))
        # eta_t moves the START only: t_end/rho_end are a function of
        # delta_gap and hpwl0, which the switch passes through / re-measures
        self.assertEqual(t_end, ctrl[1])
        self.assertEqual(rho_end, ctrl[4])
        # a 10x colder start is a 10x larger rho0 and a slower ramp
        self.assertAlmostEqual(rho0 / ctrl[3], 10.0, places=9)
        self.assertLess(kappa, ctrl[2])
        self.assertGreater(kappa, 1.0)

    def test_phase2_endpoints_at_the_s2_switch_point(self):
        """What the switch will actually derive at the S2 hand-over.

        adaptec1 S2 switched at outer=15 with HPWL=7.049e7
        (docs/dev/archive/adaptec1_s2_twophase.log:139), where S2 replayed
        rho0=0.00119783 -- the ctrl melt on a placement at ov=0.0444.  The S3
        finisher starts 10x warmer in rho and ramps at 1.08 rather than 1.16.
        """
        t0, t_end, kappa, rho0, rho_end = ALMPlace.derive_rho_homotopy(
            4.0, self.CTRL_BIN_SIZE, 7.049e7, self.CTRL_N_EFF, 0.01, 40)
        self.assertAlmostEqual(t0, 83.484375, places=6)
        self.assertAlmostEqual(t_end, 0.01 * (7.049e7 / self.CTRL_N_EFF),
                               places=12)
        self.assertEqual(rho0, 1.0 / t0)
        self.assertEqual(rho_end, 1.0 / t_end)
        # the S2 replay value, for contrast: 10x colder start
        self.assertAlmostEqual(rho0, 10.0 * 0.0011978289350552125, places=12)
        self.assertLess(kappa, 1.09)
        self.assertGreater(kappa, 1.08)
        # the ramp still ends strictly above where it starts
        self.assertGreater(rho_end, rho0)

    def test_t_end_floor_and_ramp_floor(self):
        # hpwl0 -> 0 must not divide by zero downstream
        _t0, t_end, _k, _r0, rho_end = ALMPlace.derive_rho_homotopy(
            4.0, 8.0, 0.0, 5, 0.01, 20)
        self.assertEqual(t_end, 1e-6)
        self.assertEqual(rho_end, 1e6)
        # ramp_rounds 0 must not divide by zero either (max(.., 1))
        a = ALMPlace.derive_rho_homotopy(4.0, 8.0, 1e6, 5, 0.01, 0)
        b = ALMPlace.derive_rho_homotopy(4.0, 8.0, 1e6, 5, 0.01, 1)
        self.assertEqual(a, b)

    # ---- divergence guard: the phase-2 window ---------------------------

    @staticmethod
    def _blowup(n):
        """A monotone tear-up: HPWL 2e7 -> 4e7 while overflow 0.5 -> 1.4.

        Every prefix long enough to fill the window trips the first branch
        ("overflow increases too much"), so the ONLY thing under test is how
        many samples the guard demands.
        """
        return [[2.0e7 + 5.0e5 * i, 0.5 + 0.0225 * i] for i in range(n)]

    @staticmethod
    def _best():
        best = _NS(hpwl=torch.tensor(1.0e7),
                   overflow=torch.tensor([0.05]))
        return [best]

    def _fires(self, n, phase2, **alm_extra):
        alm = {"outer_rounds": 80}
        alm.update(alm_extra)
        params = _NS(alm=alm, stop_overflow=0.07, routability_opt_flag=0)
        place = _StubPlace()
        return place._check_divergence(
            self._blowup(n), self._best(), params, phase2=phase2)

    def test_explicit_window_default_path_is_unchanged(self):
        # divergence_window=40 is the S2/S3 run json; phase2=False must still
        # demand all 40 samples, exactly as before S3
        self.assertFalse(self._fires(39, False, divergence_window=40))
        self.assertTrue(self._fires(40, False, divergence_window=40))
        # ...and the default kwarg is False, so an S2-era call site is too
        params = _NS(alm={"outer_rounds": 80, "divergence_window": 40},
                     stop_overflow=0.07, routability_opt_flag=0)
        place = _StubPlace()
        self.assertFalse(
            place._check_divergence(self._blowup(39), self._best(), params))
        self.assertTrue(
            place._check_divergence(self._blowup(40), self._best(), params))

    def test_phase2_quarters_the_explicit_window(self):
        # 40 // 4 = 10
        self.assertFalse(self._fires(9, True, divergence_window=40))
        self.assertTrue(self._fires(10, True, divergence_window=40))
        # the same history, same params, phase1 vs phase2 -- the flag is the
        # only difference, and it is the whole difference
        self.assertFalse(self._fires(10, False, divergence_window=40))

    def test_phase2_quarters_the_legacy_derivation_too(self):
        # no divergence_window key: min(50, max(80 // 2, 5)) = 40 -> 10
        self.assertFalse(self._fires(39, False))
        self.assertTrue(self._fires(40, False))
        self.assertFalse(self._fires(9, True))
        self.assertTrue(self._fires(10, True))

    def test_phase2_window_has_a_floor_of_five(self):
        # outer_rounds=30 (the default): min(50, max(15, 5)) = 15, and
        # 15 // 4 = 3 -- the floor lifts it back to 5
        self.assertFalse(self._fires(14, False, outer_rounds=30))
        self.assertTrue(self._fires(15, False, outer_rounds=30))
        self.assertFalse(self._fires(4, True, outer_rounds=30))
        self.assertTrue(self._fires(5, True, outer_rounds=30))
        # even an explicitly tiny window cannot go below 5 in phase 2
        self.assertFalse(self._fires(4, True, outer_rounds=30,
                                     divergence_window=6))
        self.assertTrue(self._fires(5, True, outer_rounds=30,
                                    divergence_window=6))

    def test_phase2_window_changes_nothing_but_the_length(self):
        """A calm trajectory stays calm at the shorter window."""
        calm = [[1.0e7, 0.05] for _ in range(40)]
        params = _NS(alm={"outer_rounds": 80, "divergence_window": 40},
                     stop_overflow=0.07, routability_opt_flag=0)
        place = _StubPlace()
        for phase2 in (False, True):
            self.assertFalse(
                place._check_divergence(calm, self._best(), params,
                                        phase2=phase2))
        # and an empty history never fires, in either phase
        for phase2 in (False, True):
            self.assertFalse(
                place._check_divergence([], self._best(), params,
                                        phase2=phase2))

    def test_phase2_still_needs_a_best_metric(self):
        params = _NS(alm={"outer_rounds": 80, "divergence_window": 40},
                     stop_overflow=0.07, routability_opt_flag=0)
        place = _StubPlace()
        self.assertFalse(
            place._check_divergence(self._blowup(40), [None], params,
                                    phase2=True))


class TestRhoOvEnd(unittest.TestCase):
    """S1ovE: alm.rho_ov_end — ov-map endpoint; 0 inherits rho_end."""

    def test_params_json_carries_no_rho_ov_end_default(self):
        path = os.path.join(INSTALL_OR_SRC, "dreamplace", "params.json")
        with open(path) as f:
            payload = json.load(f)
        self.assertNotIn("rho_ov_end", payload["alm"]["default"])

    def test_negative_raises(self):
        alm = {"density_mode": "A", "density_model": "eplace",
               "rho_overflow_gate": "ov", "rho_ov_end": -0.1}
        with self.assertRaises(ValueError):
            _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_non_numeric_raises(self):
        alm = {"density_mode": "A", "density_model": "eplace",
               "rho_overflow_gate": "ov", "rho_ov_end": "on"}
        with self.assertRaises(ValueError):
            _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_requires_ov_gate(self):
        alm = {"density_mode": "A", "density_model": "eplace",
               "rho_overflow_gate": "rising", "rho_ov_end": 0.05}
        with self.assertRaises(ValueError):
            _init_raise(alm, _NS(num_filler_nodes=4, regions=[]))

    def test_default_zero_and_ov_gate_ok(self):
        model = _build_toy("eplace", rho_overflow_gate="ov")
        self.assertEqual(model.rho_ov_end, 0.0)

    def test_resolve_map_end(self):
        self.assertEqual(
            ALMPlace.resolve_rho_ov_map_end(0, 0.001, 0.4), 0.4)
        self.assertEqual(
            ALMPlace.resolve_rho_ov_map_end(0.053, 0.001, 0.4), 0.053)
        with self.assertRaises(ValueError):
            ALMPlace.resolve_rho_ov_map_end(0.5, 0.001, 0.4)
        with self.assertRaises(ValueError):
            ALMPlace.resolve_rho_ov_map_end(0.0005, 0.001, 0.4)

    def test_progress_endpoint_passthrough(self):
        rho, p = pom.PlaceObjALM.rho_from_overflow_progress(
            0.07, 0.98, 0.07, 0.0012, 0.0531187)
        self.assertAlmostEqual(p, 1.0, places=12)
        self.assertAlmostEqual(rho, 0.0531187, places=12)


class TestRhoFromDeltaInvariant(unittest.TestCase):
    """Unit tests for PlaceObjALM.rho_from_delta_invariant."""

    RHO0 = 0.001198
    RHO_END = 0.409
    OV0 = 0.98
    STOP = 0.07
    N_EFF = 216930
    DELTA_END = 0.01

    def _call(self, overflow, W, W0, rho, kappa_rho=1e9, n_eff=None,
              rho0=None, rho_end=None):
        if n_eff is None:
            n_eff = self.N_EFF
        if rho0 is None:
            rho0 = self.RHO0
        if rho_end is None:
            rho_end = self.RHO_END
        return pom.PlaceObjALM.rho_from_delta_invariant(
            overflow, self.OV0, self.STOP,
            W, W0, n_eff,
            rho, rho0, rho_end, kappa_rho, self.DELTA_END)

    def test_w_eq_w0_isomorphic_with_rho_from_overflow_progress(self):
        """W==W0: new_rho must equal rho_ov from rho_from_overflow_progress to 12 places."""
        W = 5.0e7
        # test at a few overflow values
        for ov in (0.98, 0.50, 0.07):
            rho_ov, p_ref = pom.PlaceObjALM.rho_from_overflow_progress(
                ov, self.OV0, self.STOP, self.RHO0, self.RHO_END)
            # Use very large kappa so clip does not bind
            new_rho, p_dv, _, _ = self._call(ov, W, W0=W, rho=rho_ov, kappa_rho=1e9)
            self.assertAlmostEqual(new_rho, rho_ov, places=12,
                msg="ov=%g: new_rho=%g rho_ov=%g" % (ov, new_rho, rho_ov))
            self.assertAlmostEqual(p_dv, p_ref, places=12,
                msg="ov=%g: p_dv=%g p_ref=%g" % (ov, p_dv, p_ref))

    def test_w_eq_w0_clip_identity_when_at_target(self):
        """W==W0, current rho already at target, kappa=1.16: clip is identity."""
        W = 5.0e7
        ov = 0.50
        rho_ov, _ = pom.PlaceObjALM.rho_from_overflow_progress(
            ov, self.OV0, self.STOP, self.RHO0, self.RHO_END)
        new_rho, _, _, _ = self._call(ov, W, W0=W, rho=rho_ov, kappa_rho=1.16)
        self.assertAlmostEqual(new_rho, rho_ov, places=12)

    def test_w_double_w0_p0_floor(self):
        """W=2*W0, p=0 (ov high=ov0): target = rho0/2 < rho0; clip floors to rho0."""
        W0 = 5.0e7
        W = 2.0 * W0
        ov = self.OV0  # p=0
        # rho starts at rho0
        new_rho, p_dv, _, _ = self._call(ov, W, W0=W0, rho=self.RHO0, kappa_rho=1.16)
        self.assertAlmostEqual(p_dv, 0.0, places=12)
        # target = rho_ov * (W0/W) = rho0 * 0.5 < rho0; lo = max(rho0, rho0/kappa)=rho0
        self.assertAlmostEqual(new_rho, self.RHO0, places=10)

    def test_target_far_above_rho_clips_at_rho_times_kappa(self):
        """Target >> current rho: one step limited to rho*kappa (and <= rho_end)."""
        W = 5.0e7
        ov = 0.10  # near stop => large rho_ov
        rho_cur = self.RHO0  # very small
        kappa = 1.16
        new_rho, _, _, _ = self._call(ov, W, W0=W, rho=rho_cur, kappa_rho=kappa)
        hi = min(self.RHO_END, rho_cur * kappa)
        self.assertAlmostEqual(new_rho, hi, places=12)

    def test_target_far_below_rho_clips_at_rho_over_kappa(self):
        """Target << current rho (large W, p small): one step limited to rho/kappa."""
        W0 = 5.0e7
        W = 1e15  # huge W drives target very low
        ov = 0.95  # p near 0 => rho_ov near rho0 (tiny)
        rho_cur = 0.2  # well above rho0
        kappa = 1.16
        new_rho, _, _, _ = self._call(ov, W, W0=W0, rho=rho_cur, kappa_rho=kappa)
        lo = max(self.RHO0, rho_cur / kappa)
        self.assertAlmostEqual(new_rho, lo, places=12)

    def test_high_overflow_rho_still_below_rho_end(self):
        """ov=0.91, W==W0: rho should be well below rho_end (soft regime)."""
        W = 5.0e7
        ov = 0.91
        rho_ov, _ = pom.PlaceObjALM.rho_from_overflow_progress(
            ov, self.OV0, self.STOP, self.RHO0, self.RHO_END)
        new_rho, _, _, _ = self._call(ov, W, W0=W, rho=rho_ov, kappa_rho=1e9)
        self.assertLess(new_rho, 0.05)
        self.assertLess(new_rho, self.RHO_END)


class TestS1GTailGeometry(unittest.TestCase):
    """S1-G: degree φ / α-entmax / entropy dual.  Defaults stay off."""

    NETS_K3 = [[0, 1, 2], [0, 2, 3]]

    def test_defaults_geom_off(self):
        model = _build_toy("eplace", nets=self.NETS_K3, tail_mode="lse")
        self.assertEqual(model.tail_gamma_kref, 0.0)
        self.assertEqual(model.tail_entmax_alpha, 0.0)
        self.assertEqual(model.tail_dual, "off")
        self.assertFalse(model.tail_geom_active())

    def test_illegal_geom_keys_raise(self):
        for extra in ({"tail_gamma_kref": -1.0, "tail_mode": "lse"},
                      {"tail_gamma_kref": 8.0, "tail_gamma_phi_min": 2.0,
                       "tail_gamma_phi_max": 0.25, "tail_mode": "lse"},
                      {"tail_entmax_alpha": 1.0, "tail_mode": "lse"},
                      {"tail_entmax_alpha": 2.5, "tail_mode": "lse"},
                      {"tail_entmax_kmax": 2, "tail_mode": "lse"},
                      {"tail_dual": "pd3o", "tail_mode": "lse"},
                      {"tail_dual": "entropy", "tail_dual_sigma": 0.0,
                       "tail_mode": "lse"},
                      {"tail_gamma_kref": 8.0},
                      {"tail_entmax_alpha": 1.5, "tail_mode": "wa"},
                      {"tail_gamma_kref": 8.0, "tail_entmax_alpha": 1.5,
                       "tail_mode": "lse"}):
            alm = {"density_mode": "A"}
            alm.update(extra)
            with self.assertRaises(ValueError, msg="accepted %r" % (extra,)):
                _init_raise(alm)

    def test_degree_phi_is_sharper_on_small_nets(self):
        model = _build_toy("eplace", nets=[[0, 1, 2], [0, 1, 2, 3]],
                           tail_mode="lse", tail_mu=1.0,
                           tail_gamma_kref=8.0,
                           tail_gamma_phi_min=0.25,
                           tail_gamma_phi_max=2.0)
        model.set_gamma_tail(80.0)
        g = model.gamma_per_net()
        self.assertAlmostEqual(float(g[0]), 80.0 * (3.0 / 8.0), places=5)
        self.assertAlmostEqual(float(g[1]), 80.0 * (4.0 / 8.0), places=5)
        self.assertTrue(model.tail_geom_active())

    def test_unit_phi_geom_lse_matches_stock_lse(self):
        kwargs = dict(nets=self.NETS_K3, tail_mode="lse", tail_mu=1.0)
        cpp = _build_toy("eplace", **kwargs)
        py = _build_toy("eplace", tail_gamma_kref=8.0,
                        tail_gamma_phi_min=1.0, tail_gamma_phi_max=1.01,
                        **kwargs)
        pos_c = self._pos(cpp)
        pos_p = pos_c.detach().clone().requires_grad_(True)
        # same coordinates on the python model
        py.data_collections.pos[0].data.copy_(pos_c.detach())
        obj_c, g_c = cpp.obj_and_grad_fn(pos_c)
        obj_p, g_p = py.obj_and_grad_fn(pos_p)
        self.assertTrue(torch.allclose(obj_c.detach(), obj_p.detach(),
                                       rtol=1e-4, atol=1e-3))
        self.assertTrue(torch.allclose(g_c, g_p, rtol=2e-4, atol=2e-3))

    def test_entmax_has_zeros_and_unit_mass(self):
        import dreamplace.alm_tail_geometry as geom
        z = torch.tensor([[10.0, 9.5, 0.0, -4.0]], dtype=torch.float32)
        p = geom._entmax_weights(z, 1.5)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
        self.assertEqual(float(p[0, 3]), 0.0)
        self.assertGreater(float(p[0, 0]), float(p[0, 1]))

    def test_entropy_pd_large_sigma_near_softmax(self):
        model = _build_toy("eplace", nets=self.NETS_K3, tail_mode="lse",
                           tail_mu=1.0, tail_dual="entropy",
                           tail_dual_sigma=200.0)
        model.set_gamma_tail(8.0)
        pos = self._pos(model)
        model.obj_and_grad_fn(pos)
        pin = model.pin_pos_op(pos).detach()
        lo = int(model.netpin_start[0])
        hi = int(model.netpin_start[1])
        pins = model.flat_netpin[lo:hi].long()
        xs = pin[pins]
        want = torch.softmax(xs / 8.0, dim=0)
        got = model.tail_log_yp_x[lo:hi].exp()
        self.assertTrue(torch.allclose(got, want, rtol=5e-3, atol=5e-3))

    @staticmethod
    def _pos(model):
        return model.data_collections.pos[0].detach().clone().requires_grad_(True)


class TestNEffMode(unittest.TestCase):
    """S1δ-C1: n_eff_mode validation and effective_n_eff() behaviour."""

    def test_illegal_mode_raises(self):
        with self.assertRaises(ValueError):
            _build_toy("eplace", n_eff_mode="bad_value")
        with self.assertRaises(ValueError):
            _build_toy("phr", n_eff_mode="twice")

    def test_default_mode_is_net_mask(self):
        model = _build_toy("phr")
        self.assertEqual(model.n_eff_mode, "net_mask")

    def test_explicit_net_mask_stores(self):
        model = _build_toy("phr", n_eff_mode="net_mask")
        self.assertEqual(model.n_eff_mode, "net_mask")

    def test_explicit_twice_nets_stores(self):
        model = _build_toy("eplace", n_eff_mode="twice_nets")
        self.assertEqual(model.n_eff_mode, "twice_nets")

    def test_effective_n_eff_net_mask_equals_sum(self):
        # _build_toy creates 1 net with net_mask=ones(1, dtype=uint8)
        model = _build_toy("phr")
        expected = max(int(model.net_mask.sum().item()), 1)
        self.assertEqual(model.effective_n_eff(), expected)

    def test_effective_n_eff_twice_nets_equals_2x_numel(self):
        model = _build_toy("phr", nets=[[0, 1], [0, 2, 3]], n_eff_mode="twice_nets")
        expected = 2 * max(int(model.net_mask.numel()), 1)
        self.assertEqual(model.effective_n_eff(), expected)

    def test_effective_n_eff_net_mask_vs_twice_nets_differ(self):
        # with all-ones mask numel==sum, so net_mask gives sum but twice_nets gives 2*sum
        model_nm = _build_toy("phr", nets=[[0, 1], [0, 2, 3]], n_eff_mode="net_mask")
        model_tn = _build_toy("phr", nets=[[0, 1], [0, 2, 3]], n_eff_mode="twice_nets")
        n_nm = model_nm.effective_n_eff()
        n_tn = model_tn.effective_n_eff()
        self.assertEqual(n_tn, 2 * n_nm)


if __name__ == "__main__":
    unittest.main()
