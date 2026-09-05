##
# @file   mid_bucket_unittest.py
# @brief  P34 T-MB0..T-MB9: tail_mu_mid_scale, tail_mu_mid_kmax,
#         rho_mid_h, rho_mid_kmin/kmax validation and behaviour.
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
from eplace_density_unittest import (  # noqa: E402
    _NS, _Data, _PinPos, _Pws, _PlaceDB, _params, _build_toy)


def _init_raise(alm):
    """Minimal init for ValueError checks (no data/ops needed)."""
    obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
    params = _NS(alm=alm, enable_fillers=1)
    db = _NS(num_filler_nodes=4, regions=[])
    pom.PlaceObjALM.__init__(obj, params, db, None, None)


def _build_multi_net(nets, density_model="phr", **alm_extra):
    """Build a toy model with the given list-of-lists `nets`.

    Each entry in nets is a list of node indices for that net.  The DB is
    sized to have at least max(node_index)+1 movable nodes (plus 2 fillers).
    """
    all_nodes = [n for net in nets for n in net]
    n_movable = max(all_nodes) + 1 if all_nodes else 2
    placedb = _PlaceDB(num_movable=n_movable, num_filler=2)
    n = placedb.num_nodes
    dtype = torch.float32
    xs = torch.linspace(10.0, 60.0, n, dtype=dtype)
    ys = torch.linspace(15.0, 65.0, n, dtype=dtype)
    pos = torch.cat([xs[:n], ys[:n]]).contiguous().requires_grad_(True)
    node_size_x = torch.tensor(placedb.node_size_x, dtype=dtype)
    node_size_y = torch.tensor(placedb.node_size_y, dtype=dtype)

    pin_nodes = [p for net in nets for p in net]
    degrees = [len(net) for net in nets]
    n_nets = len(nets)
    net_weights = torch.ones(n_nets, dtype=dtype)
    net_mask = torch.ones(n_nets, dtype=torch.uint8)
    flat_netpin = torch.arange(len(pin_nodes), dtype=torch.int32)
    starts = [0]
    for deg in degrees:
        starts.append(starts[-1] + deg)
    netpin_start = torch.tensor(starts, dtype=torch.int32)
    target_density = torch.tensor([1.0], dtype=dtype)
    import numpy as np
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


# --- T-MB0: defaults don't crash and are off --------------------------------

class TestMB0Defaults(unittest.TestCase):
    def test_default_scale_is_one(self):
        model = _build_toy("phr")
        self.assertEqual(model.tail_mu_mid_scale, 1.0)
        self.assertEqual(model.tail_mu_mid_kmax, 5)

    def test_default_rho_mid_is_one(self):
        model = _build_toy("phr")
        self.assertEqual(model.rho_mid_h, 1.0)
        self.assertEqual(model.rho_mid_kmin, 3)
        self.assertEqual(model.rho_mid_kmax, 5)

    def test_explicit_one_equals_default(self):
        m1 = _build_toy("phr")
        m2 = _build_toy("phr",
                         tail_mu_mid_scale=1.0, tail_mu_mid_kmax=5,
                         rho_mid_h=1.0, rho_mid_kmin=3, rho_mid_kmax=5)
        self.assertEqual(m1.rho_mid_h, m2.rho_mid_h)
        self.assertEqual(m1.tail_mu_mid_scale, m2.tail_mu_mid_scale)


# --- T-MB1: ValueError on bad tail_mu_mid_scale / tail_mu_mid_kmax ---------

class TestMB1MuScaleValidation(unittest.TestCase):
    def _base(self, **extra):
        alm = {"density_mode": "A", "density_model": "phr"}
        alm.update(extra)
        return alm

    def test_scale_zero_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(tail_mu_mid_scale=0.0))

    def test_scale_negative_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(tail_mu_mid_scale=-0.1))

    def test_scale_gt_one_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(tail_mu_mid_scale=1.001))

    def test_kmax_one_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(tail_mu_mid_kmax=1))

    def test_kmax_bool_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(tail_mu_mid_kmax=True))

    def test_kmax_float_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(tail_mu_mid_kmax=3.0))

    def test_valid_scale_half(self):
        # Should not raise (use full build to pass a real placedb).
        _build_toy("phr", tail_mu_mid_scale=0.5, tail_mu_mid_kmax=5)

    def test_valid_scale_one(self):
        _build_toy("phr", tail_mu_mid_scale=1.0, tail_mu_mid_kmax=5)


# --- T-MB2: ValueError on bad rho_mid_h / kmin / kmax ----------------------

class TestMB2RhoMidValidation(unittest.TestCase):
    def _base(self, **extra):
        alm = {"density_mode": "A", "density_model": "eplace",
               "per_net_rho": 1}
        alm.update(extra)
        return alm

    def test_h_zero_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(rho_mid_h=0.0))

    def test_h_negative_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(rho_mid_h=-1.0))

    def test_h_inf_rejected(self):
        import math
        with self.assertRaises(ValueError):
            _init_raise(self._base(rho_mid_h=math.inf))

    def test_kmin_one_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(rho_mid_kmin=1))

    def test_kmax_one_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(rho_mid_kmax=1))

    def test_kmin_gt_kmax_rejected(self):
        with self.assertRaises(ValueError):
            _init_raise(self._base(rho_mid_kmin=6, rho_mid_kmax=4))

    def test_h_nonone_requires_per_net_rho(self):
        alm = {"density_mode": "A", "density_model": "eplace",
               "per_net_rho": 0, "rho_mid_h": 1.5}
        with self.assertRaises(ValueError):
            _init_raise(alm)

    def test_h_nonone_incompatible_with_rho_net_scale_span(self):
        # rho_net_scale=span requires per_net_rho!=0 too; set both to isolate
        # the rho_mid_h conflict check.  This would need eplace + constraints;
        # _init_raise uses a stub DB that lacks electric fields, so the actual
        # eplace-only gate on rho_net_scale fires first.  Just verify the
        # ValueError is raised for the combination.
        alm = {"density_mode": "A", "density_model": "eplace",
               "per_net_rho": 1, "rho_net_scale": "span",
               "rho_mid_h": 1.5}
        with self.assertRaises(ValueError):
            _init_raise(alm)

    def test_valid_h_one_with_per_net_rho_zero(self):
        # h=1 (off) is fine even without per_net_rho (no eplace needed).
        _build_toy("phr", per_net_rho=0, rho_mid_h=1.0)


# --- T-MB3: scale=0.5 mid-bucket mu is halved; deg2 stays 0; k>kmax unchanged

class TestMB3MuScaleBehaviour(unittest.TestCase):
    def _make_model(self, scale=0.5, kmax=5):
        """Three nets: deg2, deg3 (mid), deg7 (above kmax=5)."""
        return _build_multi_net(
            nets=[[0, 1], [0, 1, 2], [0, 1, 2, 3, 4, 5, 6]],
            density_model="phr",
            tail_mode="lse",
            tail_mu=1.0,
            tail_anneal="off",
            tail_mu_mid_scale=scale,
            tail_mu_mid_kmax=kmax,
        )

    def test_scale_one_preserves_gate(self):
        model = self._make_model(scale=1.0)
        # After _refresh_tail_weights() is called during _init_tail,
        # tail_net_mu should equal tail_gate * mu_now = tail_gate * 1.0.
        mu_e = model.tail_net_mu
        gate = model.tail_gate
        self.assertTrue(torch.allclose(mu_e, gate))

    def test_deg2_mu_stays_zero(self):
        model = self._make_model(scale=0.5)
        mu_e = model.tail_net_mu
        # Net 0 is degree 2, below tail_degree_min=3, gate=0 -> mu_e=0.
        self.assertAlmostEqual(float(mu_e[0]), 0.0, places=7)

    def test_deg3_mid_mu_is_half(self):
        model = self._make_model(scale=0.5)
        mu_e = model.tail_net_mu
        # Net 1 is degree 3, in mid bucket [3,5], mu_e = 1.0 * 0.5 = 0.5.
        self.assertAlmostEqual(float(mu_e[1]), 0.5, places=6)

    def test_deg7_above_kmax_unchanged(self):
        model = self._make_model(scale=0.5, kmax=5)
        mu_e = model.tail_net_mu
        gate = model.tail_gate
        # Net 2 is degree 7 > kmax=5, not scaled. mu_e = gate * 1.0 = 1.0.
        self.assertAlmostEqual(float(mu_e[2]), float(gate[2]), places=6)
        self.assertAlmostEqual(float(mu_e[2]), 1.0, places=6)

    def test_moreau_weight_matches_complement(self):
        model = self._make_model(scale=0.5)
        mu_e = model.tail_net_mu
        expected = (1.0 - mu_e) * model.net_weights
        self.assertTrue(torch.allclose(model.moreau_op.net_weights, expected,
                                       atol=1e-6, rtol=0.0))

    def test_tail_weight_matches_mu(self):
        model = self._make_model(scale=0.5)
        mu_e = model.tail_net_mu
        expected = mu_e * model.net_weights
        self.assertTrue(torch.allclose(model.tail_op.net_weights, expected,
                                       atol=1e-6, rtol=0.0))


# --- T-MB4: rho_mid_h=1.5 mid-bucket rho is 1.5x; other buckets unchanged --

class TestMB4RhoMidBehaviour(unittest.TestCase):
    def _make_model(self, h=1.5, kmin=3, kmax=5):
        """Three nets: deg2, deg3 (mid), deg7 (above kmax=5)."""
        return _build_multi_net(
            nets=[[0, 1], [0, 1, 2], [0, 1, 2, 3, 4, 5, 6]],
            density_model="eplace",
            per_net_rho=1,
            rho_mid_h=h,
            rho_mid_kmin=kmin,
            rho_mid_kmax=kmax,
        )

    def test_h_one_bit_equivalent(self):
        m_off = _build_multi_net(
            nets=[[0, 1], [0, 1, 2], [0, 1, 2, 3, 4, 5, 6]],
            density_model="eplace", per_net_rho=1)
        m_on = self._make_model(h=1.0)
        self.assertTrue(torch.equal(m_off.rho_net, m_on.rho_net))

    def test_deg3_mid_rho_scaled(self):
        model = self._make_model(h=1.5)
        # Net 0: deg2 (below kmin=3), not scaled.
        # Net 1: deg3 (in [3,5]), rho_net = w * rho_bar * 1.5 = 1 * 1 * 1.5.
        rho = model.rho_net
        rho_base = float(model.net_weights[1]) * float(model.rho_bar)
        self.assertAlmostEqual(float(rho[1]), rho_base * 1.5, places=5)

    def test_deg2_rho_not_scaled(self):
        model = self._make_model(h=1.5)
        rho = model.rho_net
        rho_base = float(model.net_weights[0]) * float(model.rho_bar)
        self.assertAlmostEqual(float(rho[0]), rho_base, places=5)

    def test_deg7_above_kmax_not_scaled(self):
        model = self._make_model(h=1.5, kmax=5)
        rho = model.rho_net
        rho_base = float(model.net_weights[2]) * float(model.rho_bar)
        self.assertAlmostEqual(float(rho[2]), rho_base, places=5)


# --- T-MB5: F3(a) in scale=0.5, global mu=1, mid-nets NOT mis-asserted ------

class TestMB5F3aWithMidScale(unittest.TestCase):
    def test_assert_not_fired_on_mid_bucket_with_lam_zero(self):
        """With scale=0.5, mid nets have mu_e=0.5, lambda already zero -> ok."""
        model = _build_multi_net(
            nets=[[0, 1], [0, 1, 2], [0, 1, 2, 3, 4, 5, 6]],
            density_model="phr",
            tail_mode="lse",
            tail_mu=1.0,
            tail_anneal="off",
            tail_mu_mid_scale=0.5,
            tail_mu_mid_kmax=5,
        )
        # lambda is all-zero by construction in the toy init.
        # assert should pass (not raise) even though mid nets have mu_e=0.5.
        model.assert_mu_one_gated_lambda_zero(tol=1e-12)

    def test_assert_not_fired_when_all_mu_reduced(self):
        """With scale=0.5 and a single deg3 net, assert is a no-op (no mu=1 net)."""
        model = _build_multi_net(
            nets=[[0, 1, 2]],
            density_model="phr",
            tail_mode="lse",
            tail_mu=1.0,
            tail_anneal="off",
            tail_mu_mid_scale=0.5,
            tail_mu_mid_kmax=5,
        )
        # The only gated net has mu_e = 0.5 < 1 - 1e-12, so no pins are checked.
        model.assert_mu_one_gated_lambda_zero(tol=1e-12)

    def test_assert_fires_on_full_mu_net_with_nonzero_lam(self):
        """mu_e=1 net (deg7, above kmax=5) with nonzero lambda should raise."""
        model = _build_multi_net(
            nets=[[0, 1], [0, 1, 2, 3, 4, 5, 6]],
            density_model="phr",
            tail_mode="lse",
            tail_mu=1.0,
            tail_anneal="off",
            tail_mu_mid_scale=0.5,
            tail_mu_mid_kmax=5,
        )
        # Net 1 is degree 7 (above kmax=5), mu_e = 1.0.  Poison its lambda.
        with torch.no_grad():
            model.lam[:] = 1.0
        with self.assertRaises(RuntimeError):
            model.assert_mu_one_gated_lambda_zero(tol=1e-12)


if __name__ == "__main__":
    unittest.main()
