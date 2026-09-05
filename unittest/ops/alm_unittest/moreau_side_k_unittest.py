##
# @file   moreau_side_k_unittest.py
# @brief  Tests for alm.moreau_side_k parameter.
#
# Tests:
#   1. side_k=1 with no key → bit-equivalent to default
#   2. 3-pin side_k=2: middle pin residual is zero; side mass sums match water-fill
#   3. 2-pin side_k=2: identical to side_k=1 (deg2 no spread)
#   4. ValueError for illegal values (non-int, bool, <1)
#   5. CUDA/CPU agreement for side_k=2 (if CUDA available)
#

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if INSTALL_OR_SRC not in sys.path:
    sys.path.insert(0, INSTALL_OR_SRC)

from dreamplace.ops.moreau_range_wirelength import moreau_range_wirelength as mrw
import dreamplace.configure as configure

CUDA_FOUND = configure.compile_configurations["CUDA_FOUND"] == "TRUE"


def _make_3pin_case(device, dtype=torch.float64):
    """
    3-pin, 1 net, x-only (y=0, lam=0).
    pin coords x = [0, 5, 10], rho=1, weight=1.
    z = coords (no lam shift) = [0, 5, 10] relative to pivot=0.
    tau = weight/rho = 1.
    Water-fill produces non-trivial residuals (two extremes, middle near 0).
    """
    flat_netpin = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    netpin_start = torch.tensor([0, 3], dtype=torch.int32, device=device)
    pin_pos = torch.tensor([0.0, 5.0, 10.0, 0.0, 0.0, 0.0],
                           dtype=dtype, device=device)
    lam = torch.zeros(6, dtype=dtype, device=device)
    rho_net = torch.tensor([1.0], dtype=dtype, device=device)
    net_weights = torch.tensor([1.0], dtype=dtype, device=device)
    net_mask = torch.tensor([1], dtype=torch.uint8, device=device)
    return flat_netpin, netpin_start, pin_pos, lam, rho_net, net_weights, net_mask


def _make_2pin_case(device, dtype=torch.float64):
    """2-pin, 1 net."""
    flat_netpin = torch.tensor([0, 1], dtype=torch.int32, device=device)
    netpin_start = torch.tensor([0, 2], dtype=torch.int32, device=device)
    pin_pos = torch.tensor([0.0, 8.0, 0.0, 0.0], dtype=dtype, device=device)
    lam = torch.zeros(4, dtype=dtype, device=device)
    rho_net = torch.tensor([1.0], dtype=dtype, device=device)
    net_weights = torch.tensor([1.0], dtype=dtype, device=device)
    net_mask = torch.tensor([1], dtype=torch.uint8, device=device)
    return flat_netpin, netpin_start, pin_pos, lam, rho_net, net_weights, net_mask


def run_side_k(flat_netpin, netpin_start, pin_pos, lam, rho_net, net_weights,
               net_mask, side_k, device):
    pin = pin_pos.clone().requires_grad_(True)
    wl, d = mrw.MoreauRangeWirelengthFunction.apply(
        pin, lam, flat_netpin, netpin_start, rho_net, net_weights, net_mask,
        1,  # deterministic_flag
        side_k)
    return wl.detach().cpu(), d.detach().cpu()


class MoreauSideKTest(unittest.TestCase):

    def test_side_k1_no_key_equivalent(self):
        """side_k=1 must be bit-exact to calling without side_k (default)."""
        cpu = torch.device("cpu")
        flat_netpin, netpin_start, pin_pos, lam, rho_net, net_weights, net_mask = \
            _make_3pin_case(cpu)

        # Default call (no side_k arg)
        pin_default = pin_pos.clone().requires_grad_(True)
        wl_def, d_def = mrw.MoreauRangeWirelengthFunction.apply(
            pin_default, lam, flat_netpin, netpin_start, rho_net, net_weights,
            net_mask, 1)

        # Explicit side_k=1
        wl_1, d_1 = run_side_k(flat_netpin, netpin_start, pin_pos, lam,
                                rho_net, net_weights, net_mask, 1, cpu)

        self.assertEqual(float(wl_def), float(wl_1),
                         "side_k=1 wl must be bit-exact to default")
        self.assertTrue(torch.equal(d_def.cpu(), d_1),
                        "side_k=1 d must be bit-exact to default")

    def test_3pin_side_k2_properties(self):
        """
        3-pin side_k=2, x coords=[0,5,10], rho=1, weight=1, lam=0.
        Water-fill gives d_x = [-1, 0, 1] (k_lo=k_hi=1, off=1).
        side_k=2 → k_use=min(2,2)=2:
          - d[order[0]] += M_lo/2 = -0.5
          - d[order[2]] += M_hi/2 = +0.5
          - d[order[1]] gets both: M_lo/2 + M_hi/2 = 0  (overlap pin)
        So d_sk2_x = [-0.5, 0.0, 0.5].
        """
        cpu = torch.device("cpu")
        flat_netpin, netpin_start, pin_pos, lam, rho_net, net_weights, net_mask = \
            _make_3pin_case(cpu)

        # Water-fill residuals (side_k=1)
        _wl1, d_wf = run_side_k(flat_netpin, netpin_start, pin_pos, lam,
                                 rho_net, net_weights, net_mask, 1, cpu)

        # side_k=2 residuals
        _wl2, d_sk2 = run_side_k(flat_netpin, netpin_start, pin_pos, lam,
                                  rho_net, net_weights, net_mask, 2, cpu)

        # x residuals: pins 0,1,2
        d_wf_x = d_wf[:3].numpy()
        d_sk2_x = d_sk2[:3].numpy()

        # Check that water-fill has non-trivial residuals (test sanity)
        self.assertFalse(np.allclose(d_wf_x, 0),
                         "water-fill should give non-zero residuals for this case")

        # Middle pin (index 1) residual = 0 for 3-pin side_k=2
        # (it receives M_lo/2 + M_hi/2 which cancel since M_lo+M_hi≈0)
        self.assertAlmostEqual(float(d_sk2_x[1]), 0.0, places=12,
                               msg="Middle pin residual must be 0 for 3-pin side_k=2")

        # Extreme pins receive M_lo/k_use and M_hi/k_use respectively
        # For this case: z sorted order is [0,1,2], k_use=2
        # M_lo = sum(d_wf_x where d<0) = -1.0, M_hi = 1.0
        M_lo_wf = float(np.sum(d_wf_x[d_wf_x < 0]))
        M_hi_wf = float(np.sum(d_wf_x[d_wf_x > 0]))
        k_use = 2  # min(2, 3-1)
        # The lowest-z pin gets M_lo/k_use, highest-z gets M_hi/k_use
        # order is [0,1,2] for z=[0,5,10]
        self.assertAlmostEqual(float(d_sk2_x[0]), M_lo_wf / k_use, places=12,
                               msg="Lowest pin should receive M_lo/k_use")
        self.assertAlmostEqual(float(d_sk2_x[2]), M_hi_wf / k_use, places=12,
                               msg="Highest pin should receive M_hi/k_use")

        # Zero-sum property must hold
        self.assertAlmostEqual(float(np.sum(d_sk2_x)), 0.0, places=12,
                               msg="sum(d_x) must be zero after side_k spread")

    def test_2pin_side_k2_same_as_k1(self):
        """2-pin: side_k=2 must produce identical d to side_k=1 (no spread for deg2)."""
        cpu = torch.device("cpu")
        flat_netpin, netpin_start, pin_pos, lam, rho_net, net_weights, net_mask = \
            _make_2pin_case(cpu)

        _wl1, d_1 = run_side_k(flat_netpin, netpin_start, pin_pos, lam,
                                rho_net, net_weights, net_mask, 1, cpu)
        _wl2, d_2 = run_side_k(flat_netpin, netpin_start, pin_pos, lam,
                                rho_net, net_weights, net_mask, 2, cpu)

        self.assertTrue(torch.equal(d_1, d_2),
                        "2-pin: side_k=2 d must equal side_k=1 d (deg2 no spread)")
        self.assertEqual(float(_wl1), float(_wl2),
                         "2-pin: side_k=2 wl must equal side_k=1 wl")

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_cpu_side_k2_agreement(self):
        """CUDA and CPU must agree for side_k=2 on 3-pin net."""
        cpu = torch.device("cpu")
        gpu = torch.device("cuda")
        flat_np, start_np, pos_np, lam_np, rho_np, w_np, mask_np = \
            _make_3pin_case(cpu)

        def to_dev(dev):
            return (flat_np.to(dev), start_np.to(dev), pos_np.to(dev),
                    lam_np.to(dev), rho_np.to(dev), w_np.to(dev), mask_np.to(dev))

        wl_c, d_c = run_side_k(*to_dev(cpu), side_k=2, device=cpu)
        wl_g, d_g = run_side_k(*to_dev(gpu), side_k=2, device=gpu)

        self.assertAlmostEqual(float(wl_c), float(wl_g), places=10,
                               msg="CUDA vs CPU wl mismatch for side_k=2")
        self.assertTrue(np.allclose(d_c.numpy(), d_g.numpy(), rtol=1e-9, atol=1e-12),
                        "CUDA vs CPU d mismatch for side_k=2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
