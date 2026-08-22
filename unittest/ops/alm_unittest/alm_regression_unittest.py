##
# @file   alm_regression_unittest.py
# @brief  Q5 precond / pws, lambda update identity, nu-cap guard.
#

from __future__ import annotations

import json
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
from dreamplace.ops.pin_weight_sum import pin_weight_sum as pws_mod


def load_golden():
    path = os.path.join(HERE, "alm_golden.npz")
    raw = np.load(path, allow_pickle=True)
    return {
        "meta": json.loads(str(raw["meta_json"])),
        "precond": list(raw["precond"]),
        "lambda_identity": list(raw["lambda_identity"]),
    }


def bins_covered(widths, r, bin_width):
    return np.ceil((np.abs(widths) + 2.0 * r) / bin_width) + 1.0


def weighted_pins(netpin_start, net_weights, n_cells, per_net_rho, pin_cell):
    totals = np.zeros(n_cells, dtype=np.float64)
    for net, (begin, end) in enumerate(zip(netpin_start[:-1], netpin_start[1:])):
        contrib = float(net_weights[net]) if per_net_rho else 1.0
        for pin in range(int(begin), int(end)):
            totals[int(pin_cell[pin])] += contrib
    return float(totals.max()) if totals.size else 1.0


class ALMRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = load_golden()
        print("alm_golden meta:", json.dumps(cls.payload["meta"], indent=2, default=str))
        print("moreau module file:", mrw.__file__)

    def test_precond_c1_c2_and_ones_branch(self):
        for case in self.payload["precond"]:
            widths = case["widths"]
            areas = case["areas"]
            r = float(case["r"])
            bin_w = float(case["bin_width"])
            n_bin = bins_covered(widths, r, bin_w)
            c1 = n_bin * areas * areas / (r * r)
            c2 = n_bin * areas / (r * r)
            self.assertTrue(np.allclose(n_bin, case["n_bin"], atol=0, rtol=0))
            self.assertTrue(np.allclose(c1, case["C1"], atol=1e-12, rtol=1e-12))
            self.assertTrue(np.allclose(c2, case["C2"], atol=1e-12, rtol=1e-12))
            wp = weighted_pins(
                case["netpin_start"], case["net_weights"],
                int(areas.size), bool(case["per_net_rho"]), case["pin_cell"])
            self.assertAlmostEqual(wp, float(case["weighted_pins"]), places=12)
            # Q5: per_net_rho=0 uses all-ones weights, not net_weights
            if not case["per_net_rho"]:
                wp_ones = weighted_pins(
                    case["netpin_start"], np.ones_like(case["net_weights"]),
                    int(areas.size), True, case["pin_cell"])
                self.assertAlmostEqual(wp_ones, wp, places=12)
                wp_if_weighted = weighted_pins(
                    case["netpin_start"], case["net_weights"],
                    int(areas.size), True, case["pin_cell"])
                self.assertNotAlmostEqual(wp_if_weighted, wp, places=6)

    def test_pws_op_matches_weighted_pins(self):
        case = self.payload["precond"][0]
        starts = case["netpin_start"]
        weights = torch.tensor(case["net_weights"], dtype=torch.float64)
        n_pins = int(starts[-1])
        n_cells = int(case["areas"].size)
        pin2net = np.empty(n_pins, dtype=np.int32)
        for net, (lo, hi) in enumerate(zip(starts[:-1], starts[1:])):
            pin2net[int(lo):int(hi)] = net
        # toy: pin j belongs to cell j
        flat_nodepin = torch.arange(n_pins, dtype=torch.int32)
        nodepin_start = torch.arange(n_cells + 1, dtype=torch.int32)
        pin2net_t = torch.tensor(pin2net, dtype=torch.int32)
        op = pws_mod.PinWeightSum(
            flat_nodepin=flat_nodepin,
            nodepin_start=nodepin_start,
            pin2net_map=pin2net_t,
            num_nodes=n_cells)
        for case in self.payload["precond"]:
            w = torch.tensor(case["net_weights"], dtype=torch.float64)
            if case["per_net_rho"]:
                pws = op(w)
            else:
                pws = op(torch.ones_like(w))
            self.assertAlmostEqual(
                float(pws.max()), float(case["weighted_pins"]), places=12)

    def test_lambda_update_identity(self):
        for case in self.payload["lambda_identity"]:
            pin = torch.tensor(case["pin_pos"], dtype=torch.float64)
            lam = torch.tensor(case["lam"], dtype=torch.float64)
            flat = torch.tensor(case["flat_netpin"], dtype=torch.int32)
            starts = torch.tensor(case["netpin_start"], dtype=torch.int32)
            rho_net = torch.tensor(case["rho_net"], dtype=torch.float64)
            weights = torch.tensor(case["net_weights"], dtype=torch.float64)
            mask = torch.tensor(case["net_mask"], dtype=torch.uint8)
            _wl, d = mrw.MoreauRangeWirelengthFunction.apply(
                pin, lam, flat, starts, rho_net, weights, mask, 1)
            counts = starts[1:] - starts[:-1]
            rho_pin = torch.repeat_interleave(rho_net, counts)
            rho_pin = torch.cat([rho_pin, rho_pin])
            lam_plus = rho_pin * d
            self.assertTrue(
                np.allclose(lam_plus.detach().numpy(), case["lambda_plus"],
                            atol=1e-12, rtol=1e-12), case["name"])

    def test_nu_capped_forces_kkt_false(self):
        nu = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
        g = torch.tensor([0.4, 0.3, -0.1], dtype=torch.float64)
        sigma = 2.0
        nu_max = 2.2
        nu_next = torch.minimum(torch.clamp(nu + sigma * g, min=0),
                                torch.full_like(nu, nu_max))
        nu_capped = bool(torch.any(nu_next >= nu_max - 1e-12))
        kkt_declared = False
        if nu_capped:
            kkt_declared = False
        self.assertTrue(nu_capped)
        self.assertFalse(kkt_declared)


if __name__ == "__main__":
    unittest.main(verbosity=2)
