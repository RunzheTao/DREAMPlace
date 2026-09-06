##
# @file   moreau_range_wirelength_sort_unittest.py
# @brief  Bitwise sorting, apply-API, cached-index, and NaN regressions.
#

from __future__ import annotations

import hashlib
import os
import sys
import unittest
from unittest import mock

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(HERE))
if INSTALL_OR_SRC not in sys.path:
    sys.path.insert(0, INSTALL_OR_SRC)

from dreamplace.ops.moreau_range_wirelength import moreau_range_wirelength as mrw
import dreamplace.configure as configure


CUDA_FOUND = configure.compile_configurations["CUDA_FOUND"] == "TRUE"
DEGREES = torch.tensor(
    [2, 3, 5, 8, 9, 12, 16, 24, 32, 11, 17, 7], dtype=torch.int32)
EXPECTED = {
    "cpu": {
        "side1": {
            "wl": "c34048b22bce3387cb39dec4f317380801baa38b0e6e8a24b64da5364a15773c",
            "d": "44b2c32023da636bd30cab338a9c7e9b3bd72227bbd940a3939b4715ef2f5d64",
            "grad": "9a9fe25b6f0faccd8fe751488610d868c0c865ba9753a2f35e70a7fc9449d8f9",
        },
        "side3": {
            "wl": "3a8fc3abf9325df994656f33305d974a99e00457eefdec4f9bbab8d519b4a271",
            "d": "3aa777bfb69adfc8bb2d3ef622844f81510ad1f5eda323c3a1a440c1061ea69b",
            "grad": "485e81bcc9d9a61fda5ccfaf2642964c13198d45b79e0c60a7af2e10d1f099b5",
        },
    },
    "cuda": {
        "side1": {
            "wl": "62c072303c865dac1230517a57af606de9a22c1545709e5bfb4225551d476845",
            "d": "44b2c32023da636bd30cab338a9c7e9b3bd72227bbd940a3939b4715ef2f5d64",
            "grad": "9a9fe25b6f0faccd8fe751488610d868c0c865ba9753a2f35e70a7fc9449d8f9",
        },
        "side3": {
            "wl": "3a8fc3abf9325df994656f33305d974a99e00457eefdec4f9bbab8d519b4a271",
            "d": "3aa777bfb69adfc8bb2d3ef622844f81510ad1f5eda323c3a1a440c1061ea69b",
            "grad": "485e81bcc9d9a61fda5ccfaf2642964c13198d45b79e0c60a7af2e10d1f099b5",
        },
    },
}


def make_inputs(device):
    generator = torch.Generator(device="cpu").manual_seed(20260906)
    starts = torch.cat(
        [torch.zeros(1, dtype=torch.int32), DEGREES.cumsum(0).int()])
    num_pins = int(starts[-1])
    flat = torch.randperm(
        num_pins, generator=generator, dtype=torch.int64).int()
    pos = torch.randint(
        -3, 4, (2 * num_pins,), generator=generator).float()
    lam = torch.zeros_like(pos)
    rho = torch.linspace(2.0, 5.0, len(DEGREES))
    weights = torch.linspace(0.125, 0.5, len(DEGREES))
    mask = torch.ones(len(DEGREES), dtype=torch.uint8)
    return (flat.to(device), starts.to(device), pos.to(device), lam.to(device),
            rho.to(device), weights.to(device), mask.to(device))


def digest(tensor):
    raw = tensor.detach().contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def run_module(device, side_k):
    flat, starts, pos, lam, rho, weights, mask = make_inputs(device)
    pin = pos.detach().requires_grad_(True)
    op = mrw.MoreauRangeWirelength(flat, starts, weights, mask, 1, side_k)
    wl, residual = op(pin, lam, rho)
    wl.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return wl, residual, pin.grad


class MoreauRangeWirelengthSortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def assert_frozen(self, device):
        device_key = device.type
        for side_k in (1, 3):
            wl, residual, grad = run_module(device, side_k)
            actual = {"wl": digest(wl), "d": digest(residual),
                      "grad": digest(grad)}
            self.assertEqual(actual, EXPECTED[device_key]["side%d" % side_k])

    def test_cpu_frozen_degree_boundary_ties_mapping_and_backward(self):
        self.assertIn(8, DEGREES.tolist())
        self.assertIn(9, DEGREES.tolist())
        self.assert_frozen(torch.device("cpu"))

    def test_old_apply_contract_matches_cached_module(self):
        flat, starts, pos, lam, rho, weights, mask = make_inputs(
            torch.device("cpu"))
        for side_k in (1, 3):
            direct_pin = pos.clone().requires_grad_(True)
            args = (direct_pin, lam, flat, starts, rho, weights, mask, 1)
            if side_k == 1:
                direct_wl, direct_d = mrw.MoreauRangeWirelengthFunction.apply(
                    *args)
            else:
                direct_wl, direct_d = mrw.MoreauRangeWirelengthFunction.apply(
                    *args, side_k)
            direct_wl.backward()

            cached_pin = pos.clone().requires_grad_(True)
            op = mrw.MoreauRangeWirelength(
                flat, starts, weights, mask, 1, side_k)
            cached_wl, cached_d = op(cached_pin, lam, rho)
            cached_wl.backward()

            self.assertTrue(torch.equal(direct_wl, cached_wl))
            self.assertTrue(torch.equal(direct_d, cached_d))
            self.assertTrue(torch.equal(direct_pin.grad, cached_pin.grad))

    def test_module_forward_does_not_expand_static_index(self):
        flat, starts, pos, lam, rho, weights, mask = make_inputs(
            torch.device("cpu"))
        op = mrw.MoreauRangeWirelength(flat, starts, weights, mask, 1, 3)
        with mock.patch("torch.repeat_interleave",
                        side_effect=AssertionError("per-forward expansion")):
            op(pos, lam, rho)
            op(pos, lam, rho)

    def test_degree9_nan_does_not_crash(self):
        device = torch.device("cpu")
        flat = torch.tensor([8, 0, 7, 1, 6, 2, 5, 3, 4],
                            dtype=torch.int32, device=device)
        starts = torch.tensor([0, 9], dtype=torch.int32, device=device)
        pin = torch.arange(18, dtype=torch.float64, device=device)
        pin[4] = float("nan")
        pin.requires_grad_(True)
        lam = torch.zeros_like(pin)
        rho = torch.tensor([2.0], dtype=torch.float64, device=device)
        weights = torch.tensor([0.5], dtype=torch.float64, device=device)
        mask = torch.ones(1, dtype=torch.uint8, device=device)
        op = mrw.MoreauRangeWirelength(flat, starts, weights, mask, 1, 3)
        wl, residual = op(pin, lam, rho)
        wl.backward()
        self.assertEqual(residual.shape, pin.shape)
        self.assertEqual(pin.grad.shape, pin.shape)

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_frozen(self):
        self.assert_frozen(torch.device("cuda"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
