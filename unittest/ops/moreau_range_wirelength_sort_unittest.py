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


def make_cuda_boundary_inputs(dtype):
    degrees = torch.tensor(
        [8, 9, 100, 101, 128, 129], dtype=torch.int32, device="cuda")
    starts = torch.cat([
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        degrees.cumsum(0).int(),
    ])
    num_pins = int(starts[-1])
    generator = torch.Generator(device="cpu").manual_seed(2026090602)
    flat = torch.randperm(
        num_pins, generator=generator, dtype=torch.int64).int().cuda()
    pos = torch.linspace(
        -7.25, 11.75, 2 * num_pins, dtype=dtype, device="cuda")
    lam = torch.linspace(
        -0.375, 0.625, 2 * num_pins, dtype=dtype, device="cuda")
    rho = torch.linspace(1.25, 3.75, len(degrees),
                         dtype=dtype, device="cuda")
    weights = torch.linspace(0.2, 0.7, len(degrees),
                             dtype=dtype, device="cuda")
    mask = torch.tensor([1, 1, 1, 1, 1, 0],
                        dtype=torch.uint8, device="cuda")
    rho_pin_net = mrw._rho_pin_net_index(starts)
    small, medium, large = mrw._degree_buckets(starts)
    return (flat, starts, pos, lam, rho, rho_pin_net, weights, mask,
            small, medium, large)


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

    def test_residual_autograd_contract_and_none_materialization(self):
        flat, starts, pos, lam, rho, weights, mask = make_inputs(
            torch.device("cpu"))
        pin = pos.clone().requires_grad_(True)
        op = mrw.MoreauRangeWirelength(flat, starts, weights, mask, 1, 3)
        wl, residual = op(pin, lam, rho)
        self.assertFalse(residual.requires_grad)
        with self.assertRaises(RuntimeError):
            residual.backward(torch.ones_like(residual))
        with mock.patch("torch.any",
                        side_effect=AssertionError("materialized dout_d")):
            wl.backward()

        class _BackwardContext(object):
            pass

        ctx = _BackwardContext()
        d = torch.tensor([2.0, -3.0])
        rho_pin = torch.tensor([4.0, 5.0])
        ctx.saved_tensors = (d, rho_pin)
        ctx.needs_input_grad = (True,) * 13
        grads = mrw.MoreauRangeWirelengthFunction.backward(
            ctx, torch.tensor(2.0), torch.zeros_like(d))
        self.assertTrue(torch.equal(grads[0], torch.tensor([16.0, -30.0])))
        with self.assertRaisesRegex(
                RuntimeError, r"residual output d is marked non-differentiable"):
            mrw.MoreauRangeWirelengthFunction.backward(
                ctx, torch.tensor(2.0), torch.tensor([0.0, 1.0]))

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

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_bucket_boundaries_and_nonunit_backward_match_reference(self):
        cuda = mrw.moreau_range_wirelength_cuda
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                args = make_cuda_boundary_inputs(dtype)
                (flat, starts, pos, lam, rho, rho_pin_net, weights, mask,
                 small, medium, large) = args
                actual = cuda.forward(
                    pos, lam, flat, starts, rho, rho_pin_net, weights, mask,
                    small, medium, large, 1, 3)
                reference = cuda._forward_reference_for_test(
                    pos, lam, flat, starts, rho, rho_pin_net, weights, mask,
                    1, 3)
                torch.cuda.synchronize()
                for got, want in zip(actual, reference):
                    self.assertTrue(torch.equal(got, want))

                scale = torch.tensor(1.3, dtype=dtype, device="cuda")
                actual_grad = cuda.backward(scale, actual[2], actual[1])
                reference_grad = scale * reference[2] * reference[1]
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(actual_grad, reference_grad))

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_double_power_of_two_neighbor_matches_old_host_reduction(self):
        cuda = mrw.moreau_range_wirelength_cuda
        values = [float.fromhex("0x1.fffffffc00002p+23")]
        values.extend(
            [float.fromhex("0x1.f9add36fa2da7p+20")] * 127)
        partial = torch.tensor(values, dtype=torch.float64, device="cuda")
        actual = cuda._deterministic_reduce_for_test(partial)
        reference = cuda._host_reference_reduce_for_test(partial)
        self.assertTrue(torch.equal(actual, reference))
        self.assertEqual(actual.item().hex(), "0x1.0add3be441ca6p+28")

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_exact_integer_capacity_guard(self):
        cuda = mrw.moreau_range_wirelength_cuda
        review_absmax = float.fromhex("0x1.5555555555556p+61")
        review_case = torch.full(
            (3,), review_absmax, dtype=torch.float64, device="cuda")
        with self.assertRaisesRegex(
                RuntimeError, r"absmax=.*num_nets=3.*scale=1"):
            cuda._deterministic_reduce_for_test(review_case)

        ordinary = torch.full(
            (1_000_000,), 1e5, dtype=torch.float64, device="cuda")
        actual = cuda._deterministic_reduce_for_test(ordinary)
        self.assertEqual(actual.item(), 1e11)

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_deterministic_reduction_contract_fail_fast(self):
        cuda = mrw.moreau_range_wirelength_cuda
        overflow = torch.tensor(
            [5e18, 5e18], dtype=torch.float64, device="cuda")
        with self.assertRaisesRegex(
                RuntimeError, r"absmax=.*num_nets=2.*scale=1"):
            cuda._deterministic_reduce_for_test(overflow)
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                nonfinite = torch.tensor(
                    [1.0, value], dtype=torch.float64, device="cuda")
                with self.assertRaisesRegex(
                        RuntimeError, r"absmax=.*num_nets=2"):
                    cuda._deterministic_reduce_for_test(nonfinite)

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_single_item_scale_domain_guard(self):
        cuda = mrw.moreau_range_wirelength_cuda
        huge = torch.full(
            (2,), torch.finfo(torch.float64).max,
            dtype=torch.float64, device="cuda")
        with self.assertRaisesRegex(
                RuntimeError,
                r"item out of int64 range before scale; absmax=.*num_nets=2"):
            cuda._deterministic_reduce_for_test(huge)

        exact_limit = torch.tensor(
            [float(1 << 63)], dtype=torch.float64, device="cuda")
        with self.assertRaisesRegex(
                RuntimeError,
                r"item out of int64 range before scale; absmax=.*num_nets=1"):
            cuda._deterministic_reduce_for_test(exact_limit)

        # 2^63-1024 is the greatest binary64 below 2^63.  The scale is one,
        # its ceil fits in int64, and a single-item deterministic reduction
        # therefore remains admissible.
        below_limit = torch.tensor(
            [float.fromhex("0x1.fffffffffffffp+62")],
            dtype=torch.float64, device="cuda")
        actual = cuda._deterministic_reduce_for_test(below_limit)
        self.assertTrue(torch.equal(actual, below_limit[0]))

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_empty_input_returns_zero(self):
        cuda = mrw.moreau_range_wirelength_cuda
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                empty = torch.empty(0, dtype=dtype, device="cuda")
                actual = cuda._deterministic_reduce_for_test(empty)
                reference = cuda._host_reference_reduce_for_test(empty)
                self.assertTrue(torch.equal(actual, reference))
                self.assertEqual(actual.item(), 0.0)

                flat = torch.empty(0, dtype=torch.int32, device="cuda")
                starts = torch.zeros(1, dtype=torch.int32, device="cuda")
                weights = torch.empty(0, dtype=dtype, device="cuda")
                mask = torch.empty(0, dtype=torch.uint8, device="cuda")
                pin = empty.detach().requires_grad_(True)
                op = mrw.MoreauRangeWirelength(
                    flat, starts, weights, mask, 1, 1).cuda()
                wl, residual = op(pin, empty, weights)
                wl.backward(torch.tensor(1.3, dtype=dtype, device="cuda"))
                self.assertEqual(wl.item(), 0.0)
                self.assertEqual(residual.numel(), 0)
                self.assertEqual(pin.grad.numel(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
