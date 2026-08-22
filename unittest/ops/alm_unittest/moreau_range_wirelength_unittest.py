##
# @file   moreau_range_wirelength_unittest.py
# @brief  T/W golden replay + small-net fp64 gradcheck + CUDA/CPU cross-check.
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
import dreamplace.configure as configure


FP64_RTOL = 1e-10
FP64_ATOL = 1e-12
FP32_RTOL = 1e-5
FP32_ATOL = 1e-6
CUDA_RTOL = 1e-6
CUDA_FOUND = configure.compile_configurations["CUDA_FOUND"] == "TRUE"


def load_golden():
    path = os.path.join(HERE, "alm_golden.npz")
    raw = np.load(path, allow_pickle=True)
    meta = json.loads(str(raw["meta_json"]))
    return meta, list(raw["moreau"])


def _t(array, dtype, device):
    return torch.tensor(np.ascontiguousarray(array), dtype=dtype, device=device)


def tensors_from_case(case, dtype, device):
    return dict(
        pin_pos=_t(case["pin_pos"], dtype, device),
        lam=_t(case["lam"], dtype, device),
        flat_netpin=_t(case["flat_netpin"], torch.int32, device),
        netpin_start=_t(case["netpin_start"], torch.int32, device),
        rho_net=_t(case["rho_net"], dtype, device),
        net_weights=_t(case["net_weights"], dtype, device),
        net_mask=_t(case["net_mask"], torch.uint8, device),
    )


def run_op(case, dtype, device, deterministic_flag=1):
    kw = tensors_from_case(case, dtype, device)
    pin = kw["pin_pos"].clone().requires_grad_(True)
    wl, d = mrw.MoreauRangeWirelengthFunction.apply(
        pin, kw["lam"], kw["flat_netpin"], kw["netpin_start"], kw["rho_net"],
        kw["net_weights"], kw["net_mask"], deterministic_flag)
    (grad_pin,) = torch.autograd.grad(wl, pin)
    return wl, d, grad_pin


def rel_err(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.abs(b), 1e-30)
    return float(np.max(np.abs(a - b) / denom))


class MoreauRangeWirelengthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.cases = load_golden()
        print("alm_golden meta:", json.dumps(cls.meta, indent=2, default=str))
        print("moreau_range_wirelength module file:", mrw.__file__)
        cls.max_wl_rel = 0.0
        cls.max_d_rel = 0.0
        cls.max_g_rel = 0.0
        cls.max_cuda_rel = 0.0

    def _compare_case(self, case, dtype, device, rtol, atol, record=True):
        wl, d, g = run_op(case, dtype, device)
        wl_np = float(wl.detach().cpu())
        d_np = d.detach().cpu().numpy()
        g_np = g.detach().cpu().numpy()
        tags = list(case["tags"])
        name = case["name"]
        self.assertTrue(
            np.allclose(wl_np, float(case["wl"]), rtol=rtol, atol=atol),
            "%s wl %r vs golden %r" % (name, wl_np, float(case["wl"])))
        self.assertTrue(
            np.allclose(d_np, case["d"], rtol=rtol, atol=atol),
            "%s d mismatch tags=%s" % (name, tags))
        self.assertTrue(
            np.allclose(g_np, case["grad_pin"], rtol=rtol, atol=atol),
            "%s grad_pin mismatch tags=%s" % (name, tags))
        if record and dtype == torch.float64:
            self.__class__.max_wl_rel = max(self.max_wl_rel, rel_err(wl_np, case["wl"]))
            self.__class__.max_d_rel = max(self.max_d_rel, rel_err(d_np, case["d"]))
            self.__class__.max_g_rel = max(self.max_g_rel, rel_err(g_np, case["grad_pin"]))

    def test_cpu_fp64_golden(self):
        n_reg = 0
        n_deg2 = 0
        for case in self.cases:
            tags = list(case["tags"])
            if "deg2_regression_only" in tags:
                n_deg2 += 1
            else:
                n_reg += 1
            self._compare_case(case, torch.float64, torch.device("cpu"),
                               FP64_RTOL, FP64_ATOL)
        print("CPU fp64 moreau cases: %d acceptance + %d deg2-regression" %
              (n_reg, n_deg2))
        print("max rel err wl/d/grad = %g / %g / %g" %
              (self.max_wl_rel, self.max_d_rel, self.max_g_rel))

    def test_w8_fp32_bound(self):
        """W8: float32-origin instance, C++ fp32 vs fp64 of the same bits.

        The exported W8 goldens are native fp64 coordinates (export helper);
        proto W8 constructs float32 first so quantisation happens before the
        reference, then asks d/wl relative error <= 1e-5.
        """
        rng = np.random.default_rng(88991)
        degrees = np.array([3, 5, 8, 13])
        starts_np = np.r_[0, degrees.cumsum()].astype(np.int32)
        raw = 100000.173 + rng.normal(0, 2.0, int(degrees.sum()))
        lam_raw = rng.normal(0, 0.05, int(degrees.sum()))
        w_raw = rng.uniform(0.7, 2.0, len(degrees))
        p = int(degrees.sum())
        pin32 = np.concatenate([raw.astype(np.float32), np.zeros(p, np.float32)])
        lam32 = np.concatenate([lam_raw.astype(np.float32), np.zeros(p, np.float32)])
        case = {
            "name": "w8_proto_instance",
            "tags": ["W8"],
            "pin_pos": pin32.astype(np.float64),
            "lam": lam32.astype(np.float64),
            "flat_netpin": np.arange(p, dtype=np.int32),
            "netpin_start": starts_np,
            "rho_net": np.full(len(degrees), 3.0, dtype=np.float64),
            "net_weights": w_raw.astype(np.float32).astype(np.float64),
            "net_mask": np.ones(len(degrees), dtype=np.uint8),
        }
        wl64, d64, _g64 = run_op(case, torch.float64, torch.device("cpu"))
        wl32, d32, _g32 = run_op(case, torch.float32, torch.device("cpu"))
        d_rel = float(
            np.linalg.norm(d32.double().cpu().numpy() - d64.detach().cpu().numpy())
            / max(float(np.linalg.norm(d64.detach().cpu().numpy())), 1e-30))
        wl_rel = abs(float(wl32.double()) - float(wl64)) / max(abs(float(wl64)), 1.0)
        print("W8 proto-instance d_rel=%g wl_rel=%g" % (d_rel, wl_rel))
        self.assertLessEqual(d_rel, 1e-5)
        self.assertLessEqual(wl_rel, 1e-5)

    def test_fp64_gradcheck_small_net(self):
        case = None
        for item in self.cases:
            if item["name"] == "w_golden_digit":
                case = item
                break
        self.assertIsNotNone(case)
        kw = tensors_from_case(case, torch.float64, torch.device("cpu"))
        pin = kw["pin_pos"].clone().requires_grad_(True)

        def fn(p):
            wl, _d = mrw.MoreauRangeWirelengthFunction.apply(
                p, kw["lam"], kw["flat_netpin"], kw["netpin_start"],
                kw["rho_net"], kw["net_weights"], kw["net_mask"], 1)
            return wl

        self.assertTrue(
            torch.autograd.gradcheck(fn, (pin,), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_masked_net_zero_residual(self):
        for case in self.cases:
            if case["name"] != "w7_batched_mask":
                continue
            _wl, d, _g = run_op(case, torch.float64, torch.device("cpu"))
            starts = case["netpin_start"]
            mask = case["net_mask"]
            p = case["pin_pos"].size // 2
            for net, active in enumerate(mask):
                if active:
                    continue
                lo, hi = int(starts[net]), int(starts[net + 1])
                self.assertTrue(np.allclose(d.detach().cpu().numpy()[lo:hi], 0))
                self.assertTrue(np.allclose(d.detach().cpu().numpy()[p + lo:p + hi], 0))
            return
        self.fail("missing w7_batched_mask")

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_cpu_and_golden(self):
        device = torch.device("cuda")
        max_rel = 0.0
        for case in self.cases:
            if "deg2_regression_only" in list(case["tags"]):
                continue
            wl_c, d_c, g_c = run_op(case, torch.float64, torch.device("cpu"), 1)
            wl_g, d_g, g_g = run_op(case, torch.float64, device, 1)
            for a, b, label in (
                    (float(wl_g.cpu()), float(wl_c), "wl"),
                    (d_g.cpu().numpy(), d_c.detach().numpy(), "d"),
                    (g_g.cpu().numpy(), g_c.detach().numpy(), "grad")):
                err = rel_err(a, b)
                max_rel = max(max_rel, err)
                self.assertLessEqual(
                    err, CUDA_RTOL,
                    "%s %s CUDA vs CPU rel %g" % (case["name"], label, err))
            self._compare_case(case, torch.float64, device, CUDA_RTOL, 1e-8,
                               record=False)
        self.__class__.max_cuda_rel = max_rel
        print("CUDA vs CPU max rel err = %g" % max_rel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
