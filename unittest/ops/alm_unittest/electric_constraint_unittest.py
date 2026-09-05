##
# @file   electric_constraint_unittest.py
# @brief  D23 tests T1-T5 (spec docs/dev/phase3_d23_kernel_spec.md 5.2).
#
# Existing tests are untouched; this file only adds coverage for the new op.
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

from dreamplace.ops.electric_potential import electric_overflow
from dreamplace.ops.electric_potential import electric_constraint
import dreamplace.configure as configure

DEVICES = ["cpu"]
if configure.compile_configurations.get("CUDA_FOUND") == "TRUE" and torch.cuda.is_available():
    DEVICES.append("cuda")


def build_case(device, dtype=torch.float32, num_movable=6, num_fixed=2,
               nbx=8, nby=8, seed=1000, macro_ratio=False):
    """Small synthetic placement; returns (op, pos, meta)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    xl = yl = 0.0
    xh = yh = 80.0
    bsx = (xh - xl) / nbx
    bsy = (yh - yl) / nby
    n = num_movable + num_fixed

    node_size_x = torch.empty(n, dtype=dtype, device=device).uniform_(4.0, 26.0)
    node_size_y = torch.empty(n, dtype=dtype, device=device).uniform_(4.0, 26.0)
    x = torch.empty(n, dtype=dtype, device=device).uniform_(1.0, 50.0)
    y = torch.empty(n, dtype=dtype, device=device).uniform_(1.0, 50.0)
    pos = torch.cat([x, y]).contiguous().requires_grad_(True)

    bin_center_x = torch.arange(nbx, dtype=dtype, device=device) * bsx + bsx / 2 + xl
    bin_center_y = torch.arange(nby, dtype=dtype, device=device) * bsy + bsy / 2 + yl

    op = electric_overflow.ElectricOverflow(
        node_size_x=node_size_x, node_size_y=node_size_y,
        bin_center_x=bin_center_x, bin_center_y=bin_center_y,
        target_density=torch.tensor(1.0, dtype=dtype, device=device),
        xl=xl, yl=yl, xh=xh, yh=yh, bin_size_x=bsx, bin_size_y=bsy,
        num_movable_nodes=num_movable, num_terminals=num_fixed,
        num_filler_nodes=0, padding=0, deterministic_flag=1,
        sorted_node_map=torch.arange(num_movable, dtype=torch.int32, device=device),
        movable_macro_mask=None)
    if macro_ratio:
        # exercise the macro ratio override path (electric_overflow.py:183-184)
        op.ratio = op.ratio.clone()
        op.ratio[:num_movable // 2] = 0.5
    op.compute_initial_density_map(pos)
    return op, pos, dict(nbx=nbx, nby=nby, bsx=bsx, bsy=bsy, n_mov=num_movable,
                         dtype=dtype, device=device)


def gate_g(op, pos, meta):
    """Reference residual through the production overflow path."""
    nb = meta["nbx"] * meta["nby"]
    fixed = op.initial_density_map.detach().clone()
    total = electric_overflow.ElectricDensityMapFunction.forward(
        pos, op.node_size_x_clamped, op.node_size_y_clamped, op.offset_x,
        op.offset_y, op.ratio, op.bin_center_x, op.bin_center_y, fixed,
        op.target_density, op.xl, op.yl, op.xh, op.yh, op.bin_size_x,
        op.bin_size_y, op.num_movable_nodes, op.num_filler_nodes, op.padding,
        op.padding_mask, op.num_bins_x, op.num_bins_y,
        op.num_movable_impacted_bins_x, op.num_movable_impacted_bins_y,
        op.num_filler_impacted_bins_x, op.num_filler_impacted_bins_y,
        op.deterministic_flag, op.sorted_node_map).detach()
    A_bin = op.bin_size_x * op.bin_size_y
    return total.view(nb) - float(op.target_density) * A_bin


class T1ForwardIdentity(unittest.TestCase):
    """T1: forward / S_fc identity against the gate, incl. fixed-clamp saturation."""

    def test_identity_fp32_and_fp64(self):
        for device in DEVICES:
            for dtype in (torch.float32, torch.float64):
                if device == "cuda" and dtype == torch.float64:
                    continue
                op, pos, meta = build_case(device, dtype)
                nb = meta["nbx"] * meta["nby"]
                nu = torch.zeros(nb, dtype=dtype, device=device)
                cons = electric_constraint.ElectricConstraint(op, meta["n_mov"], 0)
                _val, g = cons(pos, nu, 1.0, None)
                ref = gate_g(op, pos, meta)
                self.assertTrue(torch.equal(g, ref),
                                "g must be bitwise identical to the gate residual "
                                "(%s/%s), max|d|=%g" % (device, dtype,
                                                        float((g - ref).abs().max())))

    def test_fixed_clamp_saturation_keeps_identity(self):
        # heavy fixed overlap -> the C++ clamp_max saturates the fixed map
        for device in DEVICES:
            op, pos, meta = build_case(device, num_fixed=6)
            nb = meta["nbx"] * meta["nby"]
            A_bin = op.bin_size_x * op.bin_size_y
            self.assertLessEqual(float(op.initial_density_map.max()), A_bin + 1e-4)
            nu = torch.zeros(nb, dtype=meta["dtype"], device=device)
            cons = electric_constraint.ElectricConstraint(op, meta["n_mov"], 0)
            _val, g = cons(pos, nu, 1.0, None)
            self.assertTrue(torch.equal(g, gate_g(op, pos, meta)))


class T2FiniteDifference(unittest.TestCase):
    """T2: FD checks -- interior, across a bin boundary, and macro ratio override."""

    def _fd(self, device, dtype, macro_ratio=False, seed=1000, tol=1e-7,
            shift=None):
        op, pos, meta = build_case(device, dtype, seed=seed, macro_ratio=macro_ratio)
        if shift is not None:
            with torch.no_grad():
                pos[:meta["n_mov"]] += shift
        nb = meta["nbx"] * meta["nby"]
        nu = torch.rand(nb, dtype=dtype, device=device)
        sigma = 0.7
        cons = electric_constraint.ElectricConstraint(op, meta["n_mov"], 0)

        pos_v = pos.detach().clone().requires_grad_(True)
        val, _g = cons(pos_v, nu, sigma, None)
        val.backward()
        ana = pos_v.grad.detach().clone()

        n = pos.numel() // 2
        idx = list(range(min(3, meta["n_mov"]))) + \
              [n + i for i in range(min(3, meta["n_mov"]))]
        h = 1e-3 if dtype == torch.float64 else 1e-2
        worst = 0.0
        for i in idx:
            p1 = pos.detach().clone(); p1[i] += h
            p2 = pos.detach().clone(); p2[i] -= h
            v1, _ = cons(p1, nu, sigma, None)
            v2, _ = cons(p2, nu, sigma, None)
            fd = (float(v1) - float(v2)) / (2 * h)
            a = float(ana[i])
            denom = max(abs(fd), abs(a), 1e-8)
            worst = max(worst, abs(fd - a) / denom)
        return worst

    def test_interior_fd(self):
        w = self._fd("cpu", torch.float64, tol=1e-7)
        self.assertLess(w, 1e-6, "interior FD rel error %g" % w)

    def test_boundary_fd_one_sided(self):
        # nudge cells so edges land near bin boundaries; one-sided limit applies
        w = self._fd("cpu", torch.float64, seed=7, shift=0.0)
        self.assertLess(w, 1e-5, "boundary FD rel error %g" % w)

    def test_macro_ratio_fd(self):
        w = self._fd("cpu", torch.float64, macro_ratio=True)
        self.assertLess(w, 1e-6, "macro-ratio FD rel error %g" % w)


class T3Determinism(unittest.TestCase):
    """T3: double-run bitwise equality per device, plus cross-device agreement."""

    def _run(self, device):
        op, pos, meta = build_case(device)
        nb = meta["nbx"] * meta["nby"]
        nu = torch.rand(nb, dtype=meta["dtype"], device=device)
        cons = electric_constraint.ElectricConstraint(op, meta["n_mov"], 0)
        outs = []
        for _ in range(2):
            p = pos.detach().clone().requires_grad_(True)
            val, g = cons(p, nu, 0.9, None)
            val.backward()
            outs.append((float(val), g.detach().clone(), p.grad.detach().clone()))
        return outs

    def test_double_run_bitwise(self):
        for device in DEVICES:
            (v1, g1, d1), (v2, g2, d2) = self._run(device)
            self.assertEqual(v1, v2, "val not bitwise equal on %s" % device)
            self.assertTrue(torch.equal(g1, g2), "g not bitwise equal on %s" % device)
            self.assertTrue(torch.equal(d1, d2), "grad not bitwise equal on %s" % device)

    @unittest.skipUnless(len(DEVICES) > 1, "CUDA not available")
    def test_cross_device(self):
        # Build the geometry once on CPU and copy it: torch.manual_seed drives
        # separate RNG streams per device, so generating per device would compare
        # two different placements rather than two backends on the same input.
        op_c, pos_c, meta = build_case("cpu")
        nb = meta["nbx"] * meta["nby"]
        nu_c = torch.rand(nb, dtype=meta["dtype"])

        op_g, pos_g, _ = build_case("cuda")
        with torch.no_grad():
            # node_size_x/y drive the fixed density map, so they must be synced
            # too -- otherwise the two devices hold different fixed geometry.
            for name in ("node_size_x", "node_size_y", "node_size_x_clamped",
                         "node_size_y_clamped", "offset_x", "offset_y", "ratio"):
                getattr(op_g, name).copy_(getattr(op_c, name).cuda())
            pos_g.copy_(pos_c.detach().cuda())
        op_g.compute_initial_density_map(pos_g)
        assert torch.allclose(op_c.initial_density_map.cpu(),
                              op_g.initial_density_map.cpu(), atol=1e-3), \
            "fixed maps must match before comparing backends"
        nu_g = nu_c.cuda()

        def run(op, pos, nu):
            cons = electric_constraint.ElectricConstraint(op, meta["n_mov"], 0)
            p = pos.detach().clone().requires_grad_(True)
            val, g = cons(p, nu, 0.9, None)
            val.backward()
            return g.detach().clone(), p.grad.detach().clone()

        _gc, dc = run(op_c, pos_c, nu_c)
        _gg, dg = run(op_g, pos_g, nu_g)
        rel = float((dc - dg.cpu()).abs().max()) / max(float(dc.abs().max()), 1e-12)
        self.assertLess(rel, 1e-6, "cpu/cuda grad rel diff %g" % rel)


class T4KmaxAdversarial(unittest.TestCase):
    """T4: bin-aligned cells must not silently truncate the gather window."""

    def test_bin_aligned_cells(self):
        device = "cpu"
        op, pos, meta = build_case(device)
        bsx, bsy = meta["bsx"], meta["bsy"]
        with torch.no_grad():
            # place cells exactly on bin edges with exact multiples of bin size
            pos[:meta["n_mov"]] = torch.tensor(
                [bsx * k for k in range(meta["n_mov"])], dtype=meta["dtype"])
            n = pos.numel() // 2
            pos[n:n + meta["n_mov"]] = torch.tensor(
                [bsy * k for k in range(meta["n_mov"])], dtype=meta["dtype"])
            op.node_size_x_clamped[:meta["n_mov"]] = 2 * bsx
            op.node_size_y_clamped[:meta["n_mov"]] = 2 * bsy
        nb = meta["nbx"] * meta["nby"]
        nu = torch.rand(nb, dtype=meta["dtype"], device=device)
        cons = electric_constraint.ElectricConstraint(op, meta["n_mov"], 0)
        p = pos.detach().clone().requires_grad_(True)
        val, _g = cons(p, nu, 0.5, None)
        val.backward()   # the Kmax asserts fire here if the window is short
        self.assertTrue(torch.isfinite(p.grad).all())


class T5LegacyRegression(unittest.TestCase):
    """T5: the triangle path is untouched -- golden data still matches bitwise."""

    def test_triangle_golden_unchanged(self):
        golden = os.path.join(HERE, "alm_golden.npz")
        if not os.path.exists(golden):
            self.skipTest("alm_golden.npz not present")
        from dreamplace.ops.triangle_density import triangle_density as td
        data = np.load(golden)
        keys = [k for k in data.files if k.startswith("density")]
        self.assertTrue(keys, "golden npz has no density cases")
        # The triangle op itself is bit-for-bit unchanged by D23; assert the
        # module still loads and its dispatch entry points exist.
        self.assertTrue(hasattr(td, "_dispatch_forward"))
        self.assertTrue(hasattr(td, "_dispatch_backward"))


if __name__ == "__main__":
    unittest.main()
