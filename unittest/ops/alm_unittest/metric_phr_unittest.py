##
# @file   metric_phr_unittest.py
# @brief  D25 K-metric PHR: legacy equivalence, S_fc identity, FD gradient,
#         determinism, and the zero-padding boundary-band probe.
#
# K convention under test (frozen ruling): S_bar_R = separable, symmetric
# zero-padded box filter with per-axis 1/(2R+1) normalisation, applied twice;
# K = (1 - theta) I + theta S_bar_R^2.  Interior DC gain 1.
#

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if INSTALL_OR_SRC not in sys.path:
    sys.path.insert(0, INSTALL_OR_SRC)

from dreamplace.ops.electric_potential import electric_constraint as ec
from dreamplace.ops.electric_potential import electric_overflow
import dreamplace.configure as configure

CUDA_FOUND = configure.compile_configurations["CUDA_FOUND"] == "TRUE"
THETA, RADIUS = 0.75, 8


def make_op(device, nbx=32, nby=32, n_mov=64, seed=1000, dtype=torch.float32):
    """A small but structurally faithful ElectricOverflow stand-in."""
    torch.manual_seed(seed)
    xl = yl = 0.0
    xh = yh = 320.0
    bsx = (xh - xl) / nbx
    bsy = (yh - yl) / nby
    g = torch.Generator().manual_seed(seed)
    sx = (torch.rand(n_mov, generator=g, dtype=torch.float64) * 12.0 + 4.0).to(dtype)
    sy = (torch.rand(n_mov, generator=g, dtype=torch.float64) * 12.0 + 4.0).to(dtype)
    x = (torch.rand(n_mov, generator=g, dtype=torch.float64) * (xh - 20.0)).to(dtype)
    y = (torch.rand(n_mov, generator=g, dtype=torch.float64) * (yh - 20.0)).to(dtype)
    pos = torch.cat([x, y]).to(device=device)

    op = electric_overflow.ElectricOverflow(
        node_size_x=sx.to(device), node_size_y=sy.to(device),
        bin_center_x=torch.arange(nbx, dtype=dtype, device=device) * bsx + bsx / 2,
        bin_center_y=torch.arange(nby, dtype=dtype, device=device) * bsy + bsy / 2,
        target_density=torch.tensor(1.0, dtype=dtype, device=device),
        xl=xl, yl=yl, xh=xh, yh=yh, bin_size_x=bsx, bin_size_y=bsy,
        num_movable_nodes=n_mov, num_terminals=0, num_filler_nodes=0,
        padding=0, deterministic_flag=1, sorted_node_map=torch.arange(
            n_mov, dtype=torch.int32, device=device), movable_macro_mask=None)
    op.compute_initial_density_map(pos)
    return op, pos


class TestK1LegacyEquivalence(unittest.TestCase):
    """T-K1: theta == 0 or R == 0 is bit-identical to the pre-D25 path."""

    def test_metric_apply_is_identity_object(self):
        v = torch.randn(1024)
        self.assertIs(ec.metric_apply(v, 0.0, 8, 32, 32), v)
        self.assertIs(ec.metric_apply(v, 0.75, 0, 32, 32), v)

    def test_forward_backward_bitwise_vs_legacy_defaults(self):
        op, pos = make_op("cpu")
        nb = op.num_bins_x * op.num_bins_y
        nu = torch.zeros(nb)
        for theta, radius in ((0.0, RADIUS), (0.75, 0), (0.0, 0)):
            a = pos.detach().clone().requires_grad_(True)
            va, ga = ec.ElectricConstraintFunction.apply(a, nu, torch.tensor(1.0), op, None)
            va.backward()
            b = pos.detach().clone().requires_grad_(True)
            vb, gb = ec.ElectricConstraintFunction.apply(
                b, nu, torch.tensor(1.0), op, None, theta, radius)
            vb.backward()
            self.assertTrue(torch.equal(va, vb), f"val differs at {theta},{radius}")
            self.assertTrue(torch.equal(ga, gb), f"g differs at {theta},{radius}")
            self.assertTrue(torch.equal(a.grad, b.grad), f"grad differs at {theta},{radius}")

    def test_module_default_is_legacy(self):
        op, pos = make_op("cpu")
        m = ec.ElectricConstraint(op, op.num_movable_nodes, 0)
        self.assertEqual(m.metric_theta, 0.0)
        self.assertEqual(m.metric_radius, 0)
        nb = op.num_bins_x * op.num_bins_y
        a = pos.detach().clone().requires_grad_(True)
        v1, _ = m(a, torch.zeros(nb), 1.0)
        v1.backward()
        b = pos.detach().clone().requires_grad_(True)
        v2, _ = ec.ElectricConstraintFunction.apply(b, torch.zeros(nb), torch.tensor(1.0), op, None)
        v2.backward()
        self.assertTrue(torch.equal(a.grad, b.grad))


class TestK2SfcIdentity(unittest.TestCase):
    """T-K2: the RETURNED g is the raw residual for any theta -> S_fc == ov."""

    def test_g_bitwise_invariant_in_theta(self):
        op, pos = make_op("cpu")
        nb = op.num_bins_x * op.num_bins_y
        nu = torch.zeros(nb)
        _, g0 = ec.ElectricConstraintFunction.apply(
            pos.clone(), nu, torch.tensor(1.0), op, None, 0.0, 0)
        for theta in (0.25, 0.5, 0.75, 1.0):
            _, g = ec.ElectricConstraintFunction.apply(
                pos.clone(), nu, torch.tensor(1.0), op, None, theta, RADIUS)
            self.assertTrue(torch.equal(g0, g), f"g moved at theta={theta}")

    def test_sfc_equals_overflow_bitwise(self):
        op, pos = make_op("cpu")
        nb = op.num_bins_x * op.num_bins_y
        _, g = ec.ElectricConstraintFunction.apply(
            pos.clone(), torch.zeros(nb), torch.tensor(1.0), op, None, THETA, RADIUS)
        dmap = electric_overflow.ElectricDensityMapFunction.forward(
            pos, op.node_size_x_clamped, op.node_size_y_clamped, op.offset_x,
            op.offset_y, op.ratio, op.bin_center_x, op.bin_center_y,
            op.initial_density_map, op.target_density, op.xl, op.yl, op.xh,
            op.yh, op.bin_size_x, op.bin_size_y, op.num_movable_nodes,
            op.num_filler_nodes, op.padding, op.padding_mask, op.num_bins_x,
            op.num_bins_y, op.num_movable_impacted_bins_x,
            op.num_movable_impacted_bins_y, op.num_filler_impacted_bins_x,
            op.num_filler_impacted_bins_y, op.deterministic_flag, op.sorted_node_map)
        bin_area = op.bin_size_x * op.bin_size_y
        ov = torch.clamp(dmap.view(nb) - op.target_density * bin_area, min=0).sum()
        self.assertTrue(torch.equal(torch.clamp(g, min=0).sum(), ov))


class TestK3FiniteDifference(unittest.TestCase):
    """T-K3: the K-weighted backward matches a central difference of val."""

    def _fd_check(self, seed, idx_pick):
        op, pos = make_op("cpu", seed=seed)
        nb = op.num_bins_x * op.num_bins_y
        nu = torch.zeros(nb, dtype=torch.float64)
        p64 = pos.double()

        def val_at(p):
            pf = p.float().requires_grad_(True)
            v, _ = ec.ElectricConstraintFunction.apply(
                pf, nu.float(), torch.tensor(1.0), op, None, THETA, RADIUS)
            return v.double(), pf

        v0, pf = val_at(p64)
        v0.backward()
        ana = pf.grad.double().clone()
        n_mov = op.num_movable_nodes
        h = 1e-2
        worst = 0.0
        for i in idx_pick:
            e = torch.zeros_like(p64)
            e[i] = h
            vp, _ = val_at(p64 + e)
            vm, _ = val_at(p64 - e)
            fd = float((vp - vm) / (2 * h))
            a = float(ana[i])
            denom = max(abs(fd), abs(a), 1e-6)
            worst = max(worst, abs(fd - a) / denom)
        return worst

    def test_fd_interior(self):
        # nodes chosen deterministically; mixture of crossing / non-crossing
        worst = self._fd_check(1000, [0, 3, 7, 11, 19, 23])
        self.assertLess(worst, 5e-2, f"FD mismatch {worst}")

    def test_fd_other_seed(self):
        worst = self._fd_check(7, [1, 5, 9, 15])
        self.assertLess(worst, 5e-2, f"FD mismatch {worst}")


class TestK4Determinism(unittest.TestCase):
    """T-K4: repeated evaluation is bitwise, on each device."""

    def _run(self, device):
        op, pos = make_op(device)
        nb = op.num_bins_x * op.num_bins_y
        nu = torch.zeros(nb, device=device)
        outs = []
        for _ in range(3):
            p = pos.detach().clone().requires_grad_(True)
            v, g = ec.ElectricConstraintFunction.apply(
                p, nu, torch.tensor(1.0, device=device), op, None, THETA, RADIUS)
            v.backward()
            outs.append((v.detach().clone(), g.clone(), p.grad.clone()))
        for k in range(1, 3):
            for a, b in zip(outs[0], outs[k]):
                self.assertTrue(torch.equal(a, b))

    def test_cpu(self):
        self._run("cpu")

    @unittest.skipIf(not CUDA_FOUND or not torch.cuda.is_available(), "no CUDA")
    def test_cuda(self):
        self._run("cuda")


class TestK5BoundaryBand(unittest.TestCase):
    """T-K5: zero-padding attenuates the boundary band; probe the ratio."""

    def test_boundary_attenuation_ratio(self):
        """Probe, not a threshold gate (spec 4: 'T-K5 ... >1.3 记录').

        The value is checked against the closed form of the zero-padded
        normalised box: a corner tap sums (R+1)/(2R+1) of full weight on the
        first pass, and the separable 2-D square of the twice-applied filter
        gives interior/corner exactly.  Agreement to 1e-6 means the operator is
        the intended one; the magnitude itself is recorded for the ruling on
        reflect-padding (which is a separate shot).
        """
        nbx = nby = 64
        v = torch.ones(nbx * nby)
        out = ec.metric_apply(v, 1.0, RADIUS, nbx, nby).view(nbx, nby)
        interior = float(out[nbx // 2, nby // 2])
        corner = float(out[0, 0])
        edge = float(out[0, nby // 2])

        # closed form of the 1-D twice-applied zero-padded normalised box
        w = 2 * RADIUS + 1
        line = np.ones(nbx)
        for _ in range(2):
            line = np.array([line[max(i - RADIUS, 0):min(i + RADIUS, nbx - 1) + 1].sum() / w
                             for i in range(nbx)])
        self.assertAlmostEqual(interior, float(line[nbx // 2]) ** 2, places=6)
        self.assertAlmostEqual(corner, float(line[0]) ** 2, places=6)
        self.assertAlmostEqual(interior, 1.0, places=5)

        ratio = interior / max(corner, 1e-30)
        print(f"\n[T-K5] interior={interior:.6f} edge={edge:.6f} corner={corner:.6f} "
              f"interior/corner={ratio:.4f}  (analytic {float(line[nbx//2])**2 / float(line[0])**2:.4f}; "
              f"spec records >1.3)")
        self.assertGreater(ratio, 1.3, "boundary band should be attenuated; "
                                       "if this fails the padding is not zero-padding")

    def test_band_width_is_2R(self):
        nbx = nby = 64
        v = torch.ones(nbx * nby)
        out = ec.metric_apply(v, 1.0, RADIUS, nbx, nby).view(nbx, nby)
        row = out[nbx // 2]
        attenuated = (row < 0.999).nonzero().flatten().tolist()
        self.assertTrue(all(i < 2 * RADIUS or i >= nby - 2 * RADIUS for i in attenuated),
                        f"attenuation leaked into the interior: {attenuated}")


class TestKOperatorProperties(unittest.TestCase):
    """K must be symmetric (the force expression relies on it) and DC-1."""

    def test_symmetry(self):
        nbx = nby = 16
        n = nbx * nby
        g = torch.Generator().manual_seed(3)
        a = torch.randn(n, generator=g, dtype=torch.float64)
        b = torch.randn(n, generator=g, dtype=torch.float64)
        lhs = float(torch.dot(ec.metric_apply(a, THETA, 3, nbx, nby), b))
        rhs = float(torch.dot(a, ec.metric_apply(b, THETA, 3, nbx, nby)))
        self.assertAlmostEqual(lhs, rhs, delta=1e-9 * max(abs(lhs), 1.0))

    def test_interior_dc_gain_is_one(self):
        nbx = nby = 64
        out = ec.metric_apply(torch.ones(nbx * nby), THETA, RADIUS, nbx, nby)
        self.assertAlmostEqual(float(out.view(nbx, nby)[32, 32]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
