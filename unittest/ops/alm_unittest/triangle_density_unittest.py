##
# @file   triangle_density_unittest.py
# @brief  DT golden replay, mass conservation, S_fc/overflow bandwidth, CUDA.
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

from dreamplace.ops.triangle_density import triangle_density as td
from dreamplace.ops.electric_potential import electric_overflow
import dreamplace.configure as configure


FP64_RTOL = 1e-10
FP64_ATOL = 1e-10
CUDA_RTOL = 1e-6
CUDA_FOUND = configure.compile_configurations["CUDA_FOUND"] == "TRUE"
SFC_LO, SFC_HI = 0.8886, 1.0438


def load_golden():
    path = os.path.join(HERE, "alm_golden.npz")
    raw = np.load(path, allow_pickle=True)
    meta = json.loads(str(raw["meta_json"]))
    return meta, list(raw["density"])


def _t(array, dtype, device):
    return torch.tensor(np.ascontiguousarray(array), dtype=dtype, device=device)


def run_op(case, dtype, device, deterministic_flag=0):
    pos = _t(case["pos"], dtype, device).requires_grad_(True)
    nu = _t(case["nu"], dtype, device)
    sigma = torch.as_tensor(float(case["sigma"]), dtype=dtype, device=device)
    node_size_x = _t(case["node_size_x"], dtype, device)
    node_size_y = _t(case["node_size_y"], dtype, device)
    areas = _t(case["areas"], dtype, device)
    rho_t_cap = _t(case["rho_t_cap"], dtype, device)
    val, g = td.TriangleDensityFunction.apply(
        pos, nu, sigma, node_size_x, node_size_y, areas, rho_t_cap,
        float(case["xl"]), float(case["yl"]), float(case["xh"]),
        float(case["yh"]), float(case["bin_size_x"]), float(case["bin_size_y"]),
        float(case["r"]), int(case["num_bins_x"]), int(case["num_bins_y"]),
        int(case["num_movable"]), int(case["num_filler"]),
        int(deterministic_flag))
    (grad_pos,) = torch.autograd.grad(val, pos)
    density = g + rho_t_cap
    act = torch.clamp(nu.view(-1) + sigma * g, min=0)
    return val, g, act, density, grad_pos


def rel_err(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.abs(b), 1e-30)
    return float(np.max(np.abs(a - b) / denom))


class TriangleDensityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.cases = load_golden()
        print("alm_golden meta:", json.dumps(cls.meta, indent=2, default=str))
        print("triangle_density module file:", td.__file__)
        cls.max_D_rel = 0.0
        cls.max_val_rel = 0.0
        cls.max_g_rel = 0.0
        cls.max_grad_rel = 0.0
        cls.max_cuda_rel = 0.0

    def _compare_case(self, case, dtype, device, rtol, atol, record=True):
        val, g, act, density, grad = run_op(case, dtype, device)
        name = case["name"]
        checks = (
            (float(val.detach().cpu()), float(case["val"]), "val"),
            (density.detach().cpu().numpy(), case["D"], "D"),
            (g.detach().cpu().numpy(), case["g"], "g"),
            (act.detach().cpu().numpy(), case["act"], "act"),
            (grad.detach().cpu().numpy(), case["grad_pos"], "grad_pos"),
        )
        for got, exp, label in checks:
            self.assertTrue(
                np.allclose(got, exp, rtol=rtol, atol=atol),
                "%s %s mismatch" % (name, label))
        if record and dtype == torch.float64:
            self.__class__.max_val_rel = max(self.max_val_rel, rel_err(checks[0][0], checks[0][1]))
            self.__class__.max_D_rel = max(self.max_D_rel, rel_err(checks[1][0], checks[1][1]))
            self.__class__.max_g_rel = max(self.max_g_rel, rel_err(checks[2][0], checks[2][1]))
            self.__class__.max_grad_rel = max(self.max_grad_rel, rel_err(checks[4][0], checks[4][1]))

    def test_cpu_fp64_golden(self):
        for case in self.cases:
            self._compare_case(case, torch.float64, torch.device("cpu"),
                               FP64_RTOL, FP64_ATOL)
        print("max rel err val/D/g/grad = %g / %g / %g / %g" %
              (self.max_val_rel, self.max_D_rel, self.max_g_rel, self.max_grad_rel))

    def test_deterministic_self_repro(self):
        case = self.cases[0]
        a = run_op(case, torch.float64, torch.device("cpu"), 1)
        b = run_op(case, torch.float64, torch.device("cpu"), 1)
        for x, y, label in zip(a, b, ("val", "g", "act", "D", "grad")):
            self.assertTrue(torch.equal(x, y), label)

    def test_dt1_mass_conservation(self):
        for case in self.cases:
            if "DT1" not in list(case["tags"]):
                continue
            _val, _g, _act, density, _grad = run_op(
                case, torch.float64, torch.device("cpu"))
            n = case["pos"].size // 2
            movable = int(case["num_movable"])
            filler = int(case["num_filler"])
            areas = case["areas"]
            used = np.concatenate([areas[:movable], areas[n - filler:n] if filler else []])
            mass_tol = 1e-10
            self.assertLessEqual(
                abs(float(density.sum()) - float(used.sum())), mass_tol,
                case["name"])

    def test_density_mode_bc_raise(self):
        case = self.cases[0]
        dtype = torch.float64
        device = torch.device("cpu")
        with self.assertRaises(NotImplementedError):
            td.TriangleDensity(
                _t(case["node_size_x"], dtype, device),
                _t(case["node_size_y"], dtype, device),
                _t(case["areas"], dtype, device),
                float(case["xl"]), float(case["yl"]), float(case["xh"]),
                float(case["yh"]), float(case["bin_size_x"]),
                float(case["bin_size_y"]), int(case["num_bins_x"]),
                int(case["num_bins_y"]), float(case["r"]),
                int(case["num_movable"]), int(case["num_filler"]),
                cap=_t(case["cap"], dtype, device),
                rho_t=float(case["rho_t"]),
                density_mode="B")

    def test_fp64_gradcheck_small(self):
        case = None
        for item in self.cases:
            if item["name"] == "dt2_phr_grad":
                case = item
                break
        self.assertIsNotNone(case)
        dtype = torch.float64
        device = torch.device("cpu")
        pos = _t(case["pos"], dtype, device).requires_grad_(True)
        nu = _t(case["nu"], dtype, device)
        sigma = torch.as_tensor(float(case["sigma"]), dtype=dtype, device=device)
        node_size_x = _t(case["node_size_x"], dtype, device)
        node_size_y = _t(case["node_size_y"], dtype, device)
        areas = _t(case["areas"], dtype, device)
        rho_t_cap = _t(case["rho_t_cap"], dtype, device)

        def fn(p):
            val, _g = td.TriangleDensityFunction.apply(
                p, nu, sigma, node_size_x, node_size_y, areas, rho_t_cap,
                float(case["xl"]), float(case["yl"]), float(case["xh"]),
                float(case["yh"]), float(case["bin_size_x"]),
                float(case["bin_size_y"]), float(case["r"]),
                int(case["num_bins_x"]), int(case["num_bins_y"]),
                int(case["num_movable"]), int(case["num_filler"]), 1)
            return val

        self.assertTrue(
            torch.autograd.gradcheck(fn, (pos,), eps=1e-6, atol=1e-5, rtol=1e-4))

    def test_sfc_overflow_bandwidth(self):
        # Golden 32-bin adaptec1 sample is under capacity (S_fc=0).  Use a
        # crowded r=1*bin instance so both residuals are positive.
        dtype = torch.float64
        n = 16
        xs = torch.linspace(1.5, 2.5, 4, dtype=dtype)
        ys = torch.linspace(1.5, 2.5, 4, dtype=dtype)
        cx, cy = torch.meshgrid(xs, ys, indexing="ij")
        pos = torch.cat([cx.reshape(-1), cy.reshape(-1)])
        sx = torch.full((n,), 0.8, dtype=dtype)
        sy = torch.full((n,), 0.8, dtype=dtype)
        areas = sx * sy
        xl = yl = 0.0
        xh = yh = 4.0
        nbx = nby = 4
        bsx = bsy = 1.0
        r = 1.0
        rho_t = 0.5
        cap = torch.full((nbx * nby,), bsx * bsy, dtype=dtype)
        nu = torch.zeros_like(cap)
        sigma = torch.tensor(1.0, dtype=dtype)
        val, g = td.TriangleDensityFunction.apply(
            pos, nu, sigma, sx, sy, areas, rho_t * cap,
            xl, yl, xh, yh, bsx, bsy, r, nbx, nby, n, 0, 0)
        a_mov = float(areas.sum())
        s_fc = float(torch.clamp(g, min=0).sum() / a_mov)
        bin_cx = torch.linspace(xl + 0.5 * bsx, xh - 0.5 * bsx, nbx, dtype=dtype)
        bin_cy = torch.linspace(yl + 0.5 * bsy, yh - 0.5 * bsy, nby, dtype=dtype)
        overflow_op = electric_overflow.ElectricOverflow(
            sx, sy, bin_cx, bin_cy, target_density=rho_t,
            xl=xl, yl=yl, xh=xh, yh=yh, bin_size_x=bsx, bin_size_y=bsy,
            num_movable_nodes=n, num_terminals=0, num_filler_nodes=0,
            padding=0, deterministic_flag=1,
            sorted_node_map=torch.arange(n, dtype=torch.int32))
        density_cost, _max_den = overflow_op(pos)
        overflow = float(density_cost.reshape(()) / a_mov)
        ratio = s_fc / overflow
        print("S_fc=%g overflow=%g ratio=%g (band [%g, %g]) val=%g" %
              (s_fc, overflow, ratio, SFC_LO, SFC_HI, float(val)))
        self.assertGreater(overflow, 0.0)
        self.assertGreaterEqual(ratio, SFC_LO)
        self.assertLessEqual(ratio, SFC_HI)

    @unittest.skipUnless(CUDA_FOUND and torch.cuda.is_available(), "no CUDA")
    def test_cuda_cpu_and_golden(self):
        device = torch.device("cuda")
        max_rel = 0.0
        for case in self.cases:
            val_c, g_c, _a, D_c, grad_c = run_op(
                case, torch.float64, torch.device("cpu"), 1)
            val_g, g_g, _a2, D_g, grad_g = run_op(
                case, torch.float64, device, 1)
            for a, b, label in (
                    (float(val_g.cpu()), float(val_c), "val"),
                    (D_g.cpu().numpy(), D_c.detach().numpy(), "D"),
                    (g_g.cpu().numpy(), g_c.detach().numpy(), "g"),
                    (grad_g.cpu().numpy(), grad_c.detach().numpy(), "grad")):
                err = rel_err(a, b)
                max_rel = max(max_rel, err)
                self.assertLessEqual(
                    err, CUDA_RTOL,
                    "%s %s CUDA vs CPU rel %g" % (case["name"], label, err))
            self._compare_case(case, torch.float64, device, CUDA_RTOL, 1e-8,
                               record=False)
        self.__class__.max_cuda_rel = max_rel
        print("CUDA vs CPU max rel err = %g" % max_rel)

    def _cases_with_tag(self, tag):
        return [c for c in self.cases if tag in list(c["tags"])]

    def test_dt4_active_boundary_continuity(self):
        # 03 §6 DT4: sweep ν+σg through 0; val and grad have no jump.
        cases = self._cases_with_tag("DT4")
        self.assertGreaterEqual(len(cases), 3, "DT4 golden snapshots missing")
        dtype = torch.float64
        device = torch.device("cpu")
        ordered = sorted(cases, key=lambda c: float(c["dt4_probe_x"]))
        vals, grads = [], []
        for case in ordered:
            val, _g, act, _D, grad = run_op(case, dtype, device)
            vals.append(float(val.detach()))
            grads.append(grad.detach().cpu().clone())
            residual = float((torch.as_tensor(case["nu"])
                              + float(case["sigma"]) * _g.detach().cpu().reshape(-1))[0])
            if case["name"] == "dt4_active_cross":
                self.assertLessEqual(abs(residual), 1e-9)
                self.assertLessEqual(float(act.abs().max()), 1e-9)
        # Neighboring snapshots (Δx=1e-3) must not jump.
        for i in range(1, len(ordered)):
            dx = abs(float(ordered[i]["dt4_probe_x"]) - float(ordered[i - 1]["dt4_probe_x"]))
            self.assertLess(abs(vals[i] - vals[i - 1]), 1e-5)
            self.assertLess(float((grads[i] - grads[i - 1]).abs().max()), 0.05)
            self.assertGreater(dx, 0.0)

        # Independent C++ sweep. g is mark_non_differentiable; slope of g[0]
        # is a centered difference of the forward residual (same quantity
        # proto autograds). val and dval/dx come from the op backward.
        cross_case = next(c for c in cases if c["name"] == "dt4_active_cross")
        crossing = float(cross_case["dt4_crossing_x"])
        sigma = float(cross_case["sigma"])

        def eval_at(px):
            pos = _t(cross_case["pos"], dtype, device).clone()
            pos[0] = px
            pos = pos.detach().requires_grad_(True)
            nu = _t(cross_case["nu"], dtype, device)
            sig = torch.as_tensor(sigma, dtype=dtype, device=device)
            node_size_x = _t(cross_case["node_size_x"], dtype, device)
            node_size_y = _t(cross_case["node_size_y"], dtype, device)
            areas = _t(cross_case["areas"], dtype, device)
            rho_t_cap = _t(cross_case["rho_t_cap"], dtype, device)
            val, g = td.TriangleDensityFunction.apply(
                pos, nu, sig, node_size_x, node_size_y, areas, rho_t_cap,
                float(cross_case["xl"]), float(cross_case["yl"]),
                float(cross_case["xh"]), float(cross_case["yh"]),
                float(cross_case["bin_size_x"]), float(cross_case["bin_size_y"]),
                float(cross_case["r"]), int(cross_case["num_bins_x"]),
                int(cross_case["num_bins_y"]), int(cross_case["num_movable"]),
                int(cross_case["num_filler"]), 0)
            (grad,) = torch.autograd.grad(val, pos)
            residual = float((nu.reshape(-1)[0] + sig * g.reshape(-1)[0]).detach())
            return (float(val.detach()), float(grad[0].detach()), residual,
                    float(g.reshape(-1)[0].detach()))

        val_c, grad_c, res_c, _g0 = eval_at(crossing)
        self.assertLessEqual(abs(res_c), 1e-8)
        self.assertAlmostEqual(grad_c, 0.0, delta=1e-7)
        hs = 1e-6
        slope = (eval_at(crossing + hs)[3] - eval_at(crossing - hs)[3]) / (2.0 * hs)
        curvature = sigma * slope * slope
        for eps in (1e-4, 1e-6):
            left_v, left_g, _, _ = eval_at(crossing - eps)
            right_v, right_g, _, _ = eval_at(crossing + eps)
            value_jump = abs(right_v - left_v)
            gradient_jump = abs(right_g - left_g)
            self.assertLessEqual(value_jump, 0.6 * abs(curvature) * eps ** 2 + 1e-18)
            self.assertLessEqual(gradient_jump, 1.2 * abs(curvature) * eps + 1e-12)
            self.assertGreaterEqual(gradient_jump, 0.8 * abs(curvature) * eps - 1e-12)

    def test_dt7_infeasible_nu_cap_sigma_upgrade_predicate(self):
        # 03 §6 DT7, op-level: A_mov > ρ_t Σ cap, ν=min([ν+σg]₊,ν_max) caps,
        # so the documented σ-upgrade path (nu_capped_streak ≥ 2) is armed.
        # Full toy ALM loop stays on proto (DT6).
        cases = self._cases_with_tag("DT7")
        self.assertEqual(len(cases), 1, "expected one DT7 golden")
        case = cases[0]
        val, g, act, _D, _grad = run_op(case, torch.float64, torch.device("cpu"))
        areas = case["areas"]
        movable = int(case["num_movable"])
        a_mov = float(areas[:movable].sum())
        allow = float(case["rho_t"]) * float(case["cap"].sum())
        self.assertGreater(a_mov, allow)
        s_fc = float(torch.clamp(g, min=0).sum() / a_mov)
        floor = float(case["s_fc_floor"])
        self.assertGreaterEqual(s_fc + 1e-12, floor)
        bin_area = float(case["bin_size_x"]) * float(case["bin_size_y"])
        nu_max = float(case["nu_max_scale"]) * float(case["sigma"]) * bin_area
        act_max = float(act.max())
        self.assertGreater(act_max, nu_max)
        nu_plus = torch.minimum(act, torch.as_tensor(nu_max, dtype=act.dtype))
        self.assertGreaterEqual(float(nu_plus.max()), nu_max * (1.0 - 1e-12))
        # σ-upgrade predicate in ALMPlace: cap_persistent if nu_capped 2 rounds.
        nu_capped = bool((act > nu_max).any())
        self.assertTrue(nu_capped)
        feasible_enough = s_fc <= 0.088
        self.assertFalse(feasible_enough)
        would_upgrade_sigma = nu_capped or (not feasible_enough)
        self.assertTrue(would_upgrade_sigma)

    def test_dt8_order_second_difference_ratio(self):
        # 03 §6 DT8-order: second-diff of D_b along a path across bin
        # boundaries; footprint C² ⇒ ratio 0.50 ± 0.05 when h is halved.
        cases = [c for c in self.cases if "DT8-order" in list(c["tags"])]
        self.assertEqual(len(cases), 1, "expected one DT8-order golden")
        case = cases[0]
        dtype = torch.float64
        device = torch.device("cpu")
        nby = int(case["num_bins_y"])
        bin_index = 1 * nby + 0  # bin x=1
        node_size_x = _t(case["node_size_x"], dtype, device)
        node_size_y = _t(case["node_size_y"], dtype, device)
        areas = _t(case["areas"], dtype, device)
        rho_t_cap = _t(case["rho_t_cap"], dtype, device)
        nu = _t(case["nu"], dtype, device)
        sigma = torch.as_tensor(float(case["sigma"]), dtype=dtype, device=device)
        py = float(case["pos"][1])

        def density_at(px):
            pos = torch.tensor([px, py], dtype=dtype, device=device)
            _val, g = td.TriangleDensityFunction.apply(
                pos, nu, sigma, node_size_x, node_size_y, areas, rho_t_cap,
                float(case["xl"]), float(case["yl"]), float(case["xh"]),
                float(case["yh"]), float(case["bin_size_x"]),
                float(case["bin_size_y"]), float(case["r"]),
                int(case["num_bins_x"]), int(case["num_bins_y"]),
                int(case["num_movable"]), int(case["num_filler"]), 0)
            return float((g + rho_t_cap).reshape(-1)[bin_index].detach())

        # g is non-differentiable in the C++ op; recover dD/dx by centered
        # differences of the forward density (proto autograds the same D_b).
        def dD_dx(px, delta=1e-7):
            return (density_at(px + delta) - density_at(px - delta)) / (2.0 * delta)

        reference_h = 2.0e-6
        for x0 in (1.0, 2.0):
            def derivative_difference(h):
                return (dD_dx(x0 + h) - dD_dx(x0)) / h

            reference = derivative_difference(reference_h)
            errors = [abs(derivative_difference(h) - reference) for h in (0.04, 0.02)]
            ratio = errors[1] / errors[0]
            self.assertAlmostEqual(
                ratio, 0.50, delta=0.05,
                msg="DT8-order first-diff-of-grad ratio at x0=%g got %g" % (x0, ratio))

            def scaled_third(h):
                vals = [density_at(x0 - h + i * h) for i in range(4)]
                return abs(vals[3] - 3 * vals[2] + 3 * vals[1] - vals[0]) / h ** 2

            third = [scaled_third(h) for h in (0.04, 0.02)]
            third_ratio = third[1] / third[0]
            self.assertAlmostEqual(
                third_ratio, 0.50, delta=0.05,
                msg="DT8-order third-diff ratio at x0=%g got %g" % (x0, third_ratio))


if __name__ == "__main__":
    unittest.main(verbosity=2)
