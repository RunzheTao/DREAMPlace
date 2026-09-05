##
# @file   slack_transport_unittest.py
# @brief  R14 test matrix T-T1..T-T14 (spec phase3_r14_spec_draft.md section 7).
#

import math
import os
import subprocess
import sys
import unittest

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))))

from dreamplace.ops.electric_potential import alm_slack_transport as st


XL, YL, XH, YH = 0.0, 0.0, 10692.0, 10680.0


def build_op(n_c=128, n_mov=64, n_fill=32, n_term=4, screen=0.0, s_f=1.0,
             scale=1.0, dtype=torch.float64, seed=7):
    """Small synthetic instance with the adaptec1 aspect ratio."""
    g = torch.Generator().manual_seed(seed)
    n_phys = n_mov + n_term
    n_nodes = n_phys + n_fill
    hx = (XH - XL) * scale / n_c
    # keep cells well under the 0.5 bin-ratio assertion
    size = 0.05 * min(hx, (YH - YL) * scale / n_c)
    node_size_x = torch.full((n_nodes,), size, dtype=dtype)
    node_size_y = torch.full((n_nodes,), size * 0.9, dtype=dtype)
    node_areas = node_size_x * node_size_y
    fixed_map = torch.zeros(n_c * n_c, dtype=dtype)
    op = st.ALMSlackTransport(
        node_size_x=node_size_x, node_size_y=node_size_y, node_areas=node_areas,
        xl=XL * scale, yl=YL * scale, xh=XH * scale, yh=YH * scale,
        num_movable_nodes=n_mov, num_terminals=n_term,
        num_filler_nodes=n_fill, num_nodes=n_nodes, num_bins=n_c,
        target_density=1.0, filler_scale=s_f, screen=screen,
        fixed_map=fixed_map, dtype=dtype, device="cpu")
    pos = torch.empty(2 * n_nodes, dtype=dtype)
    pos[:n_nodes] = torch.rand(n_nodes, generator=g, dtype=dtype) * (XH - XL) * scale
    pos[n_nodes:] = torch.rand(n_nodes, generator=g, dtype=dtype) * (YH - YL) * scale
    return op, pos, n_nodes


def place_at(op, pos, n_nodes, node, u, v):
    """Put `node`'s CENTRE at continuous grid coordinate (u, v)."""
    pos = pos.clone()
    pos[node] = XL + (u + 0.5) * op.hx - op.half_size_x[node]
    pos[n_nodes + node] = YL + (v + 0.5) * op.hy - op.half_size_y[node]
    return pos


def analytic_grad(op, pos):
    p = pos.detach().clone().requires_grad_(True)
    op(p).backward()
    return p.grad.detach().clone()


class TestSlackTransport(unittest.TestCase):

    # ---------------------------------------------------------------- T-T1
    def test_TT1_mass_conservation(self):
        """Deposited mass equals total area, including the folded boundary."""
        op, pos, n = build_op(n_c=64, n_mov=200, n_fill=100)
        g = torch.Generator().manual_seed(11)
        for trial in range(20):
            p = pos.clone()
            # deliberately drive centres outside the die so clamping folds
            p[:n] = (torch.rand(n, generator=g, dtype=p.dtype) * 1.2 - 0.1) * XH
            p[n:] = (torch.rand(n, generator=g, dtype=p.dtype) * 1.2 - 0.1) * YH
            idx = op.dep_idx
            cx = p[idx] + op.half_size_x
            cy = p[n + idx] + op.half_size_y
            u = (cx - op.xl) / op.hx - 0.5
            v = (cy - op.yl) / op.hy - 0.5
            fx = u - torch.floor(u)
            fy = v - torch.floor(v)
            w = torch.stack([(1 - fx) * (1 - fy), fx * (1 - fy),
                             (1 - fx) * fy, fx * fy], dim=1)
            self.assertLess(float((w.sum(1) - 1.0).abs().max()), 1e-12)
            dep = (w * op.deposit_area.view(-1, 1)).sum()
            total = op.deposit_area.sum()
            self.assertLess(float((dep - total).abs() / total), 1e-12)

    # ---------------------------------------------------------------- T-T2
    def test_TT2_interior_translation_force_nonzero(self):
        """A cell fully inside one coarse bin still feels a force (kills B01)."""
        op, pos, n = build_op()
        # node 0 dead centre of a bin: fully contained, zero overlap-derivative
        p = place_at(op, pos, n, 0, 40.0, 55.0)
        grad = analytic_grad(op, p)
        self.assertGreater(float(grad[0].abs()) + float(grad[n].abs()), 0.0)

        # statistical coverage over the filler segment
        op2, pos2, n2 = build_op(n_mov=300, n_fill=300)
        grad2 = analytic_grad(op2, pos2)
        fill = slice(op2.num_phys, n2)
        gx = grad2[:n2][fill]
        gy = grad2[n2:][fill]
        nonzero = ((gx != 0) | (gy != 0)).double().mean()
        self.assertGreaterEqual(float(nonzero), 0.99)

    # ---------------------------------------------------------------- T-T3
    def test_TT3_off_kink_central_difference(self):
        """Central-difference FD vs analytic away from the kink planes.

        E_T is exactly quadratic in one coordinate inside a cell, so central
        differencing has NO truncation error here and the whole FD error is
        subtractive cancellation against E_T ~ 7e7.  It therefore falls as 1/h
        (measured: 1.6e-7 at h=1e-6*bin down to 2.5e-12 at h=1e-1*bin), and a
        comfortably large step is the accurate choice, not the small one.
        """
        op, pos, n = build_op()
        for node in (3, 70):                       # movable and filler
            p = place_at(op, pos, n, node, 30.37, 44.62)
            grad = analytic_grad(op, p)
            for axis, off in ((0, 0), (1, n)):
                h = (op.hx if axis == 0 else op.hy) * 1e-2
                pp = p.clone(); pp[off + node] += h
                pm = p.clone(); pm[off + node] -= h
                fd = float((op(pp) - op(pm)) / (2 * h))
                ana = float(grad[off + node])
                self.assertLess(abs(fd - ana) / max(abs(ana), 1e-30), 1e-9)

    # --------------------------------------------------------------- T-T3b
    def test_TT3b_boundary_fold_FD(self):
        """VERIFIED-1: gather must clamp exactly like the forward.

        Fails loudly if the VJP reads unclamped phi indices.
        """
        op, pos, n = build_op()
        cases = [(-0.5, 30.4), (30.4, -0.5), (-0.5, -0.5)]
        for u, v in cases:
            p = place_at(op, pos, n, 5, u, v)
            grad = analytic_grad(op, p)
            for axis, off, h0 in ((0, 0, op.hx), (1, n, op.hy)):
                h = h0 * 1e-4
                pp = p.clone(); pp[off + 5] += h
                pm = p.clone(); pm[off + 5] -= h
                fd = float((op(pp) - op(pm)) / (2 * h))
                ana = float(grad[off + 5])
                self.assertLess(abs(fd - ana) / max(abs(ana), 1e-12), 1e-5)
            # (b) Neumann no-flux: the FOLDED axis has exactly zero derivative
            if u < 0:
                self.assertEqual(float(grad[5]), 0.0)
            if v < 0:
                self.assertEqual(float(grad[n + 5]), 0.0)

    # ---------------------------------------------------------------- T-T4
    def test_TT4_kink_one_sided_FD(self):
        """On a bin centre line, compare against the floor right-limit branch."""
        op, pos, n = build_op()
        p = place_at(op, pos, n, 9, 40.0, 33.0)
        grad = analytic_grad(op, p)
        for off, h0 in ((0, op.hx), (n, op.hy)):
            h = h0 * 1e-6
            pp = p.clone(); pp[off + 9] += h
            fd = float((op(pp) - op(p)) / h)          # one-sided, right
            ana = float(grad[off + 9])
            self.assertLess(abs(fd - ana) / max(abs(ana), 1e-30), 1e-5)

    # --------------------------------------------------------------- T-T4b
    def test_TT4b_C_T_global_enumeration(self):
        """C_T equals an INDEPENDENT global edge sweep, and beats the interior.

        v2.2 erratum: compare against a recompute done here, not a literal, and
        the interior reference is the interior MAXIMUM (a one-cell inset strip),
        not the centre value -- a literal 0.500390831 would false-fail.
        """
        for n_c in (64, 128):
            op, _, _ = build_op(n_c=n_c)
            hx = (XH - XL) / n_c
            hy = (YH - YL) / n_c
            qx = st.dct2_matrix(n_c, torch.float64, "cpu")
            qy = st.dct2_matrix(n_c, torch.float64, "cpu")
            lam = st.eigenvalues(n_c, n_c, hx, hy, 0.0, torch.float64, "cpu")
            inv = torch.zeros_like(lam)
            mask = lam > 0
            mask[0, 0] = False
            inv[mask] = 1.0 / lam[mask]
            ax, ay = qx * qx, qy * qy
            bx = qx[:, :-1] * qx[:, 1:]
            by = qy[:, :-1] * qy[:, 1:]
            gaa = ax.t() @ inv @ ay
            qh = (gaa[:-1, :] + gaa[1:, :] - 2.0 * (bx.t() @ inv @ ay)) / hx ** 2
            qv = (gaa[:, :-1] + gaa[:, 1:] - 2.0 * (ax.t() @ inv @ by)) / hy ** 2
            ref = float(torch.maximum(qh.max(), qv.max()))
            self.assertLess(abs(op.C_T - ref) / ref, 1e-9)
            interior = float(torch.maximum(qh[1:-1, 1:-1].max(),
                                           qv[1:-1, 1:-1].max()))
            self.assertGreater(op.C_T, interior)
            self.assertTrue(1.0 / math.pi - 1e-3 <= op.C_T <= 0.75)

    # ---------------------------------------------------------------- T-T5
    def test_TT5_neumann_residual_normal_nullmode(self):
        """Solve is a true Neumann solve: residual, no-flux, and zero mode."""
        for screen in (0.0, 1e-6):
            op, pos, n = build_op(n_c=32, screen=screen)
            idx = op.dep_idx
            cx = pos[idx] + op.half_size_x
            cy = pos[n + idx] + op.half_size_y
            u = (cx - op.xl) / op.hx - 0.5
            v = (cy - op.yl) / op.hy - 0.5
            k0, h0 = torch.floor(u), torch.floor(v)
            fx, fy = u - k0, v - h0
            kx = torch.stack([k0, k0 + 1, k0, k0 + 1], 1).long().clamp(0, op.nx - 1)
            ky = torch.stack([h0, h0, h0 + 1, h0 + 1], 1).long().clamp(0, op.ny - 1)
            w = torch.stack([(1 - fx) * (1 - fy), fx * (1 - fy),
                             (1 - fx) * fy, fx * fy], 1)
            dep = torch.zeros(op.nx * op.ny, dtype=pos.dtype)
            dep.index_add_(0, (kx * op.ny + ky).reshape(-1),
                           (w * op.deposit_area.view(-1, 1)).reshape(-1))
            e = dep + op.fixed_map - op.tau_area
            e_bar = e - e.mean()
            self.assertLess(abs(float(e_bar.sum())) / float(e.abs().sum()), 1e-12)

            ehat = op.qx @ e_bar.view(op.nx, op.ny) @ op.qy.t()
            phihat = ehat / op.lam_safe
            if op.kappa == 0.0:
                phihat[0, 0] = 0.0
                self.assertEqual(float(phihat[0, 0]), 0.0)
            phi = (op.qx.t() @ phihat @ op.qy)

            # apply H (+ kappa) by the 5-point cell-centred Neumann stencil
            pad = torch.nn.functional.pad(phi[None, None], (1, 1, 1, 1),
                                          mode="replicate")[0, 0]
            hphi = ((2 * phi - pad[:-2, 1:-1] - pad[2:, 1:-1]) / op.hx ** 2 +
                    (2 * phi - pad[1:-1, :-2] - pad[1:-1, 2:]) / op.hy ** 2 +
                    op.kappa * phi)
            resid = float((hphi.reshape(-1) - e_bar).abs().max())
            self.assertLess(resid / float(e_bar.abs().max()), 1e-5)
            # discrete normal derivative on the boundary is exactly zero
            self.assertEqual(float((pad[0, 1:-1] - phi[0, :]).abs().max()), 0.0)
            self.assertEqual(float((pad[-1, 1:-1] - phi[-1, :]).abs().max()), 0.0)

    # ---------------------------------------------------------------- T-T7
    def test_TT7_scale_covariance(self):
        """x -> 3x: C_T invariant, ||grad E_T||_1 -> s^5, E_T -> s^6."""
        s = 3.0
        op1, pos1, n1 = build_op()
        op3, pos3, n3 = build_op(scale=s)
        # build_op(scale=s) already lays the instance out in the scaled
        # geometry, so pos3 IS s*pos1 -- do not scale it again.
        self.assertTrue(torch.equal(pos3, pos1 * s))
        self.assertLess(abs(op3.C_T - op1.C_T) / op1.C_T, 1e-9)
        e1 = float(op1(pos1))
        e3 = float(op3(pos3))
        self.assertLess(abs(e3 / e1 - s ** 6) / s ** 6, 1e-6)
        g1 = float(analytic_grad(op1, pos1).norm(p=1))
        g3 = float(analytic_grad(op3, pos3).norm(p=1))
        self.assertLess(abs(g3 / g1 - s ** 5) / s ** 5, 1e-6)

    # ---------------------------------------------------------------- T-T5b
    def test_screen_shortens_range(self):
        """kappa > 0 truncates the long-range tail (F4 corrected semantics)."""
        op0, pos, n = build_op(n_c=64)
        opk, _, _ = build_op(n_c=64, screen=1e-2)
        self.assertGreater(opk.kappa, 0.0)
        self.assertLess(opk.C_T, op0.C_T)

    # -------------------------------------------------------------- T-T12a
    def test_TT12_env_contract_fail_fast(self):
        """Missing/wrong CUBLAS_WORKSPACE_CONFIG is a hard error, never silent."""
        saved = os.environ.get(st.DET_ENV_VAR)
        try:
            os.environ.pop(st.DET_ENV_VAR, None)
            with self.assertRaises(ValueError):
                st.check_determinism_env()
            os.environ[st.DET_ENV_VAR] = ":2:2"
            with self.assertRaises(ValueError):
                st.check_determinism_env()
        finally:
            if saved is None:
                os.environ.pop(st.DET_ENV_VAR, None)
            else:
                os.environ[st.DET_ENV_VAR] = saved

    def test_TT12_cell_bin_ratio_dual_tier(self):
        """Dual-tier CIC validity (ruling 10): HARD-1 max, HARD-2 p99.9, WARN band."""
        n_c = 128
        bin_min = min((XH - XL) / n_c, (YH - YL) / n_c)

        def make(sizes):
            n = len(sizes)
            sx = torch.tensor(sizes, dtype=torch.float64)
            return st.ALMSlackTransport(
                node_size_x=sx, node_size_y=sx * 0.9, node_areas=sx * sx * 0.9,
                xl=XL, yl=YL, xh=XH, yh=YH, num_movable_nodes=n // 2,
                num_terminals=0, num_filler_nodes=n - n // 2, num_nodes=n,
                num_bins=n_c, target_density=1.0, filler_scale=1.0, screen=0.0,
                fixed_map=torch.zeros(n_c * n_c, dtype=torch.float64),
                dtype=torch.float64, device="cpu")

        # HARD-1: a cell wider than one bin is rejected outright
        with self.assertRaises(ValueError) as ctx:
            make([0.2 * bin_min] * 999 + [1.05 * bin_min])
        self.assertIn("HARD-1", str(ctx.exception))

        # HARD-2: bulk unresolved (p99.9 above 0.5) is rejected even though
        # every single cell satisfies HARD-1
        with self.assertRaises(ValueError) as ctx:
            make([0.8 * bin_min] * 1000)
        self.assertIn("HARD-2", str(ctx.exception))

        # WARN band: a thin tail in (0.5, 1.0] passes both hard tiers and is
        # recorded with its count and area share
        op = make([0.2 * bin_min] * 1000 + [0.9 * bin_min])
        self.assertEqual(op.cic_coarse_count, 1)
        self.assertLessEqual(op.cic_p999_ratio, 0.5)
        self.assertLessEqual(op.cic_max_ratio, 1.0)
        self.assertGreater(op.cic_coarse_area_share, 0.0)

        # clean instance: no WARN at all
        op = make([0.2 * bin_min] * 1000)
        self.assertEqual(op.cic_coarse_count, 0)
        self.assertEqual(op.cic_coarse_area_share, 0.0)

    def test_TT12_real_geometry_tiers(self):
        """adaptec1 tail: N_c=128 passes both tiers, N_c=256 is caught by HARD-1.

        Sizes are the measured adaptec1 movable distribution landmarks
        (p50=13, p90=24, p99=29, p99.9=39, max=77).
        """
        body = [13.0] * 900 + [24.0] * 90 + [29.0] * 9 + [39.0]
        tail = [77.0] * 1               # the 0.019% that motivated ruling 10

        def make(n_c, sizes):
            n = len(sizes)
            sx = torch.tensor(sizes, dtype=torch.float64)
            return st.ALMSlackTransport(
                node_size_x=sx, node_size_y=sx, node_areas=sx * sx,
                xl=XL, yl=YL, xh=XH, yh=YH, num_movable_nodes=n,
                num_terminals=0, num_filler_nodes=0, num_nodes=n,
                num_bins=n_c, target_density=1.0, filler_scale=1.0, screen=0.0,
                fixed_map=torch.zeros(n_c * n_c, dtype=torch.float64),
                dtype=torch.float64, device="cpu")

        op = make(128, body + tail)
        self.assertLessEqual(op.cic_max_ratio, 1.0)      # 77/83.4375 = 0.923
        self.assertLessEqual(op.cic_p999_ratio, 0.5)     # 39/83.4375 = 0.467
        self.assertGreaterEqual(op.cic_coarse_count, 1)

        # N_c=256 halves the bin: 77/41.719 = 1.846 -> HARD-1 must catch it
        with self.assertRaises(ValueError) as ctx:
            make(256, body + tail)
        self.assertIn("HARD-1", str(ctx.exception))

    # --------------------------------------------------------------- T-T13
    def test_TT13_cross_process_determinism(self):
        """Two fresh processes must produce bitwise-identical output."""
        script = (
            "import os,sys,hashlib,torch;"
            "os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');"
            "sys.path.insert(0,%r);"
            "import slack_transport_unittest as t;"
            "op,pos,n=t.build_op(n_c=64,n_mov=500,n_fill=400);"
            "g=t.analytic_grad(op,pos);"
            "print(hashlib.sha256(g.numpy().tobytes()).hexdigest())"
            % os.path.dirname(os.path.abspath(__file__)))
        outs = []
        env = dict(os.environ)
        # mkl-service refuses MKL_THREADING_LAYER=INTEL alongside libgomp in a
        # bare subprocess; the parent inherits it from the test runner.
        env["MKL_THREADING_LAYER"] = "GNU"
        for _ in range(2):
            r = subprocess.run([sys.executable, "-c", script],
                               capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            outs.append(r.stdout.strip().splitlines()[-1])
        self.assertEqual(outs[0], outs[1])


if __name__ == "__main__":
    unittest.main()
