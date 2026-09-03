##
# @file   tsrf_unittest.py
# @brief  TSRF unit tests: Tier A (pure tsrf.py) and Tier B (built dreamplace).
#

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if INSTALL_OR_SRC not in sys.path:
    sys.path.insert(0, INSTALL_OR_SRC)
_DREAMPLACE_DIR = os.path.join(INSTALL_OR_SRC, "dreamplace")
if _DREAMPLACE_DIR not in sys.path:
    sys.path.insert(0, _DREAMPLACE_DIR)

_spec = importlib.util.spec_from_file_location(
    "tsrf", os.path.join(INSTALL_OR_SRC, "dreamplace", "tsrf.py"))
tsrf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tsrf)

HAVE_DREAMPLACE = False
np = None
nn = None
pom = None
mrw = None
lse = None
try:
    import numpy as np
    from torch import nn
    from dreamplace.ops.moreau_range_wirelength import moreau_range_wirelength as mrw
    from dreamplace.ops.logsumexp_wirelength import logsumexp_wirelength as lse
    import dreamplace.configure as configure  # noqa: F401
    import dreamplace.PlaceObjALM as pom
    HAVE_DREAMPLACE = True
except Exception:
    HAVE_DREAMPLACE = False


STAGE1_ALM = {
    "eta_t": 40.0,
    "delta_gap": 0.01,
    "ramp_rounds": 40,
    "kappa_rho_max": 2.0,
    "outer_rounds": 1600,
    "inner_steps": 1,
    "keep_momentum_after_freeze": 1,
    "per_net_rho": 1,
    "eps0": 1.0,
    "beta_eps": 0.5,
    "eps_min": 0.0001,
    "eps_residual_scale": 0.1,
    "density_mode": "A",
    "alternate_xy": 0,
    "freeze_terminals": True,
    "rho_advance": "v2",
    "density_model": "eplace",
    "rho_overflow_gate": "delta",
    "tail_mode": "lse",
    "tail_degree_min": 3,
    "tail_mu": 1.0,
    "tail_anneal": "ov",
    "tail_ov_hi": 0.15,
    "tail_ov_lo": 0.05,
    "span_floor_mode": "tsrf",
}

LOG_RE = re.compile(
    r"^TSRF outer=\d+ ov=[0-9.eE+-]+ ov_gate=[0-9.eE+-]+ "
    r"gate=(off|active|done) "
    r"confirmed=\d+ floored=\d+ flips=\d+ flip_pct=[0-9.]+% "
    r"rollbacks=\d+$")


def _cfg(**kw):
    base = {
        "span_floor_mode": "tsrf",
        "span_floor_alpha": 0.5,
        "span_floor_rows": 8,
        "span_floor_ov_start": 0.65,
        "span_floor_ov_stop": 0.15,
        "span_floor_deadband": 1.0,
    }
    base.update(kw)
    return tsrf.validate_span_floor_cfg(base)


def _geometry(S=96.0, deadband_len=1.0, site_width=1.0, row_height=12.0):
    return {
        "S": float(S),
        "deadband_len": float(deadband_len),
        "site_width": float(site_width),
        "row_height": float(row_height),
    }


def _make_state(dtype=torch.float32, device="cpu", num_nets=2, num_pins=5,
                net_mask=None, netpin_start=None, flat_netpin=None,
                rows=8, row_height=12.0, site_width=1.0, deadband=1.0):
    """2-pin net 0 (pins 0,1) and 3-pin net 1 (pins 2,3,4), w_e=2, via build_state."""
    if flat_netpin is None:
        flat_netpin = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)
    if netpin_start is None:
        netpin_start = torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
    n_nets = int(netpin_start.numel()) - 1
    if net_mask is None:
        net_mask = torch.ones(n_nets, dtype=torch.uint8, device=device)
    w_e = torch.full((n_nets,), 2.0, dtype=dtype, device=device)
    cfg = _cfg(span_floor_rows=int(rows), span_floor_deadband=float(deadband))
    return tsrf.build_state(
        w_e, net_mask, flat_netpin, netpin_start, int(num_pins),
        2 * int(num_pins), cfg, float(row_height), float(site_width))


def _me(g_a, pin2net, num_nets):
    m = torch.zeros(num_nets, dtype=g_a.dtype, device=g_a.device)
    m.index_add_(0, pin2net, g_a.abs())
    return 0.5 * m


def _confirm_net0_x(state, max_idx, min_idx):
    state.span_floor_gate = 1
    state.extrema_confirmed[0, 0] = True
    state.confirmed_max_idx[0, 0] = int(max_idx)
    state.confirmed_min_idx[0, 0] = int(min_idx)


def _confirm_net1_x(state, max_idx, min_idx):
    state.span_floor_gate = 1
    state.extrema_confirmed[0, 1] = True
    state.confirmed_max_idx[0, 1] = int(max_idx)
    state.confirmed_min_idx[0, 1] = int(min_idx)


def _confirm_net0_y(state, max_idx, min_idx):
    state.span_floor_gate = 1
    state.extrema_confirmed[1, 0] = True
    state.confirmed_max_idx[1, 0] = int(max_idx)
    state.confirmed_min_idx[1, 0] = int(min_idx)


class TestTierA(unittest.TestCase):

    def test_T2_validate_span_floor_cfg(self):
        for bad_mode in ("on", "TSRF", 1):
            with self.assertRaises(ValueError):
                tsrf.validate_span_floor_cfg({"span_floor_mode": bad_mode})
        with self.assertRaises(ValueError):
            tsrf.validate_span_floor_cfg(
                {"span_floor_mode": "tsrf", "span_floor_alpha": 0})
        with self.assertRaises(ValueError):
            tsrf.validate_span_floor_cfg(
                {"span_floor_mode": "tsrf", "span_floor_alpha": 1.5})
        with self.assertRaises(ValueError):
            tsrf.validate_span_floor_cfg(
                {"span_floor_mode": "tsrf", "span_floor_rows": 0})
        with self.assertRaises(ValueError):
            tsrf.validate_span_floor_cfg({
                "span_floor_mode": "tsrf",
                "span_floor_ov_start": 0.15,
                "span_floor_ov_stop": 0.15,
            })
        with self.assertRaises(ValueError):
            tsrf.validate_span_floor_cfg({
                "span_floor_mode": "tsrf",
                "span_floor_ov_start": 0.15,
                "span_floor_ov_stop": 0.2,
            })
        with self.assertRaises(ValueError):
            tsrf.validate_span_floor_cfg(
                {"span_floor_mode": "tsrf", "span_floor_deadband": -1})
        got = tsrf.validate_span_floor_cfg({})
        self.assertEqual(got["span_floor_mode"], "off")
        self.assertEqual(got["span_floor_alpha"], 0.5)
        self.assertEqual(got["span_floor_rows"], 8)
        self.assertEqual(got["span_floor_ov_start"], 0.65)
        self.assertEqual(got["span_floor_ov_stop"], 0.15)
        self.assertEqual(got["span_floor_deadband"], 1.0)

    def test_T3_stage1_alm_block(self):
        got = tsrf.validate_span_floor_cfg(STAGE1_ALM)
        self.assertEqual(got["span_floor_mode"], "tsrf")
        self.assertEqual(got["span_floor_alpha"], 0.5)
        self.assertEqual(got["span_floor_rows"], 8)

    def test_T4_hook_cases(self):
        for dtype in (torch.float32, torch.float64):
            self._run_T4_cases(dtype)

    def test_T4_hook_rejects_gradient_metadata_mismatch(self):
        state = _make_state(dtype=torch.float64)
        pos = torch.zeros(10, dtype=torch.float64)
        g = torch.zeros(10, dtype=torch.float32)
        hook = tsrf.make_hook(state, pos, _geometry(), _cfg())
        with self.assertRaisesRegex(AssertionError, r"gradient g.*state\.w_e"):
            hook(g)

    def _run_T4_cases(self, dtype):
        cfg = _cfg()
        geom = _geometry()

        # T4.1 saturated: span 50, g=±2, M_e=2, no fire, same object
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 50.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -2.0, 2.0
        m0 = _me(g[:5], state.pin2net, 2)
        self.assertEqual(float(m0[0]), 2.0)
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)

        # T4.2 collapsing; non-fired net and the other axis keep sentinels
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 3.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -0.5, 0.5
        g[2], g[3], g[4] = 7.0, 8.0, 9.0
        g[5:] = torch.tensor([11.0, 12.0, 13.0, 14.0, 15.0], dtype=dtype)
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIsNot(out, g)
        self.assertEqual(float(out[1]), 1.0)
        self.assertEqual(float(out[0]), -1.0)
        self.assertEqual(float(out[2]), 7.0)
        self.assertEqual(float(out[3]), 8.0)
        self.assertEqual(float(out[4]), 9.0)
        self.assertTrue(torch.equal(out[5:], g[5:]))

        # T4.3 unconfirmed
        state = _make_state(dtype=dtype)
        state.span_floor_gate = 1
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 3.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -0.5, 0.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)
        self.assertFalse(bool(state.floored_this_outer.any()))

        # T4.4 crossed
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 0, 1)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 3.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -0.5, 0.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)

        # T4.5 outside window; then S=1000 with saturated g
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 200.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -0.5, 0.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)
        geom_wide = _geometry(S=1000.0)
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 3.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -2.0, 2.0
        out = tsrf.make_hook(state, pos, geom_wide, cfg)(g)
        self.assertIs(out, g)

        # T4.6 interior pin: coords 3, 1.5, 0 so pin 2 is max, pin 4 is min
        state = _make_state(dtype=dtype)
        _confirm_net1_x(state, 2, 4)
        pos = torch.zeros(10, dtype=dtype)
        pos[2], pos[3], pos[4] = 3.0, 1.5, 0.0
        g = torch.zeros(10, dtype=dtype)
        g[2], g[3], g[4] = 0.4, -0.1, -0.3
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertEqual(float(out[2]), 1.0)
        self.assertEqual(float(out[3]), 0.0)
        self.assertEqual(float(out[4]), -1.0)

        # T4.7 tie: two pins at the max; lowest index wins; no fire
        state = _make_state(dtype=dtype)
        pos_x = torch.tensor([0.0, 1.0, 0.0, 3.0, 3.0], dtype=dtype)
        max_idx, min_idx, r, tie = tsrf.segment_extrema(pos_x, state, 0)
        self.assertEqual(int(max_idx[1]), 3)
        self.assertTrue(bool(tie[1]))
        _confirm_net1_x(state, int(max_idx[1]), int(min_idx[1]))
        pos = torch.zeros(10, dtype=dtype)
        pos[:5] = pos_x
        g = torch.zeros(10, dtype=dtype)
        g[2], g[3], g[4] = -0.4, 0.2, 0.2
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)

        # T4.8 hysteresis
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        state.fired_prev_call[0, 0] = True
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 96.5
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -0.5, 0.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIsNot(out, g)
        self.assertTrue(bool(state.fired_prev_call[0, 0]))
        self.assertTrue(bool(state.floored_this_outer[0, 0]))

        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        state.fired_prev_call[0, 0] = True
        pos[1] = 97.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)
        self.assertFalse(bool(state.fired_prev_call[0, 0]))
        self.assertFalse(bool(state.floored_this_outer[0, 0]))

        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos[1] = 96.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)
        self.assertFalse(bool(state.fired_prev_call[0, 0]))

        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos[0], pos[1] = 0.0, 3.0
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertTrue(bool(state.fired_prev_call[0, 0]))
        self.assertTrue(bool(state.floored_this_outer[0, 0]))
        g2 = g.clone()
        out2 = tsrf.make_hook(state, pos, geom, cfg)(g2)
        self.assertTrue(bool(state.floored_this_outer[0, 0]))
        self.assertTrue(bool(state.fired_prev_call[0, 0]))
        self.assertIsNot(out2, g2)

        # T4.9 gate 0 or 2: same object, no work
        for gate in (0, 2):
            state = _make_state(dtype=dtype)
            _confirm_net0_x(state, 1, 0)
            state.span_floor_gate = gate
            pos = torch.zeros(10, dtype=dtype)
            pos[0], pos[1] = 0.0, 3.0
            g = torch.zeros(10, dtype=dtype)
            g[0], g[1] = -0.5, 0.5
            out = tsrf.make_hook(state, pos, geom, cfg)(g)
            self.assertIs(out, g)

        # T4.10 masked via build_state (net_mask=0), not by poking eligible_e
        state = _make_state(
            dtype=dtype,
            net_mask=torch.tensor([0, 1], dtype=torch.uint8))
        self.assertFalse(bool(state.eligible_e[0]))
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 3.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -0.5, 0.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)

        # F6(d) degree-one net is ineligible through build_state
        state = _make_state(
            dtype=dtype, num_pins=3,
            flat_netpin=torch.tensor([0, 1, 2], dtype=torch.int32),
            netpin_start=torch.tensor([0, 1, 3], dtype=torch.int32))
        self.assertFalse(bool(state.eligible_e[0]))
        self.assertTrue(bool(state.eligible_e[1]))

        # T4.11 y-axis
        state = _make_state(dtype=dtype)
        _confirm_net0_y(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[5], pos[6] = 0.0, 3.0
        g = torch.zeros(10, dtype=dtype)
        g[5], g[6] = -0.5, 0.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertEqual(float(out[6]), 1.0)
        self.assertEqual(float(out[5]), -1.0)

        # T4.12 3-pin separated
        state = _make_state(dtype=dtype)
        _confirm_net1_x(state, 4, 2)
        pos = torch.zeros(10, dtype=dtype)
        pos[2], pos[3], pos[4] = 0.0, 50.0, 100.0
        g = torch.zeros(10, dtype=dtype)
        g[2], g[3], g[4] = -2.0, 0.0, 2.0
        m1 = _me(g[:5], state.pin2net, 2)
        self.assertEqual(float(m1[1]), 2.0)
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)
        out = tsrf.make_hook(state, pos, _geometry(S=1000.0), cfg)(g)
        self.assertIs(out, g)

        # T4.13 index_add_ formulation: non-firing net pins stay untouched
        state = _make_state(dtype=dtype)
        _confirm_net1_x(state, 2, 4)
        pos = torch.zeros(10, dtype=dtype)
        pos[2], pos[3], pos[4] = 3.0, 1.5, 0.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = 7.0, -7.0
        g[2], g[3], g[4] = 0.4, -0.1, -0.3
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertEqual(float(out[0]), 7.0)
        self.assertEqual(float(out[1]), -7.0)
        self.assertEqual(float(out[2]), 1.0)
        self.assertEqual(float(out[3]), 0.0)
        self.assertEqual(float(out[4]), -1.0)

        # F6(a) exact-equality: r == S fires; r == S+deadband fires only with hysteresis
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 96.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -0.5, 0.5
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIsNot(out, g)
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        state.fired_prev_call[0, 0] = True
        pos[1] = 97.0
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIsNot(out, g)
        # F6(a) M_e == α·w_e does not fire (strict <)
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos[0], pos[1] = 0.0, 3.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -1.0, 1.0
        self.assertEqual(float(_me(g[:5], state.pin2net, 2)[0]), 1.0)
        out = tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertIs(out, g)

        # F6(b) OR-accumulation: second call fails a conjunct
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 3.0
        g = torch.zeros(10, dtype=dtype)
        g[0], g[1] = -0.5, 0.5
        tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertTrue(bool(state.floored_this_outer[0, 0]))
        pos[1] = 200.0
        tsrf.make_hook(state, pos, geom, cfg)(g)
        self.assertFalse(bool(state.fired_prev_call[0, 0]))
        self.assertTrue(bool(state.floored_this_outer[0, 0]))

    def test_T5_scheduler(self):
        cfg = _cfg()
        geom = _geometry(site_width=1.0)
        y0 = torch.zeros(5)

        def fresh():
            return _make_state()

        # (a) identical extrema at boundaries 1 and 2 → confirmed at 2
        state = fresh()
        x = torch.tensor([0.0, 10.0, 0.0, 1.0, 2.0])
        tsrf.boundary_step(state, x, y0, 0.9, cfg, geom)
        self.assertEqual(state.ov_gate, 0.9)
        self.assertFalse(bool(state.extrema_confirmed[0, 0]))
        tsrf.boundary_step(state, x, y0, 0.9, cfg, geom)
        self.assertEqual(state.ov_gate, 0.9)
        self.assertTrue(bool(state.extrema_confirmed[0, 0]))
        self.assertEqual(int(state.confirmed_max_idx[0, 0]), 1)
        self.assertEqual(int(state.confirmed_min_idx[0, 0]), 0)

        # (b) changed extrema at boundary 3, floored in outer 2 → n_flips=1
        state.floored_this_outer[0, 0] = True
        x_swap = torch.tensor([10.0, 0.0, 0.0, 1.0, 2.0])
        tsrf.boundary_step(state, x_swap, y0, 0.9, cfg, geom)
        self.assertFalse(bool(state.extrema_confirmed[0, 0]))
        self.assertEqual(int(state.confirmed_max_idx[0, 0]), -1)
        self.assertEqual(int(state.confirmed_min_idx[0, 0]), -1)
        self.assertEqual(state.n_flips, 1)

        # (b') same change on confirmed-but-not-floored → n_flips=0
        state = fresh()
        tsrf.boundary_step(state, x, y0, 0.9, cfg, geom)
        tsrf.boundary_step(state, x, y0, 0.9, cfg, geom)
        self.assertTrue(bool(state.extrema_confirmed[0, 0]))
        tsrf.boundary_step(state, x_swap, y0, 0.9, cfg, geom)
        self.assertEqual(state.n_flips, 0)
        self.assertFalse(bool(state.extrema_confirmed[0, 0]))

        # (c) r < site_width at current → never confirmed
        state = fresh()
        x_small = torch.tensor([0.0, 0.5, 0.0, 1.0, 2.0])
        tsrf.boundary_step(state, x_small, y0, 0.9, cfg, geom)
        tsrf.boundary_step(state, x_small, y0, 0.9, cfg, geom)
        self.assertFalse(bool(state.extrema_confirmed[0, 0]))

        # (c') r >= site_width now but < site_width at the previous boundary
        state = fresh()
        tsrf.boundary_step(state, x_small, y0, 0.9, cfg, geom)
        tsrf.boundary_step(state, x, y0, 0.9, cfg, geom)
        self.assertFalse(bool(state.extrema_confirmed[0, 0]))

        # (d) gate 0.9 → 0, 0.6 → 1, 0.1 → 2, then 0.5 stays 2
        state = fresh()
        tsrf.boundary_step(state, x, y0, 0.9, cfg, geom)
        self.assertEqual(state.ov_gate, 0.9)
        self.assertEqual(state.span_floor_gate, 0)
        tsrf.boundary_step(state, x, y0, 0.6, cfg, geom)
        self.assertEqual(state.ov_gate, 0.6)
        self.assertEqual(state.span_floor_gate, 1)
        tsrf.boundary_step(state, x, y0, 0.1, cfg, geom)
        self.assertEqual(state.ov_gate, 0.1)
        self.assertEqual(state.span_floor_gate, 2)
        tsrf.boundary_step(state, x, y0, 0.5, cfg, geom)
        self.assertEqual(state.ov_gate, 0.5)
        self.assertEqual(state.span_floor_gate, 2)
        # F6(a) ov == ov_start / ov == ov_stop
        state = fresh()
        tsrf.boundary_step(state, x, y0, 0.65, cfg, geom)
        self.assertEqual(state.ov_gate, 0.65)
        self.assertEqual(state.span_floor_gate, 1)
        tsrf.boundary_step(state, x, y0, 0.15, cfg, geom)
        self.assertEqual(state.ov_gate, 0.15)
        self.assertEqual(state.span_floor_gate, 2)
        # F6(a) r == site_width confirms at the second agreeing boundary
        state = fresh()
        x_eq = torch.tensor([0.0, 1.0, 0.0, 1.0, 2.0])
        tsrf.boundary_step(state, x_eq, y0, 0.9, cfg, geom)
        tsrf.boundary_step(state, x_eq, y0, 0.9, cfg, geom)
        self.assertTrue(bool(state.extrema_confirmed[0, 0]))

        # (e) ov=0.1 at the first boundary → gate 2 directly
        state = fresh()
        tsrf.boundary_step(state, x, y0, 0.1, cfg, geom)
        self.assertEqual(state.span_floor_gate, 2)

        # (f) net_mask=0 is never confirmed (via build_state)
        state = _make_state(net_mask=torch.tensor([0, 1], dtype=torch.uint8))
        self.assertFalse(bool(state.eligible_e[0]))
        tsrf.boundary_step(state, x, y0, 0.6, cfg, geom)
        self.assertEqual(state.ov_gate, 0.6)
        tsrf.boundary_step(state, x, y0, 0.6, cfg, geom)
        self.assertFalse(bool(state.extrema_confirmed[0, 0]))

        # (g) floored_this_outer reset; floored_prev_outer holds previous
        state = fresh()
        state.floored_this_outer[0, 0] = True
        state.floored_this_outer[1, 1] = True
        prev = state.floored_this_outer.clone()
        tsrf.boundary_step(state, x, y0, None, cfg, geom)
        self.assertFalse(bool(state.floored_this_outer.any()))
        self.assertTrue(torch.equal(state.floored_prev_outer, prev))
        self.assertEqual(state.n_floored_prev, 2)

    def test_T8_format_log(self):
        state = _make_state()
        state.span_floor_gate = 1
        state.n_confirmed = 3
        state.floored_this_outer[0, 0] = True
        state.n_flips = 1
        state.n_floored_prev = 4
        state.n_rollbacks = 2
        state.ov_gate = 0.5
        line = tsrf.format_log(state, 7, 0.42, "%g")
        self.assertRegex(line, LOG_RE)
        self.assertIn("ov_gate=0.5", line)
        self.assertIn("gate=active", line)
        self.assertIn("confirmed=3", line)
        self.assertIn("floored=1", line)
        self.assertIn("flips=1", line)
        self.assertIn("flip_pct=25.00%", line)
        self.assertIn("rollbacks=2", line)
        line_off = tsrf.format_log(_make_state(), 0, 1e-3, "%g")
        self.assertRegex(line_off, LOG_RE)
        self.assertIn("gate=off", line_off)
        self.assertIn("ov_gate=", line_off)

    def test_tier_a_runs_without_numpy(self):
        code = (
            "import sys; sys.modules['numpy'] = None; "
            "import importlib.util, os, unittest; "
            "p = %r; "
            "spec = importlib.util.spec_from_file_location('tu', p); "
            "tu = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(tu); "
            "assert tu.HAVE_DREAMPLACE is False; "
            "loader = unittest.defaultTestLoader; "
            "suite = unittest.TestSuite(); "
            "suite.addTest(tu.TestTierA('test_T2_validate_span_floor_cfg')); "
            "suite.addTest(tu.TestTierA('test_T8_format_log')); "
            "r = unittest.TextTestRunner(verbosity=0).run(suite); "
            "assert r.wasSuccessful() and r.testsRun == 2"
        ) % os.path.abspath(__file__)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout)


if HAVE_DREAMPLACE:
    class _NS(object):
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _PinPos(nn.Module):
        def __init__(self, num_nodes, pin_nodes):
            super(_PinPos, self).__init__()
            self.num_nodes = int(num_nodes)
            self.register_buffer(
                "pin_nodes", torch.as_tensor(pin_nodes, dtype=torch.long))

        def forward(self, pos):
            n = self.num_nodes
            idx = self.pin_nodes
            return torch.cat([pos[idx], pos[n + idx]], dim=0)

    class _Pws(object):
        def __init__(self, num_nodes):
            self.num_nodes = int(num_nodes)

        def __call__(self, weights):
            return torch.ones(self.num_nodes, dtype=weights.dtype,
                              device=weights.device)

    class _Data(object):
        def __init__(self, pos, node_size_x, node_size_y, net_weights, net_mask,
                     flat_netpin, netpin_start, target_density, sorted_node_map,
                     node2fence_region_map):
            self.pos = [pos]
            self.device = pos.device
            self.node_size_x = node_size_x
            self.node_size_y = node_size_y
            self.node_areas = node_size_x * node_size_y
            self.net_weights = net_weights
            self.net_mask_ignore_large_degrees = net_mask
            self.flat_net2pin_map = flat_netpin
            self.flat_net2pin_start_map = netpin_start
            self.target_density = target_density
            self.sorted_node_map = sorted_node_map
            self.movable_macro_mask = None
            self.node2fence_region_map = node2fence_region_map

        def bin_center_x_padded(self, placedb, padding, num_bins_x):
            bin_size_x = (placedb.xh - placedb.xl) / num_bins_x
            xl = placedb.xl - padding * bin_size_x
            n = int(num_bins_x) + 2 * int(padding)
            centers = xl + (np.arange(n, dtype=np.float64) + 0.5) * bin_size_x
            return torch.tensor(centers, dtype=self.pos[0].dtype, device=self.device)

        def bin_center_y_padded(self, placedb, padding, num_bins_y):
            bin_size_y = (placedb.yh - placedb.yl) / num_bins_y
            yl = placedb.yl - padding * bin_size_y
            n = int(num_bins_y) + 2 * int(padding)
            centers = yl + (np.arange(n, dtype=np.float64) + 0.5) * bin_size_y
            return torch.tensor(centers, dtype=self.pos[0].dtype, device=self.device)

    class _PlaceDB(object):
        dtype = np.float32

        def __init__(self, num_movable=2, num_filler=2, num_bins=8):
            self.xl = 0.0
            self.yl = 0.0
            self.xh = 80.0
            self.yh = 80.0
            self.num_bins_x = int(num_bins)
            self.num_bins_y = int(num_bins)
            self.num_movable_nodes = int(num_movable)
            self.num_terminals = 0
            self.num_filler_nodes = int(num_filler)
            self.num_nodes = (self.num_movable_nodes + self.num_terminals
                              + self.num_filler_nodes)
            self.regions = []
            self.node_size_x = np.full(self.num_nodes, 8.0, dtype=np.float32)
            self.node_size_y = np.full(self.num_nodes, 8.0, dtype=np.float32)
            self.row_height = 12.0
            self.site_width = 1.0

        def num_bins(self, l, h, bin_size):
            return int(np.ceil((h - l) / bin_size))

        def bin_centers(self, l, h, bin_size):
            n = self.num_bins(l, h, bin_size)
            centers = np.zeros(n, dtype=self.dtype)
            for i in range(n):
                lo = l + i * bin_size
                hi = min(lo + bin_size, h)
                centers[i] = 0.5 * (lo + hi)
            return centers

    def _params(density_model="phr", **alm_extra):
        alm = {
            "density_mode": "A",
            "density_model": density_model,
            "freeze_terminals": 0,
        }
        alm.update(alm_extra)
        return _NS(
            alm=alm,
            deterministic_flag=1,
            target_density=1.0,
            enable_fillers=1,
            density_weight=8e-5,
            RePlAce_skip_energy_flag=0,
            RePlAce_ref_hpwl=350000,
            RePlAce_LOWER_PCOF=0.95,
            RePlAce_UPPER_PCOF=1.05,
            ignore_net_degree=100,
            gamma=4.0,
        )

    def _build_toy(density_model="phr", nets=None, xs=None, ys=None, **alm_extra):
        placedb = _PlaceDB()
        n = placedb.num_nodes
        dtype = torch.float32
        if xs is None:
            xs = torch.tensor([12.0, 52.0, 28.0, 64.0], dtype=dtype)
        else:
            xs = torch.as_tensor(xs, dtype=dtype)
        if ys is None:
            ys = torch.tensor([16.0, 48.0, 36.0, 60.0], dtype=dtype)
        else:
            ys = torch.as_tensor(ys, dtype=dtype)
        pos = torch.cat([xs[:n], ys[:n]]).contiguous().requires_grad_(True)
        node_size_x = torch.tensor(placedb.node_size_x, dtype=dtype)
        node_size_y = torch.tensor(placedb.node_size_y, dtype=dtype)
        if nets is None:
            pin_nodes = [0, 1]
            degrees = [2]
        else:
            pin_nodes = []
            degrees = []
            for net in nets:
                pin_nodes.extend(list(net))
                degrees.append(len(net))
        n_nets = len(degrees)
        net_weights = torch.ones(n_nets, dtype=dtype)
        net_mask = torch.ones(n_nets, dtype=torch.uint8)
        flat_netpin = torch.arange(len(pin_nodes), dtype=torch.int32)
        starts = [0]
        for deg in degrees:
            starts.append(starts[-1] + deg)
        netpin_start = torch.tensor(starts, dtype=torch.int32)
        target_density = torch.tensor([1.0], dtype=dtype)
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
        return pom.PlaceObjALM(params, placedb, data, ops), placedb, pin_nodes


class TestTierB(unittest.TestCase):

    @unittest.skipUnless(HAVE_DREAMPLACE, "needs built dreamplace")
    def test_T1_default_noop(self):
        hooks = []
        orig = torch.Tensor.register_hook

        def spy(self, fn):
            hooks.append(fn)
            return orig(self, fn)

        torch.Tensor.register_hook = spy
        try:
            m_abs, _, _ = _build_toy()
            m_off, _, _ = _build_toy(span_floor_mode="off")
            self.assertIsNone(m_abs.tsrf)
            self.assertIsNone(m_off.tsrf)
            pos_a = m_abs.data_collections.pos[0]
            pos_b = m_off.data_collections.pos[0]
            obj_a, g_a = m_abs.obj_and_grad_fn(pos_a)
            obj_b, g_b = m_off.obj_and_grad_fn(pos_b)
            self.assertTrue(torch.equal(obj_a.detach(), obj_b.detach()))
            self.assertTrue(torch.equal(g_a, g_b))
            self.assertEqual(len(hooks), 0)
        finally:
            torch.Tensor.register_hook = orig

    @unittest.skipUnless(HAVE_DREAMPLACE, "needs built dreamplace")
    def test_T1b_clone_and_shapes(self):
        model, _, _ = _build_toy(span_floor_mode="tsrf")
        self.assertIsNotNone(model.tsrf)
        self.assertTrue(torch.equal(model.tsrf.w_e, model.net_weights))
        self.assertNotEqual(model.tsrf.w_e.data_ptr(), model.net_weights.data_ptr())
        n_nets = int(model.net_weights.numel())
        st = model.tsrf
        self.assertEqual(st.span_floor_gate, 0)
        self.assertEqual(tuple(st.extrema_confirmed.shape), (2, n_nets))
        self.assertEqual(st.extrema_confirmed.dtype, torch.bool)
        self.assertFalse(bool(st.extrema_confirmed.any()))
        for name in ("confirmed_max_idx", "confirmed_min_idx",
                     "boundary_max_idx", "boundary_min_idx"):
            t = getattr(st, name)
            self.assertEqual(tuple(t.shape), (2, n_nets))
            self.assertEqual(t.dtype, torch.int64)
            self.assertTrue(torch.equal(t, torch.full_like(t, -1)))
        self.assertEqual(tuple(st.boundary_r.shape), (2, n_nets))
        self.assertEqual(st.boundary_r.dtype, model.net_weights.dtype)
        for name in ("fired_prev_call", "floored_this_outer", "floored_prev_outer"):
            t = getattr(st, name)
            self.assertEqual(tuple(t.shape), (2, n_nets))
            self.assertEqual(t.dtype, torch.bool)
            self.assertFalse(bool(t.any()))
        self.assertEqual(st.n_floored_prev, 0)
        self.assertEqual(st.n_confirmed, 0)
        self.assertEqual(st.n_flips, 0)
        self.assertEqual(st.n_rollbacks, 0)

    @unittest.skipUnless(HAVE_DREAMPLACE, "needs built dreamplace")
    def test_T4r_real_ops(self):
        dtype = torch.float32
        # Moreau 2-pin: s=50 >= 2t (rho=1, w=2, t=2, 2t=4) → |g|=w_e, max pin +
        flat = torch.tensor([0, 1], dtype=torch.int32)
        start = torch.tensor([0, 2], dtype=torch.int32)
        w = torch.tensor([2.0], dtype=dtype)
        mask = torch.ones(1, dtype=torch.uint8)
        rho = torch.tensor([1.0], dtype=dtype)
        op = mrw.MoreauRangeWirelength(
            flat_netpin=flat, netpin_start=start, net_weights=w, net_mask=mask,
            deterministic_flag=1, side_k=1)
        pin = torch.tensor([0.0, 50.0, 0.0, 0.0], dtype=dtype, requires_grad=True)
        lam = torch.zeros_like(pin)
        wl, _d = op(pin, lam, rho)
        wl.backward()
        g = pin.grad
        self.assertGreater(float(g[1]), 0.0)
        self.assertAlmostEqual(float(g[1].abs()), 2.0, delta=1e-6)
        self.assertAlmostEqual(float(g[0].abs()), 2.0, delta=1e-6)
        # hook T4.1: saturated, no fire
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 50.0
        hg = torch.zeros(10, dtype=dtype)
        hg[0], hg[1] = g[0].detach(), g[1].detach()
        out = tsrf.make_hook(state, pos, _geometry(), _cfg())(hg)
        self.assertIs(out, hg)

        # Moreau s = t/2 → 0.25 w_e. t=6, s=3, rho=w/t=2/6
        rho2 = torch.tensor([2.0 / 6.0], dtype=dtype)
        pin2 = torch.tensor([0.0, 3.0, 0.0, 0.0], dtype=dtype, requires_grad=True)
        wl2, _d2 = op(pin2, torch.zeros_like(pin2), rho2)
        if pin2.grad is not None:
            pin2.grad.zero_()
        wl2.backward()
        g2 = pin2.grad
        self.assertAlmostEqual(float(g2[1].abs()), 0.5, delta=1e-5)
        # hook T4.2
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        pos = torch.zeros(10, dtype=dtype)
        pos[0], pos[1] = 0.0, 3.0
        hg = torch.zeros(10, dtype=dtype)
        hg[0], hg[1] = g2[0].detach(), g2[1].detach()
        out = tsrf.make_hook(state, pos, _geometry(), _cfg())(hg)
        self.assertEqual(float(out[1]), 1.0)
        self.assertEqual(float(out[0]), -1.0)

        # T4.12 + LSE μ=1 on 3-pin → M_e = w_e within 2%
        flat3 = torch.tensor([0, 1, 2], dtype=torch.int32)
        start3 = torch.tensor([0, 3], dtype=torch.int32)
        w3 = torch.tensor([2.0], dtype=dtype)
        mask3 = torch.ones(1, dtype=torch.uint8)
        rho3 = torch.tensor([1.0], dtype=dtype)
        op3 = mrw.MoreauRangeWirelength(
            flat_netpin=flat3, netpin_start=start3, net_weights=w3,
            net_mask=mask3, deterministic_flag=1, side_k=1)
        pin3 = torch.tensor(
            [0.0, 50.0, 100.0, 0.0, 0.0, 0.0], dtype=dtype, requires_grad=True)
        wl3, _d3 = op3(pin3, torch.zeros_like(pin3), rho3)
        wl3.backward()
        g3 = pin3.grad
        m_moreau = 0.5 * g3[:3].abs().sum()
        self.assertAlmostEqual(float(m_moreau), 2.0, delta=1e-5)
        state = _make_state(dtype=dtype)
        _confirm_net1_x(state, 4, 2)
        pos = torch.zeros(10, dtype=dtype)
        pos[2], pos[3], pos[4] = 0.0, 50.0, 100.0
        hg = torch.zeros(10, dtype=dtype)
        hg[2], hg[3], hg[4] = g3[0].detach(), g3[1].detach(), g3[2].detach()
        out = tsrf.make_hook(state, pos, _geometry(), _cfg())(hg)
        self.assertIs(out, hg)

        pin2net_map = torch.zeros(3, dtype=torch.int32)
        pin_mask = torch.zeros(3, dtype=torch.bool)
        gamma = torch.tensor(0.25, dtype=dtype)
        lop = lse.LogSumExpWirelength(
            flat_netpin=flat3, netpin_start=start3, pin2net_map=pin2net_map,
            net_weights=w3, net_mask=mask3, pin_mask=pin_mask, gamma=gamma,
            algorithm="merged")
        lpin = torch.tensor(
            [0.0, 50.0, 100.0, 0.0, 0.0, 0.0], dtype=dtype, requires_grad=True)
        lwl = lop(lpin)
        if lwl.numel() == 1:
            lwl = lwl.reshape(())
        lwl.backward()
        lg = lpin.grad
        m_lse = 0.5 * lg[:3].abs().sum()
        self.assertLess(abs(float(m_lse) - 2.0) / 2.0, 0.02)
        # F6(e) T4.12: real LSE grad through the hook, unchanged, no floor
        state = _make_state(dtype=dtype)
        _confirm_net1_x(state, 4, 2)
        pos = torch.zeros(10, dtype=dtype)
        pos[2], pos[3], pos[4] = 0.0, 50.0, 100.0
        hg = torch.zeros(10, dtype=dtype)
        hg[2], hg[3], hg[4] = lg[0].detach(), lg[1].detach(), lg[2].detach()
        out = tsrf.make_hook(state, pos, _geometry(), _cfg())(hg)
        self.assertIs(out, hg)
        self.assertFalse(bool(state.floored_this_outer.any()))

        # F6(e): with both spans inside S, only the M_e conjunct differs.
        state = _make_state(dtype=dtype)
        _confirm_net0_x(state, 1, 0)
        _confirm_net1_x(state, 4, 2)
        pos[0], pos[1] = 0.0, 3.0
        out = tsrf.make_hook(state, pos, _geometry(S=1000.0), _cfg())(hg)
        self.assertIsNot(out, hg)
        self.assertLess(float(state.ax[0].m_e[0]), 1.0)
        self.assertGreaterEqual(float(state.ax[0].m_e[1]), 1.0)
        self.assertTrue(bool(state.floored_this_outer[0, 0]))
        self.assertFalse(bool(state.floored_this_outer[0, 1]))

    @unittest.skipUnless(HAVE_DREAMPLACE, "needs built dreamplace")
    def test_T6_density_parity(self):
        xs = torch.tensor([10.0, 12.0, 28.0, 64.0])
        ys = torch.tensor([16.0, 16.0, 36.0, 60.0])
        m_off, pdb, pin_nodes = _build_toy(
            density_model="eplace", xs=xs, ys=ys)
        m_on, _, _ = _build_toy(
            density_model="eplace", xs=xs, ys=ys,
            span_floor_mode="tsrf", span_floor_alpha=1.0)
        m_on.rho_net = m_on.rho_net.detach().clone().fill_(1e-6)
        m_off.rho_net = m_off.rho_net.detach().clone().fill_(1e-6)

        def _den(model):
            pos = model.data_collections.pos[0].detach().clone().requires_grad_(True)
            energy = model.eplace_op(pos)
            if energy.numel() == 1:
                energy = energy.reshape(())
            (model.density_weight.reshape(()) * energy).backward()
            return pos.grad

        self.assertTrue(torch.equal(_den(m_off), _den(m_on)))

        pp = m_on.pin_pos_op(m_on.data_collections.pos[0]).detach()
        n_pins = m_on.tsrf.num_pins
        tsrf.boundary_step(
            m_on.tsrf, pp[:n_pins], pp[n_pins:], 0.5,
            m_on.span_floor_cfg, m_on.tsrf.geometry)
        tsrf.boundary_step(
            m_on.tsrf, pp[:n_pins], pp[n_pins:], 0.5,
            m_on.span_floor_cfg, m_on.tsrf.geometry)
        m_on.tsrf.span_floor_gate = 1

        pos_off = m_off.data_collections.pos[0]
        pos_on = m_on.data_collections.pos[0]
        _obj_off, g_off = m_off.obj_and_grad_fn(pos_off)
        _obj_on, g_on = m_on.obj_and_grad_fn(pos_on)
        diff = g_off != g_on
        n = int(pdb.num_nodes)
        allowed = torch.zeros_like(g_off, dtype=torch.bool)
        for node in pin_nodes:
            allowed[int(node)] = True
            allowed[n + int(node)] = True
        leaked = diff & (~allowed)
        self.assertFalse(
            bool(leaked.any()),
            "density/unrelated nodes changed: %s" % leaked.nonzero().tolist())
        self.assertTrue(bool(diff.any()))
        self.assertTrue(bool(m_on.tsrf.floored_this_outer.any()))
        expected = torch.zeros_like(diff)
        n_nets = int(m_on.net_weights.numel())
        for axis in (0, 1):
            for e in range(n_nets):
                if not bool(m_on.tsrf.floored_this_outer[axis, e]):
                    continue
                for p in (int(m_on.tsrf.confirmed_max_idx[axis, e]),
                          int(m_on.tsrf.confirmed_min_idx[axis, e])):
                    node = int(pin_nodes[p])
                    if axis == 0:
                        expected[node] = True
                    else:
                        expected[n + node] = True
        self.assertTrue(torch.equal(diff, expected))

    @unittest.skipUnless(HAVE_DREAMPLACE, "needs built dreamplace")
    @unittest.skip(
        "no tiny placer benchmark in this checkout "
        "(test/simple.json points at a missing benchmarks/simple/simple.aux); "
        "do not run Placer.py")
    def test_T7_cpu_smoke(self):
        self.fail("unreachable")


if __name__ == "__main__":
    unittest.main()
