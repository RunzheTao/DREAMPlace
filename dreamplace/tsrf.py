##
# @file   tsrf.py
# @brief  Transient span-windowed range-force floor (TSRF) on pin_pos WL grads.
#

from __future__ import annotations

import math

import torch


_LEGAL_MODES = ("off", "tsrf")

_DEFAULTS = {
    "span_floor_mode": "off",
    "span_floor_alpha": 0.5,
    "span_floor_rows": 8,
    "span_floor_ov_start": 0.65,
    "span_floor_ov_stop": 0.15,
    "span_floor_deadband": 1.0,
}

_GATE_NAME = {0: "off", 1: "active", 2: "done"}


def _finite_float(cfg, key, default):
    raw = cfg[key] if key in cfg else default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("alm.%s must be a finite float, got %r" % (key, raw))
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("alm.%s must be a finite float, got %r" % (key, raw))
    return value


def _strict_int(cfg, key, default):
    raw = cfg[key] if key in cfg else default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError("alm.%s must be an int (not bool), got %r" % (key, raw))
    return int(raw)


def validate_span_floor_cfg(cfg):
    """Resolve and validate the six span_floor_* keys. Returns a new dict."""
    if cfg is None:
        cfg = {}
    raw_mode = cfg.get("span_floor_mode", _DEFAULTS["span_floor_mode"])
    mode = str(raw_mode)
    if mode not in _LEGAL_MODES:
        raise ValueError(
            "alm.span_floor_mode must be 'off' or 'tsrf', got %r"
            % (raw_mode,))

    alpha = _finite_float(cfg, "span_floor_alpha", _DEFAULTS["span_floor_alpha"])
    rows = _strict_int(cfg, "span_floor_rows", _DEFAULTS["span_floor_rows"])
    ov_start = _finite_float(
        cfg, "span_floor_ov_start", _DEFAULTS["span_floor_ov_start"])
    ov_stop = _finite_float(
        cfg, "span_floor_ov_stop", _DEFAULTS["span_floor_ov_stop"])
    deadband = _finite_float(
        cfg, "span_floor_deadband", _DEFAULTS["span_floor_deadband"])

    # R15: range-check any present key regardless of mode.
    if mode == "tsrf" or "span_floor_alpha" in cfg:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(
                "alm.span_floor_alpha must satisfy 0 < alpha <= 1, got %r"
                % (cfg.get("span_floor_alpha", alpha),))
    if mode == "tsrf" or "span_floor_rows" in cfg:
        if rows < 1:
            raise ValueError(
                "alm.span_floor_rows must be an int >= 1, got %r"
                % (cfg.get("span_floor_rows", rows),))
    if mode == "tsrf" or "span_floor_ov_start" in cfg:
        if not (0.0 < ov_start <= 1.0):
            raise ValueError(
                "alm.span_floor_ov_start must satisfy 0 < start <= 1, got %r"
                % (cfg.get("span_floor_ov_start", ov_start),))
    if mode == "tsrf" or "span_floor_deadband" in cfg:
        if deadband < 0.0:
            raise ValueError(
                "alm.span_floor_deadband must be >= 0, got %r"
                % (cfg.get("span_floor_deadband", deadband),))
    if mode == "tsrf" or "span_floor_ov_stop" in cfg or "span_floor_ov_start" in cfg:
        if not (0.0 <= ov_stop < ov_start):
            raise ValueError(
                "alm.span_floor_ov_stop must satisfy 0 <= stop < start, "
                "got stop=%r start=%r"
                % (cfg.get("span_floor_ov_stop", ov_stop),
                   cfg.get("span_floor_ov_start", ov_start)))

    return {
        "span_floor_mode": mode,
        "span_floor_alpha": alpha,
        "span_floor_rows": rows,
        "span_floor_ov_start": ov_start,
        "span_floor_ov_stop": ov_stop,
        "span_floor_deadband": deadband,
    }


class _AxisScratch(object):
    """Per-axis cached buffers. Allocated once in build_state (F2)."""


def _make_axis_scratch(num_nets, num_pins, device, dtype):
    a = _AxisScratch()
    a.vmax = torch.full((num_nets,), float("-inf"), dtype=dtype, device=device)
    a.vmin = torch.full((num_nets,), float("inf"), dtype=dtype, device=device)
    a.max_idx = torch.full((num_nets,), num_pins, dtype=torch.int64, device=device)
    a.min_idx = torch.full((num_nets,), num_pins, dtype=torch.int64, device=device)
    a.r = torch.zeros(num_nets, dtype=dtype, device=device)
    a.tie = torch.zeros(num_nets, dtype=torch.bool, device=device)
    a.n_at_max = torch.zeros(num_nets, dtype=torch.int64, device=device)
    a.n_at_min = torch.zeros(num_nets, dtype=torch.int64, device=device)
    a.vmax_at_pin = torch.empty(num_pins, dtype=dtype, device=device)
    a.vmin_at_pin = torch.empty(num_pins, dtype=dtype, device=device)
    a.at_max = torch.empty(num_pins, dtype=torch.bool, device=device)
    a.at_min = torch.empty(num_pins, dtype=torch.bool, device=device)
    a.not_at = torch.empty(num_pins, dtype=torch.bool, device=device)
    a.idx_for_max = torch.empty(num_pins, dtype=torch.int64, device=device)
    a.idx_for_min = torch.empty(num_pins, dtype=torch.int64, device=device)
    a.w_max = torch.zeros(num_pins, dtype=torch.int64, device=device)
    a.w_min = torch.zeros(num_pins, dtype=torch.int64, device=device)
    a.m_e = torch.zeros(num_nets, dtype=dtype, device=device)
    a.abs_g = torch.empty(num_pins, dtype=dtype, device=device)
    a.lim = torch.empty(num_nets, dtype=dtype, device=device)
    a.within = torch.empty(num_nets, dtype=torch.bool, device=device)
    a.live_matches = torch.empty(num_nets, dtype=torch.bool, device=device)
    a.fire = torch.empty(num_nets, dtype=torch.bool, device=device)
    a.lt = torch.empty(num_nets, dtype=torch.bool, device=device)
    a.gt = torch.empty(num_nets, dtype=torch.bool, device=device)
    a.eq_max = torch.empty(num_nets, dtype=torch.bool, device=device)
    a.eq_min = torch.empty(num_nets, dtype=torch.bool, device=device)
    a.not_tie = torch.empty(num_nets, dtype=torch.bool, device=device)
    a.thresh = torch.empty(num_nets, dtype=dtype, device=device)
    a.pin_fired = torch.empty(num_pins, dtype=torch.bool, device=device)
    a.val = torch.empty(num_nets, dtype=dtype, device=device)
    a.val_neg = torch.empty(num_nets, dtype=dtype, device=device)
    a.safe_max = torch.empty(num_nets, dtype=torch.int64, device=device)
    a.safe_min = torch.empty(num_nets, dtype=torch.int64, device=device)
    return a


class TSRFState(object):
    """Plain tensor container. Names span_floor_gate and extrema_confirmed are fixed (R6)."""

    def __init__(self, num_nets, num_pins, pin2net, netpin_start, eligible_e,
                 w_e, geometry, device, dtype):
        self.num_nets = int(num_nets)
        self.num_pins = int(num_pins)
        self.pin2net = pin2net
        self.netpin_start = netpin_start
        self.eligible_e = eligible_e
        self.w_e = w_e
        self.geometry = geometry
        self.span_floor_gate = 0
        self.ov_gate = None
        self.extrema_confirmed = torch.zeros(
            2, num_nets, dtype=torch.bool, device=device)
        self.confirmed_max_idx = torch.full(
            (2, num_nets), -1, dtype=torch.long, device=device)
        self.confirmed_min_idx = torch.full(
            (2, num_nets), -1, dtype=torch.long, device=device)
        self.boundary_max_idx = torch.full(
            (2, num_nets), -1, dtype=torch.long, device=device)
        self.boundary_min_idx = torch.full(
            (2, num_nets), -1, dtype=torch.long, device=device)
        self.boundary_r = torch.zeros(
            2, num_nets, dtype=dtype, device=device)
        self.fired_prev_call = torch.zeros(
            2, num_nets, dtype=torch.bool, device=device)
        self.floored_this_outer = torch.zeros(
            2, num_nets, dtype=torch.bool, device=device)
        self.floored_prev_outer = torch.zeros(
            2, num_nets, dtype=torch.bool, device=device)
        self.n_floored_prev = 0
        self.n_confirmed = 0
        self.n_flips = 0
        self.n_rollbacks = 0
        self.pin_idx = torch.arange(int(num_pins), device=device, dtype=torch.int64)
        self.ax = [
            _make_axis_scratch(int(num_nets), int(num_pins), device, dtype),
            _make_axis_scratch(int(num_nets), int(num_pins), device, dtype),
        ]


def build_state(net_weights, net_mask, flat_netpin, netpin_start, num_pins,
                pin_pos_numel, cfg, row_height, site_width):
    """Build TSRFState + geometry. Asserts pin_pos.numel() == 2 * num_pins (R2)."""
    if int(pin_pos_numel) != 2 * int(num_pins):
        raise AssertionError(
            "pin_pos.numel() == 2 * num_pins required (R2), got %d vs 2*%d"
            % (int(pin_pos_numel), int(num_pins)))
    device = net_weights.device
    dtype = net_weights.dtype
    num_nets = int(net_weights.numel())
    counts = (netpin_start[1:] - netpin_start[:-1]).to(
        device=device, dtype=torch.int64)
    eligible_e = (counts >= 2) & (net_mask.to(device=device) != 0)
    pin2net = torch.zeros(int(num_pins), dtype=torch.int64, device=device)
    if flat_netpin.numel() > 0:
        net_of_slot = torch.repeat_interleave(
            torch.arange(num_nets, device=device, dtype=torch.int64), counts)
        pin2net[flat_netpin.to(device=device, dtype=torch.int64)] = net_of_slot
    w_e = net_weights.clone()
    geometry = {
        "S": float(cfg["span_floor_rows"]) * float(row_height),
        "deadband_len": float(cfg["span_floor_deadband"]) * float(site_width),
        "site_width": float(site_width),
        "row_height": float(row_height),
    }
    return TSRFState(
        num_nets=num_nets,
        num_pins=int(num_pins),
        pin2net=pin2net,
        netpin_start=netpin_start.to(device=device),
        eligible_e=eligible_e,
        w_e=w_e,
        geometry=geometry,
        device=device,
        dtype=dtype,
    )


def segment_extrema(x, state, axis):
    """Per-net argmax/argmin (lowest pin index on ties), range, and tie flags.

    Reuses per-axis scratch on ``state`` (F2). No host sync (F1).
    """
    # Returned tensors are live scratch and must not be retained across calls.
    a = state.ax[axis]
    pin2net = state.pin2net
    n_pins = state.num_pins
    a.vmax.fill_(float("-inf"))
    a.vmin.fill_(float("inf"))
    a.vmax.scatter_reduce_(0, pin2net, x, reduce="amax", include_self=True)
    a.vmin.scatter_reduce_(0, pin2net, x, reduce="amin", include_self=True)
    torch.index_select(a.vmax, 0, pin2net, out=a.vmax_at_pin)
    torch.index_select(a.vmin, 0, pin2net, out=a.vmin_at_pin)
    torch.eq(x, a.vmax_at_pin, out=a.at_max)
    torch.eq(x, a.vmin_at_pin, out=a.at_min)
    a.idx_for_max.copy_(state.pin_idx)
    torch.logical_not(a.at_max, out=a.not_at)
    a.idx_for_max.masked_fill_(a.not_at, n_pins)
    a.idx_for_min.copy_(state.pin_idx)
    torch.logical_not(a.at_min, out=a.not_at)
    a.idx_for_min.masked_fill_(a.not_at, n_pins)
    a.max_idx.fill_(n_pins)
    a.min_idx.fill_(n_pins)
    a.max_idx.scatter_reduce_(
        0, pin2net, a.idx_for_max, reduce="amin", include_self=True)
    a.min_idx.scatter_reduce_(
        0, pin2net, a.idx_for_min, reduce="amin", include_self=True)
    a.w_max.zero_()
    a.w_max.masked_fill_(a.at_max, 1)
    a.w_min.zero_()
    a.w_min.masked_fill_(a.at_min, 1)
    a.n_at_max.zero_()
    a.n_at_min.zero_()
    a.n_at_max.index_add_(0, pin2net, a.w_max)
    a.n_at_min.index_add_(0, pin2net, a.w_min)
    torch.gt(a.n_at_max, 1, out=a.eq_max)
    torch.gt(a.n_at_min, 1, out=a.eq_min)
    torch.logical_or(a.eq_max, a.eq_min, out=a.tie)
    a.r.copy_(a.vmax)
    a.r.sub_(a.vmin)
    return a.max_idx, a.min_idx, a.r, a.tie


def boundary_step(state, pin_pos_x, pin_pos_y, ov, cfg, geometry):
    """One outer-boundary update: snapshot, close, flips, confirm, gate."""
    max_x, min_x, r_x, _tie_x = segment_extrema(pin_pos_x, state, 0)
    max_y, min_y, r_y, _tie_y = segment_extrema(pin_pos_y, state, 1)
    max_idx = torch.stack((max_x, max_y), dim=0)
    min_idx = torch.stack((min_x, min_y), dim=0)
    r = torch.stack((r_x, r_y), dim=0)

    state.floored_prev_outer = state.floored_this_outer.clone()
    state.n_floored_prev = int(state.floored_prev_outer.sum().item())
    state.floored_this_outer.zero_()
    state.fired_prev_call.zero_()

    identity_changed = (
        (max_idx != state.confirmed_max_idx) |
        (min_idx != state.confirmed_min_idx))
    state.n_flips = int((state.floored_prev_outer & identity_changed).sum().item())

    site_width = float(geometry["site_width"])
    confirmed_now = (
        (max_idx == state.boundary_max_idx) &
        (min_idx == state.boundary_min_idx) &
        (r >= site_width) &
        (state.boundary_r >= site_width) &
        state.eligible_e)
    state.extrema_confirmed = confirmed_now
    neg1 = torch.full_like(max_idx, -1)
    state.confirmed_max_idx = torch.where(confirmed_now, max_idx, neg1)
    state.confirmed_min_idx = torch.where(confirmed_now, min_idx, neg1)
    state.boundary_max_idx = max_idx
    state.boundary_min_idx = min_idx
    state.boundary_r = r
    state.n_confirmed = int(confirmed_now.sum().item())

    if ov is None:
        state.ov_gate = None
    else:
        state.ov_gate = float(ov)
        if state.span_floor_gate == 0 and state.ov_gate <= float(cfg["span_floor_ov_start"]):
            state.span_floor_gate = 1
        if state.span_floor_gate == 1 and state.ov_gate <= float(cfg["span_floor_ov_stop"]):
            state.span_floor_gate = 2
    return state


def _axis_fire(state, pos_a, g_a, axis, geometry, cfg):
    # Returned tensors are live scratch and must not be retained across calls.
    max_idx, min_idx, r_live, tie = segment_extrema(pos_a, state, axis)
    a = state.ax[axis]
    s_lim = float(geometry["S"])
    dead = float(geometry["deadband_len"])
    a.lim.fill_(s_lim)
    a.lim.masked_fill_(state.fired_prev_call[axis], s_lim + dead)
    torch.le(r_live, a.lim, out=a.within)
    torch.eq(max_idx, state.confirmed_max_idx[axis], out=a.eq_max)
    torch.eq(min_idx, state.confirmed_min_idx[axis], out=a.eq_min)
    a.live_matches.copy_(state.extrema_confirmed[axis])
    a.live_matches.logical_and_(a.eq_max)
    a.live_matches.logical_and_(a.eq_min)
    a.abs_g.copy_(g_a)
    a.abs_g.abs_()
    a.m_e.zero_()
    a.m_e.index_add_(0, state.pin2net, a.abs_g)
    a.m_e.mul_(0.5)
    alpha = float(cfg["span_floor_alpha"])
    a.thresh.copy_(state.w_e)
    a.thresh.mul_(alpha)
    torch.lt(a.m_e, a.thresh, out=a.lt)
    torch.gt(r_live, 0, out=a.gt)
    torch.logical_not(tie, out=a.not_tie)
    a.fire.copy_(state.eligible_e)
    a.fire.logical_and_(a.live_matches)
    a.fire.logical_and_(a.within)
    a.fire.logical_and_(a.not_tie)
    a.fire.logical_and_(a.gt)
    a.fire.logical_and_(a.lt)
    state.fired_prev_call[axis].copy_(a.fire)
    state.floored_this_outer[axis].logical_or_(a.fire)
    return a.fire, a.m_e


def _apply_floor(g_out, axis, state, alpha, num_pins):
    a = state.ax[axis]
    fire = a.fire
    torch.index_select(fire, 0, state.pin2net, out=a.pin_fired)
    sl = slice(0, num_pins) if axis == 0 else slice(num_pins, 2 * num_pins)
    block = g_out[sl]
    block.masked_fill_(a.pin_fired, 0)
    a.val.zero_()
    a.val.masked_fill_(fire, 1)
    a.val.mul_(state.w_e)
    a.val.mul_(alpha)
    a.val_neg.copy_(a.val)
    a.val_neg.neg_()
    a.safe_max.copy_(state.confirmed_max_idx[axis])
    a.safe_max.clamp_(min=0)
    a.safe_min.copy_(state.confirmed_min_idx[axis])
    a.safe_min.clamp_(min=0)
    block.index_add_(0, a.safe_max, a.val)
    block.index_add_(0, a.safe_min, a.val_neg)


def make_hook(state, pin_pos_detached, geometry, cfg):
    """Backward hook on pin_pos. Gate-inactive path returns the same tensor (R13)."""

    def hook(g):
        assert g.dtype == state.w_e.dtype and g.device == state.w_e.device, (
            "TSRF hook gradient g metadata must match state.w_e metadata")
        if state.span_floor_gate != 1:
            return g
        num_pins = state.num_pins
        _axis_fire(
            state, pin_pos_detached[:num_pins], g[:num_pins], 0, geometry, cfg)
        _axis_fire(
            state, pin_pos_detached[num_pins:], g[num_pins:], 1, geometry, cfg)
        fire_x = state.ax[0].fire
        fire_y = state.ax[1].fire
        if not bool((fire_x.any() | fire_y.any()).item()):
            return g
        g_out = g.clone()
        alpha = float(cfg["span_floor_alpha"])
        _apply_floor(g_out, 0, state, alpha, num_pins)
        _apply_floor(g_out, 1, state, alpha, num_pins)
        return g_out

    return hook


def format_log(state, outer, ov, ov_fmt):
    """One TSRF per-outer line. ov_fmt is a %-style specifier such as '%g'."""
    floored = int(state.floored_this_outer.sum().item())
    flip_pct = 100.0 * float(state.n_flips) / float(max(1, state.n_floored_prev))
    ov_text = ov_fmt % float(ov)
    gate_src = state.ov_gate if state.ov_gate is not None else ov
    ov_gate_text = ov_fmt % float(gate_src)
    return (
        "TSRF outer=%d ov=%s ov_gate=%s gate=%s confirmed=%d floored=%d "
        "flips=%d flip_pct=%.2f%% rollbacks=%d" % (
            int(outer),
            ov_text,
            ov_gate_text,
            _GATE_NAME.get(int(state.span_floor_gate), "off"),
            int(state.n_confirmed),
            floored,
            int(state.n_flips),
            flip_pct,
            int(state.n_rollbacks)))
