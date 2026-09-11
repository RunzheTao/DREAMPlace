##
# @file   ALMPlace.py
# @brief  Outer ALM loop + inner projected Nesterov.  Default is dual-free
#         Moreau (wl_dual=none): one Nesterov step per outer.  GP after that
#         copies NonLinearPlace.py:877-928 legalization / detailed placement.
#

import copy
import logging
import math
import os
import time

import numpy as np
import torch

import BasicPlace
import EvalMetrics
import NesterovAcceleratedGradientOptimizer
import PlaceObjALM
try:
    import wa_gamma_schedule
except ImportError:
    import dreamplace.wa_gamma_schedule as wa_gamma_schedule
try:
    import tsrf
except ImportError:
    import dreamplace.tsrf as tsrf


NESTEROV_MOMENTUM_KEYS = (
    "u_k", "v_k", "g_k", "obj_k", "a_k", "alpha_k",
    "v_k_1", "g_k_1", "obj_k_1",
)


def _alm_cfg(params):
    return params.alm if isinstance(params.alm, dict) else dict(params.alm)


def resolve_divergence_window(alm, outer_rounds):
    """R14 ruling 11: explicit divergence-guard window.

    Returns 0 to mean "use the legacy derived formula" (byte-for-byte
    unchanged); a positive value pins the window so that a truncated re-run
    reproduces the main run's guard behaviour.

    Fail-fast, no silent clamp: must be an integer, >= 0, <= outer_rounds.
    """
    raw = alm.get("divergence_window", 0)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(
            "alm.divergence_window must be an int, got %r (%s)"
            % (raw, type(raw).__name__))
    if raw < 0:
        raise ValueError(
            "alm.divergence_window must be >= 0, got %r" % (raw,))
    if raw > int(outer_rounds):
        raise ValueError(
            "alm.divergence_window must be <= alm.outer_rounds (%d), got %r"
            % (int(outer_rounds), raw))
    return int(raw)


def resolve_inner_steps(alm, outer, inner_steps):
    """D24: per-outer inner-step budget.

    ``alm.inner_schedule="const"`` (the default) returns ``inner_steps``
    unchanged, reproducing legacy behaviour bit-for-bit.  ``"two_phase"``
    returns ``inner_steps_hi`` while ``outer <= inner_switch_outer`` and
    ``inner_steps_lo`` from ``outer == inner_switch_outer + 1`` onwards.

    Both extra keys default to ``inner_steps``, so ``two_phase`` with no
    further keys is also a no-op.
    """
    schedule = str(alm.get("inner_schedule", "const"))
    if schedule == "const":
        return inner_steps
    if schedule != "two_phase":
        raise ValueError(
            "alm.inner_schedule must be 'const' or 'two_phase', got %r" % schedule)
    hi = int(alm.get("inner_steps_hi", inner_steps))
    lo = int(alm.get("inner_steps_lo", inner_steps))
    switch = int(alm.get("inner_switch_outer", 0))
    if hi < 1 or lo < 1:
        raise ValueError(
            "alm.inner_steps_hi/inner_steps_lo must be >= 1 (got hi=%d lo=%d)"
            % (hi, lo))
    if switch < 0:
        raise ValueError(
            "alm.inner_switch_outer must be >= 0 (got %d)" % switch)
    return hi if outer <= switch else lo


def algencan_rho_factor(r_now, split_prev, theta, kappa_rho_max):
    """R18-B: the tex:714-717 Algencan rho law, as a pure function.

    Returns ``(factor, threshold)``.  With no previous split residual there is
    nothing to compare against, so rho is held.  A residual that failed to
    contract by ``theta`` multiplies rho by ``kappa_rho_max``; otherwise rho is
    TRULY held (factor 1.0) -- which is the point of the gun, since the legacy
    and v2 laws both keep advancing on their "good" branch (:538).
    """
    if split_prev is None:
        return 1.0, float("nan")
    thr = float(theta) * float(split_prev)
    return (float(kappa_rho_max) if float(r_now) > thr else 1.0), thr


def derive_rho_homotopy(eta_t, bin_size, hpwl0, n_eff, delta_gap, ramp_rounds):
    """The rho homotopy endpoints, as a pure function (S3).

    Extracted verbatim from the __call__ preamble so the phase-2 switch can
    re-derive the schedule with a different eta_t (S3: the R13a finisher
    strength) instead of replaying the ctrl melt on a dense placement.  The
    arithmetic is operation-for-operation the original, in the original order,
    so the default path is bit-for-bit unchanged:

        t0    = float(eta_t) * bin_size
        t_end = max(float(delta_gap) * (hpwl0 / n_eff), 1e-6)
        kappa = (t0 / t_end) ** (1 / max(ramp_rounds, 1))
        rho0, rho_end = 1/t0, 1/t_end

    Returns ``(t0, t_end, kappa_rho, rho0, rho_end)``.  Nothing is cached and
    nothing is read off a model, so the phase-2 call differs from the init
    call only in its arguments: a different eta_t (the finisher strength) and
    a different hpwl0 (the CURRENT wirelength, which is what the init call
    would have measured had this placement been the initial one).  delta_gap
    and ramp_rounds are the design's and are passed through unchanged.
    """
    t0 = float(eta_t) * bin_size
    t_end = float(delta_gap) * (hpwl0 / n_eff)
    t_end = max(t_end, 1e-6)
    kappa_rho = (t0 / t_end) ** (1.0 / max(int(ramp_rounds), 1))
    rho0 = 1.0 / t0
    rho_end = 1.0 / t_end
    return t0, t_end, kappa_rho, rho0, rho_end


def resolve_rho_ov_map_end(rho_ov_end, rho0, rho_end):
    """Map end for the rho(ov) homotopy. 0 inherits rho_end (byte-identical
    legacy); positive values must lie inside [rho0, rho_end]."""
    v = float(rho_ov_end)
    if v == 0.0:
        return float(rho_end)
    if not (float(rho0) <= v <= float(rho_end)):
        raise ValueError(
            "alm.rho_ov_end=%g must lie in [rho0=%g, rho_end=%g]"
            % (v, float(rho0), float(rho_end)))
    return v


def alm_stop_ok(rule, overflow, stop_overflow, hpwl, prev_hpwl):
    """Return the selected ALM overflow stop predicate."""
    if rule == "wa":
        return overflow <= stop_overflow and hpwl > prev_hpwl
    return overflow <= stop_overflow


def two_phase_on(model):
    """S2: True only on the explicit two-phase arm.  Default 'off'."""
    return getattr(model, "tail_two_phase", "off") == "on"


def in_tail_phase2(model):
    """S2: True once ALMPlace has switched to the pure-Moreau phase."""
    return two_phase_on(model) and int(getattr(model, "tail_phase", 1)) == 2


def wl_dual_finisher_on(model):
    """Opt-in overflow-gate dual finisher. Default 'off'."""
    return getattr(model, "wl_dual_finisher", "off") == "on"


def in_wl_dual_finisher(model):
    """True after enter_wl_dual_finisher, only when the switch is on."""
    return (wl_dual_finisher_on(model)
            and int(getattr(model, "wl_dual_phase", 1)) == 2)


def _clone_tree(val):
    if val is None:
        return None
    if torch.is_tensor(val):
        return val.detach().clone()
    if isinstance(val, list):
        return [_clone_tree(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_clone_tree(x) for x in val)
    if isinstance(val, dict):
        return {k: _clone_tree(v) for k, v in val.items()}
    return val


def capture_placement_snapshot(model, pos, optimizer, rho, hpwl, overflow_v):
    """Clone the placement and ALM state needed to restore a finisher point."""
    r1_max, r1_rms = PlaceObjALM.last_d_r1_stats(getattr(model, "last_d", None))
    snap = {
        "pos": pos.data.detach().clone(),
        "lam": None if getattr(model, "lam", None) is None
               else model.lam.detach().clone(),
        "rho": float(rho),
        "rho_bar": _clone_tree(getattr(model, "rho_bar", None)),
        "density_weight": _clone_tree(getattr(model, "density_weight", None)),
        "eplace_prev_hpwl": getattr(model, "eplace_prev_hpwl", None),
        "eplace_mu_iter": getattr(model, "eplace_mu_iter", 0),
        "wl_dual": getattr(model, "wl_dual", "none"),
        "wl_dual_phase": int(getattr(model, "wl_dual_phase", 1)),
        "rho_held": bool(getattr(model, "rho_held", False)),
        "mu_held": bool(getattr(model, "mu_held", False)),
        "hpwl": float(hpwl),
        "overflow": float(overflow_v),
        "r1_max": r1_max,
        "r1_rms": r1_rms,
        "momentum": None,
        "lr": None,
    }
    if optimizer is not None:
        group = optimizer.param_groups[0]
        snap["momentum"] = {
            k: _clone_tree(group.get(k, [])) for k in NESTEROV_MOMENTUM_KEYS
        }
        snap["momentum"]["v_kp1"] = _clone_tree(group.get("v_kp1", [None]))
        snap["lr"] = float(group.get("lr", 0.0))
    return snap


def apply_placement_snapshot(model, pos, optimizer, snapshot,
                             restore_phase1=False):
    """Write a snapshot back onto pos / model / optimizer."""
    pos.data.copy_(snapshot["pos"])
    if (snapshot.get("lam") is not None
            and getattr(model, "lam", None) is not None):
        model.lam = snapshot["lam"].clone()
    if restore_phase1:
        model.wl_dual = "none"
        model.wl_dual_phase = 1
        model.rho_held = False
        model.mu_held = False
    else:
        model.wl_dual = snapshot.get("wl_dual", model.wl_dual)
        model.wl_dual_phase = int(snapshot.get("wl_dual_phase", 2))
        model.rho_held = bool(snapshot.get("rho_held", True))
        model.mu_held = bool(snapshot.get("mu_held", True))
    held = bool(getattr(model, "rho_held", False))
    model.rho_held = False
    if snapshot.get("rho_bar") is not None and hasattr(model, "set_rho_bar"):
        model.set_rho_bar(snapshot["rho_bar"])
    elif snapshot.get("rho_bar") is not None:
        model.rho_bar = _clone_tree(snapshot["rho_bar"])
    model.rho_held = False if restore_phase1 else held
    if (snapshot.get("density_weight") is not None
            and getattr(model, "density_weight", None) is not None):
        if torch.is_tensor(model.density_weight):
            model.density_weight.copy_(snapshot["density_weight"])
        else:
            model.density_weight = snapshot["density_weight"]
    if hasattr(model, "eplace_prev_hpwl"):
        model.eplace_prev_hpwl = snapshot.get("eplace_prev_hpwl")
    if hasattr(model, "eplace_mu_iter"):
        model.eplace_mu_iter = snapshot.get("eplace_mu_iter", 0)
    if optimizer is not None and snapshot.get("momentum") is not None:
        group = optimizer.param_groups[0]
        for key, value in snapshot["momentum"].items():
            group[key] = _clone_tree(value)
        if snapshot.get("lr") is not None:
            group["lr"] = snapshot["lr"]
    return (float(snapshot["rho"]), float(snapshot["hpwl"]),
            float(snapshot["overflow"]))


def rollback_to_phase1_snapshot(model, pos, optimizer, snapshot):
    """Restore the overflow-gate snapshot and dual-free mode."""
    return apply_placement_snapshot(
        model, pos, optimizer, snapshot, restore_phase1=True)


def choose_finisher_exit(model, pos, optimizer, phase1_snapshot, finish_best):
    """Keep the best legal finisher point, or roll back to Phase 1."""
    abort = getattr(model, "finish_abort_if_worse", "on") == "on"
    phase1_hpwl = float(phase1_snapshot["hpwl"])
    if finish_best is not None and (
            (not abort) or float(finish_best["hpwl"]) < phase1_hpwl):
        rho, hpwl, overflow = apply_placement_snapshot(
            model, pos, optimizer, finish_best, restore_phase1=False)
        return rho, hpwl, overflow, 0
    rho, hpwl, overflow = rollback_to_phase1_snapshot(
        model, pos, optimizer, phase1_snapshot)
    return rho, hpwl, overflow, 1


def format_finisher_summary(outers_phase1, outers_phase2, hpwl, overflow_v,
                            rollback, r1_enter, r1_exit, reason):
    """One-line experiment summary. No solver state."""
    return (
        "ALM wl-dual finisher summary o1=%d o2=%d gp_hpwl=%g overflow=%g "
        "rollback=%d r1_enter=%g r1_exit=%g reason=%s" %
        (int(outers_phase1), int(outers_phase2), float(hpwl),
         float(overflow_v), int(rollback), float(r1_enter),
         float(r1_exit), reason))


def finisher_exit_metric(iteration, hpwl, overflow_v, max_den=None):
    """Metric that describes the placement actually returned after Phase 2."""
    cur = EvalMetrics.EvalMetrics(iteration)
    cur.hpwl = torch.tensor(float(hpwl))
    cur.overflow = torch.tensor([float(overflow_v)])
    if max_den is None:
        return cur
    if torch.is_tensor(max_den):
        cur.max_density = max_den.detach().cpu()
    else:
        cur.max_density = torch.tensor([float(max_den)])
    return cur


def apply_finisher_exit(model, pos, optimizer, phase1_snapshot, finish_best,
                        all_metrics, iteration, reason, force_rollback,
                        finish_used, enter_outer, r1_enter, max_den):
    """Write back best/Phase-1, append a matching metric, log the summary."""
    if force_rollback:
        rho, hpwl, overflow = rollback_to_phase1_snapshot(
            model, pos, optimizer, phase1_snapshot)
        rollback = 1
        r1_exit = float(phase1_snapshot.get("r1_max", float("nan")))
    else:
        rho, hpwl, overflow, rollback = choose_finisher_exit(
            model, pos, optimizer, phase1_snapshot, finish_best)
        if rollback:
            reason = reason + "+abort_worse"
            r1_exit = float(phase1_snapshot.get("r1_max", float("nan")))
        elif finish_best is not None:
            r1_exit = float(finish_best.get("r1_max", r1_enter))
        else:
            r1_exit = float(r1_enter)
    all_metrics.append(finisher_exit_metric(
        iteration, hpwl, overflow, max_den))
    outers_phase1 = 0 if int(enter_outer) < 0 else int(enter_outer) + 1
    logging.info(format_finisher_summary(
        outers_phase1, finish_used, hpwl, overflow, rollback,
        r1_enter, r1_exit, reason))
    return rho, hpwl, overflow, rollback, reason


def tail_log_suffix(model, overflow_v):
    """S0/S1: fields the WA/LSE tail arm appends to the ALM outer line.

    Returns "" under tail_mode='off', so the default line keeps exactly the
    field set the ctrl logs have.  overflow_v is unused: F3(d) forbids this
    helper from calling set_tail_overflow; the outer head owns that call.

    S2 adds tail_phase, but only on the two-phase arm, so the S0/S1 line is
    byte-identical when tail_two_phase is absent or 'off'.
    """
    if model.tail_mode == "off":
        return ""
    suffix = (" tail=%s tail_mu=%g gamma_tail=%g" %
              (model.tail_mode, model.tail_mu_in_force,
               float(model.gamma_tail)))
    if float(getattr(model, "tail_gamma_kref", 0.0)) > 0.0:
        suffix += " tail_gamma_kref=%g" % float(model.tail_gamma_kref)
    if float(getattr(model, "tail_entmax_alpha", 0.0)) > 1.0:
        suffix += " tail_entmax_alpha=%g tail_entmax_kmax=%d" % (
            float(model.tail_entmax_alpha), int(model.tail_entmax_kmax))
    if getattr(model, "tail_dual", "off") == "entropy":
        suffix += " tail_dual=entropy tail_dual_sigma=%g" % (
            float(model.tail_dual_sigma))
    if float(getattr(model, "tail_mu_mid_scale", 1.0)) != 1.0:
        suffix += (" tail_mu_mid_scale=%g tail_mu_mid_kmax=%d" % (
            float(model.tail_mu_mid_scale), int(model.tail_mu_mid_kmax)))
    if two_phase_on(model):
        suffix += " tail_phase=%d" % int(model.tail_phase)
    return suffix


def update_eplace_density_weight_for_outer(model, hpwl, overflow_v, outer,
                                            overflow_list):
    """Apply this outer's eplace density-weight step and return pace state."""
    if getattr(model, "mu_held", False):
        return False, None
    pace_hold = False
    pace_r = None
    if getattr(model, "den_pace_rule", "off") == "hold":
        ov_prev = None if outer == 0 else overflow_list[-1]
        pace_hold, pace_r = model.den_pace_hold(overflow_v, ov_prev, outer)
    if pace_hold:
        object.__setattr__(model, "eplace_prev_hpwl", hpwl)
    else:
        interval = max(int(model.eplace_weight_interval or 0), 1)
        if 1 % interval == 0:
            mu_cap = getattr(model, 'mu_update_cap_per_outer', 0)
            do_mu_update = ((mu_cap == 0)
                            or (model.eplace_mu_iter < mu_cap))
            if (do_mu_update
                    and model.eplace_prev_hpwl is not None):
                model.update_density_weight_hpwl(
                    hpwl, model.eplace_prev_hpwl,
                    model.eplace_mu_iter)
                object.__setattr__(model, "eplace_mu_iter", model.eplace_mu_iter + 1)
            if do_mu_update:
                object.__setattr__(model, "eplace_prev_hpwl", hpwl)
            elif mu_cap > 0:
                logging.info(
                    "ALM mu-cap outer=%d updates=%d cap=%d" %
                    (outer, model.eplace_mu_iter, mu_cap))
    return pace_hold, pace_r


def log_collapse_diag(outer, rho, stats):
    """Emit the opt-in dual-free collapse diagnostic without solver state."""
    logging.info(
        "ALM collapse outer=%d t=%g net_frac=%g pin_frac=%g "
        "deg2_net=%g deg2_pin=%g deg3_5_net=%g deg3_5_pin=%g "
        "deg6p_net=%g deg6p_pin=%g" % (
            outer, 1.0 / float(rho),
            float(stats["collapse_frac"]),
            float(stats["collapse_pin_frac"]),
            float(stats["collapse_deg2_net_frac"]),
            float(stats["collapse_deg2_pin_frac"]),
            float(stats["collapse_deg3_5_net_frac"]),
            float(stats["collapse_deg3_5_pin_frac"]),
            float(stats["collapse_deg6p_net_frac"]),
            float(stats["collapse_deg6p_pin_frac"])))


def log_moreau_precond(outer, stats):
    """Emit the direction-averaged pin-curvature diagnostic."""
    logging.info(
        "ALM precond outer=%d ratio_p10=%g ratio_p50=%g ratio_p90=%g "
        "corr_deg=%g scale=%g" % (
            outer, float(stats["ratio_p10"]), float(stats["ratio_p50"]),
            float(stats["ratio_p90"]), float(stats["corr_deg"]),
            float(stats["scale"])))


def schedule_tail_for_outer(model, outer, ov):
    """F1 + F3(c/d): one set_tail_overflow + set_gamma_tail before inner.

    No-op when tail_mode=='off' (no set_*, no extra log fields).
    """
    if model.tail_mode == "off":
        return
    model._tail_ov_set_count_this_outer = 0
    model.set_tail_overflow(ov)
    if int(model._tail_ov_set_count_this_outer) != 1:
        raise RuntimeError(
            "ALM tail set_tail_overflow this outer = %d, want 1 (after call)"
            % model._tail_ov_set_count_this_outer)
    model.set_gamma_tail(model.resolve_tail_gamma(ov))
    if getattr(model, "tail_dual", "off") == "entropy":
        model.tail_dual_pending = True
    mu_now = model.tail_mu_current()
    gamma_now = float(model.gamma_tail)
    extra = ""
    if float(getattr(model, "tail_gamma_kref", 0.0)) > 0.0:
        gnet = model.gamma_per_net()
        counts = (model.netpin_start[1:] - model.netpin_start[:-1]).to(
            dtype=torch.int64)
        gated = (model.tail_gate > 0)
        g35 = gnet[(counts >= 3) & (counts <= 5) & gated]
        g30 = gnet[(counts > 30) & gated]
        extra = (" tail_gamma_kref=%g gamma3-5=%g gamma>30=%g" % (
            float(model.tail_gamma_kref),
            float(g35.mean()) if int(g35.numel()) else 0.0,
            float(g30.mean()) if int(g30.numel()) else 0.0))
    elif float(getattr(model, "tail_entmax_alpha", 0.0)) > 1.0:
        extra = " tail_entmax_alpha=%g tail_entmax_kmax=%d" % (
            float(model.tail_entmax_alpha), int(model.tail_entmax_kmax))
    elif getattr(model, "tail_dual", "off") == "entropy":
        extra = " tail_dual=entropy tail_dual_sigma=%g" % (
            float(model.tail_dual_sigma))
    elif float(getattr(model, "tail_mu_mid_scale", 1.0)) != 1.0:
        extra = (" tail_mu_mid_scale=%g tail_mu_mid_kmax=%d" % (
            float(model.tail_mu_mid_scale), int(model.tail_mu_mid_kmax)))
    logging.info(
        "ALM tail schedule outer=%d ov=%g tail_mu=%g gamma_tail=%g%s" %
        (outer, ov, mu_now, gamma_now, extra))
    prev_mu = getattr(model, "_tail_phi_prev_mu", None)
    prev_g = getattr(model, "_tail_phi_prev_gamma", None)
    if (prev_mu is None or prev_g is None
            or mu_now != prev_mu or gamma_now != prev_g):
        # o0 counts as retune: entering the first (mu, gamma_tail) pair.
        # Retune happens before _inner_solve, so the first obj_and_grad_fn
        # of this outer is already the same-parameter Phi baseline.
        logging.info(
            "ALM tail phi-baseline outer=%d retuned mu=%g gamma_tail=%g" %
            (outer, mu_now, gamma_now))
    model._tail_phi_prev_mu = mu_now
    model._tail_phi_prev_gamma = gamma_now


def schedule_span_floor_for_outer(model, outer, ov, pos):
    """TSRF: snapshot extrema, confirm, and advance the overflow gate."""
    if getattr(model, "tsrf", None) is None:
        return
    with torch.no_grad():
        pin_pos = model.pin_pos_op(pos).detach()
    num_pins = model.tsrf.num_pins
    tsrf.boundary_step(
        model.tsrf, pin_pos[:num_pins], pin_pos[num_pins:], ov,
        model.span_floor_cfg, model.tsrf.geometry)


def assert_tail_overflow_once_this_outer(model):
    """F3(d): the per-outer counter must still be 1 after the log suffix."""
    if model.tail_mode == "off":
        return
    if int(model._tail_ov_set_count_this_outer) != 1:
        raise RuntimeError(
            "ALM tail set_tail_overflow this outer = %d, want 1 (after suffix)"
            % model._tail_ov_set_count_this_outer)


def log_tail_force_check(outer, stats):
    """F3(b): one info line, plus an explicit SKIP when no sharp nets."""
    logging.info(
        "ALM tail force-check outer=%d ok=1 n_sharp=%d n_smooth=%d "
        "max_tail_resid=%g gamma_tail=%g" %
        (outer, int(stats["n_sharp"]), int(stats["n_smooth"]),
         float(stats["max_tail_resid"]), float(stats["gamma"])))
    if int(stats["n_sharp"]) == 0:
        logging.info(
            "ALM tail force-check outer=%d SKIP equality reason=no_sharp_nets "
            "gamma_tail=%g" % (outer, float(stats["gamma"])))


def envelope_r1(model, r_split):
    """r1 = max|r_split| / bin_size.  Tail-on: envelope-active pins only."""
    denom = max(model.bin_size, 1e-30)
    r1_all = float(r_split.abs().max()) / denom
    if model.tail_mode == "off":
        return r1_all, None
    mask = model.envelope_active_pin_mask()
    if bool(mask.any()):
        r1 = float(r_split[mask].abs().max()) / denom
    else:
        r1 = 0.0
    return r1, r1_all


def reset_nesterov_momentum(optimizer):
    group = optimizer.param_groups[0]
    for key in NESTEROV_MOMENTUM_KEYS:
        group[key] = []
    group["v_kp1"] = [None]
    group["obj_eval_count"] = 0


def p7_lam_sat_frac(model):
    """Degree-2 (net, axis) saturation on the per-pin lambda kernel tensor."""
    if model.wl_dual == "none":
        return 0.0
    mask = model.p7_net_mask_deg2 != 0
    n_deg2 = int(mask.sum())
    if n_deg2 == 0:
        return 0.0
    lam = model.lam
    num_pins = lam.numel() // 2
    counts = (model.netpin_start[1:] - model.netpin_start[:-1]).to(
        dtype=torch.int64)
    n_nets = int(counts.numel())
    net_of_pin = torch.repeat_interleave(
        torch.arange(n_nets, device=lam.device, dtype=torch.int64), counts)
    flat_netpin = model.flat_netpin.long()
    weights = model.moreau_op.net_weights.to(
        dtype=lam.dtype, device=lam.device)
    saturated = 0
    for offset in (0, num_pins):
        pin_abs = lam[offset:offset + num_pins][flat_netpin].abs()
        net_absmax = torch.zeros(
            n_nets, dtype=lam.dtype, device=lam.device)
        net_absmax.scatter_reduce_(
            0, net_of_pin, pin_abs, reduce="amax", include_self=True)
        saturated += int((net_absmax[mask] >= 0.9 * weights[mask]).sum())
    return float(saturated) / float(2 * n_deg2)


def log_p7_outer(model, pos, hpwl_ops, gp_wall_start, outer):
    """P7-only metrics; no objective/gradient evaluation is performed here."""
    with torch.no_grad():
        pin_pos = model.pin_pos_op(pos)
        hpwl_deg2 = float(hpwl_ops[0](pin_pos))
        hpwl_deg3_5 = float(hpwl_ops[1](pin_pos))
        lam_sat_frac = p7_lam_sat_frac(model)
    gp_wall_s = time.time() - gp_wall_start
    logging.info(
        "P7 outer %d eval_count=%d gp_wall_s=%.6f hpwl_deg2=%g "
        "hpwl_deg3_5=%g lam_sat_frac=%g opt_evals=%d" %
        (outer, int(model._p7_eval_count), gp_wall_s, hpwl_deg2,
         hpwl_deg3_5, lam_sat_frac, int(model._p7_opt_evals)))


class ALMPlace(BasicPlace.BasicPlace):
    def __init__(self, params, placedb, timer):
        super(ALMPlace, self).__init__(params, placedb, timer)

    def __call__(self, params, placedb, learning_rate_value):
        iteration = 0
        all_metrics = []
        alm = _alm_cfg(params)
        debug = logging.getLogger().isEnabledFor(logging.DEBUG) or (
            os.environ.get("ALM_DEBUG", "0") == "1")
        if params.global_place_flag:
            if params.timing_opt_flag and params.enable_net_weighting:
                raise RuntimeError("ALM static PWS cache does not support runtime net weighting; disable enable_net_weighting (or timing_opt_flag) before entering ALM")
            gp_wall_start = (time.time()
                             if alm.get("p7_log", 0) == 1 else None)
            model = PlaceObjALM.PlaceObjALM(
                params, placedb, self.data_collections, self.op_collections
            ).to(self.data_collections.pos[0].device)
            eplace = model.density_model == "eplace"
            p7_hpwl_ops = None
            if model.p7_log:
                original_obj_and_grad_fn = model.obj_and_grad_fn
                model._p7_eval_count = 0
                model._p7_opt_evals = 0

                def counted_obj_and_grad_fn(pos):
                    model._p7_eval_count += 1
                    return original_obj_and_grad_fn(pos)

                model.obj_and_grad_fn = counted_obj_and_grad_fn
                p7_hpwl_ops = (
                    BasicPlace.hpwl.HPWL(
                        flat_netpin=model.flat_netpin,
                        netpin_start=model.netpin_start,
                        net_weights=model.net_weights,
                        net_mask=model.p7_net_mask_deg2,
                        algorithm='net-by-net'),
                    BasicPlace.hpwl.HPWL(
                        flat_netpin=model.flat_netpin,
                        netpin_start=model.netpin_start,
                        net_weights=model.net_weights,
                        net_mask=model.p7_net_mask_deg3_5,
                        algorithm='net-by-net'))

            if int(getattr(model, "moreau_side_k", 1)) != 1:
                logging.info("ALM moreau_side_k=%d" % int(model.moreau_side_k))

            if not eplace:
                logging.info(
                    "ALM s_fc_tol=%g (explicit; M1 filler-calibrated, 04 §4; "
                    "do not derive stop_overflow×0.8886)" %
                    float(alm.get("s_fc_tol", 0.088)))
            else:
                logging.info(
                    "ALM density_model=eplace stop_overflow=%g "
                    "density_weight_param=%g eplace_weight_interval=%d "
                    "rho_overflow_gate=%s lambda_overflow_gate=%s "
                    "(interval 0=every Nesterov step, WA Lλ)" %
                    (float(params.stop_overflow), float(params.density_weight),
                     int(model.eplace_weight_interval),
                     model.rho_overflow_gate, model.lambda_overflow_gate))

            with torch.no_grad():
                hpwl0 = float(self.op_collections.hpwl_op(self.pos[0]))
            n_eff = model.effective_n_eff()
            ramp_rounds = int(alm.get("ramp_rounds", 20))
            # S3: same arithmetic, same order as the pre-S3 inline block --
            # only now it is reusable, so the phase-2 switch can re-derive the
            # schedule with the finisher eta_t (see derive_rho_homotopy).
            t0, t_end, kappa_rho, rho0, rho_end = derive_rho_homotopy(
                float(alm.get("eta_t", 4.0)), model.bin_size, hpwl0, n_eff,
                float(alm.get("delta_gap", 0.01)), ramp_rounds)
            logging.info(
                "ALM rho homotopy: t0=%g t_end=%g K_ramp=%d kappa_rho=%g "
                "n_eff=%d n_eff_mode=%s "
                "(adaptec1 ref t0=90.37 t_end=1.737 kappa=1.218)" %
                (t0, t_end, ramp_rounds, kappa_rho, n_eff, model.n_eff_mode))

            rho_ov_map_end = rho_end
            if eplace and model.rho_overflow_gate == "ov":
                rho_ov_map_end = resolve_rho_ov_map_end(
                    model.rho_ov_end, rho0, rho_end)
                logging.info(
                    "ALM eplace rho_ov_end=%g map_end=%g (0=inherit) "
                    "rho0=%g rho_end=%g" %
                    (model.rho_ov_end, rho_ov_map_end, rho0, rho_end))

            if eplace:
                model.calibrate_rho_net_scale(self.pos[0])
                s_lo = float(model.s_net.min())
                s_p50 = float(model.s_net.median())
                s_hi = float(model.s_net.max())
                if model.rho_net_scale == "span":
                    counts = (model.netpin_start[1:] - model.netpin_start[:-1]).to(
                        dtype=torch.int64)
                    typical = (model.net_mask != 0) & (counts >= 2)
                    if bool(typical.any()):
                        s_typ_p50 = float(model.s_net[typical].median())
                    else:
                        s_typ_p50 = s_p50
                    logging.info(
                        "ALM eplace rho_net_scale=%s u_bar=%g u_bar_stat=%s "
                        "s=[%g,%g,%g] s_typ_p50=%g" %
                        (model.rho_net_scale, float(model.u_bar),
                         getattr(model, "u_bar_stat", "median"),
                         s_lo, s_p50, s_hi, s_typ_p50))
                elif model.rho_net_scale == "degree":
                    # R18-C: s_e = clip(k_e/2, [s_min, s_max]); report the
                    # distribution over ACTIVE nets and how often the clip bit.
                    active = model.net_mask != 0
                    s_act = model.s_net[active].to(dtype=torch.float64)
                    if s_act.numel():
                        qs = torch.quantile(
                            s_act,
                            torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64,
                                         device=s_act.device))
                        s_p10, s_q50, s_p90 = (float(qs[0]), float(qs[1]),
                                               float(qs[2]))
                    else:
                        s_p10 = s_q50 = s_p90 = 0.0
                    logging.info(
                        "ALM eplace rho_net_scale=degree s=[%g,%g,%g] "
                        "p10=%g p50=%g p90=%g clip=[%g,%g] clip_frac=%g "
                        "n_active=%d anneal=%s" %
                        (s_lo, s_p50, s_hi, s_p10, s_q50, s_p90,
                         model.rho_net_scale_smin, model.rho_net_scale_smax,
                         model.rho_net_scale_clip_frac, int(active.sum()),
                         model.rho_net_scale_anneal))
                else:
                    logging.info(
                        "ALM eplace rho_net_scale=%s u_bar=%g s=[%g,%g,%g]" %
                        (model.rho_net_scale, float(model.u_bar),
                         s_lo, s_p50, s_hi))
                if model.eplace_precond != "rho_scaled":
                    # R17-D1: only the non-default arm announces itself, so the
                    # rho_scaled log stays byte-comparable with the R17 ctrl run.
                    logging.info(
                        "ALM eplace precond=%s" % (model.eplace_precond,))
            # R19: pin the anneal endpoints before the first set_rho_bar, so
            # outer 0 sits at p == 0 (bit-identical to the static-degree arm).
            if float(getattr(model, "rho_mid_h", 1.0)) != 1.0:
                logging.info(
                    "ALM rho_mid_h=%g k=[%d,%d]" % (
                        float(model.rho_mid_h),
                        int(model.rho_mid_kmin), int(model.rho_mid_kmax)))
            model.set_rho_homotopy(rho0, rho_end)
            model.set_rho_bar(rho0)
            if eplace:
                model.initialize_density_weight(self.pos[0])
                logging.info(
                    "ALM eplace initialize density_weight=%g" %
                    float(model.density_weight))
                sigma0 = 0.0
                nu_max = 0.0
                sigma_max = 0.0
            else:
                # D22: anchor once before calibration so sigma0 is measured in the same
                # constraint world outer round 0 will use (legacy when start_round > 0).
                model.refresh_cap_anchor(self.pos[0], outer=0)
                sigma0, wl_l1, den_l1 = model.calibrate_sigma0(
                    self.pos[0], float(alm.get("sigma0_scale", 1.0)))
                model.set_sigma(sigma0)
                nu_max = float(alm.get("nu_max_scale", 100.0)) * sigma0 * model.bin_area
                sigma_max = 1e6 * sigma0
                logging.info(
                    "ALM sigma0=%g (||dWL||1=%g ||JgT[g]+||1=%g) nu_max=%g" %
                    (sigma0, wl_l1, den_l1, nu_max))

            # R14 spec 2.5: mu0 calibration.  Whole block lives inside the
            # transport branch (spec 5.1 contract) -- legacy never calibrates,
            # never logs, never constructs.
            if model.transport_mode != "legacy":
                mu0, mu_wl_l1, et_l1 = model.calibrate_mu0(
                    self.pos[0], model.transport_q)
                logging.info(
                    "ALM mu0=%g C_T=%.9f N_c=%d (||dWM||1=%g ||dE_T||1=%g)" %
                    (mu0, model.transport_op.C_T, model.transport_num_bins,
                     mu_wl_l1, et_l1))

            optimizer = NesterovAcceleratedGradientOptimizer.NesterovAcceleratedGradientOptimizer(
                self.parameters(),
                lr=0,
                obj_and_grad_fn=model.obj_and_grad_fn,
                constraint_fn=self.op_collections.move_boundary_op,
                use_bb=params.use_bb)
            stage0 = params.global_place_stages[0] if params.global_place_stages else {}
            lr_hint = float(stage0.get("learning_rate", 0.01))
            lr_est = model.estimate_initial_learning_rate(self.pos[0], lr_hint)
            lr_est = float(lr_est) if torch.is_tensor(lr_est) else float(lr_est)
            L = self._lipschitz(model)
            lr_lip = 1.0 / L
            # Precond already divides by per-cell L_i; 1/L on that space is ~1, not 1/L_unprecond.
            lr = float(min(lr_est, 1.0))
            if not math.isfinite(lr) or lr <= 0:
                lr = min(1.0, lr_lip)
            optimizer.param_groups[0]["lr"] = lr
            logging.info(
                "ALM inner lr = %g (est %g, precond-space cap 1, unprecond 1/L %g)" %
                (lr, lr_est, lr_lip))

            # Phase 4 F1: announce STWL mode at startup
            _stwl_mode = getattr(model, 'stwl_mode', 'off')
            if _stwl_mode != 'off':
                logging.info(
                    "ALM STWL stwl_mode=%s stwl_k=[%d,%d]" %
                    (_stwl_mode, model.stwl_kmin, model.stwl_kmax))

            outer_rounds = int(alm.get("outer_rounds", 1600))
            inner_steps = int(alm.get("inner_steps", 1))
            # R14 ruling 11: validate the guard window before the loop, not on
            # the guard's first call (which is hundreds of rounds in).
            _div_window = resolve_divergence_window(alm, outer_rounds)
            if _div_window > 0:
                logging.info(
                    "ALM divergence_window pinned to %d (legacy derivation "
                    "would give %d)" %
                    (_div_window, min(50, max(outer_rounds // 2, 5))))
            # D24: fail fast on a bad schedule before the loop, and announce it.
            # "const" (default) emits nothing and changes nothing.
            resolve_inner_steps(alm, 0, inner_steps)
            if str(alm.get("inner_schedule", "const")) != "const":
                logging.info(
                    "ALM inner schedule=%s hi=%d lo=%d switch_outer=%d "
                    "(outer<=switch uses hi)" %
                    (str(alm.get("inner_schedule", "const")),
                     int(alm.get("inner_steps_hi", inner_steps)),
                     int(alm.get("inner_steps_lo", inner_steps)),
                     int(alm.get("inner_switch_outer", 0))))
            keep_after_freeze = bool(int(alm.get("keep_momentum_after_freeze", 1)))
            if model.inner_budget_mode != "fixed":
                # R18-A2: only the non-default arm announces itself, so the
                # fixed-budget log stays byte-comparable with the R17 ctrl run.
                logging.info(
                    "ALM inner budget=%s inner_steps=%d inner_steps_max=%d "
                    "inner_eps_mode=%s" %
                    (model.inner_budget_mode, inner_steps,
                     model.inner_steps_max, model.inner_eps_mode))
            theta = float(alm.get("theta", 0.9))
            kappa_rho_max = float(alm.get("kappa_rho_max", 2.0))
            # R18-B: validated in PlaceObjALM.__init__ (unknown values raise
            # there instead of silently reading as "legacy" here).
            rho_advance = model.rho_advance
            kappa_sigma = float(alm.get("kappa_sigma", 2.0))
            eps = float(alm.get("eps0", 1.0))
            beta_eps = float(alm.get("beta_eps", 0.5))
            eps_min = float(alm.get("eps_min", 1e-4))
            eps_residual_scale = float(alm.get("eps_residual_scale", 0.1))
            kkt_tol = float(alm.get("kkt_tol", 1e-3))
            s_fc_tol = float(alm.get("s_fc_tol", 0.088))
            rho = float(rho0)
            rho_frozen = False
            parity_released = False
            ov_o0 = None
            sigma = float(sigma0)
            nu_capped = False
            nu_capped_streak = 0
            nu_ever_capped = False
            sigma_capped = False
            sigma_upgrades = 0
            rho_upgrades = 0
            split_prev = None
            feas_prev = None
            feas_ref = None
            stuck_streak = 0
            history = []
            invariant_violations = []
            best_metric = [None]
            best_pos = [None]
            divergence_list = []
            overflow_list = [1.0]
            kkt_declared = False
            exit_reason = "budget"
            # S3: rounds spent in phase 2, counted after the solve.  Stays 0 on
            # every default path (two_phase off never enters phase 2), and only
            # the phase-2 stop-arming OR-branch reads it.
            phase2_outer_count = 0
            # S2's flag, bound here rather than only in the switch block.  Both
            # readers are behind `in_tail_phase2(model)`, which cannot be true
            # before the switch block has assigned False, so this changes no
            # behaviour -- it just removes an UnboundLocalError that any future
            # unguarded read would hit.
            phase2_stop_armed = False
            tail_force_mid_done = False
            tail_force_mid_outer = 10 if outer_rounds > 10 else outer_rounds // 2
            phase1_snapshot = None
            finish_used = 0
            finish_plateau = 0
            finish_prev_hpwl = None
            finish_best = None
            finish_rollback = 0
            r1_enter = float("nan")
            enter_outer = -1
            outer_wall0 = None

            if model.stop_rule == "wa":
                prev_hpwl = float("inf")
            if eplace:
                model.eplace_mu_iter = 0
                model.eplace_prev_hpwl = None
                model.eplace_rho_end = rho_end
                if getattr(model, "den_pace_rule", "off") != "off":
                    model.den_pace_latched = False
                    model.den_pace_n_holds = 0
                    model.den_pace_last_r = None
                    model.den_pace_nonfinite_logged = False
            pos = self.pos[0]
            gp_iter = [0]
            gp_plot_interval = int(getattr(params, 'gp_plot_interval', 0) or 0)
            gp_plot_scope = str(getattr(params, 'gp_plot_scope', 'inner') or 'inner')
            if params.plot_flag and gp_plot_interval > 0:
                self.plot(params, placedb, gp_iter[0],
                          pos.data.clone().cpu().numpy())
            if model.p7_log:
                p7_prev_outer = -1
            collapse_diag_enabled = bool(
                model.wl_dual == "none" and model.collapse_diag)
            collapse_diag_last_outer = None
            collapse_diag_last_rho = None
            collapse_diag_last_logged = None
            moreau_precond_diag_enabled = bool(
                model.collapse_diag and model.eplace_precond == "moreau")
            moreau_precond_diag_last_outer = None
            moreau_precond_diag_last_logged = None
            for outer in range(outer_rounds):
                if wl_dual_finisher_on(model):
                    outer_wall0 = time.time()
                if model.p7_log:
                    if p7_prev_outer >= 0:
                        log_p7_outer(
                            model, pos, p7_hpwl_ops, gp_wall_start,
                            p7_prev_outer)
                    model._p7_eval_count = 0
                    model._p7_opt_evals = 0
                    p7_prev_outer = outer
                if not eplace:
                    model.refresh_cap_anchor(pos, outer=outer)
                    # R14 spec 2.6: mu for THIS round uses the PREVIOUS round's
                    # overflow (one-round lag; this round's is not known yet).
                    # outer 0 reads overflow_list[-1] == 1.0 => full dose.
                    if model.transport_mode != "legacy":
                        mu_k = model.mu_schedule(overflow_list[-1])
                        model.set_mu(mu_k)
                        logging.info(
                            "ALM transport outer %d mu=%g mu/mu0=%g ov_prev=%g" %
                            (outer, mu_k, mu_k / model.mu0 if model.mu0 else 0.0,
                             overflow_list[-1]))
                    # D25: theta for THIS round is annealed on the previous round's
                    # overflow (this round's is not known until after the solve);
                    # outer 0 uses ov = 1.0, i.e. full theta0.  identity => no-op.
                    theta_k = model.refresh_metric(overflow_list[-1])
                    if model.density_metric != "identity":
                        logging.info(
                            "ALM metric outer %d theta=%g radius=%d ov_prev=%g" %
                            (outer, theta_k, model.metric_radius_bins,
                             overflow_list[-1]))
                if (not eplace) and ((not rho_frozen) or (not keep_after_freeze)):
                    reset_nesterov_momentum(optimizer)
                L = self._lipschitz(model)
                logging.info("ALM outer %d L=%g unprecond 1/L=%g lr=%g" %
                             (outer, L, 1.0 / L, float(optimizer.param_groups[0]["lr"])))

                eps_used = float(eps)
                inner_steps_k = resolve_inner_steps(alm, outer, inner_steps)
                if in_wl_dual_finisher(model):
                    inner_steps_k = max(1, int(model.finish_inner))
                object.__setattr__(model, "_current_outer", outer)
                if getattr(model, 'mu_update_cap_per_outer', 0) > 0:
                    model.eplace_mu_iter = 0
                # F1 / F3(c/d): both arms; exactly one set_tail_overflow here.
                schedule_tail_for_outer(model, outer, float(overflow_list[-1]))
                schedule_span_floor_for_outer(
                    model, outer, float(overflow_list[-1]), pos)
                # Phase 4 F1: rebuild FLUTE trees for STWL nets (CPU, per outer).
                if getattr(model, 'stwl_mode', 'off') != 'off':
                    model.rebuild_stwl(pos)
                if model.wl_dual == "none":
                    if model.p7_log:
                        _p7_c0 = optimizer.param_groups[0]["obj_eval_count"]
                    optimizer.step()
                    if model.p7_log:
                        model._p7_opt_evals += optimizer.param_groups[0]["obj_eval_count"] - _p7_c0
                    obj_i = grad_i = None
                    phi_trace = []
                    inner_used = 1
                    map_end = None
                    inner_converged = False
                else:
                    obj_i, grad_i, phi_trace, inner_used, map_end = self._inner_solve(
                        pos, model, optimizer, placedb, eps_used, inner_steps_k,
                        params=params, gp_iter_ref=gp_iter,
                        gp_plot_interval=gp_plot_interval,
                        gp_plot_scope=gp_plot_scope,
                        trace_outer=(outer if outer < getattr(
                            model, 'inner_trace_rounds', 0) else -1))
                    inner_converged = ((inner_used < inner_steps_k)
                                       or (map_end <= eps_used))
                    logging.info(
                        "ALM inner-exit outer=%d used=%d map_end=%g eps=%g converged=%d" %
                        (outer, inner_used, map_end, eps_used,
                         int(inner_converged)))

                if params.plot_flag and gp_plot_interval > 0 and gp_plot_scope == "outer":
                    frame = outer + 1
                    if frame % gp_plot_interval == 0:
                        self.plot(params, placedb, frame,
                                  pos.data.clone().cpu().numpy())

                if eplace:
                    hpwl = float(self.op_collections.hpwl_op(pos))
                    overflow, max_den = model.overflow_metric(pos)
                    overflow_v = float(overflow.detach()) if torch.is_tensor(overflow) else float(overflow)
                    pace_hold = False
                    pace_r = None
                    if model.wl_dual == "none":
                        pace_hold, pace_r = update_eplace_density_weight_for_outer(
                            model, hpwl, overflow_v, outer, overflow_list)

                d = model.last_d
                g = model.last_g
                act = model.last_act
                collapse_stats = None
                if collapse_diag_enabled:
                    collapse_diag_last_outer = outer
                    collapse_diag_last_rho = rho
                    if outer % 25 == 0:
                        with torch.no_grad():
                            pin_pos = model.pin_pos_op(pos)
                            collapse_diag_stats = model.collapse_diag_stats(
                                pin_pos, d=d)
                        log_collapse_diag(
                            outer, rho, collapse_diag_stats)
                        collapse_diag_last_logged = outer
                if moreau_precond_diag_enabled:
                    moreau_precond_diag_last_outer = outer
                    if outer % 25 == 0:
                        log_moreau_precond(
                            outer, model.moreau_precond_diag_stats())
                        moreau_precond_diag_last_logged = outer
                if model.wl_dual == "none":
                    r_split = d
                else:
                    rho_pin = model.rho_pin()
                    if eplace:
                        # Must run before λ ← ρ⊙d; z uses the λ that produced last_d.
                        with torch.no_grad():
                            pin_pos = model.pin_pos_op(pos)
                            collapse_stats = model.collapse_frac_stats(pin_pos, d=d)
                    r_split = d - model.lam / rho_pin
                    hold_lam = False
                    if eplace and model.lambda_overflow_gate == "rising":
                        if len(overflow_list) >= 2:
                            ov_prev = float(overflow_list[-1])
                            hold_lam = overflow_v >= ov_prev
                            if hold_lam:
                                logging.info(
                                    "ALM eplace lam hold (overflow rising) "
                                    "ov_prev=%g ov=%g" % (ov_prev, overflow_v))
                    if not hold_lam:
                        model.lam = (rho_pin * d).clone()
                        masked = model.net_mask == 0
                        if bool(masked.any()):
                            counts = model.netpin_start[1:] - model.netpin_start[:-1]
                            pin_mask = torch.repeat_interleave(masked.to(d.dtype), counts)
                            pin_mask = torch.cat([pin_mask, pin_mask])
                            model.lam.mul_(1.0 - pin_mask)
                        # Phase 4 F1: zero λ for STWL pins (prereg §2 step 5)
                        _pm = getattr(model, '_stwl_pin_mask_gpu', None)
                        if _pm is not None:
                            model.lam[_pm.to(device=model.lam.device)] = 0.0
                    if model.tail_mode != "off":
                        model.assert_mu_one_gated_lambda_zero()

                if not eplace:
                    nu_max_t = torch.as_tensor(nu_max, dtype=act.dtype, device=act.device)
                    nu_capped = bool((act > nu_max_t).any())
                    nu_capped_streak = nu_capped_streak + 1 if nu_capped else 0
                    nu_ever_capped = nu_ever_capped or nu_capped
                    model.nu = torch.minimum(act, nu_max_t)
                    overflow, max_den = model.overflow_metric(pos)
                    overflow_v = float(overflow.detach()) if torch.is_tensor(overflow) else float(overflow)
                    hpwl = float(self.op_collections.hpwl_op(pos))
                    s_fc = model.s_fc()
                    # D22: zero-capacity mass is measured against the capacity the
                    # constraint actually reads, so anchored-to-zero bins are included.
                    cap_read = model.cap_eff if model.anchor_delta is not None else model.cap
                    zero_cap = float((cap_read <= 0).to(g.dtype).mul(torch.clamp(g, min=0)).sum() / max(model.A_mov, 1e-30))
                    anchor_l1, anchor_zero_bins = model.anchor_stats()
                    if model.wl_dual == "none":
                        eps_log = phi_log = "NA"
                    else:
                        eps_log = "%g" % eps
                        phi_log = "%g" % phi_trace[-1]
                    logging.info(
                        "ALM outer %d rho=%g sigma=%g eps=%s inner=%d Phi=%s HPWL=%g "
                        "overflow=%g S_fc=%g max[g]+=%g zero_cap_mass=%g nu_capped=%s%s" %
                        (outer, rho, sigma, eps_log, inner_used, phi_log, hpwl,
                         overflow_v, s_fc, float(torch.clamp(g, min=0).max()),
                         zero_cap, nu_capped,
                         tail_log_suffix(model, overflow_v)))
                    if getattr(model, "tsrf", None) is not None:
                        logging.info(tsrf.format_log(
                            model.tsrf, outer, overflow_v, "%g"))
                    if model.anchor_delta is not None:
                        logging.info(
                            "ALM anchor outer=%d delta_l1_over_A_mov=%g cap_eff_zero_bins=%d" %
                            (outer, anchor_l1, anchor_zero_bins))

                if model.wl_dual == "none":
                    r1 = r1_all = None
                else:
                    r1, r1_all = envelope_r1(model, r_split)
                    if r1_all is not None:
                        logging.debug("ALM tail r1_all=%g" % r1_all)
                if eplace:
                    e_val = 0.0 if model.last_e is None else float(model.last_e)
                    diag_outer = debug or (outer % 50 == 0)
                    t_bar_log = "%g" % (1.0 / float(model.rho_bar))
                    if diag_outer:
                        s_p50_log = "%g" % float(model.s_net.median())
                    else:
                        s_p50_log = "NA"
                    # R17-D1 diagnostic: never enters backward, only appended on
                    # non-default precond arms so the default line stays byte-identical.
                    precond_suffix = ""
                    if (model.eplace_precond != "rho_scaled"
                            and model.last_precond is not None):
                        if diag_outer:
                            pc = model.last_precond
                            precond_suffix = (
                                " precond=[%g,%g,%g]" %
                                (float(pc.min()), float(pc.median()), float(pc.max())))
                        else:
                            precond_suffix = " precond=NA"
                    pace_suffix = ""
                    if getattr(model, "den_pace_rule", "off") != "off":
                        r_log = float("nan") if pace_r is None else pace_r
                        pace_suffix = " pace=%s r=%.4f holds=%d" % (
                            "hold" if pace_hold else "adv", r_log,
                            model.den_pace_n_holds)
                    if model.wl_dual == "none":
                        e_log = r1_log = phi_log = collapse_log = "NA"
                    else:
                        e_log = "%g" % e_val
                        r1_log = "%g" % r1
                        phi_log = "%g" % phi_trace[-1]
                        collapse_log = "%g" % float(
                            collapse_stats["collapse_frac"])
                    logging.info(
                        "ALM outer %d rho=%g density_weight=%g E=%s HPWL=%g "
                        "overflow=%g r1=%s inner=%d Phi=%s "
                        "collapse_frac=%s t_bar=%s s_p50=%s%s%s%s" %
                        (outer, rho, float(model.density_weight), e_log, hpwl,
                         overflow_v, r1_log, inner_used, phi_log,
                         collapse_log, t_bar_log, s_p50_log,
                         precond_suffix,
                         tail_log_suffix(model, overflow_v),
                         pace_suffix))
                    if wl_dual_finisher_on(model):
                        r1_max_log, r1_rms_log = PlaceObjALM.last_d_r1_stats(d)
                        if model.wl_dual == "none":
                            lam_norm_log = 0.0
                        else:
                            lam_norm_log = float(model.lam.norm())
                        if collapse_stats is not None:
                            cfrac_log = "%g" % float(
                                collapse_stats["collapse_frac"])
                        else:
                            cfrac_log = "NA"
                        gp_s = (time.time() - outer_wall0
                                if outer_wall0 is not None else float("nan"))
                        logging.info(
                            "ALM wl-dual outer=%d phase=%d wl_dual=%s HPWL=%g "
                            "overflow=%g r1_max=%g r1_rms=%g collapse_frac=%s "
                            "t_bar=%s rho=%g density_weight=%g inner_used=%d "
                            "lam_norm=%g gp_s=%.4f rollback=%d" %
                            (outer, int(getattr(model, "wl_dual_phase", 1)),
                             model.wl_dual, hpwl, overflow_v,
                             r1_max_log, r1_rms_log, cfrac_log, t_bar_log,
                             rho, float(model.density_weight), inner_used,
                             lam_norm_log, gp_s, finish_rollback))
                    if getattr(model, "tsrf", None) is not None:
                        logging.info(tsrf.format_log(
                            model.tsrf, outer, overflow_v, "%g"))
                    if model.wl_dual != "none":
                        self._log_massdiag(
                            model, pos, rho_pin, d, collapse_stats)
                    if model.rho_net_scale_anneal != "off":
                        # R19: p and the effective s_e spread in force during
                        # THIS round's solve (rho advances further down).
                        # Only the annealing arm emits it.
                        if diag_outer:
                            s_act = model.s_net[model.net_mask != 0].to(
                                dtype=torch.float64)
                            sq = torch.quantile(
                                s_act,
                                torch.tensor([0.5, 0.9], dtype=torch.float64,
                                             device=s_act.device))
                            anneal_stats = ("%g" % float(sq[0]),
                                            "%g" % float(sq[1]),
                                            "%g" % float(model.s_net.max()))
                        else:
                            anneal_stats = ("NA", "NA", "NA")
                        logging.info(
                            "ALM eplace degree anneal outer=%d p=%g s_p50=%s "
                            "s_p90=%s s_max=%s rho=%g" %
                            ((outer, model.rho_anneal_p) + anneal_stats + (rho,)))
                    residuals = ({"r1": r1, "r2": 0.0, "r3": 0.0, "r4": 0.0}
                                 if model.wl_dual != "none" else "NA")
                    kkt_declared = False
                    semantic_ok = overflow_v <= float(params.stop_overflow)
                    if model.stop_rule == "wa":
                        semantic_ok = alm_stop_ok(
                            model.stop_rule, overflow_v,
                            float(params.stop_overflow), hpwl, prev_hpwl)
                        prev_hpwl = hpwl
                    s_fc = 0.0
                else:
                    if model.wl_dual == "none":
                        residuals = "NA"
                        kkt_declared = False
                    else:
                        alpha = float(optimizer.param_groups[0]["lr"])
                        mapping = self._gradient_mapping(
                            pos, grad_i, alpha, placedb)
                        bin_area = model.bin_area
                        C_ref = max(
                            abs(phi_trace[-1]),
                            sigma0 * bin_area * bin_area, 1e-30)
                        grad_wl_inf = model.wirelength_grad_inf(pos)
                        F_ref = max(
                            grad_wl_inf,
                            sigma0 * bin_area *
                            (model.A_mov / max(model.r, 1e-30)), 1e-30)
                        residuals = {
                            "r1": r1,
                            "r2": s_fc,
                            "r3": float((model.nu * g).abs().max()) / C_ref,
                            "r4": float(mapping.abs().max()) / F_ref,
                        }
                        kkt_ok = (
                            residuals["r1"] <= kkt_tol
                            and residuals["r2"] <= s_fc_tol
                            and residuals["r3"] <= kkt_tol
                            and residuals["r4"] <= kkt_tol)
                        kkt_declared = bool(kkt_ok and not nu_capped)
                        if nu_capped:
                            kkt_declared = False
                    semantic_ok = (overflow_v <= float(params.stop_overflow)
                                   and s_fc <= s_fc_tol)

                assert_tail_overflow_once_this_outer(model)
                if model.tail_mode != "off":
                    do_force = (outer == 0)
                    if (not do_force) and (not tail_force_mid_done):
                        if outer == tail_force_mid_outer:
                            do_force = True
                    if do_force:
                        stats = model.per_net_side_force_identity(pos)
                        log_tail_force_check(outer, stats)
                        if outer != 0:
                            tail_force_mid_done = True

                cur_metric = EvalMetrics.EvalMetrics(iteration)
                if model.wl_dual != "none":
                    cur_metric.objective = torch.tensor(phi_trace[-1])
                cur_metric.hpwl = torch.tensor(hpwl)
                cur_metric.overflow = torch.tensor([overflow_v])
                cur_metric.max_density = max_den.detach().cpu() if torch.is_tensor(max_den) else torch.tensor([float(max_den)])
                all_metrics.append(cur_metric)
                if best_metric[0] is None or best_metric[0].overflow[-1] > cur_metric.overflow[-1]:
                    best_metric[0] = cur_metric
                    if best_pos[0] is None:
                        best_pos[0] = pos.data.clone()
                    else:
                        best_pos[0].data.copy_(pos.data)

                divergence_list.append([hpwl, overflow_v])
                overflow_list.append(overflow_v)
                if self._check_divergence(divergence_list, best_metric, params,
                                          phase2=in_tail_phase2(model)):
                    logging.warning("ALM divergence: rollback to best_pos")
                    if best_pos[0] is not None:
                        pos.data.copy_(best_pos[0].data)
                    if getattr(model, "tsrf", None) is not None:
                        model.tsrf.n_rollbacks += 1
                    if debug:
                        raise RuntimeError("ALM divergence in debug mode")
                    if in_tail_phase2(model):
                        # S3: phase 2 is a finisher, not a fresh run -- there is
                        # no later schedule stage that could recover the point
                        # the guard just rolled back to.  S2 rolled back and
                        # kept going, which produced 25 consecutive
                        # rollback-and-blow-up rounds (o55-o79) that spent the
                        # whole budget re-diverging from the same best_pos.
                        # Rolling back and STOPPING returns that same point,
                        # which is the best phase 2 ever held, and costs
                        # nothing.  Default path (two_phase off) never gets
                        # here: phase2 is False, so the guard's window and the
                        # no-break behaviour are both bit-for-bit S2's.
                        #
                        # The rollback moved pos but all_metrics still ends on
                        # the DIVERGENT round, so the last metric would describe
                        # a placement that no longer exists -- misleading with
                        # legalize_flag=0 (nothing appends after this) and a
                        # distorted GP hand-off with legalize_flag=1.  Record
                        # the metric that does describe what pos now holds; this
                        # is upstream's own remedy for the same situation
                        # (NonLinearPlace.py:820-826, "in case of divergence,
                        # use the best metric" -> all_metrics.append([best_metric])).
                        # best_metric[0] and best_pos[0] are written together
                        # (:679-687), so appending it keeps the invariant
                        # "all_metrics[-1] describes the returned pos" -- and if
                        # there was no best_pos to roll back to, nothing is
                        # appended and the invariant holds for the divergent
                        # point instead.  all_metrics is a flat list that only
                        # ever grows and whose only consumer indexes it by
                        # len() (Placer.py:113), so a repeated entry breaks no
                        # positional assumption.
                        if best_pos[0] is not None:
                            all_metrics.append(best_metric[0])
                            logging.info(
                                "ALM divergence exit returns best_pos: "
                                "HPWL=%g overflow=%g" %
                                (float(best_metric[0].hpwl),
                                 float(best_metric[0].overflow[-1])))
                        exit_reason = "divergence"
                        logging.info(
                            "ALM stop: %s outer=%d HPWL=%g overflow=%g" %
                            (exit_reason, outer, hpwl, overflow_v))
                        break

                if model.wl_dual != "none":
                    history.append({
                        "outer": outer, "rho": rho, "sigma": sigma, "eps": eps,
                        "r1": residuals["r1"], "r3": residuals["r3"],
                        "r4": residuals["r4"], "s_fc": s_fc,
                    })
                    inv = self._check_invariants(
                        model, phi_trace, history, rho, rho0, rho_end, nu_max,
                        not nu_ever_capped, kkt_tol, s_fc_tol)
                    invariant_violations.extend(inv)
                    if inv:
                        logging.warning(
                            "ALM invariant violations (%d): %s" %
                            (len(inv), inv[:8]))
                        if debug:
                            raise RuntimeError(
                                "ALM invariant violated: %s" % inv)

                if not rho_frozen:
                    if getattr(model, "rho_held", False):
                        logging.info(
                            "ALM wl-dual finisher hold rho outer=%d rho=%g t=%g"
                            % (outer, rho, 1.0 / max(float(rho), 1e-30)))
                    elif eplace and model.rho_overflow_gate == "ov":
                        # Progress variable is overflow, not outer count.
                        # ov0 freezes on the first measured overflow.
                        if ov_o0 is None:
                            ov_o0 = float(overflow_v)
                        target, p_ov = model.rho_from_overflow_progress(
                            overflow_v, ov_o0, float(params.stop_overflow),
                            rho0, rho_ov_map_end)
                        new_rho = min(max(float(target), rho), float(rho_end))
                        if new_rho > rho:
                            rho_upgrades += 1
                        rho = float(new_rho)
                        if rho >= rho_end * (1.0 - 1e-12):
                            rho = float(rho_end)
                            rho_frozen = True
                        model.set_rho_bar(rho)
                        logging.info(
                            "ALM eplace rho ov-progress ov=%g ov0=%g p=%g "
                            "rho=%g" %
                            (overflow_v, ov_o0, p_ov, rho))
                    elif eplace and model.rho_overflow_gate == "delta":
                        if ov_o0 is None:
                            ov_o0 = float(overflow_v)
                        W = float(hpwl)
                        delta_end = float(alm.get("delta_gap", 0.01))
                        new_rho, p_dv, delta_v, t_inv = \
                            model.rho_from_delta_invariant(
                                overflow_v, ov_o0,
                                float(params.stop_overflow),
                                hpwl, hpwl0, n_eff,
                                rho, rho0, rho_end, kappa_rho, delta_end)
                        if new_rho > rho:
                            rho_upgrades += 1
                        rho = float(new_rho)
                        if rho >= rho_end * (1.0 - 1e-12):
                            rho = float(rho_end)
                            rho_frozen = True
                        model.set_rho_bar(rho)
                        logging.info(
                            "ALM eplace rho delta-progress ov=%g ov0=%g "
                            "p=%g delta=%g W=%g t_inv=%g rho=%g" %
                            (overflow_v, ov_o0, p_dv, delta_v, W, t_inv, rho))
                    elif eplace and model.rho_overflow_gate in ("gamma", "gamma_inner"):
                        new_rho, t = model.rho_from_wa_gamma(
                            overflow_v, rho_end, params.gamma)
                        if new_rho > rho:
                            rho_upgrades += 1
                        rho = float(new_rho)
                        model.set_rho_bar(rho)
                        logging.info(
                            "ALM eplace rho gamma ov=%g t=%g rho=%g" %
                            (overflow_v, t, rho))
                    else:
                        hold_rho = False
                        if eplace and model.rho_overflow_gate == "parity":
                            if ov_o0 is None:
                                ov_o0 = float(overflow_v)
                            if not parity_released:
                                ov_hist = overflow_list[1:]
                                if model.rho_parity_should_release(ov_hist, ov_o0):
                                    parity_released = True
                                    logging.info(
                                        "ALM eplace rho parity release outer=%d "
                                        "ov=%g ov0=%g HPWL=%g rho=%g" %
                                        (outer, overflow_v, ov_o0, hpwl, rho))
                                else:
                                    hold_rho = True
                                    logging.info(
                                        "ALM eplace rho parity hold ov=%g "
                                        "ov0=%g rho=%g" %
                                        (overflow_v, ov_o0, rho))
                        if ((not hold_rho) and eplace
                                and model.rho_overflow_gate in ("rising", "parity")):
                            if len(overflow_list) >= 2:
                                ov_prev = float(overflow_list[-2])
                                hold_rho = overflow_v >= ov_prev
                                if hold_rho:
                                    logging.info(
                                        "ALM eplace rho hold (overflow rising) "
                                        "ov_prev=%g ov=%g rho=%g" %
                                        (ov_prev, overflow_v, rho))
                        if hold_rho:
                            factor = 1.0
                        elif rho_advance == "algencan":
                            # R18-B: tex:714-717.  The residual test is the only
                            # thing that decides, so the :526 inner-budget branch
                            # is skipped (spending the budget is not evidence
                            # about the residual), and the "good" branch is a
                            # TRUE hold rather than legacy's sqrt(kappa_rho).
                            r_now = float(r_split.abs().max())
                            factor, thr = algencan_rho_factor(
                                r_now, split_prev, theta, kappa_rho_max)
                            if model.wl_dual == "none":
                                logging.info(
                                    "ALM rho algencan factor=%g "
                                    "r_split=NA thr=NA" % factor)
                            else:
                                logging.info(
                                    "ALM rho algencan factor=%g r_split=%g thr=%g" %
                                    (factor, r_now, thr))
                        elif inner_used >= inner_steps_k and overflow_v <= 4.0 * float(params.stop_overflow):
                            # D19: legacy parks rho here forever once eps is unreachable
                            # (inner always spends its budget), so rho_end is never met
                            # and rho_frozen stays False. v2 keeps advancing slowly.
                            factor = (math.sqrt(kappa_rho)
                                      if rho_advance == "v2"
                                      else 1.0)
                        elif split_prev is None:
                            factor = kappa_rho
                        elif float(r_split.abs().max()) > theta * split_prev:
                            factor = max(kappa_rho, min(kappa_rho * kappa_rho, kappa_rho_max))
                        else:
                            factor = math.sqrt(kappa_rho)
                        new_rho = min(rho * factor, rho_end)
                        if new_rho > rho:
                            rho_upgrades += 1
                        rho = new_rho
                        if rho >= rho_end * (1.0 - 1e-12):
                            rho = float(rho_end)
                            rho_frozen = True
                        model.set_rho_bar(rho)
                split_prev = float(r_split.abs().max())

                if not eplace:
                    feas_l1 = float(torch.clamp(g, min=0).sum())
                    feas_floor = max(s_fc_tol * model.A_mov, 64.0 * float(torch.finfo(g.dtype).eps) * model.A_mov)
                    feasible_enough = feas_l1 <= feas_floor
                    stalled = (feas_prev is not None and not feasible_enough
                               and feas_l1 > theta * feas_prev)
                    if rho_frozen and (not feasible_enough) and overflow_v > float(params.stop_overflow):
                        stalled = True
                    cap_persistent = nu_capped_streak >= 2
                    if alm.get("sigma_trigger", "legacy") == "v2":
                        tau_sigma = float(alm.get("tau_sigma", 0.75))
                        sigma_stuck_rounds = int(alm.get("sigma_stuck_rounds", 3))
                        if feas_ref is None:
                            feas_ref = feas_l1
                        if inner_converged:
                            stuck_streak = 0
                            sigma_test_round = True
                        else:
                            stuck_streak += 1
                            sigma_test_round = stuck_streak >= sigma_stuck_rounds
                            if sigma_test_round:
                                stuck_streak = 0
                        if sigma_test_round:
                            if (not feasible_enough) and feas_l1 > tau_sigma * feas_ref:
                                if sigma < sigma_max * (1.0 - 1e-12):
                                    sigma = min(sigma * kappa_sigma, sigma_max)
                                    sigma_upgrades += 1
                                else:
                                    sigma = float(sigma_max)
                                    sigma_capped = True
                                model.set_sigma(sigma)
                            feas_ref = feas_l1
                    else:
                        if stalled or cap_persistent:
                            if sigma < sigma_max * (1.0 - 1e-12):
                                sigma = min(sigma * kappa_sigma, sigma_max)
                                sigma_upgrades += 1
                            else:
                                sigma = float(sigma_max)
                                sigma_capped = True
                            model.set_sigma(sigma)
                    feas_prev = feas_l1

                if (model.wl_dual != "none"
                        and ((not eplace)
                             or model.inner_eps_mode == "birgin")):
                    # R18-A: same recursion in both arms; "birgin" simply stops
                    # gating it on the PHR branch (BUG-1: under eplace the
                    # legacy gate left eps pinned at eps0 forever).
                    eps = max(
                        min(beta_eps * eps,
                            eps_residual_scale * float((rho_pin * r_split).abs().max())),
                        eps_min)

                if not eplace:
                    semantic_ok = (overflow_v <= float(params.stop_overflow)
                                   and s_fc <= s_fc_tol)
                if in_tail_phase2(model):
                    phase2_outer_count += 1
                    if not phase2_stop_armed:
                        # Re-melt witness: see the switch block.  Arming is
                        # tested before the stop gate in the same round, so a
                        # phase 2 that never re-melts can only end on budget --
                        # it can never hand back the point the switch was given.
                        if overflow_v > float(params.stop_overflow):
                            phase2_stop_armed = True
                            logging.info(
                                "ALM two-phase stop armed (re-melt witnessed) "
                                "outer=%d ov=%g rho=%g" %
                                (outer, overflow_v, rho))
                        elif phase2_outer_count >= max(1, ramp_rounds // 2):
                            # S3 OR-arm: the re-melt witness alone makes the
                            # budget the only possible exit for a finisher that
                            # melts gently enough to stay under stop_overflow
                            # -- exactly the regime the S3 eta_t is chosen for.
                            # Half the ramp is the maturity test: by then the
                            # schedule has done most of its work, so a point at
                            # or under the gate is phase 2's own, not the one it
                            # inherited.  Unreachable unless phase 2 is entered.
                            phase2_stop_armed = True
                            logging.info(
                                "ALM two-phase stop armed (finisher matured) "
                                "outer=%d ov=%g rho=%g" %
                                (outer, overflow_v, rho))
                if kkt_declared or semantic_ok:
                    if two_phase_on(model) and model.tail_phase == 1:
                        if wl_dual_finisher_on(model):
                            logging.info(
                                "ALM wl-dual finisher no-op "
                                "(tail_two_phase=on) outer=%d" % outer)
                        # S2: phase 1 has reached the standard stop test.  Do
                        # NOT stop -- drop the tail and re-run the whole ALM
                        # machine as if this placement were the initial one.
                        # Everything the solver carries has to be reset,
                        # because phase 2 is a different problem: its
                        # wirelength model, its force scale and its rho are
                        # not continuations of phase 1's.  Two orderings are
                        # load-bearing: the weight refresh must precede the
                        # lambda_den calibration (which measures the
                        # pure-Moreau force), and the rho reset must precede
                        # _lipschitz (which reads rho_bar).
                        rho_before = rho
                        model.enter_tail_phase2()
                        if float(getattr(model, "tail_phase2_eta_t",
                                         0.0)) > 0.0:
                            # S3: phase 2 does NOT replay the ctrl melt.  The
                            # ctrl t0 was calibrated on a spread-out initial
                            # placement; replaying it on the dense placement
                            # phase 1 hands over tears it apart (S2: ov 0.044
                            # -> 0.65 in one round).  Re-derive the whole
                            # homotopy exactly as the init block would have,
                            # had THIS placement been the initial one: the
                            # finisher eta_t for t0 and the current HPWL for
                            # t_end, with delta_gap and ramp_rounds unchanged.
                            # rho0/rho_end/kappa_rho are plain locals of
                            # __call__, so rebinding them here is all it takes
                            # for the ramp below, _check_invariants and the
                            # min(rho*factor, rho_end) cap to follow.
                            # eta_t_p2 == 0 skips this entirely and phase 2 is
                            # bit-for-bit S2.
                            t0, t_end, kappa_rho, rho0, rho_end = (
                                derive_rho_homotopy(
                                    model.tail_phase2_eta_t, model.bin_size,
                                    hpwl, n_eff,
                                    float(alm.get("delta_gap", 0.01)),
                                    ramp_rounds))
                            model.eplace_rho_end = rho_end
                            logging.info(
                                "ALM two-phase finisher schedule: t0=%g "
                                "t_end=%g K_ramp=%d kappa_rho=%g rho0=%g "
                                "rho_end=%g" %
                                (t0, t_end, ramp_rounds, kappa_rho, rho0,
                                 rho_end))
                            # "The switch state IS a new initial state": the
                            # init block pins the anneal endpoints here too,
                            # before the first set_rho_bar, so that phase 2's
                            # round 0 sits at p == 0 exactly (R19 contract,
                            # PlaceObjALM.py:1366-1367).  Without this the R19
                            # anneal would measure phase 2's progress against
                            # phase 1's endpoints.  The _rebuild_rho_net this
                            # triggers is dead work: set_rho_bar three lines
                            # down re-runs the identical rebuild before any
                            # reader, and _anneal_s_net always rebuilds s_net
                            # from the frozen base, so it cannot accumulate.
                            model.set_rho_homotopy(rho0, rho_end)
                        rho = float(rho0)
                        rho_frozen = False
                        model.set_rho_bar(rho)
                        model.lam = torch.zeros_like(model.lam)
                        model.eplace_mu_iter = 0
                        model.eplace_prev_hpwl = None
                        model.initialize_density_weight(pos)
                        reset_nesterov_momentum(optimizer)
                        L = self._lipschitz(model)
                        lr_est = model.estimate_initial_learning_rate(
                            pos, lr_hint)
                        lr_est = (float(lr_est) if torch.is_tensor(lr_est)
                                  else float(lr_est))
                        lr = float(min(lr_est, 1.0))
                        if not math.isfinite(lr) or lr <= 0:
                            lr = min(1.0, 1.0 / L)
                        optimizer.param_groups[0]["lr"] = lr
                        # Bookkeeping goes back to its pre-loop state so every
                        # overflow-history gate (lambda rising, rho rising,
                        # rho parity) sees phase 2's first round as a round 0.
                        # S2: phase 2 must not stop on the overflow it was
                        # handed.  A fresh run is born above stop_overflow and
                        # so is born "armed"; phase 2 inherits a placement that
                        # is already at/near the gate, so it arms the moment
                        # overflow first rises back above stop_overflow -- the
                        # same initial condition, witnessed rather than assumed.
                        # No new numeric parameter: the threshold IS
                        # stop_overflow.
                        phase2_stop_armed = False
                        # S3: the maturity counter measures phase 2's own
                        # rounds, so it starts at 0 here (this round is still
                        # phase 1 as far as the counter above is concerned).
                        phase2_outer_count = 0
                        split_prev = None
                        overflow_list = [1.0]
                        divergence_list = []
                        best_metric[0] = None
                        best_pos[0] = None
                        ov_o0 = None
                        parity_released = False
                        eps = float(alm.get("eps0", 1.0))
                        logging.info(
                            "ALM two-phase switch outer=%d ov=%g HPWL=%g "
                            "rho=%g->%g density_weight=%g lr=%g L=%g" %
                            (outer, overflow_v, hpwl, rho_before, rho,
                             float(model.density_weight), lr, L))
                        exit_reason = "budget"
                        iteration += 1
                        continue
                    if PlaceObjALM.should_enter_wl_dual_finisher(
                            model, semantic_ok):
                        # First overflow gate: snapshot and open λ.  Do not
                        # call enter_tail_phase2 -- that remelts ρ/t/μ.
                        phase1_snapshot = capture_placement_snapshot(
                            model, pos, optimizer, rho, hpwl, overflow_v)
                        r1_enter = float(phase1_snapshot["r1_max"])
                        enter_outer = outer
                        model.enter_wl_dual_finisher()
                        finish_used = 0
                        finish_plateau = 0
                        finish_prev_hpwl = hpwl
                        finish_best = None
                        finish_rollback = 0
                        logging.info(
                            "ALM wl-dual finisher enter outer=%d ov=%g "
                            "HPWL=%g rho=%g t=%g density_weight=%g "
                            "r1_enter=%g finish_outers=%d finish_inner=%d"
                            % (outer, overflow_v, hpwl, rho,
                               1.0 / max(float(rho), 1e-30),
                               float(model.density_weight), r1_enter,
                               int(model.finish_outers),
                               int(model.finish_inner)))
                        iteration += 1
                        continue
                    if in_tail_phase2(model) and not phase2_stop_armed:
                        # Phase 2 has not yet witnessed a re-melt, so this is
                        # still the placement the switch handed it.  Stopping
                        # here would return phase 1's point with none of
                        # phase 2's schedule applied.
                        logging.info(
                            "ALM two-phase stop hold (awaiting re-melt) "
                            "outer=%d ov=%g rho=%g" % (outer, overflow_v, rho))
                    elif in_wl_dual_finisher(model):
                        # Overflow is still at/under the gate.  Phase 2 has
                        # its own budget / r1 / plateau / abort stop below.
                        pass
                    else:
                        if (model.tail_mode != "off" and not tail_force_mid_done
                                and outer != 0 and 0.2 <= overflow_v <= 0.6):
                            stats = model.per_net_side_force_identity(pos)
                            log_tail_force_check(outer, stats)
                            tail_force_mid_done = True
                        exit_reason = "kkt" if kkt_declared else "overflow"
                        logging.info("ALM stop: %s residuals=%s" % (exit_reason, residuals))
                        break
                if in_wl_dual_finisher(model) and phase1_snapshot is not None:
                    r1_max_now, r1_rms_now = PlaceObjALM.last_d_r1_stats(
                        getattr(model, "last_d", None))
                    best_hpwl = (None if finish_best is None
                                 else float(finish_best["hpwl"]))
                    (action, reason, finish_used, finish_plateau,
                     finish_prev_hpwl, _best_hpwl, is_best) = (
                        PlaceObjALM.finisher_loop_step(
                            overflow_v, float(params.stop_overflow),
                            float(model.finish_ov_eps),
                            hpwl, finish_prev_hpwl, finish_plateau,
                            int(model.finish_hpwl_plateau),
                            r1_max_now, r1_enter, float(model.finish_r1_tol),
                            finish_used, int(model.finish_outers),
                            best_hpwl))
                    if is_best:
                        finish_best = capture_placement_snapshot(
                            model, pos, optimizer, rho, hpwl, overflow_v)
                    logging.info(
                        "ALM wl-dual finisher step outer=%d used=%d/%d "
                        "HPWL=%g overflow=%g r1_max=%g r1_rms=%g "
                        "r1_enter=%g plateau=%d action=%s reason=%s" %
                        (outer, finish_used, int(model.finish_outers),
                         hpwl, overflow_v, r1_max_now, r1_rms_now,
                         r1_enter, finish_plateau, action, reason or "NA"))
                    if action in ("rollback", "stop"):
                        rho, hpwl, overflow_v, finish_rollback, exit_reason = (
                            apply_finisher_exit(
                                model, pos, optimizer, phase1_snapshot,
                                finish_best, all_metrics, iteration, reason,
                                action == "rollback", finish_used,
                                enter_outer, r1_enter, max_den))
                        logging.info(
                            "ALM wl-dual finisher stop outer=%d reason=%s "
                            "rollback=%d HPWL=%g overflow=%g" %
                            (outer, exit_reason, finish_rollback, hpwl,
                             overflow_v))
                        break
                exit_reason = "budget"
                iteration += 1

            if (in_wl_dual_finisher(model) and phase1_snapshot is not None
                    and exit_reason == "budget"):
                rho, hpwl, overflow_v, finish_rollback, exit_reason = (
                    apply_finisher_exit(
                        model, pos, optimizer, phase1_snapshot, finish_best,
                        all_metrics, iteration, "finish_outer_budget",
                        False, finish_used, enter_outer, r1_enter,
                        max_den if "max_den" in locals() else None))

            if (collapse_diag_enabled
                    and collapse_diag_last_outer is not None
                    and collapse_diag_last_logged != collapse_diag_last_outer):
                with torch.no_grad():
                    pin_pos = model.pin_pos_op(pos)
                    collapse_diag_stats = model.collapse_diag_stats(
                        pin_pos, d=model.last_d)
                log_collapse_diag(
                    collapse_diag_last_outer, collapse_diag_last_rho,
                    collapse_diag_stats)

            if (moreau_precond_diag_enabled
                    and moreau_precond_diag_last_outer is not None
                    and moreau_precond_diag_last_logged !=
                    moreau_precond_diag_last_outer):
                log_moreau_precond(
                    moreau_precond_diag_last_outer,
                    model.moreau_precond_diag_stats())

            model.verify_static_pws_cache()
            if model.p7_log and p7_prev_outer >= 0:
                log_p7_outer(
                    model, pos, p7_hpwl_ops, gp_wall_start, p7_prev_outer)
            logging.info("ALM GP finished reason=%s upgrades rho/sigma=%d/%d" %
                         (exit_reason, rho_upgrades, sigma_upgrades))

        else:
            cur_metric = EvalMetrics.EvalMetrics(iteration)
            all_metrics.append(cur_metric)
            cur_metric.evaluate(placedb, {"hpwl": self.op_collections.hpwl_op}, self.pos[0])
            logging.info(cur_metric)

        if params.dump_global_place_solution_flag:
            self.dump(params, placedb, self.pos[0].cpu(), "%s.lg.pklz" % (params.design_name()))

        if params.plot_flag:
            self.plot(params, placedb, iteration, self.pos[0].data.clone().cpu().numpy())

        if params.legalize_flag:
            tt = time.time()
            self.pos[0].data.copy_(self.op_collections.legalize_op(self.pos[0]))
            logging.info("legalization takes %.3f seconds" % (time.time() - tt))
            cur_metric = EvalMetrics.EvalMetrics(iteration)
            all_metrics.append(cur_metric)
            cur_metric.evaluate(placedb, {"hpwl": self.op_collections.hpwl_op}, self.pos[0])
            if params.timing_opt_flag:
                logging.info("additional sta after legalization")
                timing_op = self.op_collections.timing_op
                if getattr(params, "timer_engine", "heterosta") == "heterosta":
                    time_unit = timing_op.time_unit()
                    timing_op(self.pos[0].data.clone())
                    cur_metric.wns, cur_metric.tns = timing_op.report_wns_tns()
                    cur_metric.tns /= (time_unit * 1e17)
                    cur_metric.wns /= (time_unit * 1e15)
                else:
                    time_unit = timing_op.timer.time_unit()
                    timing_op(self.pos[0].data.clone().cpu())
                    timing_op.timer.update_timing()
                    cur_metric.tns = timing_op.timer.report_tns_elw(split=1) / (time_unit * 1e17)
                    cur_metric.wns = timing_op.timer.report_wns(split=1) / (time_unit * 1e15)
                logging.info("tns : %f, wns: %f", cur_metric.tns, cur_metric.wns)
            logging.info(cur_metric)
            iteration += 1

        if params.plot_flag:
            self.plot(params, placedb, iteration, self.pos[0].data.clone().cpu().numpy())

        if params.dump_legalize_solution_flag:
            self.dump(params, placedb, self.pos[0].cpu(), "%s.dp.pklz" % (params.design_name()))

        if params.detailed_place_flag:
            tt = time.time()
            self.pos[0].data.copy_(self.op_collections.detailed_place_op(self.pos[0]))
            logging.info("detailed placement takes %.3f seconds" % (time.time() - tt))
            cur_metric = EvalMetrics.EvalMetrics(iteration)
            all_metrics.append(cur_metric)
            cur_metric.evaluate(placedb, {"hpwl": self.op_collections.hpwl_op}, self.pos[0])
            logging.info(cur_metric)
            iteration += 1

        cur_pos = self.pos[0].data.clone().cpu().numpy()
        placedb.apply(
            params,
            cur_pos[0:placedb.num_movable_nodes],
            cur_pos[placedb.num_nodes:placedb.num_nodes + placedb.num_movable_nodes],
        )
        if params.plot_flag:
            self.plot(params, placedb, iteration, self.pos[0].data.clone().cpu().numpy())
        return all_metrics

    def _log_massdiag(self, model, pos, rho_pin, d, collapse_stats):
        """R18 L0: per-outer mass diagnostic (pure logging, no state touched).

        ``|dW|1 = sum |rho_pin * d|`` reuses the d and rho_pin this outer round
        already produced, so it costs no extra solve.  The collapsed /
        uncollapsed split uses the very masks collapse_frac_stats built, so the
        two log lines always agree on what "collapsed" means; nets excluded
        from that predicate (masked, or degree < 2) land in neither bucket, so
        coll + uncoll <= |dW|1.
        """
        counts = (model.netpin_start[1:] - model.netpin_start[:-1]).to(
            dtype=torch.int64)
        with torch.no_grad():
            dw = (rho_pin * d).abs()
            valid = collapse_stats["valid"]
            coll_masks = collapse_stats["collapsed"]
            pin_coll = torch.cat([
                torch.repeat_interleave(m.to(dw.dtype), counts)
                for m in coll_masks])
            pin_uncoll = torch.cat([
                torch.repeat_interleave((valid & ~m).to(dw.dtype), counts)
                for m in coll_masks])
            dw_l1 = float(dw.sum())
            dw_coll = float((dw * pin_coll).sum())
            dw_uncoll = float((dw * pin_uncoll).sum())
        lamden_de1 = self._lamden_grad_l1(model, pos)
        logging.info(
            "ALM massdiag |dW|1=%g coll=%g uncoll=%g lamden_dE1=%g" %
            (dw_l1, dw_coll, dw_uncoll, lamden_de1))

    def _lamden_grad_l1(self, model, pos):
        """lambda_den * ||grad E(x)||_1, measured off to the side.

        The density forward/backward runs on a detached clone, so pos.grad, the
        Nesterov momentum state and the main graph are all untouched.  The
        electrostatic op is stateless after its first call (DCT plans and the
        fixed density map are built by then), uses no RNG, and with
        deterministic_flag=1 its kernels are order-fixed -- which is what keeps
        the R-0 byte-equivalence intact.
        """
        if getattr(model, "eplace_op", None) is None:
            return 0.0
        pos_e = pos.detach().clone().requires_grad_(True)
        energy = model.eplace_op(pos_e)
        if energy.numel() == 1:
            energy = energy.reshape(())
        energy.backward()
        grad_l1 = 0.0 if pos_e.grad is None else float(pos_e.grad.norm(p=1))
        return float(model.density_weight) * grad_l1

    def _lipschitz(self, model):
        pws_max = model.cached_pws_max()
        if model.density_model == "eplace":
            return max(float(model.rho_bar) * pws_max, 1e-12)
        nu_bar = max(float(model.nu.max()) if model.nu.numel() else 0.0,
                     float(model.sigma) * model.bin_area)
        l_den = float((float(model.sigma) * model.C1 + nu_bar * model.C2).max())
        return max(float(model.rho_bar) * pws_max + l_den, 1e-12)

    def _phi_slack(self, previous):
        return 1e-9 * max(abs(previous), 1e-30)

    def _inner_solve(self, pos, model, optimizer, placedb, eps, inner_steps,
                     params=None, gp_iter_ref=None, gp_plot_interval=0,
                     gp_plot_scope="inner", trace_outer=-1):
        """Nesterov step + MFISTA-style monotone accept (PHR). eplace: WA-style."""
        if model.density_model == "eplace":
            # R18-A: legacy hands the eplace solver no tolerance at all (R17
            # behaviour: no early exit); birgin hands it the live eps so it
            # stops on the same map_end<=eps test as the PHR arm (:733, :749).
            # R18-A2: until_eps additionally lifts the step ceiling to
            # inner_steps_max, so the budget stops being the binding exit.
            return self._inner_solve_eplace(
                pos, model, optimizer, placedb, inner_steps,
                eps=(eps if model.inner_eps_mode == "birgin" else None),
                steps_max=(model.inner_steps_max
                           if model.inner_budget_mode == "until_eps" else None),
                params=params, gp_iter_ref=gp_iter_ref,
                gp_plot_interval=gp_plot_interval,
                gp_plot_scope=gp_plot_scope,
                mu_cap=getattr(model, 'mu_update_cap_per_outer', 0),
                trace_outer=trace_outer)
        obj, grad = model.obj_and_grad_fn(pos)
        phi_trace = [float(obj.detach())]
        accepted_pos = pos.data.clone()
        accepted_obj, accepted_grad = obj, grad
        alpha = float(optimizer.param_groups[0]["lr"])
        used = 0
        map_end = float("inf")
        for _inner in range(inner_steps):
            used += 1
            if getattr(model, "p7_log", 0):
                _p7_c0 = optimizer.param_groups[0]["obj_eval_count"]
            optimizer.step()
            if getattr(model, "p7_log", 0):
                model._p7_opt_evals += optimizer.param_groups[0]["obj_eval_count"] - _p7_c0
            obj, grad = model.obj_and_grad_fn(pos)
            phi = float(obj.detach())
            accepted = phi <= phi_trace[-1] + self._phi_slack(phi_trace[-1])
            if not accepted:
                pos.data.copy_(accepted_pos)
                reset_nesterov_momentum(optimizer)
                step = alpha
                if optimizer.param_groups[0]["alpha_k"]:
                    step = float(optimizer.param_groups[0]["alpha_k"][0])
                if (not math.isfinite(step)) or step <= 0:
                    step = alpha
                z = (accepted_pos - step * accepted_grad.detach()).clone()
                self.op_collections.move_boundary_op(z)
                pos.data.copy_(z)
                obj, grad = model.obj_and_grad_fn(pos)
                phi = float(obj.detach())
                accepted = phi <= phi_trace[-1] + self._phi_slack(phi_trace[-1])
                if not accepted:
                    pos.data.copy_(accepted_pos)
                    accepted_obj, accepted_grad = model.obj_and_grad_fn(pos)
                    phi_trace.append(phi_trace[-1])
                    optimizer.param_groups[0]["lr"] = 0.5 * max(step, 1e-12)
                    alpha = float(optimizer.param_groups[0]["lr"])
                    mapping = self._gradient_mapping(
                        pos, accepted_grad, alpha, placedb)
                    map_end = float(mapping.abs().max())
                    if trace_outer >= 0:
                        dw = 0.0
                        logging.info(
                            "ALM inner-trace outer=%d step=%d phi=%.10g "
                            "map=%.6g dw=%.6g alpha=%.6g" %
                            (trace_outer, _inner, float(obj.detach()), map_end,
                             dw, alpha))
                    if map_end <= eps:
                        break
                    continue
            accepted_pos.copy_(pos.data)
            accepted_obj, accepted_grad = obj, grad
            phi_trace.append(phi)
            if optimizer.param_groups[0]["alpha_k"]:
                alpha = float(optimizer.param_groups[0]["alpha_k"][0])
            mapping = self._gradient_mapping(pos, accepted_grad, alpha, placedb)
            map_end = float(mapping.abs().max())
            if trace_outer >= 0:
                dw = 0.0
                logging.info(
                    "ALM inner-trace outer=%d step=%d phi=%.10g map=%.6g "
                    "dw=%.6g alpha=%.6g" %
                    (trace_outer, _inner, float(obj.detach()), map_end, dw,
                     alpha))
            if (params is not None and gp_iter_ref is not None and params.plot_flag
                    and gp_plot_interval > 0 and gp_plot_scope == "inner"):
                gp_iter_ref[0] += 1
                if gp_iter_ref[0] % gp_plot_interval == 0:
                    self.plot(params, placedb, gp_iter_ref[0],
                              pos.data.clone().cpu().numpy())
            if map_end <= eps:
                break
        pos.data.copy_(accepted_pos)
        return accepted_obj, accepted_grad, phi_trace, used, map_end

    def _inner_solve_eplace(self, pos, model, optimizer, placedb, inner_steps,
                            eps=None, steps_max=None, params=None,
                            gp_iter_ref=None, gp_plot_interval=0,
                            gp_plot_scope="inner", mu_cap=0, trace_outer=-1):
        """WA/ePlace inner loop: Nesterov only. No MFISTA, no lr halving.

        density_weight is updated every Nesterov step (interval<=0) or every
        N accepted steps, matching NonLinearPlace Lλ — not the PHR outer clock.

        ``eps=None`` (R18-A legacy) means no accuracy test at all, so the loop
        always spends its full budget.  A float turns on the ``map_end <= eps``
        early exit, symmetric with the PHR arm (:733, :749).

        ``steps_max=None`` (R18-A2 fixed) caps the loop at ``inner_steps``.  A
        value raises the ceiling to ``max(steps_max, inner_steps)``, so the
        accuracy test becomes the primary exit and the ceiling only a backstop.
        """
        obj, grad = model.obj_and_grad_fn(pos)
        phi_trace = [float(obj.detach())]
        used = 0
        map_end = float("inf")
        interval = max(int(model.eplace_weight_interval or 0), 1)
        budget = (int(inner_steps) if steps_max is None
                  else max(int(steps_max), int(inner_steps)))
        gamma_inner_active = (
            model.rho_overflow_gate == "gamma_inner"
            and params is not None
            and hasattr(model, "eplace_rho_end"))
        # S1 finding 1: the WA baseline retunes gamma on every Nesterov step,
        # while the S0/S1 tail retuned it once per outer, so the tail model saw
        # a gamma up to a whole outer stale.  "inner" restores the WA cadence.
        # Phase 1 only: phase 2 carries zero tail weight, so its gamma_tail is
        # dead and the extra overflow_metric would be pure cost.  mu
        # (set_tail_overflow) stays once per outer in both cadences, so the
        # F3(d) counter is untouched.  tail_phase cannot change inside an inner
        # solve, so this is resolved once.
        tail_gamma_inner = (
            getattr(model, "tail_mode", "off") != "off"
            and getattr(model, "tail_gamma_cadence", "outer") == "inner"
            and int(getattr(model, "tail_phase", 1)) == 1)
        _mu_cap_logged = False
        for _inner in range(budget):
            used += 1
            if getattr(model, "p7_log", 0):
                _p7_c0 = optimizer.param_groups[0]["obj_eval_count"]
            optimizer.step()
            if getattr(model, "p7_log", 0):
                model._p7_opt_evals += optimizer.param_groups[0]["obj_eval_count"] - _p7_c0
            if used % interval == 0 and not getattr(model, "mu_held", False):
                _do_mu_update = ((mu_cap == 0)
                                 or (model.eplace_mu_iter < mu_cap))
                hpwl = float(self.op_collections.hpwl_op(pos))
                if _do_mu_update and model.eplace_prev_hpwl is not None:
                    model.update_density_weight_hpwl(
                        hpwl, model.eplace_prev_hpwl, model.eplace_mu_iter)
                    model.eplace_mu_iter += 1
                if _do_mu_update:
                    model.eplace_prev_hpwl = hpwl
                if mu_cap > 0 and not _do_mu_update and not _mu_cap_logged:
                    logging.info("ALM mu-cap outer=%d updates=%d cap=%d" % (
                        getattr(model, '_current_outer', -1),
                        model.eplace_mu_iter, mu_cap))
                    _mu_cap_logged = True
            if gamma_inner_active:
                ov, _ = model.overflow_metric(pos)
                ov_f = float(ov.detach()) if torch.is_tensor(ov) else float(ov)
                new_rho, _t = model.rho_from_wa_gamma(
                    ov_f, model.eplace_rho_end, params.gamma)
                model.set_rho_bar(new_rho)
            if tail_gamma_inner:
                ov_t, _ = model.overflow_metric(pos)
                ov_t = (float(ov_t.detach()) if torch.is_tensor(ov_t)
                        else float(ov_t))
                model.set_gamma_tail(model.resolve_tail_gamma(ov_t))
            obj, grad = model.obj_and_grad_fn(pos)
            phi_trace.append(float(obj.detach()))
            alpha = float(optimizer.param_groups[0]["lr"])
            if optimizer.param_groups[0]["alpha_k"]:
                alpha = float(optimizer.param_groups[0]["alpha_k"][0])
            mapping = self._gradient_mapping(pos, grad, alpha, placedb)
            map_end = float(mapping.abs().max())
            if trace_outer >= 0:
                dw = (float(model.density_weight)
                      if hasattr(model, 'density_weight') else 0.0)
                logging.info(
                    "ALM inner-trace outer=%d step=%d phi=%.10g map=%.6g "
                    "dw=%.6g alpha=%.6g" %
                    (trace_outer, _inner, float(obj.detach()), map_end, dw,
                     alpha))
            if (params is not None and gp_iter_ref is not None and params.plot_flag
                    and gp_plot_interval > 0 and gp_plot_scope == "inner"):
                gp_iter_ref[0] += 1
                if gp_iter_ref[0] % gp_plot_interval == 0:
                    self.plot(params, placedb, gp_iter_ref[0],
                              pos.data.clone().cpu().numpy())
            if eps is not None and map_end <= eps:
                break
        return obj, grad, phi_trace, used, map_end

    def _gradient_mapping(self, pos, grad, alpha, placedb):
        if grad is None or alpha <= 0:
            return torch.zeros_like(pos)
        trial = (pos.detach() - alpha * grad.detach()).clone()
        self.op_collections.move_boundary_op(trial)
        return (pos.detach() - trial) / alpha

    def _check_divergence(self, x, best_metric, params, window=50,
                          threshold=0.05, phase2=False):
        # Upstream NonLinearPlace uses a fixed window=50, which WA fills over
        # hundreds of iterations. ALM outer_rounds default is 1600, so window=50
        # never filled and this guard was dead (Phase 2 P1-2). Scale to the
        # actual outer budget: min(50, max(outer_rounds // 2, 5)).
        #
        # R14 ruling 11 (F14): that derivation makes the guard's behaviour a
        # function of the OUTER BUDGET, so a truncated re-run of the same
        # trajectory gets a different window and can roll back where the main
        # run never did -- which invalidated the section 8.4 paired snapshots.
        # alm.divergence_window pins it explicitly; 0 keeps the legacy
        # derivation byte-for-byte.
        #
        # S3: phase 2 is a short finisher (tens of rounds, not hundreds), so a
        # window sized for the whole run cannot fire before the budget is gone
        # -- S2's phase 2 needed 40 rounds of history to notice a blow-up that
        # was visible within 5.  phase2 quarters the resolved window (floor 5),
        # which is the ONLY thing it changes; the ratio tests, the thresholds
        # and the explicit-key semantics are untouched.  phase2 defaults False,
        # so every default-path call resolves exactly the pre-S3 window.
        alm = _alm_cfg(params)
        outer_rounds = int(alm.get("outer_rounds", 1600))
        explicit = resolve_divergence_window(alm, outer_rounds)
        if explicit > 0:
            window = explicit
        else:
            window = min(int(window), max(outer_rounds // 2, 5))
        if phase2:
            window = max(5, window // 4)
        if len(x) < window or best_metric[0] is None:
            return False
        arr = np.array(x[-window:])
        overflow_mean = np.mean(arr[:, 1])
        overflow_diff = np.maximum(0, np.sign(arr[1:, 1] - arr[:-1, 1])).astype(np.float32)
        overflow_diff = np.sum(overflow_diff) / overflow_diff.shape[0]
        overflow_range = np.max(arr[:, 1]) - np.min(arr[:, 1])
        wl_mean = np.mean(arr[:, 0])
        wl_ratio = (wl_mean - best_metric[0].hpwl.item()) / best_metric[0].hpwl.item()
        overflow_ratio = (
            overflow_mean - max(params.stop_overflow, best_metric[0].overflow.item())
        ) / best_metric[0].overflow.item()
        if wl_ratio > threshold * 1.2:
            if (not params.routability_opt_flag) and overflow_ratio > threshold:
                logging.warning("Divergence detected: overflow increases too much (%g)" % overflow_ratio)
                return True
            if overflow_mean > 0 and overflow_range / overflow_mean < threshold:
                logging.warning("Divergence detected: overflow plateau")
                return True
            if overflow_diff > 0.6:
                logging.warning("Divergence detected: overflow fluctuate")
                return True
        return False

    def _check_invariants(self, model, phi_trace, history, rho, rho0, rho_end,
                          nu_max, trend_enabled, kkt_tol, s_fc_tol):
        violations = []
        lam = model.lam
        p = lam.numel() // 2
        counts = model.netpin_start[1:] - model.netpin_start[:-1]
        n_nets = int(counts.numel())
        net_of_pin = torch.repeat_interleave(
            torch.arange(n_nets, device=lam.device, dtype=torch.int64),
            counts.to(dtype=torch.int64))
        active = model.net_mask != 0
        weights = model.net_weights.to(dtype=lam.dtype, device=lam.device)
        ztol = max(1e-9, 32.0 * float(torch.finfo(lam.dtype).eps))
        for off, axis in ((0, "x"), (p, "y")):
            seg = lam[off:off + p]
            sums = torch.zeros(n_nets, dtype=lam.dtype, device=lam.device)
            sums.scatter_add_(0, net_of_pin, seg)
            absmax = torch.zeros(n_nets, dtype=lam.dtype, device=lam.device)
            absmax.scatter_reduce_(0, net_of_pin, seg.abs(), reduce="amax", include_self=True)
            scale = torch.maximum(weights, absmax).clamp(min=1e-30)
            bad = active & (sums.abs() > ztol * scale)
            n_bad = int(bad.sum())
            if n_bad:
                idx = int(bad.nonzero(as_tuple=False).view(-1)[0])
                violations.append(
                    "lam %s not zero-sum on %d nets e.g. net %d sum=%r" %
                    (axis, n_bad, idx, float(sums[idx])))
            nsq = torch.zeros(n_nets, dtype=lam.dtype, device=lam.device)
            nsq.scatter_add_(0, net_of_pin, seg * seg)
            bound = math.sqrt(2.0) * weights * (1.0 + 1e-6)
            bad_e6 = active & (nsq.sqrt() > bound)
            n_e6 = int(bad_e6.sum())
            if n_e6:
                violations.append("lam %s exceeds E6 on %d nets" % (axis, n_e6))
        if model.density_model != "eplace" and model.nu.numel():
            nu_eps = max(1e-9, 32.0 * float(torch.finfo(model.nu.dtype).eps))
            if float(model.nu.min()) < -nu_eps * max(abs(nu_max), 1e-30):
                violations.append("nu has a negative entry")
            if float(model.nu.max()) > nu_max * (1.0 + nu_eps):
                violations.append("nu exceeds nu_max")
        for index in range(1, len(phi_trace)):
            if model.density_model == "eplace":
                break
            if phi_trace[index] > phi_trace[index - 1] + 1e-9 * max(abs(phi_trace[index - 1]), 1e-30):
                violations.append("Phi_k increased at inner step %d" % index)
                break
        if (model.density_model != "eplace" and trend_enabled
                and len(history) >= 6):
            tolerances = {"r1": kkt_tol, "r3": kkt_tol, "r4": kkt_tol, "s_fc": s_fc_tol}
            for key in ("r1", "r3", "r4", "s_fc"):
                values = [float(entry[key]) for entry in history]
                window = max(1, len(values) // 3)
                early, late = min(values[:window]), min(values[-window:])
                allowance = max(early, tolerances.get(key, 0.0))
                if late > allowance * 1.001:
                    violations.append("%s does not trend down" % key)
        gamma_gate = (model.density_model == "eplace"
                      and model.rho_overflow_gate in ("gamma", "gamma_inner"))
        if not gamma_gate and rho0 > 0 and rho / rho0 > (rho_end / rho0) * (1.0 + 1e-9):
            violations.append("ramp ratio exceeds t0/t_end")
        return violations
