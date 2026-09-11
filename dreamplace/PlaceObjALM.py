##
# @file   PlaceObjALM.py
# @brief  ALM objective: Moreau envelope WL + ePlace electrostatic density
#         (default). PHR density remains available via alm.density_model=phr.
#

import hashlib
import logging
import math

import numpy as np
import torch
from torch import nn

import dreamplace.ops.moreau_range_wirelength.moreau_range_wirelength as moreau_range_wirelength
import dreamplace.ops.stwl_moreau.stwl_moreau as stwl_moreau_op
import dreamplace.ops.alm_tail_geometry.alm_tail_geometry as alm_tail_geometry
import dreamplace.ops.triangle_density.triangle_density as triangle_density
import dreamplace.ops.electric_potential.electric_overflow as electric_overflow
import dreamplace.ops.electric_potential.electric_constraint as electric_constraint
import dreamplace.ops.electric_potential.alm_slack_transport as alm_slack_transport
try:
    from dreamplace.wa_gamma_schedule import gamma_tail_from_overflow
except ImportError:
    from wa_gamma_schedule import gamma_tail_from_overflow
try:
    from dreamplace import tsrf
except ImportError:
    import tsrf


def _alm_cfg(params):
    return params.alm if isinstance(params.alm, dict) else dict(params.alm)


def validate_wl_dual_config(alm):
    """Validate wirelength dual mode. Default is dual-free (`none`)."""
    wl_dual = str(alm.get("wl_dual", "none"))
    if wl_dual not in ("alm", "none"):
        raise ValueError(
            "alm.wl_dual must be 'alm' or 'none', got %r" % (wl_dual,))
    if wl_dual == "alm":
        return wl_dual

    lambda_gate = str(alm.get("lambda_overflow_gate", "off"))
    if lambda_gate != "off":
        raise ValueError(
            "alm.wl_dual='none' requires alm.lambda_overflow_gate='off'; "
            "allowed value is 'off', got %r" % (lambda_gate,))
    rho_gate = str(alm.get("rho_overflow_gate", "off"))
    if rho_gate not in ("off", "ov", "delta", "gamma"):
        raise ValueError(
            "alm.wl_dual='none' allows alm.rho_overflow_gate only in "
            "{'off', 'ov', 'delta', 'gamma'}, got %r"
            % (rho_gate,))
    if str(alm.get("tail_gamma_cadence", "outer")) == "inner":
        raise ValueError(
            "alm.wl_dual='none' requires alm.tail_gamma_cadence='outer', "
            "got 'inner'")
    try:
        inner_steps = int(alm.get("inner_steps", 1))
    except (TypeError, ValueError):
        raise ValueError(
            "alm.inner_steps must be 1 when alm.wl_dual='none', got %r"
            % (alm.get("inner_steps"),))
    if inner_steps != 1:
        raise ValueError(
            "alm.inner_steps must be 1 when alm.wl_dual='none', got %r"
            % (alm.get("inner_steps", 1),))
    try:
        inner_steps_max = int(alm.get("inner_steps_max", inner_steps))
    except (TypeError, ValueError):
        raise ValueError(
            "alm.inner_steps_max must be 1 when alm.wl_dual='none', got %r"
            % (alm.get("inner_steps_max"),))
    if inner_steps_max != 1:
        raise ValueError(
            "alm.inner_steps_max must be 1 when alm.wl_dual='none', got %r"
            % (alm.get("inner_steps_max", inner_steps),))
    schedule = str(alm.get("inner_schedule", "const"))
    if schedule not in ("const", "two_phase"):
        raise ValueError(
            "alm.inner_schedule must be 'const' or 'two_phase', got %r"
            % (schedule,))
    if schedule == "two_phase":
        try:
            hi = int(alm.get("inner_steps_hi", inner_steps))
            lo = int(alm.get("inner_steps_lo", inner_steps))
        except (TypeError, ValueError):
            raise ValueError(
                "alm.inner_steps_hi/inner_steps_lo must both be 1 when "
                "alm.wl_dual='none', got hi=%r lo=%r"
                % (alm.get("inner_steps_hi", inner_steps),
                   alm.get("inner_steps_lo", inner_steps)))
        if hi != 1 or lo != 1:
            raise ValueError(
                "alm.inner_steps_hi/inner_steps_lo must both be 1 when "
                "alm.wl_dual='none', got hi=%r lo=%r" % (hi, lo))
    return wl_dual


def _finisher_on_off(alm, key, default):
    raw = alm.get(key, default)
    value = str(raw)
    if value not in ("off", "on"):
        raise ValueError("alm.%s must be 'off' or 'on', got %r" % (key, raw))
    return value


def _finisher_pos_int(alm, key, default):
    raw = alm.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(
            "alm.%s must be an int >= 1 (not bool), got %r" % (key, raw))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            "alm.%s must be an int >= 1, got %r" % (key, raw))
    if value < 1 or float(raw) != float(value):
        raise ValueError(
            "alm.%s must be an int >= 1, got %r" % (key, raw))
    return value


def validate_wl_dual_finisher_config(alm, wl_dual, density_model,
                                     tail_two_phase):
    """Validate the opt-in overflow-gate wl_dual finisher. Default is off."""
    mode = str(alm.get("wl_dual_finisher", "off"))
    if mode not in ("off", "on"):
        raise ValueError(
            "alm.wl_dual_finisher must be 'off' or 'on', got %r"
            % (alm.get("wl_dual_finisher"),))
    finish_outers = _finisher_pos_int(alm, "finish_outers", 30)
    finish_inner = _finisher_pos_int(alm, "finish_inner", 1)
    finish_hpwl_plateau = _finisher_pos_int(alm, "finish_hpwl_plateau", 3)
    try:
        finish_r1_tol = float(alm.get("finish_r1_tol", 0.3))
    except (TypeError, ValueError):
        raise ValueError(
            "alm.finish_r1_tol must be a finite float > 0, got %r"
            % (alm.get("finish_r1_tol"),))
    if not (math.isfinite(finish_r1_tol) and finish_r1_tol > 0.0):
        raise ValueError(
            "alm.finish_r1_tol must be a finite float > 0, got %r"
            % (alm.get("finish_r1_tol"),))
    finish_hold_rho = _finisher_on_off(alm, "finish_hold_rho", "on")
    finish_hold_mu = _finisher_on_off(alm, "finish_hold_mu", "on")
    finish_abort_if_worse = _finisher_on_off(alm, "finish_abort_if_worse", "on")
    try:
        finish_ov_eps = float(alm.get("finish_ov_eps", 0.005))
    except (TypeError, ValueError):
        raise ValueError(
            "alm.finish_ov_eps must be a finite float >= 0, got %r"
            % (alm.get("finish_ov_eps"),))
    if not (math.isfinite(finish_ov_eps) and finish_ov_eps >= 0.0):
        raise ValueError(
            "alm.finish_ov_eps must be a finite float >= 0, got %r"
            % (alm.get("finish_ov_eps"),))
    if mode == "on":
        if str(wl_dual) != "none":
            raise ValueError(
                "alm.wl_dual_finisher='on' requires alm.wl_dual='none' "
                "at startup (do not open λ from outer 0), got %r" % (wl_dual,))
        if str(density_model) != "eplace":
            raise ValueError(
                "alm.wl_dual_finisher='on' requires alm.density_model="
                "'eplace', got %r" % (density_model,))
        if str(tail_two_phase) == "on":
            raise ValueError(
                "alm.wl_dual_finisher='on' is mutually exclusive with "
                "alm.tail_two_phase='on'")
    return (mode, finish_outers, finish_inner, finish_r1_tol,
            finish_hold_rho, finish_hold_mu, finish_abort_if_worse,
            finish_hpwl_plateau, finish_ov_eps)


def last_d_r1_stats(d):
    """max|d| and RMS(d) from the cached prox residual. d=None -> nan."""
    if d is None or (not torch.is_tensor(d)) or int(d.numel()) == 0:
        if d is not None and torch.is_tensor(d) and int(d.numel()) == 0:
            return 0.0, 0.0
        return float("nan"), float("nan")
    x = d.detach()
    r1_max = float(x.abs().max())
    r1_rms = float(torch.sqrt(torch.mean(x.float() * x.float())))
    return r1_max, r1_rms


def finisher_stop_decision(overflow, stop_overflow, ov_eps,
                           plateau_streak, plateau_k,
                           r1_max, r1_enter, r1_tol,
                           finish_used, finish_outers):
    """Phase-2 stop policy. Does not apply abort_if_worse or write state.

    Returns (action, reason) with action in {'continue', 'stop', 'rollback'}.
    """
    if float(overflow) > float(stop_overflow) + float(ov_eps):
        return "rollback", "overflow_abort"
    if int(finish_used) >= int(finish_outers):
        return "stop", "finish_budget"
    r1_max_f = float(r1_max)
    r1_enter_f = float(r1_enter)
    if (math.isfinite(r1_max_f) and math.isfinite(r1_enter_f)
            and r1_enter_f > 0.0
            and r1_max_f <= float(r1_tol) * r1_enter_f
            and float(overflow) <= float(stop_overflow)):
        return "stop", "finish_r1"
    if int(plateau_streak) >= int(plateau_k):
        return "stop", "finish_hpwl_plateau"
    return "continue", ""


def finisher_loop_step(overflow, stop_overflow, ov_eps,
                       hpwl, prev_hpwl, plateau, plateau_k,
                       r1_max, r1_enter, r1_tol,
                       finish_used, finish_outers,
                       best_hpwl):
    """One Phase-2 bookkeeping step. Does not write solver state.

    Returns (action, reason, finish_used, plateau, prev_hpwl, best_hpwl,
    is_best).  is_best is True when this outer is overflow-legal and has
    the smallest HPWL seen in Phase 2 so far.
    """
    finish_used = int(finish_used) + 1
    hpwl_f = float(hpwl)
    is_best = False
    if float(overflow) <= float(stop_overflow):
        if best_hpwl is None or hpwl_f < float(best_hpwl):
            best_hpwl = hpwl_f
            is_best = True
    if prev_hpwl is None:
        new_plateau = 0
    elif hpwl_f >= float(prev_hpwl):
        new_plateau = int(plateau) + 1
    else:
        new_plateau = 0
    action, reason = finisher_stop_decision(
        overflow, stop_overflow, ov_eps,
        new_plateau, plateau_k,
        r1_max, r1_enter, r1_tol,
        finish_used, finish_outers)
    return (action, reason, finish_used, new_plateau, hpwl_f, best_hpwl,
            is_best)


def should_enter_wl_dual_finisher(model, semantic_ok):
    """True only at the first overflow gate of a dual-free Phase 1."""
    if not semantic_ok:
        return False
    if getattr(model, "wl_dual_finisher", "off") != "on":
        return False
    if getattr(model, "tail_two_phase", "off") == "on":
        return False
    if int(getattr(model, "wl_dual_phase", 1)) == 2:
        return False
    if getattr(model, "wl_dual", "none") != "none":
        return False
    return True


def validate_t_min_stop_rule_config(alm, t_min_rows, stop_rule):
    """Validate the narrowly-scoped Moreau-radius floor and WA stop rule."""
    density_model = str(alm.get("density_model", "eplace"))
    tail_two_phase = str(alm.get("tail_two_phase", "off"))

    if t_min_rows > 0.0:
        if density_model != "eplace":
            raise ValueError(
                "alm.t_min_rows>0 requires alm.density_model='eplace', got %r"
                % (density_model,))
        rho_overflow_gate = str(alm.get("rho_overflow_gate", "off"))
        if rho_overflow_gate != "gamma":
            raise ValueError(
                "alm.t_min_rows>0 requires alm.rho_overflow_gate='gamma', "
                "got %r" % (rho_overflow_gate,))
        rho_net_scale = str(alm.get("rho_net_scale", "off"))
        if rho_net_scale != "off":
            raise ValueError(
                "alm.t_min_rows>0 requires alm.rho_net_scale='off', got %r"
                % (rho_net_scale,))
        try:
            rho_mid_h = float(alm.get("rho_mid_h", 1.0))
        except (TypeError, ValueError):
            raise ValueError(
                "alm.t_min_rows>0 requires alm.rho_mid_h=1.0, got %r"
                % (alm.get("rho_mid_h"),))
        if rho_mid_h != 1.0:
            raise ValueError(
                "alm.t_min_rows>0 requires alm.rho_mid_h=1.0, got %r"
                % (alm.get("rho_mid_h"),))
        try:
            per_net_rho = int(alm.get("per_net_rho", 1))
        except (TypeError, ValueError):
            raise ValueError(
                "alm.t_min_rows>0 requires alm.per_net_rho=1, got %r"
                % (alm.get("per_net_rho"),))
        if per_net_rho != 1:
            raise ValueError(
                "alm.t_min_rows>0 requires alm.per_net_rho=1, got %r"
                % (alm.get("per_net_rho"),))
        if tail_two_phase == "on":
            raise ValueError(
                "alm.t_min_rows>0 requires alm.tail_two_phase != 'on', got %r"
                % (tail_two_phase,))

    if stop_rule == "wa":
        if density_model != "eplace":
            raise ValueError(
                "alm.stop_rule='wa' requires alm.density_model='eplace', got %r"
                % (density_model,))
        if tail_two_phase == "on":
            raise ValueError(
                "alm.stop_rule='wa' requires alm.tail_two_phase != 'on', got %r"
                % (tail_two_phase,))


def validate_den_pace_config(alm, params_stop_overflow, density_model,
                              wl_dual, inner_steps):
    """Validate the opt-in eplace density-multiplier pacing controller."""
    rule = str(alm.get("den_pace_rule", "off"))
    if rule not in ("off", "hold"):
        raise ValueError(
            "alm.den_pace_rule must be 'off' or 'hold', got %r"
            % (alm.get("den_pace_rule"),))
    try:
        log_q = float(alm.get("den_pace_log_q", 0.012))
    except (TypeError, ValueError):
        raise ValueError(
            "alm.den_pace_log_q must be a finite float > 0, got %r"
            % (alm.get("den_pace_log_q"),))
    if not (math.isfinite(log_q) and log_q > 0.0):
        raise ValueError(
            "alm.den_pace_log_q must be a finite float > 0, got %r"
            % (alm.get("den_pace_log_q"),))
    max_holds = alm.get("den_pace_max_holds", 60)
    if (isinstance(max_holds, bool) or not isinstance(max_holds, int)
            or max_holds < 0):
        raise ValueError(
            "alm.den_pace_max_holds must be a non-negative int (not bool), "
            "got %r" % (max_holds,))

    if rule == "off":
        return rule, 0.20, log_q, max_holds

    try:
        ov_start = float(alm.get("den_pace_ov_start", 0.20))
    except (TypeError, ValueError):
        raise ValueError(
            "alm.den_pace_ov_start must be a finite float satisfying "
            "0 < params.stop_overflow < alm.den_pace_ov_start <= 1.0, got %r"
            % (alm.get("den_pace_ov_start"),))
    try:
        stop_overflow = float(params_stop_overflow)
    except (TypeError, ValueError):
        raise ValueError(
            "alm.den_pace_rule='hold' requires a finite params.stop_overflow, "
            "got %r" % (params_stop_overflow,))
    if not (math.isfinite(ov_start) and math.isfinite(stop_overflow)
            and 0.0 < stop_overflow < ov_start <= 1.0):
        raise ValueError(
            "alm.den_pace_ov_start must be a finite float satisfying "
            "0 < params.stop_overflow < alm.den_pace_ov_start <= 1.0, "
            "got stop_overflow=%r ov_start=%r"
            % (params_stop_overflow, alm.get("den_pace_ov_start")))
    if density_model != "eplace":
        raise ValueError(
            "alm.den_pace_rule='hold' requires alm.density_model='eplace', "
            "got %r" % (density_model,))
    if wl_dual != "none":
        raise ValueError(
            "alm.den_pace_rule='hold' requires alm.wl_dual='none', "
            "got %r" % (wl_dual,))
    if inner_steps != 1:
        raise ValueError(
            "alm.den_pace_rule='hold' requires alm.inner_steps=1, got %r"
            % (inner_steps,))
    tail_two_phase = str(alm.get("tail_two_phase", "off"))
    if tail_two_phase == "on":
        raise ValueError(
            "alm.den_pace_rule='hold' requires alm.tail_two_phase != "
            "'on', got %r" % (tail_two_phase,))
    return rule, ov_start, log_q, max_holds


def validate_den_law_config(alm):
    """Validate the opt-in density-weight update law."""
    law = str(alm.get("den_law", "eplace"))
    if law not in ("eplace", "liao"):
        raise ValueError(
            "alm.den_law must be 'eplace' or 'liao', got %r"
            % (alm.get("den_law"),))
    return law


def validate_collapse_diag_config(alm):
    """Validate the opt-in dual-free collapse diagnostic switch."""
    value = alm.get("collapse_diag", 0)
    if isinstance(value, bool) or value not in (0, 1):
        raise ValueError(
            "alm.collapse_diag must be 0 or 1, got %r" % (value,))
    return int(value)


def tail_eq_slack(mu_w, side_mass, opposite_mass_on_side):
    """F3(b): the EXACT residual the ±μw side identity can carry at finite γ.

    For a net with pin coords x, a = softmax(x/γ), b = softmax(-x/γ) and side
    force g = μw(a - b), the max-side sum is

        Σ_{i∈max} g_i = μw (Σ_{i∈max} a_i - Σ_{i∈max} b_i) = μw (M - B)

    with M = side_mass (the softmax mass the max pins hold) and
    B = opposite_mass_on_side (what the REVERSED softmax puts on those same
    pins).  The identity targets μw, so the deviation is exactly

        |Σ g - μw| = μw |M - B - 1| = μw ((1 - M) + B)      (M ≤ 1, B ≥ 0)

    This is algebra, not a fudge factor: it is what the identity is worth at
    the measured concentration.  It matters because the sharpness gate admits
    nets at M ≥ 1 - 1e-3, and a 2-pin net there has B = 1 - M exactly, so its
    EXACT residual reaches 2(1 - sharp_thr) = 2e-3 -- twice a flat atol=1e-3.
    Callers add their own atol on top for floating-point noise, which is
    ~1e-8 here, four decades below that atol.

    A genuine wiring error (wrong weight split, mis-scaled μ, wrong γ fed to
    the op) moves the force by O(μw), i.e. ≥300x the largest tolerance this
    can return, so the hard-raise keeps its power.
    """
    return abs(float(mu_w)) * ((1.0 - float(side_mass))
                               + float(opposite_mass_on_side))


class PlaceObjALM(nn.Module):
    def __init__(self, params, placedb, data_collections, op_collections):
        super(PlaceObjALM, self).__init__()
        self.params = params
        self.placedb = placedb
        self.data_collections = data_collections
        self.op_collections = op_collections
        alm = _alm_cfg(params)
        self.alm = alm

        self.wl_dual = validate_wl_dual_config(alm)
        self.gamma_source = str(alm.get("gamma_source", "frozen_table"))
        if self.gamma_source not in ("frozen_table", "analytic"):
            raise ValueError(
                "alm.gamma_source must be 'frozen_table' or 'analytic', got %r"
                % (self.gamma_source,))
        try:
            self.gamma_t_scale = float(alm.get("gamma_t_scale", 1.0))
        except (TypeError, ValueError):
            raise ValueError(
                "alm.gamma_t_scale must be a finite float > 0, got %r"
                % (alm.get("gamma_t_scale"),))
        if not (math.isfinite(self.gamma_t_scale)
                and self.gamma_t_scale > 0.0):
            raise ValueError(
                "alm.gamma_t_scale must be a finite float > 0, got %r"
                % (alm.get("gamma_t_scale"),))
        try:
            self.t_min_rows = float(alm.get("t_min_rows", 0.0))
        except (TypeError, ValueError):
            raise ValueError(
                "alm.t_min_rows must be a finite float >= 0, got %r"
                % (alm.get("t_min_rows"),))
        if not (math.isfinite(self.t_min_rows)
                and self.t_min_rows >= 0.0):
            raise ValueError(
                "alm.t_min_rows must be a finite float >= 0, got %r"
                % (alm.get("t_min_rows"),))
        self.t_min_floor_logged = False
        self.stop_rule = str(alm.get("stop_rule", "first"))
        if self.stop_rule not in ("first", "wa"):
            raise ValueError(
                "alm.stop_rule must be 'first' or 'wa', got %r"
                % (alm.get("stop_rule"),))
        validate_t_min_stop_rule_config(
            alm, self.t_min_rows, self.stop_rule)
        _p7_log = alm.get("p7_log", 0)
        if _p7_log not in (0, 1):
            raise ValueError(
                "alm.p7_log must be 0 or 1, got %r" % (_p7_log,))
        self.p7_log = int(_p7_log)

        if alm.get("density_kernel", "footprint_triangle") != "footprint_triangle":
            raise ValueError(
                "alm.density_kernel must be 'footprint_triangle', got %r" %
                (alm.get("density_kernel"),))
        mode = alm.get("density_mode", "A")
        if mode in ("B", "C"):
            raise NotImplementedError(
                "density_mode %r is not implemented in Phase 2 "
                "(warmstart_overflow=%r is reserved for mode C)" %
                (mode, alm.get("warmstart_overflow")))
        if mode != "A":
            raise ValueError("alm.density_mode must be 'A', got %r" % (mode,))
        self.density_model = self._parse_density_model(alm)
        self.den_law = validate_den_law_config(alm)
        self.collapse_diag = validate_collapse_diag_config(alm)
        self.liao_density_d0 = None
        self.liao_density_a_prev = None
        self.eplace_op = None
        self.last_e = None
        self.eplace_weight_interval = int(alm.get("eplace_weight_interval", 0))
        if self.eplace_weight_interval < 0:
            raise ValueError(
                "alm.eplace_weight_interval must be >= 0, got %r"
                % (alm.get("eplace_weight_interval"),))
        # 0 = every Nesterov step (WA Lλ). N>0 = every N inner steps.
        if self.eplace_weight_interval != 0 and self.density_model != "eplace":
            raise ValueError(
                "alm.eplace_weight_interval>0 requires density_model='eplace'; "
                "got density_model=%r interval=%r"
                % (self.density_model, self.eplace_weight_interval))
        self.rho_overflow_gate = str(alm.get("rho_overflow_gate", "off"))
        if self.rho_overflow_gate not in (
                "off", "rising", "gamma", "gamma_inner", "parity", "ov", "delta"):
            raise ValueError(
                "alm.rho_overflow_gate must be 'off', 'rising', 'gamma', "
                "'gamma_inner', 'parity', 'ov', or 'delta', got %r"
                % (self.rho_overflow_gate,))
        if self.rho_overflow_gate != "off" and self.density_model != "eplace":
            raise ValueError(
                "alm.rho_overflow_gate=%r requires density_model='eplace'"
                % (self.rho_overflow_gate,))
        self.lambda_overflow_gate = str(alm.get("lambda_overflow_gate", "off"))
        if self.lambda_overflow_gate not in ("off", "rising"):
            raise ValueError(
                "alm.lambda_overflow_gate must be 'off' or 'rising', got %r"
                % (self.lambda_overflow_gate,))
        if self.lambda_overflow_gate != "off" and self.density_model != "eplace":
            raise ValueError(
                "alm.lambda_overflow_gate=%r requires density_model='eplace'"
                % (self.lambda_overflow_gate,))
        self.rho_net_scale = str(alm.get("rho_net_scale", "off"))
        if self.rho_net_scale not in ("off", "span", "degree"):
            raise ValueError(
                "alm.rho_net_scale must be 'off', 'span' or 'degree', got %r"
                % (self.rho_net_scale,))
        if self.rho_net_scale != "off" and self.density_model != "eplace":
            raise ValueError(
                "alm.rho_net_scale=%r requires density_model='eplace'"
                % (self.rho_net_scale,))
        if (self.rho_net_scale in ("span", "degree")
                and int(alm.get("per_net_rho", 1)) == 0):
            raise ValueError(
                "alm.rho_net_scale=%r requires per_net_rho!=0"
                % (self.rho_net_scale,))
        # R19: anneal the degree scale back to 1 along the rho homotopy.
        # "off" is the R18 behaviour (s_e frozen at b_e for the whole run).
        self.rho_net_scale_anneal = str(alm.get("rho_net_scale_anneal", "off"))
        if self.rho_net_scale_anneal not in ("off", "rho"):
            raise ValueError(
                "alm.rho_net_scale_anneal must be 'off' or 'rho', got %r"
                % (self.rho_net_scale_anneal,))
        if (self.rho_net_scale_anneal != "off"
                and self.rho_net_scale != "degree"):
            raise ValueError(
                "alm.rho_net_scale_anneal=%r requires rho_net_scale='degree'; "
                "got %r" % (self.rho_net_scale_anneal, self.rho_net_scale))
        clip = alm.get("rho_net_scale_clip", [0.2, 5.0])
        if not isinstance(clip, (list, tuple)) or len(clip) != 2:
            raise ValueError(
                "alm.rho_net_scale_clip must be a length-2 list or tuple, got %r"
                % (clip,))
        try:
            s_min = float(clip[0])
            s_max = float(clip[1])
        except (TypeError, ValueError):
            raise ValueError(
                "alm.rho_net_scale_clip must be a length-2 list or tuple, got %r"
                % (clip,))
        if not (math.isfinite(s_min) and math.isfinite(s_max)
                and s_min > 0.0 and s_max >= s_min):
            raise ValueError(
                "alm.rho_net_scale_clip must satisfy s_min>0 and s_max>=s_min, "
                "got %r" % (clip,))
        self.rho_net_scale_smin = s_min
        self.rho_net_scale_smax = s_max
        # P34-B: per-bucket rho multiplier for mid-degree nets.
        # Default h=1.0 = off (bit-equivalent).  h>0 and finite required.
        self.rho_mid_h = float(alm.get("rho_mid_h", 1.0))
        if not (math.isfinite(self.rho_mid_h) and self.rho_mid_h > 0.0):
            raise ValueError(
                "alm.rho_mid_h must be > 0 and finite, got %r"
                % (alm.get("rho_mid_h"),))
        _rho_mid_kmin = alm.get("rho_mid_kmin", 3)
        _rho_mid_kmax_b = alm.get("rho_mid_kmax", 5)
        if (isinstance(_rho_mid_kmin, bool) or not isinstance(_rho_mid_kmin, int)
                or _rho_mid_kmin < 2):
            raise ValueError(
                "alm.rho_mid_kmin must be an int >= 2 (not bool), got %r"
                % (_rho_mid_kmin,))
        if (isinstance(_rho_mid_kmax_b, bool)
                or not isinstance(_rho_mid_kmax_b, int)
                or _rho_mid_kmax_b < 2):
            raise ValueError(
                "alm.rho_mid_kmax must be an int >= 2 (not bool), got %r"
                % (_rho_mid_kmax_b,))
        if _rho_mid_kmin > _rho_mid_kmax_b:
            raise ValueError(
                "alm.rho_mid_kmin (%d) must be <= rho_mid_kmax (%d)"
                % (_rho_mid_kmin, _rho_mid_kmax_b))
        self.rho_mid_kmin = int(_rho_mid_kmin)
        self.rho_mid_kmax = int(_rho_mid_kmax_b)
        if self.rho_mid_h != 1.0:
            if int(alm.get("per_net_rho", 1)) == 0:
                raise ValueError(
                    "alm.rho_mid_h != 1.0 requires alm.per_net_rho != 0")
            if self.rho_net_scale in ("span", "degree"):
                raise ValueError(
                    "alm.rho_mid_h != 1.0 is incompatible with "
                    "alm.rho_net_scale in ('span', 'degree'); "
                    "got rho_net_scale=%r" % (self.rho_net_scale,))
        # R18-A: inner-loop accuracy schedule.  "legacy" is the R17 behaviour --
        # the eps recursion and the map_end<=eps early exit are both gated on
        # the PHR arm, so under density_model=eplace eps stays pinned at eps0
        # and the inner loop always spends its full budget.  "birgin" turns the
        # same recursion and the same early-exit test on for the eplace solver
        # (Place_ALM_complete.tex:718-720: eps_k -> 0 is an AKKT premise).
        # No density_model guard: on the PHR arm the two arms are already the
        # same code path, so "birgin" there is an identity, not a fallback.
        self.inner_eps_mode = str(alm.get("inner_eps_mode", "legacy"))
        if self.inner_eps_mode not in ("legacy", "birgin"):
            raise ValueError(
                "alm.inner_eps_mode must be 'legacy' or 'birgin', got %r"
                % (self.inner_eps_mode,))
        # R18-B: rho update law.  "legacy"/"v2" are the R17 arms (both always
        # advance rho); "algencan" is tex:714-717 -- hold rho when the split
        # residual contracted by theta, otherwise multiply by kappa_rho_max.
        # Validated here so an unknown value fails instead of silently reading
        # as "legacy" at the ALMPlace call site.
        self.rho_advance = str(alm.get("rho_advance", "legacy"))
        if self.rho_advance not in ("legacy", "v2", "algencan"):
            raise ValueError(
                "alm.rho_advance must be 'legacy', 'v2' or 'algencan', got %r"
                % (self.rho_advance,))
        # R18-D: mu0 numerator.  "measured" uses ||grad W^M||_1 as before;
        # "satmass" swaps in the saturated dual mass 4*sum_e w_e (two axes x
        # two saturated sides).
        self.mu0_mode = str(alm.get("mu0_mode", "measured"))
        if self.mu0_mode not in ("measured", "satmass"):
            raise ValueError(
                "alm.mu0_mode must be 'measured' or 'satmass', got %r"
                % (self.mu0_mode,))
        # S1δ-C1: how to count effective nets for the rho homotopy schedule.
        # Validation happens here (string only); net_mask is not yet assigned.
        # The actual computation is in effective_n_eff(), called by ALMPlace.
        self.n_eff_mode = str(alm.get("n_eff_mode", "net_mask"))
        if self.n_eff_mode not in ("net_mask", "twice_nets"):
            raise ValueError(
                "alm.n_eff_mode must be 'net_mask' or 'twice_nets', got %r"
                % (self.n_eff_mode,))
        # R18-A2: what ends the inner solve.  "fixed" is the R17/R18-A budget
        # (inner_steps steps, plus the birgin early exit if it is armed);
        # "until_eps" lets the solve run past inner_steps and stop only on
        # map_end<=eps, with inner_steps_max as the hard cap.  That is only
        # meaningful once eps actually decreases, hence the birgin dependency.
        self.inner_budget_mode = str(alm.get("inner_budget_mode", "fixed"))
        if self.inner_budget_mode not in ("fixed", "until_eps"):
            raise ValueError(
                "alm.inner_budget_mode must be 'fixed' or 'until_eps', got %r"
                % (self.inner_budget_mode,))
        if self.inner_budget_mode == "until_eps":
            if self.inner_eps_mode != "birgin":
                raise ValueError(
                    "alm.inner_budget_mode='until_eps' requires "
                    "alm.inner_eps_mode='birgin'; got %r"
                    % (self.inner_eps_mode,))
            if self.density_model != "eplace":
                raise ValueError(
                    "alm.inner_budget_mode='until_eps' requires "
                    "density_model='eplace'")
        _inner_steps = int(alm.get("inner_steps", 1))
        self.inner_steps = _inner_steps
        self.inner_steps_max = int(alm.get("inner_steps_max", _inner_steps))
        if self.inner_steps_max < _inner_steps:
            raise ValueError(
                "alm.inner_steps_max (%d) must be >= alm.inner_steps (%d)"
                % (self.inner_steps_max, _inner_steps))
        _mu_cap = alm.get("mu_update_cap_per_outer", 0)
        if (isinstance(_mu_cap, bool) or not isinstance(_mu_cap, int)
                or _mu_cap < 0):
            raise ValueError(
                "alm.mu_update_cap_per_outer must be a non-negative int "
                "(not bool), got %r" %
                (_mu_cap,))
        self.mu_update_cap_per_outer = int(_mu_cap)
        if (self.mu_update_cap_per_outer > 0
                and self.density_model != "eplace"):
            raise ValueError(
                "alm.mu_update_cap_per_outer>0 requires density_model='eplace'")
        _itr = alm.get("inner_trace_rounds", 0)
        if not isinstance(_itr, int) or _itr < 0:
            raise ValueError(
                "alm.inner_trace_rounds must be a non-negative int, got %r" %
                (_itr,))
        self.inner_trace_rounds = int(_itr)
        # R17-D1: where the precondition clamp bites.  "rho_scaled" is the R16d
        # form; "wa_like" divides the whole bracket by rho_bar so clamp(min=1)
        # stops erasing the degree structure at outer 0.
        # Phase 8: "wa" = WA's own bracket clamp(pws + density_weight*area, 1); rho_bar is NOT in the bracket.
        self.eplace_precond = str(alm.get("eplace_precond", "rho_scaled"))
        if self.eplace_precond not in ("rho_scaled", "wa_like", "wa", "moreau"):
            raise ValueError(
                "alm.eplace_precond must be 'rho_scaled', 'wa_like', 'wa', or "
                "'moreau', "
                "got %r" % (self.eplace_precond,))
        if self.eplace_precond != "rho_scaled" and self.density_model != "eplace":
            raise ValueError(
                "alm.eplace_precond=%r requires density_model='eplace'"
                % (self.eplace_precond,))
        if self.eplace_precond == "moreau":
            # w_forward * kappa omits only a global 1/t when
            # rho_e = w_forward_e * rho_bar.  Per-net rho shaping, including
            # a tail that changes only selected forward weights, makes that
            # omission net-dependent and is deliberately unsupported here.
            if str(alm.get("tail_mode", "off")) != "off":
                raise ValueError(
                    "alm.eplace_precond='moreau' requires tail_mode='off': "
                    "tail changes w_forward without changing rho, so "
                    "w_forward/rho is not globally constant across nets")
            if not bool(int(alm.get("per_net_rho", 1))):
                raise ValueError(
                    "alm.eplace_precond='moreau' requires per_net_rho=1 "
                    "so t is globally uniform")
            if self.rho_net_scale != "off":
                raise ValueError(
                    "alm.eplace_precond='moreau' requires "
                    "rho_net_scale='off' so t is globally uniform")
            if self.rho_mid_h != 1.0:
                raise ValueError(
                    "alm.eplace_precond='moreau' requires rho_mid_h=1.0 "
                    "so t is globally uniform")
        _precond_scale_match = alm.get("precond_scale_match", 1)
        if _precond_scale_match not in (0, 1):
            raise ValueError(
                "alm.precond_scale_match must be 0 or 1, got %r" %
                (_precond_scale_match,))
        self.precond_scale_match = int(_precond_scale_match)
        self.moreau_precond_scale = (
            None if (self.eplace_precond == "moreau"
                     and self.precond_scale_match) else 1.0)
        self.last_moreau_n_eff = None
        if self.density_model == "eplace":
            self._validate_eplace_keys(alm, placedb, params)
        self.eplace_mu_iter = 0
        self.eplace_prev_hpwl = None
        self.freeze_terminals = bool(int(alm.get("freeze_terminals", 0)))
        self.cap_anchor_mode = alm.get("cap_anchor_mode", "legacy")
        if self.cap_anchor_mode not in ("legacy", "electric_delta_mov"):
            raise ValueError(
                "alm.cap_anchor_mode must be 'legacy' or 'electric_delta_mov', "
                "got %r" % (self.cap_anchor_mode,))
        # D22 revision 2: anchoring only takes over from this outer round on.
        # 0 keeps the whole-run behaviour; rounds before K stay entirely legacy
        # (filler in the numerator, no Delta, no exact map built).
        self.cap_anchor_start_round = int(alm.get("cap_anchor_start_round", 0))
        self.anchor_active = False
        # D23: constraint-side density field selector (spec phase3_d23_kernel_spec.md).
        self.constraint_kernel = alm.get("constraint_kernel", "triangle")
        if self.constraint_kernel not in ("triangle", "electric_exact"):
            raise ValueError(
                "alm.constraint_kernel must be 'triangle' or 'electric_exact', "
                "got %r" % (self.constraint_kernel,))
        if self.constraint_kernel == "electric_exact":
            # Fail-fast matrix (spec 4): no silent fallback to triangle.
            if "cap_fixed_mode" in alm and alm.get("cap_fixed_mode") != "exact":
                raise ValueError(
                    "constraint_kernel='electric_exact' requires "
                    "cap_fixed_mode='exact'; got %r" % (alm.get("cap_fixed_mode"),))
            if alm.get("cap_anchor_mode", "legacy") != "legacy":
                raise ValueError(
                    "constraint_kernel='electric_exact' requires "
                    "cap_anchor_mode='legacy' (D22 anchoring breaks the "
                    "S_fc == ov identity and is semantically redundant); got %r"
                    % (alm.get("cap_anchor_mode"),))
        self.cap_fixed_mode = alm.get("cap_fixed_mode", "legacy")
        # S1 (spec phase3_r15_prereg_draft.md 7.2): static residual-threshold
        # scale.  0 (default) is legacy -- no new branch, no new tensor.
        self.cap_util_scale = float(alm.get("cap_util_scale", 0.0))
        if self.cap_util_scale < 0.0:
            raise ValueError(
                "alm.cap_util_scale must be >= 0; got %r" %
                (self.cap_util_scale,))
        if self.cap_util_scale > 0.0 and self.constraint_kernel != "electric_exact":
            raise ValueError(
                "alm.cap_util_scale > 0 requires constraint_kernel="
                "'electric_exact'; got %r" % (self.constraint_kernel,))
        # D25: K-metric PHR selector (spec phase3_r13_formulation_spec.md 4).
        self.density_metric = alm.get("density_metric", "identity")
        if self.density_metric not in ("identity", "box_avg"):
            raise ValueError(
                "alm.density_metric must be 'identity' or 'box_avg', got %r"
                % (self.density_metric,))
        self.metric_theta0 = float(alm.get("metric_theta", 0.0))
        self.metric_radius_bins = int(alm.get("metric_radius_bins", 0))
        self.metric_ov_switch = float(alm.get("metric_ov_switch", 0.0))
        if self.density_metric == "box_avg":
            if self.constraint_kernel != "electric_exact":
                raise ValueError(
                    "density_metric='box_avg' requires "
                    "constraint_kernel='electric_exact'; got %r"
                    % (self.constraint_kernel,))
            if not (0.0 <= self.metric_theta0 <= 1.0):
                raise ValueError(
                    "alm.metric_theta must lie in [0, 1]; got %r"
                    % (self.metric_theta0,))
            if self.metric_radius_bins < 1:
                raise ValueError(
                    "density_metric='box_avg' requires metric_radius_bins >= 1;"
                    " got %r" % (self.metric_radius_bins,))
            if self.metric_ov_switch <= 0.0:
                raise ValueError(
                    "density_metric='box_avg' requires metric_ov_switch > 0;"
                    " got %r" % (self.metric_ov_switch,))
        # theta actually in force this round (anneal target); identity => 0.
        self.metric_theta = 0.0
        # D26/R14: slack-transport selector (spec phase3_r14_spec_draft.md 5.2).
        self.transport_mode = alm.get("transport_mode", "legacy")
        if self.transport_mode not in ("legacy", "poisson_filler"):
            raise ValueError(
                "alm.transport_mode must be 'legacy' or 'poisson_filler', "
                "got %r" % (self.transport_mode,))
        self.transport_op = None
        self.mu = 0.0
        self.mu0 = 0.0
        if self.transport_mode == "poisson_filler":
            self._validate_transport_keys(alm, placedb)
        if self.constraint_kernel == "electric_exact":
            # electric_exact inherits D20 exact cap even when the key is absent.
            self.cap_fixed_mode = "exact"
        if self.cap_fixed_mode not in ("legacy", "exact"):
            raise ValueError(
                "alm.cap_fixed_mode must be 'legacy' or 'exact', got %r" %
                (self.cap_fixed_mode,))
        # S0 (spec docs/dev/phase3_redline_model_tail.md): a smooth WA or LSE
        # tail on the k_e >= tail_degree_min nets, blended per net against
        # Moreau.  "off" is the pre-S0 behaviour -- no op is built,
        # obj_and_grad_fn never reads or writes any tail state, and
        # moreau_op.net_weights keeps its ctor alias to self.net_weights, so
        # the objective, the gradient and rho_net are bit-identical to a model
        # that never saw these keys.
        # TSRF: a transient span-windowed range-force floor on pin_pos
        # wirelength gradients.  "off" (the default) builds no state, registers
        # no hook, and prints no TSRF line, so the objective and gradient stay
        # bit-identical to a model that never saw the span_floor_* keys.
        self.tail_mode = str(alm.get("tail_mode", "off"))
        if self.tail_mode not in ("off", "wa", "lse"):
            raise ValueError(
                "alm.tail_mode must be 'off', 'wa' or 'lse', got %r"
                % (alm.get("tail_mode"),))
        _deg_min = alm.get("tail_degree_min", 3)
        if (isinstance(_deg_min, bool) or not isinstance(_deg_min, int)
                or _deg_min < 2):
            raise ValueError(
                "alm.tail_degree_min must be an int >= 2 (not bool), got %r"
                % (_deg_min,))
        self.tail_degree_min = int(_deg_min)
        self.tail_mu = self._tail_float(alm, "tail_mu", 1.0)
        if not 0.0 <= self.tail_mu <= 1.0:
            raise ValueError(
                "alm.tail_mu must lie in [0, 1], got %r"
                % (alm.get("tail_mu"),))
        self.tail_anneal = str(alm.get("tail_anneal", "off"))
        if self.tail_anneal not in ("off", "ov"):
            raise ValueError(
                "alm.tail_anneal must be 'off' or 'ov', got %r"
                % (alm.get("tail_anneal"),))
        self.tail_ov_hi = self._tail_float(alm, "tail_ov_hi", 0.15)
        self.tail_ov_lo = self._tail_float(alm, "tail_ov_lo", 0.05)
        if not self.tail_ov_hi > self.tail_ov_lo:
            raise ValueError(
                "alm.tail_ov_hi must be > alm.tail_ov_lo, got hi=%r lo=%r"
                % (self.tail_ov_hi, self.tail_ov_lo))
        self.span_floor_cfg = tsrf.validate_span_floor_cfg(alm)
        # S2: explicit two-phase warm start, replacing the S1 mu(ov) anneal.
        # Phase 1 is the full-dose tail model run to the standard stop test;
        # instead of stopping, ALMPlace resets the whole ALM machine (rho
        # homotopy, lambda, lambda_den, momentum, lr) and runs phase 2 as pure
        # Moreau.  "off" is the S0/S1 behaviour: tail_phase stays 1 forever,
        # every S2 branch is unreachable, and the objective, the gradient and
        # the log lines are unchanged.
        self.tail_two_phase = str(alm.get("tail_two_phase", "off"))
        if self.tail_two_phase not in ("off", "on"):
            raise ValueError(
                "alm.tail_two_phase must be 'off' or 'on', got %r"
                % (alm.get("tail_two_phase"),))
        if self.tail_two_phase == "on":
            if self.tail_mode == "off":
                raise ValueError(
                    "alm.tail_two_phase='on' requires alm.tail_mode != 'off' "
                    "(phase 1 IS the tail model); got tail_mode='off'")
            if self.tail_anneal != "off":
                raise ValueError(
                    "alm.tail_two_phase='on' requires alm.tail_anneal='off': "
                    "the phase switch replaces the mu(ov) ramp, and S1 showed "
                    "the ramp window and the stop gate structurally conflict; "
                    "got tail_anneal=%r" % (self.tail_anneal,))
            if self.density_model != "eplace":
                raise ValueError(
                    "alm.tail_two_phase='on' requires "
                    "alm.density_model='eplace': the switch recalibrates the "
                    "eplace density weight (lambda_den) on the pure-Moreau "
                    "force; got density_model=%r" % (self.density_model,))
        (self.den_pace_rule, self.den_pace_ov_start, self.den_pace_log_q,
         self.den_pace_max_holds) = validate_den_pace_config(
             alm, getattr(params, "stop_overflow", None), self.density_model,
             self.wl_dual, self.inner_steps)
        (self.wl_dual_finisher, self.finish_outers, self.finish_inner,
         self.finish_r1_tol, self.finish_hold_rho, self.finish_hold_mu,
         self.finish_abort_if_worse, self.finish_hpwl_plateau,
         self.finish_ov_eps) = validate_wl_dual_finisher_config(
             alm, self.wl_dual, self.density_model, self.tail_two_phase)
        # Runtime phase.  Stays 1 forever when the finisher is off, so every
        # existing branch that reads wl_dual / rho / μ is unchanged.
        self.wl_dual_phase = 1
        self.rho_held = False
        self.mu_held = False
        # Cadence of the gamma_tail retune.  "outer" is the S0/S1
        # once-per-outer schedule; "inner" additionally retunes gamma_tail on
        # every Nesterov step of phase 1, which is what the WA baseline does.
        # mu (set_tail_overflow) stays once per outer in BOTH cadences, so the
        # F3(d) per-outer counter is untouched either way.
        self.tail_gamma_cadence = str(alm.get("tail_gamma_cadence", "outer"))
        if self.tail_gamma_cadence not in ("outer", "inner"):
            raise ValueError(
                "alm.tail_gamma_cadence must be 'outer' or 'inner', got %r"
                % (alm.get("tail_gamma_cadence"),))
        if self.tail_gamma_cadence == "inner" and self.tail_mode == "off":
            raise ValueError(
                "alm.tail_gamma_cadence='inner' requires "
                "alm.tail_mode != 'off' (there is no gamma_tail to retune)")
        if (self.tail_gamma_cadence == "inner"
                and self.density_model != "eplace"):
            # The per-step retune lives in ALMPlace._inner_solve_eplace, which
            # only the eplace arm runs; on PHR the key would be a silent no-op.
            raise ValueError(
                "alm.tail_gamma_cadence='inner' requires "
                "alm.density_model='eplace' (the per-Nesterov-step retune "
                "lives on the eplace inner solver); got density_model=%r"
                % (self.density_model,))
        # S3: eta_t of the rho homotopy phase 2 re-derives at the switch.
        # 0.0 (the default) is the S2 behaviour: phase 2 replays the ctrl
        # schedule it inherited from the run json, so every existing config --
        # including tail_two_phase='on' -- is bit-for-bit unchanged.  A
        # positive value makes phase 2 a R13a-style finisher: t0 = eta_t *
        # bin_size with the SAME t_end and the SAME ramp_rounds, i.e. a
        # gentler melt on a placement that is already dense.  Only ALMPlace's
        # switch block reads it; the objective and the gradient never do.
        self.tail_phase2_eta_t = self._tail_float(
            alm, "tail_phase2_eta_t", 0.0)
        if self.tail_phase2_eta_t < 0.0:
            raise ValueError(
                "alm.tail_phase2_eta_t must be >= 0 (0 = off), got %r"
                % (alm.get("tail_phase2_eta_t"),))
        if self.tail_phase2_eta_t > 0.0 and self.tail_two_phase != "on":
            raise ValueError(
                "alm.tail_phase2_eta_t > 0 requires alm.tail_two_phase='on' "
                "(there is no phase 2 to re-derive a schedule for); got "
                "tail_two_phase=%r" % (self.tail_two_phase,))
        self.rho_ov_end = self._tail_float(alm, "rho_ov_end", 0.0)
        if self.rho_ov_end < 0.0:
            raise ValueError(
                "alm.rho_ov_end must be >= 0 (0 = inherit rho_end), got %r"
                % (alm.get("rho_ov_end"),))
        if self.rho_ov_end > 0.0 and self.rho_overflow_gate != "ov":
            raise ValueError(
                "alm.rho_ov_end > 0 requires alm.rho_overflow_gate='ov', got %r"
                % (self.rho_overflow_gate,))
        if self.rho_ov_end > 0.0 and getattr(self, "tail_two_phase", "off") == "on":
            raise ValueError(
                "alm.rho_ov_end > 0 does not support alm.tail_two_phase='on' "
                "(phase-2 rho re-derivation would stale the map end)")
        # S1-G: at most one custom tail geometry.  All default to off so the
        # S1-B C++ LSE path stays bit-identical when the keys are absent.
        self.tail_gamma_kref = self._tail_float(alm, "tail_gamma_kref", 0.0)
        self.tail_gamma_phi_min = self._tail_float(
            alm, "tail_gamma_phi_min", 0.25)
        self.tail_gamma_phi_max = self._tail_float(
            alm, "tail_gamma_phi_max", 2.0)
        if self.tail_gamma_kref < 0.0:
            raise ValueError(
                "alm.tail_gamma_kref must be >= 0 (0 = off), got %r"
                % (alm.get("tail_gamma_kref"),))
        if self.tail_gamma_kref > 0.0 and not (
                self.tail_gamma_phi_min < self.tail_gamma_phi_max):
            raise ValueError(
                "alm.tail_gamma_phi_min must be < tail_gamma_phi_max, "
                "got min=%r max=%r"
                % (self.tail_gamma_phi_min, self.tail_gamma_phi_max))
        self.tail_entmax_alpha = self._tail_float(alm, "tail_entmax_alpha", 0.0)
        if self.tail_entmax_alpha != 0.0 and not (
                1.0 < self.tail_entmax_alpha <= 2.0):
            raise ValueError(
                "alm.tail_entmax_alpha must be 0 (off) or in (1, 2], got %r"
                % (alm.get("tail_entmax_alpha"),))
        _kmax = alm.get("tail_entmax_kmax", 10)
        if (isinstance(_kmax, bool) or not isinstance(_kmax, int)
                or _kmax < 3):
            raise ValueError(
                "alm.tail_entmax_kmax must be an int >= 3 (not bool), got %r"
                % (_kmax,))
        self.tail_entmax_kmax = int(_kmax)
        self.tail_dual = str(alm.get("tail_dual", "off"))
        if self.tail_dual not in ("off", "entropy"):
            raise ValueError(
                "alm.tail_dual must be 'off' or 'entropy', got %r"
                % (alm.get("tail_dual"),))
        self.tail_dual_sigma = self._tail_float(alm, "tail_dual_sigma", 1.0)
        if self.tail_dual == "entropy" and self.tail_dual_sigma <= 0.0:
            raise ValueError(
                "alm.tail_dual_sigma must be > 0 when tail_dual='entropy', "
                "got %r" % (alm.get("tail_dual_sigma"),))
        n_geom = ((1 if self.tail_gamma_kref > 0.0 else 0)
                  + (1 if self.tail_entmax_alpha > 1.0 else 0)
                  + (1 if self.tail_dual == "entropy" else 0))
        if n_geom > 1:
            raise ValueError(
                "at most one of alm.tail_gamma_kref>0, "
                "alm.tail_entmax_alpha>1, alm.tail_dual='entropy' may be set")
        if n_geom > 0 and self.tail_mode != "lse":
            raise ValueError(
                "tail geometry keys require alm.tail_mode='lse', got %r"
                % (self.tail_mode,))
        # P34-A: per-bucket mu scale for deg[tail_degree_min, tail_mu_mid_kmax].
        # Default 1.0 = off (bit-equivalent to the no-key path).
        self.tail_mu_mid_scale = float(alm.get("tail_mu_mid_scale", 1.0))
        if not (0.0 < self.tail_mu_mid_scale <= 1.0):
            raise ValueError(
                "alm.tail_mu_mid_scale must be in (0, 1], got %r"
                % (alm.get("tail_mu_mid_scale"),))
        _mid_kmax = alm.get("tail_mu_mid_kmax", 5)
        if (isinstance(_mid_kmax, bool) or not isinstance(_mid_kmax, int)
                or _mid_kmax < 2):
            raise ValueError(
                "alm.tail_mu_mid_kmax must be an int >= 2 (not bool), got %r"
                % (_mid_kmax,))
        self.tail_mu_mid_kmax = int(_mid_kmax)
        _side_k = alm.get("moreau_side_k", 1)
        if (isinstance(_side_k, bool) or not isinstance(_side_k, int)
                or _side_k < 1):
            raise ValueError(
                "alm.moreau_side_k must be an int >= 1 (not bool), got %r"
                % (_side_k,))
        self.moreau_side_k = int(_side_k)
        if self.eplace_precond == "moreau" and self.moreau_side_k != 1:
            raise ValueError(
                "alm.eplace_precond='moreau' requires moreau_side_k=1; "
                "spread residuals do not encode the exact active set")

        # ----------------------------------------------------------------
        # Phase 4 F1: STWL Moreau (flute_mm)
        # ----------------------------------------------------------------
        _stwl_mode = str(alm.get("stwl_mode", "off"))
        if _stwl_mode not in ("off", "flute_mm"):
            raise ValueError(
                "alm.stwl_mode must be 'off' or 'flute_mm', got %r" % _stwl_mode)
        if _stwl_mode == "flute_mm" and self.density_model != "eplace":
            raise ValueError(
                "alm.stwl_mode='flute_mm' requires density_model='eplace'")
        self.stwl_mode = _stwl_mode
        _stwl_kmin = alm.get("stwl_kmin", 4)
        _stwl_kmax = alm.get("stwl_kmax", 9)
        if (isinstance(_stwl_kmin, bool) or not isinstance(_stwl_kmin, int)
                or _stwl_kmin < 2):
            raise ValueError(
                "alm.stwl_kmin must be an int >= 2 (not bool), got %r" % _stwl_kmin)
        if (isinstance(_stwl_kmax, bool) or not isinstance(_stwl_kmax, int)
                or _stwl_kmax < _stwl_kmin):
            raise ValueError(
                "alm.stwl_kmax must be an int >= stwl_kmin=%d (not bool), got %r"
                % (_stwl_kmin, _stwl_kmax))
        self.stwl_kmin = int(_stwl_kmin)
        self.stwl_kmax = int(_stwl_kmax)
        # stwl_op is constructed later (after flat_netpin, netpin_start available)
        self.stwl_op = None
        # Weight mask [num_nets] float, 0 for STWL nets; recomputed on rebuild
        self._stwl_weight_mask = None   # GPU float
        self._stwl_pin_mask_gpu = None  # GPU bool [2*num_pins]

        self.tail_dual_pending = False
        self.tail_log_yp_x = None
        self.tail_log_ym_x = None
        self.tail_log_yp_y = None
        self.tail_log_ym_y = None
        # 1 until ALMPlace calls enter_tail_phase2().  Set unconditionally so
        # every reader can use a plain attribute on the off path too.
        self.tail_phase = 1
        self.tail_op = None
        self.tail_gate = None
        self.tail_net_mu = None
        self.gamma_tail = None
        self.last_tail_wl = None
        # Overflow the "ov" anneal reads.  None means no round has reported one
        # yet (the lr probe, sigma0/lamden0 calibration, or an offline S0
        # probe); tail_mu_current then falls back to ov=1.0, the pre-run
        # overflow ALMPlace itself seeds overflow_list with, which is the
        # full-dose end of the ramp rather than a silently smaller dose.
        self.tail_ov = None
        self.tail_mu_in_force = float(self.tail_mu)

        self.num_bins_x = int(placedb.num_bins_x)
        self.num_bins_y = int(placedb.num_bins_y)
        self.bin_size_x = (placedb.xh - placedb.xl) / self.num_bins_x
        self.bin_size_y = (placedb.yh - placedb.yl) / self.num_bins_y
        self.bin_size = 0.5 * (self.bin_size_x + self.bin_size_y)
        self.bin_area = self.bin_size_x * self.bin_size_y
        self.r = float(alm.get("triangle_r_bins", 1.0)) * self.bin_size
        self.per_net_rho = bool(int(alm.get("per_net_rho", 1)))
        self.alternate_xy = bool(int(alm.get("alternate_xy", 0)))
        self.alm_axis = "both"
        self.rho_t = float(params.target_density)
        device = data_collections.pos[0].device
        dtype = data_collections.pos[0].dtype

        self.pin_pos_op = op_collections.pin_pos_op
        self.pws_op = op_collections.pws_op
        self.net_mask = data_collections.net_mask_ignore_large_degrees
        self.net_weights = data_collections.net_weights
        self.flat_netpin = data_collections.flat_net2pin_map
        self.netpin_start = data_collections.flat_net2pin_start_map
        self._init_static_pws_cache()
        self._refresh_inactive_net_mask_snapshot()
        self.p7_net_mask_deg2 = None
        self.p7_net_mask_deg3_5 = None
        if self.p7_log:
            counts = self.netpin_start[1:] - self.netpin_start[:-1]
            logged_mask = data_collections.net_mask_all != 0
            self.p7_net_mask_deg2 = (logged_mask & (counts == 2)).to(
                dtype=data_collections.net_mask_all.dtype)
            self.p7_net_mask_deg3_5 = (
                logged_mask & (counts >= 3) & (counts <= 5)).to(
                    dtype=data_collections.net_mask_all.dtype)

        self.s_net = torch.ones_like(self.net_weights)
        if self.span_floor_cfg["span_floor_mode"] == "tsrf":
            with torch.no_grad():
                _pp = self.pin_pos_op(data_collections.pos[0].detach())
            self.tsrf = tsrf.build_state(
                net_weights=self.net_weights,
                net_mask=self.net_mask,
                flat_netpin=self.flat_netpin,
                netpin_start=self.netpin_start,
                num_pins=int(self.flat_netpin.numel()),
                pin_pos_numel=int(_pp.numel()),
                cfg=self.span_floor_cfg,
                row_height=float(self.placedb.row_height),
                site_width=float(self.placedb.site_width),
            )
        else:
            self.tsrf = None
        # R19: b_e -- the frozen base the anneal exponentiates.  s_net is the
        # EFFECTIVE s_e everything else reads; with anneal=off they coincide.
        self.s_net_base = torch.ones_like(self.net_weights)
        self.rho_anneal_p = 0.0
        self.rho_homotopy_rho0 = None
        self.rho_homotopy_rho_end = None
        self.rho_net_scale_frozen = False
        # R18-C: fraction of active nets whose raw scale hit the clip (degree).
        self.rho_net_scale_clip_frac = 0.0
        self.u_bar = 0.0
        self.u_bar_stat = "none"

        num_pins = int(self.flat_netpin.numel())
        num_bins = self.num_bins_x * self.num_bins_y
        self.lam = torch.zeros(2 * num_pins, dtype=dtype, device=device)
        self.nu = torch.zeros(num_bins, dtype=dtype, device=device)
        self.rho_bar = torch.tensor(1.0, dtype=dtype, device=device)
        self.sigma = torch.tensor(1.0, dtype=dtype, device=device)
        if self.density_model == "eplace":
            object.__setattr__(self, "_eplace_zero_act", torch.zeros_like(self.nu))
            object.__setattr__(
                self, "_eplace_zero_scalar",
                torch.zeros((), dtype=dtype, device=device))
        self._rebuild_rho_net()
        self._init_moreau_precond_metadata()

        self.moreau_op = moreau_range_wirelength.MoreauRangeWirelength(
            flat_netpin=self.flat_netpin,
            netpin_start=self.netpin_start,
            net_weights=self.net_weights,
            net_mask=self.net_mask,
            deterministic_flag=int(params.deterministic_flag),
            side_k=self.moreau_side_k)

        # Phase 4 F1: STWL op (constructed once; edge tensors rebuilt per outer)
        if self.stwl_mode != "off":
            self.stwl_op = stwl_moreau_op.FluteMM(
                flat_netpin=self.flat_netpin.cpu(),
                netpin_start=self.netpin_start.cpu(),
                net_mask=self.net_mask.cpu(),
                kmin=self.stwl_kmin,
                kmax=self.stwl_kmax)

        if self.tail_mode != "off":
            self._init_tail(params, data_collections)

        if self.density_model == "eplace":
            self._init_eplace_density(data_collections, placedb)
            return

        areas = data_collections.node_areas
        self.density_op = triangle_density.TriangleDensity(
            node_size_x=data_collections.node_size_x,
            node_size_y=data_collections.node_size_y,
            areas=areas,
            xl=placedb.xl,
            yl=placedb.yl,
            xh=placedb.xh,
            yh=placedb.yh,
            bin_size_x=self.bin_size_x,
            bin_size_y=self.bin_size_y,
            num_bins_x=self.num_bins_x,
            num_bins_y=self.num_bins_y,
            r=self.r,
            num_movable_nodes=placedb.num_movable_nodes,
            num_filler_nodes=placedb.num_filler_nodes,
            cap=None,
            rho_t=self.rho_t,
            deterministic_flag=int(params.deterministic_flag),
            density_mode="A",
            warmstart_overflow=alm.get("warmstart_overflow", 0.3))

        self.overflow_op = electric_overflow.ElectricOverflow(
            node_size_x=data_collections.node_size_x,
            node_size_y=data_collections.node_size_y,
            bin_center_x=data_collections.bin_center_x_padded(
                placedb, 0, self.num_bins_x),
            bin_center_y=data_collections.bin_center_y_padded(
                placedb, 0, self.num_bins_y),
            target_density=data_collections.target_density,
            xl=placedb.xl,
            yl=placedb.yl,
            xh=placedb.xh,
            yh=placedb.yh,
            bin_size_x=self.bin_size_x,
            bin_size_y=self.bin_size_y,
            num_movable_nodes=placedb.num_movable_nodes,
            num_terminals=placedb.num_terminals,
            num_filler_nodes=0,
            padding=0,
            deterministic_flag=int(params.deterministic_flag),
            sorted_node_map=data_collections.sorted_node_map,
            movable_macro_mask=data_collections.movable_macro_mask)

        self.cap = self._build_cap(data_collections.pos[0])
        if self.constraint_kernel == "electric_exact":
            # D23 (spec 2.1): assert the structural identity the whole route rests
            # on -- (td*A_bin - F_ex) must already be non-negative, so cap_ex loses
            # nothing to the clamp and I == 0.
            num_bins = self.num_bins_x * self.num_bins_y
            self.overflow_op.compute_initial_density_map(
                data_collections.pos[0])
            f_ex = self.overflow_op.initial_density_map.detach().view(num_bins)
            raw = self.rho_t * self.bin_area - f_ex
            clamp_loss = float((raw - self.cap).abs().max())
            if clamp_loss != 0.0:
                raise RuntimeError(
                    "D23 identity precondition violated: "
                    "||(td*A_bin - F_ex) - cap_ex||_inf = %g != 0" % clamp_loss)
            # S1: cache F_ex for the (optional) static threshold built below,
            # once A_mov is available.  self.cap already IS cap_ex here
            # (cap_fixed_mode is forced to 'exact' for this kernel).
            self._f_ex_static = f_ex
        self.rho_t_cap = (
            self.rho_t * self.cap
            if self.cap_fixed_mode == "legacy" else self.cap
        ).contiguous()
        # D22: cap_eff is the capacity the constraint actually reads. In legacy it
        # aliases rho_t_cap (Delta == 0, byte-identical behaviour); electric_delta_mov
        # replaces it every outer round via refresh_cap_anchor().
        self.anchor_delta = None
        self.cap_eff = self.rho_t_cap
        self.density_op.cap = self.cap
        self.density_op.rho_t_cap = self.rho_t_cap
        # D22 electric_delta_mov drops fillers from the constraint numerator; legacy
        # keeps the production membership untouched.
        self.density_op.num_filler_nodes = self._density_num_filler()
        if self.constraint_kernel == "electric_exact":
            # D23: swap the constraint field for the electric exact kernel.
            # forward reuses the protected op (bit-identical to the gate);
            # backward is the new act-weighted gather VJP.
            self.density_op = electric_constraint.ElectricConstraint(
                overflow_op=self.overflow_op,
                num_movable_nodes=placedb.num_movable_nodes,
                num_filler_nodes=0)
            self.density_op.cap = self.cap
            self.density_op.rho_t_cap = self.rho_t_cap

        wx = data_collections.node_size_x
        wy = data_collections.node_size_y
        n_bin_x = torch.ceil((wx.abs() + 2.0 * self.r) / self.bin_size_x) + 1.0
        n_bin_y = torch.ceil((wy.abs() + 2.0 * self.r) / self.bin_size_y) + 1.0
        n_bin = n_bin_x * n_bin_y
        r2 = self.r * self.r
        self.C1 = n_bin * areas * areas / r2
        self.C2 = n_bin * areas / r2
        if self.constraint_kernel == "electric_exact":
            # D23 spec 2.3: Gauss-Newton diagonal bound for the exact kernel
            # (sum dpx^2 <= 2). precondition_vector/_lipschitz read these
            # attributes, so no change is needed at their call sites.
            sxc = self.overflow_op.node_size_x_clamped
            syc = self.overflow_op.node_size_y_clamped
            r_i = self.overflow_op.ratio
            self.C1 = 2.0 * r_i * r_i * torch.maximum(
                self.bin_size_y * syc, self.bin_size_x * sxc)
            self.C2 = 2.0 * r_i * torch.maximum(
                syc / self.bin_size_x, sxc / self.bin_size_y)

        self.last_d = None
        self.last_g = None
        self.last_act = None
        self.last_wl = None
        self.last_phr = None
        self.last_obj = None
        self.last_e_t = None
        self.last_precond = None
        self.last_grad_wl_inf = None
        self.A_mov = float(
            data_collections.node_areas[:placedb.num_movable_nodes].sum())
        # S1: static residual-threshold vector (spec 7.2).  Built once here,
        # never rebuilt per-round.  None (beta==0) is exactly legacy.
        self.cap_util_thresh = None
        if self.cap_util_scale > 0.0:
            cap_ex = self.cap
            f_ex = self._f_ex_static
            u = self.A_mov / max(float(cap_ex.sum()), 1e-30)
            coeff = min(1.0, self.cap_util_scale * u)
            self.cap_util_thresh = (f_ex + coeff * cap_ex).to(
                dtype=f_ex.dtype, device=f_ex.device).contiguous()
            self.density_op.cap_util_thresh = self.cap_util_thresh
        if self.transport_mode == "poisson_filler":
            self._build_transport(data_collections.pos[0])

    @staticmethod
    def _tail_float(alm, key, default):
        """Read a finite float tail key; anything else is a hard error."""
        raw = alm.get(key, default)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(
                "alm.%s must be a finite float, got %r" % (key, raw))
        if not math.isfinite(value):
            raise ValueError(
                "alm.%s must be a finite float, got %r" % (key, raw))
        return value

    def _init_tail(self, params, data_collections):
        """Build the WA/LSE tail op.  Opt-in only; never reached under 'off'.

        The op is one of the wirelength ops already in the tree, constructed
        with the same kwargs PlaceObj.build_wirelength_op uses
        (algorithm='merged'), so there is no new kernel and no
        ops/CMakeLists.txt change.  Only net_weights differs, and it is
        re-derived per objective evaluation by _refresh_tail_weights.
        """
        import dreamplace.ops.weighted_average_wirelength.weighted_average_wirelength as weighted_average_wirelength
        import dreamplace.ops.logsumexp_wirelength.logsumexp_wirelength as logsumexp_wirelength

        w = self.net_weights
        dtype = w.dtype
        device = w.device
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        n_nets = int(counts.numel())
        num_pins = int(self.flat_netpin.numel())
        # mu_e gate: the tail only ever touches active nets of degree
        # >= tail_degree_min, so 2-pin nets stay pure Moreau by construction.
        gate = (counts >= self.tail_degree_min) & (self.net_mask != 0)
        self.tail_gate = gate.to(dtype=dtype)
        # PlaceObjALM is not a WA solver and has no self.gamma, so the tail
        # carries its own settable scalar seeded at the WA base gamma; both ops
        # read it through the tensor, so set_gamma_tail propagates in place.
        gamma = getattr(self, "gamma", None)
        if gamma is None:
            gamma = torch.tensor(
                float(getattr(params, "gamma", 4.0))
                * (self.bin_size_x + self.bin_size_y),
                dtype=dtype, device=device)
        self.gamma_tail = gamma
        pin2net_map = getattr(data_collections, "pin2net_map", None)
        if pin2net_map is None:
            pin2net_map = torch.zeros(
                num_pins, dtype=torch.int32, device=device)
            pin2net_map[self.flat_netpin.long()] = torch.repeat_interleave(
                torch.arange(n_nets, dtype=torch.int32, device=device), counts)
        pin_mask = getattr(
            data_collections, "pin_mask_ignore_fixed_macros", None)
        if pin_mask is None:
            pin_mask = torch.zeros(num_pins, dtype=torch.bool, device=device)
        kwargs = dict(
            flat_netpin=self.flat_netpin,
            netpin_start=self.netpin_start,
            pin2net_map=pin2net_map.contiguous(),
            net_weights=torch.zeros_like(w),
            net_mask=self.net_mask,
            pin_mask=pin_mask,
            gamma=self.gamma_tail,
            algorithm="merged")
        if self.tail_mode == "wa":
            # WeightedAverageWirelength.forward hands 1/gamma to the kernel
            # itself, so what the ctor wants here is gamma, not 1/gamma.
            self.tail_op = weighted_average_wirelength.WeightedAverageWirelength(
                **kwargs)
        else:
            # LogSumExp takes gamma itself; the kernel derives inv_gamma
            # internally (logsumexp_wirelength_merged.cpp:124).
            self.tail_op = logsumexp_wirelength.LogSumExpWirelength(**kwargs)
        self._tail_ov_set_count = 0
        self._tail_ov_set_count_this_outer = 0
        self._tail_phi_prev_mu = None
        self._tail_phi_prev_gamma = None
        self._refresh_tail_weights()
        if self.tail_dual == "entropy":
            alm_tail_geometry.init_entropy_dual_state(self)

    def tail_geom_active(self):
        """True when the S1-B C++ LSE op is replaced by a custom geometry."""
        return (self.tail_mode == "lse"
                and (self.tail_gamma_kref > 0.0
                     or self.tail_entmax_alpha > 1.0
                     or self.tail_dual == "entropy"))

    def gamma_per_net(self):
        """Per-net tail temperature.  Scalar γ, or γ·φ(k) when kref>0."""
        if self.gamma_tail is None:
            raise RuntimeError("gamma_per_net requires alm.tail_mode != 'off'")
        base = self.gamma_tail.to(dtype=self.net_weights.dtype).reshape(())
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=self.net_weights.dtype)
        if self.tail_gamma_kref <= 0.0:
            return base.expand(int(counts.numel())).contiguous()
        phi = alm_tail_geometry.degree_phi(
            counts, self.tail_gamma_kref,
            self.tail_gamma_phi_min, self.tail_gamma_phi_max)
        return (base * phi).clamp(min=1e-12).contiguous()

    def _eval_tail_wl(self, pin_pos):
        if not self.tail_geom_active():
            return self.tail_op(pin_pos)
        return alm_tail_geometry.apply_tail(self, pin_pos)

    def set_gamma_tail(self, gamma):
        """Retune the tail smoothing scale in place (both ops alias it)."""
        if self.gamma_tail is None:
            raise RuntimeError("set_gamma_tail requires alm.tail_mode != 'off'")
        self.gamma_tail.fill_(float(gamma))
        return self.gamma_tail

    def set_tail_overflow(self, overflow):
        """Report the overflow the "ov" anneal should read from now on.

        F3(d): each successful call increments the lifetime and per-outer
        counters.  tail_mode=='off' returns immediately without counting
        (the outer loop must not call this on the off path).
        """
        if self.tail_mode == "off":
            return None
        self.tail_ov = float(overflow)
        self._tail_ov_set_count += 1
        self._tail_ov_set_count_this_outer += 1
        return self.tail_ov

    def tail_mu_current(self):
        """mu in force now: constant tail_mu, or the "ov" ramp.

        ov >= tail_ov_hi gives the full tail_mu, ov <= tail_ov_lo gives 0, and
        the window in between is linear.  With no overflow reported yet the
        ramp reads ov=1.0 (see the tail_ov comment in __init__).

        S2: in phase 2 the tail is gone by construction -- mu is exactly 0,
        whatever tail_mu and the (forbidden, see __init__) anneal would say.
        """
        if self.tail_two_phase == "on" and self.tail_phase == 2:
            return 0.0
        if self.tail_anneal == "off":
            return float(self.tail_mu)
        ov = 1.0 if self.tail_ov is None else float(self.tail_ov)
        hi = self.tail_ov_hi
        lo = self.tail_ov_lo
        if ov >= hi:
            return float(self.tail_mu)
        if ov <= lo:
            return 0.0
        return float(self.tail_mu) * (ov - lo) / (hi - lo)

    def enter_wl_dual_finisher(self):
        """Open λ on the current Moreau+ePlace problem. Do not remelt.

        Phase 1 has already reached the overflow gate.  This only flips
        wl_dual to alm, zeros λ, and holds ρ/t and μ.  It must not call
        enter_tail_phase2 or derive_rho_homotopy: those reset the schedule
        and have melted a legal placement (overflow 0.044 → 0.65).
        """
        if getattr(self, "wl_dual_finisher", "off") != "on":
            raise RuntimeError(
                "enter_wl_dual_finisher requires alm.wl_dual_finisher='on', "
                "got %r" % (getattr(self, "wl_dual_finisher", None),))
        if getattr(self, "tail_two_phase", "off") == "on":
            raise RuntimeError(
                "enter_wl_dual_finisher must not run when "
                "alm.tail_two_phase='on'")
        if self.wl_dual != "none":
            raise RuntimeError(
                "enter_wl_dual_finisher requires wl_dual='none' at the "
                "overflow gate, got %r" % (self.wl_dual,))
        self.wl_dual = "alm"
        self.wl_dual_phase = 2
        if getattr(self, "lam", None) is not None:
            self.lam.zero_()
        self.rho_held = (getattr(self, "finish_hold_rho", "on") == "on")
        self.mu_held = (getattr(self, "finish_hold_mu", "on") == "on")
        return self.wl_dual_phase

    def enter_tail_phase2(self):
        """S2: switch to the pure-Moreau phase and make it effective NOW.

        The refresh is not deferrable: ALMPlace recalibrates lambda_den on the
        wirelength force immediately after this call, and that force must
        already be the pure-Moreau one.  After the refresh
        moreau_op.net_weights == net_weights (the pristine w) and
        tail_op.net_weights == 0, so the tail op contributes exactly 0 to the
        objective and to the gradient, and envelope_active_pin_mask (which
        reads moreau_op.net_weights > 0) covers every active net again.

        F3(d): _refresh_tail_weights reads tail_mu_current, which is already
        phase-gated, so no set_tail_overflow is needed and the per-outer
        counter is deliberately left untouched.
        """
        if self.tail_two_phase != "on":
            raise RuntimeError(
                "enter_tail_phase2 requires alm.tail_two_phase='on', got %r"
                % (self.tail_two_phase,))
        self.tail_phase = 2
        self._refresh_tail_weights()
        return self.tail_phase

    @torch.no_grad()
    def _refresh_tail_weights(self):
        """Split w_e as (1-mu_e)*w on Moreau and mu_e*w on the tail.

        Only NEW tensors are assigned.  moreau_op.net_weights aliases
        self.net_weights at ctor time, so an in-place scale here would corrupt
        the pristine w that rho_net, the preconditioner and
        saturated_dual_mass read.  rho_net is deliberately NOT scaled: the
        Moreau kernel divides lam and the objective by rho_e
        (moreau_range_wirelength_common.h:151,155,165), so a (1-mu) factor
        there would divide by zero at mu=1.  At mu_e=1 it is the Moreau WEIGHT
        that goes to 0, hence tau=0 and the d=0 early exit at common.h:67 --
        the safe boundary.
        """
        mu_now = self.tail_mu_current()
        self.tail_mu_in_force = mu_now
        mu_e = self.tail_gate * mu_now
        # P34-A: apply per-bucket mu scale to mid-degree nets.
        if self.tail_mu_mid_scale != 1.0:
            counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
                dtype=torch.int64)
            mid = ((counts >= self.tail_degree_min)
                   & (counts <= self.tail_mu_mid_kmax)
                   & (self.net_mask != 0))
            mu_e = torch.where(mid, mu_e * self.tail_mu_mid_scale, mu_e)
        self.tail_net_mu = mu_e
        self.moreau_op.net_weights = (
            (1.0 - mu_e) * self.net_weights).contiguous()
        self.tail_op.net_weights = (mu_e * self.net_weights).contiguous()

    # ------------------------------------------------------------------
    # Phase 4 F1: STWL Moreau rebuild + apply
    # ------------------------------------------------------------------

    def rebuild_stwl(self, pos):
        """Rebuild FLUTE trees for eligible nets (called once per outer).

        pos : float GPU tensor [2*num_nodes]  (cell positions)
        """
        if self.stwl_mode == "off" or self.stwl_op is None:
            return

        pin_pos_gpu = self.pin_pos_op(pos)
        pin_pos_cpu = pin_pos_gpu.detach().cpu().float()

        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            torch.int64).cpu()
        nw_cpu  = self.net_weights.detach().cpu().float()
        rn_cpu  = self.rho_net.detach().cpu().float()
        nm_cpu  = self.net_mask.cpu()

        self.stwl_op.rebuild(
            pin_pos_cpu, nw_cpu, rn_cpu,
            counts, net_mask_override=nm_cpu)

        # Cache GPU weight mask (0 for STWL nets, 1 otherwise)
        device = self.lam.device
        dtype  = self.net_weights.dtype
        num_nets = int(self.net_weights.numel())
        self._stwl_weight_mask = self.stwl_op.weight_mask(
            num_nets, dtype, device)

        # Cache GPU pin mask for λ zeroing
        if self.stwl_op.has_edges():
            self._stwl_pin_mask_gpu = self.stwl_op.stwl_pin_mask_gpu(device)
        else:
            self._stwl_pin_mask_gpu = None

        logging.info(
            "ALM STWL rebuild: mode=%s k=[%d,%d] stwl_nets=%d edges=%d",
            self.stwl_mode, self.stwl_kmin, self.stwl_kmax,
            self.stwl_op._num_nets_rebuilt,
            self.stwl_op._num_edges_rebuilt)

    def _apply_stwl_moreau(self, pin_pos, lam, base_wl):
        """Add edge Moreau contribution and zero range-Moreau for STWL nets.

        Returns updated wl (scalar).  base_wl is the range-Moreau contribution
        computed with STWL weights already zeroed.
        """
        if (self.stwl_op is None or not self.stwl_op.has_edges()):
            return base_wl
        stwl_wl, _rho_d = self.stwl_op(pin_pos, lam)
        if stwl_wl.numel() == 1:
            stwl_wl = stwl_wl.reshape(())
        return base_wl + stwl_wl

    def _stwl_apply_weight_mask(self, w):
        """Return w with STWL nets zeroed (multiplication by cached mask)."""
        if self._stwl_weight_mask is None:
            return w
        return (w * self._stwl_weight_mask.to(dtype=w.dtype,
                                                device=w.device)).contiguous()

    # ------------------------------------------------------------------

    def _wirelength_term(self, pin_pos, lam, rho_net):
        """Moreau WL (+ tail when on).  Calibration uses lam=0.

        off: Moreau only, no refresh, no tail op -- the four caliber
        call sites stay bit-identical to the pre-S1 Moreau-only path.
        """
        if self.tail_mode != "off":
            self._refresh_tail_weights()

        # STWL mode: zero range-Moreau weights for STWL nets and add edge Moreau
        if self.stwl_mode != "off" and self.stwl_op is not None and self.stwl_op.has_edges():
            saved_w = self.moreau_op.net_weights
            self.moreau_op.net_weights = self._stwl_apply_weight_mask(saved_w)
            wl, d = self.moreau_op(pin_pos, lam, rho_net)
            self.moreau_op.net_weights = saved_w
            wl = self._apply_stwl_moreau(pin_pos, lam, wl)
        else:
            wl, d = self.moreau_op(pin_pos, lam, rho_net)

        if self.tail_mode == "off":
            return wl, d
        tail_wl = self._eval_tail_wl(pin_pos)
        if tail_wl.numel() == 1:
            tail_wl = tail_wl.reshape(())
        return wl + tail_wl, d

    def _tail_gated_pin_mask(self):
        """True on pins (x then y) that belong to a degree-gated tail net."""
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        num_pins = int(self.flat_netpin.numel())
        gated = (self.tail_gate > 0)
        pin = torch.zeros(num_pins, dtype=torch.bool, device=self.lam.device)
        if int(counts.numel()) and int(self.flat_netpin.numel()):
            pin[self.flat_netpin.long()] = torch.repeat_interleave(
                gated.to(dtype=torch.bool), counts)
        return torch.cat([pin, pin])

    def assert_mu_one_gated_lambda_zero(self, tol=1e-12):
        """F3(a): nets with μ_e≈1 must keep λ ≡ 0.

        Only checks pins belonging to fully-gated (μ_e ≈ 1) nets,
        consistent with F3(b)'s mu_e >= 1-eps condition.  When
        tail_mu_mid_scale < 1, mid-bucket nets have reduced mu_e and are
        correctly excluded here.
        """
        if self.tail_mode == "off":
            return
        if self.tail_gate is None or self.tail_net_mu is None:
            return
        mu_e = self.tail_net_mu
        one_gated = (mu_e >= (1.0 - 1e-12)) & (self.tail_gate > 0)
        if not bool(one_gated.any()):
            return
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        num_pins = int(self.flat_netpin.numel())
        pin = torch.zeros(num_pins, dtype=torch.bool, device=self.lam.device)
        if int(counts.numel()) and int(self.flat_netpin.numel()):
            pin[self.flat_netpin.long()] = torch.repeat_interleave(
                one_gated.to(dtype=torch.bool), counts)
        mask = torch.cat([pin, pin])
        if not bool(mask.any()):
            return
        max_abs = float(self.lam[mask].abs().max())
        if max_abs > tol:
            raise RuntimeError(
                "ALM tail F3(a): mu_e=1 net lambda max-abs=%g > %g"
                % (max_abs, tol))

    def per_net_side_force_identity(self, pos, atol=1e-3, max_nets=256):
        """F3(b): isolated per-net LSE side-force check, sharp/smooth split.

        Tail force is the analytic per-net LSE gradient
        g = (μ_e w_e) (softmax(x/γ) − softmax(−x/γ)), never a full-graph
        backward (shared pins would mix nets).  Moreau is the weight
        identity plus last_d ≈ 0 on μ_e=1 pins -- no full-graph Moreau
        backward.  Equality ±μw applies only on sharp axes.
        """
        gamma = (0.0 if self.gamma_tail is None
                 else float(self.gamma_tail))
        empty = {
            "ok": True, "n_checked": 0, "n_sharp": 0, "n_smooth": 0,
            "max_tail_resid": 0.0, "gamma": gamma,
        }
        if self.tail_mode == "off":
            return empty
        if self.tail_entmax_alpha > 1.0 or self.tail_dual == "entropy":
            # Softmax ±μw identity is LSE-only.  Custom geometries keep the
            # Moreau weight split and a mass-1 check; they do not claim ±μw.
            self._refresh_tail_weights()
            empty["gamma"] = gamma
            empty["geom"] = ("entmax" if self.tail_entmax_alpha > 1.0
                             else "entropy_pd")
            return empty
        self._refresh_tail_weights()
        pin_pos = self.pin_pos_op(pos).detach()
        num_pins = int(pin_pos.numel() // 2)
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        n_nets = int(counts.numel())
        idx = self.flat_netpin.long()
        device = pin_pos.device
        dtype = pin_pos.dtype
        mu_e = self.tail_net_mu
        weights = self.net_weights
        want_moreau = ((1.0 - mu_e) * weights).contiguous()
        if not torch.allclose(
                self.moreau_op.net_weights, want_moreau, atol=1e-6, rtol=0.0):
            delta = float(
                (self.moreau_op.net_weights - want_moreau).abs().max())
            raise RuntimeError(
                "ALM tail moreau weight identity failed: max-abs=%g" % delta)

        d = self.last_d
        if d is None:
            _wl, d = self.moreau_op(
                pin_pos, self.lam.detach(), self.rho_net)
            d = d.detach()
        gated = (mu_e >= (1.0 - 1e-12)) & (self.tail_gate > 0)
        if bool(gated.any()):
            pin_g = torch.zeros(
                num_pins, dtype=torch.bool, device=device)
            pin_g[idx] = torch.repeat_interleave(
                gated.to(dtype=torch.bool), counts)
            d_mask = torch.cat([pin_g, pin_g])
            if bool(d_mask.any()):
                d_abs = float(d[d_mask].abs().max())
                if d_abs > 1e-6:
                    raise RuntimeError(
                        "ALM tail F3(b): μ=1 last_d max-abs=%g > 1e-6"
                        % d_abs)

        net_of_pin = torch.repeat_interleave(
            torch.arange(n_nets, device=device, dtype=torch.int64), counts)

        def _axis_span(pin_axis):
            v = pin_axis[idx]
            amin = torch.full((n_nets,), float("inf"), dtype=dtype, device=device)
            amax = torch.full((n_nets,), float("-inf"), dtype=dtype, device=device)
            amin.scatter_reduce_(
                0, net_of_pin, v, reduce="amin", include_self=True)
            amax.scatter_reduce_(
                0, net_of_pin, v, reduce="amax", include_self=True)
            return torch.where(counts > 0, amax - amin, torch.zeros_like(amax))

        span_x = _axis_span(pin_pos[:num_pins])
        span_y = _axis_span(pin_pos[num_pins:])
        span_max = torch.maximum(span_x, span_y)
        valid = (self.net_mask != 0) & (counts >= 2)
        n_valid = int(valid.sum())
        if n_valid == 0:
            return empty
        n_take = n_valid if n_valid <= int(max_nets) else int(max_nets)
        score = span_max / max(gamma, 1e-30)
        score = torch.where(
            valid, score, torch.full_like(score, float("-inf")))
        order_key = score * float(n_nets + 1) - torch.arange(
            n_nets, device=device, dtype=score.dtype)
        chosen = torch.topk(
            order_key, n_take, largest=True, sorted=True).indices.tolist()

        gamma_sm = max(gamma, float(torch.finfo(dtype).tiny))
        gamma_nets = None
        if self.tail_gamma_kref > 0.0:
            gamma_nets = self.gamma_per_net()
        sharp_thr = 1.0 - 1e-3
        failures = []
        n_checked = 0
        n_sharp = 0
        n_smooth = 0
        max_tail_resid = 0.0

        for e in chosen:
            e = int(e)
            lo = int(self.netpin_start[e])
            hi = int(self.netpin_start[e + 1])
            pins = idx[lo:hi]
            if int(pins.numel()) < 2:
                continue
            mu = float(mu_e[e])
            we = float(weights[e])
            tail_bound = mu * we + atol
            tail_target = mu * we
            saw_axis = False
            net_sharp = False
            for axis, off in (("x", 0), ("y", num_pins)):
                coords = pin_pos[off + pins]
                cmin = coords.min()
                cmax = coords.max()
                span = float(cmax - cmin)
                scale = max(float(cmax.abs()), float(cmin.abs()), 1.0)
                if span <= 32.0 * float(torch.finfo(coords.dtype).eps) * scale:
                    continue
                saw_axis = True
                g_e = (float(gamma_nets[e]) if gamma_nets is not None
                       else gamma_sm)
                g_e = max(g_e, float(torch.finfo(dtype).tiny))
                a = torch.softmax(coords / g_e, dim=0)
                b = torch.softmax((-coords) / g_e, dim=0)
                g = (mu * we) * (a - b)
                min_local = coords == cmin
                max_local = coords == cmax
                sum_max_t = float(g[max_local].sum())
                sum_min_t = float(g[min_local].sum())
                resid = max(abs(sum_max_t - tail_target),
                            abs(sum_min_t + tail_target))
                if resid > max_tail_resid:
                    max_tail_resid = resid
                if abs(sum_max_t) > tail_bound or abs(sum_min_t) > tail_bound:
                    failures.append(
                        "net %d %s tail-bound max=%g min=%g bound=%g"
                        % (e, axis, sum_max_t, sum_min_t, tail_bound))
                min_mass = float(b[min_local].sum())
                max_mass = float(a[max_local].sum())
                if min_mass >= sharp_thr and max_mass >= sharp_thr:
                    net_sharp = True
                    # The sharpness gate admits M >= 1-1e-3, where the identity
                    # is only worth mu*w*((1-M)+B) -- up to 2e-3 on a 2-pin net,
                    # twice a flat atol.  Compare against that exact bound plus
                    # atol for float noise; see tail_eq_slack.
                    eq_slack = max(
                        tail_eq_slack(mu * we, max_mass,
                                      float(b[max_local].sum())),
                        tail_eq_slack(mu * we, min_mass,
                                      float(a[min_local].sum())))
                    if resid > atol + eq_slack:
                        failures.append(
                            "net %d %s tail-eq max=%g min=%g want ±%g resid=%g "
                            "tol=%g (atol %g + slack %g)"
                            % (e, axis, sum_max_t, sum_min_t, tail_target,
                               resid, atol + eq_slack, atol, eq_slack))
            if not saw_axis:
                continue
            n_checked += 1
            if net_sharp:
                n_sharp += 1
            else:
                n_smooth += 1
        if failures:
            raise RuntimeError(
                "ALM tail per-net side force failed: %s" % (failures[:6],))
        return {
            "ok": True,
            "n_checked": n_checked,
            "n_sharp": n_sharp,
            "n_smooth": n_smooth,
            "max_tail_resid": max_tail_resid,
            "gamma": gamma,
        }

    def envelope_active_pin_mask(self):
        """G-1: pins whose net still has Moreau weight (μ_e < 1).

        Derived from the LIVE moreau_op.net_weights, not from the static
        degree gate, so it is phase-aware for free: in S2 phase 2 mu_e is 0
        everywhere, the full w is back on Moreau, and the mask covers every
        net with a positive weight again.
        """
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        num_pins = int(self.flat_netpin.numel())
        net_active = self.moreau_op.net_weights > 0
        pin = torch.zeros(num_pins, dtype=torch.bool,
                          device=self.moreau_op.net_weights.device)
        if int(counts.numel()) and int(self.flat_netpin.numel()):
            pin[self.flat_netpin.long()] = torch.repeat_interleave(
                net_active.to(dtype=torch.bool), counts)
        return torch.cat([pin, pin])

    @staticmethod
    def _parse_density_model(alm):
        model = alm.get("density_model", "eplace")
        if model not in ("phr", "eplace"):
            raise ValueError(
                "alm.density_model must be 'phr' or 'eplace', got %r" % (model,))
        return model

    @staticmethod
    def _validate_eplace_keys(alm, placedb, params):
        """Fail-fast matrix for density_model=eplace. No silent fallback."""
        transport_mode = alm.get("transport_mode", "legacy")
        if transport_mode != "legacy":
            raise ValueError(
                "density_model='eplace' requires transport_mode='legacy'; "
                "got %r" % (transport_mode,))
        cap_util_scale = float(alm.get("cap_util_scale", 0.0))
        if cap_util_scale > 0.0:
            raise ValueError(
                "density_model='eplace' requires cap_util_scale==0; got %r"
                % (cap_util_scale,))
        density_metric = alm.get("density_metric", "identity")
        if density_metric != "identity":
            raise ValueError(
                "density_model='eplace' requires density_metric='identity'; "
                "got %r" % (density_metric,))
        cap_anchor_mode = alm.get("cap_anchor_mode", "legacy")
        if cap_anchor_mode != "legacy":
            raise ValueError(
                "density_model='eplace' requires cap_anchor_mode='legacy'; "
                "got %r" % (cap_anchor_mode,))
        constraint_kernel = alm.get("constraint_kernel", "triangle")
        if constraint_kernel == "electric_exact":
            raise ValueError(
                "density_model='eplace' is incompatible with "
                "constraint_kernel='electric_exact'")
        if int(getattr(params, "enable_fillers", 1)) == 0:
            raise ValueError(
                "density_model='eplace' requires enable_fillers=1")
        if int(placedb.num_filler_nodes) == 0:
            raise ValueError(
                "density_model='eplace' requires placedb.num_filler_nodes>0")
        regions = getattr(placedb, "regions", None)
        if regions:
            raise ValueError(
                "density_model='eplace' does not support fence regions; "
                "placedb.regions is nonempty")

    def _init_eplace_density(self, data_collections, placedb):
        """Construct overflow referee + ElectricPotential with fillers.

        Kwargs copied from PlaceObj.build_electric_potential (no PlaceObj call).
        Skips TriangleDensity / ElectricConstraint / C1,C2.
        """
        import dreamplace.ops.electric_potential.electric_potential as electric_potential

        self.overflow_op = electric_overflow.ElectricOverflow(
            node_size_x=data_collections.node_size_x,
            node_size_y=data_collections.node_size_y,
            bin_center_x=data_collections.bin_center_x_padded(
                placedb, 0, self.num_bins_x),
            bin_center_y=data_collections.bin_center_y_padded(
                placedb, 0, self.num_bins_y),
            target_density=data_collections.target_density,
            xl=placedb.xl,
            yl=placedb.yl,
            xh=placedb.xh,
            yh=placedb.yh,
            bin_size_x=self.bin_size_x,
            bin_size_y=self.bin_size_y,
            num_movable_nodes=placedb.num_movable_nodes,
            num_terminals=placedb.num_terminals,
            num_filler_nodes=0,
            padding=0,
            deterministic_flag=int(self.params.deterministic_flag),
            sorted_node_map=data_collections.sorted_node_map,
            movable_macro_mask=data_collections.movable_macro_mask)

        target_density = data_collections.target_density.item()
        self.eplace_op = electric_potential.ElectricPotential(
            node_size_x=data_collections.node_size_x,
            node_size_y=data_collections.node_size_y,
            bin_center_x=data_collections.bin_center_x_padded(
                placedb, 0, self.num_bins_x),
            bin_center_y=data_collections.bin_center_y_padded(
                placedb, 0, self.num_bins_y),
            target_density=target_density,
            xl=placedb.xl,
            yl=placedb.yl,
            xh=placedb.xh,
            yh=placedb.yh,
            bin_size_x=self.bin_size_x,
            bin_size_y=self.bin_size_y,
            num_movable_nodes=placedb.num_movable_nodes,
            num_terminals=placedb.num_terminals,
            num_filler_nodes=placedb.num_filler_nodes,
            padding=0,
            deterministic_flag=self.params.deterministic_flag,
            sorted_node_map=data_collections.sorted_node_map,
            movable_macro_mask=data_collections.movable_macro_mask,
            fast_mode=self.params.RePlAce_skip_energy_flag,
            region_id=None,
            fence_regions=None,
            node2fence_region_map=data_collections.node2fence_region_map,
            placedb=placedb)

        dtype = data_collections.pos[0].dtype
        device = data_collections.pos[0].device
        self.density_weight = torch.zeros(1, dtype=dtype, device=device)
        self.last_d = None
        self.last_g = None
        self.last_act = None
        self.last_wl = None
        self.last_phr = None
        self.last_obj = None
        self.last_e_t = None
        self.last_e = None
        self.last_precond = None
        self.last_grad_wl_inf = None
        self.A_mov = float(
            data_collections.node_areas[:placedb.num_movable_nodes].sum())

    def _validate_transport_keys(self, alm, placedb):
        """R14 spec 5.2 fail-fast matrix.  No silent clamp, no silent fallback."""
        q = float(alm.get("transport_force_ratio", 0.0))
        s_f = float(alm.get("transport_filler_scale", 1.0))
        n_c = int(alm.get("transport_num_bins", 128))
        screen = float(alm.get("transport_screen", 0.0))
        ov_hi = float(alm.get("transport_ov_hi", 0.30))
        ov_lo = float(alm.get("transport_ov_lo", 0.10))
        mu_tail = float(alm.get("transport_mu_tail", 0.15))
        for name, value in (("transport_force_ratio", q),
                            ("transport_filler_scale", s_f),
                            ("transport_screen", screen),
                            ("transport_ov_hi", ov_hi),
                            ("transport_ov_lo", ov_lo),
                            ("transport_mu_tail", mu_tail)):
            if not math.isfinite(value):
                raise ValueError("alm.%s must be finite, got %r" % (name, value))
        if not q > 0.0:
            raise ValueError(
                "transport_mode='poisson_filler' requires "
                "transport_force_ratio > 0; got %r" % (q,))
        if not 0.0 <= s_f <= 1.0:
            raise ValueError(
                "alm.transport_filler_scale must lie in [0, 1]; got %r" % (s_f,))
        if screen < 0.0:
            # negative kappa can drive some Lambda[u,v] to zero or below
            raise ValueError(
                "alm.transport_screen must be >= 0; got %r" % (screen,))
        if n_c not in (64, 128, 256):
            raise ValueError(
                "alm.transport_num_bins must be one of {64, 128, 256}; got %r"
                % (n_c,))
        if int(placedb.num_bins_x) % n_c or int(placedb.num_bins_y) % n_c:
            raise ValueError(
                "alm.transport_num_bins=%d must divide num_bins_x=%d and "
                "num_bins_y=%d" % (n_c, placedb.num_bins_x, placedb.num_bins_y))
        if not 0.0 <= ov_lo < ov_hi <= 1.0:
            raise ValueError(
                "alm.transport_ov_lo/hi must satisfy 0 <= lo < hi <= 1; "
                "got lo=%r hi=%r" % (ov_lo, ov_hi))
        if not 0.0 < mu_tail <= 1.0:
            # R1 floor: the bridge is a terminal-state property, so the
            # transport force must stay on for the whole run.
            raise ValueError(
                "alm.transport_mu_tail must satisfy 0 < tail <= 1 in the "
                "poisson_filler mode; got %r" % (mu_tail,))
        self.transport_q = q
        self.transport_filler_scale = s_f
        self.transport_num_bins = n_c
        self.transport_screen = screen
        self.transport_ov_hi = ov_hi
        self.transport_ov_lo = ov_lo
        self.transport_mu_tail = mu_tail

    def _build_transport(self, pos):
        """Construct the transport op (opt-in only; spec 5.1 branch contract)."""
        placedb = self.placedb
        n_c = self.transport_num_bins
        # D01: fixed macros do not go through CIC.  A second, read-only
        # ElectricOverflow instance builds the coarse fixed map through the
        # protected fixed_density_map path; num_filler_nodes=0 keeps it on the
        # else branch, so the impacted-bin ints stay Python ints (1.4 trap).
        coarse = electric_overflow.ElectricOverflow(
            node_size_x=self.data_collections.node_size_x,
            node_size_y=self.data_collections.node_size_y,
            bin_center_x=self.data_collections.bin_center_x_padded(
                placedb, 0, n_c),
            bin_center_y=self.data_collections.bin_center_y_padded(
                placedb, 0, n_c),
            target_density=self.data_collections.target_density,
            xl=placedb.xl,
            yl=placedb.yl,
            xh=placedb.xh,
            yh=placedb.yh,
            bin_size_x=(placedb.xh - placedb.xl) / n_c,
            bin_size_y=(placedb.yh - placedb.yl) / n_c,
            num_movable_nodes=placedb.num_movable_nodes,
            num_terminals=placedb.num_terminals,
            num_filler_nodes=0,
            padding=0,
            deterministic_flag=int(self.params.deterministic_flag),
            sorted_node_map=self.data_collections.sorted_node_map,
            movable_macro_mask=self.data_collections.movable_macro_mask)
        coarse.compute_initial_density_map(pos)
        fixed_map = coarse.initial_density_map.detach().clone()

        self.transport_op = alm_slack_transport.ALMSlackTransport(
            node_size_x=self.data_collections.node_size_x,
            node_size_y=self.data_collections.node_size_y,
            node_areas=self.data_collections.node_areas,
            xl=placedb.xl, yl=placedb.yl, xh=placedb.xh, yh=placedb.yh,
            num_movable_nodes=placedb.num_movable_nodes,
            num_terminals=placedb.num_terminals,
            num_filler_nodes=placedb.num_filler_nodes,
            num_nodes=placedb.num_nodes,
            num_bins=n_c,
            target_density=self.rho_t,
            filler_scale=self.transport_filler_scale,
            screen=self.transport_screen,
            fixed_map=fixed_map,
            dtype=pos.dtype,
            device=pos.device)
        return self.transport_op

    def calibrate_mu0(self, pos, q):
        """mu0 = q * ||grad W^M||_1 / max(||grad E_T||_1, eps)   (spec 2.5).

        No fallback branch: R13c showed max(formula, fallback) silently bypassed
        the intended sigma0 dispatch.  `floor` here is underflow protection only,
        and used != formula raises a WARNING + tripwire.
        """
        eps = 1e-30
        # same ||grad WL||_1 reading as calibrate_sigma0 (zero-lambda caliber;
        # Moreau+tail when tail_mode!='off', Moreau-only and bit-identical off)
        pin_pos = self.pin_pos_op(pos)
        wl, _d = self._wirelength_term(
            pin_pos, torch.zeros_like(self.lam), self.rho_net)
        if pos.grad is not None:
            pos.grad.zero_()
        wl.backward()
        wl_l1 = float(pos.grad.norm(p=1)) if pos.grad is not None else 0.0

        pos_t = pos.detach().clone().requires_grad_(True)
        energy = self.transport_op(pos_t)
        energy.backward()
        et_l1 = float(pos_t.grad.norm(p=1)) if pos_t.grad is not None else 0.0

        formula = q * self.mu0_numerator(wl_l1) / max(et_l1, eps)
        used = formula
        logging.info(
            "ALM mu0 formula=%g floor=%g used=%g (||dWM||1=%g ||dE_T||1=%g) "
            "mu0_mode=%s num_measured=%g num_satmass=%g" %
            (formula, eps, used, wl_l1, et_l1,
             self.mu0_mode, wl_l1, self.saturated_dual_mass()))
        if used != formula:
            logging.warning(
                "ALM mu0 BYPASS TRIPWIRE: used=%g != formula=%g" % (used, formula))
        self.mu0 = float(used)
        return float(used), wl_l1, et_l1

    def saturated_dual_mass(self):
        """R18-D: 4 * sum_e w_e over active nets.

        The Moreau dual is bounded per net and per axis by w_e on each of the
        two saturated sides, so the L1 mass of a fully saturated multiplier is
        2 axes * 2 sides * sum_e w_e.
        """
        active = self.net_mask != 0
        return 4.0 * float(self.net_weights[active].sum())

    def mu0_numerator(self, wl_l1):
        """R18-D: measured ||grad W^M||_1, or the saturated dual mass."""
        if self.mu0_mode == "satmass":
            return self.saturated_dual_mass()
        return float(wl_l1)

    def set_mu(self, mu):
        self.mu = float(mu)

    def mu_schedule(self, ov_ref):
        """mu_k = mu0 * [tail + (1-tail)*clip((ov_ref - lo)/(hi - lo), 0, 1)].

        Spec 2.6 B06 semantics: clip saturates to 1 at ov >= ov_hi, so ov_hi is
        the threshold at which decay BEGINS, not where full dose starts.
        """
        lo, hi = self.transport_ov_lo, self.transport_ov_hi
        tail = self.transport_mu_tail
        frac = (float(ov_ref) - lo) / (hi - lo)
        frac = min(1.0, max(0.0, frac))
        return self.mu0 * (tail + (1.0 - tail) * frac)

    def _refresh_inactive_net_mask_snapshot(self):
        """Refresh the derived inactive mask and its live-tensor snapshot."""
        mask = self.net_mask
        object.__setattr__(self, "_net_mask_snapshot_ref", mask)
        object.__setattr__(self, "_net_mask_snapshot_data_ptr", mask.data_ptr())
        object.__setattr__(self, "_net_mask_snapshot_version",
                           int(mask._version))
        object.__setattr__(self, "_inactive_net_mask", mask == 0)

    def _sync_net_mask_consumers(self):
        """Retarget every op that keeps a direct net_mask tensor reference."""
        mask = self.net_mask
        moreau_op = getattr(self, "moreau_op", None)
        if moreau_op is not None:
            moreau_op.net_mask = mask
        tail_op = getattr(self, "tail_op", None)
        if tail_op is not None:
            tail_op.net_mask = mask
        stwl_op = getattr(self, "stwl_op", None)
        if stwl_op is not None:
            stwl_op.net_mask = mask.cpu()

    def _validate_inactive_net_mask_snapshot(self):
        mask = self.net_mask
        if (mask is not self._net_mask_snapshot_ref
                or mask.data_ptr() != self._net_mask_snapshot_data_ptr
                or int(mask._version) != self._net_mask_snapshot_version):
            self._refresh_inactive_net_mask_snapshot()
            self._sync_net_mask_consumers()

    def _rebuild_rho_net(self):
        """Rebuild per-net rho after supported net-mask changes.

        The supported range is limited to ``rho_net``/the inactive mask and the
        direct ``net_mask`` references of the Moreau, tail, and STWL ops:
        rebinding ``self.net_mask`` and ordinary PyTorch in-place writes make
        those consumers follow the live mask before rho is rebuilt.

        ``tail_gate``, TSRF ``eligible_e``, and the masks held by DP ops
        (GlobalSwap, KReorder, and ISM) are construction-time snapshots.  This
        matches 045ca8e baseline behavior and is outside this contract.  Writes
        through ``.data`` or a native raw pointer are also unsupported because
        they may not advance ``_version``; no runtime generation/hash mechanism
        is provided for such writes.
        """
        self._validate_inactive_net_mask_snapshot()
        # R18-C: "degree" reuses the same frozen-s_e division branch as "span";
        # only the way s_e is measured differs (calibrate_rho_net_scale).
        use_scale = (self.rho_net_scale in ("span", "degree")
                     and self.rho_net_scale_frozen)
        if use_scale and self.rho_net_scale_anneal == "rho":
            # R19: what was frozen is the base b_e; the effective s_e is
            # rebuilt at the live homotopy progress on every rho_bar move.
            self.s_net = self._anneal_s_net()
        if not use_scale and self.rho_mid_h == 1.0:
            rho_buffer = self.__dict__.get("rho_net")
            if rho_buffer is None:
                rho_buffer = torch.empty_like(self.net_weights)
                object.__setattr__(self, "rho_net", rho_buffer)
            if self.per_net_rho:
                torch.mul(self.net_weights, self.rho_bar, out=rho_buffer)
            else:
                rho_buffer.fill_(float(self.rho_bar))
            rho_buffer.masked_fill_(self._inactive_net_mask, 1.0)
            return
        if not use_scale:
            if self.per_net_rho:
                rho_net = self.net_weights * self.rho_bar
            else:
                rho_net = torch.full_like(self.net_weights, float(self.rho_bar))
        else:
            rho_net = self.net_weights * self.rho_bar / self.s_net.clamp(
                min=self.rho_net_scale_smin)
        # P34-B: apply per-bucket rho multiplier to mid-degree nets.
        # IMPORTANT: do NOT multiply (1-mu) into rho_net — the Moreau kernel
        # divides lam and the objective by rho_e, so a (1-mu) factor would
        # divide by zero when mu_e=1.
        if self.rho_mid_h != 1.0:
            counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
                dtype=torch.int64)
            mid = ((counts >= self.rho_mid_kmin)
                   & (counts <= self.rho_mid_kmax)
                   & (self.net_mask != 0))
            rho_net = torch.where(mid, rho_net * self.rho_mid_h, rho_net)
        rebuilt = torch.where(
            self._inactive_net_mask, torch.ones_like(rho_net), rho_net)
        rho_buffer = self.__dict__.get("rho_net")
        if rho_buffer is None or rho_buffer.shape != rebuilt.shape:
            object.__setattr__(self, "rho_net", rebuilt)
        else:
            rho_buffer.copy_(rebuilt)

    def set_rho_homotopy(self, rho0, rho_end):
        """R19: pin the endpoints the anneal progress p is measured against.

        Called once, before the first set_rho_bar, so that outer 0 sits at
        p == 0 exactly.  Until it is called, anneal_progress() returns 0, i.e.
        the un-annealed R18 base -- never a silently different scale.
        """
        self.rho_homotopy_rho0 = float(rho0)
        self.rho_homotopy_rho_end = float(rho_end)
        self._rebuild_rho_net()

    def anneal_progress(self):
        """p = clip(log(rho_bar/rho0) / log(rho_end/rho0), 0, 1).

        The endpoints are snapped on a relative tolerance rather than compared
        exactly: rho_bar is stored at the tensor dtype (float32 in production),
        so rho_bar == rho_end round-trips to a ratio that is off by ~1e-8 and
        would leave p at 1-3e-9 -- enough to make s_e = b_e^(1-p) miss 1.0 by
        a few ulp and break the "terminal stiffness equals ctrl" contract.
        1e-6 is ~10x float32 eps and ~5 orders below the smallest homotopy
        step (sqrt(kappa_rho) ~ 1.07), so it can only fire at a true endpoint.
        """
        r0 = self.rho_homotopy_rho0
        r_end = self.rho_homotopy_rho_end
        rb = float(self.rho_bar)
        if r0 is None or r_end is None or r0 <= 0.0 or r_end <= 0.0 or rb <= 0.0:
            return 0.0
        span = math.log(r_end / r0)
        if span <= 0.0:
            return 1.0
        if rb <= r0 * (1.0 + 1e-6):
            return 0.0
        if rb >= r_end * (1.0 - 1e-6):
            return 1.0
        return min(1.0, max(0.0, math.log(rb / r0) / span))

    def _anneal_s_net(self):
        """R19: s_e(p) = b_e^(1-p), with both endpoints short-circuited.

        p == 0 returns b_e itself and p == 1 returns exactly ones, so the two
        anchor arms (R18-AC static degree, and ctrl stiffness) are reproduced
        bit-for-bit rather than through a pow() that only rounds to them.
        """
        p = self.anneal_progress()
        self.rho_anneal_p = p
        if p <= 0.0:
            s_e = self.s_net_base.clone()
        elif p >= 1.0:
            s_e = torch.ones_like(self.s_net_base)
        else:
            s_e = self.s_net_base.pow(1.0 - p)
        active = self.net_mask != 0
        return torch.where(active, s_e, torch.ones_like(s_e))

    def set_rho_bar(self, rho_bar):
        if getattr(self, "rho_held", False):
            return
        if torch.is_tensor(rho_bar):
            self.rho_bar.copy_(rho_bar.to(
                dtype=self.rho_bar.dtype, device=self.rho_bar.device))
        else:
            self.rho_bar.fill_(rho_bar)
        self._rebuild_rho_net()

    def effective_n_eff(self):
        """Return the effective net count for the rho homotopy schedule.

        net_mask  → max(net_mask.sum(), 1)      (active nets only; S1δ-B default)
        twice_nets → 2 * max(net_mask.numel(), 1) (2 × total nets;  S1δ-C1 probe)
        """
        if self.n_eff_mode == "net_mask":
            return max(int(self.net_mask.sum().item()), 1)
        if self.n_eff_mode == "twice_nets":
            return 2 * max(int(self.net_mask.numel()), 1)
        raise ValueError(
            "alm.n_eff_mode must be 'net_mask' or 'twice_nets', got %r"
            % (self.n_eff_mode,))

    @torch.no_grad()
    def calibrate_rho_net_scale(self, pos):
        """Freeze s_e once: from the x0 dual-axis span, or from net degree."""
        if self.density_model != "eplace" or self.rho_net_scale == "off":
            return
        if self.rho_net_scale_frozen:
            raise RuntimeError(
                "calibrate_rho_net_scale may be called only once "
                "(s_e is frozen at x0)")
        if self.rho_net_scale == "degree":
            # R18-C: curvature-matching scale.  t_e = t_bar * s_e with
            # s_e = k_e/2 gives t_e = k_e*gamma/4 at t_bar0 = gamma0/2, the
            # 2-pin curvature match diluted by 1/k.  No pin coordinates are
            # read, but the freeze entry point and the frozen flag are the
            # span ones, so the one-shot contract is identical.
            counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
                dtype=torch.int64)
            active = self.net_mask != 0
            raw = 0.5 * counts.to(dtype=self.net_weights.dtype)
            clipped = (raw < self.rho_net_scale_smin) | (
                raw > self.rho_net_scale_smax)
            n_active = int(active.sum())
            self.rho_net_scale_clip_frac = (
                0.0 if n_active == 0
                else float(int((clipped & active).sum())) / float(n_active))
            s_e = raw.clamp(min=self.rho_net_scale_smin,
                            max=self.rho_net_scale_smax)
            self.s_net = torch.where(active, s_e, torch.ones_like(s_e))
            # R19: freeze the BASE here; with anneal=rho the effective s_e is
            # re-derived from it on every rho_bar move (p == 0 => identical).
            self.s_net_base = self.s_net.clone()
            self.u_bar = 0.0
            self.u_bar_stat = "degree"
            self.rho_net_scale_frozen = True
            self._rebuild_rho_net()
            return
        pin_pos = self.pin_pos_op(pos).detach()
        num_pins = pin_pos.numel() // 2
        pin_x = pin_pos[:num_pins]
        pin_y = pin_pos[num_pins:]
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        n_nets = int(counts.numel())
        idx = self.flat_netpin.long()
        net_of_pin = torch.repeat_interleave(
            torch.arange(n_nets, device=pin_pos.device, dtype=torch.int64),
            counts)
        dtype = pin_pos.dtype
        device = pin_pos.device

        def axis_span(pin_axis):
            v = pin_axis[idx]
            amin = torch.full((n_nets,), float("inf"), dtype=dtype, device=device)
            amax = torch.full((n_nets,), float("-inf"), dtype=dtype, device=device)
            amin.scatter_reduce_(
                0, net_of_pin, v, reduce="amin", include_self=True)
            amax.scatter_reduce_(
                0, net_of_pin, v, reduce="amax", include_self=True)
            span = amax - amin
            return torch.where(counts > 0, span, torch.zeros_like(span))

        u_e = 0.5 * (axis_span(pin_x) + axis_span(pin_y))
        active = self.net_mask != 0
        typical = active & (counts >= 2)
        if int(typical.sum()) == 0:
            u_bar = 0.0
        else:
            # C1-median: typical-net span, not the long-net-pulled mean.
            u_bar = float(u_e[typical].median())
        self.u_bar = u_bar
        self.u_bar_stat = "median"
        s_e = torch.ones_like(self.net_weights)
        if u_bar != 0.0:
            s_e = (u_e / u_bar).clamp(
                min=self.rho_net_scale_smin, max=self.rho_net_scale_smax)
            s_e = torch.where(active, s_e, torch.ones_like(s_e))
        self.s_net = s_e
        self.rho_net_scale_frozen = True
        self._rebuild_rho_net()

    @torch.no_grad()
    def collapse_frac_stats(self, pin_pos, d=None):
        """Observational collapse fraction from q=z-d. Does not run Moreau."""
        if d is None:
            d = self.last_d
        if d is None:
            raise RuntimeError(
                "collapse_frac_stats requires last_d; run Moreau first")
        pin_pos = pin_pos.detach()
        d = d.detach()
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        n_nets = int(counts.numel())
        num_pins = pin_pos.numel() // 2
        idx = self.flat_netpin.long()
        net_of_pin = torch.repeat_interleave(
            torch.arange(n_nets, device=pin_pos.device, dtype=torch.int64),
            counts)
        rho_id = torch.ones(num_pins, dtype=pin_pos.dtype, device=pin_pos.device)
        rho_id[idx] = torch.repeat_interleave(self.rho_net, counts)
        rho_pin = torch.cat([rho_id, rho_id], dim=0)
        z = pin_pos + self.lam / rho_pin
        q = z - d
        scale = max(1.0, float(q.detach().abs().mean()))
        atol = 32.0 * float(torch.finfo(q.dtype).eps) * scale
        valid = (self.net_mask != 0) & (counts >= 2)
        n_collapsed = 0
        n_valid = 0
        collapsed_masks = []
        for off in (0, num_pins):
            axis = q[off:off + num_pins]
            v = axis[idx]
            amin = torch.full(
                (n_nets,), float("inf"), dtype=q.dtype, device=q.device)
            amax = torch.full(
                (n_nets,), float("-inf"), dtype=q.dtype, device=q.device)
            amin.scatter_reduce_(
                0, net_of_pin, v, reduce="amin", include_self=True)
            amax.scatter_reduce_(
                0, net_of_pin, v, reduce="amax", include_self=True)
            collapsed = ((amax - amin) <= atol) & valid
            collapsed_masks.append(collapsed)
            n_collapsed += int(collapsed.sum())
            n_valid += int(valid.sum())
        frac = 0.0 if n_valid == 0 else float(n_collapsed) / float(n_valid)
        return {
            "collapse_frac": frac,
            "n_collapsed": n_collapsed,
            "n_valid": n_valid,
            "atol": float(atol),
            # R18 L0: per-axis per-net masks so the caller can split the
            # |rho.d| mass without re-running the span reduction.
            "collapsed": collapsed_masks,
            "valid": valid,
        }

    @torch.no_grad()
    def collapse_diag_stats(self, pin_pos, d=None):
        """Extend collapse_frac_stats with pin- and degree-weighted fractions.

        This is deliberately a diagnostic-only companion: the established
        collapse_frac_stats path stays unchanged for existing dual arms.
        """
        stats = self.collapse_frac_stats(pin_pos, d=d)
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        valid = stats["valid"]
        n_valid_pins = 0
        n_collapsed_pins = 0
        buckets = (
            ("deg2", counts == 2),
            ("deg3_5", (counts >= 3) & (counts <= 5)),
            ("deg6p", counts >= 6),
        )
        bucket_totals = {
            name: {"net": [0, 0], "pin": [0, 0]}
            for name, _mask in buckets
        }
        for collapsed in stats["collapsed"]:
            n_valid_pins += int(counts[valid].sum())
            n_collapsed_pins += int(counts[collapsed].sum())
            for name, mask in buckets:
                selected = valid & mask
                bucket_totals[name]["net"][0] += int(selected.sum())
                bucket_totals[name]["net"][1] += int((collapsed & mask).sum())
                bucket_totals[name]["pin"][0] += int(counts[selected].sum())
                bucket_totals[name]["pin"][1] += int(
                    counts[collapsed & mask].sum())
        stats["collapse_pin_frac"] = (
            0.0 if n_valid_pins == 0 else
            float(n_collapsed_pins) / float(n_valid_pins))
        for name, measures in bucket_totals.items():
            for measure, (total, collapsed) in measures.items():
                stats["collapse_%s_%s_frac" % (name, measure)] = (
                    0.0 if total == 0 else float(collapsed) / float(total))
        return stats

    @staticmethod
    def rho_parity_should_release(ov_hist, ov0):
        """D2 latch predicate. ov_hist is measured overflows only (no dummy 1.0).

        Release iff current ov is already below ov(o0) and the last two outer
        steps both decreased. Earliest True at length 3 (after outer 2).
        """
        if ov_hist is None or len(ov_hist) < 3:
            return False
        cur = float(ov_hist[-1])
        prev = float(ov_hist[-2])
        prev2 = float(ov_hist[-3])
        return cur < float(ov0) and cur < prev < prev2

    @staticmethod
    def wa_gamma_t(overflow, gamma, bin_size_x, bin_size_y):
        """Same shape as PlaceObj.update_gamma (no-fence)."""
        base = float(gamma) * (float(bin_size_x) + float(bin_size_y))
        coef = math.pow(10.0, (float(overflow) - 0.1) * 20.0 / 9.0 - 1.0)
        return base * coef

    def rho_from_wa_gamma(self, overflow, rho_end, gamma):
        t = self.gamma_t_scale * self.wa_gamma_t(
            overflow, gamma, self.bin_size_x, self.bin_size_y)
        t_min = 1.0 / max(float(rho_end), 1e-18)
        t = max(float(t), t_min, 1e-12)
        t_min_rows = float(getattr(self, "t_min_rows", 0.0))
        if t_min_rows > 0.0:
            # floors the base t_bar = 1/rho_bar; consumed from the next outer (computed after this outer's solve, same timing as the unfloored gamma path).
            t_floor = t_min_rows * float(self.placedb.row_height)
            if t < t_floor:
                t = t_floor
                if not getattr(self, "t_min_floor_logged", False):
                    logging.info(
                        "ALM t_min floor active outer=%d t=%g floor=%g" %
                        (getattr(self, "_current_outer", -1), t, t_floor))
                    self.t_min_floor_logged = True
        return 1.0 / t, t

    def resolve_tail_gamma(self, overflow, gamma=None):
        """Resolve LSE-tail gamma; gamma_t_scale never applies to this path."""
        if self.gamma_source == "analytic":
            gamma_base = (float(gamma) if gamma is not None
                          else float(getattr(self.params, "gamma", 4.0)))
            return self.wa_gamma_t(
                overflow, gamma_base, self.bin_size_x, self.bin_size_y)
        return gamma_tail_from_overflow(float(overflow))

    @staticmethod
    def rho_from_overflow_progress(overflow, ov0, stop_ov, rho0, rho_end):
        """Index the (rho0, rho_end) homotopy by overflow, not outer count.

        p = clip((ov0 - ov) / (ov0 - stop_ov), 0, 1)
        rho = rho0 * (rho_end / rho0)^p

        Endpoints stay the existing homotopy.  This is not t = γ_WA(ov).
        """
        ov = float(overflow)
        ov_ref = float(ov0)
        stop = float(stop_ov)
        r0 = float(rho0)
        r1 = float(rho_end)
        denom = ov_ref - stop
        if not math.isfinite(denom) or denom <= 1e-18:
            p = 1.0 if ov <= stop else 0.0
        else:
            p = (ov_ref - ov) / denom
            if p < 0.0:
                p = 0.0
            elif p > 1.0:
                p = 1.0
        if r0 <= 0.0:
            rho = r1 if p >= 1.0 else r0
        else:
            rho = r0 * ((r1 / r0) ** p)
        if r1 >= r0:
            rho = min(max(rho, r0), r1)
        else:
            rho = max(min(rho, r0), r1)
        return rho, p

    @staticmethod
    def rho_from_delta_invariant(
            overflow, ov0, stop_ov, W, W0, n_eff,
            rho, rho0, rho_end, kappa_rho, delta_end):
        """Return (new_rho, p, delta, t_inv).

        p and ρ_ov come from rho_from_overflow_progress (do not reimplement p).
        δ0 = (1/ρ0) * n_eff / W0
        δ(p) = δ0 * (δ_end/δ0)^p
        t_inv = δ(p) * W / n_eff
        ρ_target = ρ_ov * (W0 / W)     # equivalent; use this for the target
        then trust-region clip:
          lo = max(ρ0, ρ / κ_ρ)
          hi = min(ρ_end, ρ * κ_ρ)
          new_ρ = clip(ρ_target, lo, hi)
        """
        W_safe = max(float(W), 1e-18)
        W0_safe = max(float(W0), 1e-18)
        n_eff_safe = max(float(n_eff), 1e-18)
        kappa = float(kappa_rho) if float(kappa_rho) > 0 else 1.0

        rho_ov, p = PlaceObjALM.rho_from_overflow_progress(
            overflow, ov0, stop_ov, rho0, rho_end)

        r0 = float(rho0)
        r1 = float(rho_end)
        t0 = (1.0 / r0) if r0 > 1e-30 else 1e30
        delta0 = t0 * n_eff_safe / W0_safe
        d_end = float(delta_end)
        if delta0 > 1e-30 and d_end > 1e-30:
            delta = delta0 * ((d_end / delta0) ** p)
        else:
            delta = d_end

        t_inv = delta * W_safe / n_eff_safe

        rho_target = rho_ov * (W0_safe / W_safe)

        lo = max(r0, float(rho) / kappa)
        hi = min(r1, float(rho) * kappa)
        new_rho = max(lo, min(hi, rho_target))
        return new_rho, p, delta, t_inv

    def set_sigma(self, sigma):
        self.sigma = torch.as_tensor(
            sigma, dtype=self.nu.dtype, device=self.nu.device)

    def _build_cap(self, pos):
        """Build the legacy triangle cap or the exact electric fixed cap."""
        num_bins = self.num_bins_x * self.num_bins_y
        base = (self.bin_area if self.cap_fixed_mode == "legacy" else
                self.rho_t * self.bin_area)
        cap = torch.full((num_bins,), base, dtype=pos.dtype, device=pos.device)
        n_term = int(self.placedb.num_terminals)
        if n_term <= 0:
            return cap.clamp_(min=0)
        if self.cap_fixed_mode == "exact":
            self.overflow_op.compute_initial_density_map(pos)
            fixed = self.overflow_op.initial_density_map.detach().view(num_bins)
            return (cap - fixed).clamp_(min=0).contiguous()
        n = int(self.placedb.num_nodes)
        lo = int(self.placedb.num_movable_nodes)
        hi = lo + n_term
        pos_f = torch.cat([pos[lo:hi], pos[n + lo:n + hi]]).contiguous()
        sx = self.data_collections.node_size_x[lo:hi].contiguous()
        sy = self.data_collections.node_size_y[lo:hi].contiguous()
        areas = self.data_collections.node_areas[lo:hi].contiguous()
        F = triangle_density._dispatch_forward(
            pos_f, sx, sy, areas, self.placedb.xl, self.placedb.yl,
            self.placedb.xh, self.placedb.yh, self.bin_size_x, self.bin_size_y,
            self.r, self.num_bins_x, self.num_bins_y, n_term, 0,
            int(self.params.deterministic_flag))
        return (cap - F).clamp_(min=0)

    def _movable_electric_map(self, pos):
        """M_ex,mov: electric-caliber (sqrt(2)-stretched exact overlap) movable map.

        Read-only static call into electric_overflow; the op's clamped-size/offset/
        ratio arrays are already built for num_filler_nodes=0, so the total map minus
        the fixed map is exactly the movable electric density.
        """
        num_bins = self.num_bins_x * self.num_bins_y
        op = self.overflow_op
        op.compute_initial_density_map(pos)
        fixed = op.initial_density_map.detach()
        total = electric_overflow.ElectricDensityMapFunction.forward(
            pos, op.node_size_x_clamped, op.node_size_y_clamped, op.offset_x,
            op.offset_y, op.ratio, op.bin_center_x, op.bin_center_y, fixed,
            op.target_density, op.xl, op.yl, op.xh, op.yh, op.bin_size_x,
            op.bin_size_y, op.num_movable_nodes, op.num_filler_nodes, op.padding,
            op.padding_mask, op.num_bins_x, op.num_bins_y,
            op.num_movable_impacted_bins_x, op.num_movable_impacted_bins_y,
            op.num_filler_impacted_bins_x, op.num_filler_impacted_bins_y,
            op.deterministic_flag, op.sorted_node_map).detach()
        return (total - fixed).view(num_bins)

    def _movable_triangle_map(self, pos):
        """M_t,mov: the goldens' triangle kernel, movable only (no filler)."""
        num_bins = self.num_bins_x * self.num_bins_y
        return triangle_density._dispatch_forward(
            pos, self.data_collections.node_size_x,
            self.data_collections.node_size_y, self.data_collections.node_areas,
            self.placedb.xl, self.placedb.yl, self.placedb.xh, self.placedb.yh,
            self.bin_size_x, self.bin_size_y, self.r, self.num_bins_x,
            self.num_bins_y, self.placedb.num_movable_nodes, 0,
            int(self.params.deterministic_flag)).detach().view(num_bins)

    def refresh_cap_anchor(self, pos, outer=None):
        """D22: re-anchor cap_eff at the current coordinates; frozen for the round.

        Delta = M_ex,mov - M_t,mov measured at the anchor point and detached, so the
        inner solve still differentiates the pristine triangle field. cap_eff is
        clamped at 0: a bin whose anchor already exceeds capacity contributes its full
        M_t as violation, matching the [.]_+ semantics elsewhere (a negative capacity
        would otherwise inflate g beyond the physical excess).

        Revision 2: with cap_anchor_start_round=K, rounds before K stay entirely
        legacy -- no map is computed, the numerator keeps its fillers, and cap_eff
        remains the untouched rho_t_cap. No-op under mode=legacy at any round.
        """
        if self.cap_anchor_mode == "legacy":
            return None
        if outer is not None and outer < self.cap_anchor_start_round:
            # Pre-K: hold the legacy package. Idempotent, so this also restores
            # state if anything switched it earlier.
            self.anchor_active = False
            self.anchor_delta = None
            self.cap_eff = self.rho_t_cap
            self.density_op.num_filler_nodes = self._density_num_filler()
            return None
        self.anchor_active = True
        self.density_op.num_filler_nodes = self._density_num_filler()
        with torch.no_grad():
            delta = self._movable_electric_map(pos) - self._movable_triangle_map(pos)
            self.anchor_delta = delta.contiguous()
            self.cap_eff = (self.rho_t_cap - self.anchor_delta).clamp_(
                min=0).contiguous()
        return self.anchor_delta

    def anchor_stats(self):
        """Per-round anchor health: ||Delta||_1/A_mov and the count of zeroed bins."""
        if self.anchor_delta is None:
            return 0.0, 0
        return (float(self.anchor_delta.abs().sum()) / max(self.A_mov, 1e-30),
                int((self.cap_eff <= 0).sum()))

    def refresh_metric(self, overflow):
        """D25 anneal: theta_k = theta0 * min(1, ov_k / ov_switch), and
        theta == 0 identically once ov_k <= ov_switch (spec 4).

        NOTE (spec ambiguity, reported not resolved by fiat): the two clauses
        overlap on ov_k <= ov_switch, where the formula would give theta0 *
        (ov/ov_switch) but the second clause mandates 0.  The second clause is
        the one the correctness argument rests on (theta -> 0 is required for
        the terminal fixed point to be the exact KKT point, and for the gate
        reading to stay unpolluted), so it wins here.  Consequence: the
        min(1, .) ramp branch is unreachable and theta is effectively a step
        theta0 -> 0 at ov_switch.
        """
        if self.density_metric == "identity":
            self.metric_theta = 0.0
            return 0.0
        ov = float(overflow)
        if ov <= self.metric_ov_switch:
            theta = 0.0
        else:
            theta = self.metric_theta0 * min(1.0, ov / self.metric_ov_switch)
        self.metric_theta = theta
        if hasattr(self.density_op, "set_metric"):
            self.density_op.set_metric(theta, self.metric_radius_bins)
        return theta

    def rho_pin(self):
        counts = self.netpin_start[1:] - self.netpin_start[:-1]
        rho_by_pin = torch.repeat_interleave(self.rho_net, counts)
        return torch.cat([rho_by_pin, rho_by_pin], dim=0)

    def pws_weights(self):
        if self.per_net_rho:
            return self.net_weights
        return torch.ones_like(self.net_weights)

    @staticmethod
    def _tensor_sha256(tensor):
        raw = tensor.detach().contiguous().cpu().numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    def _init_moreau_precond_metadata(self):
        """Build immutable topology tensors used only by the Moreau arm."""
        self._moreau_net_of_flat = None
        self._moreau_node_of_flat = None
        self._moreau_node_degree_mean = None
        self._moreau_slot_of_flat = None
        if self.eplace_precond != "moreau":
            return
        counts = (self.netpin_start[1:] - self.netpin_start[:-1]).to(
            dtype=torch.int64)
        n_nets = int(counts.numel())
        net_of_flat = torch.repeat_interleave(
            torch.arange(n_nets, dtype=torch.int64,
                         device=self.netpin_start.device), counts)
        node_of_flat = self.data_collections.pin2node_map[
            self.flat_netpin.long()].long()
        slot_of_flat = (torch.arange(
            int(net_of_flat.numel()), dtype=torch.int64,
            device=net_of_flat.device) - self.netpin_start[net_of_flat].long())
        self._moreau_net_of_flat = net_of_flat
        self._moreau_node_of_flat = node_of_flat
        self._moreau_slot_of_flat = slot_of_flat

        if not self.collapse_diag:
            return
        # Diagnostic definition says each connected net contributes once, even
        # when a cell owns multiple pins on that net.
        keys = torch.unique(node_of_flat * n_nets + net_of_flat)
        unique_nodes = torch.div(keys, n_nets, rounding_mode="floor")
        unique_nets = keys.remainder(n_nets)
        dtype = self.net_weights.dtype
        node_degree_sum = torch.zeros(
            int(self.placedb.num_nodes), dtype=dtype,
            device=self.net_weights.device)
        node_net_count = torch.zeros_like(node_degree_sum)
        node_degree_sum.scatter_add_(
            0, unique_nodes, counts[unique_nets].to(dtype=dtype))
        node_net_count.scatter_add_(
            0, unique_nodes, torch.ones_like(unique_nodes, dtype=dtype))
        self._moreau_node_degree_mean = torch.where(
            node_net_count > 0, node_degree_sum / node_net_count,
            torch.zeros_like(node_degree_sum))

    @staticmethod
    @torch.no_grad()
    def _moreau_kernel_collapsed(coord, lam_axis, flat_netpin, netpin_start,
                                 net_weights, rho_net, net_mask,
                                 net_of_flat=None, slot_of_flat=None):
        """Replay common.h's two collapse exits in the kernel dtype/order."""
        counts = (netpin_start[1:] - netpin_start[:-1]).to(torch.int64)
        n_nets = int(counts.numel())
        if net_of_flat is None:
            net_of_flat = torch.repeat_interleave(
                torch.arange(n_nets, dtype=torch.int64,
                             device=netpin_start.device), counts)
        else:
            net_of_flat = net_of_flat.long()
        if slot_of_flat is None:
            slot_of_flat = (torch.arange(
                int(net_of_flat.numel()), dtype=torch.int64,
                device=net_of_flat.device) - netpin_start[net_of_flat].long())
        else:
            slot_of_flat = slot_of_flat.long()

        tau = net_weights / rho_net
        valid = (net_mask != 0) & (counts >= 2) & (tau != 0)
        collapsed = torch.zeros(
            n_nets, dtype=torch.bool, device=coord.device)
        if not bool(valid.any()):
            return collapsed
        max_degree = int(counts[valid].max())
        slots = torch.arange(
            max_degree, dtype=torch.int64, device=coord.device)
        slot_mask = slots.unsqueeze(0) < counts.unsqueeze(1)

        # common.h:219-225.  Subtraction from the first pin is completed
        # before the lambda/rho shift is added; this is essential in fp32.
        idx = flat_netpin.long()
        valid_flat = valid[net_of_flat]
        active_net = net_of_flat[valid_flat]
        active_slot = slot_of_flat[valid_flat]
        active_pin = idx[valid_flat]
        first_pin = idx[netpin_start[active_net].long()]
        shift = lam_axis[active_pin] / rho_net[active_net]
        z_flat = (coord[active_pin] - coord[first_pin]) + shift
        z = torch.zeros(
            (n_nets, max_degree), dtype=coord.dtype, device=coord.device)
        z[active_net, active_slot] = z_flat

        # common.h:104-116.  One vector operation per pin slot preserves the
        # kernel's left-to-right per-net accumulation rather than delegating
        # fp32 order to scatter_add/reduction internals.
        net_sum = torch.zeros(
            n_nets, dtype=coord.dtype, device=coord.device)
        for k in range(max_degree):
            net_sum = net_sum + z[:, k]
        mean = net_sum / counts.clamp(min=1).to(dtype=coord.dtype)
        upper_mass = torch.zeros_like(net_sum)
        for k in range(max_degree):
            take = valid & slot_mask[:, k]
            dev = z[:, k] - mean
            add = take & (dev > 0)
            upper_mass = torch.where(add, upper_mass + dev, upper_mass)
        first_exit = valid & (tau >= upper_mass)

        # common.h:124-140.  Tie identities do not affect fill_level values;
        # stable row sorting plus the same sequential volume scan reproduces
        # both low and high counts and therefore the second collapse exit.
        ascending = torch.sort(
            z.masked_fill(~slot_mask, float("inf")), dim=1,
            stable=True).values
        reverse_slot = (counts.unsqueeze(1) - 1 - slots.unsqueeze(0)).clamp(
            min=0, max=max_degree - 1)
        descending = -ascending.gather(1, reverse_slot)

        def fill_counts(values):
            volume = torch.zeros_like(net_sum)
            k_out = counts.clone()
            done = first_exit | ~valid
            for k in range(1, max_degree):
                eligible = (~done) & (counts > k)
                gap = values[:, k] - values[:, k - 1]
                filled = volume + k * gap
                hit = eligible & (filled >= tau)
                k_out = torch.where(hit, torch.full_like(k_out, k), k_out)
                volume = torch.where(eligible & ~hit, filled, volume)
                done = done | hit
            return k_out

        k_lo = fill_counts(ascending)
        k_hi = fill_counts(descending)
        second_exit = valid & ~first_exit & ((k_lo + k_hi) > counts)
        return first_exit | second_exit

    @staticmethod
    @torch.no_grad()
    def moreau_pin_kappa(pin_pos, d, lam, flat_netpin, netpin_start,
                         net_weights, rho_net, net_mask,
                         net_of_flat=None, slot_of_flat=None):
        """Return dimensionless Moreau pin curvature for each axis."""
        pin_pos = pin_pos.detach()
        d = d.detach()
        lam = lam.detach()
        counts = (netpin_start[1:] - netpin_start[:-1]).to(
            dtype=torch.int64)
        n_nets = int(counts.numel())
        if net_of_flat is None:
            net_of_flat = torch.repeat_interleave(
                torch.arange(n_nets, dtype=torch.int64,
                             device=netpin_start.device), counts)
        else:
            net_of_flat = net_of_flat.long()
        idx = flat_netpin.long()
        num_pins = int(pin_pos.numel() // 2)
        tau = net_weights / rho_net
        valid = (net_mask != 0) & (counts >= 2) & (tau != 0)
        count_flat = counts[net_of_flat].to(dtype=pin_pos.dtype)
        valid_flat = valid[net_of_flat]
        result = []

        for off in (0, num_pins):
            collapsed = PlaceObjALM._moreau_kernel_collapsed(
                pin_pos[off:off + num_pins], lam[off:off + num_pins],
                flat_netpin, netpin_start, net_weights, rho_net, net_mask,
                net_of_flat, slot_of_flat)

            d_flat = d[off:off + num_pins][idx]
            positive_count = torch.zeros(
                n_nets, dtype=torch.int64, device=pin_pos.device)
            negative_count = torch.zeros_like(positive_count)
            positive_count.scatter_add_(
                0, net_of_flat, (d_flat > 0).to(dtype=torch.int64))
            negative_count.scatter_add_(
                0, net_of_flat, (d_flat < 0).to(dtype=torch.int64))
            side_count = torch.where(
                d_flat > 0, positive_count[net_of_flat],
                torch.where(d_flat < 0, negative_count[net_of_flat],
                            torch.ones_like(net_of_flat)))
            side_kappa = torch.where(
                d_flat != 0,
                1.0 - 1.0 / side_count.clamp(min=1).to(pin_pos.dtype),
                torch.zeros_like(d_flat))
            collapsed_kappa = 1.0 - 1.0 / count_flat
            kappa_flat = torch.where(
                collapsed[net_of_flat], collapsed_kappa, side_kappa)
            kappa_flat = torch.where(
                valid_flat, kappa_flat, torch.zeros_like(kappa_flat))
            pin_kappa = torch.zeros(
                num_pins, dtype=pin_pos.dtype, device=pin_pos.device)
            pin_kappa.scatter_add_(0, idx, kappa_flat)
            result.append(pin_kappa)
        return tuple(result)

    @torch.no_grad()
    def moreau_precond_n_eff(self, pin_pos, d, forward_net_weights):
        """Accumulate pin curvature per axis, then direction-average per node.

        The result is the one-scalar-per-node
        0.5 * (n_eff_x + n_eff_y) approximation shared by both x and y;
        it is not an exact coordinate/cell Hessian diagonal.
        """
        kappa_x, kappa_y = self.moreau_pin_kappa(
            pin_pos, d, self.lam, self.flat_netpin, self.netpin_start,
            forward_net_weights, self.rho_net, self.net_mask,
            self._moreau_net_of_flat, self._moreau_slot_of_flat)
        idx = self.flat_netpin.long()
        weighted_net = forward_net_weights[self._moreau_net_of_flat]
        num_nodes = int(self.placedb.num_nodes)
        n_eff_axis = []
        for kappa in (kappa_x, kappa_y):
            node_diag = torch.zeros(
                num_nodes, dtype=pin_pos.dtype, device=pin_pos.device)
            node_diag.scatter_add_(
                0, self._moreau_node_of_flat,
                kappa[idx] * weighted_net)
            n_eff_axis.append(node_diag)
        return 0.5 * (n_eff_axis[0] + n_eff_axis[1])

    @torch.no_grad()
    def moreau_precond_diag_stats(self):
        """Summarize the raw, unscaled n_eff/n_pins shape diagnostic."""
        if self.last_moreau_n_eff is None:
            raise RuntimeError("Moreau preconditioner has not been applied")
        n_mov = int(self.placedb.num_movable_nodes)
        n_pins = self._cached_pws_net_weights[:n_mov]
        n_eff = self.last_moreau_n_eff[:n_mov]
        selected = n_pins > 0
        ratio = (n_eff[selected] / n_pins[selected]).to(dtype=torch.float64)
        if ratio.numel() == 0:
            quantiles = (0.0, 0.0, 0.0)
            corr = float("nan")
        else:
            qs = torch.quantile(
                ratio,
                torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64,
                             device=ratio.device))
            quantiles = (float(qs[0]), float(qs[1]), float(qs[2]))
            degree = self._moreau_node_degree_mean[:n_mov][selected].to(
                dtype=torch.float64)
            ratio_centered = ratio - ratio.mean()
            degree_centered = degree - degree.mean()
            denom = torch.sqrt(
                (ratio_centered * ratio_centered).sum() *
                (degree_centered * degree_centered).sum())
            corr = (float("nan") if float(denom) == 0.0 else
                    float((ratio_centered * degree_centered).sum() / denom))
        return {
            "ratio_p10": quantiles[0],
            "ratio_p50": quantiles[1],
            "ratio_p90": quantiles[2],
            "corr_deg": corr,
            "scale": float(self.moreau_precond_scale),
        }

    def _init_static_pws_cache(self):
        """Cache PWS(net_weights) and pin its immutable-source contract.

        Runtime ``.data`` or native raw-pointer weight mutation is unsupported.
        The ALM entry rejects the repository's runtime timing-weighting switch;
        the final SHA check is only a diagnostic backstop, not runtime cache
        invalidation or support for dynamic weights.
        """
        weights = self.net_weights
        with torch.no_grad():
            pws = self.pws_op(weights).detach()
        object.__setattr__(self, "_pws_cache_weights_ref", weights)
        object.__setattr__(self, "_pws_cache_data_ptr", weights.data_ptr())
        object.__setattr__(self, "_pws_cache_version", int(weights._version))
        object.__setattr__(self, "_pws_cache_checks", 0)
        object.__setattr__(self, "_cached_pws_net_weights", pws)
        object.__setattr__(self, "_cached_pws_max", float(pws.max()))
        digest = self._tensor_sha256(weights)
        object.__setattr__(self, "_pws_cache_sha256", digest)
        logging.info(
            "ALM static PWS cache net_weights_sha256=%s version=%d pws_max=%g" %
            (digest, self._pws_cache_version, self._cached_pws_max))

    def _assert_static_pws_cache(self):
        weights = self.net_weights
        if (weights is not self._pws_cache_weights_ref
                or weights.data_ptr() != self._pws_cache_data_ptr
                or int(weights._version) != self._pws_cache_version):
            raise RuntimeError(
                "net_weights changed after static PWS cache construction")
        object.__setattr__(
            self, "_pws_cache_checks", self._pws_cache_checks + 1)

    def cached_pws_max(self):
        if not self.per_net_rho:
            return float(self.pws_op(self.pws_weights()).max())
        # Tensor identity/data_ptr/_version checks cannot observe .data writes
        # or native raw-pointer writes.  The ALM-end SHA verification detects
        # those content changes and raises RuntimeError; it is intentionally
        # not a per-outer synchronization.
        self._assert_static_pws_cache()
        return self._cached_pws_max

    def verify_static_pws_cache(self):
        """Full end-of-arm hash proof; the per-outer path stays sync-free."""
        self._assert_static_pws_cache()
        digest = self._tensor_sha256(self.net_weights)
        if digest != self._pws_cache_sha256:
            raise RuntimeError(
                "net_weights content hash changed after PWS cache construction")
        logging.info(
            "ALM static PWS verified checks=%d net_weights_sha256=%s version=%d" %
            (self._pws_cache_checks, digest, int(self.net_weights._version)))

    def precondition_vector(self, pin_pos=None, d=None,
                            forward_net_weights=None):
        if self.density_model == "eplace" and self.eplace_precond == "moreau":
            if pin_pos is None or d is None or forward_net_weights is None:
                raise RuntimeError(
                    "Moreau preconditioning requires current pin_pos, residual "
                    "d, and forward net weights")
            n_eff = self.moreau_precond_n_eff(
                pin_pos, d, forward_net_weights)
            object.__setattr__(self, "last_moreau_n_eff", n_eff.detach())
            if self.moreau_precond_scale is None:
                n_mov = int(self.placedb.num_movable_nodes)
                n_pins = self._cached_pws_net_weights[:n_mov]
                # Match scales on one identical movable-node support:
                # n_pins > 0 AND direction-averaged n_eff > 0.  The ratio is
                # mean(n_pins[S]) / mean(n_eff[S]); the two means must never
                # use independently filtered supports.
                selected = (n_pins > 0) & (n_eff[:n_mov] > 0)
                if bool(selected.any()):
                    self.moreau_precond_scale = float(
                        n_pins[selected].mean() /
                        n_eff[:n_mov][selected].mean())
                else:
                    # An empty shared support is legal (for example, only
                    # non-collapsed two-pin nets) and has scale 1 by contract.
                    self.moreau_precond_scale = 1.0
            precond = (
                float(self.moreau_precond_scale) * n_eff +
                self.density_weight * self.data_collections.node_areas)
            return precond.clamp(min=1.0)
        if self.density_model == "eplace" and self.eplace_precond == "wa":
            # Phase 8: WA's own bracket clamp(pws_op(net_weights) + density_weight*area, 1).
            # Uses net_weights regardless of per_net_rho (WA PlaceObj.py always passes
            # net_weights); rho_bar is NOT in the bracket.
            if hasattr(self, "_cached_pws_net_weights"):
                self._assert_static_pws_cache()
                pws = self._cached_pws_net_weights
            else:
                pws = self.pws_op(self.net_weights)
            precond = (pws +
                       self.density_weight * self.data_collections.node_areas)
            return precond.clamp(min=1.0)
        if self.per_net_rho and hasattr(self, "_cached_pws_net_weights"):
            self._assert_static_pws_cache()
            pws = self._cached_pws_net_weights
        else:
            pws = self.pws_op(self.pws_weights())
        if self.density_model == "eplace":
            if self.eplace_precond == "wa_like":
                # R17-D1: bracket is the rho_scaled bracket times 1/rho_bar, so
                # the relative structure is elementwise identical; only the
                # clamp point moves.
                precond = (pws + (self.density_weight / float(self.rho_bar)) *
                           self.data_collections.node_areas)
                return precond.clamp(min=1.0)
            precond = (float(self.rho_bar) * pws +
                       self.density_weight * self.data_collections.node_areas)
            return precond.clamp(min=1.0)
        nu_bar = max(float(self.nu.max()) if self.nu.numel() else 0.0,
                     float(self.sigma) * self.bin_area)
        if self.transport_mode == "legacy":
            precond = (float(self.rho_bar) * pws + float(self.sigma) * self.C1 +
                       nu_bar * self.C2)
            return precond.clamp(min=1.0)
        # R14 spec 2.4: transport mode adds mu*C_T*a^2 (a^2, not a -- B04
        # dimensional fix) and masks sigma*C1 + nu_bar*C2 on the filler segment,
        # where the PHR curvature is exactly zero (electric_constraint only ever
        # touches the first n_mov nodes).  Keeping it would shrink filler steps
        # with a curvature that does not exist.
        phr = float(self.sigma) * self.C1 + nu_bar * self.C2
        n_phys = int(self.placedb.num_movable_nodes) + int(self.placedb.num_terminals)
        mask = torch.ones_like(phr)
        mask[n_phys:] = 0.0
        areas = self.data_collections.node_areas
        a2 = areas * areas
        s_f = self.transport_filler_scale
        scale = torch.ones_like(a2)
        scale[n_phys:] = s_f * s_f
        precond = (float(self.rho_bar) * pws + phr * mask +
                   self.mu * self.transport_op.C_T * a2 * scale)
        return precond.clamp(min=1.0)

    def _density_num_filler(self):
        """Constraint numerator membership: movable-only while anchoring is active."""
        return (0 if self.anchor_active else int(self.placedb.num_filler_nodes))

    def obj_and_grad_fn(self, pos):
        if pos.grad is not None:
            pos.grad.zero_()
        pin_pos = self.pin_pos_op(pos)
        if self.tsrf is not None:
            pin_pos.register_hook(tsrf.make_hook(
                self.tsrf, pin_pos.detach(), self.tsrf.geometry,
                self.span_floor_cfg))
        if self.tail_mode != "off":
            # per-net mu_e for THIS evaluation, then obj = (1-mu)Moreau + mu*tail
            self._refresh_tail_weights()

        # Phase 4 F1: zero range-Moreau for STWL nets; add edge Moreau
        forward_net_weights = self.moreau_op.net_weights
        if self.stwl_mode != "off" and self.stwl_op is not None and self.stwl_op.has_edges():
            saved_w = self.moreau_op.net_weights
            forward_net_weights = self._stwl_apply_weight_mask(saved_w)
            self.moreau_op.net_weights = forward_net_weights
            try:
                wl, d = self.moreau_op(pin_pos, self.lam, self.rho_net)
            finally:
                self.moreau_op.net_weights = saved_w
            wl = self._apply_stwl_moreau(pin_pos, self.lam, wl)
        else:
            wl, d = self.moreau_op(pin_pos, self.lam, self.rho_net)

        if self.tail_mode != "off":
            tail_wl = self._eval_tail_wl(pin_pos)
            if tail_wl.numel() == 1:
                tail_wl = tail_wl.reshape(())
            self.last_tail_wl = tail_wl.detach()
            wl_total = wl + tail_wl
        else:
            wl_total = wl
        if self.density_model == "eplace":
            energy = self.eplace_op(pos)
            if energy.numel() == 1:
                energy = energy.reshape(())
            obj = wl_total + self.density_weight.reshape(()) * energy
            if obj.requires_grad:
                obj.backward()
            if self.eplace_precond == "moreau":
                precond = self.precondition_vector(
                    pin_pos=pin_pos, d=d,
                    forward_net_weights=forward_net_weights)
            else:
                precond = self.precondition_vector()
            object.__setattr__(self, "last_precond", precond.detach())
            n = self.placedb.num_nodes
            if pos.grad is not None:
                pos.grad[0:n].div_(precond)
                pos.grad[n:2 * n].div_(precond)
                if self.alternate_xy:
                    if self.alm_axis == "x":
                        pos.grad[n:2 * n].zero_()
                    elif self.alm_axis == "y":
                        pos.grad[0:n].zero_()
                if self.freeze_terminals:
                    lo = int(self.placedb.num_movable_nodes)
                    hi = lo + int(self.placedb.num_terminals)
                    pos.grad[lo:hi].zero_()
                    pos.grad[n + lo:n + hi].zero_()
            object.__setattr__(self, "last_d", d.detach())
            object.__setattr__(self, "last_g", None)
            object.__setattr__(self, "last_act", self._eplace_zero_act)
            object.__setattr__(self, "last_wl", wl.detach())
            object.__setattr__(
                self, "last_phr",
                self._eplace_zero_scalar)
            object.__setattr__(self, "last_obj", obj.detach())
            object.__setattr__(self, "last_e", energy.detach())
            return obj, pos.grad
        phr, g = self.density_op(pos, self.nu, self.sigma, self.cap_eff)
        obj = wl_total + phr
        if self.transport_mode != "legacy" and self.mu != 0.0:
            # R14: mu_k * E_T is an auxiliary OBJECTIVE term outside Phi; it does
            # not touch g, so every control signal (ov, s_fc, feas_l1, act) still
            # reads the exact residual (spec 1.3 self-locking immunity).
            e_t = self.transport_op(pos)
            self.last_e_t = e_t.detach()
            obj = obj + self.mu * e_t
        if obj.requires_grad:
            obj.backward()
        precond = self.precondition_vector()
        self.last_precond = precond.detach()
        n = self.placedb.num_nodes
        if pos.grad is not None:
            pos.grad[0:n].div_(precond)
            pos.grad[n:2 * n].div_(precond)
            if self.alternate_xy:
                if self.alm_axis == "x":
                    pos.grad[n:2 * n].zero_()
                elif self.alm_axis == "y":
                    pos.grad[0:n].zero_()
            if self.freeze_terminals:
                lo = int(self.placedb.num_movable_nodes)
                hi = lo + int(self.placedb.num_terminals)
                pos.grad[lo:hi].zero_()
                pos.grad[n + lo:n + hi].zero_()
        self.last_d = d.detach()
        self.last_g = g.detach()
        self.last_act = torch.clamp(self.nu + self.sigma * g.detach(), min=0)
        self.last_wl = wl.detach()
        self.last_phr = phr.detach()
        self.last_obj = obj.detach()
        return obj, pos.grad

    def wirelength_grad_inf(self, pos):
        """||∇WL||_∞ on the current (pos, λ, ρ); used only for KKT F_ref."""
        pin_pos = self.pin_pos_op(pos)
        wl, _d = self._wirelength_term(pin_pos, self.lam, self.rho_net)
        saved = None if pos.grad is None else pos.grad.detach().clone()
        if pos.grad is not None:
            pos.grad.zero_()
        wl.backward()
        value = 0.0 if pos.grad is None else float(pos.grad.abs().max())
        if saved is None:
            if pos.grad is not None:
                pos.grad.zero_()
        else:
            pos.grad.copy_(saved)
        self.last_grad_wl_inf = value
        return value

    def estimate_initial_learning_rate(self, x_k, lr):
        obj_k, g_k = self.obj_and_grad_fn(x_k)
        x_k_1 = torch.autograd.Variable(x_k - lr * g_k, requires_grad=True)
        obj_k_1, g_k_1 = self.obj_and_grad_fn(x_k_1)
        return (x_k - x_k_1).norm(p=2) / (g_k - g_k_1).norm(p=2)

    def initialize_density_weight(self, pos):
        """λ_den = params.density_weight * N / ||∇E||_1 at λ=0, ρ=ρ0.

        Copied from PlaceObj.initialize_density_weight (no-fence branch);
        wirelength op replaced by Moreau. Must not call PlaceObj.

        R18-D: N is the measured ||∇WL||_1 by default (Moreau+tail when
        tail_mode!='off'); mu0_mode='satmass' swaps in the saturated dual
        mass 4*sum_e w_e.  Both numerators are measured and logged in either
        mode; on the measured off arm the ratio is the identical expression
        on the identical tensor, so the default path is byte-for-byte
        unchanged.
        """
        # F2: o0 gamma from the configured source.  Do not call set_tail_overflow
        # here (F3(d) is once-per-outer in ALMPlace).  tail_ov is None, so
        # tail_mu_current already doses ov=1.0.
        if self.tail_mode != "off":
            self.set_gamma_tail(self.resolve_tail_gamma(1.0))
        pin_pos = self.pin_pos_op(pos)
        wl, _d = self._wirelength_term(
            pin_pos, torch.zeros_like(self.lam), self.rho_net)
        if pos.grad is not None:
            pos.grad.zero_()
        wl.backward()
        wirelength_grad_norm = pos.grad.norm(p=1)

        pos.grad.zero_()

        density = self.eplace_op(pos)
        self.init_density = density.data.clone()
        density.backward()
        density_grad_norm = pos.grad.norm(p=1)

        num_satmass = torch.as_tensor(
            self.saturated_dual_mass(),
            dtype=wirelength_grad_norm.dtype,
            device=wirelength_grad_norm.device)
        numerator = (num_satmass if self.mu0_mode == "satmass"
                     else wirelength_grad_norm)
        grad_norm_ratio = numerator / density_grad_norm
        self.density_weight = torch.tensor(
            [self.params.density_weight * grad_norm_ratio],
            dtype=pos.dtype,
            device=pos.device)
        self.lamden0_num_measured = float(wirelength_grad_norm)
        self.lamden0_num_satmass = float(num_satmass)
        self.lamden0_den_l1 = float(density_grad_norm)
        logging.info(
            "ALM lamden0 mu0_mode=%s num_measured=%g num_satmass=%g "
            "||dE||1=%g ratio=%g density_weight_param=%g lamden0=%g" %
            (self.mu0_mode, self.lamden0_num_measured,
             self.lamden0_num_satmass, self.lamden0_den_l1,
             float(grad_norm_ratio), float(self.params.density_weight),
             float(self.density_weight)))
        if pos.grad is not None:
            pos.grad.zero_()
        # Eq. 15's lambda_0 belongs to this calibration.  A two-phase reset
        # recalibrates density_weight, so it must also start a fresh sequence.
        self.liao_density_d0 = None
        self.liao_density_a_prev = None
        return self.density_weight

    def update_density_weight_hpwl(self, cur_hpwl, prev_hpwl, iteration,
                                   density_penalty=None):
        """RePlAce μ update copied from PlaceObj.update_density_weight_op_hpwl."""
        if getattr(self, "mu_held", False):
            return None
        if getattr(self, "den_law", "eplace") == "liao":
            if density_penalty is None:
                density_penalty = self.last_e
            if density_penalty is None:
                raise ValueError(
                    "alm.den_law='liao' requires the eplace density penalty")
            with torch.no_grad():
                d_k = torch.as_tensor(
                    density_penalty, dtype=self.density_weight.dtype,
                    device=self.density_weight.device)
                if d_k.shape != self.density_weight.shape:
                    if d_k.numel() == 1:
                        d_k = d_k.expand_as(self.density_weight)
                    else:
                        raise ValueError(
                            "liao density penalty shape %s does not match "
                            "density_weight shape %s" % (
                                tuple(d_k.shape),
                                tuple(self.density_weight.shape)))
                if not bool(torch.isfinite(d_k).all()):
                    raise ValueError(
                        "liao density penalty must be finite")
                if self.liao_density_d0 is None:
                    if bool(d_k.le(0).any()):
                        raise ValueError(
                            "liao initial density penalty must be positive")
                    self.liao_density_d0 = d_k.detach().clone()
                    increment = (1.01 - 1.0) * self.density_weight.clone()
                else:
                    if bool(d_k.lt(0).any()):
                        raise ValueError(
                            "liao density penalty must be finite and nonnegative")
                    factor = 1.02 - (1.02 - 1.01) / (
                        1.0 + torch.log1p(
                            2000.0 * d_k / self.liao_density_d0))
                    increment = factor * self.liao_density_a_prev
                self.density_weight.add_(increment)
                self.liao_density_a_prev = increment.detach().clone()
            return increment
        ref_hpwl = self.params.RePlAce_ref_hpwl
        LOWER_PCOF = self.params.RePlAce_LOWER_PCOF
        UPPER_PCOF = self.params.RePlAce_UPPER_PCOF
        with torch.no_grad():
            cur_hpwl = torch.as_tensor(
                cur_hpwl, dtype=self.density_weight.dtype,
                device=self.density_weight.device)
            prev_hpwl = torch.as_tensor(
                prev_hpwl, dtype=self.density_weight.dtype,
                device=self.density_weight.device)
            delta_hpwl = cur_hpwl - prev_hpwl
            if delta_hpwl < 0:
                mu = UPPER_PCOF * np.maximum(
                    np.power(0.9999, float(iteration)), 0.98)
            else:
                mu = UPPER_PCOF * torch.pow(
                    UPPER_PCOF, -delta_hpwl / ref_hpwl).clamp(
                        min=LOWER_PCOF, max=UPPER_PCOF)
            self.density_weight.mul_(mu)
        return mu

    def den_pace_hold(self, overflow_cur, overflow_prev, outer):
        """Return whether this outer holds the eplace density-weight update."""
        if getattr(self, "den_pace_rule", "off") != "hold":
            return False, None

        cur = float(overflow_cur)
        prev = None if overflow_prev is None else float(overflow_prev)
        latched = bool(getattr(self, "den_pace_latched", False))
        if math.isfinite(cur) and not latched and cur <= getattr(
                self, "den_pace_ov_start", 0.20):
            latched = True
            self.den_pace_latched = True
            logging.info(
                "ALM den-pace latched outer=%d overflow=%g" % (outer, cur))

        if (not math.isfinite(cur)
                or (prev is not None and not math.isfinite(prev))):
            self.den_pace_last_r = None
            if not getattr(self, "den_pace_nonfinite_logged", False):
                logging.error(
                    "ALM den-pace nonfinite overflow, falling back to "
                    "unpaced update")
                self.den_pace_nonfinite_logged = True
            return False, None

        r_k = None
        if prev is not None:
            eps = 1e-12
            r_k = math.log((prev + eps) / (cur + eps))
        self.den_pace_last_r = r_k
        n_holds = int(getattr(self, "den_pace_n_holds", 0))
        hold = (latched and r_k is not None
                and r_k >= getattr(self, "den_pace_log_q", 0.012)
                and n_holds < getattr(self, "den_pace_max_holds", 60))
        if hold:
            if n_holds == 0:
                logging.info(
                    "ALM den-pace first hold outer=%d r=%g" % (outer, r_k))
            n_holds += 1
            self.den_pace_n_holds = n_holds
            if n_holds == self.den_pace_max_holds:
                logging.info(
                    "ALM den-pace max holds reached outer=%d holds=%d" %
                    (outer, n_holds))
        return hold, r_k

    def calibrate_sigma0(self, pos, eta_sigma=1.0):
        """σ0 = η·||∇WL||1 / ||J_g^T [g]+||1, fallback with area factor (04 §4)."""
        if self.density_model == "eplace":
            raise RuntimeError(
                "calibrate_sigma0 is forbidden when density_model='eplace'")
        pin_pos = self.pin_pos_op(pos)
        wl, d = self._wirelength_term(
            pin_pos, torch.zeros_like(self.lam), self.rho_net)
        if pos.grad is not None:
            pos.grad.zero_()
        wl.backward()
        wl_l1 = float(pos.grad.norm(p=1)) if pos.grad is not None else 0.0
        _phr, g = self.density_op(pos, torch.zeros_like(self.nu), 1.0, self.cap_eff)
        act = torch.clamp(g.detach(), min=0)
        if self.constraint_kernel == "electric_exact":
            # D25: sigma0 must be measured in the SAME caliber the force uses,
            # i.e. through K on both the residual and the act (spec 4).  With
            # density_metric='identity' both calls are no-ops and this is
            # bit-identical to the D23 code path.
            theta0 = self.metric_theta0 if self.density_metric != "identity" else 0.0
            radius = self.metric_radius_bins if self.density_metric != "identity" else 0
            act = torch.clamp(
                electric_constraint.metric_apply(
                    g.detach(), theta0, radius,
                    self.num_bins_x, self.num_bins_y), min=0)
            # D23 spec 2.4: same-caliber denominator -- the new backward, never
            # the triangle force.
            force = electric_constraint._act_weighted_force(
                electric_constraint.metric_apply(
                    act, theta0, radius, self.num_bins_x, self.num_bins_y),
                pos, self.overflow_op)
        else:
            force = triangle_density._dispatch_backward(
                act, pos, self.data_collections.node_size_x,
                self.data_collections.node_size_y, self.data_collections.node_areas,
                self.placedb.xl, self.placedb.yl, self.placedb.xh, self.placedb.yh,
                self.bin_size_x, self.bin_size_y, self.r, self.num_bins_x,
                self.num_bins_y, self.placedb.num_movable_nodes,
                self._density_num_filler())
        den_l1 = float(force.norm(p=1))
        if den_l1 > 0:
            sigma0 = eta_sigma * wl_l1 / den_l1
        else:
            sigma0 = 0.0
        # D23 spec 2.4: r -> bin_size for the electric kernel (numerically
        # identical under triangle_r_bins=1.0, minimal change).
        r_fb = self.bin_size if self.constraint_kernel == "electric_exact" else self.r
        fallback = eta_sigma * wl_l1 * r_fb / max(self.A_mov * self.bin_area, 1e-30)
        # L1 of JgT[g]+ can be macro-dominated (adaptec1 ~1e12) and make σ0
        # unusable; the §4 den=0 fallback is the documented magnitude floor.
        if (not math.isfinite(sigma0)) or sigma0 <= 0:
            sigma0 = fallback
        else:
            sigma0 = max(float(sigma0), float(fallback))
        logging.info(
            "ALM sigma0 formula=%g fallback=%g used=%g (||dWL||1=%g ||JgT[g]+||1=%g)" %
            (eta_sigma * wl_l1 / den_l1 if den_l1 > 0 else 0.0,
             fallback, sigma0, wl_l1, den_l1))
        return float(sigma0), wl_l1, den_l1

    def s_fc(self):
        if self.last_g is None:
            return 0.0
        return float(torch.clamp(self.last_g, min=0).sum() / max(self.A_mov, 1e-30))

    def overflow_metric(self, pos):
        cost, max_den = self.overflow_op(pos)
        overflow = cost.reshape(()) / max(self.A_mov, 1e-30)
        return overflow, max_den
