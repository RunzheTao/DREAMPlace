##
# @file   ALMPlace.py
# @brief  Outer ALM loop + inner projected Nesterov.  GP after that copies
#         NonLinearPlace.py:877-928 legalization / detailed placement.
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


NESTEROV_MOMENTUM_KEYS = (
    "u_k", "v_k", "g_k", "obj_k", "a_k", "alpha_k",
    "v_k_1", "g_k_1", "obj_k_1",
)


def _alm_cfg(params):
    return params.alm if isinstance(params.alm, dict) else dict(params.alm)


def reset_nesterov_momentum(optimizer):
    group = optimizer.param_groups[0]
    for key in NESTEROV_MOMENTUM_KEYS:
        group[key] = []
    group["v_kp1"] = [None]
    group["obj_eval_count"] = 0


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
            model = PlaceObjALM.PlaceObjALM(
                params, placedb, self.data_collections, self.op_collections
            ).to(self.data_collections.pos[0].device)

            suggested_s_fc = float(params.stop_overflow) * 0.8886
            logging.info(
                "ALM s_fc_tol=%g (params explicit); suggested from "
                "stop_overflow*%.4f = %g" %
                (float(alm.get("s_fc_tol", 0.088)), 0.8886, suggested_s_fc))

            t0 = float(alm.get("eta_t", 4.0)) * model.bin_size
            with torch.no_grad():
                hpwl0 = float(self.op_collections.hpwl_op(self.pos[0]))
            n_eff = max(int(model.net_mask.sum().item()), 1)
            t_end = float(alm.get("delta_gap", 0.01)) * (hpwl0 / n_eff)
            t_end = max(t_end, 1e-6)
            ramp_rounds = int(alm.get("ramp_rounds", 20))
            kappa_rho = (t0 / t_end) ** (1.0 / max(ramp_rounds, 1))
            logging.info(
                "ALM rho homotopy: t0=%g t_end=%g K_ramp=%d kappa_rho=%g "
                "(adaptec1 ref t0=90.37 t_end=1.737 kappa=1.218)" %
                (t0, t_end, ramp_rounds, kappa_rho))

            rho0 = 1.0 / t0
            rho_end = 1.0 / t_end
            model.set_rho_bar(rho0)
            sigma0, wl_l1, den_l1 = model.calibrate_sigma0(
                self.pos[0], float(alm.get("sigma0_scale", 1.0)))
            model.set_sigma(sigma0)
            nu_max = float(alm.get("nu_max_scale", 100.0)) * sigma0 * model.bin_area
            sigma_max = 1e6 * sigma0
            logging.info(
                "ALM sigma0=%g (||dWL||1=%g ||JgT[g]+||1=%g) nu_max=%g" %
                (sigma0, wl_l1, den_l1, nu_max))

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

            outer_rounds = int(alm.get("outer_rounds", 30))
            inner_steps = int(alm.get("inner_steps", 40))
            keep_after_freeze = bool(int(alm.get("keep_momentum_after_freeze", 1)))
            theta = float(alm.get("theta", 0.9))
            kappa_rho_max = float(alm.get("kappa_rho_max", 2.0))
            kappa_sigma = float(alm.get("kappa_sigma", 2.0))
            eps = float(alm.get("eps0", 1.0))
            beta_eps = float(alm.get("beta_eps", 0.5))
            eps_min = float(alm.get("eps_min", 1e-4))
            eps_residual_scale = float(alm.get("eps_residual_scale", 0.1))
            kkt_tol = float(alm.get("kkt_tol", 1e-3))
            s_fc_tol = float(alm.get("s_fc_tol", 0.088))
            rho = float(rho0)
            rho_frozen = False
            sigma = float(sigma0)
            nu_capped = False
            nu_capped_streak = 0
            nu_ever_capped = False
            sigma_capped = False
            sigma_upgrades = 0
            rho_upgrades = 0
            split_prev = None
            feas_prev = None
            history = []
            invariant_violations = []
            best_metric = [None]
            best_pos = [None]
            divergence_list = []
            overflow_list = [1.0]
            kkt_declared = False
            exit_reason = "budget"

            pos = self.pos[0]
            for outer in range(outer_rounds):
                if (not rho_frozen) or (not keep_after_freeze):
                    reset_nesterov_momentum(optimizer)
                L = self._lipschitz(model)
                logging.info("ALM outer %d L=%g unprecond 1/L=%g lr=%g" %
                             (outer, L, 1.0 / L, float(optimizer.param_groups[0]["lr"])))

                obj_i, grad_i, phi_trace, inner_used = self._inner_solve(
                    pos, model, optimizer, placedb, eps, inner_steps)

                rho_pin = model.rho_pin()
                d = model.last_d
                g = model.last_g
                act = model.last_act
                r_split = d - model.lam / rho_pin
                model.lam = (rho_pin * d).clone()
                masked = model.net_mask == 0
                if bool(masked.any()):
                    counts = model.netpin_start[1:] - model.netpin_start[:-1]
                    pin_mask = torch.repeat_interleave(masked.to(d.dtype), counts)
                    pin_mask = torch.cat([pin_mask, pin_mask])
                    model.lam.mul_(1.0 - pin_mask)

                nu_max_t = torch.as_tensor(nu_max, dtype=act.dtype, device=act.device)
                nu_capped = bool((act > nu_max_t).any())
                nu_capped_streak = nu_capped_streak + 1 if nu_capped else 0
                nu_ever_capped = nu_ever_capped or nu_capped
                model.nu = torch.minimum(act, nu_max_t)

                overflow, max_den = model.overflow_metric(pos)
                overflow_v = float(overflow.detach()) if torch.is_tensor(overflow) else float(overflow)
                hpwl = float(self.op_collections.hpwl_op(pos))
                s_fc = model.s_fc()
                zero_cap = float((model.cap <= 0).to(g.dtype).mul(torch.clamp(g, min=0)).sum() / max(model.A_mov, 1e-30))
                logging.info(
                    "ALM outer %d rho=%g sigma=%g eps=%g inner=%d Phi=%g HPWL=%g "
                    "overflow=%g S_fc=%g max[g]+=%g zero_cap_mass=%g nu_capped=%s" %
                    (outer, rho, sigma, eps, inner_used, phi_trace[-1], hpwl,
                     overflow_v, s_fc, float(torch.clamp(g, min=0).max()),
                     zero_cap, nu_capped))

                alpha = float(optimizer.param_groups[0]["lr"])
                mapping = self._gradient_mapping(pos, grad_i, alpha, placedb)
                bin_area = model.bin_area
                C_ref = max(abs(phi_trace[-1]), sigma0 * bin_area * bin_area, 1e-30)
                grad_wl_inf = model.wirelength_grad_inf(pos)
                F_ref = max(grad_wl_inf,
                            sigma0 * bin_area * (model.A_mov / max(model.r, 1e-30)),
                            1e-30)
                residuals = {
                    "r1": float(r_split.abs().max()) / max(model.bin_size, 1e-30),
                    "r2": s_fc,
                    "r3": float((model.nu * g).abs().max()) / C_ref,
                    "r4": float(mapping.abs().max()) / F_ref,
                }
                kkt_ok = (
                    residuals["r1"] <= kkt_tol and residuals["r2"] <= s_fc_tol
                    and residuals["r3"] <= kkt_tol and residuals["r4"] <= kkt_tol)
                kkt_declared = bool(kkt_ok and not nu_capped)
                if nu_capped:
                    kkt_declared = False

                cur_metric = EvalMetrics.EvalMetrics(iteration)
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
                if self._check_divergence(divergence_list, best_metric, params):
                    logging.warning("ALM divergence: rollback to best_pos")
                    if best_pos[0] is not None:
                        pos.data.copy_(best_pos[0].data)
                    if debug:
                        raise RuntimeError("ALM divergence in debug mode")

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
                        raise RuntimeError("ALM invariant violated: %s" % inv)

                if not rho_frozen:
                    if inner_used >= inner_steps and overflow_v <= 4.0 * float(params.stop_overflow):
                        factor = 1.0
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

                feas_l1 = float(torch.clamp(g, min=0).sum())
                feas_floor = max(s_fc_tol * model.A_mov, 64.0 * float(torch.finfo(g.dtype).eps) * model.A_mov)
                feasible_enough = feas_l1 <= feas_floor
                stalled = (feas_prev is not None and not feasible_enough
                           and feas_l1 > theta * feas_prev)
                if rho_frozen and (not feasible_enough) and overflow_v > float(params.stop_overflow):
                    stalled = True
                cap_persistent = nu_capped_streak >= 2
                if stalled or cap_persistent:
                    if sigma < sigma_max * (1.0 - 1e-12):
                        sigma = min(sigma * kappa_sigma, sigma_max)
                        sigma_upgrades += 1
                    else:
                        sigma = float(sigma_max)
                        sigma_capped = True
                    model.set_sigma(sigma)
                feas_prev = feas_l1

                eps = max(
                    min(beta_eps * eps,
                        eps_residual_scale * float((rho_pin * r_split).abs().max())),
                    eps_min)

                semantic_ok = (overflow_v <= float(params.stop_overflow)
                               and s_fc <= s_fc_tol)
                if kkt_declared or semantic_ok:
                    exit_reason = "kkt" if kkt_declared else "overflow"
                    logging.info("ALM stop: %s residuals=%s" % (exit_reason, residuals))
                    break
                exit_reason = "budget"
                iteration += 1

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

    def _lipschitz(self, model):
        nu_bar = max(float(model.nu.max()) if model.nu.numel() else 0.0,
                     float(model.sigma) * model.bin_area)
        pws_max = float(model.pws_op(model.pws_weights()).max())
        l_den = float((float(model.sigma) * model.C1 + nu_bar * model.C2).max())
        return max(float(model.rho_bar) * pws_max + l_den, 1e-12)

    def _phi_slack(self, previous):
        return 1e-9 * max(abs(previous), 1e-30)

    def _inner_solve(self, pos, model, optimizer, placedb, eps, inner_steps):
        """Nesterov step + MFISTA-style monotone accept (contract M4 / proto)."""
        obj, grad = model.obj_and_grad_fn(pos)
        phi_trace = [float(obj.detach())]
        accepted_pos = pos.data.clone()
        accepted_obj, accepted_grad = obj, grad
        alpha = float(optimizer.param_groups[0]["lr"])
        used = 0
        for _inner in range(inner_steps):
            used += 1
            optimizer.step()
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
                    if float(mapping.abs().max()) <= eps:
                        break
                    continue
            accepted_pos.copy_(pos.data)
            accepted_obj, accepted_grad = obj, grad
            phi_trace.append(phi)
            if optimizer.param_groups[0]["alpha_k"]:
                alpha = float(optimizer.param_groups[0]["alpha_k"][0])
            mapping = self._gradient_mapping(pos, accepted_grad, alpha, placedb)
            if float(mapping.abs().max()) <= eps:
                break
        pos.data.copy_(accepted_pos)
        return accepted_obj, accepted_grad, phi_trace, used

    def _gradient_mapping(self, pos, grad, alpha, placedb):
        if grad is None or alpha <= 0:
            return torch.zeros_like(pos)
        trial = (pos.detach() - alpha * grad.detach()).clone()
        self.op_collections.move_boundary_op(trial)
        return (pos.detach() - trial) / alpha

    def _check_divergence(self, x, best_metric, params, window=50, threshold=0.05):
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
        if model.nu.numel():
            nu_eps = max(1e-9, 32.0 * float(torch.finfo(model.nu.dtype).eps))
            if float(model.nu.min()) < -nu_eps * max(abs(nu_max), 1e-30):
                violations.append("nu has a negative entry")
            if float(model.nu.max()) > nu_max * (1.0 + nu_eps):
                violations.append("nu exceeds nu_max")
        for index in range(1, len(phi_trace)):
            if phi_trace[index] > phi_trace[index - 1] + 1e-9 * max(abs(phi_trace[index - 1]), 1e-30):
                violations.append("Phi_k increased at inner step %d" % index)
                break
        if trend_enabled and len(history) >= 6:
            tolerances = {"r1": kkt_tol, "r3": kkt_tol, "r4": kkt_tol, "s_fc": s_fc_tol}
            for key in ("r1", "r3", "r4", "s_fc"):
                values = [float(entry[key]) for entry in history]
                window = max(1, len(values) // 3)
                early, late = min(values[:window]), min(values[-window:])
                allowance = max(early, tolerances.get(key, 0.0))
                if late > allowance * 1.001:
                    violations.append("%s does not trend down" % key)
        if rho0 > 0 and rho / rho0 > (rho_end / rho0) * (1.0 + 1e-9):
            violations.append("ramp ratio exceeds t0/t_end")
        return violations
