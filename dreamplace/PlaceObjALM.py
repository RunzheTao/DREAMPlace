##
# @file   PlaceObjALM.py
# @brief  ALM objective: Moreau envelope WL + PHR density.  No gamma / density_weight.
#

import logging
import math

import torch
from torch import nn

import dreamplace.ops.moreau_range_wirelength.moreau_range_wirelength as moreau_range_wirelength
import dreamplace.ops.triangle_density.triangle_density as triangle_density
import dreamplace.ops.electric_potential.electric_overflow as electric_overflow


def _alm_cfg(params):
    return params.alm if isinstance(params.alm, dict) else dict(params.alm)


class PlaceObjALM(nn.Module):
    def __init__(self, params, placedb, data_collections, op_collections):
        super(PlaceObjALM, self).__init__()
        self.params = params
        self.placedb = placedb
        self.data_collections = data_collections
        self.op_collections = op_collections
        alm = _alm_cfg(params)
        self.alm = alm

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

        num_pins = int(self.flat_netpin.numel())
        num_bins = self.num_bins_x * self.num_bins_y
        self.lam = torch.zeros(2 * num_pins, dtype=dtype, device=device)
        self.nu = torch.zeros(num_bins, dtype=dtype, device=device)
        self.rho_bar = torch.tensor(1.0, dtype=dtype, device=device)
        self.sigma = torch.tensor(1.0, dtype=dtype, device=device)
        self._rebuild_rho_net()

        self.moreau_op = moreau_range_wirelength.MoreauRangeWirelength(
            flat_netpin=self.flat_netpin,
            netpin_start=self.netpin_start,
            net_weights=self.net_weights,
            net_mask=self.net_mask,
            deterministic_flag=int(params.deterministic_flag))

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

        self.cap = self._build_cap(data_collections.pos[0])
        self.rho_t_cap = (self.rho_t * self.cap).contiguous()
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

        self.last_d = None
        self.last_g = None
        self.last_act = None
        self.last_wl = None
        self.last_phr = None
        self.last_obj = None
        self.last_precond = None
        self.last_grad_wl_inf = None
        self.A_mov = float(
            data_collections.node_areas[:placedb.num_movable_nodes].sum())

    def _rebuild_rho_net(self):
        if self.per_net_rho:
            rho_net = self.net_weights * self.rho_bar
        else:
            rho_net = torch.full_like(self.net_weights, float(self.rho_bar))
        inactive = self.net_mask == 0
        self.rho_net = torch.where(inactive, torch.ones_like(rho_net), rho_net)

    def set_rho_bar(self, rho_bar):
        self.rho_bar = torch.as_tensor(
            rho_bar, dtype=self.rho_net.dtype, device=self.rho_net.device)
        self._rebuild_rho_net()

    def set_sigma(self, sigma):
        self.sigma = torch.as_tensor(
            sigma, dtype=self.nu.dtype, device=self.nu.device)

    def _build_cap(self, pos):
        """cap_b = bin_area - F_b; F_b = fixed-macro mass under the same kernel."""
        num_bins = self.num_bins_x * self.num_bins_y
        cap = torch.full((num_bins,), self.bin_area, dtype=pos.dtype, device=pos.device)
        n_term = int(self.placedb.num_terminals)
        if n_term <= 0:
            return cap.clamp_(min=0)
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

    def rho_pin(self):
        counts = self.netpin_start[1:] - self.netpin_start[:-1]
        rho_by_pin = torch.repeat_interleave(self.rho_net, counts)
        return torch.cat([rho_by_pin, rho_by_pin], dim=0)

    def pws_weights(self):
        if self.per_net_rho:
            return self.net_weights
        return torch.ones_like(self.net_weights)

    def precondition_vector(self):
        pws = self.pws_op(self.pws_weights())
        nu_bar = max(float(self.nu.max()) if self.nu.numel() else 0.0,
                     float(self.sigma) * self.bin_area)
        precond = (float(self.rho_bar) * pws + float(self.sigma) * self.C1 +
                   nu_bar * self.C2)
        return precond.clamp(min=1.0)

    def obj_and_grad_fn(self, pos):
        if pos.grad is not None:
            pos.grad.zero_()
        pin_pos = self.pin_pos_op(pos)
        wl, d = self.moreau_op(pin_pos, self.lam, self.rho_net)
        phr, g = self.density_op(pos, self.nu, self.sigma, self.rho_t_cap)
        obj = wl + phr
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
        wl, _d = self.moreau_op(pin_pos, self.lam, self.rho_net)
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

    def calibrate_sigma0(self, pos, eta_sigma=1.0):
        """σ0 = η·||∇WL||1 / ||J_g^T [g]+||1, fallback with area factor (04 §4)."""
        pin_pos = self.pin_pos_op(pos)
        wl, d = self.moreau_op(pin_pos, torch.zeros_like(self.lam), self.rho_net)
        if pos.grad is not None:
            pos.grad.zero_()
        wl.backward()
        wl_l1 = float(pos.grad.norm(p=1)) if pos.grad is not None else 0.0
        _phr, g = self.density_op(pos, torch.zeros_like(self.nu), 1.0, self.rho_t_cap)
        act = torch.clamp(g.detach(), min=0)
        force = triangle_density._dispatch_backward(
            act, pos, self.data_collections.node_size_x,
            self.data_collections.node_size_y, self.data_collections.node_areas,
            self.placedb.xl, self.placedb.yl, self.placedb.xh, self.placedb.yh,
            self.bin_size_x, self.bin_size_y, self.r, self.num_bins_x,
            self.num_bins_y, self.placedb.num_movable_nodes,
            self.placedb.num_filler_nodes)
        den_l1 = float(force.norm(p=1))
        if den_l1 > 0:
            sigma0 = eta_sigma * wl_l1 / den_l1
        else:
            sigma0 = 0.0
        fallback = eta_sigma * wl_l1 * self.r / max(self.A_mov * self.bin_area, 1e-30)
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
