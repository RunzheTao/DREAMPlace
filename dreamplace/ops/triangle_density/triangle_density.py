##
# @file   triangle_density.py
# @brief  Python glue for footprint-triangle density + PHR assembly.
#         Numerical kernel lives in src/; g/act/val are the proto three-liner.
#

import torch
from torch.autograd import Function
from torch import nn

import dreamplace.ops.triangle_density.triangle_density_cpp as triangle_density_cpp
import dreamplace.configure as configure
if configure.compile_configurations["CUDA_FOUND"] == "TRUE":
    import dreamplace.ops.triangle_density.triangle_density_cuda as triangle_density_cuda


def _check_absorbing_grid(xl, xh, bin_size, num_bins, name):
    span = float(num_bins) * float(bin_size)
    width = float(xh) - float(xl)
    tol = 4.0 * 2.22e-16 * max(abs(span), abs(width), 1.0)
    if abs(span - width) > tol:
        raise ValueError(
            "absorbing domain requires %s bins to tile [xl, xh] exactly; "
            "got num_bins*%s = %r vs (xh-xl) = %r" %
            (name, name.replace("num_bins", "bin_size"), span, width))


def _dispatch_forward(pos, node_size_x, node_size_y, areas, xl, yl, xh, yh,
                      bin_size_x, bin_size_y, r, num_bins_x, num_bins_y,
                      num_movable_nodes, num_filler_nodes, deterministic_flag):
    args = (pos.view(pos.numel()), node_size_x.view(node_size_x.numel()),
            node_size_y.view(node_size_y.numel()), areas.view(areas.numel()),
            float(xl), float(yl), float(xh), float(yh), float(bin_size_x),
            float(bin_size_y), float(r), int(num_bins_x), int(num_bins_y),
            int(num_movable_nodes), int(num_filler_nodes),
            int(deterministic_flag))
    if pos.is_cuda:
        return triangle_density_cuda.forward(*args)
    return triangle_density_cpp.forward(*args)


def _dispatch_backward(act, pos, node_size_x, node_size_y, areas, xl, yl, xh,
                       yh, bin_size_x, bin_size_y, r, num_bins_x, num_bins_y,
                       num_movable_nodes, num_filler_nodes):
    args = (act.view(act.numel()), pos.view(pos.numel()),
            node_size_x.view(node_size_x.numel()),
            node_size_y.view(node_size_y.numel()), areas.view(areas.numel()),
            float(xl), float(yl), float(xh), float(yh), float(bin_size_x),
            float(bin_size_y), float(r), int(num_bins_x), int(num_bins_y),
            int(num_movable_nodes), int(num_filler_nodes))
    if pos.is_cuda:
        return triangle_density_cuda.backward(*args)
    return triangle_density_cpp.backward(*args)


class TriangleDensityFunction(Function):
    @staticmethod
    def forward(ctx, pos, nu, sigma, node_size_x, node_size_y, areas,
                rho_t_cap, xl, yl, xh, yh, bin_size_x, bin_size_y, r,
                num_bins_x, num_bins_y, num_movable_nodes, num_filler_nodes,
                deterministic_flag):
        _check_absorbing_grid(xl, xh, bin_size_x, num_bins_x, "num_bins_x")
        _check_absorbing_grid(yl, yh, bin_size_y, num_bins_y, "num_bins_y")
        density = _dispatch_forward(
            pos, node_size_x, node_size_y, areas, xl, yl, xh, yh, bin_size_x,
            bin_size_y, r, num_bins_x, num_bins_y, num_movable_nodes,
            num_filler_nodes, deterministic_flag)
        g = density - rho_t_cap.view(density.numel())
        sigma_t = torch.as_tensor(sigma, dtype=density.dtype, device=density.device)
        nu_flat = nu.view(density.numel())
        act = torch.clamp(nu_flat + sigma_t * g, min=0)
        val = (act.square().sum() - nu_flat.square().sum()) / (2 * sigma_t)
        ctx.save_for_backward(act, pos, node_size_x, node_size_y, areas)
        ctx.xl = float(xl)
        ctx.yl = float(yl)
        ctx.xh = float(xh)
        ctx.yh = float(yh)
        ctx.bin_size_x = float(bin_size_x)
        ctx.bin_size_y = float(bin_size_y)
        ctx.r = float(r)
        ctx.num_bins_x = int(num_bins_x)
        ctx.num_bins_y = int(num_bins_y)
        ctx.num_movable_nodes = int(num_movable_nodes)
        ctx.num_filler_nodes = int(num_filler_nodes)
        ctx.mark_non_differentiable(g)
        return val, g

    @staticmethod
    def backward(ctx, dval, dg):
        if dg is not None and bool(torch.any(dg != 0)):
            raise RuntimeError(
                "the residual output g is marked non-differentiable; "
                "backpropagate through val and use g.detach() elsewhere")
        act, pos, node_size_x, node_size_y, areas = ctx.saved_tensors
        grad_pos = _dispatch_backward(
            act, pos, node_size_x, node_size_y, areas, ctx.xl, ctx.yl, ctx.xh,
            ctx.yh, ctx.bin_size_x, ctx.bin_size_y, ctx.r, ctx.num_bins_x,
            ctx.num_bins_y, ctx.num_movable_nodes, ctx.num_filler_nodes)
        scale = dval.to(dtype=grad_pos.dtype, device=grad_pos.device)
        return (grad_pos * scale, None, None, None, None, None, None, None,
                None, None, None, None, None, None, None, None, None, None,
                None)


class TriangleDensity(nn.Module):
    def __init__(self,
                 node_size_x,
                 node_size_y,
                 areas,
                 xl,
                 yl,
                 xh,
                 yh,
                 bin_size_x,
                 bin_size_y,
                 num_bins_x,
                 num_bins_y,
                 r,
                 num_movable_nodes,
                 num_filler_nodes=0,
                 cap=None,
                 rho_t=1.0,
                 deterministic_flag=1,
                 density_mode="A",
                 warmstart_overflow=0.3):
        super(TriangleDensity, self).__init__()
        if density_mode in ("B", "C"):
            raise NotImplementedError(
                "density_mode %r is not implemented in Phase 2 "
                "(warmstart_overflow=%r is reserved for mode C)" %
                (density_mode, warmstart_overflow))
        if density_mode != "A":
            raise ValueError("density_mode must be 'A'; got %r" % (density_mode,))
        self.node_size_x = node_size_x
        self.node_size_y = node_size_y
        self.areas = areas
        self.xl = float(xl)
        self.yl = float(yl)
        self.xh = float(xh)
        self.yh = float(yh)
        self.bin_size_x = float(bin_size_x)
        self.bin_size_y = float(bin_size_y)
        self.num_bins_x = int(num_bins_x)
        self.num_bins_y = int(num_bins_y)
        self.r = float(r)
        self.num_movable_nodes = int(num_movable_nodes)
        self.num_filler_nodes = int(num_filler_nodes)
        self.deterministic_flag = int(deterministic_flag)
        self.rho_t = float(rho_t)
        self.cap = cap
        self.rho_t_cap = None if cap is None else (self.rho_t * cap).contiguous()

    def forward(self, pos, nu, sigma, rho_t_cap=None):
        rtc = self.rho_t_cap if rho_t_cap is None else rho_t_cap
        if rtc is None:
            raise ValueError("rho_t_cap must be provided or cap set at construction")
        sigma_t = sigma if torch.is_tensor(sigma) else torch.as_tensor(
            sigma, dtype=pos.dtype, device=pos.device)
        return TriangleDensityFunction.apply(
            pos, nu, sigma_t, self.node_size_x, self.node_size_y, self.areas,
            rtc, self.xl, self.yl, self.xh, self.yh, self.bin_size_x,
            self.bin_size_y, self.r, self.num_bins_x, self.num_bins_y,
            self.num_movable_nodes, self.num_filler_nodes,
            self.deterministic_flag)
