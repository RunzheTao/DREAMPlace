##
# @file   alm_tail_geometry.py
# @brief  Python glue for the S1-G tail geometry C++/CUDA op.
#         Numerical kernel lives in src/; this file dispatches, owns dual
#         buffers, and applies the autograd pin-force contract.
#

from __future__ import annotations

import torch
from torch.autograd import Function

import dreamplace.ops.alm_tail_geometry.alm_tail_geometry_cpp as alm_tail_geometry_cpp
import dreamplace.configure as configure
if configure.compile_configurations["CUDA_FOUND"] == "TRUE":
    import dreamplace.ops.alm_tail_geometry.alm_tail_geometry_cuda as alm_tail_geometry_cuda

MODE_LSE = 0
MODE_ENTMAX = 1
MODE_ENTROPY = 2


def degree_phi(counts, kref, phi_min, phi_max):
    """φ(k) = clip(k / kref, phi_min, phi_max)."""
    phi = counts.to(dtype=torch.float32) / float(kref)
    return phi.clamp(float(phi_min), float(phi_max))


def _entmax_weights(z, alpha, n_bisect=24):
    """Reference α-entmax for unit tests. Production path is the C++ kernel."""
    power = 1.0 / (float(alpha) - 1.0)
    zmax = z.max(dim=1, keepdim=True).values
    lo = zmax - 1.0
    hi = zmax
    for _ in range(int(n_bisect)):
        mid = 0.5 * (lo + hi)
        total = (z - mid).clamp(min=0.0).pow(power).sum(dim=1, keepdim=True)
        raise_lo = total >= 1.0
        lo = torch.where(raise_lo, mid, lo)
        hi = torch.where(raise_lo, hi, mid)
    tau = 0.5 * (lo + hi)
    raw = (z - tau).clamp(min=0.0).pow(power)
    denom = raw.sum(dim=1, keepdim=True).clamp(min=1e-30)
    return raw / denom


class _PinForceTail(Function):
    @staticmethod
    def forward(ctx, pin_pos, pin_grad, wl):
        ctx.save_for_backward(pin_grad)
        return wl

    @staticmethod
    def backward(ctx, gwl):
        (pin_grad,) = ctx.saved_tensors
        return pin_grad * gwl, None, None


def _geom_mode(model):
    if model.tail_dual == "entropy":
        return MODE_ENTROPY
    if float(model.tail_entmax_alpha) > 1.0:
        return MODE_ENTMAX
    return MODE_LSE


def apply_tail(model, pin_pos):
    pin_pos_flat = pin_pos.view(pin_pos.numel())
    w = model.tail_op.net_weights.to(dtype=pin_pos.dtype)
    mask = ((model.tail_gate > 0) & (model.net_mask != 0) & (w > 0)).to(
        dtype=torch.uint8).contiguous()
    gamma_net = model.gamma_per_net().to(dtype=pin_pos.dtype).contiguous()
    mode = _geom_mode(model)
    pending = 1 if (mode == MODE_ENTROPY and bool(
        getattr(model, "tail_dual_pending", False))) else 0
    empty = pin_pos.new_empty(0)
    logs = (empty, empty, empty, empty)
    if mode == MODE_ENTROPY:
        logs = (
            model.tail_log_yp_x.contiguous(),
            model.tail_log_ym_x.contiguous(),
            model.tail_log_yp_y.contiguous(),
            model.tail_log_ym_y.contiguous(),
        )
    args = (
        pin_pos_flat, model.flat_netpin.contiguous(),
        model.netpin_start.contiguous(), w.contiguous(), mask, gamma_net,
        int(mode), float(model.tail_entmax_alpha),
        int(model.tail_degree_min), int(model.tail_entmax_kmax),
        float(model.tail_dual_sigma), int(pending),
        logs[0], logs[1], logs[2], logs[3],
    )
    if pin_pos_flat.is_cuda:
        params = getattr(model, "params", None)
        det = int(getattr(params, "deterministic_flag", 1)) if params is not None else 1
        wl, pin_grad = alm_tail_geometry_cuda.forward(*args, det)
    else:
        wl, pin_grad = alm_tail_geometry_cpp.forward(*args)
    if pending:
        model.tail_dual_pending = False
    return _PinForceTail.apply(pin_pos, pin_grad, wl)


def init_entropy_dual_state(model):
    """Uniform y = 1/k on every net-pin incidence; four log-weight buffers."""
    counts = (model.netpin_start[1:] - model.netpin_start[:-1]).to(
        dtype=torch.int64)
    n_inc = int(model.flat_netpin.numel())
    device = model.net_weights.device
    dtype = model.net_weights.dtype
    log_u = torch.zeros(n_inc, dtype=dtype, device=device)
    if n_inc and int(counts.numel()):
        log_k = (-counts.to(dtype=dtype).clamp(min=1).log())
        log_u = torch.repeat_interleave(log_k, counts)
    model.tail_log_yp_x = log_u.clone()
    model.tail_log_ym_x = log_u.clone()
    model.tail_log_yp_y = log_u.clone()
    model.tail_log_ym_y = log_u.clone()
    model.tail_dual_pending = True
